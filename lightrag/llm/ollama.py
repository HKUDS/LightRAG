from collections.abc import AsyncIterator, Mapping
import os
import re
import warnings

import pipmaster as pm

# install specific modules
if not pm.is_installed("ollama"):
    pm.install("ollama")

import httpx
import ollama

from tenacity import (
    retry,
    wait_exponential,
    retry_if_exception,
    retry_if_exception_type,
)
from lightrag.exceptions import (
    APIConnectionError,
    RateLimitError,
    APITimeoutError,
)
from lightrag.api import __api_version__
from lightrag.llm._rate_limit_retry import (
    RateLimitAwareRetry,
    complete_rate_limit_budget,
    embedding_rate_limit_budget,
    llm_call_rate_limit_budget,
)
from lightrag.llm._stream_utils import ManagedAsyncStream, make_once_async_closer

import numpy as np
from typing import Any, Optional, Union
from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    embedding_timeout,
    provider_timeout,
    TruncatedResponse,
    empty_length_truncated_hint,
    format_response_diagnostics,
    wrap_embedding_func_with_attrs,
    logger,
)


class InvalidResponseError(Exception):
    """A response that cannot be used, e.g. empty content.

    Declared per binding, as in ``lightrag.llm.openai`` / ``gemini`` /
    ``anthropic``: each provider owns its own so importing one binding never
    drags in another's import-time setup. Deliberately absent from the retry
    predicate below — see the raise site for why re-running is pointless here.
    """

    pass


_OLLAMA_CLOUD_HOST = "https://ollama.com"
_CLOUD_MODEL_SUFFIX_PATTERN = re.compile(r"(?:-cloud|:cloud)$")

# think= (OllamaLLMOptions.think) needs ollama-python>=0.5.3 on its own -- the
# version where ChatRequest.think widened from Optional[bool] to a Union with a
# Literal, so both the booleans and the named reasoning levels
# ("low"/"medium"/"high") serialize. The gate is pinned to the binding's
# declared floor (>=0.5.4, raised by ollama_embed forwarding dimensions=) rather
# than to think's own 0.5.3, so there is one ollama version to reason about
# instead of a per-feature matrix: an install below the declared floor is out of
# contract for this binding as a whole.
# This check is what enforces that floor where the declaration was never applied
# -- the auto-install at the top of this module installs a *missing* ollama but
# never upgrades an outdated one, so an in-place LightRAG upgrade can still be
# sitting on an old version. Installed-package metadata only (no network call),
# consulted solely from ensure_think_supported: an environment on an older
# ollama still imports and works normally for every call that doesn't set think.
_OLLAMA_SUPPORTS_THINK = pm.is_installed("ollama", ">=0.5.4")


def ensure_think_supported(options: Any, *, context: str = "") -> None:
    """Reject a think= option the installed ollama package cannot forward.

    Called from two places on purpose:

    - ``_ollama_model_if_cache``, right before the option is lifted out --
      the only defence library callers (who never go through the API server)
      get.
    - the API server's option-resolution chokepoints, so a misconfigured
      OLLAMA_LLM_THINK fails while the server is still starting up instead of
      mid-pipeline, hours into a document run.

    ``options`` that is not a dict, or carries no ``think`` key at all (e.g.
    the embedding options dict, which has no such field), is left alone: the
    model keeps its own thinking default and an older ollama stays usable.

    Only the installed *package* is checkable here. Whether the Ollama server
    is new enough for reasoning levels, and whether the model supports thinking
    at all, are answerable only by a live request and so stay runtime errors.
    """
    if not isinstance(options, dict) or "think" not in options:
        return
    if _OLLAMA_SUPPORTS_THINK:
        return
    where = f" for {context}" if context else ""
    raise RuntimeError(
        f"OLLAMA_LLM_THINK / {{ROLE}}_OLLAMA_LLM_THINK is set{where} to "
        f"{options['think']!r}, but the installed ollama package does not "
        'support think= (needs ollama>=0.5.4). Run `pip install -U "ollama'
        '>=0.5.4"` (or `uv sync`) to use it, or unset the option to leave '
        "thinking at the model's own default."
    )


def _coerce_host_for_cloud_model(host: Optional[str], model: object) -> Optional[str]:
    if host:
        return host
    try:
        model_name_str = str(model) if model is not None else ""
    except (TypeError, ValueError, AttributeError) as e:
        logger.warning(f"Failed to convert model to string: {e}, using empty string")
        model_name_str = ""
    if _CLOUD_MODEL_SUFFIX_PATTERN.search(model_name_str):
        logger.debug(
            f"Detected cloud model '{model_name_str}', using Ollama Cloud host"
        )
        return _OLLAMA_CLOUD_HOST
    return host


def _response_message_field(response: Any, field: str) -> Any:
    """Read ``message.<field>`` across the ollama response shapes.

    ollama<0.4 returns raw dicts, ollama>=0.4 a ChatResponse whose ``message``
    is a SubscriptableBaseModel; both expose ``.get``, and attribute access
    covers anything that does not. Used only for diagnostics, so an unexpected
    shape must degrade to ``None`` rather than raise over the failure the
    caller is in the middle of reporting.
    """
    try:
        message = response["message"]
    except Exception:
        return None
    getter = getattr(message, "get", None)
    if getter is None:
        return getattr(message, field, None)
    try:
        return getter(field)
    except Exception:
        return None


def _normalize_ollama_response_format(kwargs: dict) -> None:
    """Translate OpenAI-style response_format into Ollama's native format field.

    Precedence: an explicit ``format`` value (Ollama's native field) wins over
    ``response_format`` — if ``format`` is already set, ``response_format`` is
    dropped silently. Otherwise, ``{"type": "json_object"}`` maps to
    ``format="json"`` and any other payload is passed through unchanged so
    callers can supply JSON schemas directly.
    """

    response_format = kwargs.pop("response_format", None)
    if kwargs.get("format") is not None or response_format is None:
        return

    if isinstance(response_format, dict):
        if response_format.get("type") == "json_object":
            kwargs["format"] = "json"
            return
        if response_format.get("type") == "json_schema":
            json_schema = response_format.get("json_schema")
            if isinstance(json_schema, dict):
                kwargs["format"] = json_schema.get("schema", json_schema)
                return

    # Fall back to passing through schema-like payloads for native Ollama support.
    kwargs["format"] = response_format


def _ollama_usage_counts(payload: Any) -> dict[str, int] | None:
    """Map Ollama's eval counters onto the TokenTracker's key names, or None.

    Ollama reports ``prompt_eval_count`` / ``eval_count`` and has no combined
    total, so the total is their sum. ``.get`` works on both the raw dict
    (ollama<0.4) and the ``SubscriptableBaseModel`` ChatResponse (ollama>=0.4)
    -- the same accessor the truncation diagnostics below already rely on --
    and a payload that has no ``.get`` at all degrades to ``None`` rather than
    raising, for the reason :func:`_response_message_field` gives: a shape this
    helper cannot read must not take down a response the caller could have used.

    ``None`` means the payload reported no counters *at all*, which is an older
    or non-conforming server rather than a call that consumed nothing. A
    payload reporting one of the two is real usage, and the absent half counts
    as zero.
    """
    get = getattr(payload, "get", None)
    if not callable(get):
        return None
    prompt_tokens = get("prompt_eval_count")
    completion_tokens = get("eval_count")
    if prompt_tokens is None and completion_tokens is None:
        return None
    prompt_tokens = prompt_tokens or 0
    completion_tokens = completion_tokens or 0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


# Statuses worth another attempt besides 5xx: 429 is the documented
# rate-limit status (https://docs.ollama.com/api/errors), mainly relevant to
# Ollama Cloud models. 408 / 409 are not documented for Ollama, so they stay
# fail-fast like every other 4xx.
_RETRYABLE_OLLAMA_4XX_STATUS_CODES = frozenset({429})

# Transport failures ollama.AsyncClient lets through unwrapped (it converts only
# httpx.ConnectError, into the builtin ConnectionError). NetworkError covers a
# read/write failing on an established connection; RemoteProtocolError is the
# server closing the connection without a complete response -- what the client
# sees when the `ollama serve` process itself dies mid-request.
_RETRYABLE_OLLAMA_TRANSPORT_ERRORS = (
    ConnectionError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


def _is_retryable_ollama_response_error(exc: BaseException) -> bool:
    """True for an ``ollama.ResponseError`` with a 5xx or 429 status.

    The Ollama server itself can fail mid-request -- its llama-server runner
    subprocess dying under memory pressure from a large embedding batch is
    the common case -- and reports that as an HTTP 500 whose body is the
    runner's own error text (e.g. "Post http://127.0.0.1:PORT/embedding:
    EOF"). ``ollama.AsyncClient`` converts that into
    ``ollama.ResponseError(body, status_code=500)``, not a raw connection
    exception, so this has to read the status code rather than rely on
    exception type alone. Any other 4xx (bad model name, bad request) is a
    caller error, not a transient one, and must not be retried.

    A 429 is waited out on the shared 429 schedule (``_is_ollama_rate_limit_error``).
    """
    if not isinstance(exc, ollama.ResponseError):
        return False
    status = exc.status_code
    return status >= 500 or status in _RETRYABLE_OLLAMA_4XX_STATUS_CODES


def _is_ollama_rate_limit_error(exc: BaseException) -> bool:
    """A throughput 429 from Ollama Cloud: retried on the shared 429 schedule.

    A 429 whose message names a usage limit ("you've reached your weekly
    usage limit", "... session usage limit ...") keeps the transient
    schedule: an hourly, session or weekly allowance does not refill within
    the call's timeout. The docs define no field for this, so any other 429
    counts as a throttle, and a spent allowance reported in other words costs
    the call's timeout rather than two backoff waits; the error still reaches
    the caller. ``ollama.ResponseError`` keeps no response headers, so there
    is no ``Retry-After`` to honor.
    """
    return (
        isinstance(exc, ollama.ResponseError)
        and exc.status_code == 429
        and "usage limit" not in str(exc.error).lower()
    )


def _ollama_retry(budget: Any) -> RateLimitAwareRetry:
    """The decorators' schedule: a 429 is waited out within ``budget`` (the
    shared schedule in lightrag.llm._rate_limit_retry); every other retryable
    error gets three attempts."""
    return RateLimitAwareRetry(
        wait_exponential(multiplier=1, min=4, max=10),
        budget,
        is_rate_limit=_is_ollama_rate_limit_error,
        retry_after=lambda _error: None,
    )


_COMPLETE_RETRY = _ollama_retry(complete_rate_limit_budget)
_EMBED_RETRY = _ollama_retry(embedding_rate_limit_budget)


@retry(
    stop=_COMPLETE_RETRY.stop,
    wait=_COMPLETE_RETRY.wait,
    # Same transient set as ollama_embed: see _RETRYABLE_OLLAMA_TRANSPORT_ERRORS
    # and _is_retryable_ollama_response_error.
    retry=(
        retry_if_exception_type(
            (RateLimitError, APIConnectionError, APITimeoutError)
            + _RETRYABLE_OLLAMA_TRANSPORT_ERRORS
        )
        | retry_if_exception(_is_retryable_ollama_response_error)
    ),
    # Surface the last attempt's own error (e.g. "Failed to connect to
    # Ollama...") instead of an opaque tenacity.RetryError.
    reraise=True,
)
async def _ollama_model_if_cache(
    model,
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    image_inputs: list[Any] | None = None,
    token_tracker: Any | None = None,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    """Call Ollama chat API with OpenAI-style structured-output compatibility.

    ``token_tracker`` matches the OpenAI binding's contract: an object with
    ``add_usage(dict)``, called once per completed call with the counts Ollama
    reports. It has to be an explicit parameter rather than a ``kwargs`` key,
    because everything left in ``kwargs`` is forwarded verbatim to
    ``AsyncClient.chat()``, which declares no ``**kwargs`` -- an unconsumed
    ``token_tracker`` is a ``TypeError`` on the wire call, not a no-op.

    Structured output note:
    - This adapter accepts OpenAI-style ``response_format`` and translates it
      to Ollama's native ``format`` field.
    - ``response_format={"type": "json_object"}`` maps to ``format="json"``.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      compatibility shims; when no explicit ``response_format`` is supplied,
      they are mapped to ``{"type": "json_object"}``.
    """
    if enable_cot:
        logger.debug("enable_cot=True is not supported for ollama and will be ignored.")
    stream = True if kwargs.get("stream") else False

    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens is not None:
        options = kwargs.get("options")
        if options is None:
            kwargs["options"] = {"num_predict": max_tokens}
        elif isinstance(options, Mapping):
            if options.get("num_predict") is None:
                kwargs["options"] = {**options, "num_predict": max_tokens}
        elif isinstance(options, ollama.Options) and options.num_predict is None:
            kwargs["options"] = options.model_copy(update={"num_predict": max_tokens})
    # Deprecation shims: map legacy boolean flags to response_format only when
    # an explicit response_format was not supplied by the caller.
    keyword_extraction = kwargs.pop("keyword_extraction", False)
    entity_extraction = kwargs.pop("entity_extraction", False)
    if kwargs.get("response_format") is None:
        if entity_extraction:
            warnings.warn(
                "_ollama_model_if_cache(entity_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["response_format"] = {"type": "json_object"}
        elif keyword_extraction:
            warnings.warn(
                "_ollama_model_if_cache(keyword_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["response_format"] = {"type": "json_object"}

    _normalize_ollama_response_format(kwargs)

    # `think` (OllamaLLMOptions) travels in with the rest of the generation
    # options, but Ollama's chat() takes it as its own top-level argument,
    # not a key inside `options` -- lift it out here rather than at every
    # call site. Absent entirely (e.g. the embedding options dict, which has
    # no `think` field) leaves thinking at the model's own default.
    options = kwargs.get("options")
    ensure_think_supported(options)
    if isinstance(options, dict) and "think" in options:
        # Read without mutating -- options can be the same dict object
        # reused across every call for a role's lifetime (library callers
        # pass it once via llm_model_kwargs), so popping from it here would
        # only lift `think` out on the first call and silently lose it on
        # every call after that.
        kwargs["think"] = options["think"]
        kwargs["options"] = {k: v for k, v in options.items() if k != "think"}

    host = kwargs.pop("host", None)
    request_timeout = kwargs.pop("timeout", None)
    # <= 0 or unset: None, which is the Ollama client's own default.
    timeout = provider_timeout(request_timeout)
    hashing_kv = kwargs.pop("hashing_kv", None)
    api_key = kwargs.pop("api_key", None)
    # fallback to environment variable when not provided explicitly
    if not api_key:
        api_key = os.getenv("OLLAMA_API_KEY")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"LightRAG/{__api_version__}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    host = _coerce_host_for_cloud_model(host, model)

    ollama_client = ollama.AsyncClient(host=host, timeout=timeout, headers=headers)
    # This function closes the client on every exit except a successful stream
    # setup, which hands it to the returned ManagedAsyncStream; its cleanup
    # closes the stream and the client.
    stream_owns_client = False
    try:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages)
        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if image_inputs:
            from lightrag.llm._vision_utils import normalize_image_inputs

            normalized_images = normalize_image_inputs(image_inputs)
            user_message["images"] = [img.base64_str for img in normalized_images]
        messages.append(user_message)

        response = await ollama_client.chat(model=model, messages=messages, **kwargs)
        if stream:

            async def _cleanup() -> None:
                try:
                    if response is not None:
                        aclose = getattr(response, "aclose", None)
                        if callable(aclose):
                            try:
                                await aclose()
                            except Exception as close_error:
                                logger.warning(
                                    f"Failed to close Ollama stream: {close_error}"
                                )
                finally:
                    try:
                        await ollama_client._client.aclose()
                        logger.debug("Successfully closed Ollama client for streaming")
                    except Exception as close_error:
                        logger.warning(f"Failed to close Ollama client: {close_error}")

            close_resources = make_once_async_closer(_cleanup)

            # The SDK sends the request on the stream's first read, after this
            # decorated call has returned. Retry that read with the
            # decorator's policy; fix the 429 budget now, while the role's
            # timeout is in context, not in the task that reads the stream.
            budget = llm_call_rate_limit_budget(hashing_kv, request_timeout)
            stream_policy = _ollama_retry(lambda _state: budget)
            stream_retry = _ollama_model_if_cache.retry.copy(
                wait=stream_policy.wait, stop=stream_policy.stop
            )

            async def read_first_chunk():
                nonlocal response
                # Do not reuse an iterator after its request has failed.
                current_response, response = response, None
                if current_response is None:
                    current_response = await ollama_client.chat(
                        model=model, messages=messages, **kwargs
                    )
                iterator = aiter(current_response)
                try:
                    first_chunk = await anext(iterator, None)
                except BaseException:
                    aclose = getattr(iterator, "aclose", None)
                    if callable(aclose):
                        try:
                            await aclose()
                        except Exception as close_error:
                            logger.warning(
                                f"Failed to close Ollama stream after failed first "
                                f"read: {close_error}"
                            )
                    raise
                response = iterator
                return first_chunk

            async def inner():
                usage_counts = None
                try:
                    chunk = await stream_retry(read_first_chunk)
                    # Once a chunk arrives, another request could repeat output.
                    while chunk is not None:
                        if token_tracker:
                            # The terminal chunk (done=true) is the one carrying
                            # the counters; earlier chunks have none. Keep the
                            # last set seen rather than assuming which chunk it
                            # is. Guarded so an untracked stream does not pay
                            # the lookup once per token.
                            chunk_usage = _ollama_usage_counts(chunk)
                            if chunk_usage is not None:
                                usage_counts = chunk_usage
                        message = chunk["message"]
                        if chunk.get("done_reason") == "length":
                            # The terminal chunk can carry only the reason, no text.
                            yield TruncatedResponse(message.get("content") or "")
                        else:
                            yield message["content"]
                        chunk = await anext(response, None)
                    # After the loop, inside the try: a consumer that
                    # disconnects mid-stream (GeneratorExit) is not billed,
                    # matching the OpenAI binding. The Gemini binding accounts
                    # in a `finally` and does bill a disconnect; the two
                    # upstream bindings already disagree, and this follows the
                    # one whose usage semantics this file otherwise mirrors.
                    if token_tracker and usage_counts is not None:
                        token_tracker.add_usage(usage_counts)
                        logger.debug(f"Streaming token usage: {usage_counts}")
                    elif token_tracker:
                        logger.debug("No usage information in Ollama stream response")
                except Exception as e:
                    logger.error(f"Error in stream response: {str(e)}")
                    raise
                finally:
                    await close_resources()

            stream_owns_client = True
            return ManagedAsyncStream(inner(), close_resources)
        else:
            model_response = response["message"]["content"]

            # Account before the truncation checks below: the request burned
            # its budget whether or not the output turned out to be usable, and
            # the empty-and-cut-off case that raises is exactly the one that
            # spent it. Matches the OpenAI binding, which counts usage before
            # its own empty-response validation.
            if token_tracker:
                usage_counts = _ollama_usage_counts(response)
                if usage_counts is not None:
                    token_tracker.add_usage(usage_counts)
                else:
                    logger.debug("No usage information in Ollama response")

            """
            If the model also wraps its thoughts in a specific tag,
            this information is not needed for the final
            response and can simply be trimmed.
            """

            # Flag token-limit truncation (done_reason == "length", num_predict
            # exhausted) so the cache layer skips persisting partial output.
            # .get works on both the raw dict (ollama<0.4) and the
            # SubscriptableBaseModel ChatResponse (ollama>=0.4); a missing key
            # returns None and keeps the previous cache-everything behavior.
            if response.get("done_reason") == "length":
                if not model_response or not model_response.strip():
                    # Empty AND cut off: nothing was generated at all, which is
                    # structurally broken rather than merely short. Returning ""
                    # here indexed an empty knowledge graph and still reported
                    # the document PROCESSED (seen with
                    # thinking models burning the whole num_predict budget on
                    # the reasoning trace). Raise like the OpenAI binding does,
                    # so the document ends FAILED and stays retryable.
                    #
                    # Deliberately NOT added to the @retry set: unlike the
                    # OpenAI check — which also covers non-deterministic
                    # empty-content modes — this fires only on the token limit,
                    # and re-running the same prompt against the same budget
                    # would just burn three calls before failing anyway.
                    thinking = _response_message_field(response, "thinking") or ""
                    diagnostics = format_response_diagnostics(
                        done_reason="length",
                        eval_count=response.get("eval_count"),
                        prompt_eval_count=response.get("prompt_eval_count"),
                        thinking_len=len(thinking.strip()),
                    )
                    hint = empty_length_truncated_hint(
                        "consider raising OLLAMA_LLM_NUM_PREDICT or disabling "
                        "thinking mode",
                        reasoning_consumed_budget=bool(thinking.strip()),
                    )
                    error_message = (
                        f"Received empty content from Ollama API "
                        f"({diagnostics}): {hint}"
                    )
                    logger.error(error_message)
                    raise InvalidResponseError(error_message)
                logger.warning(
                    "Ollama response truncated by token limit "
                    f"(done_reason=length, content_len={len(model_response)}), returning partial content"
                )
                model_response = TruncatedResponse(model_response)

            return model_response
    finally:
        if not stream_owns_client:
            try:
                await ollama_client._client.aclose()
                logger.debug("Successfully closed Ollama client")
            except Exception as close_error:
                logger.warning(f"Failed to close Ollama client: {close_error}")


async def ollama_model_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    keyword_extraction=False,
    entity_extraction=False,
    token_tracker: Any | None = None,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    apply_llm_timeout(kwargs)
    # Forward legacy extraction flags as kwargs so _ollama_model_if_cache can
    # emit a single DeprecationWarning with the correct stack frame.
    if keyword_extraction:
        kwargs.setdefault("keyword_extraction", True)
    if entity_extraction:
        kwargs.setdefault("entity_extraction", True)
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]
    # Declared and forwarded by name rather than left to ride in **kwargs: this
    # is the entry point the API server binds and the one library users read,
    # so the parameter has to be visible in its signature. The OpenAI binding's
    # wrappers do the same.
    return await _ollama_model_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        token_tracker=token_tracker,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(
    embedding_dim=1024,
    max_token_size=8192,
    model_name="bge-m3:latest",
    supports_asymmetric=True,
)
@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    # Transport errors: see _RETRYABLE_OLLAMA_TRANSPORT_ERRORS. Its
    # httpx.TimeoutException member fires on the client ``timeout``, which
    # defaults to LightRAG's embedding timeout inside a LightRAG call. With
    # none set (0, or outside a LightRAG call) the outer embedding worker's
    # ``wait_for`` is the only deadline, and it cancels this whole retry loop
    # rather than one attempt.
    # ollama.ResponseError(5xx / 429): see _is_retryable_ollama_response_error.
    retry=(
        retry_if_exception_type(_RETRYABLE_OLLAMA_TRANSPORT_ERRORS)
        | retry_if_exception(_is_retryable_ollama_response_error)
    ),
    # Surface the last attempt's own error (e.g. "... EOF (status code: 500)")
    # instead of an opaque tenacity.RetryError in the document's error_msg.
    reraise=True,
)
async def ollama_embed(
    texts: list[str],
    embed_model: str = "bge-m3:latest",
    max_token_size: int | None = None,
    context: str = "document",
    query_prefix: str | None = None,
    document_prefix: str | None = None,
    embedding_dim: int | None = None,
    token_tracker: Any | None = None,
    **kwargs,
) -> np.ndarray:
    """Generate embeddings using Ollama's API.

    Args:
        texts: List of texts to embed.
        embed_model: The Ollama embedding model to use. Default is "bge-m3:latest".
        max_token_size: Maximum tokens per text. This parameter is automatically
            injected by the EmbeddingFunc wrapper when the underlying function
            signature supports it (via inspect.signature check). Ollama will
            automatically truncate texts exceeding the model's context length
            (num_ctx), so no client-side truncation is needed.
        context: The embedding context - "query" for search queries, "document" for indexed content.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper
            when supports_asymmetric=True. Default is "document".
        query_prefix: Optional prefix to prepend to texts when context="query" (e.g., "search_query: ").
        document_prefix: Optional prefix to prepend to texts when context="document" (e.g., "search_document: ").
        embedding_dim: Optional target dimension. When set, forwarded to Ollama's
            embed API so the model actually returns a vector of that size. New
            named parameters are appended after the existing ones rather than
            inserted among them, so positional callers stay unaffected.
        token_tracker: Optional token usage tracker, as on the LLM path. Ollama
            reports ``prompt_eval_count`` for an embed call and no
            ``eval_count``, so a tracked embedding contributes prompt tokens
            only.
        **kwargs: Additional arguments passed to the Ollama client. A
            ``timeout`` (seconds) here is the client's request timeout; without
            one, LightRAG's ``default_embedding_timeout`` applies inside a
            LightRAG embedding call. 0 or a negative value, or no timeout
            outside one, keeps the Ollama client's default.

    Returns:
        A numpy array of embeddings, one per input text.

    Note:
        - Ollama API automatically truncates texts exceeding the model's context length
        - The max_token_size parameter is received but not used for client-side truncation
    """
    # Apply context-based prefixes if provided
    if context == "query" and query_prefix:
        texts = [query_prefix + text for text in texts]
    elif context == "document" and document_prefix:
        texts = [document_prefix + text for text in texts]

    # Note: max_token_size is received but not used for client-side truncation.
    # Ollama API handles truncation automatically based on the model's num_ctx setting.
    _ = max_token_size  # Acknowledge parameter to avoid unused variable warning
    api_key = kwargs.pop("api_key", None)
    if not api_key:
        api_key = os.getenv("OLLAMA_API_KEY")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"LightRAG/{__api_version__}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    host = kwargs.pop("host", None)
    timeout = embedding_timeout(kwargs.pop("timeout", None))

    host = _coerce_host_for_cloud_model(host, embed_model)

    ollama_client = ollama.AsyncClient(host=host, timeout=timeout, headers=headers)
    try:
        options = kwargs.pop("options", {})
        embed_kwargs = {"model": embed_model, "input": texts, "options": options}
        # mirrors lightrag/llm/openai.py's api_params["dimensions"] handling
        if embedding_dim is not None:
            embed_kwargs["dimensions"] = embedding_dim
        data = await ollama_client.embed(**embed_kwargs)
        usage_counts = _ollama_usage_counts(data)
        if token_tracker and usage_counts is not None:
            token_tracker.add_usage(usage_counts)
        # For the embedding token counter check; a no-op unless one is running.
        if usage_counts is not None:
            report_embedding_usage(usage_counts.get("prompt_tokens"))
        return np.array(data["embeddings"])
    except Exception as e:
        logger.error(f"Error in ollama_embed: {str(e)}")
        raise
    finally:
        try:
            await ollama_client._client.aclose()
            logger.debug("Successfully closed Ollama client after embed")
        except Exception as close_error:
            logger.warning(f"Failed to close Ollama client after embed: {close_error}")
