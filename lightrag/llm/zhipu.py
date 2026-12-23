import asyncio
import os
import sys
import threading
import warnings
from collections.abc import Mapping
from ..utils import verbose_debug

if sys.version_info < (3, 9):
    pass
else:
    pass
import pipmaster as pm  # Pipmaster for dynamic library install

# install specific modules
if not pm.is_installed("zai-sdk"):
    pm.install("zai-sdk")

from tenacity import (
    retry,
    wait_exponential,
    retry_if_exception,
)

from lightrag.exceptions import (
    ContentPolicyViolationError,
    EmptyTruncatedResponseError,
)
from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm._rate_limit_retry import (
    RateLimitAwareRetry,
    complete_rate_limit_budget,
    embedding_rate_limit_budget,
    retry_after_from_headers,
)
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

import numpy as np
from typing import Any, Union, List, Optional, Dict

# The most cost/performance balance model in glm-4 series
ZHIPU_DEFAULT_MODEL = "glm-4-flashx"


class InvalidResponseError(Exception):
    """A Zhipu completion that carried no usable content.

    Declared per binding, as in ``lightrag.llm.anthropic`` / ``gemini`` /
    ``ollama``, so importing one binding never drags in another's setup.

    Deliberately absent from the retry predicate below, so a malformed
    successful response fails after ONE request here, as in anthropic and
    ollama. The one exception is the ``TransientZhipuResponseError``
    subclass, which the predicate does match.
    """

    pass


class TransientZhipuResponseError(InvalidResponseError):
    """A completion Zhipu ended with ``finish_reason="network_error"``.

    Zhipu documents that value as a model inference fault (模型推理异常),
    not a verdict on the content, so unlike its parent this one IS matched
    by the retry predicate: a fresh attempt can succeed. Any text it carried
    is the tail of an interrupted generation and is never returned.
    """


def _build_client(client_cls, api_key: Optional[str]):
    """Build a zai-sdk client whose retries are owned by the tenacity decorators.

    zai-sdk reads ZAI_* variables; the old zhipuai ones are still honored.
    ``max_retries=0`` turns off the SDK's own retry loop, which would otherwise
    multiply with the decorators (3 SDK attempts per decorator attempt).
    """
    kwargs = {"max_retries": 0}
    api_key = (
        api_key or os.environ.get("ZAI_API_KEY") or os.environ.get("ZHIPUAI_API_KEY")
    )
    if api_key:
        kwargs["api_key"] = api_key
    if not os.environ.get("ZAI_BASE_URL"):
        base_url = os.environ.get("ZHIPUAI_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url
    return client_cls(**kwargs)


# The statuses zai-sdk's own ``_should_retry`` retries; with that loop turned
# off (see _build_client) the decorators have to cover them: 408 request
# timeout, 409 lock timeout, 429 rate limit, and every 5xx.
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


def _is_retryable_zhipu_error(error: BaseException) -> bool:
    """tenacity predicate: retry zai-sdk connection errors, transient statuses
    and ``network_error`` completions (``TransientZhipuResponseError``).

    zai-sdk raises its own exception types, never openai's. ``APITimeoutError``
    subclasses ``APIConnectionError``; ``APIConnectionError`` is exported only
    from ``zai.core._errors``, not from ``zai.core``.
    """
    if isinstance(error, TransientZhipuResponseError):
        return True
    try:
        from zai.core._errors import APIConnectionError, APIStatusError
    except ImportError:
        return False
    if isinstance(error, APIConnectionError):
        return True
    if isinstance(error, APIStatusError):
        status_code = getattr(error, "status_code", None)
        return isinstance(status_code, int) and (
            status_code in _RETRYABLE_STATUS_CODES or status_code >= 500
        )
    return False


def _zhipu_error_code(error: BaseException) -> str | None:
    """The business code of a zai-sdk status error, or None.

    zai-sdk raises its own ``APIStatusError`` (``APIRequestFailedError`` for a
    400, ``APIReachLimitError`` for a 429) that carries ``.status_code`` and
    ``.response`` but no ``.body`` / ``.code``, so the provider's code is read
    from the raw HTTP response body. A body that is absent, non-JSON or not the
    documented ``{"error": {"code": ...}}`` envelope has no code. ``str(code)``
    also matches a numeric code an SDK version might hand back.
    """
    try:
        from zai.core._errors import APIStatusError
    except ImportError:
        return None
    if not isinstance(error, APIStatusError):
        return None
    response = getattr(error, "response", None)
    if response is None:
        return None
    try:
        body = response.json()
    except (AttributeError, ValueError):
        return None
    if not isinstance(body, dict):
        return None
    error_body = body.get("error")
    if not isinstance(error_body, dict) or error_body.get("code") is None:
        return None
    return str(error_body.get("code"))


# Zhipu's content-safety verdict code. A flagged request is answered with
# HTTP 400 and ``{"error": {"code": "1301", ...}}``; the code is a STRING in
# the provider's envelope.
_ZHIPU_CONTENT_SENSITIVE_CODE = "1301"


def _is_zhipu_content_policy_error(error: BaseException) -> bool:
    """Report whether a zai-sdk status error is Zhipu's content-safety verdict."""
    return _zhipu_error_code(error) == _ZHIPU_CONTENT_SENSITIVE_CODE


# Zhipu answers its quota and plan stops with HTTP 429 as well, told apart by
# the business code (docs.bigmodel.cn/cn/api/api-code, docs.z.ai/api-reference/
# api-code). Only 1302 (rate limit reached) and 1305 (model overloaded) clear
# within a provider window. The others -- 1113 (account in arrears), 1308-1321
# (usage limits that reset in hours or days, expired or restricted plans) --
# do not, so they keep the transient schedule instead of waiting out the
# window. A 429 with no Zhipu code (a gateway in front) is a throttle.
_ZHIPU_THROUGHPUT_429_CODES = frozenset({"1302", "1305"})


def _is_zhipu_rate_limit_error(error: BaseException) -> bool:
    """A throughput 429: retried on the shared 429 schedule."""
    if getattr(error, "status_code", None) != 429:
        return False
    if not _is_retryable_zhipu_error(error):
        return False
    code = _zhipu_error_code(error)
    return code is None or code in _ZHIPU_THROUGHPUT_429_CODES


def _zhipu_retry_after(error: BaseException) -> float | None:
    """The ``Retry-After`` hint of a zai-sdk status error, in seconds."""
    return retry_after_from_headers(
        getattr(getattr(error, "response", None), "headers", None)
    )


# A throughput 429 is waited out within the timeout the call's queue was sized
# from (the shared schedule in lightrag.llm._rate_limit_retry); every other
# retryable error gets three attempts.
_COMPLETE_RETRY = RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=10),
    complete_rate_limit_budget,
    is_rate_limit=_is_zhipu_rate_limit_error,
    retry_after=_zhipu_retry_after,
)
_EMBED_RETRY = RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=60),
    embedding_rate_limit_budget,
    is_rate_limit=_is_zhipu_rate_limit_error,
    retry_after=_zhipu_retry_after,
)


@retry(
    stop=_COMPLETE_RETRY.stop,
    wait=_COMPLETE_RETRY.wait,
    retry=retry_if_exception(_is_retryable_zhipu_error),
    reraise=True,
)
async def zhipu_complete_if_cache(
    prompt: Union[str, List[Dict[str, str]]],
    model: str = ZHIPU_DEFAULT_MODEL,
    api_key: Optional[str] = None,
    system_prompt: Optional[str] = None,
    history_messages: List[Dict[str, str]] = [],
    enable_cot: bool = False,  # LightRAG output switch: include reasoning_content as <think>...</think>
    thinking: Optional[
        Dict[str, object]
    ] = None,  # Zhipu request param: use {"type": "enabled"} to enable thinking
    token_tracker: Any | None = None,
    **kwargs,
) -> str:
    """Call Zhipu chat completions with optional official thinking support.

    Parameter roles:
    - `thinking`: forwarded to the Zhipu API as-is. To enable thinking output,
      pass a config such as `{"type": "enabled"}`.
    - `enable_cot`: LightRAG-only formatting switch. When True and the API
      returns `reasoning_content` alongside non-empty `content`, it is
      prepended to the final string as `<think>...</think>`. A reasoning-only
      response with empty `content` is still rejected as empty.
    - `response_format`: forwarded as Zhipu's OpenAI-compatible structured
      output parameter when supplied by callers.
    - `token_tracker`: optional token usage tracker, including any reported
      cached prompt tokens, recorded from the response's `usage` field.
    - Deprecated `keyword_extraction` and `entity_extraction` booleans are
      compatibility shims; when no explicit `response_format` is supplied,
      they are mapped to `{"type": "json_object"}`.
    """
    # dynamically load ZhipuAI
    try:
        from zai import ZhipuAiClient
    except ImportError:
        raise ImportError("Please install zai-sdk before initialize zhipuai backend.")

    messages = []

    if not system_prompt:
        system_prompt = "You are a helpful assistant. Note that sensitive words in the content should be replaced with ***"

    # Add system prompt if provided
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    # Add debug logging
    logger.debug("===== Query Input to LLM =====")
    logger.debug(f"Query: {prompt}")
    verbose_debug(f"System prompt: {system_prompt}")

    # Deprecation shims: map legacy extraction booleans to response_format only
    # when an explicit response_format was not supplied by the caller. The
    # legacy path also forces enable_cot=False so reasoning_content cannot
    # corrupt the JSON payload expected by callers relying on it.
    keyword_extraction = kwargs.pop("keyword_extraction", False)
    entity_extraction = kwargs.pop("entity_extraction", False)
    if kwargs.get("response_format") is None:
        if entity_extraction:
            warnings.warn(
                "zhipu_complete_if_cache(entity_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["response_format"] = {"type": "json_object"}
            enable_cot = False
        elif keyword_extraction:
            warnings.warn(
                "zhipu_complete_if_cache(keyword_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["response_format"] = {"type": "json_object"}
            enable_cot = False

    # Structured output and COT are mutually exclusive here because
    # reasoning_content would corrupt the JSON payload expected by callers.
    if kwargs.get("response_format") is not None:
        enable_cot = False

    # <= 0 or unset means the SDK default. zai-sdk reads an explicit
    # timeout=None as "no timeout at all", so it is only passed when set.
    if "timeout" in kwargs:
        timeout = provider_timeout(kwargs.pop("timeout"))
        if timeout is not None:
            kwargs["timeout"] = timeout

    # Remove unsupported kwargs
    kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ["hashing_kv", "keyword_extraction", "entity_extraction"]
    }

    # Streaming is not implemented here, but the query pipeline always passes
    # `stream`; with stream=True zai-sdk returns a Stream that has no
    # `.choices`. Drop it and complete without streaming.
    if kwargs.pop("stream", None):
        logger.warning(
            "zhipu_complete_if_cache: streaming is not supported by this "
            "binding; completing the request without streaming"
        )
    # `thinking` is an official Zhipu request field. Example:
    # {"type": "enabled"} enables reasoning output on supported models.
    if thinking is not None:
        kwargs["thinking"] = thinking

    # ZhipuAI's client wraps a synchronous httpx.Client, not an async one --
    # calling it directly here would block the whole event loop for the
    # duration of the HTTP request, stalling every other concurrent task
    # (other LLM calls, embeddings, storage I/O) sharing the loop.
    #
    # Cancelling this await (e.g. an outer execution timeout) only cancels
    # the asyncio wrapper: CPython cannot forcibly stop a running thread, so
    # the HTTP call keeps running in the background until it finishes on its
    # own. This is an inherent limit of bridging a synchronous SDK through
    # asyncio.to_thread, not something fixable at this call site.
    def complete():
        with _build_client(ZhipuAiClient, api_key) as client:
            return client.chat.completions.create(
                model=model, messages=messages, **kwargs
            )

    try:
        response = await asyncio.to_thread(complete)
    except asyncio.CancelledError:
        logger.warning(
            "zhipu_complete_if_cache: cancelled while awaiting the SDK call; "
            "the request keeps running in the background thread until it "
            "completes on its own"
        )
        raise
    except Exception as error:
        # A moderation verdict arrives as an HTTP 400 body code, not a
        # finish_reason. Classify it so the non-retryable type reaches
        # doc_status; every other SDK error keeps its own type and retry
        # behaviour (the predicate above retries only transient ones).
        if _is_zhipu_content_policy_error(error):
            error_message = (
                "Content policy violation (Zhipu moderation rejected the "
                f"request, code {_ZHIPU_CONTENT_SENSITIVE_CODE}): {error}"
            )
            logger.error(error_message)
            raise ContentPolicyViolationError(error_message) from error
        raise

    # Record usage before extracting content: the API call is already billed
    # and response.usage is already populated at this point, regardless of
    # whether the response has a usable choice below.
    if token_tracker and getattr(response, "usage", None):
        token_counts = {
            "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
            "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            "total_tokens": getattr(response.usage, "total_tokens", 0),
        }
        details = getattr(response.usage, "prompt_tokens_details", None)
        cached_tokens = getattr(details, "cached_tokens", None)
        if cached_tokens is not None:
            token_counts["cached_prompt_tokens"] = cached_tokens
        token_tracker.add_usage(token_counts)

    if not response.choices:
        error_message = (
            "Invalid response from Zhipu API: the completion carried no choices"
        )
        logger.error(error_message)
        raise InvalidResponseError(error_message)
    choice = response.choices[0]
    message = choice.message
    if message is None:
        error_message = (
            "Invalid response from Zhipu API: the completion carried no message"
        )
        logger.error(error_message)
        raise InvalidResponseError(error_message)
    content = message.content or ""
    reasoning_content = getattr(message, "reasoning_content", "") or ""
    finish_reason = getattr(choice, "finish_reason", None)

    # Zhipu reports moderation as finish_reason="sensitive" (the streaming
    # shape carries an empty delta). A policy stop is not truncation: flagged
    # partial text must never be returned or cached as a complete answer.
    if finish_reason == "sensitive":
        error_message = (
            "Zhipu response stopped by provider content moderation "
            f"(finish_reason=sensitive, content_len={len(content)})"
        )
        logger.error(error_message)
        raise ContentPolicyViolationError(error_message)
    if finish_reason == "network_error":
        error_message = (
            "Zhipu response interrupted by a model inference fault "
            f"(finish_reason=network_error, content_len={len(content)}); retrying"
        )
        logger.warning(error_message)
        raise TransientZhipuResponseError(error_message)

    if not content.strip():
        # An empty completion silently loses the chunk's knowledge: the caller
        # would index no entities, cache "", and still report the document
        # PROCESSED. Validate before prepending <think> so enable_cot=True
        # cannot turn a reasoning-only completion into a non-empty response.
        # The finish reason picks the type, and the type picks the retry
        # policy: token-limit exhaustion is deterministic for a given prompt
        # and output budget, so it fails once instead of re-buying the same
        # full-budget generation.
        reasoning_len = len(reasoning_content.strip())
        diagnostics = format_response_diagnostics(
            finish_reason=finish_reason,
            content_len=len(content),
            reasoning_content_len=reasoning_len,
        )
        if finish_reason == "length":
            hint = empty_length_truncated_hint(
                "consider raising max_tokens or disabling thinking mode",
                reasoning_consumed_budget=bool(reasoning_len),
            )
            error_message = (
                f"Received empty content from Zhipu API ({diagnostics}): {hint}"
            )
            logger.error(error_message)
            raise EmptyTruncatedResponseError(error_message)
        if reasoning_len:
            hint = (
                "model returned reasoning-only output; "
                "consider disabling thinking mode for this role"
            )
        else:
            hint = "model produced no output"
        error_message = f"Received empty content from Zhipu API ({diagnostics}): {hint}"
        logger.error(error_message)
        raise InvalidResponseError(error_message)

    if enable_cot and reasoning_content.strip():
        content = f"<think>{reasoning_content}</think>{content}"

    if finish_reason == "length":
        return TruncatedResponse(content)
    return content


def _clean_model_name(value: object) -> str | None:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return None


def _resolve_zhipu_model(kwargs: dict[str, Any]) -> str:
    explicit = _clean_model_name(kwargs.pop("model", None))
    if explicit:
        return explicit
    global_config = getattr(kwargs.get("hashing_kv"), "global_config", None)
    if isinstance(global_config, Mapping):
        configured = _clean_model_name(global_config.get("llm_model_name"))
        if configured:
            return configured
    return ZHIPU_DEFAULT_MODEL


async def zhipu_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    keyword_extraction=False,
    entity_extraction=False,
    enable_cot: bool = False,
    **kwargs,
):
    """Zhipu completion wrapper with LightRAG structured-output shims.

    Model selection: an explicit non-blank ``model`` kwarg wins, then
    ``hashing_kv.global_config["llm_model_name"]``, then
    ``ZHIPU_DEFAULT_MODEL``. Under ``LightRAG`` the second always exists, so
    set ``llm_model_name`` to a Zhipu model ID: its default ``"gpt-4o-mini"``
    is sent to Zhipu as is and rejected there.

    Structured output note:
    - This adapter accepts OpenAI-style ``response_format`` and forwards it to
      Zhipu's compatible chat-completions API.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      compatibility shims; when no explicit ``response_format`` is supplied,
      they are mapped to ``{"type": "json_object"}``.
    """
    apply_llm_timeout(kwargs)
    # Pop legacy extraction flags from kwargs to avoid passing them downstream.
    keyword_extraction = kwargs.pop("keyword_extraction", keyword_extraction)
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)

    # Deprecation shims: map legacy boolean flags to response_format only when
    # an explicit response_format was not supplied by the caller. The legacy
    # path also forces enable_cot=False so that reasoning_content cannot
    # corrupt the JSON payload expected by callers that were relying on it.
    if kwargs.get("response_format") is None:
        if entity_extraction:
            warnings.warn(
                "zhipu_complete(entity_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["response_format"] = {"type": "json_object"}
            enable_cot = False
        elif keyword_extraction:
            warnings.warn(
                "zhipu_complete(keyword_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["response_format"] = {"type": "json_object"}
            enable_cot = False

    model = _resolve_zhipu_model(kwargs)
    return await zhipu_complete_if_cache(
        prompt=prompt,
        model=model,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(
    embedding_dim=1024, max_token_size=8192, model_name="embedding-3"
)
@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    retry=retry_if_exception(_is_retryable_zhipu_error),
    reraise=True,
)
async def zhipu_embedding(
    texts: list[str],
    model: str = "embedding-3",
    api_key: str = None,
    embedding_dim: int | None = None,
    **kwargs,
) -> np.ndarray:
    # dynamically load ZhipuAI
    try:
        from zai import ZhipuAiClient
    except ImportError:
        raise ImportError("Please install zai-sdk before initialize zhipuai backend.")
    # Convert single text to list if needed
    if isinstance(texts, str):
        texts = [texts]

    # A ``timeout`` kwarg wins; otherwise LightRAG's embedding timeout applies
    # inside a LightRAG call. zai-sdk reads an explicit timeout=None as "no
    # timeout at all", so it is only passed when set.
    timeout = embedding_timeout(kwargs.pop("timeout", None))
    if timeout is not None:
        kwargs["timeout"] = timeout

    cancelled = threading.Event()

    def embed():
        # Keep the client alive through the in-flight request, including when
        # the outer await is cancelled. Stop before sending any remaining texts.
        with _build_client(ZhipuAiClient, api_key) as client:
            embeddings = []
            prompt_tokens: list[int] = []
            for text in texts:
                if cancelled.is_set():
                    break
                try:
                    request_kwargs = dict(kwargs)
                    if embedding_dim is not None:
                        request_kwargs["dimensions"] = embedding_dim
                    response = client.embeddings.create(
                        model=model,
                        input=[text],
                        **request_kwargs,
                    )
                except Exception as e:
                    # Preserve SDK exception types for the retry decorator.
                    if _is_retryable_zhipu_error(e):
                        raise
                    raise Exception(
                        f"Error calling ChatGLM Embedding API: {str(e)}"
                    ) from e
                rows = getattr(response, "data", None)
                if not rows:
                    # A gateway can answer 200 with an error body and no ``data``.
                    error = getattr(response, "error", None)
                    raise ValueError(
                        "Zhipu API returned no embeddings"
                        + (f": {error}" if error else "")
                    )
                embeddings.append(rows[0].embedding)
                reported = getattr(
                    getattr(response, "usage", None), "prompt_tokens", None
                )
                if isinstance(reported, int):
                    prompt_tokens.append(reported)
            # For the embedding token counter check; a no-op unless one is
            # running. Reported once, and only for a batch whose every text
            # was embedded with usage: the retry decorator repeats the whole
            # batch, so a per-text report would also count the texts of an
            # abandoned attempt. This thread runs in a copy of the caller's
            # context, so the report reaches its collector.
            if len(prompt_tokens) == len(texts):
                report_embedding_usage(sum(prompt_tokens))
            return np.array(embeddings)

    try:
        return await asyncio.to_thread(embed)
    except asyncio.CancelledError:
        cancelled.set()
        raise
