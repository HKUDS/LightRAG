import copy
import inspect
import json
import logging
import re
import time
import warnings

import pipmaster as pm  # Pipmaster for dynamic library install

if not pm.is_installed("aioboto3"):
    pm.install("aioboto3")
import aioboto3
import numpy as np

# botocore is a hard dependency of aioboto3, so this import is always safe.
from botocore.config import Config as BotocoreConfig
from tenacity import (
    retry,
    wait_exponential,
    retry_if_exception,
    retry_if_exception_type,
)

from collections.abc import AsyncIterator
from typing import Any, Union

from lightrag.exceptions import ContentPolicyViolationError
from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm._rate_limit_retry import (
    RateLimitAwareRetry,
    complete_rate_limit_budget,
    embedding_rate_limit_budget,
)
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    embedding_timeout,
    provider_timeout,
    TruncatedResponse,
    empty_length_truncated_hint,
    format_response_diagnostics,
    logger,
    wrap_embedding_func_with_attrs,
)

# Import botocore exceptions for proper exception handling
try:
    from botocore.exceptions import (
        ClientError,
        ConnectionClosedError,
        ConnectionError as BotocoreConnectionError,
        ReadTimeoutError,
    )
except ImportError:
    # If botocore is not installed, define placeholders
    ClientError = Exception
    BotocoreConnectionError = Exception
    ConnectionClosedError = Exception
    ReadTimeoutError = Exception


class BedrockError(Exception):
    """Generic error for issues related to Amazon Bedrock"""


class BedrockRateLimitError(BedrockError):
    """Error for rate limiting and throttling issues"""


class BedrockConnectionError(BedrockError):
    """Error for network and connection issues"""


class BedrockTimeoutError(BedrockError):
    """Error for timeout issues"""


def _normalize_bedrock_endpoint_url(endpoint_url: str | None) -> str | None:
    """Return a usable Bedrock endpoint override or None for SDK defaults."""
    if endpoint_url is None:
        return None

    normalized = endpoint_url.strip()
    if not normalized or normalized == "DEFAULT_BEDROCK_ENDPOINT":
        return None

    return normalized


def _bedrock_client_kwargs(
    region: str | None,
    endpoint_url: str | None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
    timeout: int | None = None,
    sdk_retries: bool = True,
) -> dict:
    """Build kwargs for aioboto3 ``session.client("bedrock-runtime", ...)``.

    ``timeout`` (seconds) maps to botocore ``connect_timeout``/``read_timeout``,
    mirroring how the OpenAI driver applies one scalar timeout to every request
    phase. When None, botocore's defaults (60s each) stay in effect.

    Pass ``sdk_retries=False`` for a call made inside ``@retry``: that decorator
    owns retries, and botocore's own (up to 5 attempts by default) would
    multiply them. A streamed response runs outside ``@retry`` and keeps them.
    """
    client_kwargs: dict = {"region_name": region}
    if endpoint_url is not None:
        client_kwargs["endpoint_url"] = endpoint_url
    if aws_access_key_id:
        client_kwargs["aws_access_key_id"] = aws_access_key_id
    if aws_secret_access_key:
        client_kwargs["aws_secret_access_key"] = aws_secret_access_key
    if aws_session_token:
        client_kwargs["aws_session_token"] = aws_session_token
    config_kwargs: dict = {}
    # <= 0 or unset keeps botocore's defaults (60s each).
    timeout = provider_timeout(timeout)
    if timeout is not None:
        config_kwargs["connect_timeout"] = timeout
        config_kwargs["read_timeout"] = timeout
    if not sdk_retries:
        config_kwargs["retries"] = {"total_max_attempts": 1}
    if config_kwargs:
        client_kwargs["config"] = BotocoreConfig(**config_kwargs)
    return client_kwargs


def _collect_guardrail_actions(node: Any) -> list[str]:
    """Collect every ``action`` value from a Bedrock guardrail trace.

    The assessment shapes differ per policy (topic, content, word,
    sensitive-information), so the walk is structural rather than a list of
    known paths; the caller decides which action values are usable.
    """
    actions: list[str] = []
    if isinstance(node, dict):
        action = node.get("action")
        if isinstance(action, str):
            actions.append(action)
        for value in node.values():
            actions.extend(_collect_guardrail_actions(value))
    elif isinstance(node, list):
        for item in node:
            actions.extend(_collect_guardrail_actions(item))
    return actions


def _guardrail_blocked(actions: list[str]) -> bool:
    """Report whether a ``guardrail_intervened`` trace is a block.

    Assessment actions are ``BLOCKED``, ``ANONYMIZED`` or ``NONE`` (a policy
    that detected nothing to act on, or runs in detect-only mode). Any
    ``BLOCKED`` is a block. Otherwise the intervention is usable masked output
    only when at least one assessment ``ANONYMIZED``; a trace that is absent,
    empty or all ``NONE`` proves nothing and fails closed.
    """
    if "BLOCKED" in actions:
        return True
    return "ANONYMIZED" not in actions


def _content_policy_violation(
    stop_reason: str, actions: list[str] | None = None
) -> ContentPolicyViolationError:
    """Build the non-retryable error for a Bedrock moderation verdict."""
    detail = f"stopReason={stop_reason}"
    if actions is not None:
        detail = f"{detail}, actions={sorted(set(actions))}"
    message = f"Bedrock content moderation rejected the response ({detail})"
    if actions is not None and not actions:
        message += (
            "; no guardrail trace was returned, so a masking (ANONYMIZE) "
            "intervention cannot be told from a block: set "
            'guardrailConfig.trace="enabled" to accept masked responses'
        )
    return ContentPolicyViolationError(message)


def _reasoning_content_stats(reasoning: Any) -> tuple[int, bool]:
    """Return ``(text_len, has_reasoning)`` for a Bedrock ``reasoningContent`` block or delta."""
    if not isinstance(reasoning, dict):
        return 0, False
    text = reasoning.get("text")
    if not isinstance(text, str):
        nested = reasoning.get("reasoningText")
        text = nested.get("text") if isinstance(nested, dict) else None
    if isinstance(text, str) and text:
        return len(text), True
    if reasoning.get("redactedContent"):
        return 0, True
    return 0, False


def _empty_response_error(
    stop_reason: str | None,
    *,
    output_tokens: Any,
    reasoning_len: int,
    has_reasoning: bool = False,
) -> BedrockError:
    """Build and log the diagnostic ``BedrockError`` for an empty completion."""
    diagnostics = format_response_diagnostics(
        stopReason=stop_reason,
        outputTokens=output_tokens,
        reasoning_content_len=reasoning_len,
    )
    reasoning_present = bool(reasoning_len) or has_reasoning
    if stop_reason == "model_context_window_exceeded":
        hint = "shorten the input or use a model with a larger context window"
    elif stop_reason == "max_tokens":
        hint = empty_length_truncated_hint(
            "consider raising BEDROCK_LLM_MAX_TOKENS or disabling thinking mode",
            reasoning_consumed_budget=reasoning_present,
        )
    elif reasoning_present:
        hint = (
            "model returned reasoning-only output (reasoning blocks "
            "are discarded on this path); consider disabling "
            "thinking mode for this role"
        )
    else:
        hint = "model produced no output"
    error_message = f"Received empty content from Bedrock API ({diagnostics}): {hint}"
    logger.error(error_message)
    return BedrockError(error_message)


def _handle_bedrock_exception(e: Exception, operation: str = "Bedrock API") -> None:
    """Convert AWS Bedrock exceptions to appropriate custom exceptions.

    Args:
        e: The exception to handle
        operation: Description of the operation for error messages

    Raises:
        BedrockRateLimitError: For rate limiting and throttling issues (retryable)
        BedrockConnectionError: For network and server issues (retryable)
        BedrockTimeoutError: For timeout issues (retryable)
        ContentPolicyViolationError: For provider moderation verdicts
            (non-retryable), re-raised unchanged
        BedrockError: For validation and other non-retryable errors
    """
    error_message = str(e)

    # Handle botocore ClientError with specific error codes
    if isinstance(e, ClientError):
        error_code = e.response.get("Error", {}).get("Code", "")
        error_msg = e.response.get("Error", {}).get("Message", error_message)

        # Rate limiting and throttling errors (retryable)
        if error_code in [
            "ThrottlingException",
            "ProvisionedThroughputExceededException",
        ]:
            logging.error(f"{operation} rate limit error: {error_msg}")
            raise BedrockRateLimitError(f"Rate limit error: {error_msg}")

        # Server errors (retryable)
        elif error_code in ["ServiceUnavailableException", "InternalServerException"]:
            logging.error(f"{operation} connection error: {error_msg}")
            raise BedrockConnectionError(f"Service error: {error_msg}")

        # Any other 429 (ModelNotReadyException, ...): botocore retries every
        # 429, so a call that turns its retries off must retry these here.
        elif e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 429:
            logging.error(f"{operation} rate limit error: {error_msg}")
            raise BedrockRateLimitError(f"Rate limit error: {error_msg}")

        # Check for 5xx HTTP status codes (retryable)
        elif e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) >= 500:
            logging.error(f"{operation} server error: {error_msg}")
            raise BedrockConnectionError(f"Server error: {error_msg}")

        # Validation and other client errors (non-retryable)
        else:
            logging.error(f"{operation} client error: {error_msg}")
            raise BedrockError(f"Client error: {error_msg}")

    # Connection errors (retryable). ConnectionClosedError (raised when the
    # server drops the connection mid-request, after botocore's own retries
    # are spent) subclasses HTTPClientError, not botocore's ConnectionError,
    # so it is checked for explicitly here rather than falling through to the
    # generic, non-retryable branch below. A streamed response only gets the
    # type: its generator runs outside @retry, so it is not retried.
    elif isinstance(e, (BotocoreConnectionError, ConnectionClosedError)):
        logging.error(f"{operation} connection error: {error_message}")
        raise BedrockConnectionError(f"Connection error: {error_message}")

    # Timeout errors (retryable)
    elif isinstance(e, (ReadTimeoutError, TimeoutError)):
        logging.error(f"{operation} timeout error: {error_message}")
        raise BedrockTimeoutError(f"Timeout error: {error_message}")

    # Custom Bedrock errors (already properly typed)
    elif isinstance(
        e,
        (
            BedrockRateLimitError,
            BedrockConnectionError,
            BedrockTimeoutError,
            BedrockError,
            ContentPolicyViolationError,
        ),
    ):
        raise

    # Unknown errors (non-retryable)
    else:
        logging.error(f"{operation} unexpected error: {error_message}")
        raise BedrockError(f"Unexpected error: {error_message}")


def _converse_usage_counts(usage: dict[str, Any]) -> dict[str, int]:
    """Token counts for ``TokenTracker`` from a Converse ``usage`` block.

    With prompt caching, Converse reports ``inputTokens`` for the uncached
    tokens only; cache reads and writes arrive in ``cacheReadInputTokens`` and
    ``cacheWriteInputTokens``. ``prompt_tokens`` is the whole prompt, the same
    meaning it has for the OpenAI and Gemini bindings, and the cache reads and
    writes also go to ``cached_prompt_tokens`` and ``cache_creation_tokens``,
    as for the Anthropic binding. Without cache fields the counts are exactly
    what Converse reported. A cache count Converse does not report is left out
    so "provider did not say" stays distinguishable from "no hit".
    """
    counts = {
        "prompt_tokens": usage.get("inputTokens", 0),
        "completion_tokens": usage.get("outputTokens", 0),
        "total_tokens": usage.get("totalTokens", 0),
    }
    cache_read = usage.get("cacheReadInputTokens")
    cache_write = usage.get("cacheWriteInputTokens")
    if cache_read is None and cache_write is None:
        return counts
    counts["prompt_tokens"] += (cache_read or 0) + (cache_write or 0)
    counts["total_tokens"] = counts["prompt_tokens"] + counts["completion_tokens"]
    if cache_read is not None:
        counts["cached_prompt_tokens"] = cache_read
    if cache_write is not None:
        counts["cache_creation_tokens"] = cache_write
    return counts


# Converse stopReason values that mean the answer was cut off by a token limit.
# Shared by the streaming and non-streaming paths so both flag the same stops.
_TRUNCATION_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})


_RETRYABLE_BEDROCK_ERRORS = (
    BedrockRateLimitError,
    BedrockConnectionError,
    BedrockTimeoutError,
)


def _is_bedrock_rate_limit_error(exc: BaseException) -> bool:
    """A throughput 429: retried on the shared 429 schedule.

    Bedrock counts its quotas per minute (RPM / TPM) and sends no retry hint.
    A throttle that names a per-day quota ("Too many tokens per day") does not
    refill within the call's timeout, so it keeps the transient schedule.
    """
    return isinstance(exc, BedrockRateLimitError) and "per day" not in str(exc).lower()


def _bedrock_retry(budget: Any) -> RateLimitAwareRetry:
    """The decorators' schedule: a throughput 429 is waited out within
    ``budget`` (the shared schedule in lightrag.llm._rate_limit_retry); every
    other retryable error gets five attempts, 4, 4, 4 and 8 s apart."""
    return RateLimitAwareRetry(
        wait_exponential(multiplier=1, min=4, max=60),
        budget,
        is_rate_limit=_is_bedrock_rate_limit_error,
        retry_after=lambda _exc: None,
        transient_attempts=5,
    )


_COMPLETE_RETRY = _bedrock_retry(complete_rate_limit_budget)
_EMBED_RETRY = _bedrock_retry(embedding_rate_limit_budget)


def _embed_retry_unspent(exc: BaseException) -> bool:
    """``bedrock_embed``'s retry predicate: a retryable error not yet retried.

    The Titan path retries each request on its own and marks the error that
    exhausts it, so the batch-level ``@retry`` does not resend the batch.
    """
    return isinstance(exc, _RETRYABLE_BEDROCK_ERRORS) and not getattr(
        exc, "_bedrock_retries_spent", False
    )


# ContentPolicyViolationError is deliberately absent from the retry predicate:
# a moderation verdict is deterministic for a given prompt, so retrying re-buys
# the same rejection at full price. It is raised after a successful (billed)
# response and must surface after one attempt.
@retry(
    stop=_COMPLETE_RETRY.stop,
    wait=_COMPLETE_RETRY.wait,
    retry=(
        retry_if_exception_type(BedrockRateLimitError)
        | retry_if_exception_type(BedrockConnectionError)
        | retry_if_exception_type(BedrockTimeoutError)
    ),
    # Surface the last attempt's own exception rather than tenacity.RetryError.
    reraise=True,
)
async def bedrock_complete_if_cache(
    model,
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    aws_access_key_id=None,
    aws_secret_access_key=None,
    aws_session_token=None,
    aws_region: str | None = None,
    api_key: str | None = None,
    endpoint_url: str | None = None,
    image_inputs: list[Any] | None = None,
    timeout: int | None = None,
    token_tracker: Any | None = None,
    cache_system_prompt: bool = False,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    """Call Amazon Bedrock Converse API with LightRAG-compatible shims.

    Structured output note:
    - This adapter does not support OpenAI-style ``response_format`` JSON mode.
    - If callers pass ``response_format``, it is stripped before the request.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      accepted only as compatibility shims; they emit warnings and are ignored.

    Authentication note:
    - Bedrock does not use LightRAG's generic ``api_key`` fields.
    - ``LLM_BINDING_API_KEY`` and ``EMBEDDING_BINDING_API_KEY`` are ignored for
      Bedrock.
    - To use Bedrock API key / bearer-token auth, set
      ``AWS_BEARER_TOKEN_BEDROCK`` before starting the process; this is a
      process-level AWS SDK setting.
    - For role-specific Bedrock LLMs, use explicit SigV4 parameters
      (``aws_access_key_id``, ``aws_secret_access_key``, ``aws_session_token``,
      ``aws_region``). Per-role bearer-token overrides are not supported.

    Endpoint note:
    - ``endpoint_url`` overrides the default regional Bedrock endpoint. Pass
      ``None``, an empty string, or the sentinel ``DEFAULT_BEDROCK_ENDPOINT``
      to let the AWS SDK select its default endpoint.

    Prompt caching note:
    - ``cache_system_prompt=True`` appends a Converse ``cachePoint`` after the
      system prompt, so a system prompt that is identical across calls (the
      entity-extraction prompt is) is written once and read afterwards. Claude
      models on Bedrock do not cache without a checkpoint. A prefix under the
      model's minimum (512 to 4,096 tokens) is simply not cached; read
      ``cached_prompt_tokens`` / ``cache_creation_tokens`` from the
      ``token_tracker`` to verify.
    - Off by default: a cache write costs more than a plain input token.
    - Turn it on for the ``extract`` role only (on the API server,
      ``EXTRACT_BEDROCK_LLM_CACHE_SYSTEM_PROMPT=true``). The query roles put
      the retrieved context into the system prompt, so there every call pays
      for a cache write that is almost never read. Turn it on only for a model
      that supports Bedrock prompt caching.

    Timeout note:
    - ``timeout`` is in seconds and maps to botocore ``connect_timeout`` and
      ``read_timeout``; ``None`` keeps botocore's defaults (60s each).
    - For streaming responses the read timeout bounds the wait for the next
      chunk of network data, not the total duration of the whole response.

    Truncation note:
    - A token-limit stop (``max_tokens`` or ``model_context_window_exceeded``)
      after partial text emits a trailing empty ``TruncatedResponse`` marker.
    - If a stream hits either limit before emitting any usable text, it raises
      ``BedrockError`` after recording reported usage, matching non-streaming.
    """
    if enable_cot:
        logging.debug(
            "enable_cot=True is not supported for Bedrock and will be ignored."
        )

    # Bedrock Converse API has no JSON mode; drop legacy extraction flags and
    # response_format below and rely on the prompt template plus downstream
    # tolerant JSON parsing.
    keyword_extraction = kwargs.pop("keyword_extraction", False)
    entity_extraction = kwargs.pop("entity_extraction", False)
    if keyword_extraction:
        warnings.warn(
            "bedrock_complete_if_cache(keyword_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if entity_extraction:
        warnings.warn(
            "bedrock_complete_if_cache(entity_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if api_key:
        warnings.warn(
            "bedrock_complete_if_cache(api_key=...) is ignored; use SigV4 "
            "parameters or set AWS_BEARER_TOKEN_BEDROCK before process start.",
            DeprecationWarning,
            stacklevel=2,
        )

    region = aws_region or kwargs.pop("aws_region", None)
    endpoint_url = _normalize_bedrock_endpoint_url(endpoint_url)
    kwargs.pop("hashing_kv", None)
    # Capture stream flag (if provided) and remove from kwargs since it's not a Bedrock API parameter
    # We'll use this to determine whether to call converse_stream or converse
    stream = bool(kwargs.pop("stream", False))
    # Remove unsupported args for Bedrock Converse API
    for k in [
        "response_format",
        "tools",
        "tool_choice",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "n",
        "logprobs",
        "top_logprobs",
        "max_completion_tokens",
    ]:
        kwargs.pop(k, None)
    # Fix message history format. Converse accepts only user and assistant
    # turns in ``messages``; a system turn in the history goes to ``system``,
    # and a blank one is dropped (Converse rejects an empty text block).
    messages = []
    history_system_texts: list[str] = []
    for history_message in history_messages:
        if history_message.get("role") == "system":
            if history_message["content"].strip():
                history_system_texts.append(history_message["content"])
            continue
        message = copy.copy(history_message)
        message["content"] = [{"text": message["content"]}]
        messages.append(message)

    # Add user prompt
    if image_inputs:
        from lightrag.llm._vision_utils import normalize_image_inputs

        normalized_images = normalize_image_inputs(image_inputs)
        user_content: list[dict[str, Any]] = [{"text": prompt}]
        for img in normalized_images:
            fmt = img.mime_type.split("/", 1)[1] if "/" in img.mime_type else "png"
            user_content.append(
                {"image": {"format": fmt, "source": {"bytes": img.raw_bytes}}}
            )
        messages.append({"role": "user", "content": user_content})

        if stream:
            logging.getLogger(__name__).debug(
                "[bedrock] image_inputs provided; forcing non-stream Converse "
                "(stream + image combination has SDK limitations)"
            )
            stream = False
    else:
        messages.append({"role": "user", "content": [{"text": prompt}]})

    # Initialize Converse API arguments
    args = {"modelId": model, "messages": messages}

    # Define system prompt
    system_blocks: list[dict[str, Any]] = []
    if system_prompt:
        system_blocks.append({"text": system_prompt})
        if cache_system_prompt:
            system_blocks.append({"cachePoint": {"type": "default"}})
    system_blocks.extend({"text": text} for text in history_system_texts)
    if system_blocks:
        args["system"] = system_blocks

    # Map and set up inference parameters
    inference_params_map = {
        "max_tokens": "maxTokens",
        "top_p": "topP",
        "stop_sequences": "stopSequences",
    }
    inference_config: dict[str, Any] = {}
    for param in ("max_tokens", "temperature", "top_p", "stop_sequences"):
        if param not in kwargs:
            continue
        value = kwargs.pop(param)
        # Bedrock rejects None; a None default means "inherit provider default"
        if value is None:
            continue
        inference_config[inference_params_map.get(param, param)] = value
    if inference_config:
        args["inferenceConfig"] = inference_config

    # Pass-through for model-specific parameters (e.g. Anthropic reasoning_config,
    # Nova inferenceConfig extensions). Mirrors OpenAI's `extra_body`.
    extra_fields = kwargs.pop("extra_fields", None)
    if extra_fields:
        args["additionalModelRequestFields"] = extra_fields

    # For streaming responses, we need a different approach to keep the connection open
    if stream:
        # Create a session that will be used throughout the streaming process
        session = aioboto3.Session()
        client_kwargs = _bedrock_client_kwargs(
            region,
            endpoint_url,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            timeout=timeout,
        )

        # Define the generator function that will manage the client lifecycle
        async def stream_generator():
            # async with ensures the aioboto3 client is closed even under
            # task cancellation, avoiding aiohttp "Unclosed connection" warnings.
            async with session.client("bedrock-runtime", **client_kwargs) as client:
                event_stream = None
                stop_reason = None
                guardrail_verified = False
                has_usable_text = False
                reasoning_len = 0
                has_reasoning = False
                output_tokens = None
                try:
                    # Make the API call
                    response = await client.converse_stream(**args, **kwargs)
                    event_stream = response.get("stream")

                    # Process the stream
                    async for event in event_stream:
                        # Validate event structure
                        if not event or not isinstance(event, dict):
                            continue

                        if "contentBlockDelta" in event:
                            delta = (event["contentBlockDelta"] or {}).get(
                                "delta"
                            ) or {}
                            text = delta.get("text")
                            if text:
                                if text.strip():
                                    has_usable_text = True
                                yield text
                            delta_reasoning_len, delta_has_reasoning = (
                                _reasoning_content_stats(delta.get("reasoningContent"))
                            )
                            reasoning_len += delta_reasoning_len
                            has_reasoning = has_reasoning or delta_has_reasoning
                        elif "messageStop" in event:
                            # Usage arrives on the metadata event AFTER
                            # messageStop, so a verdict is raised once the
                            # stream ends, not here.
                            stop_reason = (event["messageStop"] or {}).get("stopReason")
                        elif "metadata" in event:
                            metadata = event["metadata"] or {}
                            usage = metadata.get("usage") or {}
                            if usage.get("outputTokens") is not None:
                                output_tokens = usage["outputTokens"]
                            if token_tracker is not None and usage:
                                token_tracker.add_usage(_converse_usage_counts(usage))
                            if stop_reason == "guardrail_intervened":
                                trace = metadata.get("trace") or {}
                                guardrail = (
                                    trace.get("guardrail", {})
                                    if isinstance(trace, dict)
                                    else {}
                                )
                                actions = _collect_guardrail_actions(guardrail)
                                if _guardrail_blocked(actions):
                                    raise _content_policy_violation(
                                        stop_reason, actions
                                    )
                                guardrail_verified = True

                    if stop_reason in _TRUNCATION_STOP_REASONS:
                        if not has_usable_text:
                            raise _empty_response_error(
                                stop_reason,
                                output_tokens=output_tokens,
                                reasoning_len=reasoning_len,
                                has_reasoning=has_reasoning,
                            )
                        # messageStop follows the last text delta. Signal length
                        # to the Ollama-compatible routes without repeating text.
                        yield TruncatedResponse("")

                    if stop_reason == "content_filtered":
                        raise _content_policy_violation(stop_reason)
                    if stop_reason == "guardrail_intervened" and not guardrail_verified:
                        # Fail closed when no metadata event carried the
                        # assessments: text already yielded must not be
                        # presented as a usable answer without that proof.
                        raise _content_policy_violation(stop_reason, [])

                except Exception as e:
                    # Convert to appropriate exception type
                    _handle_bedrock_exception(e, "Bedrock streaming")

                finally:
                    # Close the event stream once; client cleanup is handled by async with.
                    # aiobotocore's EventStream exposes sync `close()`, while generic
                    # async iterators expose async `aclose()` — handle both and dispatch
                    # awaitable results accordingly.
                    if event_stream is not None:
                        close_fn = getattr(event_stream, "close", None) or getattr(
                            event_stream, "aclose", None
                        )
                        if callable(close_fn):
                            try:
                                result = close_fn()
                                if inspect.isawaitable(result):
                                    await result
                            except Exception as close_error:
                                logging.warning(
                                    f"Failed to close Bedrock event stream: {close_error}"
                                )

        # Return the generator that manages its own lifecycle
        return stream_generator()

    # For non-streaming responses, use the standard async context manager pattern
    session = aioboto3.Session()
    async with session.client(
        "bedrock-runtime",
        **_bedrock_client_kwargs(
            region,
            endpoint_url,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            timeout=timeout,
            sdk_retries=False,
        ),
    ) as bedrock_async_client:
        try:
            # Use converse for non-streaming responses
            response = await bedrock_async_client.converse(**args, **kwargs)

            # A moderation verdict can arrive with no message content at all,
            # so the stop reason and billed usage are read before the
            # structure/content checks below, which would otherwise mask the
            # verdict as a generic BedrockError("Invalid response structure")
            # / empty-content error.
            stop_reason = (
                response.get("stopReason") if isinstance(response, dict) else None
            )
            usage = (response.get("usage") or {}) if isinstance(response, dict) else {}
            if token_tracker is not None and usage:
                token_tracker.add_usage(_converse_usage_counts(usage))

            if stop_reason == "content_filtered":
                # The model's Responsible-AI filter rejected the output.
                # Raised whether or not text survived: flagged output must
                # never be returned or cached as a complete answer.
                raise _content_policy_violation(stop_reason)

            if stop_reason == "guardrail_intervened":
                trace = response.get("trace") or {}
                guardrail = (
                    trace.get("guardrail", {}) if isinstance(trace, dict) else {}
                )
                actions = _collect_guardrail_actions(guardrail)
                if _guardrail_blocked(actions):
                    # Fail closed: an intervention without proof of masking is
                    # treated as a block. A trace that is absent, empty or
                    # carries BLOCKED must not let the guardrail's canned
                    # blocked message or unverified output look like an answer.
                    raise _content_policy_violation(stop_reason, actions)
                # Masked, nothing blocked: the content is a usable response
                # (AWS documents ANONYMIZE as usable, not a block).

            # Validate response structure
            if (
                not response
                or "output" not in response
                or "message" not in response["output"]
                or "content" not in response["output"]["message"]
                or not response["output"]["message"]["content"]
            ):
                raise BedrockError("Invalid response structure from Bedrock API")

            # When thinking/reasoning is enabled, `reasoningContent` and
            # `text` blocks can interleave as [reasoning, text, reasoning,
            # text, ...], not just [reasoning, text], so every text block
            # must be joined rather than returning only the first one found.
            text_blocks = [
                block["text"]
                for block in response["output"]["message"]["content"]
                if isinstance(block, dict) and block.get("text")
            ]
            content = "".join(text_blocks) if text_blocks else None

            truncated = stop_reason in _TRUNCATION_STOP_REASONS

            if not content or content.strip() == "":
                # Already a failure before this change; what was missing is the
                # diagnosis. Name the token limit when that is the cause, so
                # doc_status.error_msg tells the operator which knob to turn
                # instead of just "empty content".
                reasoning_len = 0
                has_reasoning = False
                for block in response["output"]["message"]["content"]:
                    if isinstance(block, dict):
                        block_len, block_has_reasoning = _reasoning_content_stats(
                            block.get("reasoningContent")
                        )
                        reasoning_len += block_len
                        has_reasoning = has_reasoning or block_has_reasoning
                raise _empty_response_error(
                    stop_reason,
                    output_tokens=usage.get("outputTokens"),
                    reasoning_len=reasoning_len,
                    has_reasoning=has_reasoning,
                )

            # Flag token-limit truncation (Converse API stopReason ==
            # "max_tokens" or "model_context_window_exceeded") so the cache
            # layer skips persisting partial output.
            if truncated:
                logger.warning(
                    "Bedrock response truncated by token limit "
                    f"(stopReason={stop_reason}, content_len={len(content)}), returning partial content"
                )
                content = TruncatedResponse(content)

            return content

        except Exception as e:
            # Convert to appropriate exception type
            _handle_bedrock_exception(e, "Bedrock converse")


# Generic Bedrock completion function
async def bedrock_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    keyword_extraction=False,
    entity_extraction=False,
    cache_system_prompt: bool = False,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    """Prompt-first Bedrock completion, usable as ``llm_model_func``.

    ``cache_system_prompt`` is a named parameter, not left to ``**kwargs``,
    because the ``{ROLE}_LLM_CACHE_SYSTEM_PROMPT`` env seed is applied only to
    a function that declares it; :func:`bedrock_complete_if_cache` documents
    what the flag does.
    """
    apply_llm_timeout(kwargs)
    # Bedrock Converse API has no JSON mode; the shim booleans are absorbed
    # and forwarded so bedrock_complete_if_cache can emit DeprecationWarnings
    # with accurate stack frames.
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]
    result = await bedrock_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        cache_system_prompt=cache_system_prompt,
        **kwargs,
    )
    return result


def _report_embedding_input_tokens(response: Any) -> None:
    """Report Bedrock's input token count for one ``invoke_model`` response.

    Bedrock returns it for every embedding model in the
    ``x-amzn-bedrock-input-token-count`` header, as the total for the request.
    A no-op unless an embedding token counter check is running.
    """
    try:
        headers = response["ResponseMetadata"]["HTTPHeaders"]
    except (KeyError, TypeError):
        return
    report_embedding_usage(headers.get("x-amzn-bedrock-input-token-count"))


async def _titan_embed_one(
    client: Any,
    model: str,
    model_id: str,
    text: str,
    embedding_dim: int | None,
) -> list[float]:
    """Embed one text with a Titan model, raising a classified Bedrock error."""
    try:
        if "v2" in model_id:
            request_body: dict[str, Any] = {
                "inputText": text,
                "embeddingTypes": ["float"],
            }
            if embedding_dim is not None:
                request_body["dimensions"] = embedding_dim
            body = json.dumps(request_body)
        elif "v1" in model_id:
            body = json.dumps({"inputText": text})
        else:
            raise BedrockError(f"Model {model} is not supported!")

        response = await client.invoke_model(
            modelId=model,
            body=body,
            accept="application/json",
            contentType="application/json",
        )

        response_body = await response.get("body").json()
        _report_embedding_input_tokens(response)

        # Validate response structure
        if not response_body or "embedding" not in response_body:
            raise BedrockError(
                f"Invalid embedding response structure for text: {text[:50]}..."
            )

        embedding = response_body["embedding"]
        if not embedding:
            raise BedrockError(f"Received empty embedding for text: {text[:50]}...")

        return embedding

    except Exception as e:
        # Convert to appropriate exception type
        _handle_bedrock_exception(e, "Bedrock embedding (amazon, text chunk)")


_COHERE_EMBED_MAX_TEXTS = 96  # Bedrock's per-request limit for Cohere Embed.
_COHERE_EMBED_V3 = re.compile(
    r"(?:^|\.)cohere\.embed-(?:english|multilingual)-v3(?::|$)"
)


def check_bedrock_embedding_model(model: str, base_model: str | None = None) -> None:
    """Raise ``BedrockError`` for an embedding model LightRAG does not support.

    Bedrock rejects any Cohere Embed v3 text over 2,048 characters, whatever
    its token count, so those models cannot embed LightRAG's chunks. Call this
    before the first request; ``bedrock_embed`` calls it on every request.
    """
    model_id = (base_model or model).rsplit("/", 1)[-1]
    if _COHERE_EMBED_V3.search(model_id):
        raise BedrockError(
            f"Bedrock embedding model '{base_model or model}' is not supported: "
            "Bedrock rejects any Cohere Embed v3 text over 2,048 characters, "
            "which is shorter than LightRAG's chunks. Use Cohere Embed v4 "
            "(us.cohere.embed-v4:0 or global.cohere.embed-v4:0) or "
            "amazon.titan-embed-text-v2:0 instead; changing the embedding "
            "model requires re-embedding existing data."
        )


def bedrock_embedding_model_provider(model: str, base_model: str | None = None) -> str:
    """Return the provider segment of a Bedrock embedding model ID.

    ``bedrock_embed`` shapes its request by this value ("amazon" or "cohere";
    anything else is unsupported). ``base_model`` names the model behind an
    opaque ARN and wins over ``model``.
    """
    # ARNs can end in a model ID, and cross-region IDs prefix the provider.
    model_parts = (base_model or model).rsplit("/", 1)[-1].split(".", 2)
    model_provider = model_parts[0]
    supported_providers = ("amazon", "cohere")
    if (
        len(model_parts) == 3
        and model_provider not in supported_providers
        and model_parts[1] in supported_providers
    ):
        model_provider = model_parts[1]
    return model_provider


@wrap_embedding_func_with_attrs(
    embedding_dim=1024, max_token_size=8192, model_name="amazon.titan-embed-text-v2:0"
)
@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    retry=retry_if_exception(_embed_retry_unspent),
    # Surface the last attempt's own exception rather than tenacity.RetryError.
    reraise=True,
)
async def bedrock_embed(
    texts: list[str],
    model: str = "amazon.titan-embed-text-v2:0",
    aws_access_key_id=None,
    aws_secret_access_key=None,
    aws_session_token=None,
    aws_region: str | None = None,
    api_key: str | None = None,
    endpoint_url: str | None = None,
    *,
    embedding_dim: int | None = None,
    timeout: float | None = None,
    base_model: str | None = None,
    input_type: str | None = None,
    context: str | None = None,
) -> np.ndarray:
    """Generate embeddings with Amazon Bedrock Runtime.

    ``embedding_dim`` requests an output dimension from Titan V2
    (``dimensions``) and Cohere Embed v4 (``output_dimension``: 256, 512,
    1024 or 1536); Bedrock rejects a value the model does not offer. Titan V1
    keeps its model-defined dimension. The API server forwards this option
    when ``EMBEDDING_SEND_DIM=true``.

    Cohere Embed v3 is not supported (see ``check_bedrock_embedding_model``).
    Cohere takes the whole batch in one request, which Bedrock limits to 96
    texts; a larger batch raises ``BedrockError`` before any request.

    Cohere Embed is asymmetric: its ``input_type`` tells a search query from
    an indexed document. An explicit ``input_type`` is sent as given;
    otherwise LightRAG's ``context`` selects it: "query" sends
    "search_query", anything else (including no context) "search_document".
    Titan has no such modes and ignores both arguments. ``context`` reaches
    this function only through an ``EmbeddingFunc`` that has
    ``supports_asymmetric=True``: ``bedrock_embed`` itself has it, but an
    ``EmbeddingFunc`` built around ``bedrock_embed.func`` (needed for any
    model other than the default Titan V2) must set it, or every query is
    still embedded as a document. The API server passes ``context`` only
    when ``EMBEDDING_ASYMMETRIC=true``.

    The request body depends on the model behind ``model``, which must be one
    of: a model ID (``cohere.embed-v4:0``), a system inference profile ID
    (``us.cohere.embed-v4:0``), or an ARN ending in either. An ARN ending in
    an opaque ID (application inference profile, provisioned throughput)
    needs ``base_model``: the model ID it serves, in any of those forms
    (``amazon.titan-embed-text-v2:0``). ``model`` is still what Bedrock is
    called with. Without it such an ARN is rejected before any request. The
    API server reads ``base_model`` from ``BEDROCK_EMBEDDING_BASE_MODEL``.

    ``timeout`` (seconds) maps to botocore ``connect_timeout`` and
    ``read_timeout``. None (the default) uses LightRAG's
    ``default_embedding_timeout`` inside a LightRAG embedding call; 0 or a
    negative value, or None outside one, keeps botocore's defaults (60 s).

    Authentication note:
    - Bedrock does not use LightRAG's generic ``api_key`` fields.
    - ``LLM_BINDING_API_KEY`` and ``EMBEDDING_BINDING_API_KEY`` are ignored for
      Bedrock.
    - To use Bedrock API key / bearer-token auth, set
      ``AWS_BEARER_TOKEN_BEDROCK`` before starting the process; this is a
      process-level AWS SDK setting.
    - For role-specific Bedrock configuration, use explicit SigV4 parameters
      (``aws_access_key_id``, ``aws_secret_access_key``, ``aws_session_token``,
      ``aws_region``). Per-role bearer-token overrides are not supported.
    """
    if api_key:
        warnings.warn(
            "bedrock_embed(api_key=...) is ignored; use SigV4 parameters or "
            "set AWS_BEARER_TOKEN_BEDROCK before process start.",
            DeprecationWarning,
            stacklevel=2,
        )

    check_bedrock_embedding_model(model, base_model)

    if input_type is None:
        input_type = "search_query" if context == "query" else "search_document"

    region = aws_region
    endpoint_url = _normalize_bedrock_endpoint_url(endpoint_url)

    session = aioboto3.Session()
    async with session.client(
        "bedrock-runtime",
        **_bedrock_client_kwargs(
            region,
            endpoint_url,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            timeout=embedding_timeout(timeout),
            sdk_retries=False,
        ),
    ) as bedrock_async_client:
        try:
            # ARNs can end in a model ID, and cross-region IDs prefix the provider.
            # ``base_model`` names the model behind an opaque ARN; ``model`` is
            # still the ID Bedrock is called with.
            model_id = (base_model or model).rsplit("/", 1)[-1]
            model_provider = bedrock_embedding_model_provider(model, base_model)

            if model_provider == "amazon":
                # Titan takes one text per request, and botocore's retries are
                # off, so each request is retried on its own with this
                # function's own policy: retrying the batch would resend the
                # texts already embedded. The error that exhausts a request's
                # retries is marked so that the batch is not retried as well.
                # The 429 budget is the batch's: each request gets what the
                # earlier ones left of the embedding timeout (time spent is
                # the wall clock, or the waits scheduled when not slept).
                batch_start = time.monotonic()
                waited = 0.0
                embed_texts = []
                for text in texts:
                    spent = max(time.monotonic() - batch_start, waited)
                    request_policy = _bedrock_retry(
                        lambda state, spent=spent: (
                            embedding_rate_limit_budget(state) - spent
                        )
                    )
                    request_retrying = bedrock_embed.func.retry.copy(
                        stop=request_policy.stop, wait=request_policy.wait
                    )
                    try:
                        embedding = await request_retrying(
                            _titan_embed_one,
                            bedrock_async_client,
                            model,
                            model_id,
                            text,
                            embedding_dim,
                        )
                    except _RETRYABLE_BEDROCK_ERRORS as e:
                        e._bedrock_retries_spent = True
                        raise
                    finally:
                        waited += request_retrying.statistics.get("idle_for", 0.0)
                    embed_texts.append(embedding)

            elif model_provider == "cohere":
                if len(texts) > _COHERE_EMBED_MAX_TEXTS:
                    # Bedrock's own answer is "Invalid parameter combination".
                    raise BedrockError(
                        f"Bedrock accepts at most {_COHERE_EMBED_MAX_TEXTS} "
                        f"texts per Cohere embedding request, got {len(texts)}. "
                        "Set EMBEDDING_BATCH_NUM (embedding_batch_num) to "
                        f"{_COHERE_EMBED_MAX_TEXTS} or less."
                    )
                try:
                    request_body = {
                        "texts": texts,
                        "input_type": input_type,
                        "truncate": "NONE",
                    }
                    if embedding_dim is not None and "embed-v4" in model_id:
                        request_body["output_dimension"] = embedding_dim
                    body = json.dumps(request_body)

                    response = await bedrock_async_client.invoke_model(
                        modelId=model,
                        body=body,
                        accept="application/json",
                        contentType="application/json",
                    )

                    response_body = await response.get("body").json()
                    _report_embedding_input_tokens(response)

                    # Validate response structure
                    if not response_body or "embeddings" not in response_body:
                        raise BedrockError(
                            "Invalid embedding response structure from Cohere"
                        )

                    embeddings = response_body["embeddings"]
                    if isinstance(embeddings, dict):
                        # Embed v4 keys its vectors by embedding type.
                        embeddings = embeddings.get("float")
                    if not embeddings or len(embeddings) != len(texts):
                        raise BedrockError(
                            f"Invalid embeddings count: expected {len(texts)} "
                            f"float vectors, got {len(embeddings) if embeddings else 0}"
                        )

                    embed_texts = embeddings

                except Exception as e:
                    # Convert to appropriate exception type
                    _handle_bedrock_exception(e, "Bedrock embedding (cohere)")

            else:
                raise BedrockError(
                    f"Cannot tell the embedding provider of Bedrock model "
                    f"'{base_model or model}': expected an amazon or cohere "
                    "model ID, optionally with an inference-profile prefix or "
                    "as an ARN ending in it. For an ARN ending in an opaque ID "
                    "(application inference profile, provisioned throughput), "
                    "set BEDROCK_EMBEDDING_BASE_MODEL (base_model) to the "
                    "model ID it serves."
                )

            # Final validation
            if not embed_texts:
                raise BedrockError("No embeddings generated")

            return np.array(embed_texts)

        except Exception as e:
            # Convert to appropriate exception type
            _handle_bedrock_exception(e, "Bedrock embedding")
