"""
Gemini LLM binding for LightRAG.

This module provides asynchronous helpers that adapt Google's Gemini models
to the same interface used by the rest of the LightRAG LLM bindings. The
implementation mirrors the OpenAI helpers while relying on the official
``google-genai`` client under the hood.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

import numpy as np
from tenacity import (
    retry,
    wait_exponential,
    retry_if_exception,
    retry_if_exception_type,
)

from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm._rate_limit_retry import (
    RateLimitAwareRetry,
    complete_rate_limit_budget,
    embedding_rate_limit_budget,
    retry_after_from_headers,
)
from lightrag.exceptions import ContentPolicyViolationError, EmptyTruncatedResponseError
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    embedding_timeout,
    provider_timeout,
    TruncatedResponse,
    empty_length_truncated_hint,
    format_response_diagnostics,
    logger,
    remove_think_tags,
    safe_unicode_decode,
    StreamingUnicodeDecoder,
    wrap_embedding_func_with_attrs,
)

import pipmaster as pm

# Install the Google Gemini client and its dependencies on demand
if not pm.is_installed("google-genai"):
    pm.install("google-genai")
if not pm.is_installed("google-api-core"):
    pm.install("google-api-core")

from google import genai  # type: ignore
from google.genai import types  # type: ignore
from google.genai import errors as google_genai_errors  # type: ignore
from google.api_core import exceptions as google_api_exceptions  # type: ignore


class InvalidResponseError(Exception):
    """Custom exception class for triggering retry mechanism when Gemini returns empty responses"""

    pass


def _is_retryable_gemini_client_error(exc: BaseException) -> bool:
    """True for a rate-limit response, the one 4xx worth a fresh attempt.

    ``google-genai`` (the client this module actually calls through
    ``client.aio.models.*``) raises its own ``google.genai.errors``
    hierarchy, not ``google.api_core.exceptions`` -- that module belongs to
    the older Vertex AI client libraries and is never raised on this
    request path. Its 5xx failures surface as ``ServerError``, matched
    directly in the retry predicate below. A 429 rate-limit response,
    however, surfaces as the generic 4xx ``ClientError`` rather than a
    distinct "resource exhausted" type, so it must be matched by status
    code; every other ``ClientError`` (bad request, bad auth, not found)
    stays non-retryable.
    """
    return (
        isinstance(exc, google_genai_errors.ClientError)
        and getattr(exc, "code", None) == 429
    )


def _gemini_error_details(exc: BaseException) -> list[dict[str, Any]]:
    """The ``google.rpc`` detail objects of a Gemini error body, if any.

    ``APIError.details`` is the parsed response body, ``{"error": {...}}``;
    the unwrapped inner object is accepted too.
    """
    body = getattr(exc, "details", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    items = body.get("details") if isinstance(body, dict) else None
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _is_gemini_rate_limit_error(exc: BaseException) -> bool:
    """A throughput 429: retried on the shared 429 schedule.

    Gemini reports a per-minute throttle and an exhausted per-day quota alike
    as 429 ``RESOURCE_EXHAUSTED``, told apart by the ``QuotaFailure``
    violations (``quotaId`` ``...PerMinute...`` vs ``...PerDay...``). A 429
    that names any per-day quota keeps the transient schedule: that quota
    does not refill within the call's timeout, even when per-minute quotas
    are listed beside it (a free-tier ``limit: 0`` names both), and its
    ``RetryInfo`` delay is that of the minute window. A 429 without
    violations (Vertex AI, a gateway) is a throttle.
    """
    if not _is_retryable_gemini_client_error(exc):
        return False
    return not any(
        "PerDay" in str(violation.get("quotaId", ""))
        for detail in _gemini_error_details(exc)
        if str(detail.get("@type", "")).endswith("google.rpc.QuotaFailure")
        for violation in detail.get("violations") or []
        if isinstance(violation, dict)
    )


def _gemini_retry_after(exc: BaseException) -> float | None:
    """Gemini's retry hint in seconds: the body's ``RetryInfo.retryDelay``
    (a protobuf duration such as ``"37s"``), else a ``Retry-After`` header."""
    for detail in _gemini_error_details(exc):
        if not str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
            continue
        delay = detail.get("retryDelay")
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                seconds = float(delay[:-1])
            except ValueError:
                continue
            if math.isfinite(seconds):
                return seconds
    return retry_after_from_headers(
        getattr(getattr(exc, "response", None), "headers", None)
    )


# A throughput 429 is waited out within the timeout the call's queue was sized
# from (the shared schedule in lightrag.llm._rate_limit_retry); every other
# retryable error gets three attempts.
_COMPLETE_RETRY = RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=60),
    complete_rate_limit_budget,
    is_rate_limit=_is_gemini_rate_limit_error,
    retry_after=_gemini_retry_after,
)


def _embed_retry(budget: Any) -> RateLimitAwareRetry:
    return RateLimitAwareRetry(
        wait_exponential(multiplier=1, min=4, max=60),
        budget,
        is_rate_limit=_is_gemini_rate_limit_error,
        retry_after=_gemini_retry_after,
    )


_EMBED_RETRY = _embed_retry(embedding_rate_limit_budget)


def _embed_retry_unspent(exc: BaseException) -> bool:
    """False for an error whose request ``gemini_embed`` already retried."""
    return not getattr(exc, "_gemini_retries_spent", False)


_DEFAULT_GEMINI_BASE_URLS = {
    "https://generativelanguage.googleapis.com",
    "https://generativelanguage.googleapis.com/",
    "https://generativelanguage.googleapis.com/v1beta",
    "https://generativelanguage.googleapis.com/v1beta/",
    "https://generativelanguage.googleapis.com/v1",
    "https://generativelanguage.googleapis.com/v1/",
}


def _normalize_gemini_base_url(base_url: str | None) -> str | None:
    """Treat Google's default Gemini API service roots as SDK defaults."""
    if not base_url:
        return None

    normalized = base_url.strip()
    if not normalized or normalized == "DEFAULT_GEMINI_ENDPOINT":
        return None

    if normalized.rstrip("/") in {
        service_root.rstrip("/") for service_root in _DEFAULT_GEMINI_BASE_URLS
    }:
        return None

    return normalized


def _use_vertexai() -> bool:
    """Whether GOOGLE_GENAI_USE_VERTEXAI enables Vertex AI mode.

    Accepts the values the google-genai SDK accepts ("true" or "1", any case).
    The client is always built with an explicit ``vertexai`` flag, so this
    decision, not the SDK's own environment lookup, selects the mode.
    """
    return os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("true", "1")


@lru_cache(maxsize=8)
def _get_gemini_client(
    api_key: str, base_url: str | None, timeout: int | None = None
) -> genai.Client:
    """
    Create (or fetch cached) Gemini client.

    Args:
        api_key: Google Gemini API key (not used in Vertex AI mode).
        base_url: Optional custom API endpoint.
        timeout: Optional request timeout in milliseconds.

    Returns:
        genai.Client: Configured Gemini client instance.
    """
    client_kwargs: dict[str, Any] = {}
    normalized_base_url = _normalize_gemini_base_url(base_url)

    # Add Vertex AI support
    use_vertexai = _use_vertexai()
    if use_vertexai:
        # Vertex AI mode: use project/location, NOT api_key
        client_kwargs["vertexai"] = True
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if project:
            location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
            client_kwargs["project"] = project
            if location:
                client_kwargs["location"] = location
        else:
            raise ValueError(
                "GOOGLE_CLOUD_PROJECT must be set when using Vertex AI mode"
            )
    else:
        # Standard Gemini API mode: use api_key. Pass vertexai=False explicitly,
        # otherwise the SDK re-reads its own environment variables (including
        # GOOGLE_GENAI_USE_ENTERPRISE) and may still switch to Vertex AI.
        client_kwargs["vertexai"] = False
        client_kwargs["api_key"] = api_key

    if normalized_base_url is not None or timeout is not None:
        try:
            http_options_kwargs = {}
            if normalized_base_url is not None:
                http_options_kwargs["base_url"] = normalized_base_url
            if timeout is not None:
                http_options_kwargs["timeout"] = timeout

            client_kwargs["http_options"] = types.HttpOptions(**http_options_kwargs)
        except Exception as e:
            logger.error("Failed to apply custom Gemini http_options: %s", e)
            raise e

    return genai.Client(**client_kwargs)


def _ensure_api_key(api_key: str | None) -> str:
    # In Vertex AI mode, API key is not required
    use_vertexai = _use_vertexai()
    if use_vertexai:
        # Return empty string for Vertex AI mode (not used)
        return ""

    # GEMINI_API_KEY outranks the generic LLM_BINDING_API_KEY: gemini_embed
    # shares this lookup, and with a non-Gemini LLM binding that generic key
    # belongs to another provider and must not be sent to Google.
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("LLM_BINDING_API_KEY")
    if not key:
        raise ValueError(
            "Gemini API key not provided. "
            "Set GEMINI_API_KEY (or LLM_BINDING_API_KEY) in the environment."
        )
    return key


def _build_generation_config(
    base_config: dict[str, Any] | None,
    system_prompt: str | None,
    response_format: Any | None,
) -> types.GenerateContentConfig | None:
    config_data = dict(base_config or {})

    if system_prompt:
        if config_data.get("system_instruction"):
            config_data["system_instruction"] = (
                f"{config_data['system_instruction']}\n{system_prompt}"
            )
        else:
            config_data["system_instruction"] = system_prompt

    # Translate response_format to Gemini's native generation config fields.
    if response_format is not None:
        config_data.setdefault("response_mime_type", "application/json")
        schema = _normalize_gemini_response_schema(response_format)
        if schema is not None and "response_json_schema" not in config_data:
            config_data["response_json_schema"] = schema

    if "safety_settings" in config_data:
        config_data["safety_settings"] = _normalize_gemini_safety_settings(
            config_data["safety_settings"]
        )

    # Remove entries that are explicitly set to None to avoid type errors
    sanitized = {
        key: value
        for key, value in config_data.items()
        if value is not None and value != ""
    }

    if not sanitized:
        return None

    return types.GenerateContentConfig(**sanitized)


def _normalize_gemini_response_schema(response_format: Any) -> Any | None:
    """Extract a Gemini-compatible JSON schema from LightRAG/OpenAI inputs."""
    if response_format is None:
        return None

    if isinstance(response_format, dict):
        if response_format.get("type") == "json_object":
            return None

        if response_format.get("type") == "json_schema":
            json_schema = response_format.get("json_schema")
            if isinstance(json_schema, dict):
                schema = json_schema.get("schema")
                if isinstance(schema, dict):
                    return schema
                return json_schema

        return response_format

    return response_format


def _normalize_gemini_safety_settings(safety_settings: Any) -> Any:
    """Convert a category-to-threshold mapping to the SDK's native list shape.

    ``GeminiLLMOptions.safety_settings`` is documented and typed as a plain
    JSON object (e.g. ``{"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"}``), but
    ``types.GenerateContentConfig.safety_settings`` only accepts a list of
    ``{"category": ..., "threshold": ...}`` entries and rejects a bare dict.
    A value that is already a list (the SDK's own shape) passes through
    unchanged, and a single SDK entry (a dict with a ``category`` key) is
    wrapped in a list rather than read as a mapping. No harm category is
    named ``category``, so the two dict shapes cannot collide.
    """
    if not isinstance(safety_settings, dict):
        return safety_settings

    if "category" in safety_settings:
        return [safety_settings]

    return [
        {"category": category, "threshold": threshold}
        for category, threshold in safety_settings.items()
    ]


def _validate_gemini_response_format(response_format: Any | None) -> None:
    """Reject typed structured-output helpers; only dict payloads are supported."""
    if response_format is None or isinstance(response_format, dict):
        return

    raise TypeError(
        "gemini_complete_if_cache only supports dict response_format payloads; "
        "typed/Pydantic response_format values are not supported."
    )


def _usage_counts(usage: Any) -> dict[str, int]:
    """Map Gemini ``usage_metadata`` onto the token tracker's key names.

    Every google-genai count field is optional and may be ``None`` even on a
    successful response, and ``token_tracker`` may be any object with
    ``add_usage(dict)``, so the counts are normalized to ints here rather than
    left to the tracker. A missing total is the sum of the components; a
    reported total, including zero, is kept.

    Thinking tokens are reported in ``thoughts_token_count``, outside
    ``candidates_token_count``, but are generated and billed as output, so
    they count as completion tokens. ``cached_prompt_tokens`` (a subset of
    ``prompt_tokens``) is sent only when Gemini reports it; a reported zero
    is kept.
    """
    prompt_tokens = getattr(usage, "prompt_token_count", None) or 0
    completion_tokens = (getattr(usage, "candidates_token_count", None) or 0) + (
        getattr(usage, "thoughts_token_count", None) or 0
    )
    total_tokens = getattr(usage, "total_token_count", None)
    if total_tokens is None:
        total_tokens = prompt_tokens + completion_tokens
    counts = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    cached_tokens = getattr(usage, "cached_content_token_count", None)
    if cached_tokens is not None:
        counts["cached_prompt_tokens"] = cached_tokens
    return counts


def _format_history_messages(history_messages: list[dict[str, Any]] | None) -> str:
    if not history_messages:
        return ""

    history_lines: list[str] = []
    for message in history_messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        history_lines.append(f"[{role}] {content}")

    return "\n".join(history_lines)


def _extract_response_text(
    response: Any, extract_thoughts: bool = False
) -> tuple[str, str]:
    """
    Extract text content from Gemini response, separating regular content from thoughts.

    Args:
        response: Gemini API response object
        extract_thoughts: Whether to extract thought content separately

    Returns:
        Tuple of (regular_text, thought_text)
    """
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return ("", "")

    regular_texts: list[str] = []
    thought_texts: list[str] = []

    for candidate in candidates:
        if not getattr(candidate, "content", None):
            continue
        regular_parts: list[str] = []
        thought_parts: list[str] = []
        # Use 'or []' to handle None values from parts attribute
        for part in getattr(candidate.content, "parts", None) or []:
            text = getattr(part, "text", None)
            if not text:
                continue

            # Check if this part is thought content using the 'thought' attribute
            is_thought = getattr(part, "thought", False)

            if is_thought and extract_thoughts:
                thought_parts.append(text)
            elif not is_thought:
                regular_parts.append(text)

        # The parts of one candidate are consecutive pieces of one answer and
        # are joined as-is, as the SDK's own ``response.text`` does; a newline
        # here would land inside a word or a JSON string split across parts.
        # Separate candidates stay on separate lines.
        if regular_parts:
            regular_texts.append("".join(regular_parts))
        if thought_parts:
            thought_texts.append("".join(thought_parts))

    return ("\n".join(regular_texts), "\n".join(thought_texts))


# Safety-family finish reasons are provider moderation / policy verdicts, not
# caller-budget truncation: they raise the non-retryable
# ContentPolicyViolationError whether or not partial text exists. Resolved from
# the SDK enum members; the name fallback keeps the set usable on an SDK that
# predates a member (the enum is a str enum, so the raw name compares equal).
# OTHER, LANGUAGE and the MALFORMED_* family are deliberately absent: they are
# not moderation. Sources: docs/design/LLMContentModeration.md.
_SAFETY_FINISH_REASONS = frozenset(
    getattr(types.FinishReason, name, name)
    for name in (
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
        "MODEL_ARMOR",
        "ESCALATION",
        "PUP_LIMITED_DISABLED",
    )
)

_UNSPECIFIED_BLOCK_REASONS = frozenset(
    {"BLOCKED_REASON_UNSPECIFIED", "BLOCK_REASON_UNSPECIFIED"}
)


def _content_policy_reason(payload: Any) -> str | None:
    """Return the provider moderation verdict on a response or stream chunk.

    Two surfaces carry a verdict: ``prompt_feedback.block_reason`` (the prompt
    was rejected before generation, so candidates may be absent) and a
    safety-family ``finish_reason`` on any candidate (generation was stopped by
    policy). Both are deterministic for a given prompt, so callers raise the
    non-retryable ``ContentPolicyViolationError`` rather than retrying or
    returning flagged text. Returns a reason descriptor naming the verdict, or
    ``None`` when the payload carries no policy verdict.
    """
    prompt_feedback = getattr(payload, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)
    # Every set block reason is a prompt block, OTHER ("unknown reasons")
    # included; only the proto default (the SDK spells it
    # BLOCKED_REASON_UNSPECIFIED, the REST docs BLOCK_REASON_UNSPECIFIED) is not.
    if (
        block_reason is not None
        and str(getattr(block_reason, "name", block_reason))
        not in _UNSPECIFIED_BLOCK_REASONS
    ):
        name = getattr(block_reason, "name", block_reason)
        return f"prompt_feedback.block_reason={name}"

    # Every candidate, not just the first: _extract_response_text joins the
    # text of all of them, so one flagged candidate taints the result.
    for candidate in getattr(payload, "candidates", None) or []:
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason in _SAFETY_FINISH_REASONS:
            name = getattr(finish_reason, "name", finish_reason)
            return f"finish_reason={name}"
    return None


def _is_length_limited(payload: Any) -> bool:
    """Whether any candidate stopped because generation hit MAX_TOKENS."""
    return any(
        getattr(candidate, "finish_reason", None) == types.FinishReason.MAX_TOKENS
        for candidate in getattr(payload, "candidates", None) or ()
    )


# ContentPolicyViolationError (provider moderation verdicts: a safety-family
# finish_reason or prompt_feedback.block_reason) is deliberately absent from the
# retry predicate below, like EmptyTruncatedResponseError: the verdict is
# deterministic for a given prompt, so retrying re-buys the same rejection at
# full price. A caller that wants another attempt must change the input.
@retry(
    stop=_COMPLETE_RETRY.stop,
    wait=_COMPLETE_RETRY.wait,
    retry=(
        retry_if_exception_type(google_api_exceptions.InternalServerError)
        | retry_if_exception_type(google_api_exceptions.ServiceUnavailable)
        | retry_if_exception_type(google_api_exceptions.ResourceExhausted)
        | retry_if_exception_type(google_api_exceptions.GatewayTimeout)
        | retry_if_exception_type(google_api_exceptions.BadGateway)
        | retry_if_exception_type(google_api_exceptions.DeadlineExceeded)
        | retry_if_exception_type(google_api_exceptions.Aborted)
        | retry_if_exception_type(google_api_exceptions.Unknown)
        | retry_if_exception_type(google_genai_errors.ServerError)
        | retry_if_exception(_is_retryable_gemini_client_error)
        | retry_if_exception_type(InvalidResponseError)
    ),
    # Surface the last attempt's own exception rather than tenacity.RetryError,
    # so the document's error_msg carries Gemini's message and callers can
    # still catch google.genai.errors.APIError.
    reraise=True,
)
async def gemini_complete_if_cache(
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    enable_cot: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    token_tracker: Any | None = None,
    stream: bool | None = None,
    response_format: Any | None = None,
    keyword_extraction: bool = False,
    entity_extraction: bool = False,
    generation_config: dict[str, Any] | None = None,
    timeout: int | None = None,
    image_inputs: list[Any] | None = None,
    max_tokens: int | None = None,
    **_: Any,
) -> str | AsyncIterator[str]:
    """
    Complete a prompt using Gemini's API with Chain of Thought (COT) support.

    This function supports automatic integration of reasoning content from Gemini models
    that provide Chain of Thought capabilities via the thinking_config API feature.

    Structured output note:
    - This adapter accepts OpenAI-style ``response_format`` and translates it
      to Gemini's native generation config fields.
    - ``response_format={"type": "json_object"}`` maps to
      ``response_mime_type="application/json"``.
    - Dict-form ``json_schema`` payloads map to
      ``response_mime_type="application/json"`` plus
      ``response_json_schema=<schema>``.
    - Typed/Pydantic ``response_format`` helpers are rejected explicitly.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      compatibility shims; when no explicit ``response_format`` is supplied,
      they are mapped to ``{"type": "json_object"}``.

    COT Integration:
    - When enable_cot=True: Thought content is wrapped in <think>...</think> tags
      on the streaming path. A non-streaming result never carries thoughts,
      and one with no regular text raises like any empty response.
    - When enable_cot=False: Thought content is filtered out, only regular content returned
    - Thought content is identified by the 'thought' attribute on response parts
    - Requires thinking_config to be enabled in generation_config for API to return thoughts

    Args:
        model: The Gemini model to use.
        prompt: The prompt to complete.
        system_prompt: Optional system prompt to include.
        history_messages: Optional list of previous messages in the conversation.
        api_key: Optional Gemini API key. If None, uses environment variable.
        base_url: Optional custom API endpoint.
        generation_config: Optional generation configuration dict.
        response_format: OpenAI-style structured output control translated to
            Gemini generation config. ``{"type": "json_object"}`` maps to
            ``response_mime_type="application/json"``; dict-form
            ``json_schema`` payloads map to ``response_json_schema``.
            Typed/Pydantic response_format values are rejected.
        token_tracker: Optional token usage tracker for monitoring API usage.
        stream: Whether to stream the response.
        hashing_kv: Storage interface (for interface parity with other bindings).
        enable_cot: Whether to include Chain of Thought content in the response.
        timeout: Request timeout in seconds (will be converted to milliseconds for Gemini API).
        max_tokens: Generic output-length cap (as forwarded via LightRAG's
            provider-agnostic ``llm_model_kwargs``). Mapped to Gemini's native
            ``max_output_tokens`` unless ``generation_config`` already sets it.
        **_: Additional keyword arguments (ignored).

    Returns:
        The completed text (with COT content if enable_cot=True) or an async iterator
        of text chunks if streaming. COT content is wrapped in <think>...</think> tags.

    Raises:
        RuntimeError: If the response from Gemini is empty.
        ValueError: If API key is not provided or configured.
        ContentPolicyViolationError: If provider moderation rejected the prompt
            (``prompt_feedback.block_reason``) or stopped generation with a
            safety-family ``finish_reason``, with or without partial text,
            streaming or not. Not retried; flagged text is never returned.
        google.genai.errors.APIError: When the SDK call fails. 5xx responses
            are retried up to three attempts first; a 429 is retried with
            backoff (honoring ``RetryInfo``) within the call's timeout. The
            last attempt's exception is raised as-is, never wrapped in
            ``tenacity.RetryError``.
        With ``stream=True``, a failure before the first chunk is retried the
        same way and raised by the await; a later failure comes from the
        iterator and is not retried.
    """
    key = _ensure_api_key(api_key)
    # Convert timeout from seconds to milliseconds for Gemini API; <= 0 or
    # unset leaves the SDK default in place.
    timeout = provider_timeout(timeout)
    timeout_ms = timeout * 1000 if timeout else None
    client = _get_gemini_client(key, base_url, timeout_ms)

    # Deprecation shims: map legacy boolean flags to response_format only when
    # an explicit response_format was not supplied.
    if response_format is None:
        if entity_extraction:
            warnings.warn(
                "gemini_complete_if_cache(entity_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            response_format = {"type": "json_object"}
        elif keyword_extraction:
            warnings.warn(
                "gemini_complete_if_cache(keyword_extraction=True) is deprecated; "
                "pass response_format={'type': 'json_object'} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            response_format = {"type": "json_object"}
    _validate_gemini_response_format(response_format)
    if response_format is not None:
        enable_cot = False

    history_block = _format_history_messages(history_messages)
    prompt_sections = []
    if history_block:
        prompt_sections.append(history_block)
    prompt_sections.append(f"[user] {prompt}")
    combined_prompt = "\n".join(prompt_sections)

    if max_tokens is not None and (
        generation_config is None or generation_config.get("max_output_tokens") is None
    ):
        generation_config = {
            **(generation_config or {}),
            "max_output_tokens": max_tokens,
        }

    config_obj = _build_generation_config(
        generation_config,
        system_prompt=system_prompt,
        response_format=response_format,
    )

    if image_inputs:
        from lightrag.llm._vision_utils import normalize_image_inputs

        normalized_images = normalize_image_inputs(image_inputs)
        parts: list[Any] = [combined_prompt]
        parts.extend(
            types.Part.from_bytes(data=img.raw_bytes, mime_type=img.mime_type)
            for img in normalized_images
        )
        contents: list[Any] = [parts]
    else:
        contents = [combined_prompt]

    request_kwargs: dict[str, Any] = {
        "model": model,
        "contents": contents,
    }
    if config_obj is not None:
        request_kwargs["config"] = config_obj

    if stream:
        # The SDK request starts on first iteration, so fetch one chunk inside
        # this retry-decorated coroutine. Later failures stay with the consumer
        # to avoid duplicating output. A returned stream that is never iterated
        # keeps its response open until it is garbage-collected, and its token
        # usage is not recorded.
        stream_iter = await client.aio.models.generate_content_stream(**request_kwargs)
        first_chunk = await anext(stream_iter, None)

        async def _stream_with_first_chunk() -> AsyncIterator[Any]:
            if first_chunk is None:
                return
            yield first_chunk
            async for chunk in stream_iter:
                yield chunk

        async def _async_stream() -> AsyncIterator[str]:
            # COT state tracking for streaming
            cot_active = False
            cot_started = False
            initial_content_seen = False
            length_limited = False
            usage_metadata = None
            regular_decoder = StreamingUnicodeDecoder()
            thought_decoder = StreamingUnicodeDecoder()

            try:
                async for chunk in _stream_with_first_chunk():
                    usage = getattr(chunk, "usage_metadata", None)
                    if usage is not None:
                        usage_metadata = usage

                    # A moderation verdict can arrive on a terminal chunk with no
                    # text, so check before extracting content. Raising here lands
                    # in the except branch below (closes COT, re-raises); a blocked
                    # stream must fail loud rather than end empty and successful.
                    # The finally block below records the usage seen so far.
                    policy_reason = _content_policy_reason(chunk)
                    if policy_reason is not None:
                        message = (
                            "Gemini stream stopped by provider content policy "
                            f"({policy_reason})"
                        )
                        logger.error(message)
                        raise ContentPolicyViolationError(message)

                    # Latch MAX_TOKENS across chunks: a trailing usage-only
                    # chunk with no candidates must not clear the flag.
                    if _is_length_limited(chunk):
                        length_limited = True

                    # Extract both regular and thought content
                    regular_text, thought_text = _extract_response_text(
                        chunk, extract_thoughts=True
                    )

                    if enable_cot:
                        # Process thought content before regular content so a
                        # chunk carrying both thought and answer parts emits its
                        # thought text before closing the COT section (matching
                        # the non-streaming path).
                        if thought_text:
                            if not initial_content_seen and not cot_started:
                                # Start COT section
                                yield "<think>"
                                cot_active = True
                                cot_started = True

                            # Yield thought content if COT is active
                            if cot_active:
                                if text := thought_decoder.feed(thought_text):
                                    yield text

                        # Process regular content
                        if regular_text:
                            if not initial_content_seen:
                                initial_content_seen = True

                            # Close COT section if it was active
                            if cot_active:
                                if tail := thought_decoder.flush():
                                    yield tail
                                yield "</think>"
                                cot_active = False

                            # Process and yield regular content
                            if text := regular_decoder.feed(regular_text):
                                yield text
                    else:
                        # COT disabled - only yield regular content
                        if regular_text:
                            if text := regular_decoder.feed(regular_text):
                                yield text

                if tail := regular_decoder.flush():
                    yield tail
                # Ensure COT is properly closed if still active
                if cot_active:
                    if tail := thought_decoder.flush():
                        yield tail
                    yield "</think>"
                    cot_active = False
                if length_limited:
                    logger.warning(
                        "Gemini stream truncated by token limit "
                        "(finish_reason=MAX_TOKENS), returning partial content"
                    )
                    yield TruncatedResponse("")

            except Exception:
                # Try to close COT tag before re-raising
                if cot_active:
                    try:
                        yield "</think>"
                    except Exception:
                        pass
                raise
            finally:
                # Track token usage after streaming completes
                if token_tracker and usage_metadata:
                    token_tracker.add_usage(_usage_counts(usage_metadata))
                # A moderation verdict (or a consumer that stops early) leaves
                # the SDK stream suspended mid-response; close it rather than
                # leaving the response open until garbage collection. A no-op
                # on a stream that already ended.
                aclose = getattr(stream_iter, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception as close_error:  # noqa: BLE001 - cleanup only
                        logger.warning(f"Failed to close Gemini stream: {close_error}")

        return _async_stream()

    # Non-streaming: use native async client
    response = await client.aio.models.generate_content(**request_kwargs)

    # Extract both regular text and thought text
    regular_text, thought_text = _extract_response_text(response, extract_thoughts=True)

    # Apply COT filtering logic based on enable_cot parameter
    if enable_cot:
        # Include thought content wrapped in <think> tags
        if thought_text and thought_text.strip():
            if not regular_text or regular_text.strip() == "":
                # Only thought content available
                final_text = f"<think>{thought_text}</think>"
            else:
                # Both content types present: prepend thought to regular content
                final_text = f"<think>{thought_text}</think>{regular_text}"
        else:
            # No thought content, use regular content only
            final_text = regular_text or ""
    else:
        # Filter out thought content, return only regular content
        final_text = regular_text or ""

    candidates = getattr(response, "candidates", None)
    length_limited = _is_length_limited(response)
    finish_reason = (
        types.FinishReason.MAX_TOKENS
        if length_limited
        else (getattr(candidates[0], "finish_reason", None) if candidates else None)
    )

    # Count usage BEFORE the empty-response validation below: the request
    # consumed its budget whether or not the response is usable — a thinking
    # model that burned the whole output budget on its reasoning trace is
    # exactly the case that raises, and omitting it would under-report by a
    # full-budget generation. The streaming path already tracks in a finally.
    usage = getattr(response, "usage_metadata", None)
    if token_tracker and usage:
        token_tracker.add_usage(_usage_counts(usage))

    # A provider moderation verdict (input-side prompt_feedback.block_reason, or
    # a safety-family finish_reason) is deterministic: fail fast with the typed
    # non-retryable error, naming the reason. Checked before the empty-response
    # validation so a blocked prompt with absent candidates is not misreported as
    # "model produced no output", and before the truncation return so flagged
    # partial text is never returned or cached as a complete answer. Only the
    # length is logged, never the flagged content.
    policy_reason = _content_policy_reason(response)
    if policy_reason is not None:
        message = (
            "Gemini content policy violation "
            f"({policy_reason}, content_len={len(final_text)})"
        )
        logger.error(message)
        raise ContentPolicyViolationError(message)

    def _empty_response_error(thought_len: int) -> Exception:
        """Diagnose an empty Gemini response the way the OpenAI binding does.

        The exception TYPE selects the retry policy: token-limit exhaustion is
        deterministic for a given prompt and output budget, so it returns
        ``EmptyTruncatedResponseError`` — absent from the retry predicate —
        and fails after ONE request instead of buying two more full-budget
        generations plus backoff. Every other empty response keeps the
        retryable ``InvalidResponseError``: those are sampling artifacts a
        fresh attempt can genuinely fix.
        """
        usage_metadata = getattr(response, "usage_metadata", None)
        diagnostics = format_response_diagnostics(
            finish_reason=getattr(finish_reason, "name", finish_reason),
            candidates_token_count=getattr(
                usage_metadata, "candidates_token_count", None
            ),
            thoughts_token_count=getattr(usage_metadata, "thoughts_token_count", None),
            thought_len=thought_len,
        )
        if length_limited:
            hint = empty_length_truncated_hint(
                "consider raising GEMINI_LLM_MAX_OUTPUT_TOKENS or disabling "
                "thinking mode",
                reasoning_consumed_budget=bool(thought_len),
            )
        elif thought_len:
            hint = (
                "model returned reasoning-only output (thoughts are stripped "
                "on this path); consider disabling thinking mode for this role"
            )
        else:
            hint = "model produced no output"
        message = f"Received empty content from Gemini API ({diagnostics}): {hint}"
        logger.error(message)
        if length_limited:
            return EmptyTruncatedResponseError(message)
        return InvalidResponseError(message)

    if not final_text:
        raise _empty_response_error(len((thought_text or "").strip()))

    if "\\u" in final_text:
        final_text = safe_unicode_decode(final_text.encode("utf-8"))

    final_text = remove_think_tags(final_text)

    # A reasoning-only response reaches here with final_text ==
    # "<think>...</think>" when enable_cot=True, which the line above strips
    # to nothing. Empty AFTER sanitization is the same broken response as
    # empty before it, so it raises the same way the enable_cot=False path
    # does: fail fast on the token limit, retry otherwise.
    if not final_text.strip():
        raise _empty_response_error(len((thought_text or "").strip()))

    # Flag token-limit truncation so the cache layer skips persisting partial
    # output. Must stay the last transformation of final_text: any later
    # string operation would rebuild a plain str and drop the marker.
    if length_limited:
        logger.warning(
            "Gemini response truncated by token limit "
            f"(finish_reason=MAX_TOKENS, content_len={len(final_text)}), returning partial content"
        )
        final_text = TruncatedResponse(final_text)

    logger.debug("Gemini response length: %s", len(final_text))
    return final_text


async def gemini_model_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    response_format: Any | None = None,
    keyword_extraction: bool = False,
    entity_extraction: bool = False,
    **kwargs: Any,
) -> str | AsyncIterator[str]:
    apply_llm_timeout(kwargs)
    # Accept legacy keyword if passed via kwargs to preserve backwards compat.
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)
    hashing_kv = kwargs.get("hashing_kv")
    model_name = None
    if hashing_kv is not None:
        model_name = hashing_kv.global_config.get("llm_model_name")
    if model_name is None:
        model_name = kwargs.pop("model_name", None)
    if model_name is None:
        raise ValueError("Gemini model name not provided in configuration.")

    return await gemini_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        response_format=response_format,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(
    embedding_dim=1536,
    max_token_size=2048,
    model_name="gemini-embedding-001",
    supports_asymmetric=True,
    # Gemini returns 3072-dimensional vectors unless output_dimensionality is
    # sent, so the declared dimension must reach the call.
    send_dimensions=True,
)
@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    retry=retry_if_exception(_embed_retry_unspent)
    & (
        retry_if_exception_type(google_api_exceptions.InternalServerError)
        | retry_if_exception_type(google_api_exceptions.ServiceUnavailable)
        | retry_if_exception_type(google_api_exceptions.ResourceExhausted)
        | retry_if_exception_type(google_api_exceptions.GatewayTimeout)
        | retry_if_exception_type(google_api_exceptions.BadGateway)
        | retry_if_exception_type(google_api_exceptions.DeadlineExceeded)
        | retry_if_exception_type(google_api_exceptions.Aborted)
        | retry_if_exception_type(google_api_exceptions.Unknown)
        | retry_if_exception_type(google_genai_errors.ServerError)
        | retry_if_exception(_is_retryable_gemini_client_error)
    ),
    # Same as gemini_complete_if_cache: raise the last attempt's exception.
    reraise=True,
)
async def gemini_embed(
    texts: list[str],
    model: str = "gemini-embedding-001",
    base_url: str | None = None,
    api_key: str | None = None,
    embedding_dim: int | None = None,
    max_token_size: int | None = None,
    task_type: str | None = None,
    timeout: int | None = None,
    token_tracker: Any | None = None,
    context: str = "document",
) -> np.ndarray:
    """Generate embeddings for a list of texts using Gemini's API.

    This function uses Google's Gemini embedding model to generate text embeddings.
    It supports dynamic dimension control and automatic normalization for dimensions
    less than 3072.

    Args:
        texts: List of texts to embed.
        model: The Gemini embedding model to use. Default is "gemini-embedding-001".
        base_url: Optional custom API endpoint.
        api_key: Optional Gemini API key. If None, uses environment variables.
        embedding_dim: Optional embedding dimension for dynamic dimension reduction.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper.
            Do NOT manually pass this parameter when calling the function directly.
            The dimension is controlled by the @wrap_embedding_func_with_attrs decorator
            or the EMBEDDING_DIM environment variable.
            Supported range: 128-3072. Recommended values: 768, 1536, 3072.
        max_token_size: Maximum tokens per text. This parameter is automatically
            injected by the EmbeddingFunc wrapper when the underlying function
            signature supports it (via inspect.signature check). Gemini API will
            automatically truncate texts exceeding this limit (autoTruncate=True
            by default), so no client-side truncation is needed.
        task_type: Task type for embedding optimization. Default is "RETRIEVAL_DOCUMENT".
            Supported types: SEMANTIC_SIMILARITY, CLASSIFICATION, CLUSTERING,
            RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, CODE_RETRIEVAL_QUERY,
            QUESTION_ANSWERING, FACT_VERIFICATION.
        timeout: Request timeout in seconds (will be converted to milliseconds for Gemini API).
            None (the default) uses LightRAG's ``default_embedding_timeout``
            inside a LightRAG embedding call; 0 or a negative value, or None
            outside one, keeps the SDK default.
        token_tracker: Optional token usage tracker for monitoring API usage.
            Only Vertex AI reports embedding input tokens; in Gemini Developer
            API mode nothing is recorded.
        context: The embedding context - "query" for search queries, "document" for indexed content.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper
            when supports_asymmetric=True. Default is "document".

    Returns:
        A numpy array of embeddings, one per input text. For dimensions < 3072,
        the embeddings are L2-normalized to ensure optimal semantic similarity performance.

    Raises:
        ValueError: If API key is not provided or configured.
        RuntimeError: If the response from Gemini is invalid or empty.
        google.genai.errors.APIError: When the SDK call fails. 5xx responses
            are retried up to three attempts first; a 429 is retried with
            backoff (honoring ``RetryInfo``) within the call's timeout. The
            last attempt's exception is raised as-is, never wrapped in
            ``tenacity.RetryError``.

    Note:
        - For dimension 3072: Embeddings are already normalized by the API
        - For dimensions < 3072: Embeddings are L2-normalized after retrieval
        - Normalization ensures accurate semantic similarity via cosine distance
        - Gemini API automatically truncates texts exceeding max_token_size (autoTruncate=True)
        - On Vertex AI, Gemini and MaaS embedding models get one request per text
    """
    # Note: max_token_size is received but not used for client-side truncation.
    # Gemini API handles truncation automatically with autoTruncate=True (default).
    _ = max_token_size  # Acknowledge parameter to avoid unused variable warning

    key = _ensure_api_key(api_key)
    # Convert timeout from seconds to milliseconds for Gemini API; <= 0 or
    # unset keeps the SDK default (no http_options timeout).
    timeout = embedding_timeout(timeout)
    timeout_ms = timeout * 1000 if timeout else None
    client = _get_gemini_client(key, base_url, timeout_ms)

    # Prepare embedding configuration
    config_kwargs: dict[str, Any] = {}

    # Add task_type to config
    if task_type is None:
        if context == "query":
            task_type = "RETRIEVAL_QUERY"
        elif context == "document":
            task_type = "RETRIEVAL_DOCUMENT"
        else:
            task_type = "RETRIEVAL_DOCUMENT"  # Default for backward compatibility
    config_kwargs["task_type"] = task_type

    # Add output_dimensionality if embedding_dim is provided
    if embedding_dim is not None:
        config_kwargs["output_dimensionality"] = embedding_dim

    # Create config object if we have parameters
    config_obj = types.EmbedContentConfig(**config_kwargs) if config_kwargs else None

    # One ``Content`` per text. A plain list of strings is one request for one
    # vector per string only on the older models: ``gemini-embedding-2`` reads
    # it as the parts of a single content and returns one aggregated vector.
    # Separate ``Content`` objects mean one vector each on every model.
    contents = [types.Content(parts=[types.Part(text=text)]) for text in texts]
    request_kwargs: dict[str, Any] = {"model": model}
    if config_obj is not None:
        request_kwargs["config"] = config_obj

    # On Vertex AI the Gemini and MaaS embedding models take one text per
    # request. Google's other text models there, and every model on the
    # Developer API, take the whole batch.
    batches = [contents]
    if contents and _use_vertexai() and ("gemini" in model or "maas" in model):
        batches = [[content] for content in contents]

    # Each request is retried on its own with this function's policy: retrying
    # the batch would resend the texts already embedded. The 429 budget is the
    # batch's, so each request gets what the earlier ones left of it.
    batch_start = time.monotonic()
    waited = 0.0
    vectors = []
    for batch in batches:
        spent = max(time.monotonic() - batch_start, waited)
        policy = _embed_retry(
            lambda state, spent=spent: embedding_rate_limit_budget(state) - spent
        )
        retrying = gemini_embed.func.retry.copy(stop=policy.stop, wait=policy.wait)
        try:
            # Use native async client for embedding
            response = await retrying(
                client.aio.models.embed_content, contents=batch, **request_kwargs
            )
        except Exception as e:
            e._gemini_retries_spent = True
            raise
        finally:
            waited += retrying.statistics.get("idle_for", 0.0)

        # Extract embeddings from response
        if not hasattr(response, "embeddings") or not response.embeddings:
            raise RuntimeError("Gemini response did not contain embeddings.")

        vectors.extend(
            np.array(e.values, dtype=np.float32) for e in response.embeddings
        )
        _report_embedding_tokens(response, token_tracker)

    # Convert embeddings to numpy array
    embeddings = np.array(vectors)

    # Apply L2 normalization for dimensions < 3072
    # The 3072 dimension embedding is already normalized by Gemini API
    if embedding_dim and embedding_dim < 3072:
        # Normalize each embedding vector to unit length
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        embeddings = embeddings / norms
        logger.debug(
            f"Applied L2 normalization to {len(embeddings)} embeddings of dimension {embedding_dim}"
        )

    logger.debug(
        f"Generated {len(embeddings)} Gemini embeddings with dimension {embeddings.shape[1]}"
    )

    return embeddings


def _embedding_input_tokens(response: Any) -> int | None:
    """Input tokens of an embedding batch, or None when Gemini did not count them.

    Only Vertex AI reports them, per embedding in ``statistics.token_count``;
    the Gemini Developer API response carries no token count at all, and
    ``EmbedContentResponse`` has no ``usage_metadata``. A batch in which any
    row lacks the count is not reported: a partial sum would under-count.
    """
    total = 0.0
    for item in getattr(response, "embeddings", None) or []:
        count = getattr(getattr(item, "statistics", None), "token_count", None)
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            return None
        if not math.isfinite(count):
            return None
        total += count
    tokens = round(total)
    return tokens if tokens > 0 else None


def _report_embedding_tokens(response: Any, token_tracker: Any | None) -> None:
    """Report a Gemini embedding batch's input tokens to the tracker and monitor."""
    tokens = _embedding_input_tokens(response)
    if tokens is None:
        return
    if token_tracker:
        token_tracker.add_usage({"prompt_tokens": tokens, "total_tokens": tokens})
    # For the embedding token counter check; a no-op unless one is running.
    report_embedding_usage(tokens)


__all__ = [
    "gemini_complete_if_cache",
    "gemini_model_complete",
    "gemini_embed",
]
