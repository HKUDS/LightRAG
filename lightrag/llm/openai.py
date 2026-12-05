from ..utils import verbose_debug, VERBOSE_DEBUG
import asyncio
import email.utils
import math
import os
import logging
import time
import warnings
from json import JSONDecodeError

import inspect
from collections.abc import AsyncIterator, Callable

import pipmaster as pm
import tiktoken

# install specific modules
if not pm.is_installed("openai"):
    pm.install("openai")

from openai import (
    APIConnectionError,
    APIStatusError,
    RateLimitError,
    APITimeoutError,
    InternalServerError,
    BadRequestError,
)


from tenacity import (
    RetryCallState,
    retry,
    wait_exponential,
    retry_if_exception,
    retry_if_exception_type,
)
from lightrag.constants import DEFAULT_EMBEDDING_TIMEOUT, DEFAULT_LLM_TIMEOUT
from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    embedding_timeout,
    get_env_value,
    provider_timeout,
    wrap_embedding_func_with_attrs,
    safe_unicode_decode,
    StreamingUnicodeDecoder,
    empty_length_truncated_hint,
    logger,
    TruncatedResponse,
)

from lightrag.api import __api_version__
from lightrag.exceptions import ContentPolicyViolationError, EmptyTruncatedResponseError
from lightrag.tiktoken_cache import load_tiktoken_encoding
from lightrag.llm._error_utils import (
    CONTENT_POLICY_FINISH_REASONS,
    is_content_policy_error,
    is_permanent_rate_limit_error,
)

import numpy as np
import base64
from typing import Any, Union

from dotenv import load_dotenv

# Try to import Langfuse for LLM observability (optional)
# Falls back to standard OpenAI client if not available
# Langfuse requires proper configuration to work correctly
LANGFUSE_ENABLED = False
try:
    # Check if required Langfuse environment variables are set
    langfuse_public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key = os.environ.get("LANGFUSE_SECRET_KEY")

    # Only enable Langfuse if both keys are configured
    if langfuse_public_key and langfuse_secret_key:
        from langfuse.openai import AsyncOpenAI  # type: ignore[import-untyped]

        LANGFUSE_ENABLED = True
        logger.info("Langfuse observability enabled for OpenAI client")
    else:
        from openai import AsyncOpenAI

        logger.debug(
            "Langfuse environment variables not configured, using standard OpenAI client"
        )
except ImportError:
    from openai import AsyncOpenAI

    logger.debug("Langfuse not available, using standard OpenAI client")

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)


def _chat_usage_counts(usage: Any) -> dict[str, int]:
    counts = {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "total_tokens": getattr(usage, "total_tokens", 0),
    }
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", None)
    if cached_tokens is not None:
        counts["cached_prompt_tokens"] = cached_tokens
    return counts


class InvalidResponseError(Exception):
    """Custom exception class for triggering retry mechanism"""

    pass


_INVALID_RESPONSE_SNIPPET_CHARS = 200


def _describe_invalid_response(response: Any) -> str:
    """Return the detail appended to the invalid-response error message.

    Empty for a completion object (or ``None``): "no usable choices" has
    nothing more to show. For anything else -- an OpenAI-compatible gateway
    answering HTTP 200 with an HTML or plain-text error page, which the SDK
    hands back as a ``str`` -- name the type and quote the start of the body,
    so the log and the document's error message show what the gateway said.
    """
    if response is None or hasattr(response, "choices"):
        return ""
    text = response if isinstance(response, str) else repr(response)
    snippet = " ".join(text.split())
    if len(snippet) > _INVALID_RESPONSE_SNIPPET_CHARS:
        snippet = snippet[:_INVALID_RESPONSE_SNIPPET_CHARS] + "..."
    return f": expected a chat completion, got {type(response).__name__}: {snippet!r}"


class TransientBadRequestError(Exception):
    """Wrapper to trigger retry on transient HTTP 400 errors.

    Some 400s are not genuine client errors: the OpenAI API (or a proxy in
    front of it) intermittently returns "We could not parse the JSON body of
    your request" when the request body is corrupted/truncated in transit.
    These succeed on retry, so we re-raise them as this retryable type while
    letting genuine 400s (bad params, content policy, etc.) fail fast.
    """

    pass


# Retry ownership moved wholly to tenacity when the client stopped carrying the
# SDK's own loop (``max_retries=0``), so the outer loop has to cover everything
# the SDK's body-blind ``_should_retry`` used to: 408 request timeouts and 409
# lock timeouts. Neither is matched by any other predicate here -- ``_make_status_error``
# maps 409 to ConflictError and has no branch for 408 at all, so it arrives as a
# bare APIStatusError. (429 and >=500 are covered by the RateLimitError and
# InternalServerError predicates.)
_TRANSIENT_STATUS_CODES = frozenset({408, 409})


def _is_transient_status_error(error: BaseException) -> bool:
    """tenacity predicate: retry the transient statuses the SDK used to retry."""
    return (
        isinstance(error, APIStatusError)
        and getattr(error, "status_code", None) in _TRANSIENT_STATUS_CODES
    )


def _is_retryable_rate_limit_error(error: BaseException) -> bool:
    """tenacity predicate: retry 429s, except permanent spend stops.

    Used instead of ``retry_if_exception_type(RateLimitError)`` so a permanent
    spend stop fails on the first attempt instead of paying the full backoff
    window. Either way the caller receives the original RateLimitError (the
    decorators set ``reraise=True``), so upstream ``except RateLimitError`` /
    ``isinstance`` checks keep working and the doc-status failure summary
    carries the provider's own message -- the LiteLLM budget figures, or
    OpenAI's billing pointer. See :mod:`lightrag.llm._error_utils` for what
    counts as permanent.
    """
    return isinstance(error, RateLimitError) and not is_permanent_rate_limit_error(
        error
    )


# A throughput 429 gets its own schedule. The transient-error schedule (three
# attempts, 4 s apart) is over in 8 s, while provider quotas are counted per
# minute, so a throttled call failed long before its window refilled. A 429 is
# instead retried with backoff that doubles from 4 s up to 60 s, never sooner
# than the server's ``Retry-After``, for as long as the call's time budget
# (``_rate_limit_budget``) allows. A budget too short for that schedule never
# gives a 429 less than the transient schedule did: three attempts, 4 s apart.
# Every other retryable error keeps its three attempts and its decorator's own
# wait.
_TRANSIENT_MAX_ATTEMPTS = 3
_RATE_LIMIT_FIRST_WAIT = 4.0
_RATE_LIMIT_MAX_WAIT = 60.0


def _retry_after_seconds(error: BaseException | None) -> float | None:
    """The server's ``retry-after-ms`` / ``Retry-After`` hint in seconds, or None.

    Reads the forms the SDK's own retry loop read before ``max_retries=0``
    turned it off: milliseconds, seconds, or an HTTP date. A missing,
    unparsable or non-finite value is None; a past date is negative.
    """
    headers = getattr(getattr(error, "response", None), "headers", None)
    if headers is None:
        return None
    seconds: float | None = None
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        try:
            seconds = float(raw_ms) / 1000
        except ValueError:
            seconds = None
    raw = headers.get("retry-after")
    if (seconds is None or not math.isfinite(seconds)) and raw is not None:
        try:
            seconds = float(raw)
        except ValueError:
            date = email.utils.parsedate_tz(raw)
            try:
                seconds = email.utils.mktime_tz(date) - time.time() if date else None
            except (OverflowError, ValueError):
                seconds = None
    if seconds is None or not math.isfinite(seconds):
        return None
    return seconds


def _rate_limit_backoff(attempt_number: int) -> float:
    """The 429 backoff after attempt ``attempt_number``: 4, 8, 16, 32, then 60 s."""
    doublings = min(max(attempt_number - 1, 0), 8)
    return min(_RATE_LIMIT_MAX_WAIT, _RATE_LIMIT_FIRST_WAIT * 2**doublings)


def _rate_limit_wait(attempt_number: int, retry_after: float | None) -> float:
    """Seconds to wait after a throughput 429: the backoff, or the server's
    ``Retry-After`` when that is longer, capped at 60 s."""
    backoff = _rate_limit_backoff(attempt_number)
    if retry_after is not None and retry_after > backoff:
        return min(_RATE_LIMIT_MAX_WAIT, retry_after)
    return backoff


def _rate_limit_budget(timeout: Any, default: float) -> float:
    """Seconds of 429 retrying one call may take: its own timeout.

    LightRAG's worker queue cancels a call after twice the timeout it was
    sized from. A retry that starts within one timeout of the first attempt
    still has its full request timeout before that cap, so the caller gets the
    provider's 429 rather than a worker timeout. Raising ``EMBEDDING_TIMEOUT``
    / ``LLM_TIMEOUT`` therefore lengthens the 429 window too. Without a
    positive numeric timeout (outside LightRAG, or an ``httpx.Timeout``),
    ``default`` applies.
    """
    timeout = provider_timeout(timeout)
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        return float(timeout)
    return default


class _RateLimitAwareRetry:
    """tenacity ``wait`` and ``stop`` callables for the OpenAI-SDK bindings.

    ``transient_wait`` is the decorator's wait for every error but a
    throughput 429; ``budget`` maps the retry state to the seconds of 429
    retrying the call may take (see ``_rate_limit_budget``).
    """

    def __init__(
        self,
        transient_wait: Callable[[RetryCallState], float],
        budget: Callable[[RetryCallState], float],
    ) -> None:
        self._transient_wait = transient_wait
        self._budget = budget

    @staticmethod
    def _rate_limit_error(retry_state: RetryCallState) -> BaseException | None:
        outcome = retry_state.outcome
        error = outcome.exception() if outcome is not None else None
        return error if _is_retryable_rate_limit_error(error) else None

    def _rate_limit_plan(self, retry_state: RetryCallState) -> float | None:
        """Seconds to wait before retrying this throughput 429, or None to stop.

        ``wait`` and ``stop`` both read it, so they cannot disagree.
        """
        attempt = retry_state.attempt_number
        retry_after = _retry_after_seconds(self._rate_limit_error(retry_state))
        # What the server asks for, uncapped: a hint beyond the budget fails
        # the call now instead of sleeping into the worker queue's cancel.
        needed = max(_rate_limit_backoff(attempt), retry_after or 0.0)
        # Time spent is the wall clock, or the waits scheduled so far when
        # they were not slept; the backoff sum keeps the attempts bounded when
        # a test replaces the wait.
        spent = max(
            retry_state.seconds_since_start or 0.0,
            retry_state.idle_for,
            sum(_rate_limit_backoff(n) for n in range(1, attempt)),
        )
        if spent + needed <= self._budget(retry_state):
            return _rate_limit_wait(attempt, retry_after)
        # Out of budget. A 429 still gets what any transient error gets --
        # three attempts, 4 s apart -- unless the server asked for longer.
        if attempt < _TRANSIENT_MAX_ATTEMPTS and (
            retry_after is None or retry_after <= _RATE_LIMIT_FIRST_WAIT
        ):
            return _RATE_LIMIT_FIRST_WAIT
        return None

    def wait(self, retry_state: RetryCallState) -> float:
        if self._rate_limit_error(retry_state) is None:
            return self._transient_wait(retry_state)
        return self._rate_limit_plan(retry_state) or 0.0

    def stop(self, retry_state: RetryCallState) -> bool:
        if self._rate_limit_error(retry_state) is None:
            return retry_state.attempt_number >= _TRANSIENT_MAX_ATTEMPTS
        return self._rate_limit_plan(retry_state) is None


def _validate_openai_response_format(response_format: Any | None) -> None:
    """Reject typed structured-output helpers; only wire-format dicts are supported."""
    if response_format is None or isinstance(response_format, dict):
        return

    raise TypeError(
        "openai_complete_if_cache only supports dict response_format payloads; "
        "typed/Pydantic response_format values are not supported."
    )


# Module-level cache for tiktoken encodings
_TIKTOKEN_ENCODING_CACHE: dict[str, Any] = {}

# Whether to request base64-encoded embeddings from the API.
# Base64 is more efficient over the wire; set EMBEDDING_USE_BASE64=false for
# providers that don't support it (e.g. Yandex Cloud).
EMBEDDING_USE_BASE64: bool = get_env_value("EMBEDDING_USE_BASE64", True, bool)


def _get_tiktoken_encoding_for_model(model: str) -> Any:
    """Get tiktoken encoding for the specified model with caching.

    Args:
        model: The model name to get encoding for.

    Returns:
        The tiktoken encoding for the model.
    """
    if model not in _TIKTOKEN_ENCODING_CACHE:
        try:
            _TIKTOKEN_ENCODING_CACHE[model] = load_tiktoken_encoding(
                lambda: tiktoken.encoding_for_model(model)
            )
        except KeyError:
            logger.debug(
                f"Encoding for model '{model}' not found, falling back to cl100k_base"
            )
            _TIKTOKEN_ENCODING_CACHE[model] = load_tiktoken_encoding(
                lambda: tiktoken.get_encoding("cl100k_base")
            )
    return _TIKTOKEN_ENCODING_CACHE[model]


def create_openai_async_client(
    api_key: str | None = None,
    base_url: str | None = None,
    use_azure: bool = False,
    azure_deployment: str | None = None,
    api_version: str | None = None,
    timeout: int | None = None,
    client_configs: dict[str, Any] | None = None,
) -> AsyncOpenAI:
    """Create an AsyncOpenAI or AsyncAzureOpenAI client with the given configuration.

    Args:
        api_key: OpenAI API key. If None, uses the OPENAI_API_KEY environment variable.
        base_url: Base URL for the OpenAI API. If None, uses the default OpenAI API URL.
        use_azure: Whether to create an Azure OpenAI client. Default is False.
        azure_deployment: Azure OpenAI deployment name (only used when use_azure=True).
        api_version: Azure OpenAI API version (only used when use_azure=True).
        timeout: Request timeout in seconds.
        client_configs: Additional configuration options for the AsyncOpenAI client.
            These will override any default configurations but will be overridden by
            explicit parameters (api_key, base_url). Pass ``max_retries`` here to
            re-enable the SDK's own retry loop (see below). For non-Azure clients,
            ``default_headers`` are merged with LightRAG's defaults, with caller
            values taking precedence; names are matched case-insensitively.

    Returns:
        An AsyncOpenAI or AsyncAzureOpenAI client instance.

    Retry ownership: the client is built with ``max_retries=0`` so the tenacity
    decorators on ``openai_complete_if_cache`` / ``openai_embed`` are the only
    retry layer. The SDK defaults to ``max_retries=2`` and its ``_should_retry``
    is body-blind -- it retries every 429, including the permanent spend stops
    (LiteLLM ``budget_exceeded``, OpenAI ``insufficient_quota``) that the
    tenacity predicate exists to fail fast on, so those would still cost three
    HTTP requests plus SDK backoff per call. It also multiplied with the outer
    loop, making a transient failure cost up to 3x3 requests. The tenacity
    layer reads ``Retry-After`` itself (``_RateLimitAwareRetry``). Overridable
    through ``client_configs``.

    Taking ownership means covering everything the SDK's loop covered:
    connection errors, timeouts, 429 and >=500 already had predicates, and
    ``_is_transient_status_error`` adds the 408 / 409 the SDK also retried.
    """
    if use_azure:
        from openai import AsyncAzureOpenAI

        if not api_key:
            api_key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get(
                "LLM_BINDING_API_KEY"
            )

        if client_configs is None:
            client_configs = {}

        # Create a merged config dict with precedence: explicit params > client_configs
        merged_configs = {
            # Retry ownership belongs to the tenacity decorators; see docstring.
            "max_retries": 0,
            **client_configs,
            "api_key": api_key,
        }

        # Add explicit parameters (override client_configs)
        if base_url is not None:
            merged_configs["azure_endpoint"] = base_url
        if azure_deployment is not None:
            merged_configs["azure_deployment"] = azure_deployment
        if api_version is not None:
            merged_configs["api_version"] = api_version
        if timeout is not None:
            merged_configs["timeout"] = timeout

        return AsyncAzureOpenAI(**merged_configs)
    else:
        if not api_key:
            api_key = os.environ["OPENAI_API_KEY"]

        default_headers = {
            "User-Agent": f"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_8) LightRAG/{__api_version__}",
            "Content-Type": "application/json",
        }
        dashscope_workspace_id = os.getenv("DASHSCOPE_WORKSPACE_ID", "").strip()
        if dashscope_workspace_id:
            default_headers["X-DashScope-Workspace"] = dashscope_workspace_id

        if client_configs is None:
            client_configs = {}

        # Header names are case-insensitive: a caller key that differs from a
        # default only in case must replace it, not be sent alongside it.
        canonical_names = {name.lower(): name for name in default_headers}
        for name, value in (client_configs.get("default_headers") or {}).items():
            default_headers[canonical_names.get(name.lower(), name)] = value

        # Create a merged config dict with precedence: explicit params > client_configs > defaults
        merged_configs = {
            # Retry ownership belongs to the tenacity decorators; see docstring.
            "max_retries": 0,
            **client_configs,
            "default_headers": default_headers,
            "api_key": api_key,
        }

        if base_url is not None:
            merged_configs["base_url"] = base_url
        else:
            merged_configs["base_url"] = os.environ.get(
                "OPENAI_API_BASE", "https://api.openai.com/v1"
            )

        if timeout is not None:
            merged_configs["timeout"] = timeout

        return AsyncOpenAI(**merged_configs)


def _caller_supplied_http_client(client_configs: dict[str, Any] | None) -> bool:
    """True when the caller injected a live ``http_client`` into AsyncOpenAI.

    ``http_client=None`` is not ownership: the OpenAI SDK still builds its own
    client in that case. ``http_async_client`` is not an AsyncOpenAI
    constructor argument and is ignored.
    """
    if not client_configs:
        return False
    return client_configs.get("http_client") is not None


async def _close_openai_client_if_unowned(
    client: Any, caller_supplied_http_client: bool
) -> None:
    """Close an SDK-owned client; leave a caller-supplied httpx client open.

    ``AsyncOpenAI.close()`` is ``await self._client.aclose()``. Closing a
    client LightRAG did not create poisons tenacity retries and later calls
    that reuse the same ``openai_client_configs["http_client"]``.
    """
    if caller_supplied_http_client:
        return
    try:
        await client.close()
    except Exception as close_error:
        logger.warning(f"Failed to close OpenAI client: {close_error}")


async def _close_openai_stream_response(response: Any) -> None:
    """Release a streaming completion without assuming ``aclose``.

    openai 2.x ``AsyncStream`` exposes async ``close()`` only. Stream cleanup
    is independent of whether LightRAG owns the HTTP client.
    """
    closer = getattr(response, "aclose", None)
    if not callable(closer):
        closer = getattr(response, "close", None)
    if not callable(closer):
        return
    try:
        result = closer()
        if inspect.isawaitable(result):
            await result
        logger.debug("Successfully closed stream response")
    except (AttributeError, TypeError) as close_error:
        logger.debug(
            f"Stream response cleanup not supported by client wrapper: {close_error}"
        )
    except Exception as close_error:
        logger.warning(
            f"Unexpected error during stream response cleanup: {close_error}"
        )


def _complete_rate_limit_budget(retry_state: RetryCallState) -> float:
    """The 429 budget of a completion call: the timeout its queue was sized from.

    Inside LightRAG that is the role's LLM timeout (or ``default_llm_timeout``),
    the value ``apply_llm_timeout`` fills in, and it wins over a ``timeout``
    argument: the argument is the request timeout, while the queue's cap is
    what a retry must not outlive. Outside LightRAG, or when LightRAG sets no
    timeout, a positive numeric ``timeout`` argument applies, then the default.
    """
    queue = {"hashing_kv": retry_state.kwargs.get("hashing_kv")}
    apply_llm_timeout(queue)
    timeout = provider_timeout(queue.get("timeout"))
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        timeout = retry_state.kwargs.get("timeout")
    return _rate_limit_budget(timeout, DEFAULT_LLM_TIMEOUT)


_COMPLETE_RETRY = _RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=10), _complete_rate_limit_budget
)


# Token-limit-truncated completions (finish_reason == "length") are returned
# wrapped in TruncatedResponse so the cache layer skips persisting incomplete
# output. See the "Note on truncated structured output" in the docstring below.
#
# ContentPolicyViolationError (provider moderation verdicts: DashScope
# data_inspection_failed, Azure/OpenAI content_filter) is deliberately absent
# from the retry predicate below, like EmptyTruncatedResponseError: the verdict
# is deterministic for a given prompt, so retrying re-buys the same rejection
# at full price.
@retry(
    stop=_COMPLETE_RETRY.stop,
    wait=_COMPLETE_RETRY.wait,
    retry=(
        retry_if_exception(_is_retryable_rate_limit_error)
        # 408 / 409 -- retried by the SDK loop this client no longer runs.
        | retry_if_exception(_is_transient_status_error)
        | retry_if_exception_type(APIConnectionError)
        | retry_if_exception_type(APITimeoutError)
        | retry_if_exception_type(InvalidResponseError)
        # Truncated application/json fails in the SDK before shape validation.
        | retry_if_exception_type(JSONDecodeError)
        # Retry transient HTTP 5xx (OpenAI "500 server_error", proxy "upstream
        # connect error"). InternalServerError covers all status >= 500.
        | retry_if_exception_type(InternalServerError)
        # Retry transient "could not parse JSON body" 400s (see handler below).
        | retry_if_exception_type(TransientBadRequestError)
    ),
    # Once retries are exhausted, raise the last attempt's own exception
    # (APIConnectionError, InternalServerError, ...) instead of a
    # tenacity.RetryError that hides the provider's message from callers and
    # from the doc-status error_msg.
    reraise=True,
)
async def openai_complete_if_cache(
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    enable_cot: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    token_tracker: Any | None = None,
    stream: bool | None = None,
    timeout: int | None = None,
    keyword_extraction: bool = False,
    use_azure: bool = False,
    azure_deployment: str | None = None,
    api_version: str | None = None,
    image_inputs: list[Any] | None = None,
    video_inputs: list[str | dict[str, Any]] | None = None,
    **kwargs: Any,
) -> str:
    """Complete a prompt using OpenAI's API with caching support and Chain of Thought (COT) integration.

    This function supports automatic integration of reasoning content from models that provide
    Chain of Thought capabilities. The reasoning content is seamlessly integrated into the response
    using <think>...</think> tags.

    Video inputs may be URL strings (including data URLs and uploaded-file
    references) or dictionaries with a nonempty ``url`` and endpoint-specific
    options such as ``fps`` and ``detail``. They are sent as ``video_url``
    content parts; the configured endpoint and model must support video input.

    Structured output design note:
    - This adapter supports dict-based OpenAI response_format payloads,
      including ``{"type": "json_object"}`` and dict-form ``json_schema``.
    - Typed/Pydantic ``response_format`` helpers are rejected explicitly.
    - Structured responses are returned as raw text from ``message.content``
      and are not locally schema-validated here.
    - ``keyword_extraction`` is deprecated; prefer
      ``response_format={"type": "json_object"}`` instead.

    Note on truncated structured output: when a completion stops with
    `finish_reason == "length"`, callers may still receive partial raw JSON from
    `completion.choices[0].message.content`. That payload is returned unchanged
    for best-effort recovery, but wrapped in `TruncatedResponse` (a `str`
    subclass) so the cache layer can detect and skip persisting it. This
    prevents later runs — even with a higher token budget — from reusing the
    incomplete data. See `is_truncated_response` in `lightrag.utils`.

    A moderation stop (`finish_reason` `content_filter` or `sensitive`) is NOT
    truncation: it raises the non-retryable `ContentPolicyViolationError`
    whether the content is empty or partial, streaming or not, so flagged text
    is never returned or cached as an answer. Provider moderation 400/403s and
    mid-stream moderation errors raise the same type. The provider signal table
    is docs/design/LLMContentModeration.md.

    Note on `reasoning_content`: This feature relies on a Deepseek Style `reasoning_content`
    in the API response, which may be provided by OpenAI-compatible endpoints that support
    Chain of Thought.

    COT Integration Rules:
    1. COT content is accepted only when regular content is empty and `reasoning_content` has content.
    2. COT processing stops when regular content becomes available.
    3. If both `content` and `reasoning_content` are present simultaneously, reasoning is ignored.
    4. If both fields have content from the start, COT is never activated.
    5. For streaming: COT content is inserted into the content stream with <think> tags.
    6. For non-streaming: reasoning is never returned. Rules 1 and 3 leave it
       only one place, a response with no answer text, and that response is
       empty whatever `enable_cot` says: it raises like any empty response
       (retryable `InvalidResponseError`, or `EmptyTruncatedResponseError`
       when the token limit stopped generation).

    Args:
        model: The OpenAI model to use. For Azure, this can be the deployment name.
        prompt: The prompt to complete.
        system_prompt: Optional system prompt to include.
        history_messages: Optional list of previous messages in the conversation.
        enable_cot: Whether to enable Chain of Thought (COT) processing. Default is False.
        base_url: Optional base URL for the OpenAI API. For Azure, this should be the
            Azure OpenAI endpoint (e.g., https://your-resource.openai.azure.com/).
        api_key: Optional API key. For standard OpenAI, uses OPENAI_API_KEY environment
            variable if None. For Azure, uses AZURE_OPENAI_API_KEY if None.
        token_tracker: Optional token usage tracker for monitoring API usage.
        stream: Whether to stream the response. Default is False.
        timeout: Request timeout in seconds. Default is None.
        keyword_extraction: Deprecated compatibility shim. When True and no
            explicit ``response_format`` is supplied, it is mapped to
            ``{"type": "json_object"}``. Prefer passing ``response_format``
            directly. Default is False.
        use_azure: Whether to use Azure OpenAI service instead of standard OpenAI.
            When True, creates an AsyncAzureOpenAI client. Default is False.
        azure_deployment: Azure OpenAI deployment name. Only used when use_azure=True.
            If not specified, falls back to AZURE_OPENAI_DEPLOYMENT environment variable.
        api_version: Azure OpenAI API version (e.g., "2024-02-15-preview"). Only used
            when use_azure=True. If not specified, falls back to AZURE_OPENAI_API_VERSION
            environment variable.
        **kwargs: Additional keyword arguments to pass to the OpenAI API.
            Special kwargs:
            - response_format: Structured output control forwarded to the OpenAI
                chat completions API. This adapter accepts dict payloads such
                as ``{"type": "json_object"}`` and dict-form ``json_schema``,
                but rejects typed/Pydantic response_format values.
            - openai_client_configs: Dict of configuration options for the AsyncOpenAI client.
                These will be passed to the client constructor but will be overridden by
                explicit parameters (api_key, base_url). Supports proxy configuration,
                custom headers, retry policies, etc. A non-None ``http_client`` here
                stays owned by the caller: LightRAG never closes it (not on retries,
                errors, cancellation or success), so it can be shared across calls,
                and the caller must close it when done.

    Returns:
        The completed text (with integrated COT content if available) or an async iterator
        of text chunks if streaming. COT content is wrapped in <think>...</think> tags.

    Raises:
        InvalidResponseError: If the response from OpenAI is invalid or empty.
        ContentPolicyViolationError: If provider moderation rejected the
            request or stopped generation (``content_filter``). Not retried.
        APIConnectionError: If there is a connection error with the OpenAI API.
        RateLimitError: If the OpenAI API rate limit is exceeded. Retried
            with backoff, except for a permanent spend stop (a LiteLLM Proxy
            ``budget_exceeded`` or an OpenAI ``insufficient_quota``), which
            fails fast.
        APITimeoutError: If the OpenAI API request times out.
    """
    if history_messages is None:
        history_messages = []

    # Set openai logger level to INFO when VERBOSE_DEBUG is off
    if not VERBOSE_DEBUG and logger.level == logging.DEBUG:
        logging.getLogger("openai").setLevel(logging.INFO)

    # Remove special kwargs that shouldn't be passed to OpenAI
    kwargs.pop("hashing_kv", None)

    # <= 0 means the SDK default: None is not passed on below.
    timeout = provider_timeout(timeout)

    # Extract client configuration options
    client_configs = kwargs.pop("openai_client_configs", {})
    caller_supplied_http_client = _caller_supplied_http_client(client_configs)

    # Deprecation shims: map legacy boolean flags to response_format only when
    # an explicit response_format was not supplied by the caller. Prefer passing
    # response_format directly.
    entity_extraction = kwargs.pop("entity_extraction", False)
    if entity_extraction and kwargs.get("response_format") is None:
        warnings.warn(
            "openai_complete_if_cache(entity_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        kwargs["response_format"] = {"type": "json_object"}
    if keyword_extraction and kwargs.get("response_format") is None:
        warnings.warn(
            "openai_complete_if_cache(keyword_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        kwargs["response_format"] = {"type": "json_object"}
    _validate_openai_response_format(kwargs.get("response_format"))
    if kwargs.get("response_format") is not None:
        enable_cot = False

    # Create the OpenAI client (supports both OpenAI and Azure)
    openai_async_client = create_openai_async_client(
        api_key=api_key,
        base_url=base_url,
        use_azure=use_azure,
        azure_deployment=azure_deployment,
        api_version=api_version,
        timeout=timeout,
        client_configs=client_configs,
    )

    # Prepare messages while keeping client cleanup guaranteed for local
    # validation errors that occur before the API request.
    try:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages)
        if image_inputs or video_inputs:
            user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            if image_inputs:
                from lightrag.llm._vision_utils import normalize_image_inputs

                for img in normalize_image_inputs(image_inputs):
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{img.mime_type};base64,{img.base64_str}"
                            },
                        }
                    )
            for video in video_inputs or []:
                if isinstance(video, str):
                    video_url = {"url": video}
                elif isinstance(video, dict):
                    video_url = dict(video)
                else:
                    raise TypeError(
                        "video_inputs elements must be URL strings or dicts"
                    )
                if (
                    not isinstance(video_url.get("url"), str)
                    or not video_url["url"].strip()
                ):
                    raise ValueError(
                        "video_inputs elements must contain a nonempty url"
                    )
                user_content.append({"type": "video_url", "video_url": video_url})
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": prompt})
    except Exception:
        try:
            await openai_async_client.close()
        except Exception as close_error:
            logger.warning(f"Failed to close OpenAI client: {close_error}")
        raise

    logger.debug("===== Entering func of LLM =====")
    logger.debug(f"Model: {model}   Base URL: {base_url}")
    logger.debug(f"Client Configs: {client_configs}")
    logger.debug(f"Additional kwargs: {kwargs}")
    logger.debug(f"Num of history messages: {len(history_messages)}")
    verbose_debug(f"System prompt: {system_prompt}")
    verbose_debug(f"Query: {prompt}")
    logger.debug("===== Sending Query to LLM =====")

    messages = kwargs.pop("messages", messages)

    # Add explicit parameters back to kwargs so they're passed to OpenAI API
    if stream is not None:
        kwargs["stream"] = stream
    if timeout is not None:
        kwargs["timeout"] = timeout

    # Determine the correct model identifier to use
    # For Azure OpenAI, we must use the deployment name instead of the model name
    api_model = azure_deployment if use_azure and azure_deployment else model

    try:
        # Single dispatch: create() covers the dict-based response_format
        # payloads used by this project. Typed/Pydantic helpers are rejected
        # above. Length-truncated responses with non-empty content are
        # returned unchanged so upstream tolerant JSON parsing can still
        # salvage them; finish_reason is only inspected when content is empty
        # (see the empty-content diagnostics below).
        response = await openai_async_client.chat.completions.create(
            model=api_model, messages=messages, **kwargs
        )
    except asyncio.CancelledError:
        # A cancelled request (query timeout, client gone) must not close a
        # caller-supplied http_client: other concurrent calls may share it.
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )
        raise
    except APITimeoutError as e:
        logger.error(f"OpenAI API Timeout Error: {e}")
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )
        raise
    except APIConnectionError as e:
        logger.error(f"OpenAI API Connection Error: {e}")
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )
        raise
    except RateLimitError as e:
        if is_permanent_rate_limit_error(e):
            logger.error(f"OpenAI API Spend Limit Reached (not retrying): {e}")
        else:
            logger.error(f"OpenAI API Rate Limit Error: {e}")
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )
        raise
    except BadRequestError as e:
        # A "could not parse JSON body" 400 is transient (corrupted/truncated
        # request body in transit) and succeeds on retry; re-raise it as a
        # retryable type. Genuine 400s (bad params, content policy) fail fast.
        # Either way we must close an SDK-owned client before re-raising,
        # matching the other except branches above. Otherwise non-transient
        # 400s would leak httpx connections in validation-heavy/misconfigured
        # runs. A caller-supplied http_client is left open for the retry.
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )
        # Provider moderation verdicts (DashScope data_inspection_failed,
        # Azure content_filter) are deterministic: fail fast with the typed
        # non-retryable error, keeping the provider's reason in the message.
        if is_content_policy_error(e):
            logger.error(f"OpenAI API content policy violation (not retrying): {e}")
            raise ContentPolicyViolationError(
                "Content policy violation (provider moderation rejected the "
                f"request): {e}"
            ) from e
        # Heuristic: match on the provider's error wording. It can drift across
        # providers/proxies or localization, and a genuinely malformed request
        # body (e.g. invalid user-supplied JSON) could also surface this text —
        # in that case we simply retry 3x and still fail fast. We accept that
        # "retry too much" trade-off to recover the common transient case.
        if "could not parse" in str(e).lower():
            logger.warning(f"Transient JSON-parse 400 from OpenAI, will retry: {e}")
            raise TransientBadRequestError(str(e)) from e
        raise
    except Exception as e:
        body = getattr(e, "body", None)
        request_id = getattr(e, "request_id", None)
        req = getattr(e, "request", None)
        extra_parts = []
        if body:
            extra_parts.append(f"Response body: {body}")
        if request_id:
            extra_parts.append(f"Request ID: {request_id}")
        if req is not None:
            extra_parts.append(f"Request URL: {req.url}")
        extra = ("\n" + "\n".join(extra_parts)) if extra_parts else ""
        logger.error(
            f"OpenAI API Call Failed,\nModel: {model},\nParams: {kwargs}, Got: {e}{extra}"
        )
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )
        # Verdicts some providers send as HTTP 403 (Baidu Qianfan
        # ``system_unsafe``, OpenRouter moderation flags) reach this branch.
        if is_content_policy_error(e):
            raise ContentPolicyViolationError(
                "Content policy violation (provider moderation rejected the "
                f"request): {e}"
            ) from e
        raise

    if hasattr(response, "__aiter__"):

        async def inner():
            # Track if we've started iterating
            iteration_started = False
            final_chunk_usage = None
            # A moderation stop seen mid-stream. The stream is drained, without
            # yielding anything more, so a trailing usage-only chunk is still
            # recorded before the verdict is raised.
            policy_finish_reason = None

            # COT (Chain of Thought) state tracking
            cot_active = False
            cot_started = False
            initial_content_seen = False
            content_decoder = StreamingUnicodeDecoder()
            reasoning_decoder = StreamingUnicodeDecoder()
            # Set on GeneratorExit and CancelledError: the finally block must
            # not yield on either, or cleanup is suspended before the stream
            # and client are closed.
            closing_without_yield = False

            try:
                iteration_started = True
                async for chunk in response:
                    # Check if this chunk has usage information (final chunk)
                    if hasattr(chunk, "usage") and chunk.usage:
                        final_chunk_usage = chunk.usage
                        logger.debug(
                            f"Received usage info in streaming chunk: {chunk.usage}"
                        )

                    # Check if choices exists and is not empty
                    if not hasattr(chunk, "choices") or not chunk.choices:
                        # Azure OpenAI sends content filter results in first chunk without choices
                        logger.debug(
                            f"Received chunk without choices (likely Azure content filter): {chunk}"
                        )
                        continue

                    # A moderation stop (content_filter / sensitive) can arrive
                    # on a terminal chunk with an empty or absent delta, so this
                    # check runs BEFORE the no-delta skip below. Nothing from
                    # that chunk on is yielded; the raise follows the loop.
                    stream_finish_reason = getattr(
                        chunk.choices[0], "finish_reason", None
                    )
                    if stream_finish_reason in CONTENT_POLICY_FINISH_REASONS:
                        policy_finish_reason = stream_finish_reason
                    if policy_finish_reason is not None:
                        continue

                    # Check if delta exists
                    if not hasattr(chunk.choices[0], "delta"):
                        # This might be the final chunk, continue to check for usage
                        continue

                    delta = chunk.choices[0].delta
                    content = getattr(delta, "content", None)
                    reasoning_content = getattr(delta, "reasoning_content", "")

                    # Handle COT logic for streaming (only if enabled)
                    if enable_cot:
                        if content:
                            # Regular content is present
                            if not initial_content_seen:
                                initial_content_seen = True
                                # If both content and reasoning_content are present initially, don't start COT
                                if reasoning_content:
                                    cot_active = False
                                    cot_started = False

                            # If COT was active, end it
                            if cot_active:
                                if tail := reasoning_decoder.flush():
                                    yield tail
                                yield "</think>"
                                cot_active = False

                            # Process regular content
                            if text := content_decoder.feed(content):
                                yield text

                        elif reasoning_content:
                            # Only reasoning content is present
                            if not initial_content_seen and not cot_started:
                                # Start COT if we haven't seen initial content yet
                                if not cot_active:
                                    yield "<think>"
                                    cot_active = True
                                    cot_started = True

                            # Process reasoning content if COT is active
                            if cot_active:
                                if text := reasoning_decoder.feed(reasoning_content):
                                    yield text
                    else:
                        # COT disabled, only process regular content
                        if content:
                            if text := content_decoder.feed(content):
                                yield text

                    # If neither content nor reasoning_content, continue to next chunk
                    if content is None and reasoning_content is None:
                        continue

                if policy_finish_reason is not None:
                    # The request is billed: count it, then raise in place of
                    # the normal end of stream. The except branch closes the
                    # stream and client.
                    if token_tracker and final_chunk_usage:
                        token_tracker.add_usage(_chat_usage_counts(final_chunk_usage))
                    raise ContentPolicyViolationError(
                        "OpenAI stream stopped by provider content moderation "
                        f"(finish_reason={policy_finish_reason})"
                    )
                if tail := content_decoder.flush():
                    yield tail
                # Ensure COT is properly closed if still active after stream ends
                if enable_cot and cot_active:
                    if tail := reasoning_decoder.flush():
                        yield tail
                    yield "</think>"
                    cot_active = False

                # After streaming is complete, track token usage
                if token_tracker and final_chunk_usage:
                    token_counts = _chat_usage_counts(final_chunk_usage)
                    token_tracker.add_usage(token_counts)
                    logger.debug(f"Streaming token usage (from API): {token_counts}")
                elif token_tracker:
                    logger.debug("No usage information available in streaming response")
            except GeneratorExit:
                # Consumer disconnect mid-COT: tell the finally block below to
                # skip its yield, which would otherwise abort cleanup with
                # "async generator ignored GeneratorExit".
                closing_without_yield = True
                raise
            except asyncio.CancelledError:
                # A cancelled read (request timeout, client gone) mid-COT.
                # CancelledError is a BaseException, so neither neighbouring
                # handler sees it; without this clause the finally block hands
                # "</think>" to the cancelled read in place of the
                # cancellation, and cleanup stays suspended at that yield --
                # a later aclose() then skips the stream and client close.
                closing_without_yield = True
                raise
            except Exception as e:
                # Ensure COT is properly closed before handling exception
                if enable_cot and cot_active:
                    try:
                        yield "</think>"
                        cot_active = False
                    except GeneratorExit:
                        # Consumer disconnect while closing COT on the error
                        # path. GeneratorExit is a BaseException, so neither
                        # the handler below nor the co-sibling ``except
                        # GeneratorExit`` above sees it. Without this clause
                        # the finally block yields into a closing generator,
                        # aclose() raises "async generator ignored
                        # GeneratorExit", and the frame is abandoned before
                        # the stream and the client are ever closed.
                        closing_without_yield = True
                        raise
                    except Exception as close_error:
                        logger.warning(
                            f"Failed to close COT tag during exception handling: {close_error}"
                        )

                logger.error(f"Error in stream response: {str(e)}")
                if iteration_started:
                    await _close_openai_stream_response(response)
                await _close_openai_client_if_unowned(
                    openai_async_client, caller_supplied_http_client
                )
                # DashScope streaming moderation arrives as HTTP 200 + an SSE
                # error chunk (possibly after partial content), which the SDK
                # raises as APIError here -- not as a create() BadRequestError.
                # Classify it after cleanup so the verdict still fails fast.
                if is_content_policy_error(e):
                    raise ContentPolicyViolationError(
                        "Content policy violation (provider moderation rejected "
                        f"the stream): {e}"
                    ) from e
                raise
            finally:
                # Final safety check for unclosed COT tags, skipped while
                # closing via GeneratorExit or CancelledError (see above).
                if enable_cot and cot_active and not closing_without_yield:
                    try:
                        yield "</think>"
                        cot_active = False
                    except Exception as final_close_error:
                        logger.warning(
                            f"Failed to close COT tag in finally block: {final_close_error}"
                        )

                # Stream cleanup is independent of HTTP-client ownership:
                # openai 2.x AsyncStream.close() must still run so an
                # early-stopped response does not pin the connection.
                if iteration_started:
                    await _close_openai_stream_response(response)

                await _close_openai_client_if_unowned(
                    openai_async_client, caller_supplied_http_client
                )

        return inner()

    else:
        try:
            # Count usage BEFORE the validation raises below: the request
            # consumed its budget whether or not the response is usable — a
            # reasoning model that burned the whole output budget on its
            # trace is exactly the case that raises, and omitting it would
            # under-report by a full-budget generation.
            usage = getattr(response, "usage", None)
            if token_tracker and usage is not None:
                token_counts = _chat_usage_counts(usage)
                token_tracker.add_usage(token_counts)

            # Compatible gateways can return non-JSON bodies that the SDK
            # exposes as strings rather than completion objects.
            if (
                not response
                or not hasattr(response, "choices")
                or not response.choices
                or not hasattr(response.choices[0], "message")
            ):
                error_message = (
                    "Invalid response from OpenAI API"
                    + _describe_invalid_response(response)
                )
                logger.error(error_message)
                await _close_openai_client_if_unowned(
                    openai_async_client, caller_supplied_http_client
                )
                raise InvalidResponseError(error_message)

            message = response.choices[0].message

            # Handle parsed responses (structured output via response_format)
            # When using beta.chat.completions.parse(), the response is in message.parsed
            if hasattr(message, "parsed") and message.parsed is not None:
                # Serialize the parsed structured response to JSON
                final_content = message.parsed.model_dump_json()
                logger.debug("Using parsed structured response from API")
            else:
                # Handle regular content responses
                content = getattr(message, "content", None)
                reasoning_content = getattr(message, "reasoning_content", "")

                # Non-streaming never returns reasoning, whatever enable_cot
                # says: it is ignored once content exists, so the only place
                # it could go is a response with NO answer, where a
                # <think>...</think> wrapper would turn a failed generation
                # into a non-empty "answer" and skip the retry below. A
                # reasoning-only response is therefore validated as the empty
                # response it is (see the docstring, rule 6).
                final_content = content or ""

                # Validate final content
                if not final_content or final_content.strip() == "":
                    # Distinguish the empty-content failure modes so the retry
                    # ERROR lines (and the final re-raised error) carry the root
                    # cause: reasoning models swallowing output vs token-limit
                    # truncation vs a genuinely empty response.
                    finish_reason = getattr(response.choices[0], "finish_reason", None)
                    usage = getattr(response, "usage", None)
                    completion_tokens = getattr(usage, "completion_tokens", None)
                    usage_details = getattr(usage, "completion_tokens_details", None)
                    reasoning_tokens = getattr(usage_details, "reasoning_tokens", None)
                    reasoning_len = (
                        len(reasoning_content.strip()) if reasoning_content else 0
                    )
                    diagnostics = (
                        f"finish_reason={finish_reason if finish_reason is not None else 'n/a'}, "
                        f"completion_tokens={completion_tokens if completion_tokens is not None else 'n/a'}, "
                        f"reasoning_tokens={reasoning_tokens if reasoning_tokens is not None else 'n/a'}, "
                        f"reasoning_content_len={reasoning_len}"
                    )
                    if finish_reason == "length":
                        hint = empty_length_truncated_hint(
                            "consider raising max_tokens or disabling thinking mode",
                            reasoning_consumed_budget=bool(reasoning_len),
                        )
                    elif finish_reason in CONTENT_POLICY_FINISH_REASONS:
                        hint = "provider content moderation stopped the generation"
                    elif reasoning_len:
                        hint = (
                            "model returned reasoning-only output "
                            "(reasoning_content is discarded on this path); "
                            "consider disabling thinking mode for this role"
                        )
                    else:
                        hint = "model produced no output"
                    error_message = (
                        f"Received empty content from OpenAI API "
                        f"({diagnostics}): {hint}"
                    )
                    logger.error(error_message)
                    await _close_openai_client_if_unowned(
                        openai_async_client, caller_supplied_http_client
                    )
                    # The hint rides along into the exception (and therefore
                    # into doc_status.error_msg) rather than living only in the
                    # server log: the operator reading the failed document is
                    # the one who has to turn the knob.
                    #
                    # The TYPE selects the retry policy: token-limit exhaustion
                    # is deterministic for a given prompt and output budget, so
                    # it raises EmptyTruncatedResponseError — absent from the
                    # retry predicate — and fails after one request instead of
                    # buying two more full-budget generations plus backoff.
                    # A content_filter stop is a provider moderation verdict,
                    # deterministic the same way, and raises the non-retryable
                    # ContentPolicyViolationError. The other empty modes stay
                    # retryable: those are sampling artifacts a fresh attempt
                    # can genuinely fix.
                    if finish_reason == "length":
                        raise EmptyTruncatedResponseError(error_message)
                    elif finish_reason in CONTENT_POLICY_FINISH_REASONS:
                        raise ContentPolicyViolationError(error_message)
                    raise InvalidResponseError(error_message)

            # Apply Unicode decoding to final content if needed
            if r"\u" in final_content:
                final_content = safe_unicode_decode(final_content.encode("utf-8"))

            # A policy stop is not caller-budget truncation (same decision as
            # openai_responses.py's non-budget incomplete handling): returning
            # the tail would present flagged partial text as a complete answer,
            # so it raises instead of being returned or cached. Only the length
            # is logged, never the flagged content.
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            if finish_reason in CONTENT_POLICY_FINISH_REASONS:
                error_message = (
                    "OpenAI response stopped by provider content moderation "
                    f"(finish_reason={finish_reason}, "
                    f"content_len={len(final_content)})"
                )
                logger.error(error_message)
                raise ContentPolicyViolationError(error_message)

            # Flag token-limit truncation so the cache layer skips persisting
            # partial output. The content is still returned unchanged for
            # best-effort salvage (e.g. tolerant JSON parsing); TruncatedResponse
            # is a str subclass, so downstream processing is unaffected.
            if finish_reason == "length":
                logger.warning(
                    "OpenAI response truncated by token limit "
                    f"(finish_reason=length, content_len={len(final_content)}), returning partial content"
                )
                final_content = TruncatedResponse(final_content)

            logger.debug(f"Response content len: {len(final_content)}")
            verbose_debug(f"Response: {response}")

            return final_content
        finally:
            await _close_openai_client_if_unowned(
                openai_async_client, caller_supplied_http_client
            )


async def openai_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    keyword_extraction=False,
    entity_extraction=False,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    apply_llm_timeout(kwargs, client_config_keys=("openai_client_configs",))
    if history_messages is None:
        history_messages = []
    # Pop entity_extraction from kwargs if also passed there (avoid duplication)
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]
    return await openai_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        **kwargs,
    )


async def gpt_4o_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    enable_cot: bool = False,
    keyword_extraction=False,
    entity_extraction=False,
    **kwargs,
) -> str:
    apply_llm_timeout(kwargs, client_config_keys=("openai_client_configs",))
    if history_messages is None:
        history_messages = []
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)
    return await openai_complete_if_cache(
        "gpt-4o",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        **kwargs,
    )


async def gpt_4o_mini_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    enable_cot: bool = False,
    keyword_extraction=False,
    entity_extraction=False,
    **kwargs,
) -> str:
    apply_llm_timeout(kwargs, client_config_keys=("openai_client_configs",))
    if history_messages is None:
        history_messages = []
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)
    return await openai_complete_if_cache(
        "gpt-4o-mini",
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        **kwargs,
    )


async def nvidia_openai_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    enable_cot: bool = False,
    keyword_extraction=False,
    entity_extraction=False,
    **kwargs,
) -> str:
    apply_llm_timeout(kwargs, client_config_keys=("openai_client_configs",))
    if history_messages is None:
        history_messages = []
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)
    result = await openai_complete_if_cache(
        "nvidia/llama-3.1-nemotron-70b-instruct",  # context length 128k
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        base_url="https://integrate.api.nvidia.com/v1",
        **kwargs,
    )
    return result


# The budget comes from the call's queue timeout (``default_embedding_timeout``),
# not the ``timeout`` argument: the queue's cap is what a retry must not outlive.
_EMBED_RETRY = _RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=60),
    lambda _retry_state: _rate_limit_budget(
        embedding_timeout(), DEFAULT_EMBEDDING_TIMEOUT
    ),
)


@wrap_embedding_func_with_attrs(
    embedding_dim=1536,
    max_token_size=8192,
    model_name="text-embedding-3-small",
    supports_asymmetric=True,
)
@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    retry=(
        retry_if_exception(_is_retryable_rate_limit_error)
        # 408 / 409 -- retried by the SDK loop this client no longer runs.
        | retry_if_exception(_is_transient_status_error)
        | retry_if_exception_type(APIConnectionError)
        | retry_if_exception_type(APITimeoutError)
        # Truncated application/json fails in the SDK's response parser.
        | retry_if_exception_type(JSONDecodeError)
        # Retry transient HTTP 5xx (OpenAI 500 / proxy upstream errors).
        | retry_if_exception_type(InternalServerError)
    ),
    # Same as openai_complete_if_cache: surface the last attempt's own error,
    # not a tenacity.RetryError.
    reraise=True,
)
async def openai_embed(
    texts: list[str],
    model: str = "text-embedding-3-small",
    base_url: str | None = None,
    api_key: str | None = None,
    embedding_dim: int | None = None,
    max_token_size: int | None = None,
    client_configs: dict[str, Any] | None = None,
    token_tracker: Any | None = None,
    use_azure: bool = False,
    azure_deployment: str | None = None,
    api_version: str | None = None,
    context: str = "document",
    query_prefix: str | None = None,
    document_prefix: str | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """Generate embeddings for a list of texts using OpenAI's API with automatic text truncation.

    This function supports both standard OpenAI and Azure OpenAI services. It automatically
    truncates texts that exceed the model's token limit to prevent API errors.

    Args:
        texts: List of texts to embed.
        model: The embedding model to use. For standard OpenAI (e.g., "text-embedding-3-small").
            For Azure, this can be the deployment name.
        base_url: Optional base URL for the API. For standard OpenAI, uses default OpenAI endpoint.
            For Azure, this should be the Azure OpenAI endpoint (e.g., https://your-resource.openai.azure.com/).
        api_key: Optional API key. For standard OpenAI, uses OPENAI_API_KEY environment variable if None.
            For Azure, uses AZURE_EMBEDDING_API_KEY environment variable if None.
        embedding_dim: Optional embedding dimension for dynamic dimension reduction.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper.
            Do NOT manually pass this parameter when calling the function directly.
            The dimension is controlled by the @wrap_embedding_func_with_attrs decorator.
            Manually passing a different value will trigger a warning and be ignored.
            When provided (by EmbeddingFunc), it will be passed to the OpenAI API for dimension reduction.
        max_token_size: Maximum tokens per text. Texts exceeding this limit will be truncated.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper
            when the underlying function signature supports it (via inspect.signature check).
            The value is controlled by the @wrap_embedding_func_with_attrs decorator.
            Set max_token_size=0 to disable truncation.
        client_configs: Additional configuration options for the AsyncOpenAI/AsyncAzureOpenAI client.
            These will override any default configurations but will be overridden by
            explicit parameters (api_key, base_url). Supports proxy configuration,
            custom headers, retry policies, etc. A non-None ``http_client`` here
            stays owned by the caller: LightRAG never closes it, so it can be
            shared across calls, and the caller must close it when done.
        token_tracker: Optional token usage tracker for monitoring API usage.
        use_azure: Whether to use Azure OpenAI service instead of standard OpenAI.
            When True, creates an AsyncAzureOpenAI client. Default is False.
        azure_deployment: Azure OpenAI deployment name. Only used when use_azure=True.
            If not specified, falls back to AZURE_EMBEDDING_DEPLOYMENT environment variable.
        api_version: Azure OpenAI API version (e.g., "2024-02-15-preview"). Only used
            when use_azure=True. If not specified, falls back to AZURE_EMBEDDING_API_VERSION
            environment variable.
        context: The embedding context - "query" for search queries, "document" for indexed content.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper
            when supports_asymmetric=True. Default is "document".
        query_prefix: Optional prefix to prepend to texts when context="query" (e.g., "search_query: ").
        document_prefix: Optional prefix to prepend to texts when context="document" (e.g., "search_document: ").
        timeout: Request timeout in seconds. A positive value wins over a
            ``"timeout"`` in ``client_configs``. None (the default) uses that
            ``client_configs`` entry if set, else LightRAG's
            ``default_embedding_timeout`` inside a LightRAG embedding call.
            0 or a negative value means LightRAG sets no timeout: the
            ``client_configs`` entry still applies if set, else the SDK
            default (600 s), as in ``openai_complete_if_cache``.

    Returns:
        A numpy array of embeddings, one per input text in input order.

    Raises:
        APIConnectionError: If there is a connection error with the OpenAI API.
        RateLimitError: If the OpenAI API rate limit is exceeded. Retried
            with backoff, except for a permanent spend stop (a LiteLLM Proxy
            ``budget_exceeded`` or an OpenAI ``insufficient_quota``), which
            fails fast.
        APITimeoutError: If the OpenAI API request times out.
        JSONDecodeError: If the response body is not valid JSON (for example
            truncated by a gateway) on every attempt.
    """
    # Apply context-based prefixes if provided
    if context == "query" and query_prefix:
        texts = [query_prefix + text for text in texts]
    elif context == "document" and document_prefix:
        texts = [document_prefix + text for text in texts]
    # Apply text truncation if max_token_size is provided
    if max_token_size is not None and max_token_size > 0:
        encoding = _get_tiktoken_encoding_for_model(model)
        truncated_texts = []
        truncation_count = 0

        for text in texts:
            if not text:
                truncated_texts.append(text)
                continue

            # disallowed_special=() is required, not an optimization: tiktoken
            # defaults to disallowed_special=ALL and raises ValueError as soon as
            # the text merely CONTAINS a literal special-token string such as
            # "<|endoftext|>". Since this encode runs for every non-empty text
            # once truncation is enabled, one chunk of user content quoting that
            # marker -- common in documentation, notes, or captured model output
            # -- failed the whole embedding batch regardless of its length. The
            # markers must be encoded as ordinary text, exactly as
            # Tokenizer.encode does for every other tokenizing path.
            tokens = encoding.encode(text, disallowed_special=())
            if len(tokens) > max_token_size:
                truncated_tokens = tokens[:max_token_size]
                truncated_texts.append(encoding.decode(truncated_tokens))
                truncation_count += 1
                logger.debug(
                    f"Text truncated from {len(tokens)} to {max_token_size} tokens"
                )
            else:
                truncated_texts.append(text)

        if truncation_count > 0:
            logger.info(
                f"Truncated {truncation_count}/{len(texts)} texts to fit token limit ({max_token_size})"
            )

        texts = truncated_texts

    # A "timeout" in client_configs is the caller's explicit choice: only a
    # positive argument outranks it, and LightRAG's own timeout never does.
    # None reaches the builder as "omit", which leaves that entry in place.
    if timeout is not None or not (client_configs and "timeout" in client_configs):
        timeout = embedding_timeout(timeout)

    # Create the OpenAI client (supports both OpenAI and Azure)
    openai_async_client = create_openai_async_client(
        api_key=api_key,
        base_url=base_url,
        use_azure=use_azure,
        azure_deployment=azure_deployment,
        api_version=api_version,
        timeout=timeout,
        client_configs=client_configs,
    )
    caller_supplied_http_client = _caller_supplied_http_client(client_configs)

    try:
        # Determine the correct model identifier to use
        # For Azure OpenAI, we must use the deployment name instead of the model name
        api_model = azure_deployment if use_azure and azure_deployment else model

        # Prepare API call parameters
        api_params = {
            "model": api_model,
            "input": texts,
        }

        # Add encoding_format parameter (some providers like Yandex don't support base64)
        # OpenAI client defaults to base64, so we must explicitly set it to "float" if disabled
        api_params["encoding_format"] = "base64" if EMBEDDING_USE_BASE64 else "float"

        # Add dimensions parameter only if embedding_dim is provided
        if embedding_dim is not None:
            api_params["dimensions"] = embedding_dim

        # Make API call
        response = await openai_async_client.embeddings.create(**api_params)

        usage = getattr(response, "usage", None)
        if token_tracker and usage is not None:
            token_counts = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "total_tokens": getattr(usage, "total_tokens", 0),
            }
            token_tracker.add_usage(token_counts)
        # For the embedding token counter check; a no-op unless one is running.
        report_embedding_usage(
            getattr(getattr(response, "usage", None), "prompt_tokens", None)
        )

        rows = response.data
        # Some compatible endpoints omit indices entirely. Preserve their
        # response order, but never accept an ambiguous partially indexed batch.
        indices = [getattr(row, "index", None) for row in rows]
        if any(index is not None for index in indices):
            if (
                len(indices) != len(texts)
                or any(type(index) is not int for index in indices)
                or set(indices) != set(range(len(texts)))
            ):
                raise ValueError(
                    f"OpenAI-compatible API returned invalid embedding indices "
                    f"for {len(texts)} texts (first 10: {indices[:10]})"
                )
            rows = sorted(rows, key=lambda row: row.index)

        return np.array(
            [
                np.array(dp.embedding, dtype=np.float32)
                if isinstance(dp.embedding, list)
                else np.frombuffer(base64.b64decode(dp.embedding), dtype=np.float32)
                for dp in rows
            ]
        )
    finally:
        await _close_openai_client_if_unowned(
            openai_async_client, caller_supplied_http_client
        )


# Azure OpenAI wrapper functions for backward compatibility
async def azure_openai_complete_if_cache(
    model,
    prompt,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    enable_cot: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    token_tracker: Any | None = None,
    stream: bool | None = None,
    timeout: int | None = None,
    api_version: str | None = None,
    keyword_extraction: bool = False,
    **kwargs,
):
    """Azure OpenAI completion wrapper function.

    This function provides backward compatibility by wrapping the unified
    openai_complete_if_cache implementation with Azure-specific parameter handling.

    All parameters from the underlying openai_complete_if_cache are exposed to ensure
    full feature parity and API consistency.
    """
    # Handle Azure-specific environment variables and parameters
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT") or model or os.getenv("LLM_MODEL")
    base_url = (
        base_url or os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("LLM_BINDING_HOST")
    )
    api_key = (
        api_key or os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("LLM_BINDING_API_KEY")
    )
    api_version = (
        api_version
        or os.getenv("AZURE_OPENAI_API_VERSION")
        or os.getenv("OPENAI_API_VERSION")
        or "2024-08-01-preview"
    )

    # Call the unified implementation with Azure-specific parameters
    return await openai_complete_if_cache(
        model=deployment,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        base_url=base_url,
        api_key=api_key,
        token_tracker=token_tracker,
        stream=stream,
        timeout=timeout,
        use_azure=True,
        azure_deployment=deployment,
        api_version=api_version,
        keyword_extraction=keyword_extraction,
        **kwargs,
    )


async def azure_openai_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    keyword_extraction=False,
    entity_extraction=False,
    **kwargs,
) -> str:
    """Azure OpenAI complete wrapper function.

    Provides backward compatibility for azure_openai_complete calls.
    """
    apply_llm_timeout(kwargs, client_config_keys=("openai_client_configs",))
    if history_messages is None:
        history_messages = []
    entity_extraction = kwargs.pop("entity_extraction", entity_extraction)
    result = await azure_openai_complete_if_cache(
        os.getenv("LLM_MODEL", "gpt-4o-mini"),
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        keyword_extraction=keyword_extraction,
        entity_extraction=entity_extraction,
        **kwargs,
    )
    return result


@wrap_embedding_func_with_attrs(
    embedding_dim=1536,
    max_token_size=8192,
    model_name="my-text-embedding-3-large-deployment",
    supports_asymmetric=True,
)
async def azure_openai_embed(
    texts: list[str],
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    embedding_dim: int | None = None,
    token_tracker: Any | None = None,
    client_configs: dict[str, Any] | None = None,
    api_version: str | None = None,
    context: str = "document",
    query_prefix: str | None = None,
    document_prefix: str | None = None,
    max_token_size: int | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """Azure OpenAI embedding wrapper function.

    This function provides backward compatibility by wrapping the unified
    openai_embed implementation with Azure-specific parameter handling.

    All parameters from the underlying openai_embed are exposed to ensure
    full feature parity and API consistency.

    ``max_token_size`` must stay a named parameter here: EmbeddingFunc.__call__
    injects it from the @wrap_embedding_func_with_attrs decorator only when
    the wrapped function's own signature declares it, and it is then
    forwarded to openai_embed.func to truncate oversized texts before they
    reach the Azure API, exactly as the standard OpenAI binding does.

    IMPORTANT - Decorator Usage:

    1. This function is decorated with @wrap_embedding_func_with_attrs to provide
       the EmbeddingFunc interface for users who need to access embedding_dim
       and other attributes.

    2. This function does NOT use @retry decorator to avoid double-wrapping,
       since the underlying openai_embed.func already has retry logic.

    3. This function calls openai_embed.func (the unwrapped function) instead of
       openai_embed (the EmbeddingFunc instance) to avoid double decoration issues:

       ✅ Correct: await openai_embed.func(...)  # Calls unwrapped function with retry
       ❌ Wrong:   await openai_embed(...)       # Would cause double EmbeddingFunc wrapping

    Double decoration causes:
    - Double injection of embedding_dim parameter
    - Incorrect parameter passing to the underlying implementation
    - Runtime errors due to parameter conflicts

    The call chain with correct implementation:
    azure_openai_embed(texts)
    → EmbeddingFunc.__call__(texts)              # azure's decorator
      → azure_openai_embed_impl(texts, embedding_dim=1536)
        → openai_embed.func(texts, ...)
          → @retry_wrapper(texts, ...)           # openai's retry (only one layer)
            → openai_embed_impl(texts, ...)
              → actual embedding computation
    """
    # Handle Azure-specific environment variables and parameters
    deployment = (
        os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
        or model
        or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    base_url = (
        base_url
        or os.getenv("AZURE_EMBEDDING_ENDPOINT")
        or os.getenv("EMBEDDING_BINDING_HOST")
    )
    api_key = (
        api_key
        or os.getenv("AZURE_EMBEDDING_API_KEY")
        or os.getenv("EMBEDDING_BINDING_API_KEY")
    )
    api_version = (
        api_version
        or os.getenv("AZURE_EMBEDDING_API_VERSION")
        or os.getenv("AZURE_OPENAI_API_VERSION")
        or os.getenv("OPENAI_API_VERSION")
        or "2024-08-01-preview"
    )

    # CRITICAL: Call openai_embed.func (unwrapped) to avoid double decoration
    # openai_embed is an EmbeddingFunc instance, .func accesses the underlying function
    return await openai_embed.func(
        texts=texts,
        model=deployment,
        base_url=base_url,
        api_key=api_key,
        embedding_dim=embedding_dim,
        max_token_size=max_token_size,
        token_tracker=token_tracker,
        client_configs=client_configs,
        use_azure=True,
        azure_deployment=deployment,
        api_version=api_version,
        context=context,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        timeout=timeout,
    )
