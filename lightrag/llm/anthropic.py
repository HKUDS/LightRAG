from ..utils import verbose_debug, VERBOSE_DEBUG
import sys
import os
import logging
import warnings
from typing import Any, Union, AsyncIterator
import pipmaster as pm  # Pipmaster for dynamic library install

if sys.version_info < (3, 9):
    from typing import AsyncIterator
else:
    from collections.abc import AsyncIterator

# Install Anthropic SDK if not present
if not pm.is_installed("anthropic"):
    pm.install("anthropic")

from anthropic import (
    AsyncAnthropic,
    APIConnectionError,
    RateLimitError,
    APITimeoutError,
)
from lightrag.exceptions import ContentPolicyViolationError, EmptyTruncatedResponseError
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    empty_length_truncated_hint,
    format_response_diagnostics,
    provider_timeout,
    StreamingUnicodeDecoder,
    logger,
    TruncatedResponse,
)
from lightrag.api import __api_version__


class InvalidResponseError(Exception):
    """A non-streaming response with no text content block.

    A response with no text block that hit the output or context token limit
    raises ``EmptyTruncatedResponseError`` instead. Nothing retries this error:
    the SDK is this binding's only retry layer and does not retry a successful
    response.
    """

    pass


# Retry ownership belongs to the Anthropic SDK, so there is no tenacity layer
# here: stacking one on top of the SDK loop multiplied the attempts (3x3) and
# overrode a server's ``x-should-retry: false``. The SDK loop obeys
# ``x-should-retry`` and ``retry-after`` and retries connection errors,
# timeouts, 408, 409, 429 and >= 500 (incl. 529 overloaded). Its default of
# two retries backs off only 0.5 s + 1 s when no ``retry-after`` arrives (5xx,
# connection errors, Anthropic-compatible endpoints), which is too short for a
# pipeline whose failed extraction call fails the whole document. Four retries
# back off 0.5 + 1 + 2 + 4 s, about the window the OpenAI binding's tenacity
# loop gives (4 s + 4 s). Each attempt gets the full ``timeout``; inside
# LightRAG's LLM worker queue the whole call is still capped at
# ``2 * llm_timeout``, so the larger budget cannot stretch a hung call.
#
# The OpenAI binding resolved the same double loop the other way
# (``max_retries=0``, tenacity owns retries) so that a predicate can fail
# permanent spend-stop 429s fast, which the body-blind SDK loop cannot. This
# binding has no such classification to protect, and the SDK's
# ``x-should-retry`` / ``retry-after`` handling is worth keeping.
#
# ContentPolicyViolationError is deliberately absent from every retry path: the
# SDK only retries transport/status failures, never a successful response, so
# the post-response moderation verdicts classified below fail once by design.
_DEFAULT_MAX_RETRIES = 4

# Stop reasons that mean generation hit a limit rather than finishing. The
# non-streaming path wraps partial text in TruncatedResponse; the streaming
# path has already yielded its text, so it emits the empty marker the
# Ollama-compatible routes use to report done_reason="length". When no visible
# text was produced, both paths raise EmptyTruncatedResponseError instead.
_TRUNCATION_STOP_REASONS = frozenset({"max_tokens", "model_context_window_exceeded"})


def _refusal_error(stop_details: Any) -> ContentPolicyViolationError:
    """Build the error for ``stop_reason="refusal"``, naming the category.

    ``stop_details`` (``{type: "refusal", category, explanation}``) is absent on
    older API versions; the category is reported only when present.
    """
    category = getattr(stop_details, "category", None)
    if category is None and isinstance(stop_details, dict):
        category = stop_details.get("category")
    detail = "stop_reason=refusal"
    if category:
        detail = f"{detail}, category={category}"
    return ContentPolicyViolationError(
        f"Anthropic API refused to generate a response ({detail})"
    )


def _empty_truncated_error(
    *,
    stop_reason: str,
    output_tokens: int | None,
    block_types: list[Any],
    thinking_len: int,
) -> EmptyTruncatedResponseError:
    """Build and log the non-retryable error for an empty truncated response."""
    diagnostics = format_response_diagnostics(
        stop_reason=stop_reason,
        output_tokens=output_tokens,
        content_block_types=block_types,
        thinking_len=thinking_len,
    )
    if stop_reason == "model_context_window_exceeded":
        hint = "shorten the input or use a model with a larger context window"
    else:
        # Redacted thinking spends budget despite having no readable length.
        hint = empty_length_truncated_hint(
            "consider raising max_tokens or lowering thinking.budget_tokens",
            reasoning_consumed_budget=(
                thinking_len > 0
                or any(t in ("thinking", "redacted_thinking") for t in block_types)
            ),
        )
    message = f"Anthropic API returned no usable text ({diagnostics}): {hint}"
    logger.error(message)
    return EmptyTruncatedResponseError(message)


def _tracker_usage(read: Any) -> dict[str, int]:
    """Map Anthropic usage fields to the TokenTracker shape.

    Anthropic's ``input_tokens`` leaves out cached input, so the cache reads
    and writes are added back into ``prompt_tokens`` (which then means the
    same as OpenAI's) and are also passed on separately. A cache count the
    response doesn't carry is left out instead of being reported as 0.
    """
    cache_write = read("cache_creation_input_tokens")
    cache_read = read("cache_read_input_tokens")
    prompt_tokens = (read("input_tokens") or 0) + (cache_write or 0) + (cache_read or 0)
    output_tokens = read("output_tokens") or 0
    counts = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
    }
    if cache_read is not None:
        counts["cached_prompt_tokens"] = cache_read
    if cache_write is not None:
        counts["cache_creation_tokens"] = cache_write
    return counts


async def anthropic_complete_if_cache(
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    enable_cot: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    image_inputs: list[Any] | None = None,
    token_tracker: Any | None = None,
    cache_system_prompt: bool = False,
    **kwargs: Any,
) -> Union[str, AsyncIterator[str]]:
    """Call Anthropic Messages API with LightRAG-compatible shims.

    Prompt caching:
    - ``cache_system_prompt=True`` puts a ``cache_control`` breakpoint on the
      system prompt, so calls that share it (every chunk of an extraction
      run) read it from Anthropic's cache instead of paying for it again.
      Off by default: a cache write costs more than plain input, so a run
      with only a few calls can end up paying more. Prompts below the
      model's minimum cacheable length are simply not cached.
    - Turn it on for the ``extract`` role only, e.g. ``RoleLLMConfig(kwargs=
      {"cache_system_prompt": True})``. The query roles put the retrieved
      context into the system prompt, so there every call pays for a cache
      write that is almost never read. It does not change LightRAG's own LLM
      cache keys.
    - With a ``token_tracker``, cache reads and writes show up as
      ``cached_prompt_tokens`` and ``cache_creation_tokens``.

    Retries:
    - The Anthropic SDK is the only retry layer (see the comment on
      ``_DEFAULT_MAX_RETRIES``). Pass ``max_retries`` to override its budget
      per call; ``0`` disables retries.
    - When the budget is exhausted, the SDK's own exception
      (``RateLimitError``, ``APIStatusError``, ``APIConnectionError``, ...)
      propagates unchanged, never a ``tenacity.RetryError``.

    Extended thinking:
    - ``thinking={...}`` may be passed through ``kwargs`` and is forwarded to
      the API, but its output is discarded: only ``text`` blocks (streaming:
      text deltas) reach the caller. ``enable_cot`` has no effect.

    Structured output note:
    - This adapter does not support OpenAI-style ``response_format`` JSON mode.
    - If callers pass ``response_format``, it is stripped before the request.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      accepted only as compatibility shims; they emit warnings and are ignored.
    """
    if history_messages is None:
        history_messages = []
    if enable_cot:
        logger.debug(
            "enable_cot=True is not supported for the Anthropic API and will be ignored."
        )
    if not api_key:
        api_key = os.environ.get("ANTHROPIC_API_KEY")

    default_headers = {
        "User-Agent": f"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_8) LightRAG/{__api_version__}",
        "Content-Type": "application/json",
    }

    # Set logger level to INFO when VERBOSE_DEBUG is off
    if not VERBOSE_DEBUG and logger.level == logging.DEBUG:
        logging.getLogger("anthropic").setLevel(logging.INFO)

    kwargs.pop("hashing_kv", None)
    # Anthropic Messages API has no JSON mode; drop legacy flags and
    # response_format. Emit DeprecationWarning when the booleans were set.
    if kwargs.pop("keyword_extraction", False):
        warnings.warn(
            "anthropic_complete_if_cache(keyword_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if kwargs.pop("entity_extraction", False):
        warnings.warn(
            "anthropic_complete_if_cache(entity_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    kwargs.pop("response_format", None)
    # <= 0 or unset means the SDK default. The SDK reads an explicit
    # timeout=None as "no timeout at all", so it is only passed when set.
    timeout = provider_timeout(kwargs.pop("timeout", None))
    client_timeout = {} if timeout is None else {"timeout": timeout}
    # Client option, not a ``messages.create`` parameter.
    max_retries = kwargs.pop("max_retries", None)
    if max_retries is None:
        max_retries = _DEFAULT_MAX_RETRIES

    # Require max_tokens; the Anthropic SDK errors if it's missing
    kwargs.setdefault("max_tokens", 8192)
    # Pop stream from kwargs so it doesn't leak into create_params;
    # default to False (non-streaming) for consistency with other providers
    stream = kwargs.pop("stream", False)

    anthropic_async_client = (
        AsyncAnthropic(
            default_headers=default_headers,
            api_key=api_key,
            max_retries=max_retries,
            **client_timeout,
        )
        if base_url is None
        else AsyncAnthropic(
            base_url=base_url,
            default_headers=default_headers,
            api_key=api_key,
            max_retries=max_retries,
            **client_timeout,
        )
    )

    # The Messages API accepts only user and assistant turns in ``messages``;
    # a system turn in the history (an OpenAI-style chat client sends its
    # system prompt that way) goes to the top-level ``system`` field instead.
    # A blank one is dropped: the API rejects an empty text block.
    messages: list[dict[str, Any]] = []
    history_system_texts: list[str] = []
    for message in history_messages:
        if message.get("role") == "system":
            if message["content"].strip():
                history_system_texts.append(message["content"])
        else:
            messages.append(message)
    if image_inputs:
        from lightrag.llm._vision_utils import normalize_image_inputs

        normalized_images = normalize_image_inputs(image_inputs)
        user_content: list[dict[str, Any]] = []
        for img in normalized_images:
            user_content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": img.mime_type,
                        "data": img.base64_str,
                    },
                }
            )
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": prompt})

    logger.debug("===== Sending Query to Anthropic LLM =====")
    logger.debug(f"Model: {model}   Base URL: {base_url}")
    logger.debug(f"Additional kwargs: {kwargs}")
    verbose_debug(f"Query: {prompt}")
    verbose_debug(f"System prompt: {system_prompt}")

    try:
        create_params = {
            "model": model,
            "messages": messages,
            "stream": stream,
            **kwargs,
        }
        system_blocks: list[dict[str, Any]] = []
        if system_prompt:
            if cache_system_prompt:
                system_blocks.append(
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                )
            elif not history_system_texts:
                create_params["system"] = system_prompt
            else:
                system_blocks.append({"type": "text", "text": system_prompt})
        system_blocks.extend(
            {"type": "text", "text": text} for text in history_system_texts
        )
        if system_blocks:
            create_params["system"] = system_blocks
        response = await anthropic_async_client.messages.create(**create_params)
    except APITimeoutError as e:
        # APITimeoutError subclasses APIConnectionError, so it must come first
        # or it would be swallowed by the broader handler below.
        logger.error(f"Anthropic API Timeout Error: {e}")
        try:
            await anthropic_async_client.close()
        except Exception as close_error:
            logger.warning(f"Failed to close Anthropic client: {close_error}")
        raise
    except APIConnectionError as e:
        logger.error(f"Anthropic API Connection Error: {e}")
        try:
            await anthropic_async_client.close()
        except Exception as close_error:
            logger.warning(f"Failed to close Anthropic client: {close_error}")
        raise
    except RateLimitError as e:
        logger.error(f"Anthropic API Rate Limit Error: {e}")
        try:
            await anthropic_async_client.close()
        except Exception as close_error:
            logger.warning(f"Failed to close Anthropic client: {close_error}")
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
            f"Anthropic API Call Failed,\nModel: {model},\nParams: {kwargs}, Got: {e}{extra}"
        )
        try:
            await anthropic_async_client.close()
        except Exception as close_error:
            logger.warning(f"Failed to close Anthropic client: {close_error}")
        raise
    except BaseException:
        # CancelledError (and other BaseExceptions) aren't caught above, yet a
        # cancellation while awaiting create() — before we hold the response or
        # stream — would otherwise leak the client. Close it, then re-raise the
        # cancellation untouched (cooperative cancellation).
        try:
            await anthropic_async_client.close()
        except Exception as close_error:
            logger.warning(f"Failed to close Anthropic client: {close_error}")
        raise

    if not stream:
        try:
            # Record usage before extracting content text: the API call is
            # already billed and response.usage is already populated at this
            # point, but extraction raises when no content block is a text
            # block -- that must not cost the tracker a real, billed call.
            if token_tracker and getattr(response, "usage", None):
                usage = response.usage
                token_tracker.add_usage(
                    _tracker_usage(lambda field: getattr(usage, field, None))
                )
            # When extended thinking is enabled, the content list interleaves
            # ThinkingBlock/RedactedThinkingBlock entries with the visible
            # answer -- [thinking, text, thinking, text] is a real shape, not
            # just [thinking, text] -- so every text block must be joined, not
            # just the first one found. Checked by ``.type`` rather than
            # ``hasattr(block, "text")``: a future block type could carry an
            # unrelated ``.text`` attribute.
            text_blocks = [
                block.text
                for block in response.content
                if getattr(block, "type", None) == "text"
            ]
            content = "".join(text_blocks) if text_blocks else None
            stop_reason = getattr(response, "stop_reason", None)
            if stop_reason == "refusal":
                # Anthropic's safety classifiers declined. Raised regardless of
                # any text that survived: flagged partial output must never be
                # returned or cached as a complete answer.
                raise _refusal_error(getattr(response, "stop_details", None))
            truncated = stop_reason in _TRUNCATION_STOP_REASONS
            if content is None or (truncated and not content.strip()):
                if truncated:
                    # Reasoning can use the remaining budget before any visible
                    # text is produced. Retrying the same prompt and limits
                    # would not make more room for the answer.
                    block_types = [
                        getattr(block, "type", None) for block in response.content
                    ]
                    thinking_len = sum(
                        len(getattr(block, "thinking", "") or "")
                        for block in response.content
                    )
                    usage = getattr(response, "usage", None)
                    raise _empty_truncated_error(
                        stop_reason=stop_reason,
                        output_tokens=getattr(usage, "output_tokens", None),
                        block_types=block_types,
                        thinking_len=thinking_len,
                    )
                raise InvalidResponseError(
                    f"Anthropic API returned no text content block (stop_reason={stop_reason})"
                )
            if truncated:
                content = TruncatedResponse(content)
            return content
        finally:
            try:
                await anthropic_async_client.close()
            except Exception as close_error:
                logger.warning(f"Failed to close Anthropic client: {close_error}")

    async def stream_response():
        usage_counts: dict[str, int] = {}
        decoder = StreamingUnicodeDecoder()
        truncation_stop_reason: str | None = None
        has_visible_text = False
        block_types: list[Any] = []
        thinking_len = 0
        try:
            async for event in response:
                usage = getattr(event, "usage", None)
                if usage is None:
                    usage = getattr(getattr(event, "message", None), "usage", None)
                if usage is not None:
                    for field in (
                        "input_tokens",
                        "output_tokens",
                        "cache_creation_input_tokens",
                        "cache_read_input_tokens",
                    ):
                        value = getattr(usage, field, None)
                        if value is not None:
                            usage_counts[field] = value
                content_block = getattr(event, "content_block", None)
                if content_block is not None:
                    block_type = getattr(content_block, "type", None)
                    if block_type is not None:
                        block_types.append(block_type)
                    initial_thinking = getattr(content_block, "thinking", None)
                    if isinstance(initial_thinking, str):
                        thinking_len += len(initial_thinking)
                # ``message_delta`` carries the terminal stop_reason. Raise
                # before yielding more text: a refusal must reach the consumer
                # as an error, never as a completed stream.
                delta = getattr(event, "delta", None)
                thinking_delta = getattr(delta, "thinking", None)
                if isinstance(thinking_delta, str):
                    thinking_len += len(thinking_delta)
                stop_reason = getattr(delta, "stop_reason", None)
                if stop_reason == "refusal":
                    # The request is billed: count what it spent first.
                    if token_tracker and usage_counts:
                        token_tracker.add_usage(_tracker_usage(usage_counts.get))
                    raise _refusal_error(getattr(delta, "stop_details", None))
                if stop_reason in _TRUNCATION_STOP_REASONS:
                    truncation_stop_reason = stop_reason
                content = (
                    event.delta.text
                    if hasattr(event, "delta")
                    and hasattr(event.delta, "text")
                    and event.delta.text
                    else None
                )
                if content is None:
                    continue
                if text := decoder.feed(content):
                    if text.strip():
                        has_visible_text = True
                    yield text
            if tail := decoder.flush():
                if tail.strip():
                    has_visible_text = True
                yield tail
            if token_tracker and usage_counts:
                token_tracker.add_usage(_tracker_usage(usage_counts.get))
            if truncation_stop_reason is not None:
                if not has_visible_text:
                    raise _empty_truncated_error(
                        stop_reason=truncation_stop_reason,
                        output_tokens=usage_counts.get("output_tokens"),
                        block_types=block_types,
                        thinking_len=thinking_len,
                    )
                logger.warning(
                    "Anthropic stream truncated by token limit "
                    f"(stop_reason={truncation_stop_reason}), returning partial content"
                )
                yield TruncatedResponse("")
        except EmptyTruncatedResponseError:
            raise
        except Exception as e:
            logger.error(f"Error in stream response: {str(e)}")
            raise
        finally:
            # Release the streaming response and the client. The generator owns
            # the client lifetime, so the caller never closes it; finally also
            # runs on GeneratorExit (early break) which the except clause above
            # cannot catch. AsyncStream exposes close() (not aclose()).
            #
            # The client close lives in an outer finally so it still runs if
            # response.close() is interrupted by CancelledError (a BaseException,
            # not caught by `except Exception`) — otherwise task cancellation /
            # client disconnect during stream teardown would leak the client.
            try:
                try:
                    await response.close()
                except Exception as close_error:
                    logger.warning(f"Failed to close Anthropic stream: {close_error}")
            finally:
                try:
                    await anthropic_async_client.close()
                except Exception as close_error:
                    logger.warning(f"Failed to close Anthropic client: {close_error}")

    return stream_response()


# Generic Anthropic completion function
async def anthropic_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    enable_cot: bool = False,
    cache_system_prompt: bool = False,
    **kwargs: Any,
) -> Union[str, AsyncIterator[str]]:
    """Prompt-first Anthropic completion, usable as ``llm_model_func``.

    ``cache_system_prompt`` is a named parameter, not left to ``**kwargs``,
    because the ``{ROLE}_LLM_CACHE_SYSTEM_PROMPT`` env seed is applied only to
    a function that declares it; :func:`anthropic_complete_if_cache` documents
    what the flag does.
    """
    apply_llm_timeout(kwargs)
    if history_messages is None:
        history_messages = []
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]
    return await anthropic_complete_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        cache_system_prompt=cache_system_prompt,
        **kwargs,
    )


# Backward-compatibility shim: the previous embedding implementation lived in
# this module under the (misleading) name ``anthropic_embed`` even though it
# called Voyage AI under the hood. The real implementation now lives in
# ``lightrag.llm.voyageai.voyageai_embed``. Keep the old name importable for one
# release cycle so downstream users get a clear deprecation warning instead of
# an ImportError. Remove in a future major version.
def anthropic_embed(*args, **kwargs):
    """Deprecated alias for :func:`lightrag.llm.voyageai.voyageai_embed`.

    This shim accepts the same arguments as the original ``anthropic_embed``
    function (which was always backed by VoyageAI) and forwards them to
    :func:`voyageai_embed`. It will be removed in a future release.
    """

    warnings.warn(
        "lightrag.llm.anthropic.anthropic_embed is deprecated and will be "
        "removed in a future release. Import "
        "lightrag.llm.voyageai.voyageai_embed instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    from lightrag.llm.voyageai import voyageai_embed

    return voyageai_embed.func(*args, **kwargs)
