"""Shared retry classification for bindings that call HTTP APIs via aiohttp.

Used by ``lightrag.llm.jina``, ``lightrag.llm.lollms`` and ``lightrag.rerank``;
jina and the rerank API also wait out a throughput 429 on the shared schedule
(``lightrag.llm._rate_limit_retry``) through the two helpers at the end.
An ``aiohttp.ClientResponseError`` is raised for every non-200 response alike,
so a retry policy keyed on the exception type alone retries a bad API key or a
malformed request exactly as eagerly as a rate limit.
"""

from __future__ import annotations

import asyncio

import aiohttp

from lightrag.llm._error_utils import is_permanent_rate_limit_error
from lightrag.llm._rate_limit_retry import retry_after_from_headers

# 408 / 409 / 429: the client-error statuses a later attempt can succeed at.
# Same set as the zhipu binding; the openai binding retries 408 / 409 next to
# its RateLimitError handling.
TRANSIENT_STATUS_CODES = frozenset({408, 409, 429})


def is_transient_aiohttp_error(exc: BaseException) -> bool:
    """tenacity predicate: retry connection failures and transient statuses.

    An ``aiohttp.ClientResponseError`` is retried only for 408 / 409 / 429 and
    5xx; every other status (bad API key, exhausted balance, malformed or
    oversized request) fails on the first attempt.

    Without a response, only ``ClientConnectionError`` (refused, reset or
    timed-out connections, DNS failures), ``ClientPayloadError`` (a body cut
    off mid-transfer) and ``TimeoutError`` are retried. The last is what an
    expired ``aiohttp.ClientTimeout(total=...)`` raises: a bare
    ``asyncio.TimeoutError``, not a ``ClientError``. An outer cancellation
    (the LightRAG queue's own cap) is ``CancelledError`` and never retried.
    ``aiohttp.ClientError`` itself is too broad: it also covers permanent
    local failures such as ``InvalidURL`` (a malformed ``base_url``), which no
    retry can fix.

    Pair it with ``reraise=True`` so callers receive the last attempt's own
    exception rather than ``tenacity.RetryError``.
    """
    if isinstance(exc, aiohttp.ClientResponseError):
        return exc.status in TRANSIENT_STATUS_CODES or exc.status >= 500
    return isinstance(
        exc,
        (
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
            asyncio.TimeoutError,
        ),
    )


def is_aiohttp_rate_limit_error(exc: BaseException) -> bool:
    """A throughput 429: retried on the shared 429 schedule.

    A LiteLLM ``budget_exceeded`` / OpenAI ``insufficient_quota`` 429 (a proxy
    in front of the provider) is not one; read from the rendered message, it
    keeps the three-attempt schedule every other transient error gets.
    """
    return (
        isinstance(exc, aiohttp.ClientResponseError)
        and exc.status == 429
        and not is_permanent_rate_limit_error(exc)
    )


def aiohttp_retry_after(exc: BaseException) -> float | None:
    """The ``Retry-After`` hint of a ``ClientResponseError``, in seconds.

    Only present when the raiser passed ``headers=response.headers``.
    """
    return retry_after_from_headers(getattr(exc, "headers", None))
