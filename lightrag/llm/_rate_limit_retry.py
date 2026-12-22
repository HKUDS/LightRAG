"""The throughput-429 retry schedule shared by the provider bindings.

A throughput 429 gets its own schedule. The transient-error schedule (three
attempts, 4 s apart) is over in 8 s, while provider quotas are counted per
minute, so a throttled call failed long before its window refilled. A 429 is
instead retried with backoff that doubles from 4 s up to 60 s, never sooner
than the server's retry hint, for as long as the call's time budget
(``rate_limit_budget``) allows. A budget too short for that schedule never
gives a 429 less than the transient schedule did: the decorator's attempts
(three by default) on its own wait. Every other retryable error keeps that
transient schedule.

A binding supplies what differs per SDK: which errors are throughput 429s and
where the retry hint is read from. A 429 that will not clear within the window
(a spent budget or quota) is not one: the binding either leaves it out of its
``retry`` predicate, failing fast, or lets it keep the transient schedule.
Lives apart from ``lightrag/llm/openai.py`` so a binding does not import
another SDK to use it.
"""

from __future__ import annotations

import email.utils
import math
import time
from collections.abc import Callable, Mapping
from typing import Any

from tenacity import RetryCallState

from lightrag.constants import (
    DEFAULT_EMBEDDING_TIMEOUT,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_RERANK_TIMEOUT,
)
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import embedding_timeout, provider_timeout, rerank_timeout

TRANSIENT_MAX_ATTEMPTS = 3
RATE_LIMIT_FIRST_WAIT = 4.0
RATE_LIMIT_MAX_WAIT = 60.0


def retry_after_from_headers(headers: Mapping[str, str] | None) -> float | None:
    """The ``retry-after-ms`` / ``Retry-After`` hint in seconds, or None.

    ``headers`` must look names up case-insensitively (httpx ``Headers``,
    aiohttp ``CIMultiDictProxy``). Reads milliseconds, seconds, or an HTTP
    date. A missing, unparsable or non-finite value is None; a past date is
    negative.
    """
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


def rate_limit_backoff(attempt_number: int) -> float:
    """The 429 backoff after attempt ``attempt_number``: 4, 8, 16, 32, then 60 s."""
    doublings = min(max(attempt_number - 1, 0), 8)
    return min(RATE_LIMIT_MAX_WAIT, RATE_LIMIT_FIRST_WAIT * 2**doublings)


def rate_limit_wait(attempt_number: int, retry_after: float | None) -> float:
    """Seconds to wait after a throughput 429: the backoff, or the server's
    retry hint when that is longer, capped at 60 s."""
    backoff = rate_limit_backoff(attempt_number)
    if retry_after is not None and retry_after > backoff:
        return min(RATE_LIMIT_MAX_WAIT, retry_after)
    return backoff


def rate_limit_budget(timeout: Any, default: float) -> float:
    """Seconds of 429 retrying one call may take: its own timeout.

    LightRAG's worker queue cancels a call after twice the timeout it was
    sized from. A retry that starts within one timeout of the first attempt
    still has its full request timeout before that cap, so the caller gets the
    provider's 429 rather than a worker timeout. Raising ``EMBEDDING_TIMEOUT``
    / ``LLM_TIMEOUT`` / ``RERANK_TIMEOUT`` therefore lengthens the 429 window
    too. Without a positive numeric timeout (outside LightRAG, or an
    ``httpx.Timeout``), ``default`` applies.
    """
    timeout = provider_timeout(timeout)
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        return float(timeout)
    return default


def complete_rate_limit_budget(retry_state: RetryCallState) -> float:
    """The 429 budget of a completion call: the timeout its queue was sized from.

    Inside LightRAG that is the role's LLM timeout (or ``default_llm_timeout``),
    the value ``apply_llm_timeout`` fills in, and it wins over a ``timeout``
    argument: the argument is the request timeout, while the queue's cap is
    what a retry must not outlive. Outside LightRAG, or when LightRAG sets no
    timeout, a positive numeric ``timeout`` argument applies, then the default.
    """
    return llm_call_rate_limit_budget(
        retry_state.kwargs.get("hashing_kv"), retry_state.kwargs.get("timeout")
    )


def llm_call_rate_limit_budget(hashing_kv: Any, timeout: Any) -> float:
    """``complete_rate_limit_budget`` for a call's ``hashing_kv`` and ``timeout``.

    Reads the role's LLM timeout from the current context, so call it inside
    the role call: a stream read later by another task has left that context.
    """
    queue = {"hashing_kv": hashing_kv}
    apply_llm_timeout(queue)
    queue_timeout = provider_timeout(queue.get("timeout"))
    if isinstance(queue_timeout, (int, float)) and not isinstance(queue_timeout, bool):
        timeout = queue_timeout
    return rate_limit_budget(timeout, DEFAULT_LLM_TIMEOUT)


def embedding_rate_limit_budget(_retry_state: RetryCallState) -> float:
    """The 429 budget of an embedding call: its queue's ``default_embedding_timeout``.

    Not the binding's ``timeout`` argument: the queue's cap is what a retry
    must not outlive.
    """
    return rate_limit_budget(embedding_timeout(), DEFAULT_EMBEDDING_TIMEOUT)


def rerank_rate_limit_budget(_retry_state: RetryCallState) -> float:
    """The 429 budget of a rerank call: its queue's ``default_rerank_timeout``."""
    return rate_limit_budget(rerank_timeout(), DEFAULT_RERANK_TIMEOUT)


class RateLimitAwareRetry:
    """tenacity ``wait`` and ``stop`` callables for one binding's decorator.

    ``transient_wait`` is the decorator's wait for every error but a
    throughput 429, and ``transient_attempts`` its attempt count; ``budget``
    maps the retry state to the seconds of 429 retrying the call may take
    (``complete_rate_limit_budget`` and its siblings). ``is_rate_limit`` tells
    a throughput 429 from every other error the decorator's ``retry``
    predicate lets through, which keeps the transient schedule; it must
    return False for a 429 that will not clear within the window.
    ``retry_after`` returns the server's hint for a throughput 429 in
    seconds, or None.
    """

    def __init__(
        self,
        transient_wait: Callable[[RetryCallState], float],
        budget: Callable[[RetryCallState], float],
        *,
        is_rate_limit: Callable[[BaseException], bool],
        retry_after: Callable[[BaseException], float | None],
        transient_attempts: int = TRANSIENT_MAX_ATTEMPTS,
    ) -> None:
        self._transient_wait = transient_wait
        self._budget = budget
        self._is_rate_limit = is_rate_limit
        self._retry_after = retry_after
        self._transient_attempts = transient_attempts

    def _rate_limit_error(self, retry_state: RetryCallState) -> BaseException | None:
        outcome = retry_state.outcome
        error = outcome.exception() if outcome is not None else None
        if error is None or not self._is_rate_limit(error):
            return None
        return error

    def _rate_limit_plan(
        self, retry_state: RetryCallState, error: BaseException
    ) -> float | None:
        """Seconds to wait before retrying this throughput 429, or None to stop.

        ``wait`` and ``stop`` both read it, so they cannot disagree.
        """
        attempt = retry_state.attempt_number
        retry_after = self._retry_after(error)
        # What the server asks for, uncapped: a hint beyond the budget fails
        # the call now instead of sleeping into the worker queue's cancel.
        needed = max(rate_limit_backoff(attempt), retry_after or 0.0)
        # Time spent is the wall clock, or the waits scheduled so far when
        # they were not slept; the backoff sum keeps the attempts bounded when
        # a test replaces the wait.
        spent = max(
            retry_state.seconds_since_start or 0.0,
            retry_state.idle_for,
            sum(rate_limit_backoff(n) for n in range(1, attempt)),
        )
        if spent + needed <= self._budget(retry_state):
            return rate_limit_wait(attempt, retry_after)
        # Out of budget. A 429 still gets what any transient error gets --
        # the decorator's attempts on its own wait (three, 4 s apart, for
        # wait_exponential(min=4)) -- unless the server asked for longer.
        if attempt < self._transient_attempts:
            floor = self._transient_wait(retry_state)
            if retry_after is None or retry_after <= floor:
                return floor
        return None

    def wait(self, retry_state: RetryCallState) -> float:
        error = self._rate_limit_error(retry_state)
        if error is None:
            return self._transient_wait(retry_state)
        return self._rate_limit_plan(retry_state, error) or 0.0

    def stop(self, retry_state: RetryCallState) -> bool:
        error = self._rate_limit_error(retry_state)
        if error is None:
            return retry_state.attempt_number >= self._transient_attempts
        return self._rate_limit_plan(retry_state, error) is None
