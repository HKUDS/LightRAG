"""Client-side requests-per-minute / tokens-per-minute pacing for provider calls.

``MAX_ASYNC`` caps how many provider calls run at once, which is not what a
provider's quota counts: OpenAI, Azure, Anthropic, Gemini, Bedrock and most
hosted OpenAI-compatible APIs meter requests and tokens per minute. A fast
model under a low quota therefore answers 429 on every burst, and the bindings
can only wait those out after the fact. :class:`ProviderRateLimiter` paces the
calls so they stay under the quota in the first place.

Rules for callers:

- The limiter is applied inside the worker queue
  (``priority_limit_async_func_call(rate_limiter=...)``), right before the
  provider call starts. The wait holds the worker's concurrency slot and is
  not counted against the execution timeout or the stuck-task health check;
  a caller's own ``_timeout`` still covers it.
- Waiters are served first come, first served. Queue priority has already
  ordered them by the time they reach the limiter.
- A sliding 60 s window is used, as the providers do. Tokens are an estimate
  made before the call (see :func:`estimate_llm_call_tokens`), so a small
  overshoot is possible; the bindings' 429 retry still covers it.
- A single call that needs more tokens than the per-minute budget is let
  through alone, once the window holds no other tokens, instead of waiting
  forever.
- The limits are per process. Under gunicorn the server divides each limit
  by the worker count (see :func:`per_worker_limit`).

Design notes: ``docs/ProviderRateLimits.md``.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterable, Mapping
import math
import time
from typing import Any

from lightrag.utils import logger

RATE_LIMIT_WINDOW_SECONDS = 60.0
# Throttling is logged at INFO at most once per this many seconds per limiter;
# every wait is still logged at DEBUG.
_INFO_LOG_INTERVAL = 30.0


def _positive_limit(name: str, value: Any) -> int | None:
    """``value`` as a positive int, None when unset or 0 (no limit)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer or None, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0 (0 disables it), got {value}")
    return value or None


class ProviderRateLimiter:
    """Admit calls at most ``requests_per_minute`` / ``tokens_per_minute``.

    Either limit may be None (or 0) to leave it off; with both off,
    :meth:`acquire` returns at once. One limiter may be shared by several
    queues (all LLM roles share one), and must be used from one event loop.
    """

    def __init__(
        self,
        name: str,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        *,
        window: float = RATE_LIMIT_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (isinstance(window, (int, float)) and window > 0):
            raise ValueError(f"window must be a positive number, got {window!r}")
        self.name = name
        self.requests_per_minute = _positive_limit(
            "requests_per_minute", requests_per_minute
        )
        self.tokens_per_minute = _positive_limit("tokens_per_minute", tokens_per_minute)
        self.window = float(window)
        self._clock = clock
        self._log: deque[tuple[float, int]] = deque()
        self._tokens_in_window = 0
        self._waiters: deque[object] = deque()
        self._changed: asyncio.Event | None = None
        self._admitted_total = 0
        self._throttled_total = 0
        self._wait_seconds_total = 0.0
        self._oversized_total = 0
        self._last_info_log = -math.inf

    @property
    def enabled(self) -> bool:
        return self.requests_per_minute is not None or (
            self.tokens_per_minute is not None
        )

    @property
    def counts_tokens(self) -> bool:
        """Whether callers need to estimate tokens at all."""
        return self.tokens_per_minute is not None

    def _prune(self, now: float) -> None:
        while self._log and self._log[0][0] + self.window <= now:
            _, tokens = self._log.popleft()
            self._tokens_in_window -= tokens

    def _delay(self, tokens: int, now: float) -> float:
        """Seconds until a call of ``tokens`` fits the window; <= 0 means now."""
        delay = 0.0
        rpm = self.requests_per_minute
        if rpm is not None and len(self._log) >= rpm:
            # The oldest len - rpm + 1 entries must leave the window.
            delay = self._log[len(self._log) - rpm][0] + self.window - now
        tpm = self.tokens_per_minute
        if tpm is not None and tokens > 0:
            # An oversized call fits only into an empty window.
            budget = max(tpm, tokens)
            excess = self._tokens_in_window + tokens - budget
            if excess > 0:
                for stamp, used in self._log:
                    excess -= used
                    if excess <= 0:
                        delay = max(delay, stamp + self.window - now)
                        break
        return delay

    def _notify(self) -> None:
        if self._changed is not None:
            self._changed.set()
            self._changed = None

    async def acquire(self, tokens: int = 0) -> float:
        """Wait until one call of ``tokens`` fits the limits; return the wait.

        ``tokens`` is ignored without a token limit. Cancelling the wait
        gives up the place in line and admits nothing.
        """
        if not self.enabled:
            return 0.0
        tokens = max(0, int(tokens)) if self.counts_tokens else 0
        start = self._clock()
        ticket = object()
        self._waiters.append(ticket)
        waited = False
        try:
            while True:
                now = self._clock()
                self._prune(now)
                delay: float | None = None
                if self._waiters[0] is ticket:
                    delay = self._delay(tokens, now)
                    if delay <= 0:
                        wait = now - start if waited else 0.0
                        self._admit(tokens, now, wait)
                        return wait
                if self._changed is None:
                    self._changed = asyncio.Event()
                changed = self._changed
                waited = True
                try:
                    await asyncio.wait_for(changed.wait(), delay)
                except asyncio.TimeoutError:
                    pass
        except BaseException:
            if ticket in self._waiters:
                was_head = self._waiters[0] is ticket
                self._waiters.remove(ticket)
                if was_head:
                    self._notify()
                if not self._waiters:
                    # Do not keep an event bound to a loop that may be closing.
                    self._changed = None
            raise

    def _admit(self, tokens: int, now: float, waited: float) -> None:
        self._waiters.popleft()
        self._log.append((now, tokens))
        self._tokens_in_window += tokens
        self._admitted_total += 1
        tpm = self.tokens_per_minute
        if tpm is not None and tokens > tpm:
            self._oversized_total += 1
            logger.warning(
                f"{self.name} rate limit: one call estimated at {tokens} tokens "
                f"exceeds the {tpm} tokens/minute budget; sent alone"
            )
        if waited > 0:
            self._throttled_total += 1
            self._wait_seconds_total += waited
            message = (
                f"{self.name} rate limit: waited {waited:.1f}s "
                f"({self._describe_limits()}, {len(self._waiters)} still waiting)"
            )
            if now - self._last_info_log >= _INFO_LOG_INTERVAL:
                self._last_info_log = now
                logger.info(message)
            else:
                logger.debug(message)
        # The next waiter is now at the head of the line.
        self._notify()

    def _describe_limits(self) -> str:
        parts = []
        if self.requests_per_minute is not None:
            parts.append(f"{self.requests_per_minute} requests/min")
        if self.tokens_per_minute is not None:
            parts.append(f"{self.tokens_per_minute} tokens/min")
        return ", ".join(parts)

    def stats(self) -> dict[str, Any]:
        """A snapshot for status endpoints; the window counts are current."""
        self._prune(self._clock())
        return {
            "requests_per_minute": self.requests_per_minute,
            "tokens_per_minute": self.tokens_per_minute,
            "requests_in_window": len(self._log),
            "tokens_in_window": self._tokens_in_window,
            "waiting": len(self._waiters),
            "admitted_total": self._admitted_total,
            "throttled_total": self._throttled_total,
            "wait_seconds_total": round(self._wait_seconds_total, 3),
            "oversized_total": self._oversized_total,
        }


class CallRateGate:
    """Adapts a :class:`ProviderRateLimiter` to one queue's call arguments.

    ``estimate_tokens(args, kwargs)`` is called only when the limiter has a
    token limit. An estimator that raises counts the call as 0 tokens (and
    logs once) rather than failing a provider call over an estimate.
    """

    def __init__(
        self,
        limiter: ProviderRateLimiter,
        estimate_tokens: Callable[[tuple, dict], int] | None = None,
    ) -> None:
        self.limiter = limiter
        self._estimate_tokens = estimate_tokens
        self._estimate_failed = False

    async def __call__(self, args: tuple, kwargs: dict) -> float:
        tokens = 0
        if self.limiter.counts_tokens and self._estimate_tokens is not None:
            try:
                tokens = int(self._estimate_tokens(args, kwargs))
            except Exception as exc:
                if not self._estimate_failed:
                    self._estimate_failed = True
                    logger.warning(
                        f"{self.limiter.name} rate limit: token estimate failed "
                        f"({exc!r}); such calls count as 0 tokens"
                    )
        return await self.limiter.acquire(tokens)


def _count_text(count: Callable[[str], int], value: Any) -> int:
    """Tokens of a message ``content``: a string, or a list of content parts."""
    if isinstance(value, str):
        return count(value) if value else 0
    if isinstance(value, Mapping):
        return _count_text(count, value.get("text"))
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return sum(_count_text(count, part) for part in value)
    return 0


_OUTPUT_TOKEN_KWARGS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


def estimate_llm_call_tokens(
    count: Callable[[str], int],
    args: tuple,
    kwargs: Mapping[str, Any],
    defaults: Mapping[str, Any] | None = None,
) -> int:
    """Input tokens of one completion call plus its output cap, if one is set.

    Reads the prompt (first positional argument or ``prompt=``),
    ``system_prompt`` and ``history_messages``; image parts count nothing.
    The output cap (``max_tokens`` and its aliases) is taken from ``kwargs``,
    then ``defaults`` (the role's model kwargs), because providers such as
    OpenAI reserve it against the token quota when the request arrives.
    """
    prompt = args[0] if args else kwargs.get("prompt")
    total = _count_text(count, prompt)
    total += _count_text(count, kwargs.get("system_prompt"))
    for message in kwargs.get("history_messages") or ():
        if isinstance(message, Mapping):
            total += _count_text(count, message.get("content"))
    for source in (kwargs, defaults or {}):
        for key in _OUTPUT_TOKEN_KWARGS:
            value = source.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return total + value
    return total


def estimate_embedding_call_tokens(
    count: Callable[[str], int], args: tuple, kwargs: Mapping[str, Any]
) -> int:
    """Tokens of the texts one embedding call sends."""
    texts = args[0] if args else kwargs.get("texts")
    if isinstance(texts, str):
        texts = [texts]
    return sum(count(text) for text in texts or () if isinstance(text, str) and text)


def per_worker_limit(total: int | None, workers: int) -> int | None:
    """Split a server-wide per-minute limit across ``workers`` processes.

    Never rounds a configured limit down to 0 (which would mean "off").
    """
    if total is None or total <= 0:
        return None
    workers = max(1, workers)
    return max(1, total // workers)
