"""Opt-in per-stage latency recording for a single query.

A recorder lives in a :class:`contextvars.ContextVar` for the duration of one
``aquery_data`` / ``aquery_llm`` call when ``QueryParam.include_timings`` is
set.  ``timed_stage`` is a no-op when no recorder is active, so the default
path costs one ContextVar lookup per stage.  Context variables follow work into
the tasks spawned by ``asyncio.gather`` / ``asyncio.create_task``, so stages
timed around concurrent retrieval are still attributed to the same query.

Stages are exclusive: a nested stage (``rerank`` inside ``context_build``) has
its elapsed time subtracted from its parent, keeping
``sum(stages_ms) + unattributed_ms == total_ms``.
"""

from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from typing import Any, Iterator


_QUERY_TIMINGS: contextvars.ContextVar["QueryTimings | None"] = (
    contextvars.ContextVar("lightrag_query_timings", default=None)
)
_TIMING_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "lightrag_query_timing_stack", default=()
)


class QueryTimings:
    """Mutable recorder shared by one query, finalized by :meth:`snapshot`."""

    def __init__(self) -> None:
        self._start_ns = time.perf_counter_ns()
        self._inclusive_ns: dict[str, int] = {}
        self._children_ns: dict[str, int] = {}
        self._order: list[str] = []
        self._cache_hits: list[str] = []

    def record_stage(self, stage: str, elapsed_ns: int, parent: str | None) -> None:
        if stage not in self._inclusive_ns:
            self._order.append(stage)
        self._inclusive_ns[stage] = self._inclusive_ns.get(stage, 0) + elapsed_ns
        if parent is not None:
            self._children_ns[parent] = self._children_ns.get(parent, 0) + elapsed_ns

    def record_cache_hit(self, step: str) -> None:
        if step not in self._cache_hits:
            self._cache_hits.append(step)

    def snapshot(self) -> dict[str, Any]:
        total_elapsed_ns = time.perf_counter_ns() - self._start_ns

        exclusive_ns: dict[str, int] = {}
        for stage in self._order:
            inclusive = self._inclusive_ns.get(stage, 0)
            children = self._children_ns.get(stage, 0)
            exclusive_ns[stage] = max(0, inclusive - children)

        stages_ms = {
            stage: round(exclusive_ns[stage] / 1_000_000, 3)
            for stage in self._order
        }
        attributed_ns = sum(exclusive_ns.values())
        unattributed_ms = round(
            max(0, total_elapsed_ns - attributed_ns) / 1_000_000, 3
        )
        total_ms = round(sum(stages_ms.values()) + unattributed_ms, 3)
        return {
            "total_ms": total_ms,
            "stages_ms": stages_ms,
            "unattributed_ms": unattributed_ms,
            "cache_hits": list(self._cache_hits),
        }


@contextmanager
def capture_query_timings(enabled: bool) -> Iterator[QueryTimings | None]:
    """Open a query timing recorder when ``enabled``; otherwise yield ``None``."""
    if not enabled:
        yield None
        return
    recorder = QueryTimings()
    token = _QUERY_TIMINGS.set(recorder)
    stack_token = _TIMING_STACK.set(())
    try:
        yield recorder
    finally:
        _TIMING_STACK.reset(stack_token)
        _QUERY_TIMINGS.reset(token)


@contextmanager
def timed_stage(stage: str) -> Iterator[None]:
    """Time ``stage`` for the active query recorder; no-op when timing is off."""
    recorder = _QUERY_TIMINGS.get()
    if recorder is None:
        yield
        return

    stack = _TIMING_STACK.get()
    parent = stack[-1] if stack else None
    start_ns = time.perf_counter_ns()
    token = _TIMING_STACK.set(stack + (stage,))
    try:
        yield
    finally:
        elapsed_ns = time.perf_counter_ns() - start_ns
        _TIMING_STACK.reset(token)
        recorder.record_stage(stage, elapsed_ns, parent)


def record_cache_hit(step: str) -> None:
    """Record that ``step`` was served from the LLM cache."""
    recorder = _QUERY_TIMINGS.get()
    if recorder is not None:
        recorder.record_cache_hit(step)
