"""The document status listener queues: isolation, drop policy, timeout, drain.

These exercise ``DocumentStatusEventRegistry`` directly; the pipeline-level
behaviour is covered in ``test_document_status_events.py``. The contract under
test is the one ``docs/DocumentEvents.md`` promises: the producer never blocks,
a full queue drops the OLDEST event, a slow call is cancelled at its timeout,
and ``aclose`` drains for a bounded time.
"""

import asyncio

import pytest

from lightrag.document_events import (
    DocumentStatusEvent,
    DocumentStatusEventRegistry,
)

pytestmark = pytest.mark.offline


def _event(doc_id: str) -> DocumentStatusEvent:
    return DocumentStatusEvent(
        doc_id=doc_id,
        status="processed",
        workspace="ws",
        updated_at="2026-12-15T10:00:00+00:00",
    )


async def _wait_for(predicate, iterations: int = 20000) -> None:
    for _ in range(iterations):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not met")


async def test_full_queue_drops_the_oldest_and_never_blocks_the_producer():
    release = asyncio.Event()
    seen: list[str] = []

    async def listener(event):
        await release.wait()
        seen.append(event.doc_id)

    registry = DocumentStatusEventRegistry()
    registry.add(listener, timeout=30.0, queue_size=1)

    registry.emit([_event("doc-1")])
    await _wait_for(lambda: registry.stats()[0]["queued"] == 0)  # worker took doc-1

    registry.emit([_event("doc-2")])  # fills the single slot
    registry.emit([_event("doc-3")])  # full: doc-2 (oldest) is dropped

    assert registry.stats()[0]["dropped"] == 1
    release.set()
    await registry.aclose(timeout=2.0)

    # The newest event survived; the oldest queued one was the casualty.
    assert seen == ["doc-1", "doc-3"]


async def test_drop_warnings_are_aggregated(lightrag_log_records):
    release = asyncio.Event()

    async def listener(event):
        await release.wait()

    registry = DocumentStatusEventRegistry()
    registry.add(listener, timeout=30.0, queue_size=1)

    registry.emit([_event("first")])
    await _wait_for(lambda: registry.stats()[0]["queued"] == 0)
    for index in range(11):
        registry.emit([_event(f"drop-{index}")])

    warnings = [
        record
        for record in lightrag_log_records
        if "queue is full" in record.getMessage()
    ]
    # Eleven events for a one-slot queue: the first fills it, the other ten
    # each drop the oldest. Ten drops, one aggregated warning.
    assert registry.stats()[0]["dropped"] == 10
    assert len(warnings) == 1

    release.set()
    await registry.aclose(timeout=2.0)


async def test_a_slow_call_is_cancelled_at_its_timeout():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def listener(event):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    registry = DocumentStatusEventRegistry()
    registry.add(listener, timeout=0.05, queue_size=4)
    registry.emit([_event("doc-1")])
    await asyncio.wait_for(started.wait(), timeout=5)

    # The timeout is real time: poll with a real (small) sleep so a fast event
    # loop cannot spin through the bound before it expires.
    for _ in range(100):
        if registry.stats()[0]["failed"] == 1:
            break
        await asyncio.sleep(0.01)
    assert registry.stats()[0]["failed"] == 1
    assert cancelled.is_set()
    assert registry.stats()[0]["delivered"] == 0

    await registry.aclose(timeout=1.0)


async def test_aclose_drains_queued_events():
    seen: list[str] = []

    async def listener(event):
        seen.append(event.doc_id)

    registry = DocumentStatusEventRegistry()
    registry.add(listener, timeout=5.0, queue_size=10)
    registry.emit([_event("doc-1"), _event("doc-2"), _event("doc-3")])

    await registry.aclose(timeout=2.0)

    assert seen == ["doc-1", "doc-2", "doc-3"]


async def test_aclose_bounds_a_hung_listener():
    async def listener(event):
        await asyncio.Event().wait()

    registry = DocumentStatusEventRegistry()
    registry.add(listener, timeout=30.0, queue_size=10)
    registry.emit([_event("doc-1"), _event("doc-2")])

    # Must return even though the listener never will: the drain is bounded and
    # the worker is cancelled afterwards.
    await asyncio.wait_for(registry.aclose(timeout=0.05), timeout=2.0)


async def test_remove_cancels_a_listener_and_its_worker():
    seen: list[str] = []

    async def listener(event):
        seen.append(event.doc_id)

    registry = DocumentStatusEventRegistry()
    registry.add(listener, timeout=5.0, queue_size=10)
    registry.remove(listener)
    registry.emit([_event("doc-1")])
    for _ in range(50):
        await asyncio.sleep(0)

    assert seen == []
    assert registry.stats() == []
