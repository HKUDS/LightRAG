"""Document status events: notify listeners when a document reaches a final status.

The ingestion pipeline calls :meth:`_PipelineMixin._notify_document_status` right
after a ``processed`` or ``failed`` status is written to ``doc_status``.
Listeners are registered with ``LightRAG.add_document_status_listener``.

Rules a listener (and the code that registers one) can rely on:

* A listener must be an async callable. A synchronous one is refused at
  registration: it cannot be cancelled when its timeout fires, whether it runs
  on the event loop or in an executor thread. Wrap synchronous work with
  ``asyncio.to_thread`` inside an async listener.
* A listener never runs inside the pipeline. Each listener owns one bounded
  queue and one worker task, and the pipeline only does a ``put_nowait`` per
  event. A slow listener fills only its own queue; a listener that never
  returns stops neither the pipeline nor another listener.
* Each listener call is bounded by ``timeout`` seconds. A call that runs longer
  is cancelled and logged; the pipeline never waits for it.
* A full queue drops the OLDEST queued event, so the events a receiver keeps are
  the freshest. Drops are counted and logged at most once per
  ``_DROP_LOG_INTERVAL`` seconds rather than once per event.
* Exceptions are logged and swallowed: a listener can never fail, retry or delay
  a document.

Events are best-effort notifications. They are not persisted and not replayed
after a restart; ``doc_status`` stays the source of truth. See
``docs/DocumentEvents.md`` for the event fields and the server webhooks.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from lightrag.utils import logger

DOCUMENT_PROCESSED = "document.processed"
DOCUMENT_FAILED = "document.failed"
DOCUMENT_EVENT_TYPES: tuple[str, ...] = (DOCUMENT_PROCESSED, DOCUMENT_FAILED)

# Defaults for ``LightRAG.add_document_status_listener``. They match the
# server webhook defaults (WEBHOOK_TIMEOUT / WEBHOOK_QUEUE_SIZE), and a webhook
# listener overrides the timeout to cover its whole retry schedule.
DEFAULT_LISTENER_TIMEOUT = 10.0
DEFAULT_LISTENER_QUEUE_SIZE = 1000
# How long ``finalize_storages`` will drain a listener queue before cancelling
# its worker.
LISTENER_SHUTDOWN_TIMEOUT = 5.0
# Aggregated drop warnings: at most one log line per interval per listener.
_DROP_LOG_INTERVAL = 60.0

_EVENT_TYPE_BY_STATUS = {
    "processed": DOCUMENT_PROCESSED,
    "failed": DOCUMENT_FAILED,
}


@dataclass(frozen=True)
class DocumentStatusEvent:
    """A document reached a final status (``processed`` or ``failed``)."""

    doc_id: str
    status: str
    workspace: str
    track_id: str | None = None
    file_path: str | None = None
    chunks_count: int | None = None
    content_length: int | None = None
    error_msg: str | None = None
    updated_at: str | None = None

    @property
    def type(self) -> str:
        """Event type name, ``document.processed`` or ``document.failed``."""
        return _EVENT_TYPE_BY_STATUS[self.status]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DocumentStatusListener = Callable[[DocumentStatusEvent], Awaitable[None]]


def _status_value(status: Any) -> str:
    return str(getattr(status, "value", status) or "").lower()


def _optional_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def events_from_status_records(
    records: Mapping[str, Mapping[str, Any]], workspace: str
) -> list[DocumentStatusEvent]:
    """Build events for the records of a ``doc_status`` upsert that are final.

    Records in any non-final status (pending, parsing, processing, ...) are
    skipped, so callers may pass a whole upsert payload.
    """
    events: list[DocumentStatusEvent] = []
    for doc_id, record in records.items():
        status = _status_value(record.get("status"))
        if status not in _EVENT_TYPE_BY_STATUS:
            continue
        events.append(
            DocumentStatusEvent(
                doc_id=doc_id,
                status=status,
                workspace=workspace or "",
                track_id=record.get("track_id") or None,
                file_path=record.get("file_path") or None,
                chunks_count=_optional_int(record.get("chunks_count")),
                content_length=_optional_int(record.get("content_length")),
                error_msg=record.get("error_msg") or None,
                updated_at=record.get("updated_at") or None,
            )
        )
    return events


def _is_async_callable(listener: Any) -> bool:
    """True when calling ``listener`` returns an awaitable, best-effort.

    Covers coroutine functions, bound async methods (``__call__``) and
    ``functools.partial`` of either.
    """
    if inspect.iscoroutinefunction(listener):
        return True
    call = getattr(listener, "__call__", None)
    return inspect.iscoroutinefunction(call)


class _ListenerChannel:
    """One listener, its bounded queue and its worker task.

    The queue and the worker are created lazily on the first event, inside the
    running loop, because a listener may be registered before any loop exists
    (or driven later by a different loop through the synchronous wrappers).
    """

    def __init__(
        self, listener: DocumentStatusListener, *, timeout: float, queue_size: int
    ) -> None:
        self.listener = listener
        self.timeout = timeout
        self.queue_size = queue_size
        self._queue: asyncio.Queue[DocumentStatusEvent] | None = None
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.delivered = 0
        self.failed = 0
        self.dropped = 0
        self._drops_since_log = 0
        self._last_drop_log = 0.0

    def _ensure_started(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is loop and self._task is not None and not self._task.done():
            return
        if self._loop is not None and self._loop is not loop:
            logger.debug(
                "Document status listener %r: rebuilding its queue for a new "
                "event loop",
                self.listener,
            )
            self._cancel_now()
        self._loop = loop
        self._queue = asyncio.Queue(self.queue_size)
        self._drops_since_log = 0
        self._task = loop.create_task(
            self._run(), name=f"lightrag-doc-event-{id(self.listener):x}"
        )

    def _cancel_now(self) -> None:
        """Cancel the worker without awaiting it (used for a loop change)."""
        task = self._task
        self._task = None
        self._queue = None
        if task is not None and not task.done():
            try:
                task.cancel()
            except Exception:  # noqa: BLE001 - a closed loop can refuse
                pass

    def offer(self, event: DocumentStatusEvent) -> None:
        """Queue one event; never blocks, drops the oldest when full."""
        self._ensure_started()
        queue = self._queue
        assert queue is not None
        try:
            queue.put_nowait(event)
            return
        except asyncio.QueueFull:
            pass
        # Full: discard the oldest queued event so the freshest statuses survive.
        dropped = 0
        try:
            queue.get_nowait()
            queue.task_done()
            dropped += 1
        except asyncio.QueueEmpty:  # pragma: no cover - not full then
            pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:  # pragma: no cover - single producer per queue
            dropped += 1
        self._record_drop(dropped)

    def _record_drop(self, count: int) -> None:
        if count <= 0:
            return
        self.dropped += count
        self._drops_since_log += count
        now = time.monotonic()
        if now - self._last_drop_log >= _DROP_LOG_INTERVAL:
            logger.warning(
                "Document status listener %r queue is full (%d); dropped %d "
                "event(s) since the last report (total dropped: %d). Events are "
                "best-effort; doc_status remains the source of truth and "
                "GET /documents/track_status recovers the final state.",
                self.listener,
                self.queue_size,
                self._drops_since_log,
                self.dropped,
            )
            self._drops_since_log = 0
            self._last_drop_log = now

    async def _run(self) -> None:
        queue = self._queue
        assert queue is not None
        while True:
            event = await queue.get()
            try:
                await asyncio.wait_for(self.listener(event), timeout=self.timeout)
                self.delivered += 1
            except asyncio.TimeoutError:
                self.failed += 1
                logger.warning(
                    "Document status listener %r timed out after %.1fs on %s %s; "
                    "the call was cancelled and the event is dropped.",
                    self.listener,
                    self.timeout,
                    event.type,
                    event.doc_id,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # a listener must never fail a document
                self.failed += 1
                logger.warning(
                    "Document status listener %r failed for %s %s: %s",
                    self.listener,
                    event.type,
                    event.doc_id,
                    exc,
                )
            finally:
                queue.task_done()

    def snapshot(self) -> dict[str, Any]:
        queue = self._queue
        return {
            "listener": self.listener,
            "queued": queue.qsize() if queue is not None else 0,
            "delivered": self.delivered,
            "failed": self.failed,
            "dropped": self.dropped,
        }

    async def aclose(self, timeout: float = LISTENER_SHUTDOWN_TIMEOUT) -> None:
        """Drain the queue for up to ``timeout`` seconds, then cancel the worker."""
        task = self._task
        queue = self._queue
        self._task = None
        self._queue = None
        if task is None or task.done():
            return
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - called outside a loop
            current = None
        if current is None or task.get_loop() is not current:
            # The worker belongs to another (possibly closed) loop: abandon it.
            try:
                task.cancel()
            except Exception:  # noqa: BLE001
                pass
            return
        if queue is not None:
            try:
                await asyncio.wait_for(queue.join(), timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    "Document status listener %r shutdown: dropped %d pending "
                    "event(s) after %.0fs",
                    self.listener,
                    queue.qsize(),
                    timeout,
                )
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class DocumentStatusEventRegistry:
    """The set of document status listeners registered on one ``LightRAG``."""

    def __init__(self) -> None:
        self._channels: list[_ListenerChannel] = []

    def add(
        self,
        listener: DocumentStatusListener,
        *,
        timeout: float = DEFAULT_LISTENER_TIMEOUT,
        queue_size: int = DEFAULT_LISTENER_QUEUE_SIZE,
    ) -> None:
        if not _is_async_callable(listener):
            raise TypeError(
                "A document status listener must be an async callable (a "
                "coroutine function or an object with an async __call__). Wrap "
                "blocking work in asyncio.to_thread: a synchronous listener "
                "cannot be cancelled when its timeout fires."
            )
        if timeout <= 0:
            raise ValueError("listener timeout must be greater than 0")
        if queue_size < 1:
            raise ValueError("listener queue_size must be at least 1")
        for channel in self._channels:
            if channel.listener is listener or channel.listener == listener:
                return  # registering the same listener twice is a no-op
        self._channels.append(
            _ListenerChannel(
                listener, timeout=float(timeout), queue_size=int(queue_size)
            )
        )

    def remove(self, listener: DocumentStatusListener) -> None:
        kept: list[_ListenerChannel] = []
        removed = False
        for channel in self._channels:
            if not removed and (
                channel.listener is listener or channel.listener == listener
            ):
                channel._cancel_now()
                removed = True
                continue
            kept.append(channel)
        self._channels = kept

    def emit(self, events: Iterable[DocumentStatusEvent]) -> None:
        """Offer every event to every listener; never awaits, never blocks."""
        if not self._channels:
            return
        materialized = list(events)
        if not materialized:
            return
        for channel in self._channels:
            for event in materialized:
                channel.offer(event)

    def stats(self) -> list[dict[str, Any]]:
        return [channel.snapshot() for channel in self._channels]

    async def aclose(self, timeout: float = LISTENER_SHUTDOWN_TIMEOUT) -> None:
        channels = self._channels
        self._channels = []
        if not channels:
            return
        await asyncio.gather(
            *(channel.aclose(timeout) for channel in channels),
            return_exceptions=True,
        )
