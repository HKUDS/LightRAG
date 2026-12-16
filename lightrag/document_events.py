"""Document status events: notify listeners when a document reaches a final status.

The ingestion pipeline calls :func:`dispatch_document_status_events` after a
``processed`` or ``failed`` status is written to ``doc_status``. Listeners are
registered with ``LightRAG.add_document_status_listener``.

Rules for a listener:

* It may be a plain function or a coroutine function; it receives one
  :class:`DocumentStatusEvent`.
* It runs inside the pipeline worker, so it must return quickly. Hand slow work
  (network calls) to a queue, as the server's webhook dispatcher does.
* An exception it raises is logged and swallowed: a listener can never fail,
  retry or delay a document beyond its own run time.
* Events are best-effort notifications. They are not persisted and not
  replayed after a restart; ``doc_status`` stays the source of truth.

See docs/DocumentEvents.md for the event fields and the server webhooks.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from lightrag.utils import logger

DOCUMENT_PROCESSED = "document.processed"
DOCUMENT_FAILED = "document.failed"
DOCUMENT_EVENT_TYPES: tuple[str, ...] = (DOCUMENT_PROCESSED, DOCUMENT_FAILED)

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


DocumentStatusListener = Callable[[DocumentStatusEvent], Awaitable[None] | None]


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


async def dispatch_document_status_events(
    listeners: Iterable[DocumentStatusListener],
    events: Iterable[DocumentStatusEvent],
) -> None:
    """Call every listener for every event, in order; never raises."""
    listeners = tuple(listeners)
    if not listeners:
        return
    for event in events:
        for listener in listeners:
            try:
                result = listener(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:  # a listener must never fail a document
                logger.warning(
                    f"Document status listener {listener!r} failed for "
                    f"{event.type} {event.doc_id}: {exc}"
                )
