"""Signed webhook delivery of document status events for LightRAG Server.

Off unless ``WEBHOOK_URLS`` is set. The dispatcher registers a document status
listener (see ``lightrag/document_events.py``) that only puts the event on a
bounded in-memory queue; background workers POST it to every configured URL, so
the pipeline never waits on the network.

Rules a caller relies on:

* Delivery is best effort. A retry after a lost response can deliver the same
  event twice: a receiver de-duplicates by the ``X-LightRAG-Delivery`` header.
  Events are not
  persisted; a restart drops the queue, and a full queue drops new events with a
  warning. ``GET /documents/track_status/{track_id}`` stays the way to recover.
* Several workers deliver concurrently, so events are not ordered; use the
  event's ``updated_at``.
* Retries (exponential backoff) happen on transport errors, timeouts, ``429``
  and ``5xx``; any other response is final. Redirects are not followed.

Payload, headers and the signature scheme are documented in
docs/DocumentEvents.md.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

from lightrag._version import __version__
from lightrag.document_events import DOCUMENT_EVENT_TYPES, DocumentStatusEvent
from lightrag.utils import logger

DEFAULT_WEBHOOK_TIMEOUT = 10.0
DEFAULT_WEBHOOK_MAX_RETRIES = 3
DEFAULT_WEBHOOK_QUEUE_SIZE = 1000
WEBHOOK_WORKERS = 4
# Backoff before retry n (0-based) is min(BASE * 2**n, MAX) seconds; a numeric
# Retry-After on 429/503 replaces it, capped at MAX as well.
WEBHOOK_BACKOFF_BASE = 1.0
WEBHOOK_BACKOFF_MAX = 30.0
WEBHOOK_SHUTDOWN_TIMEOUT = 5.0

SIGNATURE_HEADER = "X-LightRAG-Signature"
TIMESTAMP_HEADER = "X-LightRAG-Timestamp"
EVENT_HEADER = "X-LightRAG-Event"
DELIVERY_HEADER = "X-LightRAG-Delivery"


def _split_csv(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = value.split(",")
    else:
        items = list(value)
    return [str(item).strip() for item in items if str(item).strip()]


def redact_url(url: str) -> str:
    """``scheme://host[:port]/path`` without credentials or query string, for logs."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return f"{parts.scheme}://{host}{parts.path}"


@dataclass(frozen=True)
class WebhookConfig:
    urls: tuple[str, ...]
    secret: str = ""
    events: frozenset[str] = frozenset(DOCUMENT_EVENT_TYPES)
    timeout: float = DEFAULT_WEBHOOK_TIMEOUT
    max_retries: int = DEFAULT_WEBHOOK_MAX_RETRIES
    queue_size: int = DEFAULT_WEBHOOK_QUEUE_SIZE

    def __post_init__(self) -> None:
        for url in self.urls:
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError(
                    f"WEBHOOK_URLS entry {redact_url(url)!r} is not an "
                    "http(s) URL with a host"
                )
        unknown = sorted(set(self.events) - set(DOCUMENT_EVENT_TYPES))
        if unknown:
            raise ValueError(
                f"WEBHOOK_EVENTS has unknown event(s) {unknown}; supported: "
                f"{', '.join(DOCUMENT_EVENT_TYPES)}"
            )
        if not self.events:
            raise ValueError("WEBHOOK_EVENTS must name at least one event")
        if self.timeout <= 0:
            raise ValueError("WEBHOOK_TIMEOUT must be greater than 0")
        if self.max_retries < 0:
            raise ValueError("WEBHOOK_MAX_RETRIES must be 0 or greater")
        if self.queue_size < 1:
            raise ValueError("WEBHOOK_QUEUE_SIZE must be at least 1")

    @classmethod
    def from_args(cls, args: Any) -> "WebhookConfig | None":
        """Build the config from parsed server args; ``None`` when no URL is set."""
        urls = tuple(_split_csv(getattr(args, "webhook_urls", None)))
        if not urls:
            return None
        events = _split_csv(getattr(args, "webhook_events", None))
        return cls(
            urls=urls,
            secret=getattr(args, "webhook_secret", "") or "",
            events=frozenset(events) if events else frozenset(DOCUMENT_EVENT_TYPES),
            timeout=float(getattr(args, "webhook_timeout", DEFAULT_WEBHOOK_TIMEOUT)),
            max_retries=int(
                getattr(args, "webhook_max_retries", DEFAULT_WEBHOOK_MAX_RETRIES)
            ),
            queue_size=int(
                getattr(args, "webhook_queue_size", DEFAULT_WEBHOOK_QUEUE_SIZE)
            ),
        )


def sign_payload(secret: str, timestamp: str, body: bytes) -> str:
    """Return the ``X-LightRAG-Signature`` value: ``sha256=<hex>``.

    The HMAC-SHA256 key is ``secret`` and the message is
    ``f"{timestamp}.".encode() + body``, so a receiver that also checks the
    timestamp's age can reject replayed requests.
    """
    digest = hmac.new(
        secret.encode("utf-8"), f"{timestamp}.".encode("utf-8") + body, hashlib.sha256
    ).hexdigest()
    return f"sha256={digest}"


def build_payload(
    event: DocumentStatusEvent, delivery_id: str, created_at: str
) -> dict[str, Any]:
    data = event.to_dict()
    workspace = data.pop("workspace", "")
    return {
        "id": delivery_id,
        "type": event.type,
        "created_at": created_at,
        "workspace": workspace,
        "data": data,
    }


@dataclass(frozen=True)
class _Delivery:
    url: str
    event_type: str
    delivery_id: str
    body: bytes


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class WebhookDispatcher:
    """Queue document status events and POST them to the configured URLs."""

    def __init__(
        self,
        config: WebhookConfig,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        workers: int = WEBHOOK_WORKERS,
    ) -> None:
        self.config = config
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep
        self._workers_count = max(1, workers)
        self._queue: asyncio.Queue[_Delivery] = asyncio.Queue(config.queue_size)
        self._workers: list[asyncio.Task] = []
        self._accepting = False
        self.delivered = 0
        self.failed = 0
        self.dropped = 0

    async def start(self) -> None:
        if self._workers:
            return
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.config.timeout, follow_redirects=False
            )
        self._accepting = True
        self._workers = [
            asyncio.create_task(self._worker(), name=f"lightrag-webhook-{i}")
            for i in range(self._workers_count)
        ]
        logger.info(
            f"Webhooks enabled: {len(self.config.urls)} endpoint(s), events "
            f"{', '.join(sorted(self.config.events))}, "
            f"signed={'yes' if self.config.secret else 'no'}"
        )

    def enqueue(self, event: DocumentStatusEvent) -> None:
        """Document status listener: queue one delivery per URL, never block."""
        if not self._accepting or event.type not in self.config.events:
            return
        delivery_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        body = json.dumps(
            build_payload(event, delivery_id, created_at),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        for url in self.config.urls:
            try:
                self._queue.put_nowait(_Delivery(url, event.type, delivery_id, body))
            except asyncio.QueueFull:
                self.dropped += 1
                logger.warning(
                    f"Webhook queue full ({self.config.queue_size}); dropped "
                    f"{event.type} for {event.doc_id} to {redact_url(url)}"
                )

    async def aclose(self, timeout: float = WEBHOOK_SHUTDOWN_TIMEOUT) -> None:
        """Stop accepting events, drain the queue for up to ``timeout`` seconds."""
        self._accepting = False
        if self._workers:
            try:
                await asyncio.wait_for(self._queue.join(), timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    f"Webhook shutdown: dropped {self._queue.qsize()} pending "
                    f"deliveries after {timeout:g}s"
                )
            for task in self._workers:
                task.cancel()
            await asyncio.gather(*self._workers, return_exceptions=True)
            self._workers = []
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _worker(self) -> None:
        while True:
            delivery = await self._queue.get()
            try:
                if await self._deliver(delivery):
                    self.delivered += 1
                else:
                    self.failed += 1
            except Exception as exc:  # keep the worker alive whatever happens
                self.failed += 1
                logger.warning(
                    f"Webhook delivery {delivery.delivery_id} to "
                    f"{redact_url(delivery.url)} crashed: {exc}"
                )
            finally:
                self._queue.task_done()

    def _headers(self, delivery: _Delivery) -> dict[str, str]:
        timestamp = str(int(time.time()))
        headers = {
            "Content-Type": "application/json",
            "User-Agent": f"LightRAG-Webhook/{__version__}",
            EVENT_HEADER: delivery.event_type,
            DELIVERY_HEADER: delivery.delivery_id,
            TIMESTAMP_HEADER: timestamp,
        }
        if self.config.secret:
            headers[SIGNATURE_HEADER] = sign_payload(
                self.config.secret, timestamp, delivery.body
            )
        return headers

    def _backoff(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None and response.status_code in (429, 503):
            retry_after = _retry_after_seconds(response)
            if retry_after is not None:
                return min(retry_after, WEBHOOK_BACKOFF_MAX)
        return min(WEBHOOK_BACKOFF_BASE * (2**attempt), WEBHOOK_BACKOFF_MAX)

    async def _deliver(self, delivery: _Delivery) -> bool:
        """POST one delivery with retries; return True on a 2xx response."""
        assert self._client is not None
        target = redact_url(delivery.url)
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            response: httpx.Response | None = None
            try:
                # Headers are rebuilt per attempt so the signed timestamp is fresh.
                response = await self._client.post(
                    delivery.url,
                    content=delivery.body,
                    headers=self._headers(delivery),
                    timeout=self.config.timeout,
                )
            except httpx.TransportError as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if 200 <= status < 300:
                    return True
                if status != 429 and status < 500:
                    logger.warning(
                        f"Webhook {delivery.event_type} {delivery.delivery_id} "
                        f"to {target} rejected with HTTP {status}; not retried"
                    )
                    return False
                reason = f"HTTP {status}"
            if attempt + 1 < attempts:
                delay = self._backoff(attempt, response)
                logger.debug(
                    f"Webhook {delivery.delivery_id} to {target} failed ({reason}); "
                    f"retry {attempt + 1}/{self.config.max_retries} in {delay:g}s"
                )
                await self._sleep(delay)
            else:
                logger.warning(
                    f"Webhook {delivery.event_type} {delivery.delivery_id} to "
                    f"{target} failed after {attempts} attempt(s): {reason}"
                )
        return False
