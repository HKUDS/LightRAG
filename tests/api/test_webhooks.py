"""Webhook delivery: payload and signature, retry policy, per-URL isolation, config.

The dispatcher no longer owns a queue: it registers one async listener per URL
on the core document-event machinery, which gives each URL its own queue and
worker. These tests drive a listener directly for the protocol, and use the
registry for the isolation guarantee.
"""

import asyncio
import hashlib
import hmac
import json
from types import SimpleNamespace

import httpx
import pytest

from lightrag.api.webhooks import (
    DELIVERY_HEADER,
    EVENT_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    WebhookConfig,
    WebhookDispatcher,
    redact_url,
)
from lightrag.document_events import DocumentStatusEvent, DocumentStatusEventRegistry

pytestmark = pytest.mark.offline

URL_A = "https://hooks.example.com/lightrag?token=s3cret"
URL_B = "http://10.0.0.5:8080/in"


def _event(status: str = "processed", doc_id: str = "doc-1") -> DocumentStatusEvent:
    return DocumentStatusEvent(
        doc_id=doc_id,
        status=status,
        workspace="team-a",
        track_id="upload_1",
        file_path="report.pdf",
        chunks_count=12 if status == "processed" else 0,
        error_msg=None if status == "processed" else "parse error",
        updated_at="2026-12-15T10:00:00+00:00",
    )


def _dispatcher(handler, *, sleeps=None, **config) -> WebhookDispatcher:
    config.setdefault("urls", (URL_A,))
    sleeps = [] if sleeps is None else sleeps

    async def fake_sleep(delay):
        sleeps.append(delay)

    return WebhookDispatcher(
        WebhookConfig(**config),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        sleep=fake_sleep,
    )


async def test_signed_delivery_payload_and_headers():
    requests: list[httpx.Request] = []

    def handler(request):
        requests.append(request)
        return httpx.Response(204)

    dispatcher = _dispatcher(handler, secret="topsecret")
    await dispatcher.start()
    listener = dispatcher.listeners[0]
    await listener(_event("processed"))
    await listener(_event("failed", doc_id="doc-2"))
    await dispatcher.aclose()

    assert len(requests) == 2
    assert (listener.delivered, listener.failed) == (2, 0)
    first = requests[0]
    body = json.loads(first.content)
    assert body["id"] == first.headers[DELIVERY_HEADER]
    assert (body["type"], body["workspace"]) == ("document.processed", "team-a")
    assert body["data"] == {
        "doc_id": "doc-1",
        "status": "processed",
        "track_id": "upload_1",
        "file_path": "report.pdf",
        "chunks_count": 12,
        "content_length": None,
        "error_msg": None,
        "updated_at": "2026-12-15T10:00:00+00:00",
    }
    assert first.headers[EVENT_HEADER] == "document.processed"
    assert first.headers["content-type"] == "application/json"
    # A receiver recomputes the signature from the raw body and the timestamp.
    expected = hmac.new(
        b"topsecret",
        first.headers[TIMESTAMP_HEADER].encode() + b"." + first.content,
        hashlib.sha256,
    ).hexdigest()
    assert first.headers[SIGNATURE_HEADER] == f"sha256={expected}"


async def test_events_filter_skips_unsubscribed_types():
    requests: list[httpx.Request] = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200)

    dispatcher = _dispatcher(handler, events=frozenset({"document.processed"}))
    await dispatcher.start()
    listener = dispatcher.listeners[0]
    await listener(_event("failed", doc_id="doc-2"))  # not subscribed
    await listener(_event("processed"))
    await dispatcher.aclose()

    assert len(requests) == 1
    assert (listener.delivered, listener.failed) == (1, 0)


async def test_unsigned_without_secret():
    requests: list[httpx.Request] = []
    dispatcher = _dispatcher(lambda r: requests.append(r) or httpx.Response(200))
    await dispatcher.start()
    await dispatcher.listeners[0](_event())
    await dispatcher.aclose()
    assert len(requests) == 1
    assert SIGNATURE_HEADER not in requests[0].headers


@pytest.mark.parametrize(
    "responses, max_retries, delivered, calls, sleeps",
    [
        # 503 honours Retry-After, a transport error backs off exponentially.
        ([(503, {"Retry-After": "7"}), "connect", (200, {})], 3, True, 3, [7.0, 2.0]),
        ([(400, {})], 3, False, 1, []),  # other 4xx: final, not retried
        ([(429, {})] * 4, 3, False, 4, [1.0, 2.0, 4.0]),
        ([(500, {})], 0, False, 1, []),
    ],
)
async def test_retry_policy(responses, max_retries, delivered, calls, sleeps):
    remaining = list(responses)
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        outcome = remaining.pop(0)
        if outcome == "connect":
            raise httpx.ConnectError("refused", request=request)
        status, headers = outcome
        return httpx.Response(status, headers=headers)

    recorded: list[float] = []
    dispatcher = _dispatcher(handler, sleeps=recorded, max_retries=max_retries)
    await dispatcher.start()
    listener = dispatcher.listeners[0]
    await listener(_event())
    await dispatcher.aclose()

    assert len(seen) == calls
    assert recorded == sleeps
    assert (listener.delivered, listener.failed) == (
        int(delivered),
        int(not delivered),
    )
    # One delivery attempt-set reuses the same X-LightRAG-Delivery on retries.
    assert len({r.headers[DELIVERY_HEADER] for r in seen}) == 1


async def test_a_dead_url_does_not_delay_or_drop_a_healthy_urls_deliveries():
    async def handler(request):
        if str(request.url).startswith(URL_B):
            return httpx.Response(200)
        raise httpx.ConnectError("refused", request=request)

    dispatcher = _dispatcher(
        handler,
        urls=(URL_A, URL_B),
        max_retries=0,  # one failure per event keeps the dead side cheap
        queue_size=50,
    )
    await dispatcher.start()
    healthy = dispatcher.listeners[1]
    dead = dispatcher.listeners[0]
    assert str(healthy.url) == URL_B

    registry = DocumentStatusEventRegistry()
    for listener in dispatcher.listeners:
        registry.add(
            listener,
            timeout=dispatcher.listener_timeout,
            queue_size=dispatcher.queue_size,
        )

    total = 20
    registry.emit([_event(doc_id=f"doc-{i}") for i in range(total)])

    for _ in range(20000):
        if healthy.delivered == total:
            break
        await asyncio.sleep(0)
    else:
        raise AssertionError("healthy URL did not receive every event")

    assert healthy.delivered == total
    by_listener = registry.stats()
    assert all(snapshot["dropped"] == 0 for snapshot in by_listener)
    assert dead.failed == total
    assert dead.delivered == 0

    await registry.aclose(timeout=1.0)
    await dispatcher.aclose()


class _RecordingRag:
    def __init__(self) -> None:
        self.added: list[tuple[object, float, int]] = []
        self.removed: list[object] = []

    def add_document_status_listener(self, listener, *, timeout, queue_size):
        self.added.append((listener, timeout, queue_size))

    def remove_document_status_listener(self, listener):
        self.removed.append(listener)


async def test_lifespan_registers_one_listener_per_url_with_the_retry_budget(
    prepare_startup,
):
    # Importing the server module needs the fixture's environment/argv in place.
    prepared = prepare_startup({"WEBHOOK_URLS": URL_A})
    register_webhook_listeners = prepared.server.register_webhook_listeners
    unregister_webhook_listeners = prepared.server.unregister_webhook_listeners

    async def handler(request):
        return httpx.Response(200)

    config = WebhookConfig(
        urls=(URL_A, URL_B), timeout=2.0, max_retries=3, queue_size=7
    )
    dispatcher = WebhookDispatcher(
        config, client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await dispatcher.start()
    rag = _RecordingRag()

    register_webhook_listeners(rag, dispatcher)
    assert len(rag.added) == 2
    for listener, timeout, queue_size in rag.added:
        assert listener in dispatcher.listeners
        # The timeout covers the whole retry schedule, not one HTTP attempt.
        assert timeout == config.listener_timeout() == 2.0 * 4 + 3 * 30.0
        assert queue_size == 7

    unregister_webhook_listeners(rag, dispatcher)
    assert rag.removed == dispatcher.listeners
    await dispatcher.aclose()


def test_config_from_args():
    assert WebhookConfig.from_args(SimpleNamespace(webhook_urls="")) is None
    config = WebhookConfig.from_args(
        SimpleNamespace(
            webhook_urls=f" {URL_A} , {URL_B} ",
            webhook_secret="k",
            webhook_events="document.failed",
            webhook_timeout=2.5,
            webhook_max_retries=0,
            webhook_queue_size=5,
        )
    )
    assert config == WebhookConfig(
        urls=(URL_A, URL_B),
        secret="k",
        events=frozenset({"document.failed"}),
        timeout=2.5,
        max_retries=0,
        queue_size=5,
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"urls": ("ftp://example.com/x",)}, "http"),
        ({"urls": ("https:///path",)}, "http"),
        ({"events": frozenset({"document.deleted"})}, "unknown event"),
        ({"events": frozenset()}, "at least one"),
        ({"timeout": 0}, "WEBHOOK_TIMEOUT"),
        ({"max_retries": -1}, "WEBHOOK_MAX_RETRIES"),
        ({"queue_size": 0}, "WEBHOOK_QUEUE_SIZE"),
    ],
)
def test_config_rejects_invalid_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        WebhookConfig(**{"urls": (URL_A,), **overrides})


def test_logged_urls_hide_credentials_and_query():
    assert redact_url("https://user:pw@hooks.example.com:8443/in?token=x") == (
        "https://hooks.example.com:8443/in"
    )


@pytest.mark.parametrize(
    "env, error",
    [
        ({"WEBHOOK_URLS": "ftp://example.com/hook"}, ValueError),
        ({"WEBHOOK_URLS": URL_A, "WEBHOOK_EVENTS": "document.deleted"}, ValueError),
        ({"WEBHOOK_URLS": URL_A}, None),  # valid: startup reaches the constructor
    ],
)
def test_server_parses_webhook_env_before_building_lightrag(
    prepare_startup, env, error
):
    from .conftest import LightRAGConstructed

    prepared = prepare_startup(env)
    with pytest.raises(error or LightRAGConstructed):
        prepared.server.create_app(prepared.args)
    assert len(prepared.captured) == (0 if error else 1)
