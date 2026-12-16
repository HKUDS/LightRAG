"""Webhook dispatcher: payload and signature, retry policy, queue bound, config."""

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
from lightrag.document_events import DocumentStatusEvent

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


def _dispatcher(handler, *, sleeps=None, workers=1, **config) -> WebhookDispatcher:
    config.setdefault("urls", (URL_A,))
    sleeps = [] if sleeps is None else sleeps

    async def fake_sleep(delay):
        sleeps.append(delay)

    return WebhookDispatcher(
        WebhookConfig(**config),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        sleep=fake_sleep,
        workers=workers,
    )


@pytest.mark.asyncio
async def test_signed_delivery_to_every_url_for_subscribed_events_only():
    requests: list[httpx.Request] = []

    def handler(request):
        requests.append(request)
        return httpx.Response(204)

    dispatcher = _dispatcher(
        handler,
        urls=(URL_A, URL_B),
        secret="topsecret",
        events=frozenset({"document.processed"}),
    )
    await dispatcher.start()
    dispatcher.enqueue(_event("processed"))
    dispatcher.enqueue(_event("failed", doc_id="doc-2"))  # not subscribed
    await dispatcher.aclose()

    assert sorted(str(r.url) for r in requests) == sorted([URL_A, URL_B])
    assert dispatcher.delivered == 2
    first, second = requests
    assert first.content == second.content
    assert first.headers[DELIVERY_HEADER] == second.headers[DELIVERY_HEADER]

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


@pytest.mark.asyncio
async def test_unsigned_without_secret():
    requests: list[httpx.Request] = []
    dispatcher = _dispatcher(lambda r: requests.append(r) or httpx.Response(200))
    await dispatcher.start()
    dispatcher.enqueue(_event())
    await dispatcher.aclose()
    assert len(requests) == 1
    assert SIGNATURE_HEADER not in requests[0].headers


@pytest.mark.asyncio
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
    dispatcher.enqueue(_event())
    await dispatcher.aclose()

    assert len(seen) == calls
    assert recorded == sleeps
    assert (dispatcher.delivered, dispatcher.failed) == (
        int(delivered),
        int(not delivered),
    )
    assert len({r.headers[DELIVERY_HEADER] for r in seen}) == 1


@pytest.mark.asyncio
async def test_full_queue_drops_new_events_and_shutdown_drains_the_rest():
    release = asyncio.Event()
    received: list[str] = []

    async def handler(request):
        await release.wait()
        received.append(json.loads(request.content)["data"]["doc_id"])
        return httpx.Response(200)

    dispatcher = _dispatcher(handler, queue_size=1)
    await dispatcher.start()
    dispatcher.enqueue(_event(doc_id="doc-1"))
    await asyncio.sleep(0)  # the single worker takes doc-1 and blocks on it
    dispatcher.enqueue(_event(doc_id="doc-2"))  # fills the queue
    dispatcher.enqueue(_event(doc_id="doc-3"))  # dropped
    release.set()
    await dispatcher.aclose()

    assert received == ["doc-1", "doc-2"]
    assert (dispatcher.delivered, dispatcher.dropped) == (2, 1)
    dispatcher.enqueue(_event(doc_id="doc-4"))  # after close: ignored
    assert dispatcher.dropped == 1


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
