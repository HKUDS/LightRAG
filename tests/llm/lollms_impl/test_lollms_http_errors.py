"""LoLLMs errors must raise, never become model output: HTTP error statuses,
and the HTTP 200 JSON bodies the server sends for its own generation failures.
Embedding requests send the key as a Bearer token.

Driven through a real local server so the status check is the session's own.
Success paths are covered elsewhere: non-streaming generation by
``test_lollms_retry_predicate.py``, streaming by ``test_lollms_stream_text.py``
and embeddings by ``tests/llm/test_embedding_rerank_client_timeout.py``.
"""

from contextlib import asynccontextmanager

import pytest
from aiohttp import ClientResponseError, web
from aiohttp.test_utils import TestServer
from tenacity import wait_none

from lightrag.llm.lollms import (
    InvalidResponseError,
    _embed_one,
    lollms_embed,
    lollms_model_if_cache,
)

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    """Drop the 4s/8s sleeps; the request count is what these tests assert."""
    monkeypatch.setattr(lollms_model_if_cache.retry, "wait", wait_none())
    monkeypatch.setattr(_embed_one.retry, "wait", wait_none())


@asynccontextmanager
async def _error_server(status, body, content_type="application/json"):
    """Answer every request with ``status`` and a body that would otherwise
    pass for a valid result (plain text for generation, a vector for embed).

    It records each request's Authorization header.
    """
    auth_headers = []

    async def respond(request):
        auth_headers.append(request.headers.get("Authorization"))
        await request.read()
        return web.Response(status=status, text=body, content_type=content_type)

    app = web.Application()
    # Serve behind a path prefix ending in a slash, as with a reverse proxy.
    app.router.add_post("/api/lollms_generate", respond)
    app.router.add_post("/api/lollms_embed", respond)
    async with TestServer(app) as server:
        yield str(server.make_url("/api/")), auth_headers


@pytest.mark.parametrize(
    ("status", "attempts"),
    [
        pytest.param(503, 3, id="transient-retried"),
        pytest.param(401, 1, id="permanent-fails-fast"),
    ],
)
async def test_generation_raises_on_error_status(status, attempts):
    async with _error_server(status, "provider error") as (base_url, auth_headers):
        with pytest.raises(ClientResponseError) as exc_info:
            await lollms_model_if_cache("test-model", "hello", base_url=base_url)

    assert exc_info.value.status == status
    assert len(auth_headers) == attempts


async def test_stream_raises_before_yielding_the_error_body():
    chunks = []
    async with _error_server(503, "provider error") as (base_url, auth_headers):
        stream = await lollms_model_if_cache(
            "test-model", "hello", base_url=base_url, stream=True
        )
        with pytest.raises(ClientResponseError) as exc_info:
            async for chunk in stream:
                chunks.append(chunk)

    assert exc_info.value.status == 503
    assert chunks == []
    assert len(auth_headers) == 1


@pytest.mark.parametrize(
    ("api_key", "expected_authorization"),
    [
        pytest.param(None, None, id="no-key"),
        pytest.param("secret-key", "Bearer secret-key", id="plain-key"),
        pytest.param("BEARER secret-key", "BEARER secret-key", id="already-prefixed"),
    ],
)
async def test_embedding_raises_before_parsing_the_body(
    api_key, expected_authorization
):
    """The status blocks a valid vector body; transient 503 retries with the same auth header."""
    async with _error_server(503, '{"vector": [1.0, 2.0]}') as (
        base_url,
        auth_headers,
    ):
        with pytest.raises(ClientResponseError) as exc_info:
            await lollms_embed.func(["hello"], base_url=base_url, api_key=api_key)

    assert exc_info.value.status == 503
    assert auth_headers == [expected_authorization] * 3


async def test_embedding_fails_fast_on_permanent_status():
    async with _error_server(401, '{"vector": [1.0, 2.0]}') as (
        base_url,
        auth_headers,
    ):
        with pytest.raises(ClientResponseError) as exc_info:
            await lollms_embed.func(["hello"], base_url=base_url)

    assert exc_info.value.status == 401
    assert len(auth_headers) == 1


async def test_embedding_retries_only_the_failed_text_in_batch():
    """A transient 503 on the second text retries only that text, not the first."""
    seen: list[str] = []
    fail_second = True

    async def respond(request):
        nonlocal fail_second
        payload = await request.json()
        text = payload["text"]
        seen.append(text)
        if text == "second" and fail_second:
            fail_second = False
            return web.Response(status=503, text="temporarily unavailable")
        vec = [1.0, 0.0] if text == "first" else [0.0, 1.0]
        return web.json_response({"vector": vec})

    app = web.Application()
    app.router.add_post("/api/lollms_embed", respond)
    async with TestServer(app) as server:
        result = await lollms_embed.func(
            ["first", "second"], base_url=str(server.make_url("/api/"))
        )

    assert seen == ["first", "second", "second"]
    assert result.tolist() == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize(
    ("payload", "expected_msg"),
    [
        pytest.param(
            '{"status": false, "error": "Vectorizer not loaded"}',
            "Vectorizer not loaded",
            id="error-message",
        ),
        pytest.param('{"status": false}', "status=false", id="no-error-field"),
        pytest.param("null", "no vectorizer", id="null-body"),
        pytest.param('{"ok": true}', "malformed embedding", id="missing-vector"),
        pytest.param('{"vector": []}', "malformed embedding", id="empty-vector"),
        pytest.param("not json", "non-JSON", id="non-json"),
    ],
)
async def test_embedding_raises_invalid_response_without_retrying(
    payload, expected_msg
):
    async with _error_server(200, payload) as (base_url, auth_headers):
        with pytest.raises(InvalidResponseError, match=expected_msg):
            await lollms_embed.func(["hello"], base_url=base_url)

    assert len(auth_headers) == 1


async def _generate(base_url, stream):
    """Run one generation and return its text, consuming a stream if asked."""
    result = await lollms_model_if_cache(
        "test-model", "hello", base_url=base_url, stream=stream
    )
    if not stream:
        return result
    return "".join([chunk async for chunk in result])


# What lollms-webui's /lollms_generate handler returns with HTTP 200 when it
# fails: its except-block's dict, or None when no model binding is loaded.
# Both paths share the body check, so only one case also runs as a stream.
@pytest.mark.parametrize(
    ("payload", "expected_msg", "stream"),
    [
        pytest.param(
            '{"status": false, "error": "Model not loaded"}',
            "Model not loaded",
            False,
            id="error-message",
        ),
        pytest.param(
            '{"status": false, "error": "Model not loaded"}',
            "Model not loaded",
            True,
            id="error-message-stream",
        ),
        pytest.param('{"status": false}', "status=false", False, id="no-error-field"),
        pytest.param("null", "no model binding", False, id="no-binding"),
    ],
)
async def test_generation_raises_on_http_200_error_body(payload, expected_msg, stream):
    async with _error_server(200, payload) as (base_url, auth_headers):
        with pytest.raises(InvalidResponseError, match=expected_msg):
            await _generate(base_url, stream)

    # Not retried: the server answered, and would answer the same again.
    assert len(auth_headers) == 1


@pytest.mark.parametrize(
    ("body", "content_type", "stream"),
    [
        # A completion is text/plain whatever it says, on both paths.
        pytest.param(
            '{"status": false, "error": "none found"}',
            "text/plain",
            False,
            id="envelope-text-as-completion",
        ),
        pytest.param(
            '{"status": false, "error": "none found"}',
            "text/plain",
            True,
            id="envelope-text-as-completion-stream",
        ),
        pytest.param(
            '{"status": true, "answer": "ok"}',
            "application/json",
            False,
            id="json-status-true",
        ),
        pytest.param('"quoted answer"', "application/json", False, id="json-string"),
    ],
)
async def test_generation_returns_other_bodies_unchanged(body, content_type, stream):
    async with _error_server(200, body, content_type) as (base_url, _):
        assert await _generate(base_url, stream) == body
