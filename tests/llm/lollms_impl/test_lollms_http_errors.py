"""LoLLMs HTTP error statuses must raise, never become model output; embedding
requests send the key as a Bearer token.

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
    lollms_embed,
    lollms_model_if_cache,
)

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch):
    """Drop the 4s/8s sleeps; the request count is what these tests assert."""
    monkeypatch.setattr(lollms_model_if_cache.retry, "wait", wait_none())


@asynccontextmanager
async def _error_server(status, body):
    """Answer every request with ``status`` and a body that would otherwise
    pass for a valid result (plain text for generation, a vector for embed).

    It records each request's Authorization header.
    """
    auth_headers = []

    async def respond(request):
        auth_headers.append(request.headers.get("Authorization"))
        await request.read()
        return web.Response(status=status, text=body, content_type="application/json")

    app = web.Application()
    app.router.add_post("/lollms_generate", respond)
    app.router.add_post("/lollms_embed", respond)
    async with TestServer(app) as server:
        yield str(server.make_url("")).rstrip("/"), auth_headers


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
    """The status blocks a valid vector body; the raw auth header is pinned."""
    async with _error_server(503, '{"vector": [1.0, 2.0]}') as (
        base_url,
        auth_headers,
    ):
        with pytest.raises(ClientResponseError) as exc_info:
            await lollms_embed.func(["hello"], base_url=base_url, api_key=api_key)

    assert exc_info.value.status == 503
    assert auth_headers == [expected_authorization]


@pytest.mark.parametrize(
    ("payload", "expected_msg"),
    [
        pytest.param(
            '{"status": false, "error": "Model not loaded"}',
            "Model not loaded",
            id="error-message",
        ),
        pytest.param(
            '{"status": false}',
            "status=false",
            id="status-false-without-error",
        ),
    ],
)
async def test_generation_raises_on_http_200_error_envelope(payload, expected_msg):
    async with _error_server(200, payload) as (base_url, auth_headers):
        with pytest.raises(InvalidResponseError, match=expected_msg):
            await lollms_model_if_cache("test-model", "hello", base_url=base_url)

    assert len(auth_headers) == 1


async def test_stream_raises_on_http_200_error_envelope():
    chunks = []
    async with _error_server(200, '{"status": false, "error": "Model not loaded"}') as (
        base_url,
        auth_headers,
    ):
        stream = await lollms_model_if_cache(
            "test-model", "hello", base_url=base_url, stream=True
        )
        with pytest.raises(InvalidResponseError, match="Model not loaded"):
            async for chunk in stream:
                chunks.append(chunk)

    assert chunks == []
    assert len(auth_headers) == 1


@pytest.mark.parametrize(
    "body",
    [
        pytest.param('{"status": true, "answer": "ok"}', id="status-true"),
        pytest.param('{"answer": "ok"}', id="json-without-status"),
    ],
)
async def test_generation_preserves_valid_json_completions(body):
    async with _error_server(200, body) as (base_url, _):
        result = await lollms_model_if_cache("test-model", "hello", base_url=base_url)

    assert result == body


async def test_embedding_raises_on_http_200_error_envelope():
    async with _error_server(200, '{"status": false, "error": "Model not loaded"}') as (
        base_url,
        _,
    ):
        with pytest.raises(InvalidResponseError, match="Model not loaded"):
            await lollms_embed.func(["hello"], base_url=base_url)
