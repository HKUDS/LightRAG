"""The Ollama binding closes each client it creates exactly once on failure.

A failed request has one owner for its client: the binding call itself until a
stream is handed to the caller, the returned stream generator after that. These
cases use the real SDK over a local transport and count the binding's own
``aclose()`` calls; httpx makes a second close a no-op, so the transport alone
cannot tell a double close from a single one.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import ollama
import pydantic
import pytest

from lightrag.llm.ollama import _ollama_model_if_cache, ollama_embed

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def _chat(**kwargs):
    return await _ollama_model_if_cache(model="test-model", prompt="hello", **kwargs)


async def _chat_stream_consumed():
    stream = await _chat(stream=True)
    return [part async for part in stream]


async def _chat_stream_setup_fails():
    # An empty model fails the SDK's request validation inside the binding's
    # try block, after the client exists and before it is handed to a stream.
    return await _ollama_model_if_cache(model="", prompt="hello", stream=True)


async def _embed():
    return await ollama_embed.func(["hello"], embed_model="test-model")


@pytest.mark.parametrize(
    ("operation", "error", "paths"),
    [
        pytest.param(_chat, ollama.ResponseError, ["/api/chat"], id="chat"),
        pytest.param(
            _chat_stream_consumed, ollama.ResponseError, ["/api/chat"], id="stream"
        ),
        pytest.param(
            _chat_stream_setup_fails,
            pydantic.ValidationError,
            [],
            id="stream-setup",
        ),
        pytest.param(_embed, ollama.ResponseError, ["/api/embed"], id="embed"),
    ],
)
async def test_request_failure_closes_owned_client_once(
    monkeypatch, operation, error, paths
):
    requested = []
    close_calls = []
    create = ollama.AsyncClient

    def handle(request):
        requested.append(request.url.path)
        return httpx.Response(400, json={"error": "bad request"})

    def client_factory(**kwargs):
        client = create(transport=httpx.MockTransport(handle), **kwargs)
        close = client._client.aclose

        async def close_client():
            close_calls.append(client)
            await close()

        client._client.aclose = close_client
        return client

    monkeypatch.setattr(ollama, "AsyncClient", client_factory)

    with pytest.raises(error):
        await operation()

    assert requested == paths
    assert len(close_calls) == 1


def _install_counting_client(monkeypatch, handle):
    """Wrap the real SDK client so its binding-level ``aclose`` is counted."""
    close_calls = []
    create = ollama.AsyncClient

    def client_factory(**kwargs):
        client = create(transport=httpx.MockTransport(handle), **kwargs)
        close = client._client.aclose

        async def close_client():
            close_calls.append(client)
            await close()

        client._client.aclose = close_client
        return client

    monkeypatch.setattr(ollama, "AsyncClient", client_factory)
    return close_calls


_STREAM_BODY = (
    b'{"message":{"role":"assistant","content":"hel"},"done":false}\n'
    b'{"message":{"role":"assistant","content":"lo"},"done":true}\n'
)


async def test_unstarted_stream_aclose_closes_owned_client_once(monkeypatch):
    """Closing before the first read releases the client without sending a request."""
    requested = []

    def handle(request):
        requested.append(request.url.path)
        return httpx.Response(200, content=_STREAM_BODY)

    close_calls = _install_counting_client(monkeypatch, handle)
    stream = await _chat(stream=True)

    assert requested == []
    assert close_calls == []

    await stream.aclose()
    await stream.aclose()
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()

    assert requested == []
    assert len(close_calls) == 1


async def test_stream_full_consumption_extra_aclose_closes_client_once(monkeypatch):
    """Draining the stream and calling aclose again closes the client once."""
    close_calls = _install_counting_client(
        monkeypatch, lambda request: httpx.Response(200, content=_STREAM_BODY)
    )
    stream = await _chat(stream=True)

    chunks = [part async for part in stream]
    await stream.aclose()

    assert "".join(chunks) == "hello"
    assert len(close_calls) == 1


async def test_stream_early_aclose_closes_client_once(monkeypatch):
    """An early aclose mid-stream closes the client once and ends iteration."""
    close_calls = _install_counting_client(
        monkeypatch, lambda request: httpx.Response(200, content=_STREAM_BODY)
    )
    stream = await _chat(stream=True)

    assert await stream.__anext__() == "hel"
    await stream.aclose()
    await stream.aclose()
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()

    assert len(close_calls) == 1


class _FakeOllamaStream:
    """Async iterator standing in for the SDK's streaming response."""

    def __init__(self, chunks=(), *, error=None, block=False, close_error=None):
        self._chunks = list(chunks)
        self._error = error
        self._block = block
        self.aclose = AsyncMock(side_effect=close_error)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        if self._error is not None:
            raise self._error
        if self._block:
            await asyncio.Event().wait()
        raise StopAsyncIteration


def _patch_ollama_streams(monkeypatch, *streams):
    fake_client = SimpleNamespace(
        chat=AsyncMock(side_effect=list(streams)),
        _client=SimpleNamespace(aclose=AsyncMock()),
    )
    monkeypatch.setattr(ollama, "AsyncClient", lambda **kwargs: fake_client)
    return fake_client


async def test_stream_cancelled_read_closes_stream_and_client_once(monkeypatch):
    stream = _FakeOllamaStream([{"message": {"content": "first"}}], block=True)
    fake_client = _patch_ollama_streams(monkeypatch, stream)
    result = await _ollama_model_if_cache(
        model="test-model", prompt="hello", stream=True
    )

    assert await result.__anext__() == "first"
    pending = asyncio.ensure_future(result.__anext__())
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    stream.aclose.assert_awaited_once()
    fake_client._client.aclose.assert_awaited_once()


async def test_stream_close_cancelled_closes_client_and_propagates(monkeypatch):
    stream = _FakeOllamaStream(
        [{"message": {"content": "first"}}],
        close_error=asyncio.CancelledError(),
    )
    fake_client = _patch_ollama_streams(monkeypatch, stream)
    result = await _ollama_model_if_cache(
        model="test-model", prompt="hello", stream=True
    )

    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in result:
            chunks.append(chunk)

    assert chunks == ["first"]
    stream.aclose.assert_awaited_once()
    fake_client._client.aclose.assert_awaited_once()


async def test_first_chunk_failure_closes_iterator_and_retry_opens_fresh_stream(
    monkeypatch,
):
    async def no_sleep(_seconds):
        pass

    monkeypatch.setattr(_ollama_model_if_cache.retry, "sleep", no_sleep)
    failed = _FakeOllamaStream([], error=ConnectionError("connect failed"))
    healthy = _FakeOllamaStream([{"message": {"content": "first"}}])
    fake_client = _patch_ollama_streams(monkeypatch, failed, healthy)

    result = await _ollama_model_if_cache(
        model="test-model", prompt="hello", stream=True
    )
    chunks = [part async for part in result]

    assert chunks == ["first"]
    assert fake_client.chat.await_count == 2
    failed.aclose.assert_awaited_once()
    healthy.aclose.assert_awaited_once()
    fake_client._client.aclose.assert_awaited_once()
