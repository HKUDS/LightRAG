"""Offline tests for retrying transient Ollama chat and embedding failures.

The installed ``ollama`` package catches ``httpx.ConnectError`` internally and
re-raises it as the builtin ``ConnectionError`` (see
``ollama._client.CONNECTION_ERROR_MESSAGE``), lets other httpx transport errors
through unwrapped, and reports server-side failures as ``ollama.ResponseError``
-- including the HTTP 500 Ollama returns when its llama-server runner dies
under memory pressure from a large embedding batch. Both decorators must match
those real types, not only ``lightrag.exceptions`` types the ``ollama`` package
never raises.

Both decorators read the same transport tuple and status predicate, so every
member of them is pinned once, on the chat side. The embed side pins that its
decorator carries the tuple, the predicate and ``reraise=True``.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import ollama
import pytest

from lightrag.llm.ollama import (
    _ollama_model_if_cache,
    ollama_embed,
    ollama_model_complete,
)
from lightrag.llm_roles import _ROLE_LLM_TIMEOUT
from lightrag.utils import bind_embedding_timeout

pytestmark = pytest.mark.offline

_CONNECTION_ERROR_MESSAGE = (
    "Failed to connect to Ollama. Please check that Ollama is downloaded, "
    "running and accessible. https://ollama.com/download"
)
# ollama.ResponseError.__str__ of the runner crash reported on a bge-m3 batch.
_EOF_ERROR_TEXT = "do embedding request: Post http://127.0.0.1:50830/embedding: EOF"


def _cloud_429(message="too many requests"):
    """The error the real ollama client raises for an Ollama Cloud 429, so a
    change to its error type or to where it keeps the status and message is
    caught."""
    client = ollama.Client(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(429, json={"error": message})
        )
    )
    with pytest.raises(ollama.ResponseError) as excinfo:
        client.chat(model="test-model", messages=[])
    return excinfo.value


@pytest.fixture(autouse=True)
def recorded_sleeps(monkeypatch):
    """Record the waits tenacity schedules instead of sleeping through them."""
    sleeps: list[float] = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(_ollama_model_if_cache.retry, "sleep", sleep)
    monkeypatch.setattr(ollama_embed.func.retry, "sleep", sleep)
    return sleeps


def _make_flaky_client(error: BaseException, *, failures: int):
    """A fake AsyncClient whose chat() and embed() raise ``error`` ``failures``
    times in total and then succeed, like a server that recovers."""
    calls = {"count": 0}

    async def _attempt(result):
        calls["count"] += 1
        if calls["count"] <= failures:
            raise error
        return result

    async def chat(*args, **kwargs):
        return await _attempt({"message": {"content": "ok"}, "done_reason": "stop"})

    async def embed(*args, **kwargs):
        return await _attempt({"embeddings": [[0.1, 0.2, 0.3]]})

    client = SimpleNamespace(
        chat=chat, embed=embed, _client=SimpleNamespace(aclose=AsyncMock())
    )
    return client, calls


async def _run(entry, fake_client, timeout=None):
    # ``timeout`` plays LightRAG's queue: the LLM or embedding timeout the
    # queue was sized from, which is what the 429 budget reads.
    with patch("lightrag.llm.ollama.ollama.AsyncClient", return_value=fake_client):
        if entry == "chat":
            hashing_kv = SimpleNamespace(global_config={"default_llm_timeout": timeout})
            return await _ollama_model_if_cache(
                model="test-model", prompt="hello", hashing_kv=hashing_kv
            )
        return await bind_embedding_timeout(ollama_embed.func, timeout)(
            ["hello"], embed_model="bge-m3:latest"
        )


def _assert_recovered(entry, result):
    if entry == "chat":
        assert result == "ok"
    else:
        assert np.array_equal(result, np.array([[0.1, 0.2, 0.3]]))


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        pytest.param(
            "chat", ConnectionError(_CONNECTION_ERROR_MESSAGE), id="chat-connect"
        ),
        pytest.param("chat", httpx.ReadTimeout("timed out"), id="chat-read-timeout"),
        pytest.param("chat", httpx.ReadError("connection reset"), id="chat-network"),
        # The `ollama serve` process dying mid-request: the connection closes
        # without a complete response. ollama.AsyncClient does not wrap this.
        pytest.param(
            "chat",
            httpx.RemoteProtocolError("server disconnected"),
            id="chat-remote-protocol",
        ),
        pytest.param(
            "chat", ollama.ResponseError("runner died", status_code=500), id="chat-5xx"
        ),
        # 429 is Ollama's documented rate-limit status
        # (https://docs.ollama.com/api/errors).
        pytest.param(
            "chat", ollama.ResponseError("rate limited", status_code=429), id="chat-429"
        ),
        pytest.param(
            "embed", ConnectionError(_CONNECTION_ERROR_MESSAGE), id="embed-connect"
        ),
        pytest.param(
            "embed", ollama.ResponseError(_EOF_ERROR_TEXT, 500), id="embed-5xx"
        ),
    ],
)
async def test_transient_error_is_retried(entry, error):
    fake_client, calls = _make_flaky_client(error, failures=1)

    result = await _run(entry, fake_client)

    _assert_recovered(entry, result)
    assert calls["count"] == 2


@pytest.mark.parametrize(
    ("entry", "error", "message", "timeout", "expected_sleeps"),
    [
        pytest.param(
            "chat",
            ConnectionError(_CONNECTION_ERROR_MESSAGE),
            "Failed to connect to Ollama",
            None,
            [4, 4],
            id="chat-connect",
        ),
        pytest.param(
            "embed",
            ollama.ResponseError(_EOF_ERROR_TEXT, 500),
            "EOF (status code: 500)",
            None,
            [4, 4],
            id="embed-5xx",
        ),
        # An Ollama Cloud 429 backs off until the next wait would overrun the
        # timeout the queue was sized from. It used to stop at 4, 4.
        pytest.param(
            "chat",
            _cloud_429(),
            "too many requests",
            30,
            [4, 8, 16],
            id="chat-429",
        ),
        # The 30 s default embedding timeout.
        pytest.param(
            "embed",
            _cloud_429(),
            "too many requests",
            None,
            [4, 8, 16],
            id="embed-429",
        ),
        # A spent usage allowance does not refill within the timeout: it keeps
        # the transient schedule, as before. Message as Ollama Cloud sends it.
        pytest.param(
            "chat",
            _cloud_429(
                "you (user) have reached your session usage limit, upgrade for "
                "higher limits: https://ollama.com/upgrade"
            ),
            "session usage limit",
            30,
            [4, 4],
            id="chat-429-usage-limit",
        ),
    ],
)
async def test_persistent_error_reraises_original_after_the_last_attempt(
    recorded_sleeps, entry, error, message, timeout, expected_sleeps
):
    """The original error, not a tenacity.RetryError, which would hide the
    provider's message from the document's error_msg. A throughput 429 is
    waited out on the shared schedule (pinned in
    tests/llm/openai_impl/test_openai_permanent_rate_limit.py); every other
    error, a usage-limit 429 included, gets three attempts."""
    fake_client, calls = _make_flaky_client(error, failures=10)

    with pytest.raises(type(error)) as excinfo:
        await _run(entry, fake_client, timeout)

    assert type(excinfo.value) is type(error)
    assert message in str(excinfo.value)
    assert recorded_sleeps == expected_sleeps
    assert calls["count"] == len(expected_sleeps) + 1


@pytest.mark.parametrize(
    ("entry", "status_code"),
    [
        ("chat", 400),
        ("chat", 404),
        # Only 429 is exempted from fail-fast: 408 / 409 are not documented
        # Ollama statuses.
        ("chat", 408),
        ("chat", 409),
        ("embed", 404),
    ],
)
async def test_client_error_response_is_not_retried(entry, status_code):
    fake_client, calls = _make_flaky_client(
        ollama.ResponseError("bad request", status_code=status_code), failures=10
    )
    with pytest.raises(ollama.ResponseError) as excinfo:
        await _run(entry, fake_client)

    assert excinfo.value.status_code == status_code
    assert calls["count"] == 1


@pytest.mark.parametrize(
    "interrupted", [False, True], ids=["startup-429", "mid-stream"]
)
async def test_stream_retries_only_before_the_first_chunk(
    monkeypatch, recorded_sleeps, interrupted
):
    class InterruptedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"message":{"role":"assistant","content":"first"},"done":false}\n'
            raise httpx.ReadError("stream interrupted")

    requests = []
    clients = []
    create = ollama.AsyncClient

    def handle(request):
        requests.append((request.url.path, json.loads(request.content)["stream"]))
        if interrupted:
            return httpx.Response(200, stream=InterruptedStream())
        if len(requests) <= 3:
            return httpx.Response(429, json={"error": "too many requests"})
        return httpx.Response(
            200,
            content=(
                b'{"message":{"role":"assistant","content":"first"},"done":false}\n'
                b'{"message":{"role":"assistant","content":" second"},"done":true}\n'
            ),
        )

    def client_factory(**kwargs):
        client = create(transport=httpx.MockTransport(handle), **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(ollama, "AsyncClient", client_factory)
    # The role context has ended when the caller starts consuming the stream.
    # Three 429s need a 28 s budget: the role's 30 s, not the global default
    # (20 s) or the request timeout (1 s) a later read would fall back to.
    token = _ROLE_LLM_TIMEOUT.set(30)
    try:
        stream = await ollama_model_complete(
            "hello",
            hashing_kv=SimpleNamespace(
                global_config={
                    "llm_model_name": "test-model",
                    "default_llm_timeout": 20,
                }
            ),
            timeout=1,
            stream=True,
        )
    finally:
        _ROLE_LLM_TIMEOUT.reset(token)
    assert requests == []
    if interrupted:
        assert await anext(stream) == "first"
        with pytest.raises(httpx.ReadError, match="stream interrupted"):
            await anext(stream)
        assert requests == [("/api/chat", True)]
        assert recorded_sleeps == []
    else:
        assert [part async for part in stream] == ["first", " second"]
        assert requests == [("/api/chat", True)] * 4
        assert recorded_sleeps == [4, 8, 16]
    assert len(clients) == 1
    assert clients[0]._client.is_closed
