"""Offline regression tests for the Ollama-compatible routes' query role."""

import asyncio
import copy
import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer, TruncatedResponse


pytestmark = pytest.mark.offline


class _FakeRag:
    def __init__(self):
        self.base_calls = []
        self.query_calls = []
        self.llm_model_kwargs = {"route": "base"}
        self._query_kwargs = {"route": "query"}
        self.ollama_server_infos = SimpleNamespace(
            LIGHTRAG_MODEL="lightrag:latest",
            LIGHTRAG_CREATED_AT="2026-03-14T00:00:00Z",
            LIGHTRAG_SIZE=0,
        )

        async def base_func(*args, **kwargs):
            self.base_calls.append(kwargs)
            return "base"

        async def query_func(*args, **kwargs):
            self.query_calls.append(kwargs)
            return "query"

        self.llm_model_func = base_func
        # ollama_api.py reads `rag.role_llm_funcs[role]` and
        # `rag.role_llm_kwargs[role]`; expose them as plain dict mappings here.
        self.role_llm_funcs = {"query": query_func}
        self.role_llm_kwargs = {"query": self._query_kwargs}

    def get_effective_role_llm_kwargs(self, role):
        return dict(self._query_kwargs)

    async def aquery(self, *args, **kwargs):
        return "aquery"


def _make_ollama_app(monkeypatch):
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    for module_name in [
        "lightrag.api.config",
        "lightrag.api.auth",
        "lightrag.api.utils_api",
        "lightrag.api.routers",
        "lightrag.api.routers.ollama_api",
    ]:
        sys.modules.pop(module_name, None)
    ollama_api_module = importlib.import_module("lightrag.api.routers.ollama_api")
    monkeypatch.setattr(
        ollama_api_module, "aestimate_tokens", AsyncMock(return_value=1)
    )
    rag = _FakeRag()
    api = ollama_api_module.OllamaAPI(rag, top_k=20, api_key=None)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    return app, api.router, rag


def _make_client(monkeypatch) -> tuple[TestClient, _FakeRag]:
    app, _router, rag = _make_ollama_app(monkeypatch)
    return TestClient(app), rag


def test_generate_non_stream_uses_query_role_kwargs_without_mutating_base(monkeypatch):
    client, rag = _make_client(monkeypatch)

    response = client.post(
        "/api/generate",
        json={
            "model": "lightrag:latest",
            "prompt": "Summarize this",
            "stream": False,
            "system": "custom system",
        },
    )

    assert response.status_code == 200
    assert rag.base_calls == []
    assert rag.query_calls[-1]["route"] == "query"
    assert rag.query_calls[-1]["system_prompt"] == "custom system"
    assert "system_prompt" not in rag.llm_model_kwargs
    assert "system_prompt" not in rag.role_llm_kwargs["query"]


def test_chat_bypass_stream_uses_query_role_kwargs_without_mutating_base(monkeypatch):
    client, rag = _make_client(monkeypatch)

    with client.stream(
        "POST",
        "/api/chat",
        json={
            "model": "lightrag:latest",
            "stream": True,
            "system": "chat system",
            "messages": [
                {"role": "assistant", "content": "history"},
                {"role": "user", "content": "/bypass give me a title"},
            ],
        },
    ) as response:
        assert response.status_code == 200
        # Consume the streaming response fully.
        list(response.iter_lines())

    assert rag.base_calls == []
    assert rag.query_calls[-1]["route"] == "query"
    assert rag.query_calls[-1]["system_prompt"] == "chat system"
    assert rag.query_calls[-1]["history_messages"] == [
        {"role": "assistant", "content": "history"}
    ]
    assert "system_prompt" not in rag.llm_model_kwargs
    assert "system_prompt" not in rag.role_llm_kwargs["query"]


@pytest.mark.parametrize("endpoint", ["generate", "chat"])
@pytest.mark.parametrize(
    "stream, chunked",
    [(False, False), (True, True), (True, False)],
    ids=["json", "stream", "stream-string"],
)
@pytest.mark.parametrize(
    "result_type, reason", [(TruncatedResponse, "length"), (str, "stop")]
)
def test_ollama_done_reason(
    monkeypatch, endpoint, stream, chunked, result_type, reason
):
    async def chunks():
        yield "Steps one and"
        # Only the empty terminal chunk carries the marker.
        yield result_type("")

    async def query(prompt, *, stream, **_kwargs):
        # A binding that cannot stream (zhipu) returns a string even when
        # streaming was requested.
        return chunks() if chunked else result_type("Steps one and")

    client, rag = _make_client(monkeypatch)
    rag.role_llm_funcs["query"] = query
    payload = {"model": "lightrag:latest", "stream": stream}
    if endpoint == "generate":
        payload["prompt"] = "List steps"
    else:
        payload["messages"] = [{"role": "user", "content": "/bypass List steps"}]

    response = client.post(f"/api/{endpoint}", json=payload)
    assert response.status_code == 200
    rows = (
        [json.loads(line) for line in response.iter_lines()]
        if stream
        else [response.json()]
    )
    assert [row["done"] for row in rows] == ([False, True] if stream else [True])
    assert rows[-1]["done_reason"] == reason
    if endpoint == "generate":
        texts = [row["response"] for row in rows]
    else:
        texts = [row["message"]["content"] for row in rows]
    assert texts == (["Steps one and", ""] if stream else ["Steps one and"])


# /api/chat's bypass and RAG branches share one stream generator once they have
# the upstream, so chat-rag stands for both; generate covers role_llm_funcs.
_OLLAMA_STREAM_CASES = [
    pytest.param(
        "/api/generate",
        {"model": "lightrag:latest", "prompt": "List steps", "stream": True},
        False,
        id="generate",
    ),
    pytest.param(
        "/api/chat",
        {
            "model": "lightrag:latest",
            "stream": True,
            "messages": [{"role": "user", "content": "What does LightRAG index?"}],
        },
        True,
        id="chat-rag",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, payload, uses_aquery", _OLLAMA_STREAM_CASES)
@pytest.mark.parametrize(
    "disconnect_mode",
    [
        "aclose",
        "asgi_23_backpressure",
        "asgi_23_upstream_wait",
        "asgi_24_body_oserror",
        "normal_complete",
    ],
)
async def test_ollama_stream_disconnect_closes_upstream_stream(
    monkeypatch, path, payload, uses_aquery, disconnect_mode
):
    """Ollama streaming endpoints must close the upstream iterator once across modes."""
    from starlette.requests import ClientDisconnect

    app, router, rag = _make_ollama_app(monkeypatch)
    # Set only once the upstream's async finally ran to its end, so a
    # cleanup aborted by a re-delivered cancellation stays visible.
    cleanup_completed = asyncio.Event()
    waiting_for_next = asyncio.Event()
    close_count = 0

    class _SingleCloseStream:
        def __init__(self, gen):
            self._gen = gen

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self._gen.__anext__()

        async def aclose(self):
            nonlocal close_count
            close_count += 1
            if close_count > 1:
                raise RuntimeError("upstream stream closed more than once")
            await self._gen.aclose()

    async def _upstream():
        try:
            yield "partial "
            if disconnect_mode == "asgi_23_upstream_wait":
                waiting_for_next.set()
                await asyncio.Event().wait()
            yield "more"
        finally:
            await asyncio.sleep(0)
            cleanup_completed.set()

    async def _stream_call(*_args, **_kwargs):
        return _SingleCloseStream(_upstream())

    if uses_aquery:
        rag.aquery = _stream_call
    else:
        rag.role_llm_funcs["query"] = _stream_call

    if disconnect_mode == "aclose":
        route = next(
            r
            for r in router.routes
            if getattr(r, "path", None) == path.removeprefix("/api")
        )
        raw_body = json.dumps(payload).encode()

        class _FakeRequest:
            headers = {"content-type": "application/json"}

            async def body(self):
                return raw_body

            async def json(self):
                return payload

        response = await route.endpoint(_FakeRequest())
        first_chunk = json.loads(await anext(response.body_iterator))
        assert first_chunk["done"] is False
        await response.body_iterator.aclose()
        # The producer task is torn down by aclose(), not left to the GC.
        assert [t for t in asyncio.all_tasks() if not t.done()] == [
            asyncio.current_task()
        ]
    else:
        raw_body = json.dumps(payload).encode()
        disconnected = asyncio.Event()
        received: list[bytes] = []
        body_sent = False
        is_asgi_24 = disconnect_mode in ("asgi_24_body_oserror", "normal_complete")

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            if disconnect_mode == "asgi_23_upstream_wait":
                await waiting_for_next.wait()
                return {"type": "http.disconnect"}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                received.append(message["body"])
                if len(received) == 1:
                    if disconnect_mode == "asgi_24_body_oserror":
                        raise OSError("client disconnected")
                    if disconnect_mode == "asgi_23_backpressure":
                        disconnected.set()
                        await asyncio.Event().wait()

        scope = {
            "type": "http",
            "asgi": {
                "version": "3.0",
                "spec_version": "2.4" if is_asgi_24 else "2.3",
            },
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(raw_body)).encode()),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        if disconnect_mode == "asgi_24_body_oserror":
            with pytest.raises(ClientDisconnect):
                await app(scope, receive, send)
        else:
            await app(scope, receive, send)
        assert json.loads(received[0])["done"] is False
        if disconnect_mode == "normal_complete":
            assert json.loads(received[-1])["done"] is True

    assert cleanup_completed.is_set()
    assert close_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("path, payload, uses_aquery", _OLLAMA_STREAM_CASES)
@pytest.mark.parametrize(
    "origin", ["external_mid_stream", "external_during_close", "upstream"]
)
async def test_ollama_stream_cancellation_semantics_and_cleanup(
    monkeypatch, path, payload, uses_aquery, origin
):
    """External cancellation propagates; upstream CancelledError keeps error frames.

    external_mid_stream cancels the consumer while the upstream waits for its
    next chunk; external_during_close cancels it while the producer is still
    closing an upstream that already hit EOF. Both must re-raise and let the
    upstream's async cleanup finish. upstream raises CancelledError from the
    upstream itself, which keeps the error + done=True frames.
    """
    app, router, rag = _make_ollama_app(monkeypatch)
    route = next(
        r
        for r in router.routes
        if getattr(r, "path", None) == path.removeprefix("/api")
    )
    raw_body = json.dumps(payload).encode()

    class _FakeRequest:
        headers = {"content-type": "application/json"}

        async def body(self):
            return raw_body

        async def json(self):
            return payload

    blocked = asyncio.Event()
    release = asyncio.Event()
    cleanup_done = asyncio.Event()

    class _Stream:
        def __init__(self):
            self._step = 0
            self.close_count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            self._step += 1
            if self._step == 1:
                return "partial "
            if origin == "upstream":
                raise asyncio.CancelledError("upstream cancelled")
            if origin == "external_mid_stream":
                blocked.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    cleanup_done.set()
            raise StopAsyncIteration

        async def aclose(self):
            self.close_count += 1
            if origin == "external_during_close":
                blocked.set()
                await release.wait()
            if origin != "external_mid_stream":
                cleanup_done.set()

    upstream = _Stream()

    async def _stream_call(*_args, **_kwargs):
        return upstream

    if uses_aquery:
        rag.aquery = _stream_call
    else:
        rag.role_llm_funcs["query"] = _stream_call

    response = await route.endpoint(_FakeRequest())
    emitted = []

    async def _consume():
        async for line in response.body_iterator:
            emitted.append(json.loads(line))

    if origin == "upstream":
        await _consume()
        assert [row["done"] for row in emitted] == [False, False, True]
        assert "Stream was cancelled by server" in emitted[1]["error"]
    else:
        task = asyncio.create_task(_consume())
        await blocked.wait()
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [row["done"] for row in emitted] == [False]
    assert cleanup_done.is_set()
    assert upstream.close_count == 1


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _embed(texts: list[str]) -> np.ndarray:
    return np.zeros((len(texts), 4))


async def _base_llm(*args, **kwargs) -> str:
    return "base"


_BASE_KWARGS = {"host": "http://base-host", "options": {"num_ctx": 4096}}
_BYPASS_MESSAGES = [{"role": "user", "content": "/bypass give me a title"}]
_DIRECT_LLM_ROUTES = [
    pytest.param(
        "/api/generate",
        {"model": "lightrag:latest", "prompt": "Summarize", "stream": False},
        id="generate",
    ),
    pytest.param(
        "/api/chat",
        {"model": "lightrag:latest", "stream": True, "messages": _BYPASS_MESSAGES},
        id="chat-stream-bypass",
    ),
    pytest.param(
        "/api/chat",
        {"model": "lightrag:latest", "stream": False, "messages": _BYPASS_MESSAGES},
        id="chat-bypass",
    ),
    pytest.param(
        "/v1/chat/completions",
        {"model": "lightrag:latest", "stream": False, "messages": _BYPASS_MESSAGES},
        id="openai-bypass",
    ),
]
# (role config, QUERY_LLM_CACHE_SYSTEM_PROMPT, kwargs the query function must
# receive, kwargs it must NOT receive)
_QUERY_ROLE_CASES = [
    pytest.param(
        None,
        None,
        _BASE_KWARGS,
        [],
        id="default-no-role-config",
    ),
    pytest.param(
        {"metadata": {"is_cross_provider": True}},
        None,
        {},
        ["host", "options"],
        id="cross-provider-inherits-nothing",
    ),
    pytest.param(
        {"kwargs": {"temperature": 0.1}, "metadata": {"is_cross_provider": True}},
        None,
        {"temperature": 0.1},
        ["host", "options"],
        id="explicit-role-kwargs",
    ),
    pytest.param(
        {"metadata": {"is_cross_provider": False}},
        None,
        _BASE_KWARGS,
        [],
        id="same-provider-inherits-base",
    ),
    pytest.param(
        {"metadata": {"is_cross_provider": True}},
        "true",
        {"cache_system_prompt": True},
        ["host", "options"],
        id="cache-system-prompt-seed",
    ),
]


@pytest.mark.parametrize("path, payload", _DIRECT_LLM_ROUTES)
@pytest.mark.parametrize("role_cfg, seed, expected, absent", _QUERY_ROLE_CASES)
def test_direct_llm_routes_use_effective_query_role_kwargs(
    monkeypatch, tmp_path, path, payload, role_cfg, seed, expected, absent
):
    """Every direct-LLM route sends the query role's effective kwargs.

    A cross-provider query role must not inherit the base provider's
    ``llm_model_kwargs`` (a ``host`` meant for another SDK), and the env
    ``cache_system_prompt`` seed must reach the call.
    """
    monkeypatch.delenv("QUERY_LLM_CACHE_SYSTEM_PROMPT", raising=False)
    if seed is not None:
        monkeypatch.setenv("QUERY_LLM_CACHE_SYSTEM_PROMPT", seed)
    seen: dict = {}

    async def query_func(prompt, cache_system_prompt: bool = False, **kwargs):
        seen.update(kwargs, cache_system_prompt=cache_system_prompt)
        return "query"

    rag = LightRAG(
        working_dir=str(tmp_path / "rag"),
        llm_model_func=query_func if role_cfg is None else _base_llm,
        llm_model_kwargs=copy.deepcopy(_BASE_KWARGS),
        embedding_func=EmbeddingFunc(embedding_dim=4, max_token_size=64, func=_embed),
        tokenizer=Tokenizer("char", _CharTokenizer()),
        role_llm_configs=(
            None if role_cfg is None else {"query": {"func": query_func, **role_cfg}}
        ),
    )
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    utils_api = importlib.import_module("lightrag.api.utils_api")
    monkeypatch.setattr(utils_api, "auth_configured", False)
    ollama_api = importlib.import_module("lightrag.api.routers.ollama_api")
    openai_api = importlib.import_module("lightrag.api.routers.openai_api")
    for module in (ollama_api, openai_api):
        monkeypatch.setattr(module, "aestimate_tokens", AsyncMock(return_value=1))
    app = FastAPI()
    app.include_router(ollama_api.OllamaAPI(rag, top_k=20).router, prefix="/api")
    app.include_router(openai_api.OpenAIAPI(rag, top_k=20).router, prefix="/v1")

    assert TestClient(app).post(path, json=payload).status_code == 200

    for key, value in expected.items():
        assert seen[key] == value
    for key in absent:
        assert key not in seen
