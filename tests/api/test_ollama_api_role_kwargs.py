"""Offline regression tests for the Ollama-compatible routes' query role."""

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.utils import TruncatedResponse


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

    async def aquery(self, *args, **kwargs):
        return "aquery"


def _make_client(monkeypatch) -> tuple[TestClient, _FakeRag]:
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
    OllamaAPI = ollama_api_module.OllamaAPI
    rag = _FakeRag()
    api = OllamaAPI(rag, top_k=20, api_key=None)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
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
