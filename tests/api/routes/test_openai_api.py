"""Offline tests for the OpenAI-compatible /v1 chat and model routes."""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.constants import (
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PER_REQUEST,
    MAX_MODEL_NAME_CHARS,
    MAX_REQUEST_TEXT_CHARS,
)
from lightrag.utils import TruncatedResponse


pytestmark = pytest.mark.offline

_ENV_VARS_TO_ISOLATE = (
    "LLM_BINDING",
    "EMBEDDING_BINDING",
    "OPENAI_API_KEY",
    "AUTH_ACCOUNTS",
    "TOKEN_SECRET",
    "LIGHTRAG_API_KEY",
    "WHITELIST_PATHS",
    "LIGHTRAG_API_PREFIX",
    "EMBEDDING_MODEL",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for var in _ENV_VARS_TO_ISOLATE:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AUTH_ACCOUNTS", "")
    monkeypatch.setenv("TOKEN_SECRET", "")
    monkeypatch.setenv("LIGHTRAG_API_KEY", "")
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("EMBEDDING_BINDING", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")

    import lightrag.api.config as config

    previous_args = config._global_args
    previous_initialized = config._initialized
    config._global_args = None
    config._initialized = False
    try:
        yield
    finally:
        config._global_args = previous_args
        config._initialized = previous_initialized


def _import_openai_api():
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        try:
            return importlib.import_module("lightrag.api.routers.openai_api")
        except ModuleNotFoundError as exc:
            if exc.name != "lightrag.api.routers.openai_api":
                raise
            return None
    finally:
        sys.argv = original_argv


class _FakeRag:
    def __init__(self):
        self.base_calls = []
        self.query_calls = []
        self.aquery_calls = []
        self.aquery_result = "answer"
        self.stream_chunks = None
        self.query_result = "bypass answer"
        self.llm_model_kwargs = {"route": "base"}
        self.role_llm_kwargs = {"query": {"route": "query"}}
        self.ollama_server_infos = SimpleNamespace(
            LIGHTRAG_MODEL="lightrag:latest",
            LIGHTRAG_CREATED_AT="2024-01-15T00:00:00Z",
            LIGHTRAG_SIZE=0,
            LIGHTRAG_DIGEST="sha256:lightrag",
            LIGHTRAG_NAME="lightrag",
        )

        async def query_func(prompt, **kwargs):
            self.query_calls.append({"prompt": prompt, **kwargs})
            return self.query_result

        self.role_llm_funcs = {"query": query_func}

    async def aquery(self, query, *, param):
        self.aquery_calls.append((query, param))
        if param.stream and self.stream_chunks is not None:

            async def _chunks():
                for chunk in self.stream_chunks:
                    yield chunk

            return _chunks()
        return self.aquery_result


def _client_for(module, rag, monkeypatch, *, api_key=None):
    if module is None:
        return TestClient(FastAPI())
    monkeypatch.setattr(module, "aestimate_tokens", AsyncMock(return_value=1))
    utils_api = importlib.import_module("lightrag.api.utils_api")
    monkeypatch.setattr(utils_api, "auth_configured", False)
    monkeypatch.setattr(utils_api, "whitelist_patterns", [("/health", False)])
    app = FastAPI()
    app.include_router(
        module.OpenAIAPI(rag, top_k=20, api_key=api_key).router, prefix="/v1"
    )
    return TestClient(app)


@pytest.fixture
def openai_api():
    return _import_openai_api()


@pytest.fixture
def rag():
    return _FakeRag()


@pytest.fixture
def client(openai_api, rag, monkeypatch):
    return _client_for(openai_api, rag, monkeypatch)


def _sse_events(response):
    data_lines = [
        line for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data_lines[-1] == "data: [DONE]"
    return [json.loads(line[len("data: ") :]) for line in data_lines[:-1]]


def test_models_lists_simulated_lightrag_model(client):
    response = client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    model = body["data"][0]
    assert model["id"] == "lightrag:latest"
    assert model["object"] == "model"
    assert model["owned_by"] == "lightrag"
    assert isinstance(model["created"], int)


def test_chat_completions_non_stream_uses_aquery_history_system_and_mode(
    client, rag
):
    rag.aquery_result = "Theme one."

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "mode": "hybrid",
            "messages": [
                {"role": "system", "content": "Answer from the notes only."},
                {"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"},
                {"role": "user", "content": "What are the themes?"},
            ],
        },
    )

    assert response.status_code == 200
    assert len(rag.aquery_calls) == 1
    query, param = rag.aquery_calls[0]
    assert query == "What are the themes?"
    assert param.mode == "hybrid"
    assert param.only_need_context is False
    assert param.user_prompt == "Answer from the notes only."
    assert param.conversation_history == [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]

    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "lightrag:latest"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Theme one."},
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
    }


@pytest.mark.parametrize(
    "content,expected_query,expected_mode,expected_context,expected_prompt",
    [
        ("/local What are the themes?", "What are the themes?", "local", False, None),
        (
            "/context What are the themes?",
            "What are the themes?",
            "mix",
            True,
            None,
        ),
        (
            "/[be concise] What are the themes?",
            "What are the themes?",
            "mix",
            False,
            "be concise",
        ),
    ],
)
def test_chat_completions_parses_mode_prefixes_and_bracket_prompt(
    client,
    rag,
    content,
    expected_query,
    expected_mode,
    expected_context,
    expected_prompt,
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "messages": [{"role": "user", "content": content}],
        },
    )

    assert response.status_code == 200
    query, param = rag.aquery_calls[-1]
    assert query == expected_query
    assert param.mode == expected_mode
    assert param.only_need_context is expected_context
    assert param.user_prompt == expected_prompt


def test_chat_completions_content_parts_and_mode_context_field(client, rag):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "mode": "context",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What does "},
                        {"type": "text", "text": "the graph contain?"},
                    ],
                }
            ],
        },
    )

    assert response.status_code == 200
    query, param = rag.aquery_calls[-1]
    assert query == "What does the graph contain?"
    assert param.mode == "mix"
    assert param.only_need_context is True


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ],
    ],
)
def test_chat_completions_refuses_image_content_parts(client, rag, content):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "messages": [{"role": "user", "content": content}],
        },
    )

    assert response.status_code == 400
    assert "image" in response.json()["detail"].lower()
    assert rag.aquery_calls == []


@pytest.mark.parametrize("include_usage", [False, True])
def test_chat_completions_streams_sse_chunks_usage_and_finish_reason(
    client, rag, include_usage
):
    rag.stream_chunks = ["Hello", " world", TruncatedResponse("")]
    payload = {
        "model": "lightrag:latest",
        "stream": True,
        "messages": [{"role": "user", "content": "Say hello"}],
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(response)
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    assert len({event["id"] for event in events}) == 1

    content = "".join(
        choice["delta"].get("content", "")
        for event in events
        for choice in event["choices"]
    )
    assert content == "Hello world"
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    finish_reasons = [
        choice["finish_reason"]
        for event in events
        for choice in event["choices"]
        if choice["finish_reason"] is not None
    ]
    assert finish_reasons == ["length"]

    usage_events = [event for event in events if event["choices"] == []]
    if include_usage:
        assert len(usage_events) == 1
        assert usage_events[0]["usage"] == {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }
    else:
        assert usage_events == []


def test_chat_completions_bypass_uses_system_prompt_and_query_role_kwargs(
    client, rag
):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "stream": False,
            "messages": [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"},
                {"role": "user", "content": "/bypass give me a title"},
            ],
        },
    )

    assert response.status_code == 200
    assert rag.base_calls == []
    assert rag.aquery_calls == []
    assert rag.query_calls[-1]["prompt"] == "give me a title"
    assert rag.query_calls[-1]["route"] == "query"
    assert rag.query_calls[-1]["system_prompt"] == "Be terse."
    assert rag.query_calls[-1]["history_messages"] == [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]
    assert "system_prompt" not in rag.llm_model_kwargs
    assert "system_prompt" not in rag.role_llm_kwargs["query"]
    assert response.json()["choices"][0]["message"]["content"] == "bypass answer"


def test_chat_completions_input_limits(openai_api, rag, monkeypatch):
    client = _client_for(openai_api, rag, monkeypatch)

    async def _explode(*_args, **_kwargs):
        raise AssertionError("tokenizer reached with an oversized payload")

    if openai_api is not None:
        monkeypatch.setattr(openai_api, "aestimate_tokens", _explode)

    def _post(message, **overrides):
        body = {
            "model": "lightrag:latest",
            "messages": [message],
            "stream": False,
        }
        body.update(overrides)
        return client.post("/v1/chat/completions", json=body)

    assert (
        _post({"role": "user", "content": "B" * (MAX_MESSAGE_CHARS + 1)}).status_code
        == 413
    )
    assert (
        _post(
            {"role": "user", "content": "hello"},
            messages=[
                {"role": "user", "content": "hi"}
                for _ in range(MAX_MESSAGES_PER_REQUEST + 1)
            ],
        ).status_code
        == 413
    )
    count = (MAX_REQUEST_TEXT_CHARS // MAX_MESSAGE_CHARS) + 2
    assert (
        _post(
            {"role": "user", "content": "hello"},
            messages=[
                {"role": "user", "content": "B" * MAX_MESSAGE_CHARS}
                for _ in range(count)
            ],
        ).status_code
        == 413
    )
    assert (
        _post(
            {"role": "user", "content": "hello"},
            model="m" * (MAX_MODEL_NAME_CHARS + 1),
        ).status_code
        == 413
    )
    assert _post({"role": "assistant", "content": "hello"}).status_code == 400
    assert client.post("/v1/chat/completions", json={"model": "x"}).status_code == 400
    assert rag.aquery_calls == []


def test_openai_routes_accept_bearer_api_key(openai_api, rag, monkeypatch):
    if openai_api is None:
        client = TestClient(FastAPI())
    else:
        client = _client_for(
            openai_api, rag, monkeypatch, api_key="the-operators-secret-key"
        )

    assert client.get("/v1/models").status_code == 403
    assert (
        client.get(
            "/v1/models", headers={"Authorization": "Bearer not-the-key"}
        ).status_code
        == 401
    )
    assert (
        client.get(
            "/v1/models",
            headers={"Authorization": "Bearer the-operators-secret-key"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/v1/models", headers={"X-API-Key": "the-operators-secret-key"}
        ).status_code
        == 200
    )

    utils_api = importlib.import_module("lightrag.api.utils_api")
    monkeypatch.setattr(utils_api, "auth_configured", True)
    monkeypatch.setattr(
        utils_api, "_renew_token_if_needed", lambda *_args, **_kwargs: None
    )
    token = utils_api.auth_handler.create_token("alice", role="user")
    assert (
        client.get("/v1/models", headers={"Authorization": f"Bearer {token}"})
        .status_code
        == 200
    )


def test_create_app_mounts_openai_routes_under_v1(tmp_path, monkeypatch):
    original_argv = sys.argv.copy()
    try:
        sys.argv = [
            "lightrag-server",
            "--working-dir",
            str(tmp_path / "rag_storage"),
            "--input-dir",
            str(tmp_path / "inputs"),
        ]
        from lightrag.api.config import parse_args
        from lightrag.api.lightrag_server import create_app

        args = parse_args()
        rag = MagicMock()
        rag.ollama_server_infos = _FakeRag().ollama_server_infos
        rag.aquery = AsyncMock(return_value="mounted answer")
        with patch("lightrag.api.lightrag_server.LightRAG", return_value=rag):
            app = create_app(args)
        client = TestClient(app)

        models = client.get("/v1/models")
        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "lightrag:latest",
                "messages": [{"role": "user", "content": "hello there"}],
            },
        )
    finally:
        sys.argv = original_argv

    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "lightrag:latest"
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "mounted answer"
