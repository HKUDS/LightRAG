"""Offline tests for the OpenAI-compatible /v1 chat and model routes."""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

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


def _import_openai_api():
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        return importlib.import_module("lightrag.api.routers.openai_api")
    finally:
        sys.argv = original_argv


class _FakeRag:
    def __init__(self):
        self.query_calls = []
        self.aquery_calls = []
        self.aquery_result = "answer"
        self.stream_chunks = None
        self.query_result = "bypass answer"
        self.llm_model_kwargs = {"route": "base"}
        self.role_llm_kwargs = {"query": {"route": "query"}}
        self.ollama_server_infos = SimpleNamespace(
            # Not the default name, and not what the requests send as "model".
            LIGHTRAG_MODEL="kb-notes:v2",
            LIGHTRAG_CREATED_AT="2024-01-15T00:00:00Z",
            LIGHTRAG_SIZE=0,
            LIGHTRAG_DIGEST="sha256:lightrag",
            LIGHTRAG_NAME="lightrag",
        )

        async def query_func(prompt, **kwargs):
            self.query_calls.append({"prompt": prompt, **kwargs})
            return self.query_result

        self.role_llm_funcs = {"query": query_func}

    def get_effective_role_llm_kwargs(self, role):
        return dict(self.role_llm_kwargs[role])

    async def aquery(self, query, *, param):
        self.aquery_calls.append((query, param))
        if param.stream and self.stream_chunks is not None:

            async def _chunks():
                for chunk in self.stream_chunks:
                    yield chunk

            return _chunks()
        return self.aquery_result


def _client_for(module, rag, monkeypatch, *, api_key=None):
    # A word count: prompt and completion then differ, so a swapped usage field
    # or a dropped input shows.
    monkeypatch.setattr(
        module,
        "aestimate_tokens",
        AsyncMock(side_effect=lambda text: len(text.split())),
    )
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
    assert model["id"] == "kb-notes:v2"
    assert model["object"] == "model"
    assert model["owned_by"] == "lightrag"
    assert isinstance(model["created"], int)


def test_chat_completions_non_stream_uses_aquery_history_system_and_mode(client, rag):
    rag.aquery_result = "Theme one."

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "mode": "hybrid",
            "messages": [
                {"role": "system", "content": "Answer from the notes only."},
                {"role": "developer", "content": "Cite sources."},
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
    assert param.user_prompt == "Answer from the notes only.\n\nCite sources."
    assert param.conversation_history == [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]

    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "kb-notes:v2"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Theme one."},
            "finish_reason": "stop",
        }
    ]
    # Instructions (7 words), history (4) and query (4); "Theme one." is 2.
    assert body["usage"] == {
        "prompt_tokens": 15,
        "completion_tokens": 2,
        "total_tokens": 17,
    }


def test_chat_completions_applies_message_mode_prefix(client, rag):
    """The prefix grammar itself is pinned by ``test_ollama_query_mode``; this
    pins that the route forwards all three things a prefix sets."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "lightrag:latest",
            "messages": [
                {"role": "user", "content": "/localcontext[be concise] the themes?"}
            ],
        },
    )

    assert response.status_code == 200
    query, param = rag.aquery_calls[-1]
    assert query == "the themes?"
    assert param.mode == "local"
    assert param.only_need_context is True
    assert param.user_prompt == "be concise"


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


def test_chat_completions_refuses_image_content_parts(client, rag):
    # A text part first: an image is refused even after accepted parts.
    content = [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
    ]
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
        "messages": [{"role": "user", "content": "Please say hello now"}],
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}

    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(response)
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    assert len({event["id"] for event in events}) == 1
    assert {event["model"] for event in events} == {"kb-notes:v2"}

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
            "prompt_tokens": 4,
            "completion_tokens": 2,
            "total_tokens": 6,
        }
    else:
        assert usage_events == []


_OPENWEBUI_TITLE_TASK = (
    "### Task:\nGenerate a concise title.\n### Chat History:\n"
    "<chat_history>\nUSER: What is X?\nASSISTANT: X is Y.\n</chat_history>"
)


@pytest.mark.parametrize(
    "content,expected_prompt",
    [
        ("/bypass give me a title", "give me a title"),
        # Open WebUI's title/tag tasks skip retrieval, as on the Ollama routes.
        (_OPENWEBUI_TITLE_TASK, _OPENWEBUI_TITLE_TASK),
    ],
    ids=["bypass", "openwebui-metadata-task"],
)
def test_chat_completions_direct_llm_uses_system_prompt_and_query_role_kwargs(
    client, rag, content, expected_prompt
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
                {"role": "user", "content": content},
            ],
        },
    )

    assert response.status_code == 200
    assert rag.aquery_calls == []
    assert rag.query_calls[-1]["prompt"] == expected_prompt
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

    tokenizer = AsyncMock(
        side_effect=AssertionError("tokenizer reached with an oversized payload")
    )
    monkeypatch.setattr(openai_api, "aestimate_tokens", tokenizer)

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
    tokenizer.assert_not_awaited()


def test_openai_routes_accept_bearer_api_key(openai_api, rag, monkeypatch):
    """OpenAI clients send the key only as a bearer token. The dependency's
    full matrix is pinned in ``tests/api/auth/test_ollama_bearer_api_key.py``;
    this pins that the /v1 router enables that form."""
    client = _client_for(
        openai_api, rag, monkeypatch, api_key="the-operators-secret-key"
    )

    response = client.get(
        "/v1/models", headers={"Authorization": "Bearer the-operators-secret-key"}
    )

    assert response.status_code == 200
