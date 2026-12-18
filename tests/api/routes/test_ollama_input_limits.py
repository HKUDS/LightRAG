"""Input ceilings on the Ollama-compatible routes (GHSA-r8jh-295g-vv42).

``/api/chat`` accepted a message of unlimited length and handed it straight to
tiktoken on the event loop, so one 64 MiB body took the whole server offline for
66 seconds. The bound that matters is not the status code but *where* the
request stops: these tests wire the tokenizer and the RAG to spies that raise if
touched, so a passing assertion means the payload was refused before any of the
work it was trying to buy.

There is no in-process test elsewhere that drives the real ``/api/chat``
handler, so the router is mounted here directly.
"""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_ollama_api = importlib.import_module("lightrag.api.routers.ollama_api")
_utils_api = importlib.import_module("lightrag.api.utils_api")
sys.argv = _original_argv

from lightrag.constants import (  # noqa: E402
    MAX_IMAGES_PER_MESSAGE,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PER_REQUEST,
    MAX_MODEL_NAME_CHARS,
    MAX_QUERY_CHARS,
    MAX_REQUEST_TEXT_CHARS,
    MAX_ROLE_CHARS,
)

pytestmark = pytest.mark.offline


class _ExplodingRAG:
    """Every path a bounded request must not reach."""

    def __init__(self):
        self.ollama_server_infos = SimpleNamespace(
            LIGHTRAG_MODEL="lightrag:latest",
            LIGHTRAG_SIZE=1,
            LIGHTRAG_CREATED_AT="now",
            LIGHTRAG_DIGEST="sha",
        )
        self.role_llm_funcs = {"query": self._llm}

    async def _llm(self, prompt, **kwargs):  # pragma: no cover - overridden
        raise AssertionError("LLM reached with an oversized payload")

    async def aquery(self, *args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("aquery reached with an oversized payload")

    async def allm_model_func(self, *args, **kwargs):  # pragma: no cover
        raise AssertionError("LLM reached with an oversized payload")


@pytest.fixture
def client(monkeypatch):
    """Real router, spies wired into the two sinks the advisory names."""

    def _explode(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("tokenizer reached with an oversized payload")

    async def _explode_async(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("tokenizer reached with an oversized payload")

    monkeypatch.setattr(_ollama_api, "estimate_tokens", _explode)
    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _explode_async)
    monkeypatch.setattr(_utils_api, "auth_configured", False)

    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(_ExplodingRAG()).router, prefix="/api")
    return TestClient(app)


def _chat(**overrides):
    body = {
        "model": "lightrag:latest",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
    }
    body.update(overrides)
    return body


# --------------------------------------------------------------------------- #
# /api/chat
# --------------------------------------------------------------------------- #


def test_oversized_message_is_refused_before_tokenization(client):
    """The advisory's payload, scaled down. 413, and the tokenizer never ran."""
    response = client.post(
        "/api/chat",
        json=_chat(
            messages=[{"role": "user", "content": "B" * (MAX_MESSAGE_CHARS + 1)}]
        ),
    )
    assert response.status_code == 413


def test_many_legal_messages_cannot_rebuild_the_payload(client):
    """Without the aggregate check, N messages of the per-message maximum each
    reassemble exactly the body the per-message limit refused."""
    count = (MAX_REQUEST_TEXT_CHARS // MAX_MESSAGE_CHARS) + 2
    assert count <= MAX_MESSAGES_PER_REQUEST  # otherwise the count cap masks it
    response = client.post(
        "/api/chat",
        json=_chat(
            messages=[
                {"role": "user", "content": "B" * MAX_MESSAGE_CHARS}
                for _ in range(count)
            ]
        ),
    )
    assert response.status_code == 413


def test_chat_history_structure_consumes_aggregate_budget(client):
    """Chat history uses the same serialized representation as /query.

    Four maximum-size contents exactly fill the old text-only budget. The
    normalized history for the first three also contains roles and JSON
    structure, so the unified budget must now reject the request before any
    tokenizer or LLM work.
    """
    count = MAX_REQUEST_TEXT_CHARS // MAX_MESSAGE_CHARS
    assert count * MAX_MESSAGE_CHARS == MAX_REQUEST_TEXT_CHARS
    response = client.post(
        "/api/chat",
        json=_chat(
            messages=[
                {"role": "user", "content": "B" * MAX_MESSAGE_CHARS}
                for _ in range(count)
            ]
        ),
    )
    assert response.status_code == 413


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_chat_forwards_history_shape_counted_by_the_budget(monkeypatch, stream):
    """The handler forwards the same history the validator counts."""
    captured = {}

    async def _count_tokens(_text):
        return len(_text.split())

    class _RecordingRAG(_ExplodingRAG):
        async def aquery(self, query, *, param):
            captured["query"] = query
            captured["history"] = param.conversation_history
            captured["user_prompt"] = param.user_prompt
            return "answer"

    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(_RecordingRAG()).router, prefix="/api")

    response = TestClient(app).post(
        "/api/chat",
        json=_chat(
            stream=stream,
            # Top-level system is not forwarded by the RAG branch and must
            # not be counted; the bracket prompt is forwarded and must be.
            system="must not count",
            messages=[
                {
                    "role": "system",
                    "content": "instructions",
                    "images": ["ignored-image"],
                },
                {"role": "assistant", "content": "prior answer"},
                {"role": "user", "content": "/mix[be brief] current question"},
            ],
        ),
    )

    assert response.status_code == 200
    if stream:
        rows = [json.loads(line) for line in response.iter_lines() if line.strip()]
        prompt_eval_count = rows[-1]["prompt_eval_count"]
    else:
        prompt_eval_count = response.json()["prompt_eval_count"]
    # history (instructions 1 + prior answer 2) + bracket prompt (2) + query (2);
    # the top-level system (3) is neither forwarded nor counted.
    assert prompt_eval_count == 7
    assert captured["query"] == "current question"
    assert captured["user_prompt"] == "be brief"
    assert captured["history"] == [
        {"role": "system", "content": "instructions"},
        {"role": "assistant", "content": "prior answer"},
    ]


def test_chat_budget_ignores_unforwarded_top_level_system_on_rag(monkeypatch):
    """A RAG /api/chat request must not pay the budget for top-level system.

    Four 30,000-character messages stay under the aggregate limit without the
    ignored system field; adding a 32 KiB system used to make the validator
    return 413 even though the RAG branch never forwards it to the model.
    """
    aquery_calls = []

    class _RecordingRAG(_ExplodingRAG):
        async def aquery(self, query, *, param):
            aquery_calls.append(query)
            return "answer"

    async def _count_tokens(_text):
        return 1

    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(_RecordingRAG()).router, prefix="/api")
    client = TestClient(app)
    messages = [{"role": "user", "content": "B" * 30_000} for _ in range(4)]

    for system in (None, "S" * MAX_MESSAGE_CHARS):
        body = _chat(messages=messages, stream=False)
        if system is not None:
            body["system"] = system
        response = client.post("/api/chat", json=body)
        assert response.status_code == 200, response.text

    assert len(aquery_calls) == 2


def test_metadata_non_stream_system_is_counted_at_the_route(client):
    """A non-stream Open WebUI metadata task is direct, so its system counts.

    The branch matrix pins the validator decision; this route test also proves
    the over-budget request becomes a 413 before the tokenizer or either LLM
    sink is reached (the ``client`` fixture makes all three raise).
    """
    prefix = "\n<chat_history>\nUSER: "
    query = prefix + "B" * (32_000 - len(prefix))
    response = client.post(
        "/api/chat",
        json=_chat(
            stream=False,
            system="S" * MAX_MESSAGE_CHARS,
            messages=[{"role": "user", "content": "B" * 32_000} for _ in range(3)]
            + [{"role": "user", "content": query}],
        ),
    )
    assert response.status_code == 413


@pytest.mark.parametrize(
    ("query", "stream", "system_forwarded"),
    [
        pytest.param("B" * 32_000, False, False, id="rag-non-stream"),
        pytest.param("B" * 32_000, True, False, id="rag-stream"),
        pytest.param("/bypass " + "B" * 32_000, False, True, id="bypass-non-stream"),
        pytest.param("/bypass " + "B" * 32_000, True, True, id="bypass-stream"),
        pytest.param(
            "\n<chat_history>\nUSER: "
            + "B" * (32_000 - len("\n<chat_history>\nUSER: ")),
            False,
            True,
            id="metadata-non-stream",
        ),
        pytest.param(
            "\n<chat_history>\nUSER: "
            + "B" * (32_000 - len("\n<chat_history>\nUSER: ")),
            True,
            False,
            id="metadata-stream-goes-to-rag",
        ),
    ],
)
def test_chat_budget_counts_system_only_when_forwarded(query, stream, system_forwarded):
    """The validator uses the same direct-branch rule as the handler.

    A 32 KiB system pushes four 32,000-character messages over the aggregate
    budget; it must refuse only when the selected branch forwards it.
    """
    messages = [{"role": "user", "content": "B" * 32_000} for _ in range(3)] + [
        {"role": "user", "content": query}
    ]
    request = dict(
        model="lightrag:latest",
        messages=messages,
        stream=stream,
        system="S" * MAX_MESSAGE_CHARS,
    )
    if system_forwarded:
        with pytest.raises(_ollama_api.ValidationError):
            _ollama_api.OllamaChatRequest(**request)
    else:
        _ollama_api.OllamaChatRequest(**request)


@pytest.mark.parametrize(
    "query, stream",
    # The weight table is swept in tests/test_query_validation.py; here one
    # short query per branch: non-stream, after a mode prefix, and stream.
    [("中", False), ("/mix a", False), ("中", True)],
)
def test_chat_rejects_short_rag_queries_with_a_client_error(monkeypatch, query, stream):
    reached = False

    async def _count_tokens(_text):
        return 0

    class _RecordingRAG(_ExplodingRAG):
        async def aquery(self, query, *, param):
            nonlocal reached
            reached = True
            return "answer"

    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(_RecordingRAG()).router, prefix="/api")

    response = TestClient(app).post(
        "/api/chat",
        json=_chat(messages=[{"role": "user", "content": query}], stream=stream),
    )

    assert response.status_code == 400
    assert "RAG query is too short" in response.json()["detail"]
    assert reached is False


@pytest.mark.parametrize("query", ["abc", "中文"])
def test_chat_accepts_queries_meeting_the_weighted_minimum(monkeypatch, query):
    captured = {}

    async def _count_tokens(_text):
        return 0

    class _RecordingRAG(_ExplodingRAG):
        async def aquery(self, query, *, param):
            captured["query"] = query
            return "answer"

    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(_RecordingRAG()).router, prefix="/api")

    response = TestClient(app).post(
        "/api/chat",
        json=_chat(messages=[{"role": "user", "content": query}]),
    )

    assert response.status_code == 200
    assert captured["query"] == query


@pytest.mark.parametrize(
    "content",
    [
        "   ",  # whitespace only (an empty string is the same strip)
        "/bypass  ",  # the prefix consumed the whole message
        "/bypass",  # the same, with no trailing separator
        "/local[use mermaid]",  # a user_prompt with no question after it
    ],
)
def test_chat_refuses_an_empty_query_on_every_branch(monkeypatch, content):
    """`bypass` and the Open WebUI metadata task skip the RAG minimum, not the
    requirement to say something. `parse_query_mode` can strip a message down
    to nothing, so the check has to sit after it and before the branch split.
    """
    reached = False

    async def _count_tokens(_text):
        return 0

    class _RecordingRAG(_ExplodingRAG):
        async def aquery(self, query, *, param):  # pragma: no cover - guarded
            nonlocal reached
            reached = True
            return "answer"

        async def _llm(self, prompt, **kwargs):  # pragma: no cover - guarded
            nonlocal reached
            reached = True
            return "answer"

    rag = _RecordingRAG()
    rag.role_llm_funcs = {"query": rag._llm}
    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(rag).router, prefix="/api")

    response = TestClient(app).post(
        "/api/chat", json=_chat(messages=[{"role": "user", "content": content}])
    )

    assert response.status_code == 400
    assert "must not be empty" in response.json()["detail"]
    assert reached is False


@pytest.mark.parametrize("prompt", ["   "])
def test_generate_refuses_an_empty_prompt(monkeypatch, prompt):
    """`/api/generate` never touches RAG, but an empty prompt is still nothing
    to send to an LLM."""
    reached = False

    async def _count_tokens(_text):
        return 0

    class _RecordingRAG(_ExplodingRAG):
        async def _llm(self, prompt, **kwargs):  # pragma: no cover - guarded
            nonlocal reached
            reached = True
            return "answer"

    rag = _RecordingRAG()
    rag.role_llm_funcs = {"query": rag._llm}
    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(rag).router, prefix="/api")

    response = TestClient(app).post(
        "/api/generate",
        json={"model": "lightrag:latest", "prompt": prompt, "stream": False},
    )

    assert response.status_code == 400
    assert "must not be empty" in response.json()["detail"]
    assert reached is False


@pytest.mark.parametrize(
    "prompt",
    [
        "  spaced out  ",  # leading and trailing whitespace both kept
        "  中 ",  # and the RAG minimum does not apply to this path
    ],
)
def test_generate_forwards_the_prompt_verbatim(monkeypatch, prompt):
    """`/api/generate` is a compatibility path: the prompt reaches the provider
    unchanged. Leading and trailing whitespace is meaningful to a completion
    model, so the non-empty check must ask about the stripped text without
    substituting it."""
    captured = {}

    async def _count_tokens(_text):
        return 0

    class _RecordingRAG(_ExplodingRAG):
        async def _llm(self, prompt, **kwargs):
            captured["prompt"] = prompt
            return "answer"

    rag = _RecordingRAG()
    rag.role_llm_funcs = {"query": rag._llm}
    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(rag).router, prefix="/api")

    response = TestClient(app).post(
        "/api/generate",
        json={"model": "lightrag:latest", "prompt": prompt, "stream": False},
    )

    assert response.status_code == 200
    assert captured["prompt"] == prompt


def test_chat_bypass_forwards_the_prompt_verbatim(monkeypatch):
    """Same for the `/api/chat` direct-LLM branch, after the prefix is removed.

    The prompt is also below the RAG minimum, which bypass does not apply.
    """
    prompt = "a\n"
    captured = {}
    # A fake clock: each estimate costs 1000 ns and the LLM call 7 ns, so the
    # prompt estimate must land in prompt_eval_duration, not eval_duration.
    now = [0]

    async def _count_tokens(_text):
        now[0] += 1000
        return len(_text.split())

    class _RecordingRAG(_ExplodingRAG):
        async def _llm(self, prompt, **kwargs):
            captured["prompt"] = prompt
            now[0] += 7
            return "answer"

    rag = _RecordingRAG()
    rag.role_llm_funcs = {"query": rag._llm}
    monkeypatch.setattr(_ollama_api, "aestimate_tokens", _count_tokens)
    monkeypatch.setattr(_ollama_api, "time", SimpleNamespace(time_ns=lambda: now[0]))
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(rag).router, prefix="/api")

    response = TestClient(app).post(
        "/api/chat",
        json=_chat(
            system="direct system",
            messages=[
                {"role": "assistant", "content": "prior history"},
                {"role": "user", "content": "/bypass " + prompt},
            ],
        ),
    )

    assert response.status_code == 200
    assert captured["prompt"] == prompt
    # system (2) + history (2) + prompt (1); the non-stream direct branch
    # reports the input the model receives, not only the prompt.
    body = response.json()
    assert body["prompt_eval_count"] == 5
    assert (body["prompt_eval_duration"], body["eval_duration"]) == (1000, 7)


def test_too_many_messages_are_refused(client):
    response = client.post(
        "/api/chat",
        json=_chat(
            messages=[
                {"role": "user", "content": "hi"}
                for _ in range(MAX_MESSAGES_PER_REQUEST + 1)
            ]
        ),
    )
    assert response.status_code == 413


def test_oversized_role_is_refused(client):
    """``role`` is forwarded to the model like ``content`` is."""
    response = client.post(
        "/api/chat",
        json=_chat(messages=[{"role": "u" * (MAX_ROLE_CHARS + 1), "content": "hello"}]),
    )
    assert response.status_code == 413


def test_oversized_system_prompt_is_refused(client):
    response = client.post(
        "/api/chat", json=_chat(system="S" * (MAX_MESSAGE_CHARS + 1))
    )
    assert response.status_code == 413


def test_too_many_images_are_refused(client):
    """Not tokenized, but buffered — and previously unbounded."""
    response = client.post(
        "/api/chat",
        json=_chat(
            messages=[
                {
                    "role": "user",
                    "content": "hello",
                    "images": ["ab"] * (MAX_IMAGES_PER_MESSAGE + 1),
                }
            ]
        ),
    )
    assert response.status_code == 413


def test_oversized_model_name_is_refused(client):
    response = client.post(
        "/api/chat", json=_chat(model="m" * (MAX_MODEL_NAME_CHARS + 1))
    )
    assert response.status_code == 413


# --------------------------------------------------------------------------- #
# /api/generate
# --------------------------------------------------------------------------- #


def test_oversized_prompt_is_refused_before_tokenization(client):
    response = client.post(
        "/api/generate",
        json={
            "model": "lightrag:latest",
            "prompt": "B" * (MAX_QUERY_CHARS + 1),
            "stream": False,
        },
    )
    assert response.status_code == 413


def test_generate_is_bounded_by_its_per_field_limits(monkeypatch):
    """For /api/generate the field limits are the binding constraint.

    ``prompt`` plus ``system`` cannot exceed MAX_REQUEST_TEXT_CHARS while each is
    within its own limit, so the aggregate check on this model is defence in
    depth against a future widening rather than the active bound. Pinning that
    here keeps someone from "fixing" an aggregate test that could never fire.
    """
    assert MAX_QUERY_CHARS + MAX_MESSAGE_CHARS <= MAX_REQUEST_TEXT_CHARS

    monkeypatch.setattr(_utils_api, "auth_configured", False)

    class _RecordingRAG(_ExplodingRAG):
        async def _llm(self, prompt, **kwargs):
            return "answer"

    rag = _RecordingRAG()
    rag.role_llm_funcs = {"query": rag._llm}
    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(rag).router, prefix="/api")
    client = TestClient(app)

    response = client.post(
        "/api/generate",
        json={
            "model": "lightrag:latest",
            "prompt": "B" * MAX_QUERY_CHARS,
            "system": "S" * MAX_MESSAGE_CHARS,
            "stream": False,
        },
    )
    assert response.status_code == 200


# --------------------------------------------------------------------------- #
# The limits must not fire on ordinary traffic
# --------------------------------------------------------------------------- #


def test_a_malformed_body_is_still_a_400_not_a_413(client):
    """Size and shape failures stay distinguishable."""
    response = client.post("/api/chat", json={"model": "lightrag:latest"})
    assert response.status_code == 400


def test_a_normal_conversation_passes_validation(monkeypatch):
    """Guards against the ceilings rejecting a realistic client.

    Open WebUI and friends send the whole conversation; 32 turns of ordinary
    length must sail through. The tokenizer is left real here — reaching it is
    the point.
    """
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    reached = {}

    class _RecordingRAG(_ExplodingRAG):
        async def aquery(self, query, param=None, **kwargs):
            reached["query"] = query
            return "answer"

    app = FastAPI()
    app.include_router(_ollama_api.OllamaAPI(_RecordingRAG()).router, prefix="/api")
    client = TestClient(app)

    response = client.post(
        "/api/chat",
        json=_chat(
            # 63 turns, ending on the user message the handler requires.
            messages=[
                {"role": "user" if i % 2 == 0 else "assistant", "content": "hi " * 50}
                for i in range(63)
            ]
        ),
    )

    assert response.status_code == 200
    assert "query" in reached
