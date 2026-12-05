"""`/api/generate` must default to streaming when the client omits `stream`.

Ollama's own documentation describes `/api/generate` as "a streaming
endpoint" and its canonical example (the first `curl` call shown in
https://docs.ollama.com/api/generate) omits the `stream` field entirely and
documents the result as a series of newline-delimited JSON objects
(`"response": "The"`, `"done": false`, ..., a final object with
`"done": true`). `stream: false` is the opt-OUT, not the default.

``OllamaChatRequest.stream`` already defaults to ``True``, matching real
Ollama. ``OllamaGenerateRequest.stream`` defaulted to ``False`` instead, so
any Ollama-compatible client that follows the documented example - or any
thin wrapper that only sets "stream" in the JSON body when the caller asked
for non-streaming output - silently gets a single buffered JSON response
(``application/json``) instead of the documented NDJSON stream
(``application/x-ndjson``) with incremental chunks.
"""

import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytestmark = pytest.mark.offline


def _make_client(monkeypatch):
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
    OllamaAPI = ollama_api_module.OllamaAPI

    rag = SimpleNamespace(
        llm_model_kwargs={},
        role_llm_kwargs={"query": None},
        ollama_server_infos=SimpleNamespace(
            LIGHTRAG_MODEL="lightrag:latest",
            LIGHTRAG_CREATED_AT="2026-03-14T00:00:00Z",
            LIGHTRAG_SIZE=0,
        ),
    )

    async def query_func(*args, **kwargs):
        return "answer"

    rag.role_llm_funcs = {"query": query_func}

    async def _fake_aestimate_tokens(text):
        return 1

    monkeypatch.setattr(ollama_api_module, "aestimate_tokens", _fake_aestimate_tokens)

    api = OllamaAPI(rag, top_k=20, api_key=None)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    return TestClient(app)


def test_generate_without_stream_field_defaults_to_streaming(monkeypatch):
    """Omitting "stream" must behave like the real Ollama documented default.

    Real Ollama streams by default and only buffers a single response when the
    caller explicitly sends ``"stream": false``. A request shaped exactly like
    the documented example - model and prompt only - must get the NDJSON
    streaming content type, not a single buffered JSON object.
    """
    client = _make_client(monkeypatch)

    response = client.post(
        "/api/generate",
        json={"model": "lightrag:latest", "prompt": "Why is the sky blue?"},
    )

    assert response.status_code == 200
    content_type = response.headers["content-type"]
    assert "application/x-ndjson" in content_type, (
        "a request that omits `stream` must stream like real Ollama's "
        f"documented default, got Content-Type: {content_type!r}"
    )
