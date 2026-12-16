"""REST surface for opt-in per-stage query timings."""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

pytestmark = pytest.mark.offline

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_query_routes = importlib.import_module("lightrag.api.routers.query_routes")
_utils_api = importlib.import_module("lightrag.api.utils_api")
sys.argv = _original_argv

_TIMINGS = {
    "total_ms": 12.5,
    "stages_ms": {"keywords": 2.0, "llm": 10.0},
    "unattributed_ms": 0.5,
    "cache_hits": [],
}


def _app(rag):
    app = FastAPI()
    app.include_router(_query_routes.create_query_routes(rag))
    return app


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://lightrag.test"
    )


@pytest.fixture(autouse=True)
def _open_auth(monkeypatch):
    monkeypatch.setattr(_utils_api, "auth_configured", False)


async def test_query_returns_top_level_timings_only_when_requested(monkeypatch):
    seen = []

    async def _aquery_llm(query, param=None, **_kwargs):
        seen.append(getattr(param, "include_timings", False))
        metadata = (
            {"timings": _TIMINGS} if getattr(param, "include_timings", False) else {}
        )
        return {
            "llm_response": {"content": "answer"},
            "data": {"references": []},
            "metadata": metadata,
        }

    rag = SimpleNamespace(aquery_llm=AsyncMock(side_effect=_aquery_llm))
    async with _client(_app(rag)) as client:
        default = await client.post("/query", json={"query": "What is this about?"})
        opted_in = await client.post(
            "/query",
            json={"query": "What is this about?", "include_timings": True},
        )

    assert default.status_code == 200
    assert "timings" not in default.json()
    assert opted_in.status_code == 200
    assert opted_in.json()["timings"] == _TIMINGS
    assert seen == [False, True]


async def test_query_data_returns_timings_in_metadata(monkeypatch):
    async def _aquery_data(query, param=None):
        metadata = (
            {"timings": _TIMINGS} if getattr(param, "include_timings", False) else {}
        )
        return {
            "status": "success",
            "message": "ok",
            "data": {
                "entities": [],
                "relationships": [],
                "chunks": [],
                "references": [],
            },
            "metadata": metadata,
        }

    rag = SimpleNamespace(aquery_data=AsyncMock(side_effect=_aquery_data))
    async with _client(_app(rag)) as client:
        response = await client.post(
            "/query/data",
            json={"query": "What is this about?", "include_timings": True},
        )

    assert response.status_code == 200
    assert response.json()["metadata"]["timings"] == _TIMINGS


async def test_query_stream_accepts_flag_but_never_returns_timings():
    async def _aquery_llm(query, param=None, **_kwargs):
        return {
            "llm_response": {"content": "answer", "is_streaming": False},
            "data": {"references": []},
            "metadata": {"timings": _TIMINGS},
        }

    rag = SimpleNamespace(aquery_llm=AsyncMock(side_effect=_aquery_llm))
    async with _client(_app(rag)) as client:
        response = await client.post(
            "/query/stream",
            json={"query": "What is this about?", "include_timings": True},
        )

    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert all("timings" not in line for line in lines)
