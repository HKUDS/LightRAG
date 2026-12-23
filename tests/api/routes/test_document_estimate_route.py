"""Offline tests for ``POST /documents/estimate``.

Covers:
- dry-run estimation with deduplication, optional cost calculation, and zero
  LLM/embedding calls or storage mutations;
- shared chunking resolution/validation with ``/documents/texts`` and HTTP 422
  rejection of non-deterministic strategies (semantic_vector, paragraph_semantic,
  custom) and invalid chunking/price payloads (negative, NaN, Inf, bool, str);
- API-key authentication enforcement matching the sibling document routes.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id
from lightrag.utils_pipeline import compute_text_content_hash

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_dr = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

create_document_routes = _dr.create_document_routes

pytestmark = pytest.mark.offline

_API_KEY = "estimate-test-key"
_HEADERS = {"X-API-Key": _API_KEY}


class _WordTokenizerImpl:
    """Deterministic whitespace tokenizer for exact offline route assertions."""

    def encode(self, content: str) -> list[int]:
        if not content:
            return []
        return [idx for idx, _ in enumerate(content.split())]

    def decode(self, tokens: list[int]) -> str:
        return " ".join(f"t{t}" for t in tokens)


class _StrictNeverCalledModels:
    """Fake LLM/embedding callables that both record calls and raise."""

    def __init__(self) -> None:
        self.llm_calls: list[tuple[tuple, dict]] = []
        self.embedding_calls: list[list[str]] = []

    async def llm(self, *args, **kwargs) -> str:
        self.llm_calls.append((args, kwargs))
        raise AssertionError("LLM must never be called by /documents/estimate")

    async def embed(self, texts: list[str]):
        self.embedding_calls.append(list(texts))
        raise AssertionError("Embedding must never be called by /documents/estimate")


@pytest.fixture(autouse=True)
def _shared_storage():
    initialize_share_data()
    yield
    finalize_share_data()


def _make_route_client(
    tmp_path: Path,
    *,
    chunk_token_size: int = 120,
    chunk_overlap_token_size: int = 20,
    chunking_func=None,
    seed_docs: dict[str, dict] | None = None,
) -> tuple[TestClient, LightRAG, _StrictNeverCalledModels]:
    models = _StrictNeverCalledModels()
    kwargs = dict(
        working_dir=str(tmp_path / f"wd-{uuid4().hex[:8]}"),
        workspace=f"est-api-{uuid4().hex[:8]}",
        llm_model_func=models.llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=8192,
            func=models.embed,
        ),
        tokenizer=Tokenizer("word-api-tokenizer", _WordTokenizerImpl()),
        chunk_token_size=chunk_token_size,
        chunk_overlap_token_size=chunk_overlap_token_size,
    )
    if chunking_func is not None:
        kwargs["chunking_func"] = chunking_func

    rag = LightRAG(**kwargs)

    async def _init():
        await rag.initialize_storages()
        if seed_docs:
            async with rag.doc_status._storage_lock:
                rag.doc_status._data.update(seed_docs)

    asyncio.run(_init())

    app = FastAPI()
    app.state.background_tasks = set()
    app.include_router(
        create_document_routes(rag, SimpleNamespace(), api_key=_API_KEY)
    )
    return TestClient(app), rag, models


def test_estimate_endpoint_dry_run_dedup_and_prices(tmp_path: Path):
    existing_id = compute_mdhash_id("already.md", prefix="doc-")
    seed = {
        existing_id: {
            "status": DocStatus.PROCESSED,
            "content_summary": "already indexed",
            "content_length": 12,
            "file_path": "already.md",
            "content_hash": compute_text_content_hash("old stored body"),
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "chunks_list": [],
            "metadata": {},
        }
    }
    client, rag, models = _make_route_client(tmp_path, seed_docs=seed)
    try:
        before_status = copy.deepcopy(dict(rag.doc_status._data))
        before_full_docs = copy.deepcopy(dict(rag.full_docs._data))

        # 1. Without prices: estimated_cost is None.
        resp_plain = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["New text for estimation.", "Duplicate path text."],
                "file_sources": ["new.md", "already.md"],
            },
        )
        assert resp_plain.status_code == 200
        body_plain = resp_plain.json()
        assert body_plain["estimated_cost"] is None
        assert body_plain["totals"]["document_count"] == 2
        assert body_plain["totals"]["new_document_count"] == 1
        assert body_plain["totals"]["duplicate_document_count"] == 1
        assert body_plain["documents"][0]["duplicate_of"] is None
        assert body_plain["documents"][1]["duplicate_of"] == {
            "doc_id": existing_id,
            "status": "processed",
            "match_kind": "file_path",
        }
        assert body_plain["caveats"]

        # 2. With input, cached input, and embedding prices.
        resp_priced = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["New text for estimation.", "Duplicate path text."],
                "file_sources": ["new.md", "already.md"],
                "llm_input_price_per_million": 2.0,
                "llm_cached_input_price_per_million": 0.5,
                "embedding_price_per_million": 0.1,
            },
        )
        assert resp_priced.status_code == 200
        body_priced = resp_priced.json()
        totals = body_priced["totals"]
        cost = body_priced["estimated_cost"]
        assert cost is not None

        uncached_tokens = (
            totals["extraction_input_tokens"] - totals["cacheable_prompt_tokens"]
        )
        expected_uncached = (uncached_tokens / 1_000_000) * 2.0
        expected_cached = (totals["cacheable_prompt_tokens"] / 1_000_000) * 0.5
        expected_embedding = (totals["embedding_tokens"] / 1_000_000) * 0.1
        assert cost["llm_uncached_input_cost"] == pytest.approx(expected_uncached)
        assert cost["llm_cached_input_cost"] == pytest.approx(expected_cached)
        assert cost["llm_input_cost"] == pytest.approx(
            expected_uncached + expected_cached
        )
        assert cost["embedding_cost"] == pytest.approx(expected_embedding)
        assert cost["total_cost"] == pytest.approx(
            expected_uncached + expected_cached + expected_embedding
        )

        # 3. Zero prices are valid and produce 0.0 total_cost.
        resp_zero = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["Zero price check."],
                "llm_input_price_per_million": 0,
                "embedding_price_per_million": 0.0,
            },
        )
        assert resp_zero.status_code == 200
        assert resp_zero.json()["estimated_cost"]["total_cost"] == 0.0

        assert models.llm_calls == []
        assert models.embedding_calls == []
        assert dict(rag.doc_status._data) == before_status
        assert dict(rag.full_docs._data) == before_full_docs
    finally:
        asyncio.run(rag.finalize_storages())


@pytest.mark.parametrize(
    "chunking,expected_strategy",
    [
        (None, "fixed_token"),
        (
            {
                "strategy": "fixed_token",
                "params": {"chunk_token_size": 70, "chunk_overlap_token_size": 5},
            },
            "fixed_token",
        ),
        (
            {
                "strategy": "recursive_character",
                "params": {
                    "chunk_token_size": 70,
                    "chunk_overlap_token_size": 5,
                    "separators": ["\n\n", " "],
                },
            },
            "recursive_character",
        ),
    ],
    ids=["default_fixed", "explicit_fixed", "recursive_character"],
)
def test_estimate_endpoint_supported_chunking_strategies(
    tmp_path: Path, chunking: dict | None, expected_strategy: str
):
    client, rag, models = _make_route_client(tmp_path)
    try:
        payload: dict = {"texts": [" ".join(f"w{i}" for i in range(90))]}
        if chunking is not None:
            payload["chunking"] = chunking
        resp = client.post("/documents/estimate", headers=_HEADERS, json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["chunking_strategy"] == expected_strategy
        assert data["totals"]["chunk_count"] >= 1
        assert models.llm_calls == []
        assert models.embedding_calls == []
    finally:
        asyncio.run(rag.finalize_storages())


@pytest.mark.parametrize(
    "chunking,with_custom_cb",
    [
        ({"strategy": "semantic_vector", "params": {"buffer_size": 2}}, False),
        ({"strategy": "paragraph_semantic"}, False),
        ({"strategy": "custom", "params": {"chunk_token_size": 200}}, False),
        ({"strategy": "custom", "params": {"chunk_token_size": 200}}, True),
        ({"strategy": "nonexistent"}, False),
        # Inherited overlap is 100 in this fixture, so size 80 fails overlap < size.
        ({"strategy": "fixed_token", "params": {"chunk_token_size": 80}}, False),
        ({"strategy": "fixed_token", "params": {"chunk_token_size": 32}}, False),
    ],
    ids=[
        "semantic_vector",
        "paragraph_semantic",
        "custom_without_cb",
        "custom_with_cb",
        "unknown_strategy",
        "size_below_inherited_overlap",
        "size_below_min",
    ],
)
def test_estimate_endpoint_rejects_unsupported_and_invalid_chunking(
    tmp_path: Path, chunking: dict, with_custom_cb: bool
):
    custom_cb = (lambda *args, **kwargs: []) if with_custom_cb else None
    client, rag, models = _make_route_client(
        tmp_path,
        chunk_token_size=400,
        chunk_overlap_token_size=100,
        chunking_func=custom_cb,
    )
    try:
        resp = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={"texts": ["Sample text."], "chunking": chunking},
        )
        assert resp.status_code == 422
        detail = str(resp.json().get("detail", "")).lower()
        assert "traceback" not in detail
        assert models.llm_calls == []
        assert models.embedding_calls == []
    finally:
        asyncio.run(rag.finalize_storages())


@pytest.mark.parametrize(
    "payload",
    [
        {"texts": ["hello"], "llm_input_price_per_million": -0.01},
        {"texts": ["hello"], "embedding_price_per_million": -1.0},
        {"texts": ["hello"], "llm_input_price_per_million": float("nan")},
        {"texts": ["hello"], "llm_input_price_per_million": float("inf")},
        {"texts": ["hello"], "embedding_price_per_million": float("-inf")},
        {"texts": ["hello"], "llm_input_price_per_million": True},
        {"texts": ["hello"], "llm_input_price_per_million": "1.5"},
        {"texts": ["hello"], "llm_cached_input_price_per_million": 0.25},
        {"texts": ["hello", "world"], "file_sources": ["only-one.md"]},
        {"texts": ["   "]},
    ],
    ids=[
        "negative_llm_price",
        "negative_embedding_price",
        "nan_llm_price",
        "inf_llm_price",
        "neg_inf_embedding_price",
        "bool_price",
        "string_price",
        "cached_price_without_input_price",
        "mismatched_file_sources",
        "whitespace_text",
    ],
)
def test_estimate_endpoint_rejects_invalid_prices_and_request_shapes(
    tmp_path: Path, payload: dict
):
    client, rag, models = _make_route_client(tmp_path)
    try:
        resp = client.post(
            "/documents/estimate",
            headers={**_HEADERS, "Content-Type": "application/json"},
            content=json.dumps(payload, allow_nan=True),
        )
        assert resp.status_code == 422
        assert "detail" in resp.json()
        assert models.llm_calls == []
        assert models.embedding_calls == []
    finally:
        asyncio.run(rag.finalize_storages())


def test_estimate_endpoint_requires_auth(tmp_path: Path):
    client, rag, models = _make_route_client(tmp_path)
    try:
        resp = client.post("/documents/estimate", json={"texts": ["hello"]})
        assert resp.status_code in (401, 403)
        assert models.llm_calls == []
        assert models.embedding_calls == []
    finally:
        asyncio.run(rag.finalize_storages())
