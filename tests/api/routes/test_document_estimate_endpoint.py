"""Tests for ``POST /documents/estimate``."""

import importlib
import sys
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_dr = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

create_document_routes = _dr.create_document_routes

pytestmark = pytest.mark.offline

_HEADERS = {"X-API-Key": "test-key"}


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


async def _forbidden_embedding(texts: list[str]) -> np.ndarray:
    raise AssertionError("estimate must not call the embedding model")


async def _forbidden_llm(*args, **kwargs) -> str:
    raise AssertionError("estimate must not call the LLM")


async def _build_client(tmp_path):
    rag = LightRAG(
        working_dir=str(tmp_path / "estimate_route"),
        workspace=f"estimate_route_{uuid4().hex[:8]}",
        llm_model_func=_forbidden_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=8192,
            func=_forbidden_embedding,
        ),
        tokenizer=Tokenizer("char-tokenizer", _CharTokenizer()),
    )
    await rag.initialize_storages()
    app = FastAPI()
    app.include_router(
        create_document_routes(rag, SimpleNamespace(), api_key="test-key")
    )
    return rag, TestClient(app)


@pytest.mark.asyncio
async def test_estimate_endpoint_matches_chunking_and_reports_cost(tmp_path):
    """New: no existing route test covers POST /documents/estimate; mirrors
    test_document_routes_chunking's route-forwarding coverage."""
    rag, client = await _build_client(tmp_path)
    try:
        response = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["abcdefghij " * 25],
                "file_sources": ["estimate.txt"],
                "chunking": {
                    "strategy": "fixed_token",
                    "params": {
                        "chunk_token_size": 100,
                        "chunk_overlap_token_size": 0,
                    },
                },
                "llm_input_price_per_million": 2.0,
                "embedding_price_per_million": 0.5,
            },
        )
        assert response.status_code == 200
        body = response.json()
        doc = body["documents"][0]
        assert doc["file_path"] == "estimate.txt"
        assert doc["chunk_count"] >= 3
        assert doc["max_chunk_tokens"] <= 100
        assert (
            body["total"]["extraction_input_tokens"] == doc["extraction_input_tokens"]
        )

        expected_extraction = doc["extraction_input_tokens"] * 2.0 / 1_000_000
        expected_embedding = doc["embedding_tokens"] * 0.5 / 1_000_000
        cost = body["estimated_cost"]
        assert cost["extraction_input_cost"] == pytest.approx(expected_extraction)
        assert cost["embedding_cost"] == pytest.approx(expected_embedding)
        assert cost["total_cost"] == pytest.approx(
            expected_extraction + expected_embedding
        )
        assert any("not estimated" in note for note in body["notes"])
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_estimate_endpoint_rejects_unsupported_and_invalid_chunking(tmp_path):
    """New: sibling of test_document_routes_chunking's synchronous-422 cases;
    adds the endpoint's unsupported-strategy refusal."""
    rag, client = await _build_client(tmp_path)
    try:
        unsupported = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["hello"],
                "file_sources": ["a.txt"],
                "chunking": {"strategy": "paragraph_semantic"},
            },
        )
        assert unsupported.status_code == 422
        assert "fixed_token" in unsupported.json()["detail"]

        semantic = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["hello"],
                "file_sources": ["a.txt"],
                "chunking": {"strategy": "semantic_vector"},
            },
        )
        assert semantic.status_code == 422

        invalid = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={
                "texts": ["hello"],
                "file_sources": ["a.txt"],
                "chunking": {
                    "strategy": "fixed_token",
                    "params": {
                        "chunk_token_size": 70,
                        "chunk_overlap_token_size": 100,
                    },
                },
            },
        )
        assert invalid.status_code == 422

        missing_sources = client.post(
            "/documents/estimate",
            headers=_HEADERS,
            json={"texts": ["hello"]},
        )
        assert missing_sources.status_code == 400
    finally:
        await rag.finalize_storages()
