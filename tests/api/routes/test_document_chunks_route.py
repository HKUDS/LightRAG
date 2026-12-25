"""``GET /documents/{doc_id}/chunks``: status codes and paging validation."""

import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

from lightrag.types import DocumentChunk, DocumentChunks  # noqa: E402

pytestmark = pytest.mark.offline

_calls: list[tuple[str, int, int]] = []


async def _fake_aget_document_chunks(doc_id, offset=0, limit=50):
    _calls.append((doc_id, offset, limit))
    if doc_id != "doc-1":
        return None
    return DocumentChunks(
        doc_id=doc_id,
        status="processed",
        file_path="guide.md",
        chunks_count=9,
        total=9,
        offset=offset,
        limit=limit,
        chunks=[
            DocumentChunk(
                chunk_id="c-4",
                chunk_order_index=4,
                tokens=12,
                content="Body.",
                entity_names=["Alice"],
                relation_pairs=None,
            )
        ],
    )


_app = FastAPI()
_app.include_router(
    _document_routes.create_document_routes(
        SimpleNamespace(aget_document_chunks=_fake_aget_document_chunks),
        SimpleNamespace(),
        api_key="test-key",
    )
)
_client = TestClient(_app)
_headers = {"X-API-Key": "test-key"}


@pytest.fixture(autouse=True)
def _reset_calls():
    _calls.clear()


def test_returns_the_page_and_404_for_an_unknown_document():
    response = _client.get(
        "/documents/doc-1/chunks", params={"offset": 4, "limit": 3}, headers=_headers
    )
    assert response.status_code == 200
    payload = response.json()
    assert (payload["total"], payload["offset"], payload["limit"]) == (9, 4, 3)
    chunk = payload["chunks"][0]
    assert (chunk["chunk_id"], chunk["entity_names"], chunk["relation_pairs"]) == (
        "c-4",
        ["Alice"],
        None,
    )

    response = _client.get("/documents/doc-404/chunks", headers=_headers)
    assert response.status_code == 404
    assert _calls == [("doc-1", 4, 3), ("doc-404", 0, 50)]


@pytest.mark.parametrize(
    "params",
    [
        {"limit": _document_routes.DOCUMENT_CHUNKS_MAX_LIMIT + 1},
        {"limit": 0},
        {"offset": -1},
    ],
)
def test_rejects_out_of_range_paging_before_reading(params):
    response = _client.get("/documents/doc-1/chunks", params=params, headers=_headers)
    assert response.status_code == 422
    assert _calls == []
