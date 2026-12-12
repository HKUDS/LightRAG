"""``_get_vector_context`` must not turn a backend query failure into a
confident "zero relevant chunks" answer.

Regression for a swallow-vs-raise fix: the function used to wrap
``chunks_vdb.query()`` in a broad ``except Exception: return []``, so any
vector-store error (timeout, connection reset, embedding failure) looked
identical to "nothing relevant found" -- both to ``naive_query`` and to the
mix-mode branch in ``_perform_kg_search``, where it silently dropped the
vector-search leg while KG results kept flowing. This mirrors the contract
``_get_node_data``/``_get_edge_data`` already follow: no try/except around
the vdb query, so a real failure propagates instead of being swallowed.

With ``doc_ids`` the filter is handed to the store, and a row the store returns
from outside the selection is dropped and logged, never answered from.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.base import QueryParam
from lightrag.operate import _get_vector_context

pytestmark = pytest.mark.offline


class _FailingVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *args, **kwargs):
        raise RuntimeError("vector backend unavailable")


class _EmptyVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *args, **kwargs):
        return []


class _HitVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *args, **kwargs):
        self.kwargs = kwargs
        return [{"content": "hello", "id": "chunk-1", "file_path": "a.txt"}]


async def test_get_vector_context_propagates_backend_error():
    """A transport/backend failure must raise, not be reported as no-results."""
    with pytest.raises(RuntimeError, match="vector backend unavailable"):
        await _get_vector_context(
            "query", _FailingVDB(), QueryParam(), query_embedding=[0.1]
        )


async def test_get_vector_context_confirmed_empty_returns_empty_list():
    """Genuinely zero hits stay a plain empty list, not an error."""
    result = await _get_vector_context(
        "query", _EmptyVDB(), QueryParam(), query_embedding=[0.1]
    )
    assert result == []


async def test_get_vector_context_happy_path_unaffected():
    vdb = _HitVDB()
    result = await _get_vector_context(
        "query", vdb, QueryParam(), query_embedding=[0.1]
    )
    assert len(result) == 1
    assert result[0]["content"] == "hello"
    assert result[0]["chunk_id"] == "chunk-1"
    assert "doc_ids" not in vdb.kwargs  # an unfiltered search stays unfiltered


async def test_the_chunk_search_is_filtered_in_the_store_and_a_leak_is_dropped(
    lightrag_log_records,
):
    rows = [
        {"id": "c1", "content": "one", "file_path": "a.md", "full_doc_id": "doc-a"},
        {"id": "c2", "content": "two", "file_path": "x.md", "full_doc_id": "doc-x"},
        {"id": "c3", "content": "three", "file_path": "b.md"},  # no full_doc_id
    ]
    vdb = SimpleNamespace(
        cosine_better_than_threshold=0.2, query=AsyncMock(return_value=rows)
    )

    got = await _get_vector_context(
        "q", vdb, QueryParam(mode="naive", chunk_top_k=7), None, doc_ids=("doc-a",)
    )

    assert [c["chunk_id"] for c in got] == ["c1"]
    assert vdb.query.await_args.kwargs == {
        "top_k": 7,
        "query_embedding": None,
        "doc_ids": ("doc-a",),
    }
    errors = [r.getMessage() for r in lightrag_log_records if r.levelname == "ERROR"]
    assert any(
        "2 chunk(s) outside doc_ids" in m and "c2" in m and "c3" in m for m in errors
    )
