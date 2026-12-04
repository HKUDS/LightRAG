"""Regression tests for validation at the query rerank boundary."""

import pytest

from lightrag.base import QueryParam
from lightrag.utils import apply_rerank_if_enabled, process_chunks_unified
from tests.llm.test_process_chunks_unified_two_stage_truncation import (
    _RecordingChunksDB,
    _doc_rows,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "rerank_results",
    [[{"index": True, "relevance_score": 0.9}], [{}, {"relevance_score": 0.99}]],
    ids=["boolean-index", "no-usable-records"],
)
@pytest.mark.asyncio
async def test_malformed_results_fall_back_to_the_original_documents(rerank_results):
    async def rerank_func(**_kwargs):
        return rerank_results

    documents = [{"content": "first"}, {"content": "second"}]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
    )

    assert result == documents


@pytest.mark.parametrize(
    "malformed",
    [None, {"content": None, "relevance_score": 0.99}],
    ids=["null", "no-index-no-text"],
)
@pytest.mark.asyncio
async def test_valid_results_survive_malformed_items(malformed):
    async def rerank_func(**_kwargs):
        return [
            malformed,
            {"index": 1, "relevance_score": "0.8"},
            {"index": 0},
        ]

    documents = [{"content": "first"}, {"content": "second"}]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
    )

    assert result == [{"content": "second", "rerank_score": 0.8}]


@pytest.mark.asyncio
async def test_duplicate_index_keeps_its_best_score_and_one_chunk_top_k_slot():
    """A repeated index must take one chunk_top_k slot, with its highest score
    even when a lower one comes first: keeping the first would sort the
    document down and let min_rerank_score drop it."""

    async def rerank_func(**_kwargs):
        return [
            {"index": 0, "relevance_score": 0.3},
            {"index": 1, "relevance_score": 0.78},
            {"index": 0, "relevance_score": 0.99},
            {"index": 0, "relevance_score": 0.85},
        ]

    result = await process_chunks_unified(
        query="query",
        unique_chunks=[{"content": "first"}, {"content": "second"}],
        query_param=QueryParam(enable_rerank=True, chunk_top_k=2),
        global_config={"rerank_model_func": rerank_func},
    )

    assert result == [
        {"content": "first", "rerank_score": 0.99, "id": "DC1"},
        {"content": "second", "rerank_score": 0.78, "id": "DC2"},
    ]


@pytest.mark.asyncio
async def test_results_are_sorted_by_score_not_provider_order():
    """Callers (chunk_top_k truncation) slice the returned list positionally,
    so it must be sorted by relevance_score descending regardless of what
    order the provider returned results in."""

    async def rerank_func(**_kwargs):
        return [
            {"index": 0, "relevance_score": 0.1},
            {"index": 1, "relevance_score": 0.9},
            {"index": 2, "relevance_score": 0.5},
        ]

    documents = [{"content": "low"}, {"content": "high"}, {"content": "mid"}]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
    )

    assert [d["content"] for d in result] == ["high", "mid", "low"]
    assert [d["rerank_score"] for d in result] == [0.9, 0.5, 0.1]


@pytest.mark.asyncio
async def test_legacy_documents_are_not_inferred_from_later_index_metadata():
    legacy_results = [
        {"content": "ranked first"},
        {"content": "ranked second", "index": "source-index"},
    ]

    async def rerank_func(**_kwargs):
        return [{}, *legacy_results, {"relevance_score": 0.99}]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=[{"content": "original"}],
        global_config={"rerank_model_func": rerank_func},
    )

    assert result == legacy_results


@pytest.mark.asyncio
async def test_negative_top_n_keeps_original_documents_without_calling_rerank():
    """A negative top_n must not reach a custom rerank function, whose legacy
    result format would otherwise be sliced with it and silently lose the
    last-ranked documents."""
    calls = []

    async def rerank_func(**kwargs):
        calls.append(kwargs)
        return [{"content": "b"}, {"content": "a"}]

    documents = [{"content": "a"}, {"content": "b"}]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
        top_n=-1,
    )

    assert result == documents
    assert calls == []


@pytest.mark.asyncio
async def test_neighbors_survive_rerank_score_filter_and_hard_cap():
    """Expansion enters AFTER rerank + min_score + chunk_top_k (step 3.5).

    The stubbed reranker must see only the seeds; the chunk the 0.5 cutoff
    dropped re-enters as its surviving neighbor's adjacent context (unscored,
    unfiltered), and the appended window is not subject to chunk_top_k=1.
    """
    rows = _doc_rows("docA", 4)
    db = _RecordingChunksDB(rows)
    calls = []

    async def rerank_func(**kwargs):
        calls.append(kwargs)
        return [
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.2},
            {"index": 2, "relevance_score": 0.8},
        ]

    seeds = [
        {
            "content": f"docA segment {order}",
            "file_path": "reports/alpha.md",
            "chunk_id": f"docA-chunk-{order:03d}",
        }
        for order in range(3)
    ]
    rerank_outcome: dict = {}

    result = await process_chunks_unified(
        query="query",
        unique_chunks=seeds,
        query_param=QueryParam(
            enable_rerank=True, chunk_top_k=1, chunk_expand_neighbors=1
        ),
        global_config={"rerank_model_func": rerank_func, "min_rerank_score": 0.5},
        rerank_outcome=rerank_outcome,
        text_chunks_db=db,
    )

    # The stub actually ran, once, on the three seed contents -- never on a
    # neighbor. (Record-and-assert, not raise: _rerank_documents swallows
    # exceptions from the provider call.)
    assert len(calls) == 1
    assert calls[0]["documents"] == [f"docA segment {order}" for order in range(3)]
    assert calls[0]["top_n"] == 1
    assert rerank_outcome["applied"] is True
    # Seed 0 (0.9) survived the filter and the cap; seed 1 (0.2) was filtered
    # and seed 2 (0.8) cap-cut -- yet order 1 is fetched as seed 0's neighbor.
    assert [c["chunk_id"] for c in result] == ["docA-chunk-000", "docA-chunk-001"]
    assert result[0]["rerank_score"] == 0.9
    assert "rerank_score" not in result[1]
    assert result[1]["content"] == "docA segment 1"
    # Recovery saw the POST-cap seed list only: expansion ran after the cap.
    assert db.batches == [["docA-chunk-000"], ["docA-chunk-001"]]
