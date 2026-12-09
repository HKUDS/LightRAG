"""Regression tests for validation at the query rerank boundary."""

import pytest

from lightrag.base import QueryParam
from lightrag.utils import apply_rerank_if_enabled, process_chunks_unified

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
    [
        None,
        {"content": None, "relevance_score": 0.99},
        {"index": True, "relevance_score": 0.9, "content": "echoed text"},
    ],
    ids=["null", "no-index-no-text", "invalid-index-with-echoed-text"],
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


_MALFORMED_INDEXED_ROW = {
    "index": True,
    "relevance_score": 1.0,
    "content": "echoed text",
}


@pytest.mark.parametrize(
    ("leading", "metadata_at", "trailing"),
    [
        ({}, 1, {"relevance_score": 0.99}),
        ({}, 0, {"relevance_score": 0.99}),
        (_MALFORMED_INDEXED_ROW, 1, {"relevance_score": 0.99}),
        ({}, 1, _MALFORMED_INDEXED_ROW),
    ],
    ids=[
        "later-source-index",
        "first-source-index",
        "malformed-indexed-row",
        "malformed-indexed-row-after-documents",
    ],
)
@pytest.mark.asyncio
async def test_legacy_documents_keep_their_order_with_index_metadata(
    leading, metadata_at, trailing
):
    unique = {
        "content": "ranked first",
        "file_path": "manual.md",
        "chunk_id": "chunk-manual",
        "content_headings": "Storage",
    }
    documents = [
        {"content": "ranked second", "file_path": "a.md"},
        unique,
        {"content": "ranked second", "file_path": "b.md"},
        {"content": "attributed", "chunk_id": "chunk-source", "file_path": "source.md"},
        {
            "content": "relabelled",
            "chunk_id": "chunk-source-2",
            "file_path": "same.md",
            "content_headings": "Dropped",
        },
    ]
    legacy_results = [
        # A field the provider supplies wins over the recovered chunk's.
        {"content": "ranked first", "content_headings": "Provider"},
        {"content": "ranked second"},
        {"content": "rewritten text"},
        # Either identifier disagreeing with the chunk keeps the row as sent.
        {"content": "attributed", "file_path": "provider.md"},
        {"content": "relabelled", "chunk_id": "chunk-provider", "file_path": "same.md"},
    ]
    legacy_results[metadata_at]["index"] = "source-index"

    async def rerank_func(**kwargs):
        # Sorting the received list in place must not shift the provenance.
        kwargs["documents"].reverse()
        return [leading, *legacy_results, trailing]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
    )

    # Only the first row has an unambiguous, consistent original source.
    assert result == [{**unique, **legacy_results[0]}, *legacy_results[1:]]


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
