"""Regression tests for validation at the query rerank boundary."""

import pytest

from lightrag.base import QueryParam
from lightrag.utils import apply_rerank_if_enabled, process_chunks_unified

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "rerank_results",
    [
        [{"index": True, "relevance_score": 0.9}],
        [{}, {"relevance_score": 0.99}],
        [{"content": "second", "rerank_score": "high"}],
    ],
    ids=["boolean-index", "no-usable-records", "non-numeric-legacy-score"],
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
        {"content": "first", "rerank_score": True},
    ],
    ids=[
        "null",
        "no-index-no-text",
        "invalid-index-with-echoed-text",
        "bad-legacy-score",
    ],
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


@pytest.mark.parametrize(
    "rerank_results",
    [
        # Keep the highest score for a repeated index, even if it comes later.
        [
            {"index": 0, "relevance_score": 0.3},
            {"index": 1, "relevance_score": 0.78},
            # A document row after an indexed one must not end the indexed format.
            {"content": "second"},
            {"index": 0, "relevance_score": 0.99},
            {"index": 0, "relevance_score": 0.85},
        ],
        # A bad score must not consume the second slot or break the cutoff.
        [
            {"content": "first", "rerank_score": "0.99"},
            {"content": "bad", "rerank_score": float("inf")},
            {"content": "second", "rerank_score": 0.78},
        ],
    ],
    ids=["duplicate-index", "legacy-scores"],
)
@pytest.mark.asyncio
async def test_only_usable_results_take_chunk_top_k_slots(rerank_results):
    async def rerank_func(**_kwargs):
        return rerank_results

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


@pytest.mark.parametrize("top_n", [None, 2])
@pytest.mark.asyncio
async def test_results_are_sorted_by_score_not_provider_order(top_n):
    """Callers (chunk_top_k truncation) slice the returned list positionally,
    so it must be sorted by relevance_score descending regardless of what
    order the provider returned results in."""

    async def rerank_func(**_kwargs):
        return [
            {"index": 0, "relevance_score": 0.1},
            # The provider returned the later of two tied hits first.
            {"index": 3, "relevance_score": 0.5},
            {"index": 1, "relevance_score": 0.9},
            {"index": 2, "relevance_score": 0.5},
        ]

    documents = [{"content": text} for text in ("low", "high", "mid", "tied")]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
        top_n=top_n,
    )

    assert [d["content"] for d in result] == ["high", "mid", "tied", "low"][:top_n]
    assert [d["rerank_score"] for d in result] == [0.9, 0.5, 0.5, 0.1][:top_n]


_MALFORMED_INDEXED_ROW = {
    "index": True,
    "relevance_score": 1.0,
    "content": "echoed text",
}


@pytest.mark.parametrize(
    ("leading", "metadata_at", "trailing"),
    [
        ({}, 1, {"index": 0, "relevance_score": 0.99}),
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
        # A null score means unscored: the row keeps its rank.
        {"content": "rewritten text", "rerank_score": None},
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
    assert result == [
        {**unique, **legacy_results[0]},
        legacy_results[1],
        {"content": "rewritten text"},
        *legacy_results[3:],
    ]


@pytest.mark.parametrize(
    ("top_n", "expected_calls"), [(-1, []), (0, [0])], ids=["negative", "zero"]
)
@pytest.mark.asyncio
async def test_non_positive_top_n_with_legacy_documents(top_n, expected_calls):
    """Negative limits bypass the reranker. Zero is a valid limit."""
    calls = []

    async def rerank_func(**kwargs):
        calls.append(kwargs.get("top_n"))
        return [{"content": "b"}, {"content": "a"}]

    documents = [{"content": "a"}, {"content": "b"}]

    result = await apply_rerank_if_enabled(
        query="query",
        retrieved_docs=documents,
        global_config={"rerank_model_func": rerank_func},
        top_n=top_n,
    )

    assert result == (documents if top_n < 0 else [])
    assert calls == expected_calls
