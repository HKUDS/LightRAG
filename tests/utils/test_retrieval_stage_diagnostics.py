"""Opt-in chunk-ID snapshots recorded by ``process_chunks_unified``.

A caller that passes ``diagnostics`` learns which chunk IDs survived each
stage of the same call. Without it nothing is recorded and the result is the
same as before.
"""

from __future__ import annotations

import pytest

from lightrag.base import QueryParam
from lightrag.utils import Tokenizer, TokenizerInterface, process_chunks_unified

pytestmark = pytest.mark.offline


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [0] * len(content)

    def decode(self, tokens: list[int]) -> str:
        return "x" * len(tokens)


def _chunks(n: int) -> list[dict]:
    return [
        {"content": f"{i}" * 10, "file_path": f"{i}.md", "chunk_id": f"c{i}"}
        for i in range(1, n + 1)
    ]


def _stub_reranker(scores: list[float]):
    """A reranker that scores document ``i`` as ``scores[i]`` and honours ``top_n``."""

    async def rerank(query, documents, top_n=None):
        ranked = sorted(range(len(documents)), key=lambda i: -scores[i])
        if top_n is not None:
            ranked = ranked[:top_n]
        return [{"index": i, "relevance_score": scores[i]} for i in ranked]

    return rerank


async def _run(
    diagnostics,
    *,
    n=6,
    top_k=40,
    chunk_top_k=3,
    token_limit=10_000,
    scores=None,
    min_rerank_score=0.5,
):
    config = {"tokenizer": Tokenizer("char", _CharTokenizer())}
    if scores is not None:
        config["rerank_model_func"] = _stub_reranker(scores)
        config["min_rerank_score"] = min_rerank_score
    return await process_chunks_unified(
        query="q",
        unique_chunks=_chunks(n),
        query_param=QueryParam(
            enable_rerank=scores is not None, top_k=top_k, chunk_top_k=chunk_top_k
        ),
        global_config=config,
        chunk_token_limit=token_limit,
        diagnostics=diagnostics,
    )


ALL = ["c1", "c2", "c3", "c4", "c5", "c6"]
TOP3 = ["c1", "c2", "c3"]
# The reranker's picks are deliberately not a prefix of the merged order, so a
# snapshot taken before reranking cannot pass for one taken after it.
HIGH = [0.51, 0.8, 0.55, 0.9, 0.6, 0.7]
RERANKED_TOP3 = ["c4", "c2", "c6"]

CASES = {
    # A graph-only context merges no chunks. The merge still ran, so it is an
    # empty list: a lone empty final_context would mean a token-budget failure.
    "nothing_merged": ({"n": 0}, {"merged": []}),
    # Without a reranker the chunk_top_k cut is its own step after after_rerank.
    "top_k_cut_without_reranker": (
        {},
        {
            "merged": ALL,
            "after_rerank": ALL,
            "after_top_k": TOP3,
            "after_token_truncation": TOP3,
        },
    ),
    # QueryParam: chunk_top_k=None "defaults to top_k value", so the same cut.
    "none_is_top_k_without_reranker": (
        {"top_k": 3, "chunk_top_k": None},
        {
            "merged": ALL,
            "after_rerank": ALL,
            "after_top_k": TOP3,
            "after_token_truncation": TOP3,
        },
    ),
    # Ran and kept nothing: an empty list, not a missing key.
    "token_budget_cut": (
        {"token_limit": 1},
        {
            "merged": ALL,
            "after_rerank": ALL,
            "after_top_k": TOP3,
            "after_token_truncation": [],
        },
    ),
    # The reranker applies top_n=chunk_top_k itself, so the cut shows up in
    # after_rerank_top_n, and after_rerank (score filter) loses nothing more.
    "top_k_cut_inside_reranker": (
        {"scores": HIGH},
        {
            "merged": ALL,
            "after_rerank_top_n": RERANKED_TOP3,
            "after_rerank": RERANKED_TOP3,
            "after_top_k": RERANKED_TOP3,
            "after_token_truncation": RERANKED_TOP3,
        },
    ),
    # chunk_top_k=None asks the reranker for top_k, not every merged chunk.
    "none_is_top_k_inside_reranker": (
        {"top_k": 3, "chunk_top_k": None, "scores": HIGH},
        {
            "merged": ALL,
            "after_rerank_top_n": RERANKED_TOP3,
            "after_rerank": RERANKED_TOP3,
            "after_top_k": RERANKED_TOP3,
            "after_token_truncation": RERANKED_TOP3,
        },
    ),
    # c3 is inside top_n but below min_rerank_score: only the score filter
    # removes it, so it is in after_rerank_top_n and not in after_rerank.
    "score_filter_after_reranker": (
        {"scores": [0.1, 0.8, 0.2, 0.1, 0.9, 0.1], "min_rerank_score": 0.5},
        {
            "merged": ALL,
            "after_rerank_top_n": ["c5", "c2", "c3"],
            "after_rerank": ["c5", "c2"],
            "after_top_k": ["c5", "c2"],
            "after_token_truncation": ["c5", "c2"],
        },
    ),
    # The score filter empties the list: later stages are not reached.
    "score_filter_empties_everything": (
        {"scores": [0.1] * 6, "min_rerank_score": 0.5},
        {"merged": ALL, "after_rerank_top_n": TOP3, "after_rerank": []},
    ),
}


@pytest.mark.parametrize(("kwargs", "expected"), CASES.values(), ids=list(CASES.keys()))
async def test_each_stage_records_its_own_survivors(kwargs, expected):
    diagnostics: dict = {}
    result = await _run(diagnostics, **kwargs)
    assert diagnostics.get("stages") == expected
    last = list(expected.values())[-1]
    assert [c["chunk_id"] for c in result] == last
    # Recording must not change what the call returns.
    assert result == await _run(None, **kwargs)
