"""Opt-in Maximal Marginal Relevance (``QueryParam.mmr_lambda``) chunk selection
in ``process_chunks_unified``.

The vectors are chosen so every outcome differs: c2 is an exact duplicate of
c1, c3 and c4 are as relevant as (or close to) c1 but point elsewhere, and c5
is barely relevant. Relevance alone keeps c1, c2, c3; MMR keeps c1 and skips
its duplicate.
"""

from __future__ import annotations

import pytest

from lightrag.base import QueryParam
from lightrag.utils import Tokenizer, TokenizerInterface, process_chunks_unified

pytestmark = pytest.mark.offline

QUERY_VECTOR = [1.0, 0.0, 0.0, 0.0]
VECTORS = {
    "c1": [0.9, 0.436, 0.0, 0.0],  # relevance 0.9
    "c2": [0.9, 0.436, 0.0, 0.0],  # duplicate of c1
    "c3": [0.9, -0.436, 0.0, 0.0],  # relevance 0.9, similarity to c1 0.62
    "c4": [0.8, 0.0, 0.6, 0.0],  # relevance 0.8, similarity to c1 0.72
    "c5": [0.2, 0.0, 0.0, 0.98],  # relevance 0.2
}
ORDER = ["c1", "c2", "c3", "c4", "c5"]


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [0] * len(content)

    def decode(self, tokens: list[int]) -> str:
        return "x" * len(tokens)


class _ChunksVDB:
    def __init__(self, vectors=VECTORS):
        self.vectors = vectors
        self.embedded: list[list[str]] = []

    async def get_vectors_by_ids(self, ids):
        return {i: list(self.vectors[i]) for i in ids if i in self.vectors}

    async def embedding_func(self, texts, **_kwargs):
        self.embedded.append(list(texts))
        return [QUERY_VECTOR for _ in texts]


def _chunks(order):
    return [{"content": f"text {cid}", "chunk_id": cid} for cid in order]


async def _run(
    *,
    mmr_lambda,
    order=ORDER,
    vdb=None,
    query_embedding=None,
    rerank_scores=None,
    diagnostics=None,
):
    config = {"tokenizer": Tokenizer("char", _CharTokenizer())}
    rerank_calls: list[int | None] = []
    if rerank_scores is not None:

        async def rerank(query, documents, top_n=None):
            rerank_calls.append(top_n)
            ranked = sorted(range(len(documents)), key=lambda i: -rerank_scores[i])
            return [
                {"index": i, "relevance_score": rerank_scores[i]}
                for i in ranked[:top_n]
            ]

        config["rerank_model_func"] = rerank
        config["min_rerank_score"] = 0.0
    outcome: dict = {}
    result = await process_chunks_unified(
        query="q",
        unique_chunks=_chunks(order),
        query_param=QueryParam(
            enable_rerank=rerank_scores is not None,
            chunk_top_k=3,
            mmr_lambda=mmr_lambda,
        ),
        global_config=config,
        chunk_token_limit=10_000,
        rerank_outcome=outcome,
        diagnostics=diagnostics,
        chunks_vdb=vdb if vdb is not None else _ChunksVDB(),
        query_embedding=query_embedding,
    )
    return [c["chunk_id"] for c in result], outcome, rerank_calls


async def test_without_mmr_lambda_the_relevance_cut_keeps_the_duplicate():
    vdb = _ChunksVDB()
    ids, outcome, _ = await _run(mmr_lambda=None, vdb=vdb)
    assert ids == ["c1", "c2", "c3"]
    assert outcome["mmr_applied"] is False
    assert vdb.embedded == []  # MMR off costs nothing


@pytest.mark.parametrize("precomputed", [True, False], ids=["reused", "embedded"])
async def test_mmr_skips_the_duplicate_and_records_its_stage(precomputed):
    vdb = _ChunksVDB()
    diagnostics: dict = {}
    ids, outcome, _ = await _run(
        mmr_lambda=0.5,
        vdb=vdb,
        query_embedding=QUERY_VECTOR if precomputed else None,
        diagnostics=diagnostics,
    )
    assert ids == ["c1", "c3", "c4"]
    assert outcome["mmr_applied"] is True
    assert diagnostics["stages"]["after_mmr"] == ["c1", "c3", "c4"]
    # A query embedding the caller already has is not computed again.
    assert vdb.embedded == ([] if precomputed else [["q"]])


async def test_mmr_lambda_one_is_a_stable_sort_by_relevance():
    # Retrieval order puts the weakest chunks first; relevance ties (c1, c2,
    # c3 at 0.9) keep their input order.
    ids, outcome, _ = await _run(mmr_lambda=1.0, order=["c5", "c4", "c3", "c1", "c2"])
    assert ids == ["c3", "c1", "c2"]
    assert outcome["mmr_applied"] is True


async def test_mmr_uses_rerank_scores_and_the_whole_reranked_pool():
    # The reranker prefers c2 over c1 and c5 over c3/c4.
    ids, outcome, rerank_calls = await _run(
        mmr_lambda=0.5, rerank_scores=[0.9, 0.95, 0.6, 0.6, 0.65]
    )
    # Not cut to chunk_top_k=3 first, or MMR would have nothing to choose.
    assert rerank_calls == [5]
    assert outcome == {"applied": True, "mmr_applied": True}
    assert ids == ["c2", "c5", "c3"]


async def test_a_missing_vector_falls_back_to_the_relevance_cut(lightrag_log_records):
    vdb = _ChunksVDB({k: v for k, v in VECTORS.items() if k != "c4"})
    ids, outcome, _ = await _run(mmr_lambda=0.5, vdb=vdb)
    assert ids == ["c1", "c2", "c3"]
    assert outcome["mmr_applied"] is False
    assert any(
        "MMR chunk selection" in r.getMessage() and "['c4']" in r.getMessage()
        for r in lightrag_log_records
    )
