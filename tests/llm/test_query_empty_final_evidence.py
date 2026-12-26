"""Queries through the real final-evidence stages (rerank filter, token budget).

Final filtering must use the same no-results path as an empty search, and a
cached answer must cite the reference list returned with it.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.prompt import PROMPTS
from lightrag.utils import Tokenizer

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class _CharacterTokenizer:
    def encode(self, content):
        return [ord(char) for char in content]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


@pytest.fixture
def query_setup(monkeypatch):
    chunk = {
        "id": "chunk-1",
        "chunk_id": "chunk-1",
        "content": "Retrieved evidence.",
        "file_path": "source.md",
    }
    search = {
        "final_entities": [],
        "final_relations": [],
        "vector_chunks": [chunk],
        "chunk_tracking": {"chunk-1": {"source": "C", "frequency": 1, "order": 1}},
        "query_embedding": None,
    }
    # Replace search transport only; keep all truncation and context stages real.
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )
    model = AsyncMock(return_value="Grounded answer.")
    reranker = AsyncMock(return_value=[{"index": 0, "relevance_score": 0.1}])
    config = {
        "tokenizer": Tokenizer("character", _CharacterTokenizer()),
        "role_llm_funcs": {"query": model},
        "addon_params": {"language": "en"},
        "min_rerank_score": 0.5,
        "rerank_model_func": reranker,
    }
    rows = {}
    cache = SimpleNamespace(
        rows=rows,
        global_config={"enable_llm_cache": True},
        get_by_id=AsyncMock(side_effect=rows.get),
        upsert=AsyncMock(side_effect=rows.update),
    )
    rag = SimpleNamespace(
        _build_global_config=lambda: config,
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        chunk_kg_refs=None,
        text_chunks=SimpleNamespace(global_config=config),
        chunks_vdb=SimpleNamespace(
            cosine_better_than_threshold=0.0, query=AsyncMock(return_value=[chunk])
        ),
        llm_response_cache=cache,
    )
    return rag, search, model, cache, reranker


async def _query(rag, mode, **options):
    slot = "content_data" if mode == "naive" else "context_data"
    return await LightRAG.aquery_llm(
        rag,
        "Find evidence",
        param=QueryParam(mode=mode, ll_keywords=["evidence"], **options),
        system_prompt="Answer using: {" + slot + "}",
    )


@pytest.mark.parametrize("mode", ["naive", "mix"])
@pytest.mark.parametrize("cause", ["rerank", "budget"])
@pytest.mark.parametrize("output", ["answer", "stream", "context", "prompt"])
async def test_all_final_evidence_removed_returns_no_results(
    query_setup, mode, cause, output
):
    rag, _, model, cache, reranker = query_setup
    result = await _query(
        rag,
        mode,
        enable_rerank=cause == "rerank",
        max_total_tokens=4096 if cause == "rerank" else 120,
        stream=output == "stream",
        only_need_context=output == "context",
        only_need_prompt=output == "prompt",
    )

    assert result["status"] == "failure"
    assert result["metadata"]["failure_reason"] == "no_results"
    assert result["llm_response"] == {
        "content": PROMPTS["fail_response"],
        "response_iterator": None,
        "is_streaming": False,
        "llm_generated": False,
    }
    model.assert_not_awaited()
    cache.get_by_id.assert_not_awaited()
    cache.upsert.assert_not_awaited()
    if cause == "rerank":
        reranker.assert_awaited_once()


_IDS = ["chunk-1"]
_SCORE_CUT = {"merged": _IDS, "after_rerank_top_n": _IDS, "after_rerank": []}
_TOP_K = {"merged": _IDS, "after_rerank": _IDS, "after_top_k": _IDS}
_REFERENCE_CUT = {**_TOP_K, "after_token_truncation": _IDS, "final_context": []}


@pytest.mark.parametrize(
    ("mode", "cause", "stages"),
    [
        ("naive", "rerank", _SCORE_CUT),
        # Graph context is still fitted when there are no chunks left.
        ("mix", "rerank", {**_SCORE_CUT, "final_context": []}),
        ("naive", "budget", {**_TOP_K, "after_token_truncation": []}),
        # The empty graph prompt alone exceeds the budget, before the merge.
        ("mix", "budget", {"final_context": []}),
        ("naive", "reference", _REFERENCE_CUT),
        ("mix", "reference", _REFERENCE_CUT),
    ],
)
async def test_data_only_query_reports_final_empty_evidence(
    query_setup, mode, cause, stages
):
    rag, search, model, cache, reranker = query_setup
    if cause == "reference":
        # Both stores serve the same chunk. Only its rendered reference
        # pushes the prompt over the limit.
        search["vector_chunks"][0]["file_path"] = "archive/" * 600 + "source.md"
    param = QueryParam(
        mode=mode,
        ll_keywords=["evidence"],
        enable_rerank=cause == "rerank",
        max_total_tokens=120 if cause == "budget" else 4096,
        include_retrieval_diagnostics=True,
    )
    result = await LightRAG.aquery_data(rag, "Find evidence", param=param)

    assert result["status"] == "failure"
    assert result["metadata"]["failure_reason"] == "no_results"
    assert result["data"] == {}
    model.assert_not_awaited()
    cache.get_by_id.assert_not_awaited()
    cache.upsert.assert_not_awaited()
    if cause == "rerank":
        reranker.assert_awaited_once()
    diag = result["metadata"]["retrieval_diagnostics"]
    assert diag["retrieved"] == [{"chunk_id": "chunk-1", "source": "C", "order": 1}]
    assert diag["stages"] == stages


@pytest.mark.parametrize("mode", ["hybrid", "mix"])
@pytest.mark.parametrize("evidence", ["entity", "relationship"])
async def test_filtered_chunks_preserve_graph_evidence(query_setup, mode, evidence):
    rag, search, model, _, _ = query_setup
    if evidence == "entity":
        search["final_entities"] = [
            {"entity_name": "Evidence", "description": "A surviving graph fact."}
        ]
    else:
        search["final_relations"] = [
            {"src_id": "Evidence", "tgt_id": "Fact", "description": "Related facts."}
        ]

    result = await _query(rag, mode, enable_rerank=True, max_total_tokens=4096)

    assert result["status"] == "success"
    assert result["data"]["chunks"] == []
    graph_key = "entities" if evidence == "entity" else "relationships"
    assert len(result["data"][graph_key]) == 1
    assert result["llm_response"]["content"] == "Grounded answer."
    assert result["llm_response"]["llm_generated"] is True
    model.assert_awaited_once()


@pytest.mark.parametrize("mode", ["naive", "mix"])
async def test_retained_chunks_still_generate_answers(query_setup, mode):
    rag, _, model, _, _ = query_setup
    result = await _query(rag, mode, enable_rerank=False, max_total_tokens=4096)

    assert result["status"] == "success"
    assert len(result["data"]["chunks"]) == 1
    assert result["llm_response"]["llm_generated"] is True
    model.assert_awaited_once()


@pytest.mark.parametrize("mode", ["naive", "mix"])
@pytest.mark.parametrize("rerank", [True, False], ids=["reranked", "vector-order"])
async def test_cached_answer_matches_ranked_evidence(query_setup, mode, rerank):
    # test_retained_chunks_still_generate_answers covers a fresh answer.
    # Repeated queries here exercise cache hits against the current references.
    rag, search, model, _, reranker = query_setup
    second = {
        "id": "chunk-2",
        "chunk_id": "chunk-2",
        "content": "Different evidence.",
        "file_path": "second.md",
    }
    search["vector_chunks"].append(second)
    search["chunk_tracking"]["chunk-2"] = {"source": "C", "frequency": 1, "order": 2}
    rag.chunks_vdb.query.return_value = search["vector_chunks"]
    candidates = search["vector_chunks"].copy()
    if not rerank:
        # mix still retrieves chunks directly from the vector store when
        # graph-derived chunks are picked by weight.
        rag.text_chunks.global_config["kg_chunk_pick_method"] = "WEIGHT"
    model.side_effect = ["Original finding [1].", "Different finding [1]."]

    for order, first_source, answer in [
        ((0, 1), "source.md", "Original finding [1]."),
        ((1, 0), "second.md", "Different finding [1]."),
        ((1, 0), "second.md", "Different finding [1]."),
    ]:
        if rerank:
            reranker.return_value = [
                {"index": index, "relevance_score": score}
                for index, score in zip(order, (0.9, 0.8))
            ]
        else:
            search["vector_chunks"][:] = [candidates[i] for i in order]
        result = await _query(rag, mode, enable_rerank=rerank, max_total_tokens=4096)
        assert result["data"]["references"][0] == {
            "reference_id": "1",
            "file_path": first_source,
        }
        assert result["llm_response"]["content"] == answer

    assert model.await_count == 2
    assert reranker.await_count == (3 if rerank else 0)


async def test_cached_answer_after_vector_read_timeout(query_setup):
    rag, search, model, _, _ = query_setup
    chunks = {
        "first": {"content": "18 kg", "file_path": "original.md"},
        "best": {"content": "35 kg", "file_path": "revised.md"},
    }
    search["vector_chunks"] = []
    search["final_entities"] = [
        {"entity_name": "Product", "source_id": GRAPH_FIELD_SEP.join(chunks)}
    ]
    rag.text_chunks.global_config["related_chunk_number"] = 1
    rag.text_chunks.embedding_func = AsyncMock(return_value=[[1, 0]])
    rag.text_chunks.get_by_ids = AsyncMock(
        side_effect=lambda ids: [chunks[i] for i in ids]
    )
    vectors = {"first": [0, 1], "best": [1, 0]}
    rag.chunks_vdb.get_vectors_by_ids = AsyncMock(
        side_effect=[TimeoutError(), vectors, vectors]
    )
    model.side_effect = ["18 kg [1]", "35 kg [1]"]

    for key, calls in [("first", 1), ("best", 2), ("best", 2)]:
        result = await _query(rag, "local", enable_rerank=False)
        assert result["data"]["references"][0]["file_path"] == chunks[key]["file_path"]
        assert result["data"]["chunks"][0]["content"] == chunks[key]["content"]
        assert result["llm_response"]["content"] == chunks[key]["content"] + " [1]"
        assert model.await_count == calls

    assert rag.chunks_vdb.get_vectors_by_ids.await_count == 3


@pytest.mark.parametrize("mode", ["naive", "mix"])
async def test_cached_answer_matches_cosine_threshold(query_setup, mode):
    rag, search, model, cache, _ = query_setup
    first = search["vector_chunks"][0]
    second = {
        "id": "chunk-2",
        "chunk_id": "chunk-2",
        "content": "Other evidence.",
        "file_path": "second.md",
    }

    def retrieve(*args, **kwargs):
        # The store's filter: the second chunk scores under the raised threshold.
        if rag.chunks_vdb.cosine_better_than_threshold > 0.6:
            return [first]
        return [first, second]

    def answer(query, *, system_prompt, **kwargs):
        return ", ".join(
            path for path in ("source.md", "second.md") if path in system_prompt
        )

    rag.chunks_vdb.query.side_effect = retrieve
    model.side_effect = answer
    for threshold, paths, calls in [
        (0.2, ["source.md", "second.md"], 1),
        (0.9, ["source.md"], 2),
        (0.9, ["source.md"], 2),
        (0.2, ["source.md", "second.md"], 2),
    ]:
        rag.chunks_vdb.cosine_better_than_threshold = threshold
        # mix reads its chunks from the stubbed KG search, not the store.
        search["vector_chunks"] = retrieve()
        search["chunk_tracking"] = {
            chunk["chunk_id"]: {"source": "C", "frequency": 1, "order": order}
            for order, chunk in enumerate(search["vector_chunks"], 1)
        }
        result = await _query(rag, mode, enable_rerank=False)
        assert [ref["file_path"] for ref in result["data"]["references"]] == paths
        assert result["llm_response"]["content"] == ", ".join(paths)
        assert model.await_count == calls

    stored = [
        row["queryparam"]["cosine_better_than_threshold"] for row in cache.rows.values()
    ]
    if mode == "mix":
        # The fixture has no entity or relationship store.
        assert all(
            row.items() >= {"entities": None, "relationships": None}.items()
            for row in stored
        )
        stored = [row["chunks"] for row in stored]
    assert sorted(stored) == [0.2, 0.9]
