"""Opt-in per-stage query timings through the real query paths.

Search transport is stubbed; keyword extraction, truncation, chunk merging and
context building run for real, so recorded stages are the query pipeline's own.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.utils import Tokenizer

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

_QUERY = "Which temperature does the manual recommend?"
_KEYWORDS = (
    '{"high_level_keywords": ["storage"], "low_level_keywords": ["temperature"]}'
)


class _CharTokenizer:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _param(include_timings=False, **fields):
    param = QueryParam(**fields)
    # Setattr lets this regression exercise the path on the base checkout,
    # where QueryParam has no field yet, and observe the missing timings.
    param.include_timings = include_timings
    return param


def _chunk(chunk_id="c1"):
    return {
        "id": chunk_id,
        "chunk_id": chunk_id,
        "content": "Store the samples at 4 C.",
        "file_path": "manual.md",
    }


def _rag(keyword_reply=_KEYWORDS, chunks=None, answer="answer", cache=None):
    chunks = chunks if chunks is not None else [_chunk()]
    search = {
        "final_entities": [],
        "final_relations": [],
        "vector_chunks": chunks,
        "chunk_tracking": {
            c["chunk_id"]: {"source": "C", "frequency": 1, "order": i + 1}
            for i, c in enumerate(chunks)
        },
        "query_embedding": None,
    }
    query_llm = AsyncMock(return_value=answer)
    keyword_llm = AsyncMock(return_value=keyword_reply)
    config = {
        "role_llm_funcs": {"query": query_llm, "keyword": keyword_llm},
        "addon_params": {"language": "English"},
        "tokenizer": Tokenizer("char", _CharTokenizer()),
        "max_total_tokens": 30000,
    }
    rag = SimpleNamespace(
        _build_global_config=lambda: config,
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        text_chunks=SimpleNamespace(global_config=config, embedding_func=None),
        chunks_vdb=SimpleNamespace(
            cosine_better_than_threshold=0.2,
            query=AsyncMock(return_value=chunks),
        ),
        llm_response_cache=cache,
    )
    return rag, search, query_llm, keyword_llm


def _assert_invariant(timings):
    stages = timings["stages_ms"]
    assert timings["total_ms"] >= 0
    assert timings["unattributed_ms"] >= 0
    assert all(value >= 0 for value in stages.values())
    assert sum(stages.values()) + timings["unattributed_ms"] == pytest.approx(
        timings["total_ms"], abs=0.002
    )


async def test_aquery_data_records_exclusive_stages_and_skips_unrun(monkeypatch):
    rag, search, query_llm, _ = _rag()
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )

    result = await LightRAG.aquery_data(
        rag,
        _QUERY,
        param=_param(include_timings=True, mode="mix", enable_rerank=False),
    )

    assert result["status"] == "success"
    assert "timings" in result["metadata"], result["metadata"]
    timings = result["metadata"]["timings"]
    stages = timings["stages_ms"]
    assert set(stages) == {
        "keywords",
        "kg_search",
        "token_truncation",
        "chunk_merge",
        "context_build",
    }
    assert "rerank" not in stages
    assert "llm" not in stages
    assert timings["cache_hits"] == []
    _assert_invariant(timings)
    query_llm.assert_not_awaited()


async def test_default_off_records_no_timings(monkeypatch):
    rag, search, _, _ = _rag()
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )

    result = await LightRAG.aquery_data(
        rag, _QUERY, param=_param(mode="mix", enable_rerank=False)
    )

    assert "timings" not in result["metadata"]


async def test_supplied_keywords_omit_keywords_stage(monkeypatch):
    rag, search, _, keyword_llm = _rag()
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )

    result = await LightRAG.aquery_data(
        rag,
        _QUERY,
        param=_param(
            include_timings=True,
            mode="mix",
            enable_rerank=False,
            hl_keywords=["storage"],
            ll_keywords=["temperature"],
        ),
    )

    stages = result["metadata"]["timings"]["stages_ms"]
    assert "keywords" not in stages
    assert "kg_search" in stages
    keyword_llm.assert_not_awaited()
    _assert_invariant(result["metadata"]["timings"])


async def test_naive_reports_vector_search_instead_of_graph_stages(monkeypatch):
    rag, _, query_llm, _ = _rag()
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value={})
    )

    result = await LightRAG.aquery_data(
        rag,
        _QUERY,
        param=_param(include_timings=True, mode="naive", enable_rerank=False),
    )

    assert result["status"] == "success"
    stages = result["metadata"]["timings"]["stages_ms"]
    assert "vector_search" in stages
    assert "context_build" in stages
    assert {"kg_search", "token_truncation", "chunk_merge"} & set(stages) == set()
    assert "llm" not in stages
    query_llm.assert_not_awaited()
    _assert_invariant(result["metadata"]["timings"])


class _Cache:
    global_config = {"enable_llm_cache": True}

    def __init__(self, keyword_reply, answer):
        self.keyword_reply = keyword_reply
        self.answer = answer
        self.get_by_id = AsyncMock(side_effect=self._get)
        self.upsert = AsyncMock()

    async def _get(self, key):
        if "keywords" in key:
            return {"return": self.keyword_reply, "create_time": 1}
        if "query" in key:
            return {"return": self.answer, "create_time": 1}
        return None


async def test_aquery_llm_records_llm_stage_and_cache_hits(monkeypatch):
    cache = _Cache(_KEYWORDS, "cached answer")
    rag, search, query_llm, keyword_llm = _rag(cache=cache)
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )

    result = await LightRAG.aquery_llm(
        rag,
        _QUERY,
        param=_param(
            include_timings=True, mode="mix", enable_rerank=False, stream=False
        ),
    )

    assert result["llm_response"]["content"] == "cached answer"
    timings = result["metadata"]["timings"]
    assert "llm" in timings["stages_ms"]
    assert set(timings["cache_hits"]) == {"keywords", "answer"}
    query_llm.assert_not_awaited()
    keyword_llm.assert_not_awaited()
    _assert_invariant(timings)


async def test_rerank_time_is_not_counted_again_inside_context_build(monkeypatch):
    rag, search, _, _ = _rag()

    async def rerank(query, documents, top_n=None):
        return [{"index": i, "relevance_score": 0.9} for i in range(len(documents))]

    rag._build_global_config()["rerank_model_func"] = rerank
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )

    result = await LightRAG.aquery_data(
        rag,
        _QUERY,
        param=_param(include_timings=True, mode="mix", enable_rerank=True),
    )

    timings = result["metadata"]["timings"]
    stages = timings["stages_ms"]
    assert "rerank" in stages
    assert "context_build" in stages
    _assert_invariant(timings)


async def test_failure_response_also_carries_timings(monkeypatch):
    rag, search, _, _ = _rag(keyword_reply="not json at all")
    search_mock = AsyncMock(return_value=search)
    monkeypatch.setattr("lightrag.operate._perform_kg_search", search_mock)

    result = await LightRAG.aquery_data(
        rag,
        "hello there, I was just wondering how you are doing today",
        param=_param(include_timings=True, mode="local", enable_rerank=False),
    )

    assert result["status"] == "failure"
    timings = result["metadata"]["timings"]
    assert "keywords" in timings["stages_ms"]
    assert "kg_search" not in timings["stages_ms"]
    search_mock.assert_not_awaited()
    _assert_invariant(timings)
