"""``include_retrieval_diagnostics`` through the real query-context path.

Search transport is stubbed; merging, ``chunk_top_k`` and token stages run
for real, so the recorded IDs are the ones the context was built from.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.operate import _build_query_context
from lightrag.utils import Tokenizer

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class _CharTokenizer:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _chunks():
    return [
        {
            "id": f"c{i}",
            "chunk_id": f"c{i}",
            "content": f"text {i}",
            "file_path": f"f{i}.md",
        }
        for i in range(1, 5)
    ]


@pytest.fixture
def stub_search(monkeypatch):
    chunks = _chunks()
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
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )


async def _build(param):
    kv = SimpleNamespace(
        global_config={
            "tokenizer": Tokenizer("char", _CharTokenizer()),
            "max_total_tokens": 30000,
        }
    )
    return await _build_query_context(
        "q", "", "", None, None, None, kv, param, chunks_vdb=None
    )


async def test_top_k_cut_is_visible_in_the_same_call(stub_search):
    result = await _build(
        QueryParam(
            mode="mix",
            enable_rerank=False,
            chunk_top_k=3,
            include_retrieval_diagnostics=True,
        )
    )
    diag = result.raw_data["metadata"]["retrieval_diagnostics"]
    assert [x["chunk_id"] for x in diag["retrieved"]] == ["c1", "c2", "c3", "c4"]
    assert diag["stages"]["merged"] == ["c1", "c2", "c3", "c4"]
    assert diag["stages"]["after_top_k"] == ["c1", "c2", "c3"]
    assert diag["stages"]["final_context"] == ["c1", "c2", "c3"]
    # What the model saw is exactly the last stage.
    assert [c["chunk_id"] for c in result.raw_data["data"]["chunks"]] == diag["stages"][
        "final_context"
    ]


async def test_default_records_nothing(stub_search):
    result = await _build(QueryParam(mode="mix", enable_rerank=False, chunk_top_k=3))
    assert "retrieval_diagnostics" not in result.raw_data["metadata"]


async def test_aquery_data_forwards_the_flag(monkeypatch):
    seen = {}

    async def fake_kg_query(query, *a, **kw):
        seen["param"] = a[4]
        return None

    monkeypatch.setattr("lightrag.lightrag.kg_query", fake_kg_query)
    rag = SimpleNamespace(
        _build_global_config=lambda: {},
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        text_chunks=None,
        llm_response_cache=None,
        chunks_vdb=None,
        _query_done=AsyncMock(),
    )
    await LightRAG.aquery_data(
        rag,
        "some question",
        param=QueryParam(mode="mix", include_retrieval_diagnostics=True),
    )
    assert seen["param"].include_retrieval_diagnostics is True


async def test_naive_query_records_its_stages():
    """``naive_query`` has its own recording path: retrieved, stages, final_context."""
    from lightrag.operate import naive_query

    hits = [
        {"id": f"c{i}", "content": f"text {i}", "file_path": f"f{i}.md"}
        for i in range(1, 5)
    ]
    chunks_vdb = SimpleNamespace(
        cosine_better_than_threshold=0.2, query=AsyncMock(return_value=hits)
    )
    config = {
        "tokenizer": Tokenizer("char", _CharTokenizer()),
        "role_llm_funcs": {"query": AsyncMock(return_value="answer")},
    }
    result = await naive_query(
        "q",
        chunks_vdb,
        QueryParam(
            mode="naive",
            enable_rerank=False,
            chunk_top_k=3,
            max_total_tokens=30000,
            only_need_context=True,
            include_retrieval_diagnostics=True,
        ),
        config,
    )
    diag = result.raw_data["metadata"]["retrieval_diagnostics"]
    assert diag["retrieved"] == [
        {"chunk_id": f"c{i}", "source": "C", "order": i} for i in range(1, 5)
    ]
    assert diag["stages"]["merged"] == ["c1", "c2", "c3", "c4"]
    assert diag["stages"]["after_top_k"] == ["c1", "c2", "c3"]
    assert diag["stages"]["final_context"] == ["c1", "c2", "c3"]
    assert [c["chunk_id"] for c in result.raw_data["data"]["chunks"]] == diag["stages"][
        "final_context"
    ]
