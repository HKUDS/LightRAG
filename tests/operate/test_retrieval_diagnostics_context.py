"""``include_retrieval_diagnostics`` through the real query-context path.

Search transport is stubbed; merging, ``chunk_top_k`` and token stages run
for real, so the recorded IDs are the ones the context was built from.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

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


async def _build(param, rerank_model_func=None):
    kv = SimpleNamespace(
        global_config={
            "tokenizer": Tokenizer("char", _CharTokenizer()),
            "max_total_tokens": 30000,
            "rerank_model_func": rerank_model_func,
            "min_rerank_score": 0.0,
        }
    )
    return await _build_query_context(
        "q", "", "", None, None, None, kv, param, chunks_vdb=None
    )


@pytest.mark.parametrize(
    "top_k,chunk_top_k",
    [
        (40, 3),
        # QueryParam: "If None, defaults to top_k value."
        pytest.param(3, None, id="none-is-top_k"),
    ],
)
async def test_top_k_cut_is_visible_in_the_same_call(stub_search, top_k, chunk_top_k):
    result = await _build(
        QueryParam(
            mode="mix",
            enable_rerank=False,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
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


@pytest.mark.parametrize("top_k,chunk_top_k", [(40, 3), (3, None)])
async def test_reranker_is_asked_for_the_chunk_top_k_limit(
    stub_search, top_k, chunk_top_k
):
    """The rerank call already applies the cut, so with chunk_top_k=None it
    must ask for top_k chunks, not every merged one."""
    top_ns = []

    async def rerank(query, documents, top_n=None):
        top_ns.append(top_n)
        scored = [{"index": i, "relevance_score": 0.9} for i in range(len(documents))]
        return scored[:top_n]

    result = await _build(
        QueryParam(
            mode="mix",
            top_k=top_k,
            chunk_top_k=chunk_top_k,
            include_retrieval_diagnostics=True,
        ),
        rerank_model_func=rerank,
    )
    diag = result.raw_data["metadata"]["retrieval_diagnostics"]
    assert top_ns == [3]
    assert diag["stages"]["after_rerank_top_n"] == ["c1", "c2", "c3"]
