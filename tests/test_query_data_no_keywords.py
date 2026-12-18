"""Empty graph keywords can still leave vector evidence in mix mode.

When keyword extraction yields neither high- nor low-level keywords for a
query of 50+ characters, ``kg_query`` returns the canned ``fail_response``
without ``raw_data`` unless the mode is ``mix`` and a chunk store is there to
search. ``aquery_data`` answers with
``{"status": "failure", "message": ..., "data": {}}``; ``/query/data`` builds
``QueryDataResponse(**result)`` from that dict, so an empty dict turns the
no-result case into an HTTP 500 (first described in #3727). ``aquery_llm``
returns the same failure shape, with the canned text as its ``llm_response``.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.operate import _perform_kg_search
from lightrag.prompt import PROMPTS
from lightrag.utils import Tokenizer

# query_routes parses the server's command line on import.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_query_routes = importlib.import_module("lightrag.api.routers.query_routes")
sys.argv = _original_argv

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

# >= 50 characters, so kg_query does not fall back to using it as a keyword.
_VAGUE_QUERY = "hello there, I was just wondering how you are doing today"


# What the keyword model answers. The first is what rule 6 of
# PROMPTS["keywords_extraction"] asks for on a vague query; the second is a
# reply that is not JSON at all, which the parser also reads as no keywords.
_KEYWORD_REPLIES = [
    '{"high_level_keywords": [], "low_level_keywords": []}',
    "Sorry, I can't extract keywords from that.",
]


def _rag(monkeypatch, keyword_reply):
    search = AsyncMock(wraps=_perform_kg_search)
    monkeypatch.setattr("lightrag.operate._perform_kg_search", search)
    config = {
        "role_llm_funcs": {
            "query": AsyncMock(),
            "keyword": AsyncMock(return_value=keyword_reply),
        },
        "addon_params": {"language": "English"},
        "tokenizer": None,
    }
    namespace = SimpleNamespace(
        _build_global_config=lambda: config,
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        chunk_kg_refs=None,
        text_chunks=None,
        chunks_vdb=None,
        llm_response_cache=None,
        doc_status=None,
    )
    return namespace, search


@pytest.mark.parametrize("keyword_reply", _KEYWORD_REPLIES)
@pytest.mark.parametrize("mode", ["local", "global", "hybrid", "mix"])
async def test_aquery_data_reports_failure_when_no_keywords_are_extracted(
    monkeypatch, mode, keyword_reply
):
    assert len(_VAGUE_QUERY) >= 50
    rag, search = _rag(monkeypatch, keyword_reply)
    if mode != "mix":
        # Only mix searches the chunk store; elsewhere one must not open the
        # search. Mix keeps chunks_vdb=None, the store-less exit.
        rag.chunks_vdb = SimpleNamespace(query=AsyncMock())

    result = await LightRAG.aquery_data(
        rag,
        _VAGUE_QUERY,
        param=QueryParam(mode=mode, include_retrieval_diagnostics=True),
    )

    search.assert_not_awaited()
    assert result.get("status") == "failure", result
    assert result.get("data") == {}
    assert "retrieval_diagnostics" not in result["metadata"]
    # The /query/data route builds QueryDataResponse(**result) from this dict;
    # a missing required field is a ValidationError there, i.e. an HTTP 500.
    _query_routes.QueryDataResponse(**result)


@pytest.mark.parametrize(
    ("mode", "has_hit"), [("mix", False), ("mix", True), ("naive", False)]
)
async def test_vector_search_without_keywords(monkeypatch, mode, has_hit):
    # test_aquery_data_reports_failure_when_no_keywords_are_extracted has no
    # chunk store. Here a skipped vector query must differ from a genuine miss.
    query = "Which temperature does the manual recommend for storing the samples?"
    rag, _ = _rag(monkeypatch, _KEYWORD_REPLIES[0])
    config = rag._build_global_config()
    config["tokenizer"] = Tokenizer(
        "utf8",
        SimpleNamespace(encode=str.encode, decode=lambda ids: bytes(ids).decode()),
    )
    rag.text_chunks = SimpleNamespace(global_config=config, embedding_func=None)
    hit = {"id": "chunk-1", "content": "Store at 4 C.", "file_path": "manual.md"}
    rag.chunks_vdb = SimpleNamespace(
        cosine_better_than_threshold=0.2,
        query=AsyncMock(return_value=[hit] if has_hit else []),
    )

    result = await LightRAG.aquery_data(
        rag,
        query,
        param=QueryParam(
            mode=mode,
            chunk_top_k=1,
            enable_rerank=False,
            include_retrieval_diagnostics=True,
        ),
    )

    rag.chunks_vdb.query.assert_awaited_once_with(query, top_k=1, query_embedding=None)
    if has_hit:
        assert result["status"] == "success"
        assert result["data"]["chunks"][0]["content"] == hit["content"]
        assert result["data"]["references"] == [
            {"reference_id": "1", "file_path": "manual.md"}
        ]
        assert result["data"]["entities"] == result["data"]["relationships"] == []
        # aquery_data copies QueryParam field by field: the flag must survive it.
        diagnostics = result["metadata"]["retrieval_diagnostics"]
        assert diagnostics["stages"]["final_context"] == ["chunk-1"]
    else:
        assert result["status"] == "failure"
        assert result["metadata"]["failure_reason"] == "no_results"
        assert result["metadata"]["retrieval_diagnostics"] == {
            "retrieved": [],
            "stages": {},
        }
    config["role_llm_funcs"]["query"].assert_not_awaited()


# The data test covers both replies across graph modes.
# Keep the streaming failure shape covered at the LLM entry point too.
@pytest.mark.parametrize(
    ("mode", "keyword_reply", "stream"), [("mix", _KEYWORD_REPLIES[1], True)]
)
async def test_aquery_llm_reports_failure_when_no_keywords_are_extracted(
    monkeypatch, mode, keyword_reply, stream
):
    rag, search = _rag(monkeypatch, keyword_reply)

    result = await LightRAG.aquery_llm(
        rag, _VAGUE_QUERY, param=QueryParam(mode=mode, stream=stream)
    )

    search.assert_not_awaited()
    assert result.get("status") == "failure", result
    assert result.get("data") == {}
    assert result["metadata"] == {"failure_reason": "no_results", "mode": mode}
    # /query and /query/stream serve llm_response; it stays the canned text.
    assert result["llm_response"] == {
        "content": PROMPTS["fail_response"],
        "response_iterator": None,
        "is_streaming": False,
        "llm_generated": False,
    }
