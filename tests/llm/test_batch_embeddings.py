"""
Tests for batch embedding pre-computation in _perform_kg_search().

Verifies that kg_query batches all needed embeddings (query, ll_keywords,
hl_keywords) into a single embedding API call instead of 3 sequential calls.
"""

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightrag.base import QueryParam


def _make_mock_embedding_func(dim=1536):
    """Create a mock async embedding function that returns distinct vectors per input."""

    async def _embed(texts, **kwargs):
        return np.array(
            [np.full(dim, i + 1, dtype=np.float32) for i in range(len(texts))]
        )

    mock = AsyncMock(side_effect=_embed)
    return mock


def _make_mock_kv_storage(embedding_func, global_config=None):
    mock = MagicMock()
    mock.embedding_func = embedding_func
    mock.global_config = global_config or {"kg_chunk_pick_method": "VECTOR"}
    return mock


def _make_mock_vdb():
    """Create a mock VDB whose query() records the query_embedding it receives."""
    mock = AsyncMock()
    mock.query = AsyncMock(return_value=[])
    mock.cosine_better_than_threshold = 0.2
    return mock


def _make_mock_graph():
    mock = AsyncMock()
    return mock


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,pick_method,ll_keywords,hl_keywords,expected_texts",
    [
        ("hybrid", "VECTOR", "entity", "theme", ["question", "entity", "theme"]),
        ("local", "WEIGHT", "entity", "theme", ["entity"]),
        ("global", "WEIGHT", "entity", "theme", ["theme"]),
        ("hybrid", "WEIGHT", "entity", "theme", ["entity", "theme"]),
        ("mix", "WEIGHT", "entity", "theme", ["question", "entity", "theme"]),
        ("mix", "WEIGHT", "question", "question", ["question"]),
        ("hybrid", "VECTOR", "entity", "question", ["question", "entity"]),
    ],
)
async def test_batch_embeddings_cover_only_active_retrieval_paths(
    mode, pick_method, ll_keywords, hl_keywords, expected_texts
):
    from lightrag.operate import _perform_kg_search

    embed_func = _make_mock_embedding_func()
    text_chunks_db = _make_mock_kv_storage(
        embed_func, {"kg_chunk_pick_method": pick_method}
    )
    entities_vdb = _make_mock_vdb()
    relationships_vdb = _make_mock_vdb()
    chunks_vdb = _make_mock_vdb()

    result = await _perform_kg_search(
        query="question",
        ll_keywords=ll_keywords,
        hl_keywords=hl_keywords,
        knowledge_graph_inst=_make_mock_graph(),
        entities_vdb=entities_vdb,
        relationships_vdb=relationships_vdb,
        text_chunks_db=text_chunks_db,
        query_param=QueryParam(mode=mode, top_k=5),
        chunks_vdb=chunks_vdb,
    )

    assert embed_func.await_count == 1
    assert embed_func.await_args.args[0] == expected_texts
    for store, text, active in (
        (entities_vdb, ll_keywords, mode != "global"),
        (relationships_vdb, hl_keywords, mode != "local"),
        (chunks_vdb, "question", mode == "mix"),
    ):
        if active:
            assert store.query.await_count == 1
            embedding = store.query.await_args.kwargs["query_embedding"]
            assert embedding is not None
            assert np.all(embedding == expected_texts.index(text) + 1)
        else:
            store.query.assert_not_awaited()

    if mode == "mix" or pick_method == "VECTOR":
        assert result["query_embedding"] is not None
        assert np.all(result["query_embedding"] == 1.0)
    else:
        assert result["query_embedding"] is None


@pytest.mark.offline
@pytest.mark.asyncio
async def test_embedding_failure_falls_back_gracefully():
    """If batch embedding fails, VDB queries should still work (fallback to individual calls)."""
    from lightrag.operate import _perform_kg_search

    embed_func = AsyncMock(side_effect=RuntimeError("API error"))
    text_chunks_db = _make_mock_kv_storage(embed_func)
    entities_vdb = _make_mock_vdb()
    relationships_vdb = _make_mock_vdb()
    knowledge_graph = _make_mock_graph()

    query_param = QueryParam(mode="hybrid", top_k=5)

    # Should not raise — graceful degradation
    await _perform_kg_search(
        query="test query",
        ll_keywords="entity keywords",
        hl_keywords="theme keywords",
        knowledge_graph_inst=knowledge_graph,
        entities_vdb=entities_vdb,
        relationships_vdb=relationships_vdb,
        text_chunks_db=text_chunks_db,
        query_param=query_param,
    )

    # VDB queries should still be called (with query_embedding=None fallback)
    entities_call = entities_vdb.query.call_args
    assert entities_call is not None
    assert entities_call.kwargs.get("query_embedding") is None

    rel_call = relationships_vdb.query.call_args
    assert rel_call is not None
    assert rel_call.kwargs.get("query_embedding") is None


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("pick_method", ["VECTOR", "WEIGHT"])
async def test_hyde_vector_replaces_the_question_embedding_for_chunks(pick_method):
    """A HyDE vector stands in for the question wherever chunks are compared.

    The question itself is then not embedded, while the keyword searches keep
    their own vectors.
    """
    from lightrag.operate import _perform_kg_search

    embed_func = _make_mock_embedding_func(dim=4)
    text_chunks_db = _make_mock_kv_storage(
        embed_func, {"kg_chunk_pick_method": pick_method}
    )
    entities_vdb = _make_mock_vdb()
    relationships_vdb = _make_mock_vdb()
    chunks_vdb = _make_mock_vdb()
    hyde_vector = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float32)

    result = await _perform_kg_search(
        query="question",
        ll_keywords="entity",
        hl_keywords="theme",
        knowledge_graph_inst=_make_mock_graph(),
        entities_vdb=entities_vdb,
        relationships_vdb=relationships_vdb,
        text_chunks_db=text_chunks_db,
        query_param=QueryParam(mode="mix", top_k=5),
        chunks_vdb=chunks_vdb,
        chunk_query_embedding=hyde_vector,
    )

    assert embed_func.await_args.args[0] == ["entity", "theme"]
    assert np.all(entities_vdb.query.await_args.kwargs["query_embedding"] == 1)
    assert np.all(relationships_vdb.query.await_args.kwargs["query_embedding"] == 2)
    assert chunks_vdb.query.await_args.kwargs["query_embedding"] is hyde_vector
    # The chunk picker reads it from here.
    assert result["query_embedding"] is hyde_vector
