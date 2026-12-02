"""``_get_vector_context`` must not turn a backend query failure into a
confident "zero relevant chunks" answer.

Regression for a swallow-vs-raise fix: the function used to wrap
``chunks_vdb.query()`` in a broad ``except Exception: return []``, so any
vector-store error (timeout, connection reset, embedding failure) looked
identical to "nothing relevant found" -- both to ``naive_query`` and to the
mix-mode branch in ``_perform_kg_search``, where it silently dropped the
vector-search leg while KG results kept flowing. This mirrors the contract
``_get_node_data``/``_get_edge_data`` already follow: no try/except around
the vdb query, so a real failure propagates instead of being swallowed.

With ``doc_ids`` the filter is handed to the store, and a row the store returns
from outside the selection is dropped and logged, never answered from.

The ``_perform_kg_search`` tests here pin the mix-mode branches around it:
local, global and vector reads overlap, results merge by branch rather than
by completion order, and a failing read cancels and drains its siblings.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.base import QueryParam
from lightrag.operate import QueryProgress, _get_vector_context, _perform_kg_search

pytestmark = pytest.mark.offline


class _FailingVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *args, **kwargs):
        raise RuntimeError("vector backend unavailable")


class _EmptyVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *args, **kwargs):
        return []


class _HitVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *args, **kwargs):
        self.kwargs = kwargs
        return [
            {
                "content": "hello",
                "id": "chunk-1",
                "file_path": "a.txt",
                "distance": 0.83,
            }
        ]


async def _mix_search(query, graph, progress=None):
    vdb = SimpleNamespace(cosine_better_than_threshold=0.2, query=query)
    async with asyncio.timeout(2):
        return await _perform_kg_search(
            query="question",
            ll_keywords="cities",
            hl_keywords="railways",
            knowledge_graph_inst=graph,
            entities_vdb=vdb,
            relationships_vdb=vdb,
            text_chunks_db=SimpleNamespace(global_config={}, embedding_func=None),
            query_param=QueryParam(mode="mix"),
            chunks_vdb=vdb,
            progress_callback=progress,
        )


async def test_mix_reads_overlap_but_merge_local_first(lightrag_log_records):
    ready = asyncio.Barrier(3)
    global_nodes_read = asyncio.Event()

    async def query(text, **kwargs):
        await ready.wait()
        if text == "cities":
            await global_nodes_read.wait()  # force the global branch to finish first
            return [
                {"entity_name": "Paris"},
                {"entity_name": "Missing"},
                {"entity_name": "Lyon"},
            ]
        if text == "railways":
            return [{"src_id": "London", "tgt_id": "Paris"}]
        return await _HitVDB().query(text, **kwargs)

    async def nodes(ids):
        if "London" in ids:
            global_nodes_read.set()
        return {name: {} for name in ids if name != "Missing"}

    graph = SimpleNamespace(
        global_config={},
        get_nodes_batch=nodes,
        node_degrees_batch=AsyncMock(
            side_effect=AssertionError("unexpected entity degree lookup")
        ),
        get_ranked_edges_batch=AsyncMock(return_value=([("London", "Paris", 3)], 1)),
        get_edges_batch=AsyncMock(return_value={("London", "Paris"): {"weight": 1}}),
    )
    progress = AsyncMock()
    result = await _mix_search(query, graph, progress)

    graph.node_degrees_batch.assert_not_awaited()
    assert [e["entity_name"] for e in result["final_entities"]] == [
        "Paris",
        "London",
        "Lyon",
    ]
    assert all("rank" not in e for e in result["final_entities"])
    assert graph.get_ranked_edges_batch.await_args.args[0] == ["Paris", "Lyon"]
    assert any(
        "Some nodes are missing" in r.getMessage()
        for r in lightrag_log_records
        if r.levelname == "WARNING"
    )
    assert [r["src_tgt"] for r in result["final_relations"]] == [("London", "Paris")]
    assert result["chunk_tracking"] == {
        "chunk-1": {"source": "C", "frequency": 1, "order": 1}
    }
    assert [call.args[0] for call in progress.await_args_list] == [
        QueryProgress.RETRIEVING_ENTITIES,
        QueryProgress.RETRIEVING_RELATIONS,
        QueryProgress.RETRIEVING_CHUNKS,
    ]


@pytest.mark.parametrize("failing_branch", ["local", "vector"])
async def test_mix_graph_failure_drains_sibling_reads(failing_branch):
    pending = []
    both_started = asyncio.Event()

    async def block():
        read = asyncio.Future()
        pending.append(read)
        if len(pending) == 2:
            both_started.set()
        return await read

    async def query(text, **kwargs):
        if text == "cities":
            return [{"entity_name": "Paris"}]
        if text == "railways":
            return await block()
        if failing_branch == "vector":
            await both_started.wait()
            raise RuntimeError("vector unavailable")
        return await block()

    async def nodes(ids):
        if failing_branch == "local":
            await both_started.wait()
            raise RuntimeError("graph unavailable")
        return await block()

    graph = SimpleNamespace(
        get_nodes_batch=nodes,
        node_degrees_batch=AsyncMock(
            side_effect=AssertionError("unexpected entity degree lookup")
        ),
    )
    expected_msg = (
        "graph unavailable" if failing_branch == "local" else "vector unavailable"
    )
    with pytest.raises(RuntimeError, match=expected_msg):
        await _mix_search(query, graph)
    assert len(pending) == 2
    assert all(read.cancelled() for read in pending)
    graph.node_degrees_batch.assert_not_awaited()


async def test_get_vector_context_propagates_backend_error():
    """A transport/backend failure must raise, not be reported as no-results."""
    with pytest.raises(RuntimeError, match="vector backend unavailable"):
        await _get_vector_context(
            "query", _FailingVDB(), QueryParam(), query_embedding=[0.1]
        )


async def test_get_vector_context_confirmed_empty_returns_empty_list():
    """Genuinely zero hits stay a plain empty list, not an error."""
    result = await _get_vector_context(
        "query", _EmptyVDB(), QueryParam(), query_embedding=[0.1]
    )
    assert result == []


async def test_get_vector_context_happy_path_unaffected():
    vdb = _HitVDB()
    result = await _get_vector_context(
        "query", vdb, QueryParam(), query_embedding=[0.1]
    )
    assert len(result) == 1
    assert result[0]["content"] == "hello"
    assert result[0]["chunk_id"] == "chunk-1"
    assert "doc_ids" not in vdb.kwargs  # an unfiltered search stays unfiltered
    # The backend's score is kept for /query/data (``vector_score``).
    assert result[0]["vector_score"] == 0.83


async def test_the_chunk_search_is_filtered_in_the_store_and_a_leak_is_dropped(
    lightrag_log_records,
):
    rows = [
        {"id": "c1", "content": "one", "file_path": "a.md", "full_doc_id": "doc-a"},
        {"id": "c2", "content": "two", "file_path": "x.md", "full_doc_id": "doc-x"},
        {"id": "c3", "content": "three", "file_path": "b.md"},  # no full_doc_id
    ]
    vdb = SimpleNamespace(
        cosine_better_than_threshold=0.2, query=AsyncMock(return_value=rows)
    )

    got = await _get_vector_context(
        "q", vdb, QueryParam(mode="naive", chunk_top_k=7), None, doc_ids=("doc-a",)
    )

    assert [c["chunk_id"] for c in got] == ["c1"]
    assert vdb.query.await_args.kwargs == {
        "top_k": 7,
        "query_embedding": None,
        "doc_ids": ("doc-a",),
    }
    errors = [r.getMessage() for r in lightrag_log_records if r.levelname == "ERROR"]
    assert any(
        "2 chunk(s) outside doc_ids" in m and "c2" in m and "c3" in m for m in errors
    )
