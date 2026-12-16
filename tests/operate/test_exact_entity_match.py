"""Opt-in exact entity-name matching for the KG entity search.

When ``QueryParam.exact_entity_match`` is on, ``_get_node_data`` normalizes
each entity-search keyword with ``normalize_entity_name``, looks the names up
in the graph concurrently with the vector search, and puts the exact matches
first (in keyword order, deduplicated and capped at ``top_k``).  A lookup
failure is logged and leaves the vector results in place.  The matched names
are reported in ``metadata.exact_entity_matches`` and the option is part of the
answer-cache key only when enabled.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import operate
from lightrag.base import QueryContextResult, QueryParam
from lightrag.operate import _perform_kg_search, kg_query
from lightrag.utils import Tokenizer

pytestmark = pytest.mark.offline


def _param(**kwargs):
    """Build a QueryParam for both base and patched runs.

    Setting the new field after construction lets the unpatched code reach the
    behaviour under test instead of failing on the new constructor keyword.
    """
    exact = kwargs.pop("exact_entity_match", None)
    param = QueryParam(**kwargs)
    if exact is not None:
        setattr(param, "exact_entity_match", exact)
    return param


class _VDB:
    cosine_better_than_threshold = 0.2

    def __init__(self, rows):
        self.rows = rows
        self.queries = []

    async def query(self, query, **kwargs):
        self.queries.append((query, kwargs))
        return list(self.rows)


def _graph(get_nodes_batch, degrees=None):
    degrees = degrees or {}
    return SimpleNamespace(
        global_config={},
        get_nodes_batch=get_nodes_batch,
        node_degrees_batch=AsyncMock(
            side_effect=lambda ids: {name: degrees.get(name, 0) for name in ids}
        ),
        get_ranked_edges_batch=AsyncMock(return_value=([], 0)),
        get_edges_batch=AsyncMock(return_value={}),
    )


async def _search(graph, vdb, query_param, ll_keywords, hl_keywords="", mode="local"):
    return await _perform_kg_search(
        query="question",
        ll_keywords=ll_keywords,
        hl_keywords=hl_keywords,
        knowledge_graph_inst=graph,
        entities_vdb=vdb,
        relationships_vdb=_VDB([]),
        text_chunks_db=SimpleNamespace(global_config={}, embedding_func=None),
        query_param=query_param,
    )


@pytest.mark.asyncio
async def test_exact_matches_come_first_in_keyword_order_deduplicated_and_capped():
    keywords = '"Alice Chen", “Q3 revenue”, Missing Person'
    exact_nodes = {
        "Alice Chen": {
            "entity_type": "person",
            "description": "exact Alice",
            "created_at": 11,
        },
        "Q3 revenue": {
            "entity_type": "metric",
            "description": "exact Q3",
            "created_at": 22,
        },
    }
    vector_nodes = {
        "Vector One": {
            "entity_type": "thing",
            "description": "vector one",
        },
    }
    node_calls = []

    async def get_nodes_batch(ids):
        node_calls.append(list(ids))
        if "Vector One" in ids:
            return {name: vector_nodes[name] for name in ids if name in vector_nodes}
        return {name: exact_nodes[name] for name in ids if name in exact_nodes}

    vdb = _VDB(
        [
            {"entity_name": "Alice Chen", "created_at": 101},
            {"entity_name": "Vector One", "created_at": 102},
            {"entity_name": "Q3 revenue", "created_at": 103},
            {"entity_name": "Vector Two", "created_at": 104},
        ]
    )
    graph = _graph(
        get_nodes_batch,
        degrees={"Alice Chen": 7, "Q3 revenue": 3, "Vector One": 1},
    )

    result = await _search(
        graph,
        vdb,
        _param(mode="local", top_k=3, exact_entity_match=True),
        keywords,
    )

    assert [e["entity_name"] for e in result["final_entities"]] == [
        "Alice Chen",
        "Q3 revenue",
        "Vector One",
    ]
    assert [e["rank"] for e in result["final_entities"]] == [7, 3, 1]
    assert [e["created_at"] for e in result["final_entities"]] == [11, 22, 102]
    assert result["exact_entity_matches"] == ["Alice Chen", "Q3 revenue"]
    # The vector query still receives the original joined keyword string.
    assert vdb.queries[0][0] == keywords
    # The exact lookup asks for every normalized keyword in one batched call.
    assert node_calls[0] == ["Alice Chen", "Q3 revenue", "Missing Person"]


@pytest.mark.asyncio
async def test_exact_lookup_runs_concurrently_with_the_vector_query():
    lookup_started = asyncio.Event()
    vector_ready = asyncio.Event()

    class _BlockingVDB(_VDB):
        async def query(self, query, **kwargs):
            # A sequential implementation that awaits the vector search first
            # never reaches the lookup, so this times out instead of passing.
            await asyncio.wait_for(lookup_started.wait(), timeout=1)
            vector_ready.set()
            return [{"entity_name": "Vector One"}]

    async def get_nodes_batch(ids):
        if "Exact One" in ids:
            lookup_started.set()
            await asyncio.wait_for(vector_ready.wait(), timeout=1)
            return {"Exact One": {"description": "exact"}}
        return {"Vector One": {"description": "vector"}}

    graph = _graph(get_nodes_batch, degrees={"Exact One": 2, "Vector One": 1})

    result = await _search(
        graph,
        _BlockingVDB([]),
        _param(mode="local", top_k=5, exact_entity_match=True),
        "Exact One",
    )

    assert [e["entity_name"] for e in result["final_entities"]] == [
        "Exact One",
        "Vector One",
    ]


@pytest.mark.asyncio
async def test_low_level_empty_fallback_uses_high_level_keywords_for_exact_match():
    exact_nodes = {
        "Acme Corp": {"description": "acme"},
        "Beta": {"description": "beta"},
    }
    node_calls = []

    async def get_nodes_batch(ids):
        node_calls.append(list(ids))
        return {name: exact_nodes[name] for name in ids if name in exact_nodes}

    graph = _graph(get_nodes_batch, degrees={"Acme Corp": 1, "Beta": 1})

    result = await _search(
        graph,
        _VDB([]),
        _param(mode="local", top_k=5, exact_entity_match=True),
        ll_keywords="",
        hl_keywords='"Acme Corp", “Beta”',
    )

    assert [e["entity_name"] for e in result["final_entities"]] == [
        "Acme Corp",
        "Beta",
    ]
    assert result["exact_entity_matches"] == ["Acme Corp", "Beta"]
    assert node_calls == [["Acme Corp", "Beta"]]


@pytest.mark.asyncio
async def test_exact_lookup_failure_warns_and_keeps_vector_results(
    lightrag_log_records,
):
    calls = []

    async def get_nodes_batch(ids):
        calls.append(list(ids))
        if len(calls) == 1:
            raise RuntimeError("exact lookup unavailable")
        return {name: {"description": "vector"} for name in ids}

    graph = _graph(get_nodes_batch, degrees={"Vector One": 4})
    vdb = _VDB([{"entity_name": "Vector One", "created_at": 9}])

    result = await _search(
        graph,
        vdb,
        _param(mode="local", top_k=5, exact_entity_match=True),
        "Acme Corp",
    )

    assert [e["entity_name"] for e in result["final_entities"]] == ["Vector One"]
    assert result["final_entities"][0]["rank"] == 4
    assert result["exact_entity_matches"] == []
    warnings = [
        record.getMessage()
        for record in lightrag_log_records
        if record.levelname == "WARNING"
    ]
    assert any("Exact entity-name lookup failed" in message for message in warnings)


class _Characters:
    def encode(self, content):
        return list(map(ord, content))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


@pytest.mark.asyncio
async def test_query_data_metadata_reports_exact_entity_matches(monkeypatch):
    config = {
        "tokenizer": Tokenizer("characters", _Characters()),
        "role_llm_funcs": {"query": AsyncMock(), "keyword": AsyncMock()},
    }
    search = {
        "final_entities": [
            {
                "entity_name": "Alice Chen",
                "entity_type": "person",
                "description": "exact Alice",
                "source_id": "chunk-1",
            }
        ],
        "final_relations": [],
        "vector_chunks": [],
        "chunk_tracking": {},
        "query_embedding": None,
        "exact_entity_matches": ["Alice Chen"],
    }
    monkeypatch.setattr(operate, "_perform_kg_search", AsyncMock(return_value=search))
    monkeypatch.setattr(operate, "_merge_all_chunks", AsyncMock(return_value=[]))

    result = await kg_query(
        "Who is Alice?",
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        _param(
            mode="local",
            only_need_context=True,
            enable_rerank=False,
            ll_keywords=["Alice Chen"],
            exact_entity_match=True,
        ),
        config,
    )

    assert result.raw_data["metadata"]["exact_entity_matches"] == ["Alice Chen"]


class _Cache:
    def __init__(self):
        self.global_config = {"enable_llm_cache": True}
        self.store = {}

    async def get_by_id(self, key):
        return self.store.get(key)

    async def upsert(self, entries):
        self.store.update(entries)


class _Model:
    def __init__(self):
        self.calls = 0

    async def __call__(self, *_args, **_kwargs):
        self.calls += 1
        return f"answer-{self.calls}"


class _TextChunks:
    def __init__(self, config):
        self.global_config = config


@pytest.fixture
def stub_query_context(monkeypatch):
    async def fake_keywords(*_args, **_kwargs):
        return "", "topic"

    async def fake_context(*_args, **_kwargs):
        return QueryContextResult(
            context="ctx", raw_data={"metadata": {"processing_info": {}}}
        )

    monkeypatch.setattr(operate, "get_keywords_from_query", fake_keywords)
    monkeypatch.setattr(operate, "_build_query_context", fake_context)


@pytest.mark.asyncio
async def test_answer_cache_key_changes_only_when_exact_entity_match_is_on(
    stub_query_context,
):
    config = {
        "tokenizer": Tokenizer("fake", _Characters()),
        "role_llm_funcs": {"query": _Model()},
        "addon_params": {"language": "en"},
        "related_chunk_number": 1,
        "kg_chunk_pick_method": "WEIGHT",
        "rerank_model_func": None,
        "min_rerank_score": 0.0,
        "max_total_tokens": 4096,
    }
    model = config["role_llm_funcs"]["query"]
    cache = _Cache()

    async def run(exact):
        return await kg_query(
            "query",
            None,
            None,
            None,
            _TextChunks(config),
            _param(
                mode="local",
                enable_rerank=True,
                ll_keywords=["topic"],
                exact_entity_match=exact,
            ),
            config,
            hashing_kv=cache,
        )

    await run(False)
    await run(False)
    assert model.calls == 1
    await run(True)
    assert model.calls == 2
    assert len(cache.store) == 2
    await run(True)
    assert model.calls == 2
