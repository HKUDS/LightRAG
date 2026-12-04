"""Local retrieval reads a bounded set of relation candidates from the graph."""

from __future__ import annotations

import random

import networkx as nx
import pytest

import lightrag.operate as operate
from lightrag.base import QueryParam
from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.operate import (
    _find_most_related_edges_from_entities,
    _relation_candidate_limit,
)

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def _shared_data():
    finalize_share_data()
    initialize_share_data()
    yield
    finalize_share_data()


def _ba_graph() -> nx.Graph:
    """Barabasi-Albert graph: hubs, and weights from two values so ties are common."""
    graph = nx.barabasi_albert_graph(120, 2, seed=7)
    graph = nx.relabel_nodes(graph, {n: f"e{n:03d}" for n in graph.nodes})
    rng = random.Random(7)
    for u, v in graph.edges:
        graph.edges[u, v]["weight"] = rng.choice([1.0, 2.0])
    return graph


async def _storage(
    tmp_path, graph, limit_enabled=True, storage_cls=NetworkXStorage
) -> NetworkXStorage:
    storage = storage_cls(
        namespace="chunk_entity_relation",
        workspace="ws",
        global_config={
            "working_dir": str(tmp_path),
            "enable_relation_candidate_limit": limit_enabled,
        },
        embedding_func=None,
    )
    await storage.initialize()
    for node in graph.nodes:
        await storage.upsert_node(node, {"entity_id": node})
    for u, v, data in graph.edges(data=True):
        await storage.upsert_edge(u, v, {"weight": data["weight"]})
    return storage


def _seeds(graph) -> list[str]:
    by_degree = sorted(graph.nodes, key=lambda n: (-graph.degree[n], n))
    return by_degree[:3] + sorted(graph.nodes)[40:45]


@pytest.mark.asyncio
async def test_default_ranked_edges_match_edge_degrees(tmp_path):
    graph = _ba_graph()
    seeds = _seeds(graph)
    storage = await _storage(tmp_path, graph)

    edges, total = await storage.get_ranked_edges_batch(seeds + ["missing"], None)

    pairs = [(src, tgt) for src, tgt, _ in edges]
    assert set(pairs) == {tuple(sorted(e)) for s in seeds for e in graph.edges(s)}
    assert total == len(pairs)
    degrees = await storage.edge_degrees_batch(pairs)
    assert [rank for *_, rank in edges] == [degrees[p] for p in pairs]
    assert await storage.get_ranked_edges_batch(seeds, 3) == (edges[:3], total)


async def _pairs(storage, seeds):
    edges = await _find_most_related_edges_from_entities(
        [{"entity_name": s} for s in seeds], QueryParam(), storage
    )
    return [e["src_tgt"] for e in edges]


def _force_limit(monkeypatch, limit):
    monkeypatch.setattr(operate, "RELATION_CANDIDATE_LIMIT_FLOOR", limit)
    monkeypatch.setattr(operate, "RELATION_CANDIDATE_LIMIT_MULTIPLIER", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 40, None])
async def test_bounded_result_is_the_top_of_the_unbounded_one(
    tmp_path, monkeypatch, lightrag_log_records, limit
):
    graph = _ba_graph()
    seeds = _seeds(graph)
    unbounded = await _pairs(await _storage(tmp_path, graph, False), seeds)
    limit = limit or len(unbounded)
    storage = await _storage(tmp_path, graph)
    fetched = []
    get_edges_batch = storage.get_edges_batch

    async def spy(pairs):
        fetched.extend(pairs)
        return await get_edges_batch(pairs)

    monkeypatch.setattr(storage, "get_edges_batch", spy)
    _force_limit(monkeypatch, limit)

    bounded = await _pairs(storage, seeds)

    # Independent of the storage: rank is the sum of the endpoint degrees.
    ranked = sorted(
        set(unbounded), key=lambda p: (-graph.degree[p[0]] - graph.degree[p[1]], p)
    )
    kept = set(ranked[:limit])
    assert bounded == [p for p in unbounded if p in kept]
    assert len(fetched) == len(kept)
    hits = [r for r in lightrag_log_records if "limit hit" in r.getMessage()]
    assert len(hits) == (limit < len(unbounded))


@pytest.mark.parametrize(
    "enabled,max_relation_tokens,expected",
    [(True, 8000, 2000), (True, 16000, 4000), (False, 8000, None)],
)
def test_relation_candidate_limit(enabled, max_relation_tokens, expected):
    class _Storage:
        global_config = {"enable_relation_candidate_limit": enabled}

    param = QueryParam(max_relation_tokens=max_relation_tokens)
    assert _relation_candidate_limit(param, _Storage()) == expected


class _ShufflingStorage(NetworkXStorage):
    """Returns the right edges in any order, as an override may."""

    shuffle_seed = 0

    async def get_ranked_edges_batch(self, node_ids, limit):
        edges, total = await super().get_ranked_edges_batch(node_ids, limit)
        random.Random(self.shuffle_seed).shuffle(edges)
        return edges, total


@pytest.mark.asyncio
async def test_order_does_not_depend_on_storage_order(tmp_path):
    graph = _ba_graph()
    seeds = _seeds(graph)
    storage = await _storage(tmp_path, graph, storage_cls=_ShufflingStorage)

    results = []
    for seed in range(3):
        storage.shuffle_seed = seed
        results.append(await _pairs(storage, seeds))

    # Independent of the code under test: rank, then weight, then pair.
    def oracle_key(pair):
        rank = graph.degree[pair[0]] + graph.degree[pair[1]]
        return (-rank, -graph.edges[pair]["weight"], pair)

    expected = sorted(
        {tuple(sorted(e)) for s in seeds for e in graph.edges(s)}, key=oracle_key
    )
    assert results == [expected] * 3
