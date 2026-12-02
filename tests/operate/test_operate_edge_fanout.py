"""Local retrieval reads a bounded set of relation candidates from the graph."""

from __future__ import annotations

import random

import networkx as nx
import pytest

from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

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


async def _storage(tmp_path, graph, limit_enabled=True) -> NetworkXStorage:
    storage = NetworkXStorage(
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
