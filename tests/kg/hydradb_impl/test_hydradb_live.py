"""``HydraDBGraphStorage`` against a live, disposable HydraDB node.

Opt in with ``--run-integration`` and ``HYDRADB_URL`` (plus
``HYDRADB_AUTH_TOKEN`` / ``HYDRADB_NAMESPACE`` as the node requires). Each run
uses its own workspaces and drops them, so it can share a graph with other
data. The cross-backend contract runs separately:
``LIGHTRAG_GRAPH_STORAGE=HydraDBGraphStorage`` with
``tests/kg/test_graph_storage.py``.
"""

import os
import uuid

import pytest

from lightrag.kg.hydradb_impl import HydraDBGraphStorage
from lightrag.kg.shared_storage import initialize_share_data

pytestmark = pytest.mark.integration


@pytest.fixture
async def workspaces():
    if not os.environ.get("HYDRADB_URL"):
        pytest.skip("HYDRADB_URL is not set")
    initialize_share_data()
    run = uuid.uuid4().hex[:12]
    storages = [
        HydraDBGraphStorage(
            namespace="chunk_entity_relation",
            # The second name is not a plain identifier: it takes the digest label.
            workspace=name,
            global_config={"max_graph_nodes": 1000},
            embedding_func=None,
        )
        for name in (f"live_{run}_a", f"live-{run}.b")
    ]
    try:
        for storage in storages:
            await storage.initialize()
        yield storages
    finally:
        for storage in storages:
            if storage._session is not None:
                await storage.drop()
                await storage.finalize()


async def test_workspaces_are_isolated_and_drop_is_scoped(workspaces):
    first, second = workspaces
    await first.upsert_nodes_batch(
        [("Alice", {"entity_id": "Alice", "tag": "first"}), ("Bob", {"tag": "b"})]
    )
    await first.upsert_edge("Alice", "Bob", {"weight": 2.0})
    await second.upsert_node("Alice", {"entity_id": "Alice", "tag": "second"})

    assert (await first.get_node("Alice"))["tag"] == "first"
    assert (await second.get_node("Alice"))["tag"] == "second"
    assert await second.get_all_labels() == ["Alice"]
    assert await second.node_degree("Alice") == 0
    assert await second.has_edge("Alice", "Bob") is False
    # An edge whose endpoint does not exist in the workspace is not created.
    await second.upsert_edge("Alice", "Bob", {"weight": 1.0})
    assert await second.get_all_edges() == []

    assert (await first.drop())["status"] == "success"
    assert await first.get_all_labels() == []
    assert (await second.get_node("Alice"))["tag"] == "second"


async def test_scans_and_batches_cross_the_server_page_and_batch_limits(workspaces):
    storage, _ = workspaces
    names = [f"N{i:04d}" for i in range(2500)]
    await storage.upsert_nodes_batch(
        [(name, {"entity_id": name, "description": "é" * 200}) for name in names]
    )
    await storage.upsert_edges_batch(
        [(a, b, {"weight": 1.0}) for a, b in zip(names, names[1:])]
    )

    assert await storage.get_all_labels() == names
    assert await storage.has_nodes_batch(names + ["absent"]) == set(names)
    batches = [len(batch) async for batch in storage.iter_edges(1000)]
    assert sum(batches) == 2499 and max(batches) <= 1000
    degrees = await storage.node_degrees_batch(names)
    assert (degrees["N0000"], degrees["N1200"], degrees["N2499"]) == (1, 2, 1)

    graph = await storage.get_knowledge_graph("N1200", max_depth=2, max_nodes=1000)
    assert sorted(node.id for node in graph.nodes) == names[1198:1203]
    assert len(graph.edges) == 4 and graph.is_truncated is False

    await storage.remove_nodes(names[:2000])
    assert await storage.get_all_labels() == names[2000:]
    assert len(await storage.get_all_edges()) == 499
