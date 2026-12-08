"""Regression tests for truncation in the Neo4j plain-Cypher fallback.

This is the pure-Cypher BFS fallback used when the APOC plugin is unavailable.
It used to set ``is_truncated = True`` unconditionally the instant the node
cap was reached, without checking whether the queue actually still held an
unvisited, in-depth-limit candidate -- so a graph whose full node count
exactly equals ``max_nodes`` was falsely reported as truncated. It also
returned the edges to neighbors it had queued but the node cap then turned
away, so a capped result carried edges to nodes it did not contain.

These tests run without a live Neo4j instance, mirroring the fake
driver/session style in ``test_workspace_label_injection.py``.
"""

import pytest
from neo4j.exceptions import ClientError

from lightrag.kg.neo4j_impl import Neo4JStorage


pytestmark = pytest.mark.offline


class _FakeNode(dict):
    """Minimal stand-in for a neo4j Node: dict-like plus a `._properties`."""

    def __init__(self, entity_id: str):
        props = {"entity_id": entity_id}
        super().__init__(props)
        self._properties = props


class _FakeRel(dict):
    """Minimal stand-in for a neo4j Relationship: dict-like plus `.type`."""

    def __init__(self, rel_type: str = "RELATED"):
        super().__init__({"weight": 1.0})
        self.type = rel_type


class _FakeResult:
    def __init__(self, records: list):
        self._records = records

    async def single(self):
        return self._records[0] if self._records else None

    async def fetch(self, n: int):
        return self._records[:n]

    async def consume(self):
        return None


class _FakeSession:
    """Simulates missing APOC and serves the fallback's start node and neighbors."""

    def __init__(self, node_docs: dict, edges_by_node: dict):
        self._node_docs = node_docs
        self._edges_by_node = edges_by_node

    async def run(self, query, entity_id=None, **kwargs):
        if "apoc.path.subgraphAll" in query:
            raise ClientError("apoc.path.subgraphAll is unavailable")
        if "RETURN id(n) as node_id, n" in query:
            node = self._node_docs.get(entity_id)
            return _FakeResult([{"n": node, "node_id": 1}] if node else [])
        return _FakeResult(self._edges_by_node.get(entity_id, []))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeDriver:
    def __init__(self, session: _FakeSession):
        self._session = session

    def session(self, **kwargs):
        return self._session


def _make_storage(node_docs: dict, edges_by_node: dict) -> Neo4JStorage:
    storage = Neo4JStorage(
        namespace="test", global_config={}, embedding_func=None, workspace="ws"
    )
    storage._driver = _FakeDriver(_FakeSession(node_docs, edges_by_node))
    storage._DATABASE = None
    return storage


def _edge(edge_id: str, target_entity_id: str) -> dict:
    return {"r": _FakeRel(), "b": _FakeNode(target_entity_id), "edge_id": edge_id}


def _hub_result(kept_leaves: int):
    """Nodes and (source, target) pairs of a Hub walk keeping L0..L<kept-1>."""
    leaves = [f"L{i}" for i in range(kept_leaves)]
    return {"Hub", *leaves}, [("Hub", leaf) for leaf in sorted(leaves)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("leaf_count", "start", "max_nodes", "expected"),
    [
        # Queued neighbors the node cap turns away must take their edges along.
        pytest.param(5, "Hub", 3, (*_hub_result(2), True), id="node-cap"),
        pytest.param(
            1000, "Hub", 5000, (*_hub_result(1000), False), id="at-scan-limit"
        ),
        pytest.param(
            1001, "Hub", 5000, (*_hub_result(1000), True), id="over-scan-limit"
        ),
        # The hub sits at max_depth, where its neighbors are never queued: the
        # cut scan drops nothing the depth limit would have returned.
        pytest.param(
            1001,
            "L0",
            5000,
            ({"L0", "Hub"}, [("L0", "Hub")], False),
            id="over-scan-limit-at-max-depth",
        ),
    ],
)
async def test_robust_fallback_truncation_around_a_hub(
    leaf_count, start, max_nodes, expected
):
    """(nodes, edges, is_truncated) of a capped walk from or onto a star hub."""
    leaves = [f"L{i}" for i in range(leaf_count)]
    storage = _make_storage(
        {"Hub": _FakeNode("Hub"), "L0": _FakeNode("L0")},
        {
            "Hub": [_edge(f"e{i}", leaf) for i, leaf in enumerate(leaves)],
            **{leaf: [_edge(f"e{i}", "Hub")] for i, leaf in enumerate(leaves)},
        },
    )
    storage.global_config["max_graph_nodes"] = 5000

    graph = await storage.get_knowledge_graph(start, max_depth=1, max_nodes=max_nodes)

    assert (
        {node.id for node in graph.nodes},
        sorted((edge.source, edge.target) for edge in graph.edges),
        graph.is_truncated,
    ) == expected


@pytest.mark.asyncio
async def test_robust_fallback_duplicate_queue_entries_not_falsely_truncated():
    """Diamond graph (A->B, A->C, B->D, C->D) with max_nodes=4: all four
    nodes exactly fill the cap, so the graph must not be reported truncated.
    D is reachable via two parents and gets queued twice before ever being
    visited; the duplicate entry must be dropped by the visited check, not
    misread as a real candidate that didn't fit under the cap."""
    node_docs = {n: _FakeNode(n) for n in ["A", "B", "C", "D"]}
    edges_by_node = {
        "A": [_edge("e1", "B"), _edge("e2", "C")],
        "B": [_edge("e1", "A"), _edge("e3", "D")],
        "C": [_edge("e2", "A"), _edge("e4", "D")],
        "D": [_edge("e3", "B"), _edge("e4", "C")],
    }
    storage = _make_storage(node_docs, edges_by_node)

    result = await storage._robust_fallback("A", max_depth=5, max_nodes=4)

    assert {n.id for n in result.nodes} == {"A", "B", "C", "D"}
    assert result.is_truncated is False
    assert sorted(edge.id for edge in result.edges) == ["e1", "e2", "e3", "e4"]
