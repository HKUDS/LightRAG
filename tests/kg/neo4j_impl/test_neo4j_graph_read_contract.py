"""Read-path contracts Neo4JStorage shares with the other graph backends.

``get_node_edges`` must return None for a node that does not exist and ``[]``
for one that exists with no relations. Answering ``[]`` for both makes a
deleted entity indistinguishable from an isolated one, which is the whole point
of the ``list | None`` return type in BaseGraphStorage.

``get_knowledge_graph("*")`` must raise when its query fails: an empty result
means the graph holds no entities.
"""

import pytest
from neo4j import exceptions as neo4j_exceptions

from lightrag.kg.neo4j_impl import Neo4JStorage


pytestmark = pytest.mark.offline


class _FakeNode(dict):
    """Neo4j node stand-in: property access via .get(), truthy when populated."""


class _FakeResult:
    def __init__(self, records):
        self._records = list(records)
        self.consumed = False

    def __aiter__(self):
        self._iter = iter(self._records)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration

    async def single(self):
        return self._records[0] if self._records else None

    async def consume(self):
        self.consumed = True
        return None


class _FakeSession:
    def __init__(self, result, calls):
        self._result = result
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, **params):
        self._calls.append((query, params))
        return self._result


class _FakeDriver:
    def __init__(self, result, calls):
        self._result = result
        self._calls = calls

    def session(self, **kwargs):
        return _FakeSession(self._result, self._calls)


def _make_storage(records):
    calls = []
    storage = Neo4JStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )
    storage._driver = _FakeDriver(_FakeResult(records), calls)
    storage._DATABASE = "neo4j"
    return storage, calls


@pytest.mark.asyncio
async def test_get_node_edges_returns_none_for_missing_node():
    """Zero rows means the anchor MATCH never bound n: no such node."""
    storage, _ = _make_storage([])

    assert await storage.get_node_edges("NoSuchEntity") is None


@pytest.mark.asyncio
async def test_get_node_edges_returns_empty_list_for_isolated_node():
    """An existing node with no relations still yields one row from the
    OPTIONAL MATCH, with a NULL connected node."""
    storage, _ = _make_storage(
        [{"n": _FakeNode(entity_id="Lonely"), "r": None, "connected": None}]
    )

    assert await storage.get_node_edges("Lonely") == []


@pytest.mark.asyncio
async def test_get_node_edges_returns_connected_pairs():
    storage, _ = _make_storage(
        [
            {
                "n": _FakeNode(entity_id="Alpha"),
                "r": object(),
                "connected": _FakeNode(entity_id="Beta"),
            },
            {
                "n": _FakeNode(entity_id="Alpha"),
                "r": object(),
                "connected": _FakeNode(entity_id="Gamma"),
            },
        ]
    )

    assert await storage.get_node_edges("Alpha") == [
        ("Alpha", "Beta"),
        ("Alpha", "Gamma"),
    ]


@pytest.mark.asyncio
async def test_get_nodes_edges_batch_lists_a_repeated_id_once():
    """A repeated id would be unwound twice and list every edge twice.

    No existing test drives ``get_nodes_edges_batch`` on Neo4j.
    """
    # The whole batch is one record: per seed, [queried id, node id,
    # [neighbour, start node] pairs]. An isolated node has no pairs.
    storage, calls = _make_storage(
        [
            {
                "rows": [
                    ["A", "A", [["B", "B"], ["C", "A"]]],
                    ["Lonely", "Lonely", []],
                ]
            }
        ]
    )

    edges = await storage.get_nodes_edges_batch(["A", "Lonely", "ghost", "A"])

    # Stored direction kept; [] for the isolated and the missing node.
    assert edges == {"A": [("B", "A"), ("A", "C")], "Lonely": [], "ghost": []}
    query, params = calls[0]
    assert params == {"node_ids": ["A", "Lonely", "ghost"]}
    assert "RETURN collect([id, n.entity_id, incident]) AS rows" in query


@pytest.mark.asyncio
async def test_get_nodes_batch_reads_one_record():
    """Neither the workspace label nor a missing id reaches the result."""
    storage, calls = _make_storage(
        [
            {
                "rows": [
                    ["A", {"entity_id": "A", "labels": ["test", "concept"]}],
                    ["B", {"entity_id": "B", "description": "b"}],
                ]
            }
        ]
    )

    nodes = await storage.get_nodes_batch(["A", "B", "ghost"])

    assert nodes == {
        "A": {"entity_id": "A", "labels": ["concept"]},
        "B": {"entity_id": "B", "description": "b"},
    }
    query, params = calls[0]
    assert params == {"node_ids": ["A", "B", "ghost"]}
    assert "RETURN collect([n.entity_id, properties(n)]) AS rows" in query


@pytest.mark.asyncio
async def test_node_degrees_batch_reads_one_record_and_zero_fills():
    storage, calls = _make_storage([{"rows": [["A", 3], ["B", 0]]}])

    degrees = await storage.node_degrees_batch(["A", "B", "ghost"])

    assert degrees == {"A": 3, "B": 0, "ghost": 0}
    assert "RETURN collect([n.entity_id, count { (n)--() }]) AS rows" in calls[0][0]


@pytest.mark.asyncio
async def test_has_nodes_batch_reads_one_record():
    storage, calls = _make_storage([{"ids": ["A"]}])

    assert await storage.has_nodes_batch(["A", "ghost"]) == {"A"}
    query, params = calls[0]
    assert params == {"ids": ["A", "ghost"]}
    assert "RETURN collect(n.entity_id) AS ids" in query


@pytest.mark.asyncio
async def test_get_ranked_edges_batch_cuts_in_the_query():
    storage, calls = _make_storage(
        [{"total": 3, "kept": [["Hub", "Beta", 7], ["Alpha", "Hub", 7]]}]
    )

    edges, total = await storage.get_ranked_edges_batch(["Hub"], 2)

    assert (edges, total) == ([("Beta", "Hub", 7), ("Alpha", "Hub", 7)], 3)
    query, params = calls[0]
    assert params == {"node_ids": ["Hub"], "limit": 2}
    assert "count { (a)--() } + count { (b)--() } AS rank" in query
    assert "ORDER BY rank DESC, src ASC, tgt ASC" in query
    assert "edges[..$limit]" in query


@pytest.mark.asyncio
async def test_get_edges_batch_skips_query_for_empty_input():
    storage, calls = _make_storage([])

    assert await storage.get_edges_batch([]) == {}
    assert calls == []


@pytest.mark.asyncio
async def test_get_edges_batch_omits_missing_edges():
    """A failed MATCH leaves the pair out of the collected rows."""
    storage, calls = _make_storage([{"rows": []}])

    assert await storage.get_edges_batch([{"src": "A", "tgt": "B"}]) == {}

    query, params = calls[0]
    assert "-[r:DIRECTED]-" in query
    assert params == {"pairs": [{"src": "A", "tgt": "B"}]}


@pytest.mark.asyncio
async def test_get_edges_batch_returns_existing_edges_with_defaults():
    """The whole batch arrives as one record, one row per (src, tgt) pair."""
    stored_properties = {"weight": 2.0, "description": "A to B"}
    storage, calls = _make_storage(
        [
            {
                "rows": [
                    ["A", "B", [stored_properties]],
                    ["C", "D", [{"description": "C to D", "keywords": "k"}]],
                ]
            }
        ]
    )

    assert await storage.get_edges_batch(
        [{"src": "A", "tgt": "B"}, {"src": "C", "tgt": "D"}]
    ) == {
        ("A", "B"): {
            "weight": 2.0,
            "source_id": None,
            "description": "A to B",
            "keywords": None,
        },
        ("C", "D"): {
            "weight": 1.0,
            "source_id": None,
            "description": "C to D",
            "keywords": "k",
        },
    }
    assert stored_properties == {"weight": 2.0, "description": "A to B"}

    query, _ = calls[0]
    assert "collect(properties(r)) AS edges" in query
    assert "RETURN collect([src_id, tgt_id, edges]) AS rows" in query


@pytest.mark.asyncio
async def test_get_knowledge_graph_star_raises_on_client_error():
    """A transaction timeout is a ClientError, and "*" has no APOC fallback."""
    storage, _ = _make_storage([])

    class _FailingSession(_FakeSession):
        async def run(self, query, parameters=None, **params):
            raise neo4j_exceptions.ClientError("transaction timed out")

    storage._driver.session = lambda **kwargs: _FailingSession(None, [])

    with pytest.raises(neo4j_exceptions.ClientError, match="transaction timed out"):
        await storage.get_knowledge_graph("*")
