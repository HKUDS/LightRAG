"""Read-path contract Neo4JStorage shares with the other graph backends.

``get_node_edges`` must return None for a node that does not exist and ``[]``
for one that exists with no relations. Answering ``[]`` for both makes a
deleted entity indistinguishable from an isolated one, which is the whole point
of the ``list | None`` return type in BaseGraphStorage.
"""

import pytest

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
@pytest.mark.parametrize(
    ("method", "ids", "records", "sent_ids", "expected"),
    [
        pytest.param(
            "node_degrees_batch",
            ["A", "B", "A"],
            # One row per entity_id: the query sums the vertices sharing it.
            [{"entity_id": "A", "degree": 5}],
            ["A", "B"],
            {"A": 5, "B": 0},
            id="degrees",
        ),
        pytest.param(
            "get_nodes_edges_batch",
            ["A", "ghost", "A"],
            [
                {
                    "queried_id": "A",
                    "node_entity_id": "A",
                    "connected_entity_id": "B",
                    "start_entity_id": "B",
                }
            ],
            ["A", "ghost"],
            {"A": [("B", "A")], "ghost": []},
            id="edges",
        ),
        pytest.param(
            "get_nodes_batch",
            ["A"],
            [
                {"entity_id": "A", "n": {"entity_id": "A", "description": "first"}},
                {"entity_id": "A", "n": {"entity_id": "A", "description": "twin"}},
            ],
            ["A"],
            {"A": {"entity_id": "A", "description": "first"}},
            id="nodes",
        ),
    ],
)
async def test_batch_reads_go_by_entity_id(method, ids, records, sent_ids, expected):
    """Nothing makes entity_id unique in a workspace, and a caller may repeat an
    id: the batch reads answer per entity_id, as the scalar reads do.

    No existing test drives these three methods on Neo4j.
    """
    storage, calls = _make_storage(records)

    assert await getattr(storage, method)(ids) == expected

    query, params = calls[0]
    # A repeated id would be unwound twice: summed twice, or every edge twice.
    assert params == {"node_ids": sent_ids}
    if method == "node_degrees_batch":
        assert "RETURN id AS entity_id, sum(vertex_degree) AS degree" in query


@pytest.mark.asyncio
async def test_get_ranked_edges_batch_cuts_in_the_query():
    storage, calls = _make_storage(
        [{"total": 3, "kept": [["Hub", "Beta", 7], ["Alpha", "Hub", 7]]}]
    )

    edges, total = await storage.get_ranked_edges_batch(["Hub"], 2)

    assert (edges, total) == ([("Beta", "Hub", 7), ("Alpha", "Hub", 7)], 3)
    query, params = calls[0]
    assert params == {"node_ids": ["Hub"], "limit": 2}
    # By entity_id, not by vertex: vertices sharing one are a single entity, so
    # they must not become duplicate rows, and their degrees are summed.
    assert "THEN n.entity_id ELSE m.entity_id END AS src" in query
    # The null filter is on the projected pair: on m in the MATCH, Neo4j starts
    # from an index scan of every neighbour instead of from the seeds.
    assert "WITH src, tgt WHERE src IS NOT NULL" in query
    assert "m.entity_id IS NOT NULL" not in query
    assert "RETURN sum(vertex_degree) AS src_degree" in query
    assert "src_degree + tgt_degree AS rank" in query
    assert "ORDER BY rank DESC, src ASC, tgt ASC" in query
    assert "edges[..$limit]" in query


@pytest.mark.asyncio
async def test_get_edges_batch_skips_query_for_empty_input():
    storage, calls = _make_storage([])

    assert await storage.get_edges_batch([]) == {}
    assert calls == []


@pytest.mark.asyncio
async def test_get_edges_batch_omits_missing_edges():
    """A failed MATCH emits no row for the missing pair."""
    storage, calls = _make_storage([])

    assert await storage.get_edges_batch([{"src": "A", "tgt": "B"}]) == {}

    query, params = calls[0]
    assert "-[r:DIRECTED]-" in query
    assert params == {"pairs": [{"src": "A", "tgt": "B"}]}


@pytest.mark.asyncio
async def test_get_edges_batch_returns_existing_edge_with_defaults():
    stored_properties = {"weight": 2.0, "description": "A to B"}
    storage, _ = _make_storage(
        [{"src_id": "A", "tgt_id": "B", "edges": [stored_properties]}]
    )

    assert await storage.get_edges_batch([{"src": "A", "tgt": "B"}]) == {
        ("A", "B"): {
            "weight": 2.0,
            "source_id": None,
            "description": "A to B",
            "keywords": None,
        }
    }
    assert stored_properties == {"weight": 2.0, "description": "A to B"}
