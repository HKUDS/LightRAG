"""``get_nodes_batch`` / ``get_edges_batch`` are one UNWIND query each.

Without these overrides ``MemgraphStorage`` inherited the serial base
fallback, one round trip per id, which ``ainsert_custom_kg`` runs with every
touched entity lock held. Each batch read must answer exactly what the scalar
``get_node`` / ``get_edge`` answer for the same id.
"""

import pytest

from lightrag.kg.memgraph_impl import MemgraphStorage

pytestmark = pytest.mark.offline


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


class _FakeSession:
    def __init__(self, driver):
        self._driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, parameters=None, **kwargs):
        self._driver.runs.append((query, kwargs))
        if self._driver.run_error is not None:
            raise self._driver.run_error
        return self._driver.result


class _FakeDriver:
    def __init__(self, records=(), run_error=None):
        self.result = _FakeResult(records)
        self.run_error = run_error
        self.runs: list[tuple[str, dict]] = []

    def session(self, **kwargs):
        return _FakeSession(self)


def _storage(driver: _FakeDriver) -> MemgraphStorage:
    storage = MemgraphStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )
    storage._driver = driver
    storage._DATABASE = "memgraph"
    return storage


@pytest.mark.asyncio
async def test_get_nodes_batch_is_one_query_with_get_node_results():
    label = "test"
    # The whole batch arrives as one record of [id, properties] rows.
    driver = _FakeDriver(
        [
            {
                "rows": [
                    ["A", {"entity_id": "A", "labels": [label, "concept"]}],
                    # A duplicate keeps the first node, as get_node does.
                    ["A", {"entity_id": "A", "description": "dup"}],
                    ["B", {"entity_id": "B"}],
                ]
            }
        ]
    )
    storage = _storage(driver)
    assert storage._get_workspace_label() == label

    nodes = await storage.get_nodes_batch(["A", "B", "Missing", "A"])

    assert len(driver.runs) == 1
    query, params = driver.runs[0]
    assert "UNWIND $ids" in query and f"`{label}`" in query
    assert "RETURN collect([id, properties(n)]) AS rows" in query
    assert params == {"ids": ["A", "B", "Missing"]}
    assert nodes == {
        "A": {"entity_id": "A", "labels": ["concept"]},
        "B": {"entity_id": "B"},
    }
    assert driver.result.consumed


@pytest.mark.asyncio
async def test_get_edges_batch_is_one_query_keyed_as_requested():
    # The whole batch arrives as one record of [src, tgt, properties] rows.
    driver = _FakeDriver(
        [
            {
                "rows": [
                    [
                        "B",
                        "A",
                        {
                            "weight": 2.0,
                            "source_id": "c1",
                            "description": "d",
                            "keywords": "k",
                        },
                    ],
                    ["B", "A", {"weight": 9.0}],
                    # A missing core property gets get_edge's default.
                    ["A", "C", {"source_id": "c2"}],
                ]
            }
        ]
    )
    storage = _storage(driver)

    edges = await storage.get_edges_batch(
        [{"src": "B", "tgt": "A"}, {"src": "A", "tgt": "C"}, {"src": "X", "tgt": "Y"}]
    )

    assert len(driver.runs) == 1
    query, params = driver.runs[0]
    assert "UNWIND $pairs" in query and "-[r]-" in query
    # The expand starts at the end with fewer relationships, never at a
    # hub just because it is the pair's src.
    assert "degree(start) <= degree(end)" in query
    assert "MATCH (lo)-[r]-(hi)" in query
    # Parallel edges come back in no fixed order; the lowest id is kept.
    assert "ORDER BY id(r)" in query
    assert "RETURN collect(" in query
    assert params == {
        "pairs": [
            {"src": "B", "tgt": "A"},
            {"src": "A", "tgt": "C"},
            {"src": "X", "tgt": "Y"},
        ]
    }
    assert edges == {
        ("B", "A"): {
            "weight": 2.0,
            "source_id": "c1",
            "description": "d",
            "keywords": "k",
        },
        ("A", "C"): {
            "weight": 1.0,
            "source_id": "c2",
            "description": None,
            "keywords": None,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "arg"),
    [
        ("get_nodes_batch", (["A"],)),
        ("get_edges_batch", ([{"src": "A", "tgt": "B"}],)),
        ("get_ranked_edges_batch", (["A"], 5)),
        ("node_degrees_batch", (["A"],)),
        ("edge_degrees_batch", ([("A", "B")],)),
        ("get_nodes_edges_batch", (["A"],)),
    ],
)
async def test_batch_read_failure_propagates(method, arg):
    driver = _FakeDriver(run_error=RuntimeError("memgraph down"))
    with pytest.raises(RuntimeError, match="memgraph down"):
        await getattr(_storage(driver), method)(*arg)
    assert len(driver.runs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "extra", "expected"),
    [
        ("get_nodes_batch", (), {}),
        ("get_edges_batch", (), {}),
        ("get_ranked_edges_batch", (5,), ([], 0)),
        ("node_degrees_batch", (), {}),
        ("edge_degrees_batch", (), {}),
        ("get_nodes_edges_batch", (), {}),
    ],
)
async def test_empty_batch_issues_no_query(method, extra, expected):
    driver = _FakeDriver()
    assert await getattr(_storage(driver), method)([], *extra) == expected
    assert driver.runs == []


@pytest.mark.asyncio
async def test_get_ranked_edges_batch_cuts_in_the_query():
    driver = _FakeDriver(
        [{"total": 3, "kept": [["Hub", "Beta", 7], ["Alpha", "Hub", 6]]}]
    )

    edges, total = await _storage(driver).get_ranked_edges_batch(["Hub"], 2)

    # Only the kept rows come back, each pair re-sorted in Python.
    assert (edges, total) == ([("Beta", "Hub", 7), ("Alpha", "Hub", 6)], 3)
    assert len(driver.runs) == 1
    query, params = driver.runs[0]
    assert params == {"node_ids": ["Hub"], "limit": 2}
    # The seed has its own MATCH: as one pattern Memgraph starts from the
    # neighbour's entity_id index and scans every node per seed.
    query = " ".join(query.split())
    assert (
        "MATCH (n:`test` {entity_id: id}) OPTIONAL MATCH (n)-[]-(m:`test`) "
        "WHERE m.entity_id IS NOT NULL WITH n, m WHERE m IS NOT NULL"
    ) in query
    # By entity_id, not by vertex: duplicate vertices are one entity, as in
    # node_degree, so they must not become duplicate rows.
    assert "THEN n.entity_id ELSE m.entity_id END AS src" in query
    assert "count { (:`test` {entity_id: src})--() }" in query
    assert "count { (:`test` {entity_id: tgt})--() }" in query
    assert "ORDER BY rank DESC, src ASC, tgt ASC" in query
    assert "edges[..$limit]" in query


@pytest.mark.asyncio
async def test_degree_batches_are_one_query_answering_every_id():
    # The server answers for A only: B (no row) must still read 0.
    driver = _FakeDriver([{"rows": [["A", 3]]}])
    storage = _storage(driver)

    assert await storage.node_degrees_batch(["A", "B", "A"]) == {"A": 3, "B": 0}
    query, params = driver.runs[0]
    # A repeated id would be unwound, and so counted, twice.
    assert params == {"node_ids": ["A", "B"]}
    # Grouped by the requested id, so vertices sharing an entity_id are summed
    # as node_degree sums them; OPTIONAL MATCH counts a self-loop once.
    assert " ".join(query.split()) == (
        "UNWIND $node_ids AS id MATCH (n:`test` {entity_id: id}) "
        "OPTIONAL MATCH (n)-[r]-() WITH id, count(r) AS degree "
        "RETURN collect([id, degree]) AS rows"
    )

    driver.runs.clear()
    pairs = [("A", "B"), ("B", "A"), ("A", "A")]
    assert await storage.edge_degrees_batch(pairs) == {
        ("A", "B"): 3,
        ("B", "A"): 3,
        ("A", "A"): 6,
    }
    # One query for the distinct endpoints, not two round trips per pair.
    assert len(driver.runs) == 1
    assert sorted(driver.runs[0][1]["node_ids"]) == ["A", "B"]


@pytest.mark.asyncio
async def test_get_nodes_edges_batch_is_one_query_with_get_node_edges_results():
    # One record: per seed, its [neighbour, start node] pairs. collect()
    # drops the null an isolated node's OPTIONAL MATCH gives.
    driver = _FakeDriver(
        [
            {
                "rows": [
                    ["A", [["B", "A"], ["C", "C"], ["A", "A"]]],
                    ["Lonely", []],
                ]
            }
        ]
    )

    edges = await _storage(driver).get_nodes_edges_batch(["A", "Lonely", "ghost", "A"])

    # Stored direction kept, the self-loop once, and [] for both the isolated
    # and the missing node, as the inherited default answers.
    assert edges == {
        "A": [("A", "B"), ("C", "A"), ("A", "A")],
        "Lonely": [],
        "ghost": [],
    }
    assert len(driver.runs) == 1
    query, params = driver.runs[0]
    assert params == {"node_ids": ["A", "Lonely", "ghost"]}
    assert (
        "MATCH (n:`test` {entity_id: id}) OPTIONAL MATCH (n)-[r]-(connected:`test`) "
        "WHERE connected.entity_id IS NOT NULL"
    ) in " ".join(query.split())
    assert "RETURN collect([id, incident]) AS rows" in query


@pytest.mark.asyncio
async def test_has_nodes_batch_is_one_record_of_found_ids():
    driver = _FakeDriver([{"ids": ["A", "B"]}])

    assert await _storage(driver).has_nodes_batch(["A", "B", "ghost"]) == {"A", "B"}
    assert len(driver.runs) == 1
    query, params = driver.runs[0]
    assert params == {"ids": ["A", "B", "ghost"]}
    assert "RETURN collect(n.entity_id) AS ids" in query
    assert driver.result.consumed
