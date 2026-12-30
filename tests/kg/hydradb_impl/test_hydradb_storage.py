"""``HydraDBGraphStorage`` against a scripted HydraDB HTTP endpoint.

The fake sits at the aiohttp session, so the request body the adapter builds
and the response envelope it decodes are both the real code paths. The live
counterpart is ``test_hydradb_live.py`` plus ``tests/kg/test_graph_storage.py``.
"""

import copy
import json

import pytest

from lightrag.kg import STORAGES, verify_storage_implementation
from lightrag.kg.hydradb_impl import (
    HydraDBError,
    HydraDBGraphStorage,
    HydraDBIdentityCollisionError,
    decode_hydradb_cell,
    hydradb_relationship_id,
    hydradb_vertex_id,
    hydradb_workspace_label,
)

pytestmark = pytest.mark.offline

_dumps = json.dumps

WORKSPACE = "tenant_a"


def cell(value):
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "boolean", "value": value}
    if isinstance(value, int):
        return {"type": "integer", "value": value}
    return {"type": "string", "value": value}


def vertex(value):
    return {"type": "vertex_id", "value": value}


def node_row(entity_id, properties, workspace=WORKSPACE, stored=None):
    """A row of the label-anchored node read for ``entity_id``."""
    return [
        vertex(hydradb_vertex_id(workspace, entity_id)),
        cell(entity_id if stored is None else stored),
        cell(json.dumps(properties)),
    ]


class _Response:
    def __init__(self, status, text):
        self.status = status
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def text(self):
        return self._text


class _FakeSession:
    """Answers each request from ``handler(body)``; records every body sent."""

    def __init__(self, handler):
        self._handler = handler
        self.bodies: list[dict] = []
        self.closed = False

    def post(self, url, json=None):
        # The adapter reuses one body dict across the pages of a scan.
        body = copy.deepcopy(json)
        self.bodies.append(body)
        answer = self._handler(body)
        if isinstance(answer, _Response):
            return answer
        if isinstance(answer, list):
            answer = {"rows": answer, "next_cursor": None}
        return _Response(200, _dumps(answer))

    async def close(self):
        self.closed = True

    def writes(self):
        return [b for b in self.bodies if b["query"].startswith("UNWIND")]


def make_storage(handler, workspace=WORKSPACE):
    storage = HydraDBGraphStorage(
        namespace="chunk_entity_relation",
        workspace=workspace,
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
    )
    storage._session = _FakeSession(handler)
    storage._url = "http://hydradb.invalid/v1/graphs/default/query"
    storage._cell_id = "cell-0"
    return storage


def test_registered_as_graph_storage():
    verify_storage_implementation("GRAPH_STORAGE", "HydraDBGraphStorage")
    assert STORAGES["HydraDBGraphStorage"] == ".kg.hydradb_impl"


def test_vertex_id_is_pinned_and_scoped_by_workspace():
    # Pinned: a changed hash would orphan every stored graph.
    assert hydradb_vertex_id("tenant_a", "Alice") == 2279824113228188366
    assert hydradb_vertex_id("tenant_b", "Alice") != hydradb_vertex_id(
        "tenant_a", "Alice"
    )
    # The NUL separator keeps ("ab", "c") apart from ("a", "bc").
    assert hydradb_vertex_id("ab", "c") != hydradb_vertex_id("a", "bc")
    assert 0 <= hydradb_vertex_id("tenant_a", '中文 "quoted"') < 2**63
    assert hydradb_relationship_id(1, 2) != hydradb_relationship_id(2, 1)


@pytest.mark.parametrize(
    "workspace, label",
    [
        ("tenant_a", "LightRAG_ws_tenant_a"),
        # Would otherwise close the label and inject Cypher.
        ("a) DETACH DELETE n //", "LightRAG_wh_c98eb4eeaf19bda5e3fe5182100455e6"),
        ("v1.0", "LightRAG_wh_fa8b919c909d5eb9e373d090928170eb"),
    ],
)
def test_workspace_label_is_a_safe_identifier(workspace, label):
    assert hydradb_workspace_label(workspace) == label


@pytest.mark.parametrize(
    "raw, expected",
    [
        ({"type": "null"}, None),
        ({"type": "vertex_id", "value": 2**63 - 1}, 2**63 - 1),
        ({"type": "integer", "value": 0}, 0),
        ({"type": "float", "value": 2}, 2.0),
        ({"type": "boolean", "value": False}, False),
        ({"type": "string", "value": ""}, ""),
    ],
)
def test_decode_cell(raw, expected):
    decoded = decode_hydradb_cell(raw)
    assert decoded == expected and type(decoded) is type(expected)


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "integer", "value": True},
        {"type": "vertex_id", "value": "7"},
        {"type": "integer", "value": 1.5},
        {"type": "string", "value": 7},
        {"type": "boolean", "value": 1},
        {"type": "integer"},
        {"type": "path", "value": []},
        {"value": 1},
        7,
    ],
)
def test_decode_cell_refuses_untyped_or_mistyped_values(raw):
    with pytest.raises(HydraDBError):
        decode_hydradb_cell(raw)


async def test_read_refuses_a_vertex_holding_another_entity():
    storage = make_storage(lambda body: [node_row("Alice", {}, stored="Bob")])
    with pytest.raises(HydraDBIdentityCollisionError, match="'Bob', not 'Alice'"):
        await storage.get_node("Alice")


@pytest.mark.parametrize(
    "stored_entity, stored_workspace",
    [("Alice", "tenant_b"), ("Alice", None), ("Bob", WORKSPACE)],
)
async def test_upsert_refuses_a_vertex_owned_by_another_identity(
    stored_entity, stored_workspace
):
    def handler(body):
        assert "MATCH (n) WHERE n.id IN $ids" in body["query"]
        return [
            [
                vertex(hydradb_vertex_id(WORKSPACE, "Alice")),
                cell(stored_entity),
                cell(stored_workspace),
                cell("{}"),
            ]
        ]

    storage = make_storage(handler)
    with pytest.raises(HydraDBIdentityCollisionError):
        await storage.upsert_node("Alice", {"entity_id": "Alice"})
    assert storage._session.writes() == []


async def test_upsert_node_merges_over_stored_attributes():
    def handler(body):
        if body["query"].startswith("UNWIND"):
            return []
        return [
            [
                vertex(hydradb_vertex_id(WORKSPACE, "Alice")),
                cell("Alice"),
                cell(WORKSPACE),
                cell(json.dumps({"description": "old", "source_id": "c1"})),
            ]
        ]

    storage = make_storage(handler)
    await storage.upsert_node("Alice", {"description": "new", "entity_type": "p"})

    (write,) = storage._session.writes()
    assert "SET n:LightRAG_ws_tenant_a, n.entity_id" in write["query"]
    (row,) = write["parameters"]["rows"]
    assert row["vertex"] == hydradb_vertex_id(WORKSPACE, "Alice")
    assert row["workspace"] == WORKSPACE
    assert json.loads(row["data"]) == {
        "description": "new",
        "source_id": "c1",
        "entity_type": "p",
    }


async def test_node_batch_is_split_under_the_server_item_limit():
    storage = make_storage(lambda body: [])
    await storage.upsert_nodes_batch(
        [(f"N{i}", {"entity_id": f"N{i}"}) for i in range(1201)]
    )
    assert [len(w["parameters"]["rows"]) for w in storage._session.writes()] == [
        500,
        500,
        201,
    ]


async def test_edge_is_stored_once_and_read_from_either_side():
    a, b = sorted(hydradb_vertex_id(WORKSPACE, name) for name in ("Alice", "Bob"))

    def handler(body):
        if body["query"].startswith("UNWIND"):
            return []
        assert body["parameters"] == {"sources": [a], "targets": [b]}
        # A cross-product neighbour the two IN lists also select.
        return [
            [vertex(a), vertex(b), cell(json.dumps({"weight": 2.5}))],
            [vertex(a), vertex(b + 1), cell(json.dumps({"weight": 9.0}))],
        ]

    storage = make_storage(handler)
    forward = await storage.get_edge("Alice", "Bob")
    assert forward == await storage.get_edge("Bob", "Alice")
    assert forward == {
        "weight": 2.5,
        "source_id": None,
        "description": None,
        "keywords": None,
    }

    await storage.upsert_edge("Bob", "Alice", {"keywords": "k"})
    await storage.upsert_edge("Alice", "Bob", {"keywords": "k"})
    first, second = storage._session.writes()
    assert first["parameters"] == second["parameters"]
    (row,) = first["parameters"]["rows"]
    assert (row["s"], row["d"]) == (a, b)
    assert row["rid"] == hydradb_relationship_id(a, b)
    assert json.loads(row["data"]) == {"weight": 2.5, "keywords": "k"}


async def test_node_edges_cover_both_directions_and_list_a_self_loop_once():
    alice = hydradb_vertex_id(WORKSPACE, "Alice")
    present = True

    def handler(body):
        query = body["query"]
        if "RETURN n.id, n.entity_id, n.data" in query:
            return [node_row("Alice", {})] if present else []
        loop = [vertex(alice), vertex(alice), cell("Alice"), cell("Alice")]
        if "->(b) WHERE a.id IN" in query:
            return [loop, [vertex(alice), vertex(1), cell("Alice"), cell("Bob")]]
        assert "WHERE b.id IN" in query
        return [loop, [vertex(2), vertex(alice), cell("Carol"), cell("Alice")]]

    storage = make_storage(handler)
    assert await storage.get_node_edges("Alice") == [
        ("Alice", "Alice"),
        ("Alice", "Bob"),
        ("Alice", "Carol"),
    ]
    present = False
    assert await storage.get_node_edges("Alice") is None


async def test_node_degrees_sum_both_directions_and_answer_isolated_nodes():
    alice = hydradb_vertex_id(WORKSPACE, "Alice")

    def handler(body):
        count = 3 if "RETURN a.id, count(*)" in body["query"] else 4
        return [[vertex(alice), cell(count)]]

    storage = make_storage(handler)
    assert await storage.node_degrees_batch(["Alice", "Loner"]) == {
        "Alice": 7,
        "Loner": 0,
    }


async def test_scan_drains_the_cursor_and_reads_after_the_last_write():
    pages = [
        {"rows": [[cell("A")]], "next_cursor": 8, "query_id": "q-1"},
        {"rows": [[cell("C")]], "next_cursor": 8, "query_id": "q-1"},
        {"rows": [[cell("B")]], "next_cursor": None, "query_id": "q-1"},
    ]

    def handler(body):
        if body["query"].startswith("UNWIND"):
            return {"rows": [], "bookmark": "sgk:1:aa:bb:cc:7"}
        if "MATCH (n) WHERE" in body["query"]:
            return []
        return pages.pop(0)

    storage = make_storage(handler)
    await storage.upsert_node("A", {"entity_id": "A"})
    assert await storage.get_all_labels() == ["A", "B", "C"]

    scan = storage._session.bodies[-3:]
    assert [(b.get("cursor"), b.get("query_id")) for b in scan] == [
        (None, None),
        (8, "q-1"),
        (8, "q-1"),
    ]
    assert {(b["query"], b["page_size"], b["bookmark"]) for b in scan} == {
        (
            "MATCH (n:LightRAG_ws_tenant_a) RETURN n.entity_id",
            1024,
            "sgk:1:aa:bb:cc:7",
        )
    }


async def test_popular_labels_rank_by_degree_then_label_and_top_up_isolated():
    def handler(body):
        query = body["query"]
        if "RETURN a.entity_id, count(*)" in query:
            return [[cell("Hub"), cell(2)], [cell("Beta"), cell(1)]]
        if "RETURN b.entity_id, count(*)" in query:
            return [[cell("Alpha"), cell(1)], [cell("Hub"), cell(1)]]
        if "RETURN count(*)" in query:
            return [[cell(5)]]
        return [[cell(name)] for name in ("Zed", "Hub", "Beta", "Alpha", "Lone")]

    storage = make_storage(handler)
    assert await storage.get_popular_labels(2) == ["Hub", "Alpha"]
    assert await storage.get_popular_labels(4) == ["Hub", "Alpha", "Beta", "Lone"]


async def test_search_labels_orders_exact_then_prefix_then_shortest():
    names = ("Graph Theory", "graph", "Hypergraph", "Graphs", "Tree")
    storage = make_storage(lambda body: [[cell(name)] for name in names])
    assert await storage.search_labels(" GRAPH ") == [
        "graph",
        "Graph Theory",
        "Graphs",
        "Hypergraph",
    ]
    assert await storage.search_labels("   ") == []


@pytest.mark.parametrize(
    "response, code",
    [
        (
            _Response(
                429,
                '{"error":{"code":"resource_exhausted","message":"too many items"}}',
            ),
            "resource_exhausted",
        ),
        (_Response(422, "Failed to deserialize the JSON body"), None),
        (_Response(200, '{"columns": []}'), None),
    ],
)
async def test_server_failure_raises_instead_of_reading_as_empty(response, code):
    storage = make_storage(lambda body: response)
    with pytest.raises(HydraDBError) as excinfo:
        await storage.get_popular_labels()
    assert excinfo.value.code == code
    assert excinfo.value.status == response.status
