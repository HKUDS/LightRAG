"""Opt-in HydraDB feasibility checks; no storage adapter is registered."""

import hashlib
import json
import os
import re
import uuid
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pytest

MAX_BYTES = 65536
MAX_ID = (1 << 63) - 1


def vertex_id(workspace, entity):
    data = json.dumps([workspace, entity], ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") & MAX_ID


def decode_rows(payload, columns, kinds):
    if len(payload) > MAX_BYTES:
        raise ValueError("response exceeds probe limit")
    result = json.loads(payload)
    if (
        not isinstance(result, dict)
        or "error" in result
        or result.get("columns") != columns
        or result.get("next_cursor") is not None
    ):
        raise ValueError("unexpected response envelope")
    rows = result.get("rows")
    if not isinstance(rows, list) or len(rows) > 32:
        raise ValueError("unexpected row count")
    decoded = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(kinds):
            raise ValueError("unexpected row shape")
        values = []
        for cell, kind in zip(row, kinds):
            if not isinstance(cell, dict) or cell.get("type") != kind:
                raise ValueError("unexpected cell type")
            value = cell.get("value")
            if kind in ("vertex_id", "integer"):
                if type(value) is not int or not 0 <= value <= MAX_ID:
                    raise ValueError("invalid numeric cell")
            elif kind == "string" and not isinstance(value, str):
                raise ValueError("invalid string cell")
            values.append(value)
        decoded.append(tuple(values))
    return decoded


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Probe:
    def __init__(self, url, graph, cell, token, namespace):
        origin = urlsplit(url)
        if (
            not origin.hostname
            or origin.username is not None
            or origin.password is not None
            or origin.path not in ("", "/")
            or origin.query
            or origin.fragment
            or not (
                origin.scheme == "https"
                or (origin.scheme == "http" and origin.hostname in ("localhost", "127.0.0.1", "::1"))
            )
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", graph)
            or not cell
            or not token
            or not namespace
        ):
            raise ValueError("invalid disposable graph configuration")
        self.url = f"{url.rstrip('/')}/v1/graphs/{graph}/query"
        self.cell = cell
        self.headers = {
            "Authorization": f"Bearer {token}",
            "X-Graph-Namespace": namespace,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        self.opener = build_opener(NoRedirect())

    def query(self, query, parameters, columns=(), kinds=()):
        body = json.dumps({"cell_id": self.cell, "query": query, "parameters": parameters, "page_size": 32}).encode()
        request = Request(self.url, data=body, headers=self.headers, method="POST")
        with self.opener.open(request, timeout=5) as response:
            payload = response.read(MAX_BYTES + 1)
        return decode_rows(payload, list(columns), kinds)

    def exists(self, identifier):
        return self.query(
            "MATCH (n {id: $id}) RETURN n.id AS id", {"id": identifier}, ("id",), ("vertex_id",)
        )


@pytest.mark.offline
@pytest.mark.parametrize(
    ("row", "valid"),
    [
        ([{"type": "vertex_id", "value": 42}, {"type": "string", "value": "source-a"}], True),
        ([{"type": "integer", "value": 42}, {"type": "string", "value": "source-a"}], False),
        ([{"type": "vertex_id", "value": True}, {"type": "string", "value": "source-a"}], False),
        ([{"type": "vertex_id", "value": 42}, {"type": "null"}], False),
    ],
)
def test_typed_response(row, valid):
    payload = json.dumps({"columns": ["id", "source"], "rows": [row]}).encode()
    if valid:
        assert decode_rows(payload, ["id", "source"], ("vertex_id", "string")) == [(42, "source-a")]
    else:
        with pytest.raises(ValueError):
            decode_rows(payload, ["id", "source"], ("vertex_id", "string"))


@pytest.mark.offline
@pytest.mark.parametrize("payload", [b'{"error":{}}', b'{}', b'not json', b' ' * (MAX_BYTES + 1), b'{"columns":[],"rows":[],"next_cursor":"next"}'])
def test_reject_incomplete_response(payload):
    with pytest.raises(ValueError):
        decode_rows(payload, [], ())


@pytest.mark.offline
def test_identity_is_stable_and_workspace_scoped():
    a = vertex_id("a", "bc")
    assert a == vertex_id("a", "bc")
    assert len({a, vertex_id("ab", "c"), vertex_id("b", "bc")}) == 3
    assert 0 <= a <= MAX_ID


@pytest.mark.integration
@pytest.mark.requires_db
def test_disposable_graph_contract():
    if os.getenv("HYDRADB_TEST_DISPOSABLE") != "1":
        pytest.skip("requires explicitly dedicated disposable HydraDB namespaces")
    url, graph, cell, token, primary, secondary = (
        os.environ[f"HYDRADB_TEST_{key}"]
        for key in ("URL", "GRAPH", "CELL", "TOKEN", "NAMESPACE", "OTHER_NAMESPACE")
    )
    if primary == secondary:
        pytest.fail("configure two different disposable namespaces")
    a = Probe(url, graph, cell, token, primary)
    b = Probe(url, graph, cell, token, secondary)
    scope = uuid.uuid4().hex
    ids = [vertex_id(scope, name) for name in ("source", "neighbor", "far", "isolated")]
    assert len(set(ids)) == len(ids), "fixture ID collision"
    for probe in (a, b):
        for identifier in ids:
            assert probe.exists(identifier) == [], "pre-existing fixture ID; no writes performed"
    src, dst, far, isolated = ids
    rows = [{"id": identifier, "name": name} for identifier, name in zip(ids, ("source", "neighbor", "far", "isolated"))]
    try:
        node_write = "UNWIND $rows AS row MERGE (n {id: row.id}) SET n:LightRAGProbe, n.name = row.name"
        a.query(node_write, {"rows": rows})
        a.query(node_write, {"rows": rows})
        assert a.exists(isolated) == [(isolated,)]
        edge = "MERGE (a {id: $src})-[:LIGHTRAG_PROBE {source_id: $source}]->(b {id: $dst})"
        params = {"src": src, "dst": dst, "source": scope}
        a.query(edge, params)
        a.query(edge, params)
        a.query(edge, {"src": dst, "dst": far, "source": scope})
        assert a.query(
            "MATCH (a {id: $src})-[r:LIGHTRAG_PROBE]->(b) RETURN b.id AS id, r.source_id AS source",
            {"src": src}, ("id", "source"), ("vertex_id", "string"),
        ) == [(dst, scope)]
        neighbors = a.query(
            "MATCH (a {id: $src})-[:LIGHTRAG_PROBE*1..2]->(b) RETURN b.id AS id LIMIT 16",
            {"src": src}, ("id",), ("vertex_id",),
        )
        assert sorted(neighbors) == sorted([(dst,), (far,)])
        assert b.exists(src) == []
        a.query("MATCH (a {id: $src})-[r:LIGHTRAG_PROBE]->(b {id: $dst}) DELETE r", {"src": src, "dst": dst})
        assert a.query(
            "MATCH (a {id: $src})-[:LIGHTRAG_PROBE]->(b) RETURN b.id AS id",
            {"src": src}, ("id",), ("vertex_id",),
        ) == []
        assert a.exists(dst) == [(dst,)]
        a.query("MATCH (n {id: $id}) DETACH DELETE n", {"id": isolated})
        assert a.exists(isolated) == []
        assert a.exists(far) == [(far,)]
    finally:
        for identifier in ids:
            a.query("MATCH (n {id: $id}) DETACH DELETE n", {"id": identifier})
