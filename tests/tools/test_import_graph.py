"""Tests for ``lightrag.tools.import_graph`` (the graph.jsonl importer, issue #5231).

The round-trip and merge tests export a real ``NetworkXStorage`` with
``export_graph`` and import the file into another one; the refusal tests use a
recording fake, because what they pin is that nothing reaches the storage.
"""

import argparse
import json
import sqlite3

import pytest

from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.tools import export_graph as eg
from lightrag.tools import import_graph as ig
from lightrag.utils import EmbeddingFunc

from .test_export_graph import _limit_spool_to_one_page

pytestmark = pytest.mark.offline

_NODES = {
    "alice": {
        "entity_id": "alice",
        "entity_type": "person",
        "description": "plain, with a comma",
        "source_id": "chunk-1",
        "rank_hint": 7,
    },
    "한국": {"entity_id": "한국", "entity_type": "국가", "description": "유니코드"},
    "bob": {"entity_id": "bob", "entity_type": "person", "description": "file bob"},
    "isolated": {"entity_id": "isolated", "entity_type": "thing"},
}
_EDGES = [
    ("한국", "alice", {"weight": 1.5, "description": "unicode endpoint"}),
    ("bob", "alice", {"weight": 2.0, "keywords": "k1,k2"}),
]


async def _never_embed(*_args, **_kwargs):
    raise RuntimeError("import tests never embed")


async def _networkx(tmp_path, workspace, nodes=None, edges=()) -> NetworkXStorage:
    initialize_share_data()
    storage = NetworkXStorage(
        namespace="chunk_entity_relation",
        workspace=workspace,
        global_config={"working_dir": str(tmp_path / "rag")},
        embedding_func=EmbeddingFunc(embedding_dim=1, func=_never_embed),
    )
    await storage.initialize()
    if nodes:
        await storage.upsert_nodes_batch([(k, dict(v)) for k, v in nodes.items()])
    if edges:
        await storage.upsert_edges_batch([(s, t, dict(p)) for s, t, p in edges])
    return storage


async def _exported(tmp_path) -> str:
    source = await _networkx(tmp_path, "src", _NODES, _EDGES)
    await eg.export_graph(source, str(tmp_path / "out"))
    return str(tmp_path / "out" / "graph.jsonl")


async def _graph(storage) -> tuple[dict, dict]:
    nodes = {
        n["id"]: {k: v for k, v in n.items() if k != "id"}
        for n in await storage.get_all_nodes()
    }
    edges = {}
    for e in await storage.get_all_edges():
        props = {k: v for k, v in e.items() if k not in ("source", "target")}
        edges[tuple(sorted((e["source"], e["target"])))] = props
    return nodes, edges


def _pair(a, b):
    return tuple(sorted((a, b)))


async def test_round_trip_restores_every_property_durably(tmp_path, monkeypatch):
    path = await _exported(tmp_path)
    target = await _networkx(tmp_path, "dst")

    # A failed spool setup must leave no files behind before a retry.
    monkeypatch.setattr(ig.tempfile, "tempdir", str(tmp_path))
    with monkeypatch.context() as patch:
        _limit_spool_to_one_page(patch)
        with pytest.raises(sqlite3.OperationalError, match="database or disk is full"):
            await ig.import_graph(target, path)
    assert not list(tmp_path.glob("lightrag-import-*"))

    # batch_size 1 drives the multi-batch path of both write phases.
    report = await ig.import_graph(target, path, batch_size=1)
    assert not list(tmp_path.glob("lightrag-import-*"))

    assert (report.nodes_written, report.edges_written) == (4, 2)
    assert report.source["workspace"] == "src"
    # The rebuild hint names the imported workspace, not the WORKSPACE default.
    assert "lightrag-rebuild-vdb --workspace dst " in report.as_dict()["next_step"]
    # A fresh instance reads the GraphML file: the import was committed.
    nodes, edges = await _graph(await _networkx(tmp_path, "dst"))
    assert nodes == _NODES
    assert edges == {_pair(s, t): p for s, t, p in _EDGES}


def _write(tmp_path, *records, header=None) -> str:
    header = header or {"type": "header", "format": "lightrag-graph", "version": 1}
    path = tmp_path / "graph.jsonl"
    with open(path, "wb") as f:
        for record in (header, *records):
            if not isinstance(record, bytes):
                text = record if isinstance(record, str) else json.dumps(record)
                record = text.encode("utf-8")
            f.write(record + b"\n")
    return str(path)


def _node(node_id, **props):
    return {"type": "node", "id": node_id, "properties": props}


def _edge(source, target, **props):
    return {"type": "edge", "source": source, "target": target, "properties": props}


class RecordingGraph:
    """Empty-or-not fake that records every write and commit."""

    def __init__(self, labels=(), edges=(), workspace="fake"):
        self.workspace = workspace
        self._labels = list(labels)
        self._edges = [{"source": s, "target": t} for s, t in edges]
        self.writes = []

    async def iter_edges(self, batch_size):
        for i in range(0, len(self._edges), batch_size):
            yield self._edges[i : i + batch_size]

    async def iter_labels(self, batch_size):
        for i in range(0, len(self._labels), batch_size):
            yield self._labels[i : i + batch_size]

    async def upsert_nodes_batch(self, nodes):
        self.writes.append(("nodes", nodes))

    async def upsert_edges_batch(self, edges):
        self.writes.append(("edges", edges))

    async def index_done_callback(self):
        self.writes.append(("commit", None))

    async def finalize(self):
        pass


def _bad_body(records, message, id):
    return pytest.param(None, records, message, id=id)


def _bad_header(header, message, id):
    return pytest.param(header, [], message, id=id)


@pytest.mark.parametrize(
    "header, records, message",
    [
        _bad_body(["{not json"], "line 3: not valid JSON", "bad-json"),
        # Bytes that are not UTF-8, a lone surrogate the spool cannot store,
        # an integer past Python's digit limit and nesting past the recursion
        # limit are refused by line too, not raised as a traceback.
        _bad_body(
            [b'{"type": "node", "id": "caf\xe9"}'], "line 3: not UTF-8", "not-utf8"
        ),
        _bad_body(
            [_node("a"), '{"type": "edge", "source": "a", "target": "b\\udc00"}'],
            "line 4: unsupported JSON value",
            "lone-surrogate-endpoint",
        ),
        _bad_body(
            ['{"type": "node", "id": "a", "n": ' + "9" * 5000 + "}"],
            "line 3: unsupported JSON value",
            "int-too-long",
        ),
        _bad_body(
            ["[" * 100000 + "]" * 100000], "line 3: unsupported JSON value", "too-deep"
        ),
        _bad_body(
            [_node("b"), _edge("first", "b"), _node("c")],
            "line 5: a node after the first edge",
            "node-after-edge",
        ),
        _bad_body([_node("a"), _node("a")], "duplicate node id 'a'", "dup-node"),
        _bad_body([_node("a"), _edge("a", "a")], "self-loop", "self-loop"),
        _bad_body([_node("a", bad=None)], "line 3:", "none-property"),
        _bad_body([_node("")], "'id' must be a non-empty string", "empty-id"),
        _bad_body(
            [_node("a"), _edge("a", "ghost")], "--skip-dangling-edges", "dangling"
        ),
        _bad_body([{"type": "comment"}], "unknown record type", "unknown-type"),
        # One edge per undirected pair: every object is written exactly once.
        _bad_body(
            [_node("a"), _edge("first", "a"), _edge("a", "first")],
            "line 5: a second edge for the pair 'a' / 'first'",
            "second-edge-for-a-pair",
        ),
        # The filled-in entity_id is validated too: NetworkX cannot store \x01.
        _bad_body([_node("bad\x01id")], "line 3:", "unstorable-filled-entity-id"),
        # Reserved fields need the type backends parse (MongoDB splits source_id).
        _bad_body(
            [_node("a", source_id=123)],
            "line 3: node 'a': Entity field 'source_id' must be a string",
            "non-string-source-id",
        ),
        _bad_body(
            [_node("a"), _edge("first", "a", weight="heavy")],
            "line 4: .*Relation field 'weight' must be a number",
            "non-numeric-weight",
        ),
        _bad_header(
            {"type": "node", "id": "a"}, "must be the export header", "no-header"
        ),
        _bad_header(
            {"type": "header", "format": "other", "version": 1},
            "is not 'lightrag-graph'",
            "foreign-format",
        ),
        _bad_header(
            {"type": "header", "format": "lightrag-graph", "version": 2},
            "version 2",
            "future-version",
        ),
    ],
)
async def test_an_invalid_file_is_refused_before_any_write(
    tmp_path, header, records, message
):
    # A valid node first, so a refusal that came after a write would show.
    path = _write(tmp_path, _node("first"), *records, header=header)
    storage = RecordingGraph()

    with pytest.raises(ig.ImportRefused, match=message):
        await ig.import_graph(storage, path)

    assert storage.writes == []


async def test_dangling_edges_are_skipped_and_counted_on_request(tmp_path):
    path = _write(
        tmp_path,
        # Backend-managed fields of a MongoDB / OpenSearch export are dropped.
        _node("a", entity_type="t", _id="a", source_id="c1", source_ids=["c1"]),
        # A stale entity_id would rename the node on Neo4j and orphan its edges.
        # A cleared source_id stays cleared, whatever source_ids still lists.
        _node("b", entity_id="stale", source_id="", source_ids=["old"]),
        # Edge-only backend fields are ordinary properties on a node.
        _node("c", endpoints="kept"),
        _edge("a", "ghost"),
        _edge(
            "a",
            "b",
            weight=1.0,
            description="first",
            _id="0f",
            source_node_id="a",
            target_node_id="b",
            edge_lo="a",
            edge_hi="b",
            endpoints=["a", "b"],
        ),
        # A numeric-string weight is stored as a number: ingestion sums them.
        # 0.5 is below its two distinct sources, so it is raised to 2.0.
        _edge("b", "c", weight="0.5", source_id="c1<SEP>c2<SEP>c1"),
    )
    storage = RecordingGraph()

    # The fake's storage.workspace ("fake") stands for Neo4j's "base": the hint
    # must name the logical default workspace the caller selected.
    report = await ig.import_graph(
        storage, path, skip_dangling_edges=True, workspace_name=""
    )

    assert storage.writes == [
        # entity_id is filled in when the file has none.
        (
            "nodes",
            [
                ("a", {"entity_type": "t", "source_id": "c1", "entity_id": "a"}),
                ("b", {"entity_id": "b", "source_id": ""}),
                ("c", {"endpoints": "kept", "entity_id": "c"}),
            ],
        ),
        (
            "edges",
            [
                ("a", "b", {"weight": 1.0, "description": "first"}),
                ("b", "c", {"weight": 2.0, "source_id": "c1<SEP>c2<SEP>c1"}),
            ],
        ),
        ("commit", None),
    ]
    out = report.as_dict()
    assert (out["dangling_edges_skipped"], out["dangling_edge_examples"]) == (
        1,
        [["a", "ghost"]],
    )
    assert (out["weight_floor_repaired"], out["weight_floor_repaired_examples"]) == (
        1,
        [["b", "c", 0.5]],
    )
    assert out["workspace"] == ""
    # The rebuild tool takes its graph backend from the environment only.
    assert (
        "LIGHTRAG_GRAPH_STORAGE=RecordingGraph lightrag-rebuild-vdb --workspace '' "
        in out["next_step"]
    )
    assert (out["entity_id_rewritten"], out["entity_id_rewritten_examples"]) == (
        1,
        [["b", "stale"]],
    )


@pytest.mark.parametrize(
    "labels, edges, foreign",
    [
        pytest.param(["a", "existing"], [], "node 'existing'", id="foreign-node"),
        # What a drop that failed after the nodes leaves: edges and no node.
        # ``b -> a`` is the file's ``a -> b``, so only the other edge is named.
        pytest.param(
            [], [("b", "a"), ("a", "old")], "edge 'a' -> 'old'", id="edge-only"
        ),
    ],
)
async def test_dry_run_and_a_non_empty_target_write_nothing(
    tmp_path, labels, edges, foreign
):
    path = _write(tmp_path, _node("a"), _node("b"), _edge("a", "b"))
    empty, busy = RecordingGraph(), RecordingGraph(labels=labels, edges=edges)

    report = await ig.import_graph(empty, path, dry_run=True)
    with pytest.raises(ig.ImportRefused, match="target graph is not empty"):
        await ig.import_graph(busy, path)
    # resume finishes a run of the same file; it is not a merge into other data.
    with pytest.raises(ig.ImportRefused, match=f"holds {foreign}"):
        await ig.import_graph(busy, path, resume=True, batch_size=1)

    assert (empty.writes, busy.writes) == ([], [])
    assert (report.nodes_in_file, report.nodes_written) == (2, 0)
    assert "next_step" not in report.as_dict()


def _cli_args(path, workspace=None, graph_storage=None):
    return argparse.Namespace(
        input=path,
        workspace=workspace,
        graph_storage=graph_storage,
        resume=False,
        skip_dangling_edges=False,
        batch_size=ig.DEFAULT_BATCH_SIZE,
        dry_run=False,
    )


def _overridden_storage(monkeypatch):
    """A storage every build resolves to prod, and the workspaces requested."""
    monkeypatch.setenv("NEO4J_WORKSPACE", "prod")
    storage, requested = RecordingGraph(workspace="prod"), []

    async def _build(backend, workspace):
        requested.append(workspace)
        return storage

    monkeypatch.setattr(ig, "_build_graph_storage", _build)
    return storage, requested


async def test_cli_imports_into_the_configured_networkx_workspace(
    tmp_path, monkeypatch, capsys
):
    path = await _exported(tmp_path)
    monkeypatch.setenv("WORKING_DIR", str(tmp_path / "rag"))
    monkeypatch.setenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage")
    args = _cli_args(path, workspace="cli")

    first_code = await ig._async_main(args)
    first = json.loads(capsys.readouterr().out)
    second_code = await ig._async_main(args)

    assert (first_code, first["nodes_written"], first["workspace"]) == (0, 4, "cli")
    assert second_code == 2
    assert "--resume" in json.loads(capsys.readouterr().out)["error"]

    # The refused target holds only this file's nodes: --resume re-runs it.
    args.resume = True
    resumed_code = await ig._async_main(args)
    resumed = json.loads(capsys.readouterr().out)
    assert (resumed_code, resumed["nodes_written"], resumed["edges_written"]) == (
        0,
        4,
        2,
    )
    assert resumed["target_was_empty"] is False


@pytest.mark.parametrize(
    "backend, built",
    [
        # No precheck knows this backend's override: the resolved workspace
        # is compared once the storage is up.
        pytest.param("MongoGraphStorage", ["staging"], id="after-initialization"),
        # Initializing would already touch prod, so nothing is constructed.
        pytest.param("Neo4JStorage", [], id="before-connecting"),
    ],
)
async def test_cli_refuses_an_override_of_the_named_workspace(
    tmp_path, monkeypatch, capsys, backend, built
):
    """The import must not write prod when --workspace says staging."""
    path = _write(tmp_path, _node("a"))
    storage, requested = _overridden_storage(monkeypatch)

    code = await ig._async_main(
        _cli_args(path, workspace="staging", graph_storage=backend)
    )
    out = json.loads(capsys.readouterr().out)

    assert (code, requested, storage.writes) == (2, built, [])
    assert list(out) == ["error"]
    assert "'staging'" in out["error"] and "'prod'" in out["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend,built",
    [
        # Neo4j's precheck knows the default ("base") and refuses before
        # constructing anything.
        pytest.param("Neo4JStorage", [], id="before-connecting"),
        # No precheck exists for Memgraph/Mongo; the resolved-workspace
        # backstop still refuses after initialization and before a write.
        pytest.param("MemgraphStorage", [""], id="memgraph-after-initialization"),
        pytest.param("MongoGraphStorage", [""], id="mongo-after-initialization"),
    ],
)
async def test_cli_refuses_an_override_of_the_explicit_default_workspace(
    tmp_path, monkeypatch, capsys, backend, built
):
    """--workspace "" names the backend default; an override must not move it."""
    path = _write(tmp_path, _node("a"))
    storage, requested = _overridden_storage(monkeypatch)

    code = await ig._async_main(_cli_args(path, workspace="", graph_storage=backend))
    out = json.loads(capsys.readouterr().out)

    assert (code, requested, storage.writes) == (2, built, [])
    assert list(out) == ["error"]
    assert "prod" in out["error"]


async def test_cli_explicit_empty_workspace_uses_the_backend_default(
    tmp_path, monkeypatch, capsys
):
    """An explicit default is accepted when no override moves it."""
    path = _write(tmp_path, _node("a"))
    storage = RecordingGraph(workspace="base")
    requested = []

    async def _build(backend, workspace):
        requested.append(workspace)
        return storage

    monkeypatch.delenv("NEO4J_WORKSPACE", raising=False)
    monkeypatch.setattr(ig, "_build_graph_storage", _build)

    code = await ig._async_main(
        _cli_args(path, workspace="", graph_storage="Neo4JStorage")
    )
    out = json.loads(capsys.readouterr().out)

    assert code == 0
    assert requested == [""]
    assert out["workspace"] == ""
    assert storage.writes == [("nodes", [("a", {"entity_id": "a"})]), ("commit", None)]


async def test_cli_follows_an_override_of_the_workspace_env_default(
    tmp_path, monkeypatch, capsys
):
    """WORKSPACE=space1 with NEO4J_WORKSPACE=prod is how such a server runs:
    its graph is in prod and its vectors in space1, so the import writes prod
    and the rebuild hint names space1."""
    path = _write(tmp_path, _node("a"))
    storage, requested = _overridden_storage(monkeypatch)
    monkeypatch.setenv("WORKSPACE", "space1")

    code = await ig._async_main(_cli_args(path, graph_storage="Neo4JStorage"))
    out = json.loads(capsys.readouterr().out)

    assert (code, requested) == (0, ["space1"])
    assert storage.writes == [("nodes", [("a", {"entity_id": "a"})]), ("commit", None)]
    assert out["workspace"] == "space1"
    assert "lightrag-rebuild-vdb --workspace space1 " in out["next_step"]
