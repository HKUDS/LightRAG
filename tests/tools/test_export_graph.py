"""Tests for ``lightrag.tools.export_graph`` (the streaming graph exporter, issue #1937).

The format tests run the exporter against the real ``NetworkXStorage``; the
cursor, consistency and refusal tests use small fakes, because those are
behaviors a healthy NetworkX graph cannot produce on demand.
"""

import csv
import errno
import io
import json
import sqlite3

import networkx as nx
import pytest

from lightrag.exceptions import StorageCapabilityError
from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.tools import export_graph as eg
from lightrag.utils import EmbeddingFunc

pytestmark = pytest.mark.offline

_NODES = {
    "alice": {
        "entity_id": "alice",
        "entity_type": "person",
        "description": "plain, with a comma",
        "source_id": "chunk-1",
        "rank_hint": "7",
    },
    'He said "hi"': {"entity_id": 'He said "hi"', "entity_type": "quote"},
    "한국": {"entity_id": "한국", "entity_type": "국가", "description": "유니코드"},
    "isolated": {"entity_id": "isolated", "entity_type": "thing"},
}
_EDGES = [
    ("한국", "alice", {"weight": "1.5", "description": "unicode endpoint"}),
    ('He said "hi"', "alice", {"weight": "2.0", "keywords": "k1,k2"}),
]


async def _never_embed(*_args, **_kwargs):
    raise RuntimeError("export tests never embed")


async def _networkx(tmp_path, nodes=_NODES, edges=_EDGES) -> NetworkXStorage:
    initialize_share_data()
    storage = NetworkXStorage(
        namespace="chunk_entity_relation",
        workspace="ws",
        global_config={"working_dir": str(tmp_path / "rag")},
        embedding_func=EmbeddingFunc(embedding_dim=1, func=_never_embed),
    )
    await storage.initialize()
    await storage.upsert_nodes_batch([(k, dict(v)) for k, v in nodes.items()])
    await storage.upsert_edges_batch([(s, t, dict(p)) for s, t, p in edges])
    return storage


def _pair(a, b):
    return tuple(sorted((a, b)))


class FakeGraph:
    """Minimal bounded-iteration graph with hooks for the failure cases."""

    def __init__(self, labels, nodes, edges, *, fail_edges=False):
        self.workspace = "fake"
        self._labels = labels
        self._nodes = nodes
        self._edges = edges
        self._fail_edges = fail_edges
        self.label_cursor_open = False
        self.reads_with_cursor_open = 0

    async def iter_labels(self, batch_size):
        self.label_cursor_open = True
        try:
            for i in range(0, len(self._labels), batch_size):
                yield self._labels[i : i + batch_size]
        finally:
            self.label_cursor_open = False

    async def get_nodes_batch(self, node_ids):
        if self.label_cursor_open:
            # A pool of one: the open label cursor holds the only connection.
            self.reads_with_cursor_open += 1
            raise TimeoutError("no free connection while the label cursor is open")
        return {n: dict(self._nodes[n]) for n in node_ids if n in self._nodes}

    async def finalize(self):
        pass

    async def iter_edges(self, batch_size):
        if self._fail_edges:
            raise RuntimeError("edge read failed")
        for i in range(0, len(self._edges), batch_size):
            yield [dict(e) for e in self._edges[i : i + batch_size]]


def _outputs(out):
    """Files in ``out`` besides the export's lock file, sorted."""
    return sorted(p.name for p in out.iterdir() if p.name != eg.LOCK_FILENAME)


def _strict(token):
    raise ValueError(f"non-standard JSON token {token}")


def _read_jsonl(path):
    # parse_constant rejects the bare NaN / Infinity tokens strict readers refuse.
    with open(path, encoding="utf-8") as f:
        return [json.loads(line, parse_constant=_strict) for line in f]


async def test_jsonl_keeps_every_property(tmp_path):
    # NetworkX keeps legacy non-finite floats; strict JSON cannot carry them.
    legacy = {"entity_id": "legacy", "score": float("nan"), "cap": float("-inf")}
    storage = await _networkx(tmp_path, nodes={**_NODES, "legacy": legacy})
    out = tmp_path / "out"

    # batch_size 1 drives the multi-batch path of every phase.
    report = await eg.export_graph(storage, str(out), batch_size=1)

    lines = _read_jsonl(out / "graph.jsonl")
    header, body = lines[0], lines[1:]
    assert header["type"] == "header"
    assert (header["format"], header["version"]) == ("lightrag-graph", 1)
    assert header["workspace"] == "ws"
    nodes = {r["id"]: r["properties"] for r in body if r["type"] == "node"}
    edges = {
        _pair(r["source"], r["target"]): r["properties"]
        for r in body
        if r["type"] == "edge"
    }
    assert nodes == {
        **_NODES,
        "legacy": {"entity_id": "legacy", "score": "NaN", "cap": "-Infinity"},
    }
    assert edges == {_pair(s, t): p for s, t, p in _EDGES}
    assert (report.nodes, report.edges, report.consistent) == (5, 2, True)
    assert report.as_dict()["non_finite_floats_as_strings"] == 2
    assert _outputs(out) == ["graph.jsonl"]


async def test_csv_fixed_columns_and_extra(tmp_path):
    nodes = dict(_NODES)
    # A stored entity_id that differs from the label must survive in extra.
    nodes["renamed"] = {"entity_id": "old-name", "entity_type": "thing"}
    storage = await _networkx(tmp_path, nodes=nodes)
    out = tmp_path / "out"

    await eg.export_graph(storage, str(out), fmt="csv", batch_size=2)

    with open(out / "nodes.csv", newline="", encoding="utf-8") as f:
        node_rows = {r["entity_id"]: r for r in csv.DictReader(f)}
    with open(out / "edges.csv", newline="", encoding="utf-8") as f:
        edge_rows = list(csv.DictReader(f))
    assert list(node_rows["alice"]) == [*eg.NODE_FIELDS, "extra"]
    assert node_rows["alice"]["description"] == "plain, with a comma"
    assert json.loads(node_rows["alice"]["extra"]) == {"rank_hint": "7"}
    assert node_rows["isolated"]["extra"] == ""
    assert json.loads(node_rows["renamed"]["extra"]) == {"entity_id": "old-name"}
    assert {_pair(r["source"], r["target"]): r["keywords"] for r in edge_rows} == {
        _pair("한국", "alice"): "",
        _pair('He said "hi"', "alice"): "k1,k2",
    }


async def test_graphml_reads_back_and_reports_replaced_chars(tmp_path):
    # A fake, because NetworkXStorage refuses such characters on write while
    # Neo4j, for one, stores them.
    nodes = dict(_NODES)
    nodes["ctrl"] = {"entity_id": "ctrl", "description": "bell\x07here\rnext"}
    edges = [{"source": s, "target": t, **p} for s, t, p in _EDGES]
    edges[0]["description"] = "first\r\nsecond & literal &#13;"
    # Weights a double-typed key cannot carry move to extra.
    bad_weights = {
        ("alice", "isolated"): True,  # a bool is an int to float()
        ("isolated", "ctrl"): float("nan"),
        ("ctrl", "alice"): float("-inf"),
        ("한국", "isolated"): "nan",  # parses, but is not finite
        ("한국", "ctrl"): 10**400,  # float() overflows
    }
    edges += [
        {"source": s, "target": t, "weight": w} for (s, t), w in bad_weights.items()
    ]
    fake = FakeGraph(list(nodes), nodes, edges)
    fake.workspace = "ws\ufffe"  # accepted by validate_workspace, not by XML
    out = tmp_path / "out"

    report = await eg.export_graph(fake, str(out), fmt="graphml")

    graph = nx.read_graphml(out / "graph.graphml")
    assert set(graph.nodes) == set(nodes)
    assert graph.nodes["alice"]["entity_type"] == "person"
    assert json.loads(graph.nodes["alice"]["extra"]) == {"rank_hint": "7"}
    assert graph.nodes["ctrl"]["description"] == "bell\ufffdhere\rnext"
    assert graph.edges["한국", "alice"]["description"] == edges[0]["description"]
    assert graph.edges["한국", "alice"]["weight"] == 1.5
    assert "extra" not in graph.edges["한국", "alice"]
    moved = {pair: graph.edges[pair] for pair in bad_weights}
    assert {pair: "weight" in attrs for pair, attrs in moved.items()} == dict.fromkeys(
        bad_weights, False
    )
    assert {pair: json.loads(attrs["extra"]) for pair, attrs in moved.items()} == {
        ("alice", "isolated"): {"weight": True},
        ("isolated", "ctrl"): {"weight": "NaN"},
        ("ctrl", "alice"): {"weight": "-Infinity"},
        ("한국", "isolated"): {"weight": "nan"},
        ("한국", "ctrl"): {"weight": 10**400},
    }
    assert report.non_finite_floats == 2  # the two floats, not the "nan" text
    assert report.replaced_xml_chars == 2  # the description and the header


async def test_graphml_refuses_a_node_id_xml_cannot_carry(tmp_path):
    # Replacing the character would give both nodes the id "a\ufffd".
    ids = ["a\x07", "a\ufffd"]
    fake = FakeGraph(ids, {n: {"entity_id": n} for n in ids}, [])
    out = tmp_path / "out"

    with pytest.raises(eg.ExportError, match="XML 1.0 cannot carry"):
        await eg.export_graph(fake, str(out), fmt="graphml")
    assert _outputs(out) == []


async def test_a_second_export_into_the_same_directory_is_refused(tmp_path):
    out = tmp_path / "out"
    inner = FakeGraph(["inner"], {"inner": {"entity_id": "inner"}}, [])

    class Outer(FakeGraph):
        async def iter_edges(self, batch_size):
            # A second run starts while this one is writing: interleaved csv
            # renames could otherwise publish one run's nodes beside the
            # other's edges. It must be refused, not merged.
            with pytest.raises(eg.ExportError, match="another export"):
                await eg.export_graph(inner, str(out))
            yield [{"source": "outer", "target": "outer2", "weight": 1.0}]

    labels = ["outer", "outer2"]
    outer = Outer(labels, {n: {"entity_id": n} for n in labels}, [])

    report = await eg.export_graph(outer, str(out))

    body = _read_jsonl(out / "graph.jsonl")[1:]
    assert [r.get("id") or r["source"] for r in body] == ["outer", "outer2", "outer"]
    assert report.edges == 1
    assert _outputs(out) == ["graph.jsonl"]


async def test_concurrent_changes_are_reported(tmp_path, monkeypatch, capsys):
    fake = FakeGraph(
        ["a", "b", "消失", "a"],  # "a" listed twice; "消失" deleted mid-export
        {"a": {"entity_id": "a"}, "b": {"entity_id": "b"}},
        [
            {"source": "a", "target": "b", "weight": 1.0},
            {"source": "b", "target": "a", "weight": 2.0},  # reciprocal row
            {"source": "a", "target": "new", "weight": 1.0},  # endpoint added later
        ],
    )

    async def _build(backend, workspace):
        return fake

    monkeypatch.setattr(eg, "_build_graph_storage", _build)

    # Through the CLI: the summary must stay parseable JSON on stdout, with
    # the inconsistency warning on stderr only, even on a cp1252 pipe that
    # cannot encode the vanished node's name.
    # batch_size 2 drives several label and node batches; FakeGraph's
    # get_nodes_batch fails while the label cursor is open (a pool of one).
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr("sys.stdout", stdout)
    code = await eg._async_main(
        _args(output=str(tmp_path / "out"), graph_storage="FakeGraph", batch_size=2)
    )

    captured = capsys.readouterr()
    assert code == 0
    assert fake.reads_with_cursor_open == 0
    assert "graph changed during the export" in captured.err
    assert json.loads(stdout.buffer.getvalue()) | {"files": []} == {
        "graph_storage": "FakeGraph",
        "workspace": "fake",
        "format": "jsonl",
        "files": [],
        "nodes": 2,
        "edges": 3,
        "consistent": False,
        "duplicate_labels_skipped": 1,
        "duplicate_edge_pairs_kept": 1,
        "vanished_nodes": 1,
        "vanished_node_examples": ["消失"],
        "dangling_edges": 1,
        "dangling_edge_examples": [["a", "new"]],
    }


async def test_backend_without_iteration_is_refused(tmp_path):
    class NoIteration(FakeGraph):
        async def iter_labels(self, batch_size):
            raise StorageCapabilityError("NoIteration does not support it")
            yield []

    out = tmp_path / "out"
    with pytest.raises(eg.ExportError, match="does not fall back"):
        await eg.export_graph(NoIteration([], {}, []), str(out))
    assert _outputs(out) == []


class _FullDisk(io.FileIO):
    def write(self, data):
        raise OSError(errno.ENOSPC, "disk full")


def _open_on_full_disk(path, mode, **kwargs):
    if mode != "x":
        return open(path, mode, **kwargs)
    buffer = io.BufferedWriter(
        _FullDisk(path, mode), buffer_size=io.DEFAULT_BUFFER_SIZE
    )
    return io.TextIOWrapper(buffer, write_through=True, **kwargs)


def _limit_spool_to_one_page(monkeypatch):
    # Leave room for SQLite's schema page but not the first table.
    connect = sqlite3.connect

    def limited_connect(path):
        db = connect(path)
        db.execute("PRAGMA max_page_count = 1")
        return db

    monkeypatch.setattr(sqlite3, "connect", limited_connect)


@pytest.mark.parametrize(
    "fmt,previous,error,message",
    [
        ("jsonl", "graph.jsonl", RuntimeError, "edge read failed"),
        ("csv", "nodes.csv", OSError, "disk full"),
        (
            "graphml",
            "graph.graphml",
            sqlite3.OperationalError,
            "database or disk is full",
        ),
    ],
)
async def test_failed_export_keeps_the_previous_output(
    tmp_path, monkeypatch, fmt, previous, error, message
):
    out = tmp_path / "out"
    out.mkdir()
    (out / previous).write_text("previous\n", encoding="utf-8")
    fake = FakeGraph(["a"], {"a": {"entity_id": "a"}}, [], fail_edges=fmt == "jsonl")

    with pytest.raises(eg.ExportError, match="already exists"):
        await eg.export_graph(fake, str(out), fmt=fmt)
    monkeypatch.setattr(eg.tempfile, "tempdir", str(tmp_path))
    if fmt == "csv":
        # Both CSV streams fail to flush on close.
        monkeypatch.setattr(eg, "open", _open_on_full_disk, raising=False)
    elif fmt == "graphml":
        _limit_spool_to_one_page(monkeypatch)
    with pytest.raises(error, match=message):
        await eg.export_graph(fake, str(out), fmt=fmt, overwrite=True)

    assert (out / previous).read_text(encoding="utf-8") == "previous\n"
    assert _outputs(out) == [previous]
    assert not list(tmp_path.glob("lightrag-export-*"))


async def test_cli_exports_the_configured_networkx_graph(tmp_path, monkeypatch, capsys):
    storage = await _networkx(tmp_path)
    await storage.index_done_callback()  # publish the GraphML file the CLI loads
    monkeypatch.setenv("WORKING_DIR", str(tmp_path / "rag"))
    monkeypatch.setenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage")
    out = tmp_path / "cli-out"

    await eg._async_main(
        eg_args := _args(output=str(out), workspace="ws", format="csv")
    )
    first = json.loads(capsys.readouterr().out)
    code = await eg._async_main(eg_args)

    assert (first["nodes"], first["edges"], first["workspace"]) == (4, 2, "ws")
    assert _outputs(out) == ["edges.csv", "nodes.csv"]
    assert code == 2
    assert "already exists" in capsys.readouterr().out


# These refusal cases cannot be folded into the existing CLI tests:
# test_cli_exports_the_configured_networkx_graph uses a real NetworkX storage to
# assert the success/ownership path, and test_concurrent_changes_are_reported
# uses FakeGraph to assert the mid-export inconsistency report. The cases here
# need a failing pre-connect hook or a storage resolving another workspace, and
# assert exit code 2 with no output; they reuse the existing FakeGraph and _args
# fixtures in new functions.
@pytest.mark.parametrize("workspace", ["ws", ""])
async def test_cli_refuses_explicit_workspace_moved_by_backend_override(
    tmp_path, monkeypatch, capsys, workspace
):
    monkeypatch.setenv("NEO4J_WORKSPACE", "prod")
    built = []

    async def _build(*args):
        built.append(args)
        raise AssertionError("the override must be refused before connecting")

    monkeypatch.setattr(eg, "_build_graph_storage", _build)

    code = await eg._async_main(
        _args(
            output=str(tmp_path / "out"),
            workspace=workspace,
            graph_storage="Neo4JStorage",
        )
    )

    assert code == 2
    assert built == []
    assert "NEO4J_WORKSPACE" in capsys.readouterr().out


async def test_cli_refuses_a_resolved_workspace_different_from_an_explicit_one(
    tmp_path, monkeypatch, capsys
):
    fake = FakeGraph([], {}, [])
    fake.workspace = "prod"

    async def _build(_backend, _workspace):
        return fake

    monkeypatch.setattr(eg, "_build_graph_storage", _build)
    out = tmp_path / "out"

    code = await eg._async_main(
        _args(
            output=str(out),
            workspace="ws",
            graph_storage="MongoGraphStorage",
        )
    )

    assert code == 2
    assert "resolved to 'prod'" in capsys.readouterr().out
    assert not out.exists()


async def test_cli_allows_explicit_empty_workspace_at_backend_default(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("NEO4J_WORKSPACE", raising=False)
    fake = FakeGraph([], {}, [])
    fake.workspace = "base"
    opened = []

    async def _build(backend, workspace):
        opened.append((backend, workspace))
        return fake

    monkeypatch.setattr(eg, "_build_graph_storage", _build)
    out = tmp_path / "out"

    code = await eg._async_main(
        _args(output=str(out), workspace="", graph_storage="Neo4JStorage")
    )

    assert code == 0
    assert opened == [("Neo4JStorage", "")]
    assert _outputs(out) == ["graph.jsonl"]


async def test_cli_allows_backend_override_where_workspace_was_omitted(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("WORKSPACE", "prod")
    monkeypatch.setenv("NEO4J_WORKSPACE", "prod")
    fake = FakeGraph(["a"], {"a": {"entity_id": "a"}}, [])
    fake.workspace = "prod"

    async def _build(_backend, _workspace):
        return fake

    monkeypatch.setattr(eg, "_build_graph_storage", _build)
    out = tmp_path / "out"

    code = await eg._async_main(
        _args(output=str(out), workspace=None, graph_storage="Neo4JStorage")
    )

    assert code == 0
    assert _read_jsonl(out / "graph.jsonl")[0]["workspace"] == "prod"


def test_workspace_defaults_cover_every_registered_graph_storage():
    from lightrag.kg import STORAGE_IMPLEMENTATIONS

    assert set(eg._GRAPH_DEFAULT_WORKSPACES) == set(
        STORAGE_IMPLEMENTATIONS["GRAPH_STORAGE"]["implementations"]
    )


def _args(**overrides):
    import argparse

    values = dict(
        format="jsonl",
        output="graph_export",
        workspace=None,
        graph_storage=None,
        batch_size=eg.DEFAULT_BATCH_SIZE,
        overwrite=False,
    )
    values.update(overrides)
    return argparse.Namespace(**values)
