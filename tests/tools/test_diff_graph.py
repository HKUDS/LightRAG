"""Tests for ``lightrag-diff-graph`` (``lightrag/tools/diff_graph.py``).

The round-trip test diffs two real ``lightrag-export-graph`` outputs of a
``NetworkXStorage`` graph; the other tests write small ``graph.jsonl`` files
directly, so each one shows a single rule.
"""

import io
import json
import sqlite3

import pytest

from lightrag.tools import diff_graph as dg
from lightrag.tools import export_graph as eg

from .test_export_graph import _limit_spool_to_one_page, _networkx, _open_on_full_disk

pytestmark = pytest.mark.offline

_HEADER = {"type": "header", "format": "lightrag-graph", "version": 1}


def _lines(records, header=_HEADER):
    lines = ([header] if header is not None else []) + list(records)
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lines).encode()


def _write(path, records, header=_HEADER):
    path.write_bytes(_lines(records, header))
    return str(path)


def _node(node_id, **props):
    return {"type": "node", "id": node_id, "properties": props}


def _edge(source, target, **props):
    return {"type": "edge", "source": source, "target": target, "properties": props}


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_round_trip_of_two_exports_reports_each_change(tmp_path):
    nodes = {
        "alice": {
            "entity_id": "alice",
            "entity_type": "person",
            "description": "an engineer",
            "source_id": "c1<SEP>c2",
            "file_path": "a.txt",
        },
        "bob": {"entity_id": "bob", "entity_type": "person", "file_path": "a.txt"},
        "carol": {
            "entity_id": "carol",
            "entity_type": "person",
            "file_path": "b.txt<SEP>...truncated...(KEEP Old)",
        },
    }
    edges = [
        ("alice", "bob", {"weight": "1.0", "description": "colleagues"}),
        ("bob", "carol", {"weight": "1.0", "file_path": "b.txt"}),
    ]
    storage = await _networkx(tmp_path, nodes=nodes, edges=edges)
    await eg.export_graph(storage, str(tmp_path / "before"))

    # Re-ordered source_id parts are not a change; the description is.
    await storage.upsert_node(
        "alice",
        {**nodes["alice"], "source_id": "c2<SEP>c1", "description": "a manager"},
    )
    await storage.delete_node("carol")  # also removes bob-carol
    # The truncation placeholders operate.py appends name no file.
    dave_files = "c.txt<SEP>...truncated...(KEEP 1/2)"
    await storage.upsert_node(
        "dave", {"entity_id": "dave", "entity_type": "org", "file_path": dave_files}
    )
    await storage.upsert_edge(
        "dave",
        "alice",
        {"weight": "2.0", "file_path": "c.txt<SEP>...truncated...(FIFO)"},
    )
    await eg.export_graph(storage, str(tmp_path / "after"))

    out = tmp_path / "changes.jsonl"
    report = dg.diff_graph(
        str(tmp_path / "before" / "graph.jsonl"),
        str(tmp_path / "after" / "graph.jsonl"),
        output=str(out),
    )
    summary = report.as_dict()

    assert summary["identical"] is False
    assert summary["nodes"] == {
        "old": 3, "new": 3, "added": 1, "removed": 1, "changed": 1, "unchanged": 1
    }  # fmt: skip
    assert summary["edges"] == {
        "old": 2, "new": 2, "added": 1, "removed": 1, "changed": 0, "unchanged": 1
    }  # fmt: skip
    assert summary["changed_fields"] == {"nodes": {"description": 1}, "edges": {}}
    assert summary["examples"]["nodes"]["changed"] == ["alice"]
    # The backend chooses the stored direction of an undirected edge.
    assert [sorted(p) for p in summary["examples"]["edges"]["added"]] == [
        ["alice", "dave"]
    ]
    by_file = {row["file_path"]: row for row in summary["by_file"]}
    assert sorted(by_file) == ["a.txt", "b.txt", "c.txt"]
    assert by_file["c.txt"] == {
        "file_path": "c.txt",
        "edges_added": 1,
        "nodes_added": 1,
    }
    assert by_file["b.txt"] == {
        "file_path": "b.txt", "edges_removed": 1, "nodes_removed": 1
    }  # fmt: skip

    header, *records = _read(out)
    assert header["format"] == "lightrag-graph-diff"
    assert header["old"]["workspace"] == "ws"
    changed = [r for r in records if r["change"] == "changed"]
    assert changed == [
        {
            "type": "node",
            "change": "changed",
            "id": "alice",
            "fields": ["description"],
            "old": {"description": "an engineer"},
            "new": {"description": "a manager"},
        }
    ]
    removed = {r.get("id") or (r["source"], r["target"]) for r in records if r["change"] == "removed"}  # fmt: skip
    assert removed == {"carol", ("bob", "carol")}


@pytest.mark.parametrize(
    ("ignore", "changed_fields"),
    [((), {"created_at": 1}), (("created_at",), {})],
)
def test_order_direction_and_sep_order_are_not_changes(
    tmp_path, ignore, changed_fields
):
    old = _write(
        tmp_path / "old.jsonl",
        [
            _node("a", source_id="c1<SEP>c2", created_at=1),
            _node("b"),
            _edge("a", "b", weight=1.0, file_path="x.txt<SEP>y.txt"),
        ],
    )
    # An int and a float of the same value are not a change either.
    new = _write(
        tmp_path / "new.jsonl",
        [
            _node("b"),
            _node("a", source_id="c2<SEP>c1", created_at=2),
            _edge("b", "a", weight=1, file_path="y.txt<SEP>x.txt"),
        ],
    )

    report = dg.diff_graph(old, new, ignore_fields=ignore)

    assert report.as_dict()["changed_fields"]["nodes"] == changed_fields
    assert report.edges["changed"] == 0
    assert report.identical is (not changed_fields)


@pytest.mark.parametrize(
    ("key", "old_value", "new_value", "changed"),
    [
        ("source_id", "c2<SEP>c1", ["c1", "c2"], True),  # string to list
        ("source_id", "c2<SEP>c1", {"<SEP>": ["c1", "c2"]}, True),  # to object
        ("v", 0, -0.0, False),
        ("v", [1, {"w": -0.0}], [1.0, {"w": 0}], False),  # nested numbers
        ("v", [True], [1], True),  # a boolean is not a number
        ("v", 10**400, 10**400, False),  # no float holds it
        ("v", 10**400, 10**400 + 1, True),
    ],
    ids=[
        "sep-string-to-list",
        "sep-string-to-object",
        "zero-sign",
        "nested-numbers",
        "nested-bool-vs-int",
        "huge-int-same",
        "huge-int-changed",
    ],
)
def test_values_compare_by_type_and_number(
    tmp_path, key, old_value, new_value, changed
):
    old = _write(tmp_path / "old.jsonl", [_node("a", **{key: old_value})])
    new = _write(tmp_path / "new.jsonl", [_node("a", **{key: new_value})])

    report = dg.diff_graph(old, new)

    assert report.as_dict()["changed_fields"]["nodes"] == ({key: 1} if changed else {})


@pytest.mark.parametrize("reverse_weight", [9.0, 5.0])
def test_duplicate_rows_are_counted_and_all_compared(tmp_path, reverse_weight):
    """A record with several rows is compared as the multiset of its rows."""
    old = _write(
        tmp_path / "old.jsonl",
        [
            _node("a", description="first"),
            _node("a", description="second"),
            _node("b"),
            _edge("a", "b", weight=1.0),
            _edge("b", "a", weight=9.0),
        ],
    )
    new = _write(
        tmp_path / "new.jsonl",
        [
            _node("b"),
            _node("a", description="second"),
            _node("a", description="first"),
            _edge("b", "a", weight=reverse_weight),
            _edge("a", "b", weight=1.0),
        ],
    )
    out = tmp_path / "changes.jsonl"

    report = dg.diff_graph(old, new, output=str(out))

    assert report.duplicates == {
        "old": {"nodes": 1, "edges": 1},
        "new": {"nodes": 1, "edges": 1},
    }
    assert report.nodes["changed"] == 0
    expected = []
    if reverse_weight != 9.0:  # a change in the second row only
        expected = [
            {
                "type": "edge",
                "change": "changed",
                "source": "b",
                "target": "a",
                "fields": ["weight"],
                "old": [{"weight": 1.0}, {"weight": 9.0}],
                "new": [{"weight": 5.0}, {"weight": 1.0}],
                "rows": {"old": 2, "new": 2},
            }
        ]
    assert _read(out)[1:] == expected
    assert report.identical is (not expected)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (_lines([], {**_HEADER, "format": "other"}), "old.jsonl:1: format 'other'"),
        (_lines([], {**_HEADER, "version": 2}), "old.jsonl:1: version 2 is not"),
        (_lines([_node("a")], None), "old.jsonl:1: the first record must be"),
        (_lines([_node("a"), {"type": "chunk"}]), "old.jsonl:3: unknown record type"),
        (_lines([_HEADER]), "old.jsonl:2: a second header"),
        (_lines([{"type": "node", "id": 7}]), "old.jsonl:2: node id must be a string"),
        (_lines([_edge("a", None)]), "old.jsonl:2: edge endpoints must be strings"),
        (_lines([{**_node("a"), "properties": []}]), "properties must be an object"),
        (_lines([]) + b"\n{not json\n", r"old\.jsonl:3: invalid JSON"),
        (_lines([]) + b"9" * 5000 + b"\n", r"old\.jsonl:2: invalid JSON"),
        (_lines([]) + b'{"type": "node", "id": NaN}\n', r"old\.jsonl:2: invalid JSON"),
        (_lines([]) + b'{"type": "node", "id": "\\ud800"}\n', r"old\.jsonl:2: invalid"),
        (_lines([]) + b"[" * 100000 + b"]" * 100000 + b"\n", r"old\.jsonl:2: invalid"),
        (_lines([]) + b'{"type": "node", "id": "\xe9"}\n', "old.jsonl:2: not UTF-8"),
        (b"", "old.jsonl: empty file, no header"),
    ],
    ids=[
        "format",
        "version",
        "no-header",
        "unknown-type",
        "second-header",
        "node-id",
        "edge-endpoint",
        "properties",
        "invalid-json",
        "int-too-long",
        "nan-constant",
        "lone-surrogate",
        "too-deep",
        "not-utf8",
        "empty",
    ],  # fmt: skip
)
def test_malformed_input_is_refused_without_output(tmp_path, content, message):
    old = tmp_path / "old.jsonl"
    old.write_bytes(content)
    new = _write(tmp_path / "new.jsonl", [])
    out = tmp_path / "changes.jsonl"

    with pytest.raises(dg.DiffError, match=message):
        dg.diff_graph(str(old), new, output=str(out))

    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.jsonl", "old.jsonl"]


def test_cli_exit_codes_and_output_overwrite(tmp_path, capsys, monkeypatch):
    old = _write(tmp_path / "old.jsonl", [_node("a")])
    same = _write(
        tmp_path / "same.jsonl", [_node("a")], {**_HEADER, "workspace": "café 图谱"}
    )
    # A change large enough to flush the buffered header before close.
    added = _node("北京", description="x" * io.DEFAULT_BUFFER_SIZE)
    new = _write(tmp_path / "new.jsonl", [_node("a"), added])
    out = tmp_path / "changes.jsonl"
    out.write_text("keep me\n", encoding="utf-8")

    # A Windows pipe may encode "é" but not "图谱". Both must round-trip.
    with monkeypatch.context() as patch:
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
        patch.setattr("sys.stdout", stream)
        dg.main([old, same])  # identical: no SystemExit, exit status 0
        summary = json.loads(stream.buffer.getvalue())
    assert summary["identical"] is True
    assert summary["new"]["workspace"] == "café 图谱"

    with pytest.raises(SystemExit) as refused:
        dg.main([old, new, "--output", str(out)])
    assert refused.value.code == 2
    assert "pass --overwrite" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "keep me\n"

    # Both the write and the flush retried by close fail.
    with monkeypatch.context() as patch:
        patch.setattr(dg, "open", _open_on_full_disk, raising=False)
        with pytest.raises(SystemExit) as full:
            dg.main([old, new, "--output", str(out), "--overwrite"])
        assert full.value.code == 2
        assert "disk full" in capsys.readouterr().err
        assert out.read_text(encoding="utf-8") == "keep me\n"
        assert not list(tmp_path.glob("*.partial"))

    with pytest.raises(SystemExit) as differs:
        dg.main([old, new, "--output", str(out), "--overwrite"])
    assert differs.value.code == 1
    stdout = capsys.readouterr().out
    assert "北京" in stdout  # Keep UTF-8 output readable.
    assert json.loads(stdout)["nodes"]["added"] == 1
    assert [r["id"] for r in _read(out)[1:]] == ["北京"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "changes.jsonl", "new.jsonl", "old.jsonl", "same.jsonl"
    ]  # fmt: skip

    # Another run publishing the same output first wins; this one is refused
    # and leaves that file alone, even without --overwrite on either.
    def raced(path, overwrite):
        opened = real_open(path, overwrite)
        out.write_text("other run\n", encoding="utf-8")
        return opened

    out.unlink()
    real_open = dg._open_output
    monkeypatch.setattr(dg, "_open_output", raced)
    with pytest.raises(SystemExit) as lost:
        dg.main([old, new, "--output", str(out)])
    assert lost.value.code == 2
    assert "pass --overwrite" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "other run\n"
    assert not list(tmp_path.glob("*.partial"))

    # A SQLite failure (a full disk) is a refusal, not "the graphs differ".
    def disk_full(*_args):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(dg.tempfile, "tempdir", str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(dg.Spool, "insert", disk_full)
        with pytest.raises(SystemExit) as failed:
            dg.main([old, new])
        assert failed.value.code == 2
        assert "database or disk is full" in capsys.readouterr().err
        assert not list(tmp_path.glob("lightrag-diff-*"))

    # The same failure while the spool creates its tables still removes the
    # spool directory: the constructor never returns a spool to close.
    with monkeypatch.context() as patch:
        _limit_spool_to_one_page(patch)
        with pytest.raises(SystemExit) as failed:
            dg.main([old, new])
        assert failed.value.code == 2
        assert "database or disk is full" in capsys.readouterr().err
        assert not list(tmp_path.glob("lightrag-diff-*"))


@pytest.mark.parametrize(
    ("backend_name", "node_extra", "edge_extra"),
    [
        (
            "MongoGraphStorage",
            {"_id": "a", "source_ids": ["c1"]},
            {
                "_id": "a_b",
                "source_ids": ["c1"],
                "source_node_id": "a",
                "target_node_id": "b",
                "edge_lo": "a",
                "edge_hi": "b",
            },
        ),
        (
            "OpenSearchGraphStorage",
            {"_id": "a", "source_ids": ["c1"]},
            {
                "_id": "a_b",
                "source_ids": ["c1"],
                "source_node_id": "a",
                "target_node_id": "b",
                "endpoints": ["a", "b"],
            },
        ),
    ],
    ids=["mongodb", "opensearch"],
)
def test_ignore_backend_fields_for_cross_backend_exports(
    tmp_path, capsys, backend_name, node_extra, edge_extra
):
    """Cross-backend exports carry backend-derived keys on MongoDB/OpenSearch.

    New test function because existing tests compare single-backend or synthetic
    records without backend-derived node/edge key sets.
    """
    old = _write(
        tmp_path / "old.jsonl",
        [
            _node("a", entity_id="a", description="same", source_id="c1"),
            _node("b", entity_id="b", source_id="c1"),
            _edge("a", "b", weight=1.0, description="link", source_id="c1"),
        ],
        {**_HEADER, "graph_storage": "NetworkXStorage"},
    )
    new = _write(
        tmp_path / "new.jsonl",
        [
            _node("a", entity_id="a", description="same", source_id="c1", **node_extra),
            _node("b", entity_id="b", source_id="c1"),
            _edge(
                "a",
                "b",
                weight=1.0,
                description="link",
                source_id="c1",
                **edge_extra,
            ),
        ],
        {**_HEADER, "graph_storage": backend_name},
    )

    # Default remains strict so same-backend internal field corruption is visible.
    strict = dg.diff_graph(old, new)
    assert strict.identical is False
    assert "ignore_backend_fields" not in strict.as_dict()

    # Opt-in flag strips backend-derived keys on nodes and edges separately.
    out = tmp_path / "changes.jsonl"
    relaxed = dg.diff_graph(old, new, output=str(out), ignore_backend_fields=True)
    assert relaxed.identical is True
    assert relaxed.as_dict()["ignore_backend_fields"] is True
    assert _read(out)[0]["ignore_backend_fields"] is True

    # CLI flag exits 0 and reports ignore_backend_fields in summary JSON.
    dg.main([old, new, "--ignore-backend-fields"])
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["identical"] is True
    assert cli_summary["ignore_backend_fields"] is True


def test_ignore_backend_fields_keeps_semantic_and_node_edge_only_changes(tmp_path):
    """Real property changes and edge-only backend keys on nodes still surface.

    New test function paired with test_ignore_backend_fields_for_cross_backend_exports
    to pin scope boundaries (node vs edge keys and semantic fields).
    """
    old = _write(
        tmp_path / "old.jsonl",
        [
            _node("a", description="old", endpoints="custom-v1"),
            _node("b"),
            _edge("a", "b", weight=1.0, description="same"),
        ],
    )
    new = _write(
        tmp_path / "new.jsonl",
        [
            _node(
                "a",
                description="new",
                endpoints="custom-v2",
                _id="a",
                source_ids=["c1"],
            ),
            _node("b"),
            _edge("a", "b", weight=2.0, description="same", endpoints=["a", "b"]),
        ],
    )

    report = dg.diff_graph(old, new, ignore_backend_fields=True)
    assert report.identical is False
    assert report.as_dict()["changed_fields"] == {
        "nodes": {"description": 1, "endpoints": 1},
        "edges": {"weight": 1},
    }
