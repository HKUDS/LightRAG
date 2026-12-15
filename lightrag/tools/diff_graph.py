#!/usr/bin/env python3
"""Compare two ``graph.jsonl`` exports, without loading either one whole.

Reads two files written by ``lightrag-export-graph --format jsonl`` and reports
which entities (nodes) and relations (edges) were added, removed or changed
between them. No storage, LLM or embedding configuration is needed.

Rules a caller must know:

- Both files must start with a ``lightrag-graph`` version 1 header. A line that
  is not valid JSON, or a record that is not a node or an edge, refuses the
  whole diff with its line number; nothing is written.
- Each file is streamed into a private temporary SQLite file, and the diff is
  computed with indexed joins, so memory does not grow with the graphs.
- Edges are undirected: ``A->B`` and ``B->A`` are the same relation. A second
  row for the same node id or the same endpoint pair in one file is counted
  under ``duplicates`` and ignored (the first row is kept).
- ``source_id`` and ``file_path`` hold ``<SEP>``-joined lists whose order is
  not meaningful; they are compared as sets of their parts.
- ``--ignore-field`` drops a property from the comparison (for example
  ``created_at``, which every re-index rewrites).
- The exit code follows ``diff(1)``: ``0`` same graph, ``1`` differences,
  ``2`` refused. The summary is JSON on stdout; errors go to stderr.

See ``docs/GraphDiff.md`` for the output format and examples.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sqlite3
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, TextIO

from lightrag.constants import GRAPH_FIELD_SEP

FORMAT_NAME = "lightrag-graph"
FORMAT_VERSION = 1
DIFF_FORMAT_NAME = "lightrag-graph-diff"
DIFF_FORMAT_VERSION = 1
SET_FIELDS = ("source_id", "file_path")
MAX_REPORTED_EXAMPLES = 20
MAX_REPORTED_FILES = 20
INSERT_BATCH = 1000
SIDES = ("old", "new")
CHANGES = ("added", "removed", "changed")


class DiffError(RuntimeError):
    """The input was refused; no output was written."""


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def _side_counts() -> dict[str, int]:
    return {"old": 0, "new": 0, "added": 0, "removed": 0, "changed": 0}


@dataclass
class DiffReport:
    old: dict[str, Any] = field(default_factory=dict)
    new: dict[str, Any] = field(default_factory=dict)
    ignored_fields: list[str] = field(default_factory=list)
    nodes: dict[str, int] = field(default_factory=_side_counts)
    edges: dict[str, int] = field(default_factory=_side_counts)
    changed_fields: dict[str, Counter] = field(
        default_factory=lambda: {"nodes": Counter(), "edges": Counter()}
    )
    duplicates: dict[str, dict[str, int]] = field(
        default_factory=lambda: {s: {"nodes": 0, "edges": 0} for s in SIDES}
    )
    by_file: dict[str, Counter] = field(default_factory=dict)
    examples: dict[str, dict[str, list]] = field(
        default_factory=lambda: {
            "nodes": {c: [] for c in CHANGES},
            "edges": {c: [] for c in CHANGES},
        }
    )
    output: str | None = None

    @property
    def identical(self) -> bool:
        return not any(
            counts[c] for counts in (self.nodes, self.edges) for c in CHANGES
        )

    def _note(self, kind: str, change: str, key: Any, files: Iterable[str]) -> None:
        getattr(self, kind)[change] += 1
        sample = self.examples[kind][change]
        if len(sample) < MAX_REPORTED_EXAMPLES:
            sample.append(key)
        for name in files:
            self.by_file.setdefault(name, Counter())[f"{kind}_{change}"] += 1

    def as_dict(self) -> dict[str, Any]:
        def unchanged(counts: dict[str, int]) -> int:
            return counts["new"] - counts["added"] - counts["changed"]

        files = sorted(
            self.by_file.items(), key=lambda item: (-sum(item[1].values()), item[0])
        )
        return {
            "identical": self.identical,
            "old": self.old,
            "new": self.new,
            "ignored_fields": self.ignored_fields,
            "nodes": {**self.nodes, "unchanged": unchanged(self.nodes)},
            "edges": {**self.edges, "unchanged": unchanged(self.edges)},
            "changed_fields": {
                kind: dict(counter.most_common())
                for kind, counter in self.changed_fields.items()
            },
            "duplicates": self.duplicates,
            "by_file": [
                {"file_path": name, **dict(sorted(counts.items()))}
                for name, counts in files[:MAX_REPORTED_FILES]
            ],
            "files_with_changes": len(self.by_file),
            "examples": self.examples,
            "output": self.output,
        }


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------


def _split(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    return [part for part in value.split(GRAPH_FIELD_SEP) if part]


def normalize(props: dict[str, Any], ignored: frozenset[str]) -> dict[str, Any]:
    """The properties as compared: ignored fields dropped, list fields as sets."""
    out: dict[str, Any] = {}
    for key, value in props.items():
        if key in ignored:
            continue
        if key in SET_FIELDS and isinstance(value, str):
            value = sorted(set(_split(value)))
        out[key] = value
    return out


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def changed_keys(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    return sorted(
        key
        for key in old.keys() | new.keys()
        if key not in old or key not in new or _canon(old[key]) != _canon(new[key])
    )


# --------------------------------------------------------------------------
# Spool
# --------------------------------------------------------------------------


class Spool:
    """Both graphs in one private temporary SQLite file.

    Rows keep the stored properties as written (``raw``) and their normalized
    canonical form (``canon``); the diff compares ``canon`` and reports ``raw``.
    """

    def __init__(self) -> None:
        self._dir = tempfile.mkdtemp(prefix="lightrag-diff-")
        self._db = sqlite3.connect(os.path.join(self._dir, "diff.sqlite"))
        for side in SIDES:
            self._db.execute(
                f"CREATE TABLE nodes_{side} (id TEXT PRIMARY KEY, raw TEXT NOT NULL,"
                " canon TEXT NOT NULL) WITHOUT ROWID"
            )
            self._db.execute(
                f"CREATE TABLE edges_{side} (a TEXT NOT NULL, b TEXT NOT NULL,"
                " source TEXT NOT NULL, target TEXT NOT NULL, raw TEXT NOT NULL,"
                " canon TEXT NOT NULL, PRIMARY KEY (a, b)) WITHOUT ROWID"
            )

    def insert(self, table: str, rows: list[tuple]) -> int:
        """Insert rows, keeping the first of each key; return the duplicates."""
        if not rows:
            return 0
        marks = ",".join("?" * len(rows[0]))
        before = self._db.total_changes
        self._db.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({marks})", rows)
        return len(rows) - (self._db.total_changes - before)

    def count(self, table: str) -> int:
        return self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def query(self, sql: str) -> Iterator[tuple]:
        return self._db.execute(sql)

    def close(self) -> None:
        self._db.close()
        for name in os.listdir(self._dir):
            os.remove(os.path.join(self._dir, name))
        os.rmdir(self._dir)


def _check_header(path: str, lineno: int, record: Any) -> dict[str, Any]:
    if not isinstance(record, dict) or record.get("type") != "header":
        raise DiffError(f"{path}:{lineno}: the first record must be the header")
    if record.get("format") != FORMAT_NAME:
        raise DiffError(
            f"{path}:{lineno}: format {record.get('format')!r} is not {FORMAT_NAME!r}"
        )
    if record.get("version") != FORMAT_VERSION:
        raise DiffError(
            f"{path}:{lineno}: version {record.get('version')!r} is not supported"
            f" (expected {FORMAT_VERSION})"
        )
    return {
        "path": path,
        **{
            key: record.get(key)
            for key in ("graph_storage", "workspace", "exported_at")
            if key in record
        },
    }


def _records(path: str) -> Iterator[tuple[int, Any]]:
    with open(path, encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError as exc:
                raise DiffError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from None


def _properties(path: str, lineno: int, record: dict) -> dict[str, Any]:
    props = record.get("properties", {})
    if not isinstance(props, dict):
        raise DiffError(f"{path}:{lineno}: properties must be an object")
    return props


def load(
    spool: Spool, side: str, path: str, ignored: frozenset[str], report: DiffReport
) -> dict[str, Any]:
    """Stream one export into the spool and return its header metadata."""
    header: dict[str, Any] | None = None
    nodes: list[tuple] = []
    edges: list[tuple] = []
    dups = report.duplicates[side]

    def flush() -> None:
        dups["nodes"] += spool.insert(f"nodes_{side}", nodes)
        dups["edges"] += spool.insert(f"edges_{side}", edges)
        nodes.clear()
        edges.clear()

    for lineno, record in _records(path):
        if header is None:
            header = _check_header(path, lineno, record)
            continue
        kind = record.get("type") if isinstance(record, dict) else None
        if kind == "node":
            node_id = record.get("id")
            if not isinstance(node_id, str):
                raise DiffError(f"{path}:{lineno}: node id must be a string")
            props = _properties(path, lineno, record)
            nodes.append((node_id, _canon(props), _canon(normalize(props, ignored))))
        elif kind == "edge":
            source, target = record.get("source"), record.get("target")
            if not isinstance(source, str) or not isinstance(target, str):
                raise DiffError(f"{path}:{lineno}: edge endpoints must be strings")
            props = _properties(path, lineno, record)
            edges.append(
                (
                    min(source, target),
                    max(source, target),
                    source,
                    target,
                    _canon(props),
                    _canon(normalize(props, ignored)),
                )
            )
        elif kind == "header":
            raise DiffError(f"{path}:{lineno}: a second header")
        else:
            raise DiffError(f"{path}:{lineno}: unknown record type {kind!r}")
        if len(nodes) + len(edges) >= INSERT_BATCH:
            flush()
    if header is None:
        raise DiffError(f"{path}: empty file, no header")
    flush()
    report.nodes[side] = spool.count(f"nodes_{side}")
    report.edges[side] = spool.count(f"edges_{side}")
    return header


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


def _files(*props: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for p in props:
        names.update(_split(p.get("file_path")))
    return names


def _diff_nodes(
    spool: Spool, ignored: frozenset[str], report: DiffReport
) -> Iterator[dict]:
    for change, sql in (
        (
            "removed",
            "SELECT o.id, o.raw FROM nodes_old o LEFT JOIN nodes_new n"
            " ON n.id = o.id WHERE n.id IS NULL ORDER BY o.id",
        ),
        (
            "added",
            "SELECT n.id, n.raw FROM nodes_new n LEFT JOIN nodes_old o"
            " ON o.id = n.id WHERE o.id IS NULL ORDER BY n.id",
        ),
    ):
        for node_id, raw in spool.query(sql):
            props = json.loads(raw)
            report._note("nodes", change, node_id, _files(props))
            yield {"type": "node", "change": change, "id": node_id, "properties": props}

    sql = (
        "SELECT o.id, o.raw, n.raw FROM nodes_old o JOIN nodes_new n ON n.id = o.id"
        " WHERE o.canon != n.canon ORDER BY o.id"
    )
    for node_id, old_raw, new_raw in spool.query(sql):
        old, new = json.loads(old_raw), json.loads(new_raw)
        keys = changed_keys(normalize(old, ignored), normalize(new, ignored))
        report._note("nodes", "changed", node_id, _files(old, new))
        report.changed_fields["nodes"].update(keys)
        yield {
            "type": "node",
            "change": "changed",
            "id": node_id,
            "fields": keys,
            "old": {k: old[k] for k in keys if k in old},
            "new": {k: new[k] for k in keys if k in new},
        }


def _diff_edges(
    spool: Spool, ignored: frozenset[str], report: DiffReport
) -> Iterator[dict]:
    for change, sql in (
        (
            "removed",
            "SELECT o.source, o.target, o.raw FROM edges_old o LEFT JOIN edges_new n"
            " ON n.a = o.a AND n.b = o.b WHERE n.a IS NULL ORDER BY o.a, o.b",
        ),
        (
            "added",
            "SELECT n.source, n.target, n.raw FROM edges_new n LEFT JOIN edges_old o"
            " ON o.a = n.a AND o.b = n.b WHERE o.a IS NULL ORDER BY n.a, n.b",
        ),
    ):
        for source, target, raw in spool.query(sql):
            props = json.loads(raw)
            report._note("edges", change, [source, target], _files(props))
            yield {
                "type": "edge",
                "change": change,
                "source": source,
                "target": target,
                "properties": props,
            }

    sql = (
        "SELECT n.source, n.target, o.raw, n.raw FROM edges_old o JOIN edges_new n"
        " ON n.a = o.a AND n.b = o.b WHERE o.canon != n.canon ORDER BY o.a, o.b"
    )
    for source, target, old_raw, new_raw in spool.query(sql):
        old, new = json.loads(old_raw), json.loads(new_raw)
        keys = changed_keys(normalize(old, ignored), normalize(new, ignored))
        report._note("edges", "changed", [source, target], _files(old, new))
        report.changed_fields["edges"].update(keys)
        yield {
            "type": "edge",
            "change": "changed",
            "source": source,
            "target": target,
            "fields": keys,
            "old": {k: old[k] for k in keys if k in old},
            "new": {k: new[k] for k in keys if k in new},
        }


def _open_output(path: str, overwrite: bool) -> tuple[TextIO, str]:
    if os.path.lexists(path) and not overwrite:
        raise DiffError(f"{path} exists; pass --overwrite to replace it")
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise DiffError(f"output directory {directory} does not exist")
    partial = f"{path}.{secrets.token_hex(4)}.partial"
    return open(partial, "x", encoding="utf-8"), partial


def diff_graph(
    old_path: str,
    new_path: str,
    output: str | None = None,
    ignore_fields: Iterable[str] = (),
    overwrite: bool = False,
) -> DiffReport:
    """Compare two ``graph.jsonl`` exports.

    Raises ``DiffError`` when an input is refused or the output exists. When
    ``output`` is given, every change is written there as JSON lines; the file
    appears only once the whole diff succeeded.
    """
    ignored = frozenset(ignore_fields)
    report = DiffReport(ignored_fields=sorted(ignored))
    if output is not None:
        for source in (old_path, new_path):
            if os.path.exists(output) and os.path.samefile(source, output):
                raise DiffError(f"output {output} is one of the inputs")

    spool = Spool()
    try:
        report.old = load(spool, "old", old_path, ignored, report)
        report.new = load(spool, "new", new_path, ignored, report)

        stream: TextIO | None = None
        partial = None
        if output is not None:
            stream, partial = _open_output(output, overwrite)
        try:
            if stream is not None:
                header = {
                    "type": "header",
                    "format": DIFF_FORMAT_NAME,
                    "version": DIFF_FORMAT_VERSION,
                    "old": report.old,
                    "new": report.new,
                    "ignored_fields": report.ignored_fields,
                }
                stream.write(_canon_line(header))
            for record in _diff_nodes(spool, ignored, report):
                if stream is not None:
                    stream.write(_canon_line(record))
            for record in _diff_edges(spool, ignored, report):
                if stream is not None:
                    stream.write(_canon_line(record))
            if stream is not None:
                stream.close()
                os.replace(partial, output)
                report.output = output
        except BaseException:
            if stream is not None:
                stream.close()
                os.remove(partial)
            raise
    finally:
        spool.close()
    return report


def _canon_line(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="lightrag-diff-graph",
        description=(
            "Compare two graph.jsonl exports written by lightrag-export-graph."
            " Exit code: 0 same graph, 1 differences, 2 refused."
        ),
    )
    parser.add_argument("old", help="the earlier graph.jsonl")
    parser.add_argument("new", help="the later graph.jsonl")
    parser.add_argument(
        "--output",
        help="write every change to this file as JSON lines",
    )
    parser.add_argument(
        "--ignore-field",
        action="append",
        default=[],
        metavar="NAME",
        help="property to leave out of the comparison (repeatable), e.g. created_at",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing --output file"
    )
    args = parser.parse_args(argv)

    try:
        report = diff_graph(
            args.old,
            args.new,
            output=args.output,
            ignore_fields=args.ignore_field,
            overwrite=args.overwrite,
        )
    except (DiffError, OSError) as exc:
        print(f"lightrag-diff-graph: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    if not report.identical:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
