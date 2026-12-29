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
- Edges are undirected: ``A->B`` and ``B->A`` are the same relation. Every
  row for the same node id or the same endpoint pair in one file is kept: the
  extra rows are counted under ``duplicates``, and the record is compared as
  the multiset of all its rows, so a change in any of them is reported.
- ``source_id`` and ``file_path`` hold ``<SEP>``-joined lists whose order is
  not meaningful; they are compared as sets of their parts. An integer and a
  float of the same value (``1`` and ``1.0``) are equal.
- An input that is not UTF-8, and a failure of the temporary SQLite file
  (a full disk), refuse the diff too: the CLI exits ``2``, never ``1``.
- ``--ignore-field`` drops a property from the comparison (for example
  ``created_at``, which every re-index rewrites).
- ``--ignore-backend-fields`` drops the properties MongoDB and OpenSearch add
  to their own records (``BACKEND_NODE_KEYS`` on nodes, ``BACKEND_EDGE_KEYS``
  on edges, the ones ``lightrag-import-graph`` drops). Without it an export
  of either backend differs in every record from another backend's, and a
  MongoDB export from its own re-import (a new ``_id`` on every edge).
- The exit code follows ``diff(1)``: ``0`` same graph, ``1`` differences,
  ``2`` refused. The summary is JSON on stdout; errors go to stderr.

See ``lightrag/tools/README_DIFF_GRAPH.md`` for the output format and examples.
"""

from __future__ import annotations

import argparse
import json
import itertools
import os
import re
import secrets
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, TextIO

from lightrag.constants import (
    GRAPH_FIELD_SEP,
    SOURCE_IDS_LIMIT_METHOD_FIFO,
    SOURCE_IDS_LIMIT_METHOD_KEEP,
)
from lightrag.tools._json_stdout import print_json
from lightrag.tools.import_graph import BACKEND_EDGE_KEYS, BACKEND_NODE_KEYS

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
# Match utils_pipeline.PLACEHOLDER_DOCUMENT_SOURCES without importing the
# pipeline into this standalone tool. Keep the stored values in the diff.
_MISSING_FILE_PATHS = {"", "no-file-path", "unknown_source"}
# The entry operate.py appends to a truncated file_path list names no file, so
# by_file skips it. Its word is configurable (file_path_more_placeholder), so
# the shape is matched: "...<word>...(KEEP Old)", "...<word>...(FIFO)" from
# ingestion, "...<word>...(KEEP 100/151)" from a rebuild.
_FILE_PATH_PLACEHOLDER = re.compile(
    rf"^\.\.\..+\.\.\.\(({SOURCE_IDS_LIMIT_METHOD_KEEP}|{SOURCE_IDS_LIMIT_METHOD_FIFO})"
    r"( Old| \d+/\d+)?\)$"
)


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
    ignore_backend_fields: bool = False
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
        out = {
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
        if self.ignore_backend_fields:
            out["ignore_backend_fields"] = True
        return out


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
            # Still a string, so it equals only another <SEP> string with the
            # same parts, never a list or an object: that is a type change.
            value = GRAPH_FIELD_SEP.join(sorted(set(_split(value))))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            value = _number(value)
        elif isinstance(value, (list, dict)):
            value = _nested_numbers(value)
        out[key] = value
    return out


def _nested_numbers(value: list | dict) -> list | dict:
    """``value`` with ``_number`` applied to every numeric leaf.

    Re-parsed through the C JSON parser rather than walked in Python, so a
    value as deep as ``_records`` accepted cannot overflow the recursion
    limit here; containers, order and booleans are kept as they are.
    """
    return json.loads(
        json.dumps(value, ensure_ascii=False),
        parse_int=lambda text: _number(int(text)),
        parse_float=lambda text: _number(float(text)),
    )


def _number(value: int | float) -> int | float:
    """One representation per numeric value.

    Backends do not agree on ``1`` versus ``1.0``: an int that a float holds
    exactly becomes that float (any other int stays as it is), and ``-0.0``
    becomes ``0.0``. Non-finite floats never get here: ``_records`` refuses
    them.
    """
    if isinstance(value, int):
        try:
            as_float = float(value)
        except OverflowError:
            return value
        if as_float != value:
            return value
        value = as_float
    return 0.0 if value == 0 else value


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def changed_keys(
    old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]
) -> list[str]:
    """Properties whose values differ, comparing every row of a record.

    Each property is compared as the multiset of its values over the rows
    (``""`` stands for a row that lacks it; no canonical JSON is empty).
    """

    def values(rows: list[dict[str, Any]], key: str) -> list[str]:
        return sorted(_canon(row[key]) if key in row else "" for row in rows)

    keys = set().union(*old_rows, *new_rows)
    return sorted(k for k in keys if values(old_rows, k) != values(new_rows, k))


def _rows(raw: str) -> list[dict[str, Any]]:
    """The rows of a spooled record: one object, or a list for duplicates."""
    value = json.loads(raw)
    return value if isinstance(value, list) else [value]


# --------------------------------------------------------------------------
# Spool
# --------------------------------------------------------------------------


class Spool:
    """Both graphs in one private temporary SQLite file.

    Rows keep the stored properties as written (``raw``) and their normalized
    canonical form (``canon``); the diff compares ``canon`` and reports ``raw``.
    Rows are first written as read (``<table>_rows``), then folded into one
    record per key (``<table>``): a key with several rows stores the JSON list
    of their ``raw`` in file order and the sorted list of their ``canon``.
    """

    _KEYS = {"nodes": ("id",), "edges": ("a", "b")}

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        node_cols = "id TEXT NOT NULL, raw TEXT NOT NULL, canon TEXT NOT NULL"
        edge_cols = (
            "a TEXT NOT NULL, b TEXT NOT NULL, source TEXT NOT NULL,"
            " target TEXT NOT NULL, raw TEXT NOT NULL, canon TEXT NOT NULL"
        )
        for side in SIDES:
            self._db.execute(f"CREATE TABLE nodes_{side}_rows ({node_cols})")
            self._db.execute(f"CREATE TABLE edges_{side}_rows ({edge_cols})")
            self._db.execute(
                f"CREATE TABLE nodes_{side} ({node_cols}, n INTEGER NOT NULL,"
                " PRIMARY KEY (id)) WITHOUT ROWID"
            )
            self._db.execute(
                f"CREATE TABLE edges_{side} ({edge_cols}, n INTEGER NOT NULL,"
                " PRIMARY KEY (a, b)) WITHOUT ROWID"
            )

    def insert(self, table: str, rows: list[tuple]) -> None:
        """Append rows as read; ``fold`` groups them by key afterwards."""
        if rows:
            marks = ",".join("?" * len(rows[0]))
            self._db.executemany(f"INSERT INTO {table}_rows VALUES ({marks})", rows)

    def fold(self, kind: str, side: str) -> int:
        """Fold each key's rows into one record; return the extra rows."""
        table = f"{kind}_{side}"
        key = ", ".join(self._KEYS[kind])
        width = len(self._KEYS[kind])
        self._db.execute(f"CREATE INDEX {table}_key ON {table}_rows ({key})")
        rows = self._db.cursor().execute(
            f"SELECT * FROM {table}_rows ORDER BY {key}, rowid"
        )
        extra = 0
        batch: list[tuple] = []
        for _, group in itertools.groupby(rows, key=lambda row: row[:width]):
            group = list(group)
            first = group[0]
            if len(group) == 1:
                batch.append((*first, 1))
            else:
                extra += len(group) - 1
                raw = "[" + ",".join(row[-2] for row in group) + "]"
                canon = "[" + ",".join(sorted(row[-1] for row in group)) + "]"
                batch.append((*first[:-2], raw, canon, len(group)))
            if len(batch) >= INSERT_BATCH:
                self._insert_folded(table, batch)
        self._insert_folded(table, batch)
        self._db.execute(f"DROP TABLE {table}_rows")
        return extra

    def _insert_folded(self, table: str, batch: list[tuple]) -> None:
        if batch:
            marks = ",".join("?" * len(batch[0]))
            self._db.executemany(f"INSERT INTO {table} VALUES ({marks})", batch)
            batch.clear()

    def count(self, table: str) -> int:
        return self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def query(self, sql: str) -> Iterator[tuple]:
        return self._db.execute(sql)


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
    # Decoded line by line, so a byte that is not UTF-8 is refused with its
    # line number like any other malformed input.
    with open(path, "rb") as stream:
        for lineno, data in enumerate(stream, start=1):
            try:
                line = data.decode("utf-8")
            except UnicodeDecodeError:
                raise DiffError(f"{path}:{lineno}: not UTF-8 text") from None
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                # Every record must also write back as strict UTF-8 JSON, as
                # the diff writes it: this refuses bare NaN / Infinity, and a
                # lone surrogate escape (\ud800) SQLite cannot store.
                json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
            except (ValueError, RecursionError) as exc:
                # ValueError covers JSONDecodeError, an integer past Python's
                # digit limit and UnicodeEncodeError; RecursionError is nesting
                # deeper than the interpreter's limit.
                raise DiffError(f"{path}:{lineno}: invalid JSON ({exc})") from None
            yield lineno, record


def _properties(path: str, lineno: int, record: dict) -> dict[str, Any]:
    props = record.get("properties", {})
    if not isinstance(props, dict):
        raise DiffError(f"{path}:{lineno}: properties must be an object")
    return props


def load(
    spool: Spool,
    side: str,
    path: str,
    node_ignored: frozenset[str],
    edge_ignored: frozenset[str],
    report: DiffReport,
) -> dict[str, Any]:
    """Stream one export into the spool and return its header metadata."""
    header: dict[str, Any] | None = None
    nodes: list[tuple] = []
    edges: list[tuple] = []
    dups = report.duplicates[side]

    def flush() -> None:
        spool.insert(f"nodes_{side}", nodes)
        spool.insert(f"edges_{side}", edges)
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
            nodes.append(
                (node_id, _canon(props), _canon(normalize(props, node_ignored)))
            )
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
                    _canon(normalize(props, edge_ignored)),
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
    for kind in ("nodes", "edges"):
        dups[kind] = spool.fold(kind, side)
    report.nodes[side] = spool.count(f"nodes_{side}")
    report.edges[side] = spool.count(f"edges_{side}")
    return header


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


def _files(*rows: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for side in rows:
        for props in side:
            names.update(
                name
                for name in _split(props.get("file_path"))
                if name.strip() not in _MISSING_FILE_PATHS
                and not _FILE_PATH_PLACEHOLDER.match(name)
            )
    return names


def _whole(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``properties`` of an added or removed record, plus ``rows`` if several."""
    if len(rows) == 1:
        return {"properties": rows[0]}
    return {"properties": rows, "rows": len(rows)}


def _change(
    old_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    ignored: frozenset[str],
    report: DiffReport,
    kind: str,
) -> dict[str, Any]:
    """``fields``/``old``/``new`` of a changed record; counts its fields."""
    keys = changed_keys(
        [normalize(r, ignored) for r in old_rows],
        [normalize(r, ignored) for r in new_rows],
    )
    report.changed_fields[kind].update(keys)
    if len(old_rows) == 1 and len(new_rows) == 1:
        old, new = old_rows[0], new_rows[0]
        return {
            "fields": keys,
            "old": {k: old[k] for k in keys if k in old},
            "new": {k: new[k] for k in keys if k in new},
        }
    # Several rows on a side: which row changed is not defined, so every row
    # is written in full, in file order.
    return {
        "fields": keys,
        "old": old_rows,
        "new": new_rows,
        "rows": {"old": len(old_rows), "new": len(new_rows)},
    }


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
            rows = _rows(raw)
            report._note("nodes", change, node_id, _files(rows))
            yield {"type": "node", "change": change, "id": node_id, **_whole(rows)}

    sql = (
        "SELECT o.id, o.raw, n.raw FROM nodes_old o JOIN nodes_new n ON n.id = o.id"
        " WHERE o.canon != n.canon ORDER BY o.id"
    )
    for node_id, old_raw, new_raw in spool.query(sql):
        old, new = _rows(old_raw), _rows(new_raw)
        report._note("nodes", "changed", node_id, _files(old, new))
        yield {
            "type": "node",
            "change": "changed",
            "id": node_id,
            **_change(old, new, ignored, report, "nodes"),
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
            rows = _rows(raw)
            report._note("edges", change, [source, target], _files(rows))
            yield {
                "type": "edge",
                "change": change,
                "source": source,
                "target": target,
                **_whole(rows),
            }

    sql = (
        "SELECT n.source, n.target, o.raw, n.raw FROM edges_old o JOIN edges_new n"
        " ON n.a = o.a AND n.b = o.b WHERE o.canon != n.canon ORDER BY o.a, o.b"
    )
    for source, target, old_raw, new_raw in spool.query(sql):
        old, new = _rows(old_raw), _rows(new_raw)
        report._note("edges", "changed", [source, target], _files(old, new))
        yield {
            "type": "edge",
            "change": "changed",
            "source": source,
            "target": target,
            **_change(old, new, ignored, report, "edges"),
        }


def _open_output(path: str, overwrite: bool) -> tuple[TextIO, str]:
    if os.path.lexists(path) and not overwrite:
        raise DiffError(f"{path} exists; pass --overwrite to replace it")
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise DiffError(f"output directory {directory} does not exist")
    partial = f"{path}.{secrets.token_hex(4)}.partial"
    return open(partial, "x", encoding="utf-8"), partial


def _publish(partial: str, output: str, overwrite: bool) -> None:
    """Move the finished file into place; without ``overwrite``, never clobber.

    A hard link fails if ``output`` appeared since ``_open_output`` checked
    (another run with the same output), so that run's file is kept. On a
    filesystem without hard links the check and the rename are two steps.
    """
    if overwrite:
        os.replace(partial, output)
        return
    try:
        os.link(partial, output)
    except FileExistsError:
        raise DiffError(f"{output} exists; pass --overwrite to replace it") from None
    except OSError:
        if os.path.lexists(output):
            raise DiffError(
                f"{output} exists; pass --overwrite to replace it"
            ) from None
        os.replace(partial, output)
        return
    os.remove(partial)


def diff_graph(
    old_path: str,
    new_path: str,
    output: str | None = None,
    ignore_fields: Iterable[str] = (),
    overwrite: bool = False,
    *,
    ignore_backend_fields: bool = False,
) -> DiffReport:
    """Compare two ``graph.jsonl`` exports.

    Raises ``DiffError`` when an input is refused or the output exists. When
    ``output`` is given, every change is written there as JSON lines; the file
    appears only once the whole diff succeeded. With ``ignore_backend_fields``
    the properties MongoDB and OpenSearch add to their own records
    (``BACKEND_NODE_KEYS`` on nodes, ``BACKEND_EDGE_KEYS`` on edges, the ones
    ``lightrag-import-graph`` drops) are left out of the comparison; use it
    when either export comes from one of those backends.
    """
    base_ignored = frozenset(ignore_fields)
    node_ignored = (
        base_ignored | frozenset(BACKEND_NODE_KEYS)
        if ignore_backend_fields
        else base_ignored
    )
    edge_ignored = (
        base_ignored | frozenset(BACKEND_EDGE_KEYS)
        if ignore_backend_fields
        else base_ignored
    )
    report = DiffReport(
        ignored_fields=sorted(base_ignored),
        ignore_backend_fields=ignore_backend_fields,
    )
    if output is not None:
        for source in (old_path, new_path):
            if os.path.exists(output) and os.path.samefile(source, output):
                raise DiffError(f"output {output} is one of the inputs")

    with (
        tempfile.TemporaryDirectory(prefix="lightrag-diff-") as tmp,
        closing(sqlite3.connect(os.path.join(tmp, "diff.sqlite"))) as db,
    ):
        spool = Spool(db)
        report.old = load(spool, "old", old_path, node_ignored, edge_ignored, report)
        report.new = load(spool, "new", new_path, node_ignored, edge_ignored, report)

        stream: TextIO | None = None
        partial = None
        if output is not None:
            stream, partial = _open_output(output, overwrite)
        try:
            if stream is not None:
                header: dict[str, Any] = {
                    "type": "header",
                    "format": DIFF_FORMAT_NAME,
                    "version": DIFF_FORMAT_VERSION,
                    "old": report.old,
                    "new": report.new,
                    "ignored_fields": report.ignored_fields,
                }
                if report.ignore_backend_fields:
                    header["ignore_backend_fields"] = True
                stream.write(_canon_line(header))
            for record in _diff_nodes(spool, node_ignored, report):
                if stream is not None:
                    stream.write(_canon_line(record))
            for record in _diff_edges(spool, edge_ignored, report):
                if stream is not None:
                    stream.write(_canon_line(record))
            if stream is not None:
                stream.close()
                _publish(partial, output, overwrite)
                report.output = output
        except BaseException:
            if stream is not None:
                try:
                    stream.close()
                finally:
                    # Closing can retry a failed flush on a full disk.
                    if os.path.exists(partial):
                        os.remove(partial)
            raise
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
        "--ignore-backend-fields",
        action="store_true",
        help=(
            "leave out the properties MongoDB and OpenSearch add to their own "
            "records (_id, source_ids, and the edge endpoint keys); use it when "
            "either export comes from one of those backends"
        ),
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
            ignore_backend_fields=args.ignore_backend_fields,
        )
    except (DiffError, OSError, sqlite3.Error) as exc:
        # sqlite3.Error (a full disk under the temporary file) is not an
        # OSError; uncaught, it would exit 1, which means "the graphs differ".
        print(f"lightrag-diff-graph: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    print_json(report.as_dict(), indent=2)
    if not report.identical:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
