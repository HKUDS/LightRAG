#!/usr/bin/env python3
"""Stream a workspace's knowledge graph to files, without loading it whole.

Reads the graph storage only, through the bounded-iteration API every
built-in graph backend implements (``iter_labels`` / ``get_nodes_batch`` /
``iter_edges``), and writes each batch as soon as it is read:

- ``jsonl`` (default): ``graph.jsonl``, one header line, then one object per
  node and per edge with every stored property. The format meant for re-import.
- ``csv``: ``nodes.csv`` and ``edges.csv``, the LightRAG fields as columns.
- ``graphml``: ``graph.graphml``, for Gephi, yEd and NetworkX.

Rules a caller must know:

- A backend without ``iter_labels`` / ``iter_edges`` is refused
  (``StorageCapabilityError``); there is no fallback to ``get_all_nodes``,
  which would load the graph into memory.
- Labels are spooled to a private temporary SQLite file before any node is
  read, so the label cursor is closed when ``get_nodes_batch`` asks for a
  connection (a pool of one would otherwise time out). The same file answers
  the dangling-endpoint check for edges.
- Nodes and edges are read in two passes with no snapshot across them. Stop
  writers for a consistent export; otherwise the summary reports the nodes
  that vanished between the passes and the edges whose endpoint was not
  exported.
- One export writes to a directory at a time: an OS lock on
  ``.lightrag-export.lock`` is held from the existing-output check to
  publication, and a second run into the same directory is refused.
- Output files are written under a ``.partial`` name private to the run and
  renamed only when the whole export succeeded; an existing output is refused
  unless ``--overwrite`` is given. The two csv files are renamed one at a
  time, so a failure between the renames leaves a mixed pair (and a non-zero
  exit).
- Output stays standard: NaN / infinity become the JSON strings ``"NaN"`` /
  ``"Infinity"`` / ``"-Infinity"`` (counted), and a graphml node id with a
  character XML 1.0 cannot carry is refused rather than altered.
- The CLI prints the summary as JSON on stdout and any warning on stderr, so
  stdout stays parseable.

See ``lightrag/tools/README_EXPORT_GRAPH.md`` for formats and examples.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import secrets
import sqlite3
import sys
import tempfile
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, TextIO
from xml.sax.saxutils import escape, quoteattr

from lightrag.tools._json_stdout import print_json

FORMAT_NAME = "lightrag-graph"
FORMAT_VERSION = 1
DEFAULT_BATCH_SIZE = 500
DEFAULT_OUTPUT_DIR = "./graph_export"
MAX_REPORTED_EXAMPLES = 20
LOCK_FILENAME = ".lightrag-export.lock"

# The workspace each supported graph backend resolves an empty name to. Used
# only to tell an explicit `--workspace ""` (the backend default) from a
# per-backend override that would move the export to another workspace.
_GRAPH_DEFAULT_WORKSPACES = {
    "NetworkXStorage": "",
    "Neo4JStorage": "base",
    "MemgraphStorage": "base",
    "PGGraphStorage": "default",
    "PGTableGraphStorage": "default",
    "MongoGraphStorage": "",
    "OpenSearchGraphStorage": "",
}

FORMATS = ("jsonl", "csv", "graphml")
OUTPUT_FILES = {
    "jsonl": ("graph.jsonl",),
    "csv": ("nodes.csv", "edges.csv"),
    "graphml": ("graph.graphml",),
}

# The fixed LightRAG schema used as CSV columns and GraphML keys. Any other
# property goes, JSON-encoded, into the ``extra`` column / key.
NODE_FIELDS = (
    "entity_id",
    "entity_type",
    "description",
    "source_id",
    "file_path",
    "created_at",
)
EDGE_FIELDS = (
    "source",
    "target",
    "weight",
    "description",
    "keywords",
    "source_id",
    "file_path",
    "created_at",
)


class ExportError(RuntimeError):
    """A refusal the operator can act on; reported without a traceback."""


@dataclass
class ExportReport:
    graph_storage: str
    workspace: str
    format: str
    files: list[str] = field(default_factory=list)
    nodes: int = 0
    edges: int = 0
    duplicate_labels: int = 0
    duplicate_edge_pairs: int = 0
    vanished_nodes: list[str] = field(default_factory=list)
    dangling_edges: list[tuple[str, str]] = field(default_factory=list)
    dangling_edge_count: int = 0
    vanished_node_count: int = 0
    replaced_xml_chars: int = 0
    non_finite_floats: int = 0

    @property
    def consistent(self) -> bool:
        return not (self.vanished_node_count or self.dangling_edge_count)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "graph_storage": self.graph_storage,
            "workspace": self.workspace,
            "format": self.format,
            "files": self.files,
            "nodes": self.nodes,
            "edges": self.edges,
            "consistent": self.consistent,
        }
        if self.duplicate_labels:
            out["duplicate_labels_skipped"] = self.duplicate_labels
        if self.duplicate_edge_pairs:
            out["duplicate_edge_pairs_kept"] = self.duplicate_edge_pairs
        if self.vanished_node_count:
            out["vanished_nodes"] = self.vanished_node_count
            out["vanished_node_examples"] = self.vanished_nodes
        if self.dangling_edge_count:
            out["dangling_edges"] = self.dangling_edge_count
            out["dangling_edge_examples"] = [list(e) for e in self.dangling_edges]
        if self.replaced_xml_chars:
            out["graphml_replaced_xml_chars"] = self.replaced_xml_chars
        if self.non_finite_floats:
            out["non_finite_floats_as_strings"] = self.non_finite_floats
        return out


# --------------------------------------------------------------------------
# Label spool: drains iter_labels, then replays labels and answers membership.
# --------------------------------------------------------------------------


class LabelSpool:
    """Private on-disk set of labels, in first-seen order.

    SQLite rather than a flat file because the edge pass needs a membership
    test per endpoint, and a Python set of every label is exactly the memory
    growth this tool exists to avoid.
    """

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        self._db.execute(
            "CREATE TABLE labels (seq INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL,"
            " exported INTEGER NOT NULL DEFAULT 0)"
        )
        self._db.execute(
            "CREATE TABLE pairs (a TEXT NOT NULL, b TEXT NOT NULL, PRIMARY KEY (a, b))"
            " WITHOUT ROWID"
        )

    def add(self, labels: Iterable[str]) -> int:
        """Insert labels, returning how many were duplicates."""
        labels = list(labels)
        before = self._db.total_changes
        self._db.executemany(
            "INSERT OR IGNORE INTO labels (label) VALUES (?)", ((x,) for x in labels)
        )
        return len(labels) - (self._db.total_changes - before)

    def batches(self, batch_size: int) -> Iterable[list[str]]:
        last = 0
        while True:
            rows = self._db.execute(
                "SELECT seq, label FROM labels WHERE seq > ? ORDER BY seq LIMIT ?",
                (last, batch_size),
            ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            yield [label for _, label in rows]

    def mark_exported(self, labels: Iterable[str]) -> None:
        self._db.executemany(
            "UPDATE labels SET exported = 1 WHERE label = ?", ((x,) for x in labels)
        )

    def exported_subset(self, labels: Iterable[str]) -> set[str]:
        wanted = list(set(labels))
        found: set[str] = set()
        # SQLite's default host-parameter limit is 999 on old builds.
        for i in range(0, len(wanted), 900):
            chunk = wanted[i : i + 900]
            marks = ",".join("?" * len(chunk))
            found.update(
                row[0]
                for row in self._db.execute(
                    f"SELECT label FROM labels WHERE exported = 1 AND label IN ({marks})",
                    chunk,
                )
            )
        return found

    def add_pairs(self, edges: Iterable[dict]) -> int:
        """Record each edge's undirected pair, returning how many were seen before.

        Graphs are undirected: a second row for the same pair (``A->B`` beside
        ``B->A``, which a directed edge table such as Apache AGE's can hold) is
        written as stored, and only counted here.
        """
        pairs = [
            (min(s, t), max(s, t))
            for s, t in ((str(e["source"]), str(e["target"])) for e in edges)
        ]
        before = self._db.total_changes
        self._db.executemany("INSERT OR IGNORE INTO pairs (a, b) VALUES (?, ?)", pairs)
        return len(pairs) - (self._db.total_changes - before)


# --------------------------------------------------------------------------
# Value helpers shared by the CSV and GraphML writers.
# --------------------------------------------------------------------------


def _finite(value: Any) -> tuple[Any, int]:
    """``value`` with every NaN / infinity replaced by its JSON-style name."""
    if isinstance(value, float) and not math.isfinite(value):
        if value != value:
            return "NaN", 1
        return ("Infinity" if value > 0 else "-Infinity"), 1
    if isinstance(value, dict):
        out, n = {}, 0
        for key, item in value.items():
            out[key], k = _finite(item)
            n += k
        return out, n
    if isinstance(value, (list, tuple)):
        items = [_finite(item) for item in value]
        return [item for item, _ in items], sum(k for _, k in items)
    return value, 0


def _dumps(obj: Any) -> tuple[str, int]:
    """Standard JSON for ``obj`` and how many non-finite floats it held.

    ``json.dumps`` writes NaN / infinity as bare ``NaN`` / ``Infinity``
    tokens, which strict JSON readers reject (NetworkX workspaces can hold
    them, see ``TestPortableButUnencodableValuesAreNotThisBackendsBusiness``).
    They are written as the strings ``"NaN"`` / ``"Infinity"`` /
    ``"-Infinity"`` instead and counted; ordinary values take the first,
    unchanged ``json.dumps`` call.
    """
    try:
        return json.dumps(obj, ensure_ascii=False, default=str, allow_nan=False), 0
    except ValueError:
        fixed, n = _finite(obj)
        text = json.dumps(fixed, ensure_ascii=False, default=str, allow_nan=False)
        return text, n


def split_node(label: str, props: dict[str, Any]) -> tuple[dict[str, Any], dict]:
    """Fixed node fields and the remaining properties.

    ``entity_id`` is the label; a stored ``entity_id`` property that differs
    from it is kept in ``extra`` rather than dropped.
    """
    props = dict(props)
    fixed: dict[str, Any] = {"entity_id": label}
    if props.get("entity_id", label) == label:
        props.pop("entity_id", None)
    for name in NODE_FIELDS[1:]:
        if name in props:
            fixed[name] = props.pop(name)
    return fixed, props


def split_edge(edge: dict[str, Any]) -> tuple[dict[str, Any], dict]:
    props = dict(edge)
    fixed = {name: props.pop(name) for name in EDGE_FIELDS if name in props}
    return fixed, props


# --------------------------------------------------------------------------
# Writers. Each takes open .partial streams and is fed batch by batch.
# --------------------------------------------------------------------------


class _Writer:
    """Counts what the writers had to rewrite to keep their output standard."""

    non_finite = 0
    replaced = 0

    def _json(self, obj: Any) -> str:
        text, n = _dumps(obj)
        self.non_finite += n
        return text

    def _json_line(self, obj: dict[str, Any]) -> str:
        return self._json(obj) + "\n"

    def _cell(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return repr(value) if isinstance(value, float) else str(value)
        return self._json(value)


class JsonlWriter(_Writer):
    def __init__(self, streams: list[TextIO], header: dict[str, Any]) -> None:
        (self._out,) = streams
        self._out.write(self._json_line(header))

    def nodes(self, rows: list[tuple[str, dict]]) -> None:
        self._out.writelines(
            self._json_line({"type": "node", "id": label, "properties": props})
            for label, props in rows
        )

    def edges(self, rows: list[dict]) -> None:
        for edge in rows:
            props = dict(edge)
            source, target = props.pop("source"), props.pop("target")
            self._out.write(
                self._json_line(
                    {
                        "type": "edge",
                        "source": source,
                        "target": target,
                        "properties": props,
                    }
                )
            )

    def close(self) -> None:
        pass


class CsvWriter(_Writer):
    def __init__(self, streams: list[TextIO], header: dict[str, Any]) -> None:
        nodes_out, edges_out = streams
        self._nodes = csv.writer(nodes_out)
        self._edges = csv.writer(edges_out)
        self._nodes.writerow([*NODE_FIELDS, "extra"])
        self._edges.writerow([*EDGE_FIELDS, "extra"])

    def _row(self, fields: tuple[str, ...], fixed: dict, extra: dict) -> list[str]:
        return [self._cell(fixed.get(name)) for name in fields] + [
            self._json(extra) if extra else ""
        ]

    def nodes(self, rows: list[tuple[str, dict]]) -> None:
        self._nodes.writerows(
            self._row(NODE_FIELDS, *split_node(label, props)) for label, props in rows
        )

    def edges(self, rows: list[dict]) -> None:
        self._edges.writerows(self._row(EDGE_FIELDS, *split_edge(e)) for e in rows)

    def close(self) -> None:
        pass


def _xml_safe(text: str) -> tuple[str, int]:
    """Replace the code points XML 1.0 cannot carry, counting them."""
    replaced = 0
    out = []
    for ch in text:
        cp = ord(ch)
        if (
            cp in (0x9, 0xA, 0xD)
            or 0x20 <= cp <= 0xD7FF
            or 0xE000 <= cp <= 0xFFFD
            or 0x10000 <= cp <= 0x10FFFF
        ):
            out.append(ch)
        else:
            out.append("\ufffd")
            replaced += 1
    return ("".join(out), replaced) if replaced else (text, 0)


class GraphmlWriter(_Writer):
    """One-pass GraphML: keys are the fixed schema plus ``extra``."""

    def __init__(self, streams: list[TextIO], header: dict[str, Any]) -> None:
        (self._out,) = streams
        out = self._out
        out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        out.write('<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n')
        for name in NODE_FIELDS[1:]:
            out.write(
                f'  <key id="n_{name}" for="node" attr.name="{name}" attr.type="string"/>\n'
            )
        out.write(
            '  <key id="n_extra" for="node" attr.name="extra" attr.type="string"/>\n'
        )
        for name in EDGE_FIELDS[2:]:
            kind = "double" if name == "weight" else "string"
            out.write(
                f'  <key id="e_{name}" for="edge" attr.name="{name}" attr.type="{kind}"/>\n'
            )
        out.write(
            '  <key id="e_extra" for="edge" attr.name="extra" attr.type="string"/>\n'
        )
        # The header carries the workspace name, which may hold U+FFFE/U+FFFF.
        desc = escape(self._text(self._json(header)))
        out.write(
            f'  <graph id="G" edgedefault="undirected">\n    <desc>{desc}</desc>\n'
        )

    def _text(self, value: str) -> str:
        safe, n = _xml_safe(value)
        self.replaced += n
        return safe

    @staticmethod
    def _id(value: Any) -> str:
        """A node id as an XML attribute, refusing one XML cannot carry.

        Replacing the character, as text fields do, could give two distinct
        nodes one id (``a\\x07`` and ``a\\ufffd``) and silently merge them.
        """
        text = str(value)
        if _xml_safe(text)[1]:
            raise ExportError(
                f"node id {text!r} contains a character XML 1.0 cannot carry, "
                "so graphml cannot keep it distinct; use --format jsonl or csv"
            )
        return quoteattr(text)

    def _data(self, prefix: str, fixed: dict, extra: dict, names) -> str:
        parts = []
        for name in names:
            if name not in fixed or fixed[name] is None:
                continue
            value = fixed[name]
            if name == "weight":
                # A bool is an int to float(), and xs:double has no spelling
                # for Python's nan / inf: neither belongs in a double key.
                try:
                    numeric = None if isinstance(value, bool) else float(value)
                except (TypeError, ValueError, OverflowError):
                    numeric = None
                if numeric is None or not math.isfinite(numeric):
                    extra = {**extra, "weight": value}
                    continue
                value = repr(numeric)
            # XML readers normalize literal CR and CRLF to LF. A character
            # reference preserves the stored CR without changing literal text.
            text = escape(self._text(self._cell(value)), {"\r": "&#13;"})
            parts.append(f'<data key="{prefix}_{name}">{text}</data>')
        if extra:
            blob = self._json(extra)
            parts.append(
                f'<data key="{prefix}_extra">{escape(self._text(blob))}</data>'
            )
        return "".join(parts)

    def nodes(self, rows: list[tuple[str, dict]]) -> None:
        for label, props in rows:
            fixed, extra = split_node(label, props)
            data = self._data("n", fixed, extra, NODE_FIELDS[1:])
            node_id = self._id(label)
            self._out.write(f"    <node id={node_id}>{data}</node>\n")

    def edges(self, rows: list[dict]) -> None:
        for edge in rows:
            fixed, extra = split_edge(edge)
            data = self._data("e", fixed, extra, EDGE_FIELDS[2:])
            src = self._id(fixed["source"])
            tgt = self._id(fixed["target"])
            self._out.write(f"    <edge source={src} target={tgt}>{data}</edge>\n")

    def close(self) -> None:
        self._out.write("  </graph>\n</graphml>\n")


WRITERS = {"jsonl": JsonlWriter, "csv": CsvWriter, "graphml": GraphmlWriter}


# --------------------------------------------------------------------------
# The export itself, driven only through the storage object it is handed.
# --------------------------------------------------------------------------


async def _check_capability(batches: AsyncIterator[Any]) -> Any:
    """First batch of an iterator, turning a missing capability into a refusal."""
    from lightrag.exceptions import StorageCapabilityError

    try:
        return await anext(batches)
    except StopAsyncIteration:
        return None
    except StorageCapabilityError as exc:
        raise ExportError(
            f"{exc}; this tool needs iter_labels() and iter_edges() and does not "
            "fall back to loading the whole graph"
        ) from exc


async def _drain(batches: AsyncIterator[Any]):
    first = await _check_capability(batches)
    if first is None:
        return
    yield first
    async for batch in batches:
        yield batch


def _output_paths(output_dir: str, fmt: str) -> list[str]:
    return [os.path.join(output_dir, name) for name in OUTPUT_FILES[fmt]]


def _claim_output_dir(output_dir: str) -> TextIO:
    """Hold an OS lock on ``output_dir`` for this run, or refuse.

    The lock is the kernel's (``flock`` / ``msvcrt.locking``, the primitive of
    ``lightrag.kg.working_dir_lock``), so it dies with the process and never
    needs cleaning up; the empty lock file stays in the directory.
    """
    from lightrag.kg.working_dir_lock import _try_lock
    from lightrag.utils import logger

    handle = open(os.path.join(output_dir, LOCK_FILENAME), "a+")
    try:
        locked = _try_lock(handle)
    except OSError as exc:
        logger.warning(
            f"cannot lock {output_dir} ({exc}); do not run another export "
            "into this directory at the same time"
        )
        return handle
    except BaseException:
        handle.close()
        raise
    if not locked:
        handle.close()
        raise ExportError(
            f"another export is writing to {output_dir}; wait for it to "
            "finish or choose another --output"
        )
    return handle


async def export_graph(
    storage: Any,
    output_dir: str,
    *,
    fmt: str = "jsonl",
    batch_size: int = DEFAULT_BATCH_SIZE,
    overwrite: bool = False,
    graph_storage_name: str | None = None,
) -> ExportReport:
    """Export ``storage`` to ``output_dir`` and return what was written.

    Raises :class:`ExportError` for a refusal (unsupported backend, existing
    output without ``overwrite``, another export holding ``output_dir``); on
    any failure the ``.partial`` files are removed and no final file is
    created or replaced.

    One export writes to a directory at a time: the lock is held from the
    existing-output check to publication, so two runs can never interleave
    the renames of a csv pair or both pass the check.
    """
    if fmt not in WRITERS:
        raise ExportError(f"unknown format {fmt!r}; choose one of {', '.join(FORMATS)}")
    if batch_size < 1:
        raise ExportError("batch size must be >= 1")
    os.makedirs(output_dir, exist_ok=True)
    lock = _claim_output_dir(output_dir)
    try:
        return await _export_claimed(
            storage, output_dir, fmt, batch_size, overwrite, graph_storage_name
        )
    finally:
        lock.close()  # closing the descriptor releases the lock


async def _export_claimed(
    storage: Any,
    output_dir: str,
    fmt: str,
    batch_size: int,
    overwrite: bool,
    graph_storage_name: str | None,
) -> ExportReport:
    finals = _output_paths(output_dir, fmt)
    existing = [p for p in finals if os.path.exists(p)]
    if existing and not overwrite:
        raise ExportError(
            f"output already exists: {', '.join(existing)}; pass --overwrite to replace it"
        )

    report = ExportReport(
        graph_storage=graph_storage_name or type(storage).__name__,
        workspace=getattr(storage, "workspace", "") or "",
        format=fmt,
    )
    header = {
        "type": "header",
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "graph_storage": report.graph_storage,
        "workspace": report.workspace,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # A name private to this run, created exclusively: even where the
    # directory lock is unavailable, two runs must never write one staging
    # file, or the slower run keeps writing into the file the faster one
    # already published.
    token = f"{os.getpid()}.{secrets.token_hex(4)}"
    partials = [f"{p}.{token}.partial" for p in finals]
    streams: list[TextIO] = []
    # A full disk can make multiple closes fail. Still close every stream,
    # remove this run's staging files and release the spool.
    with (
        tempfile.TemporaryDirectory(prefix="lightrag-export-") as tmp,
        closing(sqlite3.connect(os.path.join(tmp, "labels.sqlite"))) as db,
        ExitStack() as cleanup,
        ExitStack() as files,
    ):
        spool = LabelSpool(db)
        # Phase 1: drain labels, closing the backend cursor before node reads.
        async for labels in _drain(storage.iter_labels(batch_size)):
            report.duplicate_labels += spool.add(labels)

        newline = "" if fmt == "csv" else None
        for p in partials:
            stream = files.enter_context(
                open(p, "x", encoding="utf-8", newline=newline)
            )
            cleanup.callback(Path(p).unlink, missing_ok=True)
            streams.append(stream)
        writer = WRITERS[fmt](streams, header)

        # Phase 2: node details, one get_nodes_batch per spooled batch.
        for labels in spool.batches(batch_size):
            got = await storage.get_nodes_batch(labels)
            rows = [(label, got[label]) for label in labels if label in got]
            for label in labels:
                if label not in got:
                    report.vanished_node_count += 1
                    if len(report.vanished_nodes) < MAX_REPORTED_EXAMPLES:
                        report.vanished_nodes.append(label)
            writer.nodes(rows)
            spool.mark_exported(label for label, _ in rows)
            report.nodes += len(rows)

        # Phase 3: edges, complete rows, checked against the exported nodes.
        async for edges in _drain(storage.iter_edges(batch_size)):
            writer.edges(edges)
            report.edges += len(edges)
            report.duplicate_edge_pairs += spool.add_pairs(edges)
            endpoints = {e["source"] for e in edges} | {e["target"] for e in edges}
            missing = endpoints - spool.exported_subset(endpoints)
            if missing:
                for edge in edges:
                    if edge["source"] in missing or edge["target"] in missing:
                        report.dangling_edge_count += 1
                        if len(report.dangling_edges) < MAX_REPORTED_EXAMPLES:
                            report.dangling_edges.append(
                                (edge["source"], edge["target"])
                            )

        writer.close()
        report.replaced_xml_chars = writer.replaced
        report.non_finite_floats = writer.non_finite
        files.close()
        # Each file is replaced on its own; there is no atomic rename of a
        # pair. If a later rename of a csv export fails, nodes.csv is new and
        # edges.csv still the previous run's -- an accepted residue, healed by
        # re-running with --overwrite, and never silent: the error propagates
        # and the CLI exits non-zero. See README_EXPORT_GRAPH.md, Output files.
        for partial, final in zip(partials, finals):
            os.replace(partial, final)
        report.files = finals
        return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


async def _build_graph_storage(backend_name: str, workspace: str) -> Any:
    """Instantiate and initialize the configured graph storage.

    Imports stay inside the function so importing this module never pulls in
    a database driver.
    """
    from lightrag.constants import DEFAULT_WORKING_DIR
    from lightrag.kg import verify_storage_implementation
    from lightrag.kg.factory import get_storage_class
    from lightrag.namespace import NameSpace
    from lightrag.utils import EmbeddingFunc

    verify_storage_implementation("GRAPH_STORAGE", backend_name)

    async def _never_embed(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("graph export never embeds")

    cls = get_storage_class(backend_name)
    storage = cls(
        namespace=NameSpace.GRAPH_STORE_CHUNK_ENTITY_RELATION,
        workspace=workspace,
        global_config={
            "working_dir": os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR),
            "graph_storage": backend_name,
            "workspace": workspace,
        },
        embedding_func=EmbeddingFunc(embedding_dim=1, func=_never_embed),
    )
    try:
        await storage.initialize()
    except BaseException:
        try:
            await storage.finalize()
        except Exception:
            pass
        raise
    return storage


def _workspace_argument(value: str) -> str:
    from lightrag.utils import validate_workspace

    try:
        return validate_workspace(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


async def _async_main(args: argparse.Namespace) -> int:
    from lightrag.kg.shared_storage import initialize_share_data
    from lightrag.tools.migrate_graph_storage import (
        PRECONDITION_HOOKS,
        MigrationPreconditionError,
        _same_workspace,
    )
    from lightrag.utils import normalize_server_workspace

    backend = args.graph_storage or os.getenv(
        "LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"
    )
    workspace = (
        args.workspace
        if args.workspace is not None
        else normalize_server_workspace(os.getenv("WORKSPACE", "")) or ""
    )
    # An explicit --workspace names the exact workspace; the backend's
    # environment/config.ini override must not silently move it. Omitted means
    # the server's WORKSPACE path, where the override is how it runs.
    explicit_workspace = None
    if args.workspace is not None:
        explicit_workspace = args.workspace or _GRAPH_DEFAULT_WORKSPACES.get(
            backend, ""
        )
    # Refuse before connecting: an existing output would fail the run anyway.
    existing = [p for p in _output_paths(args.output, args.format) if os.path.exists(p)]
    if existing and not args.overwrite:
        print(
            json.dumps(
                {
                    "error": f"output already exists: {', '.join(existing)}; "
                    "pass --overwrite to replace it"
                }
            )
        )
        return 2

    if explicit_workspace:
        precheck = PRECONDITION_HOOKS.get(backend)
        if precheck is not None:
            try:
                precheck(explicit_workspace)
            except MigrationPreconditionError as exc:
                print_json({"error": str(exc)})
                return 2

    initialize_share_data(workers=1)
    try:
        storage = await _build_graph_storage(backend, workspace)
    except Exception as exc:
        print(json.dumps({"error": f"graph storage initialization failed: {exc}"}))
        return 1
    try:
        if explicit_workspace is not None and not _same_workspace(
            backend, getattr(storage, "workspace", None), explicit_workspace
        ):
            print_json(
                {
                    "error": f"requested workspace {args.workspace!r} but the "
                    f"graph storage resolved to {getattr(storage, 'workspace', None)!r} "
                    f"(expected {explicit_workspace!r}; an environment or "
                    "config.ini workspace override outranks --workspace); "
                    "refusing to export a workspace that was not named"
                }
            )
            return 2
        report = await export_graph(
            storage,
            args.output,
            fmt=args.format,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
            graph_storage_name=backend,
        )
    except ExportError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    finally:
        await storage.finalize()
    print_json(report.as_dict(), indent=2)
    if not report.consistent:
        print(
            "warning: the graph changed during the export (see vanished_nodes / "
            "dangling_edges); stop writers and re-run for a consistent copy",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(
        description=(
            "Export a workspace's knowledge graph (graph storage only) to "
            "jsonl, csv or graphml, streaming batch by batch."
        )
    )
    parser.add_argument(
        "--format",
        choices=FORMATS,
        default="jsonl",
        help="Output format (default: jsonl)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        type=_workspace_argument,
        help="Exact workspace name; use an empty string for the default workspace. "
        "If omitted, WORKSPACE is normalized as by the server.",
    )
    parser.add_argument(
        "--graph-storage",
        default=None,
        help="Graph storage class (default: LIGHTRAG_GRAPH_STORAGE, else NetworkXStorage)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Labels / edges per storage call (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output files"
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    load_dotenv(dotenv_path=".env", override=False)
    exit_code = asyncio.run(_async_main(args))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
