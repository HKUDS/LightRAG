#!/usr/bin/env python3
"""Import a ``graph.jsonl`` written by ``lightrag-export-graph`` into a graph storage.

The inverse of ``lightrag.tools.export_graph``: it reads the ``lightrag-graph``
jsonl format (version 1) and writes nodes and edges through the batch upsert
API every graph backend implements. Like the exporter it touches graph storage
only; rebuild the entity and relation vectors afterwards with
``lightrag-rebuild-vdb``.

Rules a caller must know:

- The whole file is validated before the first write: the header, the record
  order (header, nodes, edges), duplicate node ids, a second edge for the
  same undirected pair, self-loops, and every property against
  ``validate_graph_attributes``. Any error refuses the import
  and names the line; nothing is written.
- A node's ``entity_id`` property is set to its id. A stored ``entity_id``
  that differs is rewritten and counted: Neo4j and Memgraph identify a node
  by that property, so keeping it would rename the node and drop its edges.
- An edge weight below the relation's distinct-source count is raised to it
  and counted (the relation weight contract).
- An edge whose endpoint is not a node in the file is refused, because most
  backends would create a bare endpoint node without properties.
  ``skip_dangling_edges`` drops such edges instead and counts them.
- The target graph must be empty. This is not a merge tool: every object is
  written exactly once, which is what makes the per-record checks above
  sufficient on every backend. ``resume`` accepts a target whose nodes and
  edges are all in the file, to finish a run of the same file that failed
  part-way.
- Node ids are spooled to a private temporary SQLite file, and writes go out in
  ``batch_size`` batches, so memory does not grow with the graph.
- The write is committed through ``_commit_graph_or_raise``, so a NetworkX
  commit that is declined fails instead of being reported as an import.
- Upserts are idempotent: a run that fails part-way is healed by re-running
  the same file with ``resume``.

See ``docs/GraphImport.md`` for usage and examples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass, field
from typing import Any, Iterator

from lightrag.tools._json_stdout import print_json
from lightrag.tools.export_graph import (
    DEFAULT_BATCH_SIZE,
    FORMAT_NAME,
    FORMAT_VERSION,
    MAX_REPORTED_EXAMPLES,
    _build_graph_storage,
    _workspace_argument,
)
from lightrag.tools.migrate_graph_storage import (
    PRECONDITION_HOOKS,
    MigrationPreconditionError,
    _DEFAULT_WORKSPACE,
    _check_resolved_workspace,
)


class ImportRefused(RuntimeError):
    """A refusal the operator can act on; nothing was written."""


@dataclass
class ImportReport:
    graph_storage: str
    workspace: str
    input: str
    source: dict[str, Any] = field(default_factory=dict)
    resume: bool = False
    dry_run: bool = False
    nodes_in_file: int = 0
    edges_in_file: int = 0
    nodes_written: int = 0
    edges_written: int = 0
    dangling_edge_count: int = 0
    dangling_edges: list[tuple[str, str]] = field(default_factory=list)
    entity_id_rewritten_count: int = 0
    entity_id_rewritten: list[tuple[str, str]] = field(default_factory=list)
    weight_floor_repaired_count: int = 0
    weight_floor_repaired: list[tuple[str, str, float]] = field(default_factory=list)
    target_was_empty: bool = True

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "graph_storage": self.graph_storage,
            "workspace": self.workspace,
            "input": self.input,
            "source": self.source,
            "resume": self.resume,
            "dry_run": self.dry_run,
            "target_was_empty": self.target_was_empty,
            "nodes_in_file": self.nodes_in_file,
            "edges_in_file": self.edges_in_file,
            "nodes_written": self.nodes_written,
            "edges_written": self.edges_written,
        }
        if self.entity_id_rewritten_count:
            out["entity_id_rewritten"] = self.entity_id_rewritten_count
            out["entity_id_rewritten_examples"] = [
                list(e) for e in self.entity_id_rewritten
            ]
        if self.weight_floor_repaired_count:
            out["weight_floor_repaired"] = self.weight_floor_repaired_count
            out["weight_floor_repaired_examples"] = [
                list(e) for e in self.weight_floor_repaired
            ]
        if self.dangling_edge_count:
            out["dangling_edges_skipped"] = self.dangling_edge_count
            out["dangling_edge_examples"] = [list(e) for e in self.dangling_edges]
        if not self.dry_run:
            # The rebuild tool reads its graph backend from the environment
            # only, so the hint pins the one this import wrote to.
            out["next_step"] = (
                "run LIGHTRAG_GRAPH_STORAGE="
                f"{shlex.quote(self.graph_storage)} lightrag-rebuild-vdb "
                f"--workspace {shlex.quote(self.workspace)} to rebuild the "
                "entity and relation vectors"
            )
        return out


# --------------------------------------------------------------------------
# Node-id spool: membership for the dangling-edge check without a Python set.
# --------------------------------------------------------------------------


class _IdSpool:
    """Private on-disk set of node ids and undirected edge pairs."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        self._db.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY) WITHOUT ROWID")
        self._db.execute(
            "CREATE TABLE pairs (a TEXT NOT NULL, b TEXT NOT NULL, PRIMARY KEY (a, b))"
            " WITHOUT ROWID"
        )

    def add_node(self, node_id: str) -> bool:
        """Record ``node_id``; ``False`` if it was already recorded."""
        before = self._db.total_changes
        self._db.execute("INSERT OR IGNORE INTO nodes (id) VALUES (?)", (node_id,))
        return self._db.total_changes > before

    def has_node(self, node_id: str) -> bool:
        row = self._db.execute("SELECT 1 FROM nodes WHERE id = ?", (node_id,))
        return row.fetchone() is not None

    def add_pair(self, source: str, target: str) -> bool:
        """Record the undirected pair; ``False`` if it was already recorded."""
        before = self._db.total_changes
        self._db.execute(
            "INSERT OR IGNORE INTO pairs (a, b) VALUES (?, ?)",
            (min(source, target), max(source, target)),
        )
        return self._db.total_changes > before

    def has_pair(self, source: str, target: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM pairs WHERE a = ? AND b = ?",
            (min(source, target), max(source, target)),
        )
        return row.fetchone() is not None


# --------------------------------------------------------------------------
# Reading and validating the file.
# --------------------------------------------------------------------------


def _records(path: str) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line_number, record)`` for every non-blank line."""
    # Read as lightrag-diff-graph reads it: decoded line by line, so a byte
    # that is not UTF-8 is refused with its line number like any other
    # malformed input instead of ending the run with a traceback.
    with open(path, "rb") as stream:
        for number, data in enumerate(stream, start=1):
            try:
                line = data.decode("utf-8")
            except UnicodeDecodeError:
                raise ImportRefused(f"line {number}: not UTF-8 text") from None
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                # The record must also write back as strict UTF-8 JSON: this
                # refuses bare NaN / Infinity and a lone surrogate escape
                # (\ud800), which the SQLite spool cannot store.
                json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
            except json.JSONDecodeError as exc:
                raise ImportRefused(f"line {number}: not valid JSON ({exc.msg})")
            except (ValueError, RecursionError) as exc:
                # The line holds a value this tool cannot carry: ValueError
                # covers an integer past Python's digit limit, a bare NaN /
                # Infinity and UnicodeEncodeError; RecursionError is nesting
                # deeper than the interpreter's limit.
                raise ImportRefused(
                    f"line {number}: unsupported JSON value ({exc})"
                ) from None
            if not isinstance(record, dict):
                raise ImportRefused(f"line {number}: expected a JSON object")
            yield number, record


def _check_header(number: int, record: dict[str, Any]) -> dict[str, Any]:
    if record.get("type") != "header":
        raise ImportRefused(
            f"line {number}: the first record must be the export header; "
            "is this a graph.jsonl written by lightrag-export-graph?"
        )
    if record.get("format") != FORMAT_NAME:
        raise ImportRefused(
            f"line {number}: format {record.get('format')!r} is not {FORMAT_NAME!r}"
        )
    if record.get("version") != FORMAT_VERSION:
        raise ImportRefused(
            f"line {number}: format version {record.get('version')!r} is not "
            f"supported (this tool reads version {FORMAT_VERSION})"
        )
    return {
        key: record[key]
        for key in ("graph_storage", "workspace", "exported_at")
        if key in record
    }


def _string_field(number: int, record: dict[str, Any], name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ImportRefused(f"line {number}: {name!r} must be a non-empty string")
    return value


# Fields a backend adds to its own records on write, which an export of that
# backend carries. Every backend derives them again, and some refuse them as
# properties (a list value, MongoDB's immutable ``_id``), so the import drops
# them. This is the complete set as of the backends in ``lightrag/kg``: the
# other backends return only what was stored.
#   MongoDB / OpenSearch nodes and edges: ``_id``, ``source_ids``
#   MongoDB / OpenSearch edges: ``source_node_id``, ``target_node_id``
#   MongoDB edges: ``edge_lo``, ``edge_hi``;  OpenSearch edges: ``endpoints``
BACKEND_NODE_KEYS = ("_id", "source_ids")
BACKEND_EDGE_KEYS = (
    *BACKEND_NODE_KEYS,
    "source_node_id",
    "target_node_id",
    "edge_lo",
    "edge_hi",
    "endpoints",
)


def _properties(number: int, record: dict[str, Any], managed: tuple[str, ...]) -> dict:
    """The record's properties without backend-managed fields (not validated)."""
    props = record.get("properties", {})
    if not isinstance(props, dict):
        raise ImportRefused(f"line {number}: 'properties' must be a JSON object")
    return {key: value for key, value in props.items() if key not in managed}


def _validated(number: int, props: dict, context: str, *, relation: bool) -> dict:
    """Check the properties exactly as they will be written.

    Besides the portable value rules, the reserved fields must have the type
    the manual graph APIs require (text fields strings, ``weight`` a number):
    backends parse them on write (MongoDB and OpenSearch split ``source_id``),
    so a wrong type would fail mid-import instead of here. A numeric field is
    stored as the float those APIs store (a ``"2.5"`` weight becomes ``2.5``:
    ingestion sums stored weights); every other value is kept as it is.
    """
    from lightrag.utils import validate_graph_attributes
    from lightrag.utils_graph import (
        _ENTITY_DATA_FIELDS,
        _NUMBER_FIELD,
        _RELATION_DATA_FIELDS,
        _sanitize_graph_fields,
    )

    fields = _RELATION_DATA_FIELDS if relation else _ENTITY_DATA_FIELDS

    try:
        validate_graph_attributes(props, context=context)
    except ValueError as exc:
        raise ImportRefused(f"line {number}: {exc}") from None
    try:
        sanitized = _sanitize_graph_fields(
            props,
            allowed_fields=fields,
            object_type="relation" if relation else "entity",
            reject_unknown=False,
        )
    except ValueError as exc:
        raise ImportRefused(f"line {number}: {context}: {exc}") from None
    props.update(
        (key, value) for key, value in sanitized.items() if fields[key] == _NUMBER_FIELD
    )
    return props


def _node(number: int, record: dict[str, Any]) -> tuple[str, dict, Any]:
    """``(node_id, properties, stored entity_id or None)``.

    The returned properties always carry ``entity_id == node_id``: Neo4j and
    Memgraph merge a node on that property and then ``SET n += props``, so a
    different value would rename the node and leave its edges unmatched.
    """
    node_id = _string_field(number, record, "id")
    props = _properties(number, record, BACKEND_NODE_KEYS)
    stored = props.get("entity_id")
    props["entity_id"] = node_id
    return (
        node_id,
        _validated(number, props, f"node {node_id!r}", relation=False),
        stored,
    )


def _edge(number: int, record: dict[str, Any]) -> tuple[str, str, dict, Any]:
    """``(source, target, properties, weight before a floor repair or None)``.

    A stored weight below the relation's evidence count (its distinct real
    source ids) is raised to it, the repair every other writer of a stored
    relation applies (``apply_relation_weight_floor``): retrieval ranks by the
    stored weight, and an export of legacy rows must stay importable.
    """
    from lightrag.utils_graph import apply_relation_weight_floor

    source = _string_field(number, record, "source")
    target = _string_field(number, record, "target")
    if source == target:
        raise ImportRefused(
            f"line {number}: self-loop edge on {source!r}; a graph must not contain one"
        )
    props = _validated(
        number,
        _properties(number, record, BACKEND_EDGE_KEYS),
        f"edge {source!r} -> {target!r}",
        relation=True,
    )
    repaired_from = None
    if "weight" in props:
        floored = apply_relation_weight_floor(
            props["weight"], props.get("source_id", "")
        )
        if floored != props["weight"]:
            repaired_from, props["weight"] = props["weight"], floored
    return source, target, props, repaired_from


def _scan(
    path: str, spool: _IdSpool, report: ImportReport, skip_dangling_edges: bool
) -> None:
    """Validate the whole file, filling ``spool`` and the file counts."""
    records = _records(path)
    first = next(records, None)
    if first is None:
        raise ImportRefused("the input file is empty")
    report.source = _check_header(*first)
    seen_edge = False
    for number, record in records:
        kind = record.get("type")
        if kind == "node":
            if seen_edge:
                raise ImportRefused(
                    f"line {number}: a node after the first edge; the export "
                    "writes every node before any edge"
                )
            node_id, _, stored = _node(number, record)
            if not spool.add_node(node_id):
                raise ImportRefused(f"line {number}: duplicate node id {node_id!r}")
            report.nodes_in_file += 1
            if stored is not None and stored != node_id:
                report.entity_id_rewritten_count += 1
                if len(report.entity_id_rewritten) < MAX_REPORTED_EXAMPLES:
                    report.entity_id_rewritten.append((node_id, str(stored)))
        elif kind == "edge":
            seen_edge = True
            source, target, _, repaired_from = _edge(number, record)
            report.edges_in_file += 1
            missing = [n for n in (source, target) if not spool.has_node(n)]
            if missing:
                if not skip_dangling_edges:
                    raise ImportRefused(
                        f"line {number}: edge {source!r} -> {target!r} names "
                        f"{missing[0]!r}, which is not a node in the file; pass "
                        "--skip-dangling-edges to drop such edges"
                    )
                report.dangling_edge_count += 1
                if len(report.dangling_edges) < MAX_REPORTED_EXAMPLES:
                    report.dangling_edges.append((source, target))
                continue
            if repaired_from is not None:
                report.weight_floor_repaired_count += 1
                if len(report.weight_floor_repaired) < MAX_REPORTED_EXAMPLES:
                    report.weight_floor_repaired.append((source, target, repaired_from))
            if not spool.add_pair(source, target):
                raise ImportRefused(
                    f"line {number}: a second edge for the pair {source!r} / "
                    f"{target!r}; a graph is undirected and holds one edge per "
                    "pair, so merge the two records into one"
                )
        elif kind == "header":
            raise ImportRefused(f"line {number}: a second header")
        else:
            raise ImportRefused(f"line {number}: unknown record type {kind!r}")


def _batched(
    path: str, kind: str, batch_size: int, spool: _IdSpool
) -> Iterator[list[Any]]:
    """Re-read the validated file, yielding batches of one record kind."""
    batch: list[Any] = []
    for number, record in _records(path):
        if record.get("type") != kind:
            continue
        if kind == "node":
            node_id, props, _ = _node(number, record)
            batch.append((node_id, props))
        else:
            source, target, props, _ = _edge(number, record)
            if not (spool.has_node(source) and spool.has_node(target)):
                continue  # dangling, counted by _scan
            batch.append((source, target, props))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


# --------------------------------------------------------------------------
# Import.
# --------------------------------------------------------------------------


async def _foreign_target_object(
    storage: Any, spool: _IdSpool, batch_size: int, *, whole_target: bool
) -> tuple[bool, str | None]:
    """``(target is empty, first target object that is not in the file)``.

    Nodes and edges both count: a backend whose drop failed between its two
    collections can hold edges and no node. Without ``whole_target`` the scan
    stops at the first object, which already answers "is it empty".
    """
    from lightrag.exceptions import StorageCapabilityError

    empty = True
    labels = storage.iter_labels(batch_size)
    edges = storage.iter_edges(batch_size)
    try:
        async for batch in labels:
            for label in batch:
                empty = False
                if not spool.has_node(label):
                    return False, f"node {label!r}"
                if not whole_target:
                    return False, None
        async for batch in edges:
            for edge in batch:
                empty = False
                source, target = str(edge["source"]), str(edge["target"])
                if not spool.has_pair(source, target):
                    return False, f"edge {source!r} -> {target!r}"
                if not whole_target:
                    return False, None
    except StorageCapabilityError as exc:
        raise ImportRefused(
            f"{exc}; this tool needs iter_labels() and iter_edges() to check the target"
        ) from exc
    finally:
        await labels.aclose()
        await edges.aclose()
    return empty, None


async def import_graph(
    storage: Any,
    path: str,
    *,
    resume: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dry_run: bool = False,
    skip_dangling_edges: bool = False,
    graph_storage_name: str | None = None,
    workspace_name: str | None = None,
) -> ImportReport:
    """Import the ``graph.jsonl`` at ``path`` into ``storage``.

    Raises :class:`ImportRefused` before any write when the file does not
    validate or the target graph is not empty. With ``dry_run`` the same
    checks run and nothing is written. A storage error during the write
    propagates; re-run the same file with ``resume`` to finish, which accepts
    a target whose every node and edge is in the file and refuses any other.

    Pass the logical workspace the caller selected as ``workspace_name``: the
    report and its rebuild hint name it, and ``storage.workspace`` is not it on
    every backend (Neo4j and Memgraph store the default workspace as ``base``).
    """
    from lightrag.utils_graph import _commit_graph_or_raise

    if batch_size < 1:
        raise ImportRefused("batch size must be >= 1")
    if not os.path.isfile(path):
        raise ImportRefused(f"input file not found: {path}")

    report = ImportReport(
        graph_storage=graph_storage_name or type(storage).__name__,
        workspace=(
            workspace_name
            if workspace_name is not None
            else getattr(storage, "workspace", "") or ""
        ),
        input=path,
        resume=resume,
        dry_run=dry_run,
    )
    with (
        tempfile.TemporaryDirectory(prefix="lightrag-import-") as tmp,
        closing(sqlite3.connect(os.path.join(tmp, "ids.sqlite"))) as db,
    ):
        spool = _IdSpool(db)
        _scan(path, spool, report, skip_dangling_edges)
        report.target_was_empty, foreign = await _foreign_target_object(
            storage, spool, batch_size, whole_target=resume
        )
        if not report.target_was_empty and not resume:
            raise ImportRefused(
                "the target graph is not empty; this tool restores into an empty "
                "graph and does not merge. If the target holds the partial result "
                "of an earlier failed run of this same file, pass --resume"
            )
        if foreign is not None:
            raise ImportRefused(
                f"the target graph holds {foreign}, which is not in the file; "
                "--resume only finishes an import of the same file"
            )
        if dry_run:
            return report

        for nodes in _batched(path, "node", batch_size, spool):
            await storage.upsert_nodes_batch(nodes)
            report.nodes_written += len(nodes)
        for edges in _batched(path, "edge", batch_size, spool):
            await storage.upsert_edges_batch(edges)
            report.edges_written += len(edges)

        await _commit_graph_or_raise(storage, "graph import")
        return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


async def _async_main(args: argparse.Namespace) -> int:
    from lightrag.kg.shared_storage import initialize_share_data
    from lightrag.utils import normalize_server_workspace

    backend = args.graph_storage or os.getenv(
        "LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"
    )
    workspace = (
        args.workspace
        if args.workspace is not None
        else normalize_server_workspace(os.getenv("WORKSPACE", "")) or ""
    )
    # Refuse before connecting: a missing input would fail the run anyway.
    if not os.path.isfile(args.input):
        print(json.dumps({"error": f"input file not found: {args.input}"}))
        return 2

    # A per-backend override (NEO4J_WORKSPACE, a config.ini setting, ...)
    # outranks the workspace passed to the storage. Refuse it only when
    # --workspace named another one: with WORKSPACE alone the override is how
    # the server itself runs, and the graph it moves is the one it serves.
    # Where the override can be predicted, refuse before connecting, because
    # initializing a storage already touches the workspace it lands in.
    explicit_default = args.workspace == ""
    named_workspace = (
        _DEFAULT_WORKSPACE.get(backend, "")
        if explicit_default
        else (args.workspace or "")
    )
    precheck = PRECONDITION_HOOKS.get(backend)
    if precheck is not None:
        try:
            precheck(named_workspace)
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
        # Backstop for the overrides no precheck covers, before the first write.
        _check_resolved_workspace(
            named_workspace, storage, storage, require_match=explicit_default
        )
        report = await import_graph(
            storage,
            args.input,
            resume=args.resume,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            skip_dangling_edges=args.skip_dangling_edges,
            graph_storage_name=backend,
            workspace_name=workspace,
        )
    except (ImportRefused, MigrationPreconditionError) as exc:
        print_json({"error": str(exc)})
        return 2
    finally:
        await storage.finalize()
    print_json(report.as_dict(), indent=2)
    if report.entity_id_rewritten_count:
        print(
            f"warning: {report.entity_id_rewritten_count} node(s) had an "
            "entity_id that differs from the node id and was rewritten to it "
            "(see entity_id_rewritten_examples)",
            file=sys.stderr,
        )
    if report.weight_floor_repaired_count:
        print(
            f"warning: {report.weight_floor_repaired_count} edge(s) had a weight "
            "below their distinct-source count and were raised to it "
            "(see weight_floor_repaired_examples)",
            file=sys.stderr,
        )
    if report.dangling_edge_count:
        print(
            f"warning: {report.dangling_edge_count} dangling edge(s) were not "
            "imported (see dangling_edge_examples)",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(
        description=(
            "Import a graph.jsonl written by lightrag-export-graph into a "
            "workspace's graph storage, batch by batch."
        )
    )
    parser.add_argument(
        "--input", required=True, help="Path to graph.jsonl from lightrag-export-graph"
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
        "--resume",
        action="store_true",
        help="Finish an import of the same file that failed part-way: accept a "
        "non-empty target whose every node and edge is in the file (default: "
        "refuse a non-empty target)",
    )
    parser.add_argument(
        "--skip-dangling-edges",
        action="store_true",
        help="Drop edges whose endpoint is not a node in the file instead of refusing",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Nodes / edges per storage call (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the file and check the target without writing",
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
