#!/usr/bin/env python3
"""Report the shape and health of a workspace's knowledge graph, read-only.

Reads the graph storage only, through the bounded-iteration API every
built-in graph backend implements (``iter_labels`` / ``get_nodes_batch`` /
``iter_edges``), and prints one JSON report: size, entity-type counts, the
degree distribution and top hubs, connected components, and integrity
findings (dangling edges, self-loops, missing fields).

Rules a caller must know:

- A backend without ``iter_labels`` / ``iter_edges`` is refused
  (``StorageCapabilityError``); there is no fallback to ``get_all_nodes``.
- Labels and edge pairs live in a private temporary SQLite file; Python
  memory grows by a few machine integers per node (degree, union-find parent
  and size), never by the label strings.
- Edges are undirected. Duplicate rows for one pair (``A->B`` beside
  ``B->A``) are counted once. Degrees and components use only distinct pairs
  whose two endpoints are nodes; a self-loop or dangling edge is reported in
  ``integrity`` and adds no degree.
- Nodes and edges are read in two passes with no snapshot across them. Stop
  writers for exact figures; otherwise ``vanished_nodes`` and
  ``dangling_edges`` may include changes made during the run.
- Nothing is written to the graph. The CLI prints the report on stdout and
  warnings on stderr, so stdout stays parseable.

See ``docs/GraphStats.md`` for the report fields and examples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sqlite3
import sys
import tempfile
from array import array
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterable

DEFAULT_BATCH_SIZE = 500
DEFAULT_TOP = 10
MAX_REPORTED_EXAMPLES = 20

# Fields an extracted entity or relation always carries; a row without one
# was written by a path that skipped it (a manual edit, a custom KG insert,
# a migration) and is worth a look.
NODE_CHECKED_FIELDS = ("entity_type", "description", "source_id")
EDGE_CHECKED_FIELDS = ("description", "source_id")

# Exit code of ``--fail-on-integrity`` when a dangling edge or self-loop is found.
INTEGRITY_EXIT_CODE = 3


class StatsError(RuntimeError):
    """A refusal the operator can act on; reported without a traceback."""


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


@dataclass
class _Examples:
    """A count plus the first few examples, so a report stays bounded."""

    count: int = 0
    examples: list[Any] = field(default_factory=list)

    def add(self, example: Any) -> None:
        self.count += 1
        if len(self.examples) < MAX_REPORTED_EXAMPLES:
            self.examples.append(example)

    def as_dict(self) -> dict[str, Any]:
        return {"count": self.count, "examples": self.examples}


# --------------------------------------------------------------------------
# Spool: labels with an integer id, and the distinct undirected edge pairs.
# --------------------------------------------------------------------------


class _Spool:
    """Private on-disk index of labels and pairs, deleted on ``close``.

    ``seq`` is dense from 1 (rows are never deleted and ``INSERT OR IGNORE``
    does not consume a rowid), so it indexes the in-memory integer arrays.
    """

    def __init__(self) -> None:
        self._dir = tempfile.mkdtemp(prefix="lightrag-graph-stats-")
        self._db = sqlite3.connect(os.path.join(self._dir, "stats.sqlite"))
        self._db.execute(
            "CREATE TABLE labels (seq INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL,"
            " present INTEGER NOT NULL DEFAULT 0, degree INTEGER NOT NULL DEFAULT 0)"
        )
        self._db.execute(
            "CREATE TABLE pairs (a TEXT NOT NULL, b TEXT NOT NULL, PRIMARY KEY (a, b))"
            " WITHOUT ROWID"
        )

    def add_labels(self, labels: Iterable[str]) -> int:
        """Insert labels, returning how many were duplicates."""
        labels = list(labels)
        before = self._db.total_changes
        self._db.executemany(
            "INSERT OR IGNORE INTO labels (label) VALUES (?)", ((x,) for x in labels)
        )
        return len(labels) - (self._db.total_changes - before)

    def size(self) -> int:
        (count,) = self._db.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM labels"
        ).fetchone()
        return count

    def batches(self, batch_size: int) -> Iterable[list[tuple[int, str]]]:
        last = 0
        while True:
            rows = self._db.execute(
                "SELECT seq, label FROM labels WHERE seq > ? ORDER BY seq LIMIT ?",
                (last, batch_size),
            ).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            yield rows

    def mark_present(self, seqs: Iterable[int]) -> None:
        self._db.executemany(
            "UPDATE labels SET present = 1 WHERE seq = ?", ((s,) for s in seqs)
        )

    def present_seqs(self, labels: Iterable[str]) -> dict[str, int]:
        wanted = list(set(labels))
        found: dict[str, int] = {}
        # SQLite's default host-parameter limit is 999 on old builds.
        for i in range(0, len(wanted), 900):
            chunk = wanted[i : i + 900]
            marks = ",".join("?" * len(chunk))
            found.update(
                (label, seq)
                for seq, label in self._db.execute(
                    f"SELECT seq, label FROM labels WHERE present = 1 AND label IN ({marks})",
                    chunk,
                )
            )
        return found

    def iter_present(self) -> Iterable[int]:
        for (seq,) in self._db.execute(
            "SELECT seq FROM labels WHERE present = 1 ORDER BY seq"
        ):
            yield seq

    def add_pair(self, a: str, b: str) -> bool:
        """Record an undirected pair; True when it was not seen before."""
        lo, hi = (a, b) if a <= b else (b, a)
        cur = self._db.execute(
            "INSERT OR IGNORE INTO pairs (a, b) VALUES (?, ?)", (lo, hi)
        )
        return cur.rowcount == 1

    def store_degrees(self, degree: array) -> None:
        self._db.executemany(
            "UPDATE labels SET degree = ? WHERE seq = ? AND present = 1",
            ((degree[s], s) for s in range(1, len(degree))),
        )

    def top_by_degree(self, limit: int) -> list[tuple[str, int]]:
        # BINARY collation compares UTF-8 bytes, i.e. code points, so ties
        # break exactly as Python's str ordering does.
        return self._db.execute(
            "SELECT label, degree FROM labels WHERE present = 1"
            " ORDER BY degree DESC, label ASC LIMIT ?",
            (limit,),
        ).fetchall()

    def isolated(self, limit: int) -> list[str]:
        return [
            row[0]
            for row in self._db.execute(
                "SELECT label FROM labels WHERE present = 1 AND degree = 0"
                " ORDER BY label LIMIT ?",
                (limit,),
            )
        ]

    def close(self) -> None:
        self._db.close()
        for name in os.listdir(self._dir):
            os.remove(os.path.join(self._dir, name))
        os.rmdir(self._dir)


# --------------------------------------------------------------------------
# Union-find over dense integer ids.
# --------------------------------------------------------------------------


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = array("q", range(n))
        self.size = array("q", [1]) * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def _percentile(histogram: dict[int, int], total: int, q: float) -> int:
    """Nearest-rank percentile of the values counted in ``histogram``."""
    if not total:
        return 0
    rank = max(1, math.ceil(round(q * total, 9)))  # round: 0.9 * 10 is 9.000…01
    seen = 0
    for value in sorted(histogram):
        seen += histogram[value]
        if seen >= rank:
            return value
    return max(histogram)


@dataclass
class GraphStatsReport:
    graph_storage: str
    workspace: str
    top: int = DEFAULT_TOP
    nodes: int = 0
    edge_rows: int = 0
    edges: int = 0
    duplicate_labels: int = 0
    vanished_nodes: _Examples = field(default_factory=_Examples)
    entity_types: Counter = field(default_factory=Counter)
    degree_histogram: dict[int, int] = field(default_factory=dict)
    degree_sum: int = 0
    top_hubs: list[tuple[str, int]] = field(default_factory=list)
    isolated_examples: list[str] = field(default_factory=list)
    component_sizes: Counter = field(default_factory=Counter)
    dangling_edges: _Examples = field(default_factory=_Examples)
    self_loops: _Examples = field(default_factory=_Examples)
    nodes_missing: dict[str, _Examples] = field(
        default_factory=lambda: {f: _Examples() for f in NODE_CHECKED_FIELDS}
    )
    edges_missing: dict[str, _Examples] = field(
        default_factory=lambda: {f: _Examples() for f in EDGE_CHECKED_FIELDS}
    )

    @property
    def integrity_ok(self) -> bool:
        """False when an edge points outside the node set or at itself."""
        return not (self.dangling_edges.count or self.self_loops.count)

    @property
    def consistent(self) -> bool:
        """False when a node listed by ``iter_labels`` was gone by its read."""
        return not self.vanished_nodes.count

    def _degree(self) -> dict[str, Any]:
        h, n = self.degree_histogram, self.nodes
        return {
            "min": min(h, default=0),
            "max": max(h, default=0),
            "mean": round(self.degree_sum / n, 3) if n else 0.0,
            "median": _percentile(h, n, 0.5),
            "p90": _percentile(h, n, 0.9),
            "p99": _percentile(h, n, 0.99),
            "isolated": h.get(0, 0),
            "isolated_examples": self.isolated_examples,
            "top_hubs": [{"entity": e, "degree": d} for e, d in self.top_hubs],
        }

    def _components(self) -> dict[str, Any]:
        count = sum(self.component_sizes.values())
        largest = max(self.component_sizes, default=0)
        return {
            "count": count,
            "largest": largest,
            "largest_share": round(largest / self.nodes, 4) if self.nodes else 0.0,
            "singletons": self.component_sizes.get(1, 0),
            "size_distribution": [
                {"size": size, "components": self.component_sizes[size]}
                for size in sorted(self.component_sizes, reverse=True)[: self.top]
            ],
        }

    def _entity_types(self) -> dict[str, Any]:
        top = self.entity_types.most_common()
        top.sort(key=lambda item: (-item[1], item[0]))
        shown = top[: self.top]
        return {
            "distinct": len(top),
            "top": [{"type": t, "count": c} for t, c in shown],
            "other": sum(c for _, c in top[self.top :]),
        }

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "graph_storage": self.graph_storage,
            "workspace": self.workspace,
            "nodes": self.nodes,
            "edges": self.edges,
            "edge_rows": self.edge_rows,
            "consistent": self.consistent,
            "integrity_ok": self.integrity_ok,
            "entity_types": self._entity_types(),
            "degree": self._degree(),
            "components": self._components(),
            "integrity": {
                "dangling_edges": self.dangling_edges.as_dict(),
                "self_loops": self.self_loops.as_dict(),
                "nodes_missing": {
                    k: v.as_dict() for k, v in self.nodes_missing.items()
                },
                "edges_missing": {
                    k: v.as_dict() for k, v in self.edges_missing.items()
                },
            },
        }
        if self.duplicate_labels:
            out["duplicate_labels_skipped"] = self.duplicate_labels
        if self.vanished_nodes.count:
            out["vanished_nodes"] = self.vanished_nodes.as_dict()
        return out


# --------------------------------------------------------------------------
# The scan itself, driven only through the storage object it is handed.
# --------------------------------------------------------------------------


async def _drain(batches: AsyncIterator[Any]):
    """Yield every batch, turning a missing capability into a refusal."""
    from lightrag.exceptions import StorageCapabilityError

    try:
        first = await anext(batches)
    except StopAsyncIteration:
        return
    except StorageCapabilityError as exc:
        raise StatsError(
            f"{exc}; this tool needs iter_labels() and iter_edges() and does not "
            "fall back to loading the whole graph"
        ) from exc
    yield first
    async for batch in batches:
        yield batch


async def collect_graph_stats(
    storage: Any,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    top: int = DEFAULT_TOP,
    graph_storage_name: str | None = None,
) -> GraphStatsReport:
    """Scan ``storage`` and return its report; the graph is never written.

    Raises :class:`StatsError` for a refusal (a backend without bounded
    iteration, a non-positive ``batch_size`` or ``top``).
    """
    if batch_size < 1:
        raise StatsError("batch size must be >= 1")
    if top < 1:
        raise StatsError("top must be >= 1")
    report = GraphStatsReport(
        graph_storage=graph_storage_name or type(storage).__name__,
        workspace=getattr(storage, "workspace", "") or "",
        top=top,
    )
    spool = _Spool()
    try:
        # Phase 1: drain labels, closing the backend cursor before node reads.
        async for labels in _drain(storage.iter_labels(batch_size)):
            report.duplicate_labels += spool.add_labels(labels)

        # Phase 2: node properties, one get_nodes_batch per spooled batch.
        for rows in spool.batches(batch_size):
            got = await storage.get_nodes_batch([label for _, label in rows])
            present = []
            for seq, label in rows:
                props = got.get(label)
                if props is None:
                    report.vanished_nodes.add(label)
                    continue
                present.append(seq)
                entity_type = props.get("entity_type")
                if not _blank(entity_type):
                    report.entity_types[str(entity_type)] += 1
                for name, missing in report.nodes_missing.items():
                    if _blank(props.get(name)):
                        missing.add(label)
            spool.mark_present(present)
            report.nodes += len(present)

        n = spool.size() + 1  # seq is 1-based; slot 0 is unused
        degree = array("q", [0]) * n
        components = _UnionFind(n)

        # Phase 3: edges, deduplicated as undirected pairs.
        async for edges in _drain(storage.iter_edges(batch_size)):
            report.edge_rows += len(edges)
            seqs = spool.present_seqs(
                [str(e["source"]) for e in edges] + [str(e["target"]) for e in edges]
            )
            for edge in edges:
                src, tgt = str(edge["source"]), str(edge["target"])
                if not spool.add_pair(src, tgt):
                    continue
                report.edges += 1
                for name, missing in report.edges_missing.items():
                    if _blank(edge.get(name)):
                        missing.add([src, tgt])
                if src == tgt:
                    report.self_loops.add(src)
                    continue
                a, b = seqs.get(src), seqs.get(tgt)
                if a is None or b is None:
                    report.dangling_edges.add([src, tgt])
                    continue
                degree[a] += 1
                degree[b] += 1
                components.union(a, b)

        # Phase 4: aggregate. Only seqs marked present are nodes.
        histogram: Counter = Counter()
        for seq in spool.iter_present():
            histogram[degree[seq]] += 1
            report.degree_sum += degree[seq]
            # A vanished label never joins a union, so every root reached
            # here heads a component made of present nodes only.
            if components.find(seq) == seq:
                report.component_sizes[components.size[seq]] += 1
        report.degree_histogram = dict(histogram)
        spool.store_degrees(degree)
        report.top_hubs = [(label, d) for label, d in spool.top_by_degree(top) if d]
        report.isolated_examples = spool.isolated(MAX_REPORTED_EXAMPLES)
        return report
    finally:
        spool.close()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


async def _async_main(args: argparse.Namespace) -> int:
    from lightrag.kg.shared_storage import initialize_share_data
    from lightrag.tools.export_graph import _build_graph_storage
    from lightrag.utils import normalize_server_workspace

    backend = args.graph_storage or os.getenv(
        "LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"
    )
    workspace = (
        args.workspace
        if args.workspace is not None
        else normalize_server_workspace(os.getenv("WORKSPACE", "")) or ""
    )
    initialize_share_data(workers=1)
    try:
        storage = await _build_graph_storage(backend, workspace)
    except Exception as exc:
        print(json.dumps({"error": f"graph storage initialization failed: {exc}"}))
        return 1
    try:
        report = await collect_graph_stats(
            storage,
            batch_size=args.batch_size,
            top=args.top,
            graph_storage_name=backend,
        )
    except StatsError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    finally:
        await storage.finalize()
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    if not report.consistent:
        print(
            "warning: nodes vanished during the scan (see vanished_nodes); stop "
            "writers and re-run for exact figures",
            file=sys.stderr,
        )
    if not report.integrity_ok:
        print(
            f"warning: {report.dangling_edges.count} dangling edge(s) and "
            f"{report.self_loops.count} self-loop(s) found (see integrity)",
            file=sys.stderr,
        )
        if args.fail_on_integrity:
            return INTEGRITY_EXIT_CODE
    return 0


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    from lightrag.tools.export_graph import _workspace_argument

    parser = argparse.ArgumentParser(
        description=(
            "Report the size, degree distribution, connected components and "
            "integrity of a workspace's knowledge graph (read-only, streaming)."
        )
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
        "--top",
        type=int,
        default=DEFAULT_TOP,
        help=f"Entries in each top-N list (default: {DEFAULT_TOP})",
    )
    parser.add_argument(
        "--fail-on-integrity",
        action="store_true",
        help=f"Exit {INTEGRITY_EXIT_CODE} when a dangling edge or self-loop is found",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.top < 1:
        parser.error("--top must be >= 1")
    load_dotenv(dotenv_path=".env", override=False)
    exit_code = asyncio.run(_async_main(args))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
