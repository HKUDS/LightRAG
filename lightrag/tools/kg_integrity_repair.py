#!/usr/bin/env python3
"""Offline KG integrity audit / recovery-anchor repair.

Installations that ingested documents BEFORE the write-ahead recovery anchors
landed may hold graph data that ``full_entities`` / ``full_relations`` do not
reference. Such contributions are invisible to the normal purge/retry
discovery path: deleting or reprocessing their document leaves orphan graph
objects behind.

This tool walks the whole graph via bounded iteration (deliberately
OFFLINE-only; the ingestion/retry/delete/scan hot paths never do this), maps
every node and edge back to its owning documents via its chunk provenance →
``text_chunks`` → ``full_doc_id``, and:

- reports per-document anchor gaps (graph contributions missing from
  ``full_entities`` / ``full_relations``);
- reports irrecoverable orphans (contributions whose source chunks no longer
  exist, so no document can be determined);
- reports structural anomalies (``dangling_edges`` and ``self_loops``) as
  report-only findings — never auto-repaired;
- with ``apply=True``, unions the missing entries into the per-document
  anchor rows (using the same union helper the custom-chunk commit path
  uses) so purge/retry can discover them again. Orphans are only reported —
  removing graph data is left to an operator decision.

Usage (library — works with any configured backend combination):

    rag = LightRAG(...)
    await rag.initialize_storages()
    report = await audit_kg_integrity(rag)              # report only
    report = await audit_kg_integrity(rag, apply=True)  # repair anchors

Usage (CLI — opens the backends the server's environment names:
WORKING_DIR / WORKSPACE / LIGHTRAG_KV_STORAGE / LIGHTRAG_GRAPH_STORAGE /
LIGHTRAG_DOC_STATUS_STORAGE, read from ``.env`` in the current directory):

    python -m lightrag.tools.kg_integrity_repair [--apply] [--verbose]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import tempfile
from collections import OrderedDict
from contextlib import closing
from typing import Any, Iterable

from lightrag.base import DocStatus
from lightrag.constants import DEFAULT_WORKING_DIR, GRAPH_FIELD_SEP
from lightrag.exceptions import StorageCapabilityError
from lightrag.tools.export_graph import LabelSpool, _drain
from lightrag.utils import has_chunk_tracking_row, logger, make_relation_chunk_key

_CHUNK_CACHE_MAX = 16384
_SQLITE_IN_BATCH = 900


def _split_sources(record: dict[str, Any] | None) -> list[str]:
    raw = (record or {}).get("source_id") or ""
    return [chunk_id for chunk_id in raw.split(GRAPH_FIELD_SEP) if chunk_id]


def _union_ids(tracked: list[str] | None, graph_sources: list[str]) -> list[str]:
    """Order-preserving union of a tracking row and a graph ``source_id`` list.

    Both inputs are already flat id lists — the graph half was just split on
    ``GRAPH_FIELD_SEP`` by :func:`_split_sources`, the tracking half is a
    stored list — so this does not re-run the write-path normalization
    (``merge_source_ids``), which re-splits every element with a regex and
    costs several times the whole audit on a large graph. A joined element is
    still split, so a legacy or hand-written row cannot smuggle one in, and a
    non-string element is coerced rather than dropped, as ``merge_source_ids``
    does: dropping it would narrow the provenance this audit certifies.
    """
    merged: dict[str, None] = {}
    for source in (tracked or (), graph_sources):
        for chunk_id in source:
            if chunk_id is None:
                continue
            if not isinstance(chunk_id, str):
                chunk_id = str(chunk_id)
            parts = (
                chunk_id.split(GRAPH_FIELD_SEP)
                if GRAPH_FIELD_SEP in chunk_id
                else (chunk_id,)
            )
            for part in parts:
                part = part.strip()
                if part:
                    merged[part] = None
    return list(merged)


async def _read_chunk_tracking(
    storage, keys: list[str], batch_size: int
) -> dict[str, list[str]]:
    """Read a chunk-tracking namespace for ``keys``, keyed as given.

    Returns only rows that are present and structurally usable per
    :func:`has_chunk_tracking_row`; an absent or malformed row is omitted,
    leaving the caller with the graph ``source_id`` alone for that object.
    An unconfigured namespace yields an empty mapping.
    """
    if storage is None or not keys:
        return {}

    tracked: dict[str, list[str]] = {}
    for start in range(0, len(keys), batch_size):
        batch = keys[start : start + batch_size]
        rows = await storage.get_by_ids(batch)
        if len(rows) != len(batch):
            raise RuntimeError(
                f"chunk-tracking read returned {len(rows)} rows for "
                f"{len(batch)} keys; refusing to misattribute provenance"
            )
        for key, row in zip(batch, rows):
            if has_chunk_tracking_row(row):
                tracked[key] = row["chunk_ids"]
    return tracked


class _AuditSpool:
    """Private on-disk state paired with :class:`LabelSpool` for bounded audits.

    Keeps full node/edge payloads, per-edge source lists, chunk-to-doc lookups,
    and per-document contribution sets off the Python heap so large graphs stay
    bounded in memory while preserving cross-batch edge merging and ambiguous
    relation-key detection.
    """

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db
        # Disposable temporary file; skip journal/fsync overhead.
        self._db.execute("PRAGMA journal_mode = OFF")
        self._db.execute("PRAGMA synchronous = OFF")
        self.labels = LabelSpool(db)
        self._db.execute(
            "CREATE TABLE node_sources ("
            "name TEXT NOT NULL, "
            "chunk_id TEXT NOT NULL, "
            "PRIMARY KEY (name, chunk_id)"
            ") WITHOUT ROWID"
        )
        self._db.execute(
            "CREATE TABLE chunk_docs ("
            "chunk_id TEXT PRIMARY KEY, "
            "doc_id TEXT"
            ") WITHOUT ROWID"
        )
        self._db.execute(
            "CREATE TABLE edge_pairs ("
            "a TEXT NOT NULL, "
            "b TEXT NOT NULL, "
            "rkey TEXT NOT NULL, "
            "PRIMARY KEY (a, b)"
            ") WITHOUT ROWID"
        )
        self._db.execute(
            "CREATE TABLE edge_sources ("
            "a TEXT NOT NULL, "
            "b TEXT NOT NULL, "
            "chunk_id TEXT NOT NULL, "
            "PRIMARY KEY (a, b, chunk_id)"
            ") WITHOUT ROWID"
        )
        self._db.execute(
            "CREATE TABLE doc_entities ("
            "doc_id TEXT NOT NULL, "
            "name TEXT NOT NULL, "
            "PRIMARY KEY (doc_id, name)"
            ") WITHOUT ROWID"
        )
        self._db.execute(
            "CREATE TABLE doc_relations ("
            "doc_id TEXT NOT NULL, "
            "a TEXT NOT NULL, "
            "b TEXT NOT NULL, "
            "PRIMARY KEY (doc_id, a, b)"
            ") WITHOUT ROWID"
        )

    def lookup_chunks(self, chunk_ids: list[str]) -> dict[str, str | None]:
        found: dict[str, str | None] = {}
        for i in range(0, len(chunk_ids), _SQLITE_IN_BATCH):
            chunk = chunk_ids[i : i + _SQLITE_IN_BATCH]
            marks = ",".join("?" * len(chunk))
            for cid, doc_id in self._db.execute(
                f"SELECT chunk_id, doc_id FROM chunk_docs WHERE chunk_id IN ({marks})",
                chunk,
            ):
                found[cid] = doc_id
        return found

    def record_node_sources(self, rows: list[tuple[str, str]]) -> None:
        if rows:
            self._db.executemany(
                "INSERT OR IGNORE INTO node_sources (name, chunk_id) VALUES (?, ?)",
                rows,
            )

    def node_sources_for_batch(self, names: list[str]) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for i in range(0, len(names), _SQLITE_IN_BATCH):
            chunk = names[i : i + _SQLITE_IN_BATCH]
            marks = ",".join("?" * len(chunk))
            for name, cid in self._db.execute(
                f"SELECT name, chunk_id FROM node_sources WHERE name IN ({marks})",
                chunk,
            ):
                found.setdefault(name, []).append(cid)
        return found

    def store_chunks(self, rows: Iterable[tuple[str, str | None]]) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO chunk_docs (chunk_id, doc_id) VALUES (?, ?)",
            rows,
        )

    def add_doc_entities(self, rows: Iterable[tuple[str, str]]) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO doc_entities (doc_id, name) VALUES (?, ?)",
            rows,
        )

    def add_doc_relations(self, rows: Iterable[tuple[str, str, str]]) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO doc_relations (doc_id, a, b) VALUES (?, ?, ?)",
            rows,
        )

    def record_edge_batch(
        self,
        pair_rows: list[tuple[str, str, str]],
        source_rows: list[tuple[str, str, str]],
    ) -> None:
        if pair_rows:
            self._db.executemany(
                "INSERT OR IGNORE INTO edge_pairs (a, b, rkey) VALUES (?, ?, ?)",
                pair_rows,
            )
        if source_rows:
            self._db.executemany(
                "INSERT OR IGNORE INTO edge_sources (a, b, chunk_id) VALUES (?, ?, ?)",
                source_rows,
            )

    def finalize_edge_index(self) -> tuple[int, dict[str, list[tuple[str, str]]]]:
        self._db.execute("CREATE INDEX idx_edge_pairs_rkey ON edge_pairs (rkey)")
        total = int(self._db.execute("SELECT COUNT(*) FROM edge_pairs").fetchone()[0])
        ambiguous: dict[str, list[tuple[str, str]]] = {}
        for (rkey,) in self._db.execute(
            "SELECT rkey FROM edge_pairs GROUP BY rkey HAVING COUNT(*) > 1"
        ):
            ambiguous[rkey] = [
                (a, b)
                for a, b in self._db.execute(
                    "SELECT a, b FROM edge_pairs WHERE rkey = ? ORDER BY a, b",
                    (rkey,),
                )
            ]
        return total, ambiguous

    def edge_batches(
        self, batch_size: int
    ) -> Iterable[tuple[list[tuple[str, str, str]], dict[tuple[str, str], list[str]]]]:
        last: tuple[str, str] | None = None
        while True:
            if last is None:
                rows = self._db.execute(
                    "SELECT a, b, rkey FROM edge_pairs ORDER BY a, b LIMIT ?",
                    (batch_size,),
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT a, b, rkey FROM edge_pairs "
                    "WHERE (a, b) > (?, ?) ORDER BY a, b LIMIT ?",
                    (last[0], last[1], batch_size),
                ).fetchall()
            if not rows:
                return
            first_pair = (rows[0][0], rows[0][1])
            last = (rows[-1][0], rows[-1][1])
            sources: dict[tuple[str, str], list[str]] = {}
            for a, b, cid in self._db.execute(
                "SELECT a, b, chunk_id FROM edge_sources "
                "WHERE (a, b) >= (?, ?) AND (a, b) <= (?, ?)",
                (first_pair[0], first_pair[1], last[0], last[1]),
            ):
                sources.setdefault((a, b), []).append(cid)
            yield rows, sources

    def entities_for_doc(self, doc_id: str) -> set[str]:
        return {
            name
            for (name,) in self._db.execute(
                "SELECT name FROM doc_entities WHERE doc_id = ?",
                (doc_id,),
            )
        }

    def relations_for_doc(self, doc_id: str) -> set[tuple[str, str]]:
        return {
            (a, b)
            for a, b in self._db.execute(
                "SELECT a, b FROM doc_relations WHERE doc_id = ?",
                (doc_id,),
            )
        }


async def _resolve_chunks_to_docs(
    rag,
    spool: _AuditSpool,
    cache: OrderedDict[str, str | None],
    chunk_ids: set[str],
    batch_size: int,
) -> dict[str, str | None]:
    """Resolve ``chunk_ids`` -> ``full_doc_id`` (or ``None``), querying KV once."""
    resolved: dict[str, str | None] = {}
    cache_misses: list[str] = []
    for cid in chunk_ids:
        if cid in cache:
            cache.move_to_end(cid)
            resolved[cid] = cache[cid]
        else:
            cache_misses.append(cid)

    if cache_misses:
        from_disk = spool.lookup_chunks(cache_misses)
        resolved.update(from_disk)
        kv_misses = sorted(cid for cid in cache_misses if cid not in from_disk)
        if kv_misses:
            to_store: list[tuple[str, str | None]] = []
            for start in range(0, len(kv_misses), batch_size):
                batch = kv_misses[start : start + batch_size]
                rows = await rag.text_chunks.get_by_ids(batch)
                if len(rows) != len(batch):
                    raise RuntimeError(
                        f"text_chunks read returned {len(rows)} rows for "
                        f"{len(batch)} keys; refusing to misattribute provenance"
                    )
                for cid, row in zip(batch, rows):
                    doc_id = (
                        row.get("full_doc_id")
                        if isinstance(row, dict) and row.get("full_doc_id")
                        else None
                    )
                    resolved[cid] = doc_id
                    to_store.append((cid, doc_id))
            spool.store_chunks(to_store)

        for cid in cache_misses:
            cache[cid] = resolved[cid]
            if len(cache) > _CHUNK_CACHE_MAX:
                cache.popitem(last=False)

    return resolved


async def _resolve_node_batch(
    rag,
    spool: _AuditSpool,
    cache: OrderedDict[str, str | None],
    entity_chunks_storage,
    present: list[str],
    graph_sources_by_name: dict[str, list[str]],
    batch_size: int,
    orphan_entities: list[str],
    entity_doc_ids: set[str],
) -> None:
    tracked = await _read_chunk_tracking(entity_chunks_storage, present, batch_size)
    batch_sources: dict[str, list[str]] = {}
    batch_chunk_ids: set[str] = set()
    for name in present:
        sources = _union_ids(tracked.get(name), graph_sources_by_name.get(name, []))
        batch_sources[name] = sources
        batch_chunk_ids.update(sources)

    chunk_map = (
        await _resolve_chunks_to_docs(rag, spool, cache, batch_chunk_ids, batch_size)
        if batch_chunk_ids
        else {}
    )
    doc_entity_rows: list[tuple[str, str]] = []
    for name, sources in batch_sources.items():
        docs = {doc_id for c in sources if (doc_id := chunk_map.get(c)) is not None}
        if not docs:
            orphan_entities.append(name)
            continue
        for doc_id in docs:
            entity_doc_ids.add(doc_id)
            doc_entity_rows.append((doc_id, name))
    if doc_entity_rows:
        spool.add_doc_entities(doc_entity_rows)


async def audit_kg_integrity(
    rag,
    *,
    apply: bool = False,
    batch_size: int = 200,
) -> dict[str, Any]:
    """Audit (and optionally repair) per-document recovery-anchor coverage.

    Walks the graph via bounded iteration (preferring ``iter_nodes`` so
    duplicate physical vertex rows on backends without a unique ``entity_id``
    index keep all provenance, falling back to ``iter_labels`` /
    ``get_nodes_batch`` when a backend lacks ``iter_nodes``, plus
    ``iter_edges``) backed by :class:`LabelSpool` so client-side memory does
    not grow with the graph. Backends without bounded iteration raise
    :class:`StorageCapabilityError`; there is no fallback to ``get_all_nodes``
    or ``get_all_edges``.

    Returns a report dict:

    - ``entities_total`` / ``relations_total``: graph object counts;
    - ``missing_entity_anchors`` / ``missing_relation_anchors``:
      ``{doc_id: [entity_name | [src, tgt], ...]}`` contributions absent from
      the document's anchor row (an empty list denotes an empty row that is
      missing or unusable on a side the document contributed nothing to);
    - ``orphan_entities`` / ``orphan_relations``: contributions with no
      resolvable source chunk (reported, never modified);
    - ``dangling_edges``: sorted unique ``[src, tgt]`` pairs whose endpoint was
      absent from the node pass (report only, never repaired);
    - ``self_loops``: sorted entity names carrying a ``src == tgt`` edge
      (report only, never repaired);
    - ``anchorless_docs``: documents with no anchor rows that own nothing in
      the graph;
    - ``repaired_docs``: doc ids whose anchors were updated (``apply=True``).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    graph = rag.chunk_entity_relation_graph
    entity_chunks_storage = getattr(rag, "entity_chunks", None)
    relation_chunks_storage = getattr(rag, "relation_chunks", None)

    entities_total = 0
    relations_total = 0
    orphan_entities: list[str] = []
    orphan_relations: list[list[str]] = []
    dangling_edges: set[tuple[str, str]] = set()
    self_loops: set[str] = set()
    entity_doc_ids: set[str] = set()
    relation_doc_ids: set[str] = set()
    chunk_cache: OrderedDict[str, str | None] = OrderedDict()

    with (
        tempfile.TemporaryDirectory(prefix="lightrag-kg-audit-") as tmp,
        closing(sqlite3.connect(os.path.join(tmp, "audit.sqlite"))) as db,
    ):
        spool = _AuditSpool(db)

        # Pass 1 & 2: prefer iter_nodes so duplicate physical vertex rows
        # (for example, on backends without a unique entity_id index) preserve
        # every row's source_id. Close the node cursor before reading tracking
        # or chunk KV namespaces (avoids deadlocking a single-connection pool).
        used_iter_nodes = False
        iter_nodes_fn = getattr(graph, "iter_nodes", None)
        if iter_nodes_fn is not None:
            try:
                async for nodes in _drain(
                    iter_nodes_fn(batch_size), error_cls=StorageCapabilityError
                ):
                    used_iter_nodes = True
                    batch_names: list[str] = []
                    node_source_rows: list[tuple[str, str]] = []
                    for node in nodes:
                        name = node.get("entity_id") or node.get("id")
                        if not name:
                            continue
                        batch_names.append(name)
                        for cid in _split_sources(node):
                            node_source_rows.append((name, cid))
                    if batch_names:
                        spool.labels.add(batch_names)
                        spool.labels.mark_exported(batch_names)
                        spool.record_node_sources(node_source_rows)
            except StorageCapabilityError:
                if used_iter_nodes:
                    raise
            else:
                used_iter_nodes = True

        if used_iter_nodes:
            for present in spool.labels.batches(batch_size):
                entities_total += len(present)
                graph_sources_by_name = spool.node_sources_for_batch(present)
                await _resolve_node_batch(
                    rag,
                    spool,
                    chunk_cache,
                    entity_chunks_storage,
                    present,
                    graph_sources_by_name,
                    batch_size,
                    orphan_entities,
                    entity_doc_ids,
                )
        else:
            # Fallback for custom backends implementing only iter_labels and
            # get_nodes_batch. Drain labels first so the cursor closes before
            # get_nodes_batch runs.
            async for labels in _drain(
                graph.iter_labels(batch_size), error_cls=StorageCapabilityError
            ):
                spool.labels.add(label for label in labels if label)

            for labels in spool.labels.batches(batch_size):
                got = await graph.get_nodes_batch(labels)
                present = [label for label in labels if got.get(label) is not None]
                if not present:
                    continue
                spool.labels.mark_exported(present)
                entities_total += len(present)
                graph_sources_by_name = {
                    name: _split_sources(got[name]) for name in present
                }
                await _resolve_node_batch(
                    rag,
                    spool,
                    chunk_cache,
                    entity_chunks_storage,
                    present,
                    graph_sources_by_name,
                    batch_size,
                    orphan_entities,
                    entity_doc_ids,
                )

        # Pass 3: stream edges, check endpoints against the fetched nodes for
        # dangling edges and self-loops (report only), and spool canonical
        # pairs + source_id chunks so reciprocal/duplicate edge rows across
        # batches still merge their provenance.
        async for edges in _drain(
            graph.iter_edges(batch_size), error_cls=StorageCapabilityError
        ):
            valid_edges: list[tuple[str, str, dict[str, Any]]] = []
            endpoints: set[str] = set()
            for edge in edges:
                src, tgt = edge.get("source"), edge.get("target")
                if not src or not tgt:
                    continue
                valid_edges.append((src, tgt, edge))
                endpoints.add(src)
                endpoints.add(tgt)
            if not valid_edges:
                continue

            present_endpoints = spool.labels.exported_subset(endpoints)
            pair_rows: list[tuple[str, str, str]] = []
            source_rows: list[tuple[str, str, str]] = []
            for src, tgt, edge in valid_edges:
                pair = (src, tgt) if src <= tgt else (tgt, src)
                if src == tgt:
                    self_loops.add(src)
                if src not in present_endpoints or tgt not in present_endpoints:
                    dangling_edges.add(pair)
                pair_rows.append((pair[0], pair[1], make_relation_chunk_key(*pair)))
                for cid in _split_sources(edge):
                    source_rows.append((pair[0], pair[1], cid))
            spool.record_edge_batch(pair_rows, source_rows)

        # Identify relation tracking keys shared by multiple pairs before
        # reading tracking rows (an entity name may contain GRAPH_FIELD_SEP).
        relations_total, ambiguous_pairs_by_key = spool.finalize_edge_index()
        ambiguous_keys = set(ambiguous_pairs_by_key)
        if ambiguous_keys:
            logger.warning(
                f"[kg-integrity] {len(ambiguous_keys)} relation tracking key(s) are "
                f"shared by several entity pairs (an entity name contains the field "
                f"separator); those relations are resolved from their graph "
                f"source_id only: "
                f"{sorted(pair for pairs in ambiguous_pairs_by_key.values() for pair in pairs)}"
            )

        # Resolve edge provenance in bounded batches from the spooled pairs.
        for batch_pairs, batch_graph_sources in spool.edge_batches(batch_size):
            lookup_keys = sorted(
                {rkey for _, _, rkey in batch_pairs if rkey not in ambiguous_keys}
            )
            tracked = await _read_chunk_tracking(
                relation_chunks_storage, lookup_keys, batch_size
            )
            batch_sources_rel: dict[tuple[str, str], list[str]] = {}
            batch_chunk_ids_rel: set[str] = set()
            for a, b, rkey in batch_pairs:
                pair = (a, b)
                tracked_row = None if rkey in ambiguous_keys else tracked.get(rkey)
                sources = _union_ids(tracked_row, batch_graph_sources.get(pair, []))
                batch_sources_rel[pair] = sources
                batch_chunk_ids_rel.update(sources)

            chunk_map = (
                await _resolve_chunks_to_docs(
                    rag, spool, chunk_cache, batch_chunk_ids_rel, batch_size
                )
                if batch_chunk_ids_rel
                else {}
            )
            doc_relation_rows: list[tuple[str, str, str]] = []
            for pair, sources in batch_sources_rel.items():
                docs = {
                    doc_id for c in sources if (doc_id := chunk_map.get(c)) is not None
                }
                if not docs:
                    orphan_relations.append([pair[0], pair[1]])
                    continue
                for doc_id in docs:
                    relation_doc_ids.add(doc_id)
                    doc_relation_rows.append((doc_id, pair[0], pair[1]))
            if doc_relation_rows:
                spool.add_doc_relations(doc_relation_rows)

        # Compare with the stored anchor rows, one document at a time.
        missing_entity_anchors: dict[str, list[str]] = {}
        for doc_id in sorted(entity_doc_ids):
            names = spool.entities_for_doc(doc_id)
            row = await rag.full_entities.get_by_id(doc_id)
            anchored = set((row or {}).get("entity_names") or [])
            missing = sorted(names - anchored)
            if missing:
                missing_entity_anchors[doc_id] = missing

        missing_relation_anchors: dict[str, list[list[str]]] = {}
        for doc_id in sorted(relation_doc_ids):
            pairs = spool.relations_for_doc(doc_id)
            row = await rag.full_relations.get_by_id(doc_id)
            anchored = {tuple(p) for p in ((row or {}).get("relation_pairs") or [])}
            missing = sorted(pairs - anchored)
            if missing:
                missing_relation_anchors[doc_id] = [list(p) for p in missing]

    # A populated side was checked above. For each terminal document, check
    # row presence on the sides where the graph scan found no contributions.
    terminal_docs = await rag.doc_status.get_docs_by_statuses(
        [DocStatus.PROCESSED, DocStatus.FAILED], strict=True
    )
    # A repair already scheduled for missing names or pairs writes both rows.
    unchecked_docs = (
        terminal_docs.keys()
        - missing_entity_anchors.keys()
        - missing_relation_anchors.keys()
    )
    missing_empty_entities = await _missing_anchor_rows(
        rag.full_entities,
        "entity_names",
        unchecked_docs - entity_doc_ids,
        batch_size,
    )
    missing_empty_relations = await _missing_anchor_rows(
        rag.full_relations,
        "relation_pairs",
        unchecked_docs - relation_doc_ids,
        batch_size,
    )
    for doc_id in missing_empty_entities & relation_doc_ids:
        missing_entity_anchors[doc_id] = []
    for doc_id in missing_empty_relations & entity_doc_ids:
        missing_relation_anchors[doc_id] = []
    anchorless_docs = sorted(
        (missing_empty_entities | missing_empty_relations)
        - entity_doc_ids
        - relation_doc_ids
    )

    repaired_docs: list[str] = []
    if apply and (missing_entity_anchors or missing_relation_anchors):
        for doc_id in sorted(
            set(missing_entity_anchors) | set(missing_relation_anchors)
        ):
            # The completed scan attributes every graph object, so these are
            # the document's whole candidate set: a missing row may be created.
            await rag._union_doc_recovery_anchors(
                doc_id,
                missing_entity_anchors.get(doc_id, []),
                [tuple(p) for p in missing_relation_anchors.get(doc_id, [])],
                allow_create=True,
            )
            repaired_docs.append(doc_id)
        logger.info(
            f"[kg-integrity] Repaired recovery anchors for {len(repaired_docs)} document(s)"
        )

    if apply and anchorless_docs:
        # Empty rows, written through the same union helper: it upserts both
        # namespaces, so a document with no contributions ends up with the
        # present-and-empty pair that IS the normal proof for one.
        for doc_id in anchorless_docs:
            await rag._union_doc_recovery_anchors(doc_id, [], [], allow_create=True)
            repaired_docs.append(doc_id)
        logger.info(
            f"[kg-integrity] Wrote empty recovery anchors for "
            f"{len(anchorless_docs)} document(s) with no graph contributions"
        )

    return {
        "entities_total": entities_total,
        "relations_total": relations_total,
        "missing_entity_anchors": missing_entity_anchors,
        "missing_relation_anchors": missing_relation_anchors,
        "orphan_entities": sorted(orphan_entities),
        "orphan_relations": sorted(orphan_relations),
        "dangling_edges": [list(p) for p in sorted(dangling_edges)],
        "self_loops": sorted(self_loops),
        "anchorless_docs": anchorless_docs,
        "repaired_docs": sorted(set(repaired_docs)),
    }


async def _missing_anchor_rows(
    storage, field: str, doc_ids: set[str], batch_size: int
) -> set[str]:
    """Return the documents whose anchor row would not count as a purge proof.

    The test must match the purge's own (``_resolve_purge_recovery_proof``): a
    row counts only when it is a dict whose ``field`` is a list. A looser test
    would certify a row the purge still refuses, and the delete would stay
    blocked after the repair reported nothing to do.
    """
    candidates = sorted(doc_ids)
    missing = set()
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        rows = await storage.get_by_ids(batch)
        for doc_id, row in zip(batch, rows, strict=True):
            if not isinstance(row, dict) or not isinstance(row.get(field), list):
                missing.add(doc_id)
    return missing


def _print_report(report: dict[str, Any], verbose: bool) -> None:
    print(
        f"Graph: {report['entities_total']} entities, "
        f"{report['relations_total']} relations"
    )
    missing_docs = set(report["missing_entity_anchors"]) | set(
        report["missing_relation_anchors"]
    )
    print(f"Documents with anchor gaps: {len(missing_docs)}")
    print(
        f"Orphans (no resolvable source chunk): "
        f"{len(report['orphan_entities'])} entities, "
        f"{len(report['orphan_relations'])} relations"
    )
    dangling = report.get("dangling_edges") or []
    self_loops = report.get("self_loops") or []
    if dangling or self_loops:
        print(
            f"Structural anomalies (report only, never repaired): "
            f"{len(dangling)} dangling edges, {len(self_loops)} self-loops"
        )
    if report["repaired_docs"]:
        print(f"Repaired anchors for: {', '.join(report['repaired_docs'])}")
    if verbose:
        for doc_id, names in report["missing_entity_anchors"].items():
            if names:
                print(f"  {doc_id}: missing entity anchors: {names}")
            else:
                print(f"  {doc_id}: missing empty entity anchor row")
        for doc_id, pairs in report["missing_relation_anchors"].items():
            if pairs:
                print(f"  {doc_id}: missing relation anchors: {pairs}")
            else:
                print(f"  {doc_id}: missing empty relation anchor row")
        for name in report["orphan_entities"]:
            print(f"  orphan entity: {name}")
        for pair in report["orphan_relations"]:
            print(f"  orphan relation: {pair}")
        for pair in dangling:
            print(f"  dangling edge: {pair}")
        for entity in self_loops:
            print(f"  self-loop: {entity}")


async def _async_main(apply: bool, verbose: bool) -> bool:
    import numpy as np

    from lightrag import LightRAG
    from lightrag.utils import (
        EmbeddingFunc,
        get_env_value,
        normalize_server_workspace,
    )

    async def _noop_llm(*args, **kwargs) -> str:
        raise RuntimeError("kg_integrity_repair never calls the LLM")

    async def _noop_embed(texts: list[str]) -> np.ndarray:
        raise RuntimeError("kg_integrity_repair never embeds")

    rag = LightRAG(
        working_dir=os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR),
        # The server sanitizes WORKSPACE; a raw name would open another namespace.
        workspace=normalize_server_workspace(os.getenv("WORKSPACE", "")) or "",
        # The constructor's defaults are file-backed: without the configured
        # backends the audit would open an empty local directory and report a
        # clean result against a server deployment. The audit reads and
        # writes no vectors, so no real vector store is opened.
        kv_storage=os.getenv("LIGHTRAG_KV_STORAGE", "JsonKVStorage"),
        graph_storage=os.getenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"),
        doc_status_storage=os.getenv(
            "LIGHTRAG_DOC_STATUS_STORAGE", "JsonDocStatusStorage"
        ),
        vector_storage="NoopVectorDBStorage",
        llm_model_func=_noop_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=get_env_value("EMBEDDING_DIM", 1024, int),
            max_token_size=8192,
            func=_noop_embed,
        ),
    )
    await rag.initialize_storages()
    try:
        # Printed first, so a run against the wrong target is visible.
        print(
            f"Auditing workspace {rag.workspace or '(default)'!r}: graph "
            f"{type(rag.chunk_entity_relation_graph).__name__}, KV "
            f"{type(rag.text_chunks).__name__}, doc status "
            f"{type(rag.doc_status).__name__}"
        )
        report = await audit_kg_integrity(rag, apply=apply)
        _print_report(report, verbose)
        return True
    finally:
        await rag.finalize_storages()


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=".env", override=False)
    parser = argparse.ArgumentParser(
        description="Audit (and optionally repair) LightRAG per-document "
        "recovery anchors (full_entities / full_relations)."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Union missing contributions into the anchor rows (default: report only)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print per-document details"
    )
    args = parser.parse_args()
    ok = asyncio.run(_async_main(apply=args.apply, verbose=args.verbose))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
