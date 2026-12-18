#!/usr/bin/env python3
"""Offline rebuild of the chunk -> objects forward index (``chunk_kg_refs``).

Ingestion writes one row per chunk, naming the entities and relations
extracted from it. Data indexed before that has no rows; this tool writes
them by inverting chunk tracking (``entity_chunks`` / ``relation_chunks``).

Rules a caller must know:

* Stop every LightRAG server, worker and SDK writer of the workspace first.
  A pipeline writing while the tool runs can be overtaken by an older
  inversion for the chunks it just extracted.
* Chunk tracking is the only source, never the graph ``source_id``: tracking
  is authoritative, ``source_id`` is a capped view of it (see *Chunk tracking
  authority* in docs/design/PurgeRecoveryContract.md). An object without a
  usable tracking row is counted and named in the report, and is in no row;
  run ``lightrag-repair-chunk-tracking``, then this tool again.
* Every write is the union of the stored row and the inversion. Nothing is
  removed: no name, no row. A rerun is safe, and after a tracking repair it
  adds the repaired objects to rows that already exist.
* Rows are written only for chunks present in ``text_chunks``. Each chunk of
  a PROCESSED document that no object names gets an empty row.
* Refuses an empty graph while PROCESSED documents exist (a wrong
  ``LIGHTRAG_GRAPH_STORAGE`` or ``WORKSPACE`` would otherwise give every chunk
  an empty row), unless ``--allow-empty-graph``.
* Dry run by default; ``--apply`` writes.
* An applied run that wrote a row moves the workspace's corpus version once,
  a failed run included, so answers cached before it are not served after it
  (the rows decide what a ``doc_ids`` query retrieves).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sqlite3
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from lightrag.base import CURSOR_END, CURSOR_START, DocStatus
from lightrag.config_store import (
    CORPUS_VERSION_REMEDY,
    UPDATED_BY_REBUILD_CHUNK_KG_REFS,
    advance_corpus_version,
)
from lightrag.constants import (
    DEFAULT_WORKING_DIR,
    GRAPH_FIELD_SEP,
    RELATION_NO_EVIDENCE_SOURCE_IDS,
)
from lightrag.utils import (
    EmbeddingFunc,
    get_env_value,
    has_chunk_tracking_row,
    logger,
    make_relation_chunk_key,
    normalize_server_workspace,
    setup_logger,
)

_BATCH = 500
# Concurrent strict point reads per batch. A first run finds no forward row,
# so every chunk is a miss to confirm; one at a time that is one round trip
# per chunk in the store.
_CONFIRM_CONCURRENCY = 16
_SAMPLE = 20
_ENTITY, _RELATION = 0, 1


class EmptyGraphError(RuntimeError):
    """The graph is empty while PROCESSED documents exist."""


@dataclass
class ChunkKgRefsReport:
    entities: int = 0
    relations: int = 0
    untracked_entities: int = 0
    untracked_relations: int = 0
    untracked_sample: list[str] = field(default_factory=list)
    ambiguous_relations: int = 0
    ambiguous_sample: list[str] = field(default_factory=list)
    indexed_docs: int = 0
    chunks_absent: int = 0
    rows_new: int = 0
    rows_new_empty: int = 0
    rows_extended: int = 0
    rows_unchanged: int = 0
    applied: bool = False
    rows_written: int = 0

    @property
    def untracked(self) -> int:
        return self.untracked_entities + self.untracked_relations

    def note_untracked(self, label: str) -> None:
        if len(self.untracked_sample) < _SAMPLE:
            self.untracked_sample.append(label)


async def _read_rows(storage, keys: list[str]) -> list[dict[str, Any] | None]:
    """Batch read in which every miss is confirmed by a strict point read:
    ``get_by_ids`` may answer a failed read with a miss."""
    rows = await storage.get_by_ids(keys)
    if len(rows) != len(keys):
        raise RuntimeError(
            f"{storage.namespace}: read returned {len(rows)} rows for {len(keys)} keys"
        )
    misses = [key for key, row in zip(keys, rows) if row is None]
    if not misses:
        return list(rows)
    gate = asyncio.Semaphore(_CONFIRM_CONCURRENCY)

    async def confirm(key: str) -> dict[str, Any] | None:
        async with gate:
            return await storage.get_by_id_strict(key)

    tasks = [asyncio.ensure_future(confirm(key)) for key in misses]
    try:
        found = await asyncio.gather(*tasks)
    except BaseException:
        # A failed read must not leave its siblings reading a store the
        # caller is about to finalize.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    confirmed = dict(zip(misses, found))
    return [row if row is not None else confirmed[key] for key, row in zip(keys, rows)]


def _tracked_chunks(row: dict[str, Any]) -> list[str]:
    return [
        chunk_id
        for chunk_id in row["chunk_ids"]
        if isinstance(chunk_id, str)
        and chunk_id
        and chunk_id not in RELATION_NO_EVIDENCE_SOURCE_IDS
    ]


class _Spool:
    """chunk id -> names and pairs, on disk so memory stays flat."""

    def __init__(self, directory: str):
        self.db = sqlite3.connect(os.path.join(directory, "chunk_kg_refs.sqlite3"))
        self.db.executescript(
            "CREATE TABLE refs (chunk TEXT, kind INTEGER, a TEXT, b TEXT,"
            " PRIMARY KEY (chunk, kind, a, b)) WITHOUT ROWID;"
            "CREATE TABLE chunks (chunk TEXT PRIMARY KEY) WITHOUT ROWID;"
        )

    def add(self, rows: list[tuple[str, int, str, str]]) -> None:
        self.db.executemany("INSERT OR IGNORE INTO refs VALUES (?, ?, ?, ?)", rows)
        self.add_chunks(row[0] for row in rows)

    def add_chunks(self, chunk_ids) -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO chunks VALUES (?)", ((c,) for c in chunk_ids)
        )

    def chunk_batches(self):
        last = ""
        while True:
            batch = [
                row[0]
                for row in self.db.execute(
                    "SELECT chunk FROM chunks WHERE chunk > ? ORDER BY chunk LIMIT ?",
                    (last, _BATCH),
                )
            ]
            if not batch:
                return
            yield batch
            last = batch[-1]

    def row(self, chunk_id: str) -> tuple[set[str], set[tuple[str, str]]]:
        names: set[str] = set()
        pairs: set[tuple[str, str]] = set()
        for kind, a, b in self.db.execute(
            "SELECT kind, a, b FROM refs WHERE chunk = ?", (chunk_id,)
        ):
            if kind == _ENTITY:
                names.add(a)
            else:
                pairs.add((a, b))
        return names, pairs

    def close(self) -> None:
        self.db.close()


async def _invert_tracking(rag, spool: _Spool, report: ChunkKgRefsReport) -> None:
    graph = rag.chunk_entity_relation_graph
    async for labels in graph.iter_labels(_BATCH):
        report.entities += len(labels)
        rows = await _read_rows(rag.entity_chunks, labels)
        refs = []
        for name, row in zip(labels, rows):
            if not has_chunk_tracking_row(row):
                report.untracked_entities += 1
                report.note_untracked(f"entity {name!r}")
                continue
            refs.extend((c, _ENTITY, name, "") for c in _tracked_chunks(row))
        spool.add(refs)
    async for edges in graph.iter_edges(_BATCH):
        pairs = []
        for edge in edges:
            src = edge.get("source") or edge.get("src_id")
            tgt = edge.get("target") or edge.get("tgt_id")
            if src and tgt:
                pairs.append(tuple(sorted((src, tgt))))
        report.relations += len(pairs)
        # A name holding the separator makes the tracking key ambiguous:
        # such a pair's row could belong to another pair. Each name is checked
        # alone: joined, two clean names can spell the separator.
        ambiguous = [p for p in pairs if any(GRAPH_FIELD_SEP in name for name in p)]
        keyed = [p for p in pairs if p not in ambiguous]
        rows = await _read_rows(
            rag.relation_chunks, [make_relation_chunk_key(*p) for p in keyed]
        )
        report.ambiguous_relations += len(ambiguous)
        for pair in ambiguous[: _SAMPLE - len(report.ambiguous_sample)]:
            report.ambiguous_sample.append(f"{pair[0]!r} ~ {pair[1]!r}")
        refs = []
        for pair, row in zip(keyed, rows):
            if not has_chunk_tracking_row(row):
                report.untracked_relations += 1
                report.note_untracked(f"relation {pair[0]!r} ~ {pair[1]!r}")
                continue
            for c in _tracked_chunks(row):
                refs.append((c, _RELATION, *pair))
                refs.extend((c, _ENTITY, name, "") for name in pair)
        spool.add(refs)


def _stored_row(row: Any) -> tuple[set[str], set[tuple[str, str]]]:
    if not isinstance(row, dict):
        return set(), set()
    names = {n for n in row.get("entity_names") or [] if isinstance(n, str)}
    pairs = {
        tuple(p)
        for p in row.get("relation_pairs") or []
        if isinstance(p, list | tuple) and len(p) == 2
    }
    return names, pairs


async def rebuild_chunk_kg_refs(
    rag,
    *,
    apply: bool = False,
    allow_empty_graph: bool = False,
    spool_dir: str | None = None,
) -> ChunkKgRefsReport:
    """Write the union of each chunk's stored row and the tracking inversion.

    Call with every writer of the workspace stopped; ``rag`` must be
    initialized. See the module docstring for the rules.
    """
    report = ChunkKgRefsReport(applied=apply)
    with tempfile.TemporaryDirectory(prefix="chunk-kg-refs-", dir=spool_dir) as tmp:
        spool = _Spool(tmp)
        try:
            await _invert_tracking(rag, spool, report)
            await _spool_indexed_chunks(rag, spool, report)
            if not report.entities and not report.relations and report.indexed_docs:
                if not allow_empty_graph:
                    raise EmptyGraphError(
                        f"the graph is empty while {report.indexed_docs} PROCESSED "
                        "documents exist; check LIGHTRAG_GRAPH_STORAGE and "
                        "WORKSPACE (or pass --allow-empty-graph)"
                    )
            for batch in spool.chunk_batches():
                await _write_batch(rag, spool, batch, report, apply)
        finally:
            spool.close()
            await _move_corpus_version(rag, report)
    return report


async def _move_corpus_version(rag, report: ChunkKgRefsReport) -> None:
    """Once per applied run that wrote a row, whether or not it finished: a
    failed write is reported and changes nothing else."""
    if not report.rows_written:
        return
    if not await advance_corpus_version(
        rag.configuration_storage,
        rag.workspace,
        source=UPDATED_BY_REBUILD_CHUNK_KG_REFS,
    ):
        print(
            f"The corpus version could not be updated (see the log). "
            f"{CORPUS_VERSION_REMEDY}",
            file=sys.stderr,
        )


async def _spool_indexed_chunks(rag, spool: _Spool, report: ChunkKgRefsReport) -> None:
    """Spool the chunks of every PROCESSED document, a page at a time.

    The page filters on the stored status, so it includes a document that
    reads back as PREPROCESSED (stored PROCESSED, multimodal step pending).
    A document that disappears between the two reads raises ``KeyError``.
    """
    position = CURSOR_START
    while position is not CURSOR_END:
        page = await rag.doc_status.get_docs_by_statuses_page(
            [DocStatus.PROCESSED],
            limit=_BATCH,
            position=position,
            strict=True,
        )
        doc_ids = list(page.docs)
        docs = await rag.doc_status.get_full_docs_by_ids(doc_ids, strict=True)
        report.indexed_docs += len(doc_ids)
        for doc_id in doc_ids:
            spool.add_chunks(docs[doc_id].chunks_list or [])
        position = page.next_position


async def _write_batch(rag, spool, batch, report, apply) -> None:
    absent = await rag.text_chunks.filter_keys(set(batch))
    report.chunks_absent += len(absent)
    present = [chunk_id for chunk_id in batch if chunk_id not in absent]
    if not present:
        return
    stored = await _read_rows(rag.chunk_kg_refs, present)
    writes = {}
    for chunk_id, row in zip(present, stored):
        names, pairs = spool.row(chunk_id)
        old_names, old_pairs = _stored_row(row)
        if row is not None and names <= old_names and pairs <= old_pairs:
            report.rows_unchanged += 1
            continue
        if row is None:
            report.rows_new += 1
            report.rows_new_empty += not names
        else:
            report.rows_extended += 1
        writes[chunk_id] = {
            "entity_names": sorted(names | old_names),
            "relation_pairs": [list(p) for p in sorted(pairs | old_pairs)],
        }
    if apply and writes:
        # Counted before the flush: a failed flush may still have landed rows.
        report.rows_written += len(writes)
        await rag.chunk_kg_refs.upsert(writes)
        await rag._flush_storages([rag.chunk_kg_refs])
        if await rag.chunk_kg_refs.has_retained_writes():
            raise RuntimeError("chunk_kg_refs writes still buffered after flush")


def _print_report(report: ChunkKgRefsReport) -> None:
    verb = "written" if report.applied else "to write"
    print(f"Graph: {report.entities} entities, {report.relations} relations")
    print(
        f"Rows {verb}: {report.rows_new} new ({report.rows_new_empty} of them "
        f"empty), {report.rows_extended} extended; "
        f"{report.rows_unchanged} already complete"
    )
    print(f"Chunk ids skipped, not in text_chunks: {report.chunks_absent}")
    if report.untracked:
        print(
            f"WARNING: {report.untracked} objects ({report.untracked_entities} "
            f"entities, {report.untracked_relations} relations) have no "
            "chunk-tracking row and are in no forward-index row. Run "
            "lightrag-repair-chunk-tracking, then this tool again. First "
            f"{len(report.untracked_sample)}: {', '.join(report.untracked_sample)}",
            file=sys.stderr,
        )
    if report.ambiguous_relations:
        print(
            f"WARNING: {report.ambiguous_relations} relations have an entity "
            "name containing the tracking-key separator, so their tracking "
            "row cannot be told apart from another pair's; they are in no "
            "forward-index row, and repairing chunk tracking does not change "
            f"that. First {len(report.ambiguous_sample)}: "
            f"{', '.join(report.ambiguous_sample)}",
            file=sys.stderr,
        )


def _build_rag():
    from lightrag import LightRAG

    async def _no_llm(*_args, **_kwargs) -> str:
        raise RuntimeError("rebuild_chunk_kg_refs never calls the LLM")

    async def _no_embed(_texts):
        raise RuntimeError("rebuild_chunk_kg_refs never embeds")

    return LightRAG(
        working_dir=os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR),
        # The server sanitizes WORKSPACE; a raw name would open another namespace.
        workspace=normalize_server_workspace(os.getenv("WORKSPACE", "")) or "",
        kv_storage=os.getenv("LIGHTRAG_KV_STORAGE", "JsonKVStorage"),
        graph_storage=os.getenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"),
        doc_status_storage=os.getenv(
            "LIGHTRAG_DOC_STATUS_STORAGE", "JsonDocStatusStorage"
        ),
        vector_storage="NoopVectorDBStorage",
        llm_model_func=_no_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=get_env_value("EMBEDDING_DIM", 1024, int),
            max_token_size=8192,
            func=_no_embed,
            model_name=os.getenv("EMBEDDING_MODEL"),
        ),
    )


async def run(args: argparse.Namespace) -> bool:
    print("LightRAG offline chunk_kg_refs rebuild")
    print(f"Run mode: {'APPLY' if args.apply else 'DRY RUN'}")
    if not args.yes:
        answer = input(
            "Have all LightRAG servers, workers and SDK writers for this "
            "workspace been stopped? (yes/no): "
        )
        if answer.strip().lower() != "yes":
            print("Cancelled. Stop every writer first.")
            return True
    rag = _build_rag()
    await rag.initialize_storages()
    try:
        print(
            f"Workspace {rag.workspace or '(default)'!r}: graph "
            f"{type(rag.chunk_entity_relation_graph).__name__}, KV "
            f"{type(rag.text_chunks).__name__}, doc status "
            f"{type(rag.doc_status).__name__}"
        )
        report = await rebuild_chunk_kg_refs(
            rag,
            apply=args.apply,
            allow_empty_graph=args.allow_empty_graph,
            spool_dir=args.spool_dir,
        )
        _print_report(report)
        if not args.apply:
            print("Dry run only. Re-run with --apply to write the rows.")
        return True
    except Exception as exc:
        logger.exception("chunk_kg_refs rebuild failed")
        print(f"Rebuild failed: {exc}", file=sys.stderr)
        if args.apply:
            print("Rows already written are valid; rerun to finish.", file=sys.stderr)
        return False
    finally:
        await rag.finalize_storages()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline rebuild of the chunk -> objects forward index."
    )
    parser.add_argument(
        "--apply", action="store_true", help="Write rows (default: dry run)."
    )
    parser.add_argument(
        "--yes", action="store_true", help="Confirm every writer is stopped."
    )
    parser.add_argument(
        "--allow-empty-graph",
        action="store_true",
        help="Run although the graph is empty while PROCESSED documents exist.",
    )
    parser.add_argument(
        "--spool-dir",
        help="Directory for the temporary inversion file (default: system temp).",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(dotenv_path=".env", override=False)
    setup_logger("lightrag", level="INFO")
    if not asyncio.run(run(_parse_args())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
