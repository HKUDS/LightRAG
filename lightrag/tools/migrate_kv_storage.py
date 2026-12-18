#!/usr/bin/env python3
"""Backend-to-backend migration of a workspace's KV and doc-status data.

Moves the eight parts that describe a workspace's documents --
``full_docs``, ``text_chunks``, ``full_entities``, ``full_relations``,
``entity_chunks``, ``relation_chunks``, ``chunk_kg_refs`` and ``doc_status``
-- between the allow-listed backend pairs (``ALLOWED_MIGRATION_PAIRS``:
JSON -> PostgreSQL) through the public storage API only. The graph, the vector stores, the LLM
cache and the configuration have their own tools (``migrate_graph_storage``,
``rebuild_vdb``, ``migrate_llm_cache``, ``migrate_config``).

The eight parts move as ONE unit or not at all. They carry the deletion
recovery state together -- the anchors (``full_entities`` /
``full_relations``), chunk tracking, and the ``kg_write_state`` / purge /
patch journals inside ``doc_status.metadata`` -- so a target holding some of
them could not resume an interrupted deletion. Every row keeps its id and
every field the target stores; ``metadata`` is copied verbatim.

Rules a caller must know:

* Stop every LightRAG process that serves the workspace first. The JSON
  storages keep their rows in memory and rewrite whole files, so a running
  server can change the source mid-read. The CLI takes the workspace's
  directory claim (``lightrag/kg/working_dir_lock.py``) for the whole run,
  which refuses while a server holds it -- but only a server whose
  CONFIGURATION storage is JSON takes that claim. A server with
  ``LIGHTRAG_CONFIG_STORAGE`` on a database holds nothing here, so it is
  not detected: stopping it is the operator's job.
* The target must be empty for the workspace, part by part, or the run is
  refused; ``--force-empty-target`` drops the eight target parts instead.
* The target keeps only what its schema stores (``TARGET_FIELDS``); every
  other source field is listed in the report under ``dropped_fields``.
  A legacy ``doc_status`` row without ``file_path`` gets ``"no-file-path"``,
  and a ``processed`` row with ``multimodal_processed`` False gets
  ``"preprocessed"``: what LightRAG already shows for them, counted under
  ``filled_fields`` (``fill_defaults``).
  Storage-managed ``create_time`` / ``update_time`` are re-stamped by the
  target (``BaseKVStorage.upsert``); ``doc_status`` dates are kept.
* Verification compares every kept field of every row, type-strict, by
  reading the target back. A failure after the first write deletes exactly
  the ids this run wrote (``compensate``) and reports what remains.

Usage (dry run is the default; nothing is written without --apply, though
initializing the PostgreSQL backend creates its tables):

    python -m lightrag.tools.migrate_kv_storage --workspace WS
    python -m lightrag.tools.migrate_kv_storage --workspace WS --apply
    python -m lightrag.tools.migrate_kv_storage --workspace WS --verify

See ``lightrag/tools/README_MIGRATE_KV_STORAGE.md`` for the cutover steps.
"""

from __future__ import annotations

import argparse
import asyncio
import configparser
import datetime
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from lightrag.base import DocStatus
from lightrag.tools._json_stdout import print_json
from lightrag.tools.migrate_graph_storage import (
    find_non_jsonb_representable,
    payloads_equal,
)

# Write order. doc_status goes last: it is what makes a document visible to
# the pipeline, so a run that dies mid-way leaves no status row pointing at
# chunks that were never written.
KV_NAMESPACES: tuple[str, ...] = (
    "full_docs",
    "text_chunks",
    "full_entities",
    "full_relations",
    "entity_chunks",
    "relation_chunks",
    "chunk_kg_refs",
)
DOC_STATUS = "doc_status"
PARTS: tuple[str, ...] = KV_NAMESPACES + (DOC_STATUS,)

# Keyed by class NAME so importing this module never imports a DB driver.
ALLOWED_MIGRATION_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("JsonKVStorage", "PGKVStorage")}
)
DOC_STATUS_BACKEND: dict[str, str] = {
    "JsonKVStorage": "JsonDocStatusStorage",
    "PGKVStorage": "PGDocStatusStorage",
}
# The workspace each backend resolves an empty request to.
_DEFAULT_WORKSPACE: dict[str, str] = {"JsonKVStorage": "", "PGKVStorage": "default"}

# Storage-managed bookkeeping: never business data, never compared.
_BOOKKEEPING = frozenset({"_id", "create_time", "update_time"})

# Fields PostgreSQL stores per part, and the fields its upsert subscripts
# (a missing one raises KeyError mid-write, or makes PGDocStatusStorage skip
# the row while reporting success).
TARGET_FIELDS: dict[str, tuple[str, ...]] = {
    "full_docs": (
        "content",
        "file_path",
        "sidecar_location",
        "parse_format",
        "content_hash",
        "process_options",
        "chunk_options",
        "parse_engine",
    ),
    "text_chunks": (
        "tokens",
        "chunk_order_index",
        "full_doc_id",
        "content",
        "file_path",
        "llm_cache_list",
        "heading",
        "sidecar",
    ),
    "full_entities": ("entity_names", "count"),
    "full_relations": ("relation_pairs", "count"),
    "entity_chunks": ("chunk_ids", "count"),
    "relation_chunks": ("chunk_ids", "count"),
    "chunk_kg_refs": ("entity_names", "relation_pairs"),
    DOC_STATUS: (
        "content_summary",
        "content_length",
        "status",
        "file_path",
        "chunks_count",
        "chunks_list",
        "track_id",
        "metadata",
        "error_msg",
        "content_hash",
        "created_at",
        "updated_at",
    ),
}
REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "full_docs": ("content",),
    "text_chunks": (
        "tokens",
        "chunk_order_index",
        "full_doc_id",
        "content",
        "file_path",
    ),
    "full_entities": ("entity_names", "count"),
    "full_relations": ("relation_pairs", "count"),
    "entity_chunks": ("chunk_ids", "count"),
    "relation_chunks": ("chunk_ids", "count"),
    "chunk_kg_refs": ("entity_names", "relation_pairs"),
    DOC_STATUS: ("content_summary", "content_length", "status", "file_path"),
}
_DATE_FIELDS = ("created_at", "updated_at")
# The PostgreSQL table of each part, and the one field stored under another
# column name. Widths and integer columns are read from
# ``lightrag.kg.postgres_schema.COMMON_TABLES``, the catalogue the backend's
# own schema checks use, so they are not copied here.
_PG_TABLE: dict[str, str] = {
    "full_docs": "LIGHTRAG_DOC_FULL",
    "text_chunks": "LIGHTRAG_DOC_CHUNKS",
    "full_entities": "LIGHTRAG_FULL_ENTITIES",
    "full_relations": "LIGHTRAG_FULL_RELATIONS",
    "entity_chunks": "LIGHTRAG_ENTITY_CHUNKS",
    "relation_chunks": "LIGHTRAG_RELATION_CHUNKS",
    "chunk_kg_refs": "LIGHTRAG_CHUNK_KG_REFS",
    DOC_STATUS: "LIGHTRAG_DOC_STATUS",
}
_PG_COLUMN: dict[tuple[str, str], str] = {("full_docs", "file_path"): "doc_name"}
_INT4_RANGE = (-(2**31), 2**31 - 1)
# JSONB columns the PostgreSQL reads normalize to {} when they hold anything
# but an object (``PGKVStorage.get_by_id`` / ``get_by_ids``).
_DICT_FIELDS = frozenset({"chunk_options", "heading", "sidecar"})
# ... and these to [] when they hold anything but a list, None included.
_LIST_FIELDS = {"chunk_kg_refs": frozenset({"entity_names", "relation_pairs"})}
# A doc_status row with a missing or empty ``file_path`` reads back as this on
# every backend (``JsonDocStatusStorage._normalize_status_row``, the
# PostgreSQL scheduling reads), but PostgreSQL's upsert needs the key.
_NO_FILE_PATH = "no-file-path"


class MigrationError(RuntimeError):
    """Base class; ``exit_code`` is the CLI's exit status for it."""

    exit_code = 1


class MigrationPreconditionError(MigrationError):
    """A precondition (pair, workspace, empty target, empty source) failed
    before any write."""


class MigrationDataError(MigrationError):
    """A source row cannot be migrated faithfully. Raised before any write."""


class MigrationWriteError(MigrationError):
    """The write or verification failed after writes began; carries the
    report, whose ``compensated`` says whether this run's rows were removed."""

    def __init__(self, message: str, report: MigrationRunReport):
        super().__init__(message)
        self.report = report


class MigrationCancelledError(asyncio.CancelledError):
    """A cancellation (Ctrl-C) after writes began. Still a ``CancelledError``,
    so cancellation propagates as before; it carries the report so the CLI can
    print what was compensated, or the ids left to delete by hand."""

    def __init__(self, report: MigrationRunReport):
        super().__init__("migration cancelled after writes began")
        self.report = report


# ---------------------------------------------------------------------------
# Pure helpers -- no I/O
# ---------------------------------------------------------------------------


def normalize_date(value: Any) -> str | None:
    """A doc_status date as the target stores it: UTC, ISO 8601.

    Mirrors ``_parse_doc_status_datetime`` in ``postgres_impl`` (naive means
    UTC), but raises where that function logs and returns ``None``: an
    unparseable date would otherwise be written as NULL while the upsert
    reports success.
    """
    if value is None:
        return None
    if isinstance(value, datetime.datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.datetime.fromisoformat(value)
    else:
        raise ValueError(f"not a date: {value!r}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed.astimezone(datetime.timezone.utc).isoformat()


def expected_target_row(part: str, row: dict[str, Any]) -> dict[str, Any]:
    """The kept fields of ``row`` exactly as the PostgreSQL target reads them
    back: each default below is the one its upsert or read SQL applies."""
    if part == "full_docs":
        return {
            "content": row["content"] or "",
            "file_path": row.get("file_path") or "",
            "sidecar_location": row.get("sidecar_location"),
            "parse_format": row.get("parse_format"),
            "content_hash": row.get("content_hash"),
            "process_options": row.get("process_options"),
            "chunk_options": row.get("chunk_options") or {},
            "parse_engine": row.get("parse_engine"),
        }
    if part == "text_chunks":
        return {
            "tokens": row["tokens"],
            "chunk_order_index": row["chunk_order_index"],
            "full_doc_id": row["full_doc_id"],
            "content": row["content"] or "",
            "file_path": row["file_path"],
            "llm_cache_list": row.get("llm_cache_list", []),
            "heading": row.get("heading") or {},
            "sidecar": row.get("sidecar") or {},
        }
    if part == DOC_STATUS:
        expected = {
            "content_summary": row["content_summary"],
            "content_length": row["content_length"],
            "status": row["status"],
            "file_path": row["file_path"],
            "chunks_count": row.get("chunks_count", -1),
            "chunks_list": row.get("chunks_list", []),
            "track_id": row.get("track_id"),
            "metadata": row.get("metadata", {}),
            "error_msg": row.get("error_msg"),
            "content_hash": row.get("content_hash"),
        }
        for name in _DATE_FIELDS:
            expected[name] = normalize_date(row.get(name))
        return expected
    return {name: row[name] for name in TARGET_FIELDS[part]}


def actual_target_row(part: str, row: dict[str, Any]) -> dict[str, Any]:
    """The kept fields of a row read back from the target, dates normalized.
    A missing field stays missing, so it cannot compare equal."""
    actual = {name: row[name] for name in TARGET_FIELDS[part] if name in row}
    if part == DOC_STATUS:
        for name in _DATE_FIELDS:
            if name in actual:
                actual[name] = normalize_date(actual[name])
    return actual


def dropped_fields(part: str, row: dict[str, Any]) -> list[str]:
    """Source fields the target has no column for (bookkeeping excluded)."""
    kept = set(TARGET_FIELDS[part]) | _BOOKKEEPING
    return sorted(name for name in row if name not in kept)


def fill_defaults(part: str, rows: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Give a legacy doc_status row the value LightRAG already shows for it,
    where PostgreSQL could not otherwise hold it:

    * no or empty ``file_path`` -> ``"no-file-path"``;
    * ``status == "processed"`` with ``multimodal_processed`` False (written
      by RAG-Anything) -> ``"preprocessed"``, the status
      ``DocProcessingStatus`` turns it into. PostgreSQL has no column for the
      flag, so copying the raw status would show the document as completed.

    Replaces each changed row with a copy (the source is never written);
    returns the per-field count of rows filled.
    """
    filled: dict[str, int] = {}
    if part != DOC_STATUS:
        return filled
    for row_id, row in rows.items():
        if not isinstance(row, dict):
            continue
        changes: dict[str, Any] = {}
        if not row.get("file_path"):
            changes["file_path"] = _NO_FILE_PATH
        if (
            row.get("multimodal_processed") is False
            and row.get("status") == DocStatus.PROCESSED.value
        ):
            changes["status"] = DocStatus.PREPROCESSED.value
        if changes:
            rows[row_id] = {**row, **changes}
            for name in changes:
                filled[name] = filled.get(name, 0) + 1
    return filled


def column_problems(part: str, row_id: str, row: dict[str, Any]) -> list[str]:
    """Values a ``text`` / ``varchar(N)`` / ``int4`` column of the target would
    refuse, and objects its reads would replace with ``{}``.

    Checked before any write because the write would otherwise fail part-way:
    harmless on an empty target (the run compensates), but under
    ``--force-empty-target`` the old rows are already dropped by then.
    """
    from lightrag.kg.postgres_schema import COMMON_TABLES

    columns = COMMON_TABLES[_PG_TABLE[part]]
    values = {"id": row_id, **expected_target_row(part, row)}
    problems: list[str] = []
    for name, value in values.items():
        kind = columns.get(_PG_COLUMN.get((part, name), name), "")
        if name in _LIST_FIELDS.get(part, ()) and not isinstance(value, list):
            problems.append(f"{row_id!r}: {name} is not a list ({value!r})")
            continue
        if value is None:
            continue
        if kind == "text" or kind.startswith("varchar:"):
            width = int(kind.split(":", 1)[1]) if ":" in kind else None
            if not isinstance(value, str):
                problems.append(f"{row_id!r}: {name} is not text ({value!r})")
            elif width is not None and len(value) > width:
                problems.append(
                    f"{row_id!r}: {name} has {len(value)} characters, "
                    f"the column holds {width}"
                )
        elif kind == "int4":
            # bool is an int subclass but reads back as an int: refuse it too.
            if type(value) is not int:
                problems.append(f"{row_id!r}: {name} is not an integer ({value!r})")
            elif not _INT4_RANGE[0] <= value <= _INT4_RANGE[1]:
                problems.append(f"{row_id!r}: {name} {value} is out of int4 range")
        elif name in _DICT_FIELDS and not isinstance(value, dict):
            # The PostgreSQL reads turn any non-object here into {}.
            problems.append(f"{row_id!r}: {name} is not an object ({value!r})")
    return problems


def validate_part(part: str, rows: dict[str, dict[str, Any]]) -> None:
    """Refuse, before any write, a row the target would reject or alter."""
    problems: list[str] = []
    for row_id, row in sorted(rows.items()):
        if not isinstance(row, dict):
            problems.append(f"{row_id!r}: not a mapping ({type(row).__name__})")
            continue
        missing = [name for name in REQUIRED_FIELDS[part] if name not in row]
        if missing:
            problems.append(f"{row_id!r}: missing {missing}")
            continue
        if part == DOC_STATUS:
            bad_dates = []
            for name in _DATE_FIELDS:
                try:
                    normalize_date(row.get(name))
                except (ValueError, TypeError):
                    bad_dates.append(f"{row_id!r}: unparseable {name} {row[name]!r}")
            if bad_dates:
                # expected_target_row would raise on the same date.
                problems.extend(bad_dates)
                continue
        problems.extend(column_problems(part, row_id, row))
    if problems:
        raise MigrationDataError(
            f"{part}: {len(problems)} row(s) the target would reject or "
            f"silently alter; fix them at the source first: {problems[:20]}"
        )
    # PostgreSQL text and jsonb hold no NUL, lone surrogate, NaN, +-Infinity
    # or signed zero; such a row would fail or change after the first write.
    labelled = [
        (f"{part} {row_id!r}", {"id": row_id, **expected_target_row(part, row)})
        for row_id, row in rows.items()
    ]
    offenders = find_non_jsonb_representable(labelled)
    if offenders:
        raise MigrationDataError(
            f"{part}: values PostgreSQL cannot store faithfully: {offenders[:20]}"
        )


@dataclass
class PartReport:
    """Per-part outcome."""

    rows: int = 0
    dropped_fields: dict[str, int] = field(default_factory=dict)
    filled_fields: dict[str, int] = field(default_factory=dict)
    target_was_non_empty: bool = False
    missing_ids: list[str] = field(default_factory=list)
    unexpected_ids: list[str] = field(default_factory=list)
    mismatched_ids: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return not (self.missing_ids or self.unexpected_ids or self.mismatched_ids)


@dataclass
class MigrationRunReport:
    """What one run read, wrote and concluded."""

    source_backend: str
    target_backend: str
    workspace: str | None = None
    parts: dict[str, PartReport] = field(default_factory=dict)
    verified: bool = False
    compensated: bool = False
    compensation_error: str | None = None
    dropped_target_slice: bool = False
    # Ids per part this run wrote (or was about to): the compensation set,
    # and the manual-cleanup list when compensation did not finish.
    written_ids: dict[str, list[str]] = field(default_factory=dict)

    @property
    def target_was_non_empty(self) -> bool:
        return any(p.target_was_non_empty for p in self.parts.values())


def compare_part(
    part: str,
    source_rows: dict[str, dict[str, Any]],
    target_rows: dict[str, dict[str, Any]],
    report: PartReport,
) -> None:
    """Source-driven comparison of one part, every kept field, type-strict."""
    report.missing_ids = sorted(source_rows.keys() - target_rows.keys())
    report.unexpected_ids = sorted(target_rows.keys() - source_rows.keys())
    report.mismatched_ids = [
        row_id
        for row_id in sorted(source_rows.keys() & target_rows.keys())
        if not payloads_equal(
            expected_target_row(part, source_rows[row_id]),
            actual_target_row(part, target_rows[row_id]),
        )
    ]


def _batches(items: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# ---------------------------------------------------------------------------
# Async orchestration, through the storage objects it is handed
# ---------------------------------------------------------------------------


async def read_kv_part(storage: Any, page_size: int) -> dict[str, dict[str, Any]]:
    """Every row of a KV part. ``iter_rows`` raises on a backend failure and
    on a damaged row, so a partial listing is never taken for a full one."""
    rows: dict[str, dict[str, Any]] = {}
    async for row in storage.iter_rows(page_size=page_size):
        row_id = row["_id"]
        if row_id in rows:
            raise MigrationDataError(f"id {row_id!r} enumerated twice")
        rows[row_id] = row
    return rows


async def read_doc_status(storage: Any) -> dict[str, dict[str, Any]]:
    """Every raw doc_status row.

    There is no ``iter_rows`` here and ``get_docs_by_statuses`` filters by
    status, so the ids come from it with EVERY status and are cross-checked
    against ``get_status_counts``: a row whose status no query asked for
    would otherwise be skipped without a trace. Rows are then read raw
    through ``get_by_ids``, never rebuilt from ``DocProcessingStatus``.
    """
    try:
        counts = await storage.get_status_counts()
    except KeyError as exc:
        raise MigrationDataError(
            f"doc_status holds a row with an unknown status {exc}"
        ) from exc
    total = sum(counts.values())
    try:
        docs = await storage.get_docs_by_statuses(list(DocStatus), strict=True)
    except (KeyError, TypeError) as exc:
        raise MigrationDataError(
            f"doc_status holds a malformed row ({type(exc).__name__}: {exc})"
        ) from exc
    if len(docs) != total:
        raise MigrationDataError(
            f"doc_status counts {total} rows ({counts}) but only {len(docs)} "
            "have a known status; refusing to migrate a partial listing"
        )
    ids = sorted(docs)
    rows = await storage.get_by_ids(ids) if ids else []
    missing = [row_id for row_id, row in zip(ids, rows) if row is None]
    if missing:
        raise MigrationDataError(f"doc_status rows vanished while read: {missing}")
    return dict(zip(ids, rows))


async def read_part(storage: Any, part: str, page_size: int) -> dict[str, Any]:
    if part == DOC_STATUS:
        return await read_doc_status(storage)
    return await read_kv_part(storage, page_size)


async def part_is_empty(storage: Any, part: str) -> bool:
    """Empty-target gate. Never ``is_empty()``: ``PGKVStorage.is_empty``
    answers True when its query FAILS."""
    if part == DOC_STATUS:
        return sum((await storage.get_status_counts()).values()) == 0
    async for _ in storage.iter_rows(page_size=1):
        return False
    return True


async def plan_migration(
    sources: dict[str, Any], targets: dict[str, Any], page_size: int
) -> tuple[dict[str, dict[str, dict[str, Any]]], MigrationRunReport]:
    """Read every source part and run every check. Read-only; shared by the
    dry run, the apply run and ``--verify``."""
    report = MigrationRunReport(
        source_backend=type(sources[KV_NAMESPACES[0]]).__name__,
        target_backend=type(targets[KV_NAMESPACES[0]]).__name__,
        workspace=getattr(targets[KV_NAMESPACES[0]], "workspace", None),
    )
    source_rows: dict[str, dict[str, dict[str, Any]]] = {}
    for part in PARTS:
        rows = await read_part(sources[part], part, page_size)
        filled = fill_defaults(part, rows)
        validate_part(part, rows)
        source_rows[part] = rows
        part_report = PartReport(rows=len(rows), filled_fields=filled)
        for row in rows.values():
            for name in dropped_fields(part, row):
                part_report.dropped_fields[name] = (
                    part_report.dropped_fields.get(name, 0) + 1
                )
        report.parts[part] = part_report
    if not any(source_rows.values()):
        workspace = getattr(sources[KV_NAMESPACES[0]], "workspace", None)
        raise MigrationPreconditionError(
            f"source workspace {workspace!r} has no rows in any of the eight "
            "parts; check WORKING_DIR and --workspace"
        )
    report.written_ids = {part: sorted(rows) for part, rows in source_rows.items()}
    return source_rows, report


async def _check_targets_empty(
    targets: dict[str, Any], report: MigrationRunReport, force: bool
) -> None:
    for part in PARTS:
        report.parts[part].target_was_non_empty = not await part_is_empty(
            targets[part], part
        )
    non_empty = [p for p in PARTS if report.parts[p].target_was_non_empty]
    if non_empty and not force:
        raise MigrationPreconditionError(
            f"target workspace {report.workspace!r} already holds rows in "
            f"{non_empty}; refusing to write (--force-empty-target drops the "
            "eight target parts instead)"
        )


async def verify_targets(
    source_rows: dict[str, dict[str, dict[str, Any]]],
    targets: dict[str, Any],
    report: MigrationRunReport,
    page_size: int,
) -> bool:
    for part in PARTS:
        target_rows = await read_part(targets[part], part, page_size)
        compare_part(part, source_rows[part], target_rows, report.parts[part])
    return all(report.parts[part].verified for part in PARTS)


async def compensate(
    targets: dict[str, Any], written_ids: dict[str, list[str]]
) -> None:
    """Delete exactly the ids this run wrote, doc_status first (the reverse
    of the write order). Exact only because the target was empty at the
    gate; both PostgreSQL ``delete`` methods raise on failure."""
    for part in reversed(PARTS):
        ids = written_ids.get(part, [])
        if ids:
            await targets[part].delete(ids)
            await targets[part].index_done_callback()


async def dry_run_migration(
    sources: dict[str, Any],
    targets: dict[str, Any],
    *,
    page_size: int = 200,
    force_empty_target: bool = False,
) -> MigrationRunReport:
    """Every check the apply run makes, and zero writes."""
    _, report = await plan_migration(sources, targets, page_size)
    await _check_targets_empty(targets, report, force_empty_target)
    return report


async def verify_migration(
    sources: dict[str, Any], targets: dict[str, Any], *, page_size: int = 200
) -> MigrationRunReport:
    """Compare an already migrated target with its source; writes nothing."""
    source_rows, report = await plan_migration(sources, targets, page_size)
    report.written_ids = {}
    report.verified = await verify_targets(source_rows, targets, report, page_size)
    return report


async def migrate_kv(
    sources: dict[str, Any],
    targets: dict[str, Any],
    *,
    batch_size: int = 200,
    force_empty_target: bool = False,
) -> MigrationRunReport:
    """Plan, gate, (drop), write every part, verify; compensate on failure."""
    source_rows, report = await plan_migration(sources, targets, batch_size)
    await _check_targets_empty(targets, report, force_empty_target)

    if report.target_was_non_empty:
        dropped: list[str] = []
        for part in PARTS:
            result = await targets[part].drop()
            # PostgreSQL's drop() returns {"status": "error"} instead of
            # raising; only an explicit success may count.
            if not (isinstance(result, dict) and result.get("status") == "success"):
                raise MigrationPreconditionError(
                    f"failed to drop the target {part} part: {result!r}; "
                    f"already dropped: {dropped or 'none'}; nothing was written"
                )
            dropped.append(part)
        report.dropped_target_slice = True

    try:
        for part in PARTS:
            rows = source_rows[part]
            for ids in _batches(sorted(rows), batch_size):
                await targets[part].upsert(
                    {
                        row_id: {
                            k: v
                            for k, v in rows[row_id].items()
                            if k not in _BOOKKEEPING
                        }
                        for row_id in ids
                    }
                )
            await targets[part].index_done_callback()
        if not await verify_targets(source_rows, targets, report, batch_size):
            raise MigrationError("verification against the source failed")
    except BaseException as exc:
        # BaseException: a Ctrl-C (CancelledError) mid-write must compensate too.
        try:
            await compensate(targets, report.written_ids)
            report.compensated = True
        except Exception as compensation_exc:  # noqa: BLE001 - reported below
            report.compensation_error = repr(compensation_exc)
        if isinstance(exc, asyncio.CancelledError):
            raise MigrationCancelledError(report) from exc
        raise MigrationWriteError(
            f"migration failed after writes began ({exc}); "
            + (
                "this run's rows were removed from the target"
                if report.compensated
                else "COMPENSATION INCOMPLETE: delete the reported written_ids "
                "from the target by hand"
            ),
            report,
        ) from exc

    report.verified = True
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _precheck_postgres_workspace(requested: str) -> None:
    """Refuse a PostgreSQL workspace override before any connection.

    ``PGKVStorage`` resolves ``POSTGRES_WORKSPACE`` > ``config.ini``
    ``[postgres] workspace`` > the constructor argument > ``"default"``, and
    initializing it already creates tables, so the resolved-workspace
    backstop alone would speak after the database was touched.
    """
    env_workspace = os.getenv("POSTGRES_WORKSPACE")
    if env_workspace is not None:
        # Stripped, as validate_workspace_override does for the backend.
        effective, origin = env_workspace.strip(), "POSTGRES_WORKSPACE"
    else:
        config = configparser.ConfigParser()
        config.read("config.ini", "utf-8")
        effective = (config.get("postgres", "workspace", fallback=None) or "").strip()
        origin = "config.ini [postgres] workspace"
    if effective and effective != (requested or "default"):
        raise MigrationPreconditionError(
            f"requested workspace {requested!r} but {origin} is set to "
            f"{effective!r} and outranks it; the rows would land in a "
            "workspace that was not named. Unset it or pass --workspace "
            f"{effective!r}"
        )


PRECONDITION_HOOKS: dict[str, Any] = {"PGKVStorage": _precheck_postgres_workspace}


def _check_resolved_workspaces(
    requested: str, kv_backend: str, storages: Iterable[Any]
) -> None:
    """Backstop: every storage landed on the requested workspace (an empty
    request means the backend's default)."""
    expected = requested or _DEFAULT_WORKSPACE[kv_backend]
    for storage in storages:
        resolved = getattr(storage, "workspace", None)
        if resolved != expected:
            raise MigrationPreconditionError(
                f"{type(storage).__name__} {storage.namespace} resolved to "
                f"workspace {resolved!r}, not {expected!r}; refusing"
            )


async def _build_parts(kv_backend: str, workspace: str) -> dict[str, Any]:
    """Instantiate and initialize the eight storages of one side.

    Imports stay inside: importing this module must not need a DB driver.
    Storages already initialized are finalized if a later one fails.
    """
    from lightrag.constants import DEFAULT_WORKING_DIR
    from lightrag.kg.factory import get_storage_class

    global_config = {"working_dir": os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR)}
    built: dict[str, Any] = {}
    try:
        for part in PARTS:
            name = DOC_STATUS_BACKEND[kv_backend] if part == DOC_STATUS else kv_backend
            storage = get_storage_class(name)(
                namespace=part,
                workspace=workspace,
                global_config=global_config,
                embedding_func=None,
            )
            built[part] = storage
            await storage.initialize()
    except BaseException:
        await _finalize_all(built)
        raise
    return built


async def _finalize_all(storages: dict[str, Any]) -> None:
    for storage in storages.values():
        try:
            await storage.finalize()
        except Exception:  # noqa: BLE001 - the original failure matters more
            pass


def _report_dict(
    report: MigrationRunReport, mode: str, error: str | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mode": mode,
        "source_backend": report.source_backend,
        "target_backend": report.target_backend,
        "workspace": report.workspace,
        "rows": {part: p.rows for part, p in report.parts.items()},
        "verified": report.verified,
    }
    dropped = {
        part: p.dropped_fields for part, p in report.parts.items() if p.dropped_fields
    }
    if dropped:
        out["dropped_fields"] = dropped
    filled = {
        part: p.filled_fields for part, p in report.parts.items() if p.filled_fields
    }
    if filled:
        out["filled_fields"] = filled
    non_empty = [part for part, p in report.parts.items() if p.target_was_non_empty]
    if mode != "verify":
        out["target_non_empty_parts"] = non_empty
        if mode == "dry-run":
            out["would_drop_target_parts"] = bool(non_empty)
        else:
            out["dropped_target_parts"] = report.dropped_target_slice
            out["compensated"] = report.compensated
    failed = {
        part: {
            "missing": len(p.missing_ids),
            "unexpected": len(p.unexpected_ids),
            "mismatched": len(p.mismatched_ids),
            "first_ids": (p.missing_ids + p.unexpected_ids + p.mismatched_ids)[:5],
        }
        for part, p in report.parts.items()
        if not p.verified
    }
    if failed:
        out["verification_failures"] = failed
    if report.compensation_error is not None:
        out["compensation_error"] = report.compensation_error
        out["written_ids"] = report.written_ids
    if error is not None:
        out["error"] = error
    return out


def _emit(report: dict[str, Any]) -> None:
    """Print the run's one report as JSON (stdout; logs go to stderr)."""
    print_json(report, indent=2)


async def _async_main(args: argparse.Namespace) -> int:
    mode = "apply" if args.apply else "verify" if args.verify else "dry-run"
    pair = (args.source_backend, args.target_backend)
    if pair not in ALLOWED_MIGRATION_PAIRS:
        allowed = ", ".join(f"{s} -> {t}" for s, t in sorted(ALLOWED_MIGRATION_PAIRS))
        _emit(
            {
                "mode": mode,
                "error": f"unsupported pair {pair[0]} -> {pair[1]}; "
                f"supported: {allowed}",
            }
        )
        return MigrationPreconditionError.exit_code
    if args.batch_size < 1:
        _emit({"mode": mode, "error": "--batch-size must be at least 1"})
        return 1

    from lightrag.constants import DEFAULT_WORKING_DIR
    from lightrag.exceptions import WorkingDirectoryInUseError
    from lightrag.kg.shared_storage import initialize_share_data
    from lightrag.kg.working_dir_lock import (
        acquire_working_dir_lock,
        release_working_dir_lock,
    )
    from lightrag.utils import logger, validate_workspace

    working_dir = os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR)
    claim_dir = (
        os.path.join(working_dir, args.workspace) if args.workspace else working_dir
    )
    claimed = False
    sources: dict[str, Any] = {}
    targets: dict[str, Any] = {}
    try:
        try:
            if args.workspace:
                # Before the claim: acquiring it creates the directory, so an
                # unvalidated "../x" would leave a lock file outside WORKING_DIR.
                try:
                    validate_workspace(args.workspace)
                except ValueError as exc:
                    raise MigrationPreconditionError(str(exc)) from exc
            initialize_share_data(workers=1)
            for backend in pair:
                hook = PRECONDITION_HOOKS.get(backend)
                if hook is not None:
                    hook(args.workspace)
            if args.source_backend == "JsonKVStorage":
                # The claim and the JSON storages would both create a missing
                # directory, leaving a stray empty workspace behind a typo.
                if not os.path.isdir(claim_dir):
                    raise MigrationPreconditionError(
                        f"source directory {claim_dir!r} does not exist; check "
                        "WORKING_DIR and --workspace"
                    )
                acquire_working_dir_lock(claim_dir)
                claimed = True
            sources = await _build_parts(args.source_backend, args.workspace)
            targets = await _build_parts(args.target_backend, args.workspace)
            _check_resolved_workspaces(
                args.workspace, args.source_backend, sources.values()
            )
            _check_resolved_workspaces(
                args.workspace, args.target_backend, targets.values()
            )
        except (MigrationPreconditionError, WorkingDirectoryInUseError) as exc:
            _emit({"mode": mode, "error": str(exc)})
            return MigrationPreconditionError.exit_code
        except Exception as exc:
            _emit({"mode": mode, "error": f"storage initialization failed: {exc}"})
            return 1

        if args.apply:
            report = await migrate_kv(
                sources,
                targets,
                batch_size=args.batch_size,
                force_empty_target=args.force_empty_target,
            )
        elif args.verify:
            report = await verify_migration(sources, targets, page_size=args.batch_size)
            _emit(_report_dict(report, mode))
            return 0 if report.verified else 1
        else:
            report = await dry_run_migration(
                sources,
                targets,
                page_size=args.batch_size,
                force_empty_target=args.force_empty_target,
            )
        _emit(_report_dict(report, mode))
        return 0
    except MigrationCancelledError as exc:
        # Print the cleanup outcome, then let the cancellation propagate.
        _emit(_report_dict(exc.report, mode, error=str(exc)))
        raise
    except MigrationWriteError as exc:
        _emit(_report_dict(exc.report, mode, error=str(exc)))
        return exc.exit_code
    except MigrationError as exc:
        _emit({"mode": mode, "error": str(exc)})
        return exc.exit_code
    except Exception as exc:
        # A backend failure while reading or gating, before any write.
        logger.exception("migrate_kv_storage failed before writing")
        _emit({"mode": mode, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    finally:
        await _finalize_all(targets)
        await _finalize_all(sources)
        if claimed:
            release_working_dir_lock(claim_dir)


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    from lightrag.utils import normalize_server_workspace

    load_dotenv(dotenv_path=".env", override=False)
    parser = argparse.ArgumentParser(
        description=(
            "Migrate one workspace's KV and doc-status data (full_docs, "
            "text_chunks, full_entities, full_relations, entity_chunks, "
            "relation_chunks, chunk_kg_refs, doc_status) from JSON to "
            "PostgreSQL through the "
            "public storage API. Stop every LightRAG process serving the "
            "workspace first. Default is a dry run that writes nothing."
        )
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--apply", action="store_true", help="Perform the migration")
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Compare an already migrated target with the source; write nothing",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help=(
            "Workspace to migrate (default: WORKSPACE env, sanitized as the "
            "server does / the default one; an explicit --workspace keeps its "
            "exact spelling)"
        ),
    )
    parser.add_argument(
        "--force-empty-target",
        action="store_true",
        help=(
            "DANGEROUS: drop the eight target parts of the workspace before "
            "migrating instead of refusing a non-empty target"
        ),
    )
    parser.add_argument("--source-backend", default="JsonKVStorage")
    parser.add_argument("--target-backend", default="PGKVStorage")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Rows per read page and per write batch (default: 200)",
    )
    args = parser.parse_args(argv)
    if args.workspace is None:
        # The server sanitizes WORKSPACE before naming its storage namespace
        # (my-project -> my_project); read the same fallback it does. An
        # explicit --workspace is kept verbatim.
        try:
            args.workspace = (
                normalize_server_workspace(os.getenv("WORKSPACE", "")) or ""
            )
        except ValueError as exc:
            mode = "apply" if args.apply else "verify" if args.verify else "dry-run"
            _emit({"mode": mode, "error": str(exc)})
            raise SystemExit(MigrationPreconditionError.exit_code) from None
    exit_code = asyncio.run(_async_main(args))
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
