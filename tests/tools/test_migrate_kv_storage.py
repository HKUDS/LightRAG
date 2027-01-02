"""Offline tests for ``lightrag.tools.migrate_kv_storage``.

The storages are in-memory fakes shaped like the real API surface the tool
uses (``iter_rows`` / ``upsert`` / ``delete`` / ``drop`` for KV, plus the
doc-status listing and count calls). The live JSON -> PostgreSQL run is
recorded in the PR; these pin the decisions it relies on.
"""

from __future__ import annotations

import asyncio
import copy
import io
from typing import Any

import pytest

import lightrag.tools.migrate_kv_storage as mkv
from lightrag.base import DocStatus

pytestmark = pytest.mark.offline

DATE = "2026-12-05T03:50:09.064197+00:00"

# One complete row per part: every field the target keeps is present, so a
# fake that stores rows verbatim reads back exactly what the target would.
# ``split_part`` is a field PostgreSQL has no column for.
ROW: dict[str, dict[str, Any]] = {
    "full_docs": {
        "content": "Guido van Rossum created Python.",
        "file_path": "guido.md",
        "sidecar_location": None,
        "parse_format": "lightrag",
        "content_hash": "h1",
        "process_options": "F",
        "chunk_options": {"chunk_token_size": 1200},
        "parse_engine": "native",
        "create_time": 1,
        "update_time": 2,
    },
    "text_chunks": {
        "tokens": 7,
        "chunk_order_index": 0,
        "full_doc_id": "doc-1",
        "content": "Guido van Rossum created Python.",
        "file_path": "guido.md",
        "llm_cache_list": ["default:extract:abc"],
        "heading": {},
        "sidecar": {"type": "block"},
        "split_part": 1,
    },
    "full_entities": {"entity_names": ["Guido", "Python"], "count": 2},
    "full_relations": {"relation_pairs": [["Guido", "Python"]], "count": 1},
    "entity_chunks": {"chunk_ids": ["doc-1-chunk-000"], "count": 1},
    "relation_chunks": {"chunk_ids": ["doc-1-chunk-000"], "count": 1},
    "chunk_kg_refs": {
        "entity_names": ["Guido", "Python"],
        "relation_pairs": [["Guido", "Python"]],
    },
    "doc_status": {
        "content_summary": "Guido",
        "content_length": 32,
        "status": "processed",
        "file_path": "guido.md",
        "chunks_count": 1,
        "chunks_list": ["doc-1-chunk-000"],
        "track_id": "t1",
        "metadata": {"kg_write_state": "graph_mutation_started"},
        "error_msg": None,
        "content_hash": "h1",
        "created_at": DATE,
        "updated_at": DATE,
    },
}


def rows_for(part: str, n: int = 5) -> dict[str, dict[str, Any]]:
    """``n`` distinct rows of ``part``; ids differ, and so do the payloads."""
    out = {}
    for i in range(n):
        row = copy.deepcopy(ROW[part])
        if part == "doc_status":
            row["content_length"] = 32 + i
        elif "count" in row:
            row["count"] += i
        elif part == "chunk_kg_refs":
            row["entity_names"].append(f"Entity {i}")
        else:
            row["content"] += f" #{i}"
        out[f"{part}-{i}"] = row
    return out


class FakeKV:
    """KV storage double. ``is_empty`` answers True whatever it holds, as
    ``PGKVStorage.is_empty`` does when its query fails."""

    def __init__(self, part: str, rows=None, *, source: bool = False):
        self.namespace = part
        self.workspace = "ws"
        self.rows = copy.deepcopy(rows or {})
        self.source = source
        self.writes: list[str] = []
        self.upsert_batches: list[int] = []
        self.fail_upsert: BaseException | None = None
        self.corrupt_on_write: str | None = None
        self.drop_status = "success"
        self.fail_delete: BaseException | None = None
        self.enumerate_twice: str | None = None

    async def iter_rows(self, *, page_size: int = 200):
        for key in sorted(self.rows):
            yield {**copy.deepcopy(self.rows[key]), "_id": key}
            if key == self.enumerate_twice:
                yield {**copy.deepcopy(self.rows[key]), "_id": key}

    async def is_empty(self) -> bool:
        return True

    async def upsert(self, data):
        self.writes.append("upsert")
        if self.source:
            raise AssertionError("the source must never be written")
        if self.fail_upsert is not None:
            raise self.fail_upsert
        self.upsert_batches.append(len(data))
        stored = copy.deepcopy(data)
        if self.corrupt_on_write in stored:
            first = next(iter(mkv.TARGET_FIELDS[self.namespace]))
            stored[self.corrupt_on_write][first] = "changed on the way"
        self.rows.update(stored)

    async def delete(self, ids):
        self.writes.append("delete")
        if self.fail_delete is not None:
            raise self.fail_delete
        for key in ids:
            self.rows.pop(key, None)

    async def drop(self):
        self.writes.append("drop")
        if self.drop_status == "success":
            self.rows.clear()
        return {"status": self.drop_status}

    async def index_done_callback(self):
        pass


class FakeDocStatus(FakeKV):
    """``json`` counts like ``JsonDocStatusStorage`` (KeyError on an unknown
    status); ``pg`` counts like ``PGDocStatusStorage`` (any status)."""

    def __init__(self, part, rows=None, *, source=False, flavour="json"):
        super().__init__(part, rows, source=source)
        self.flavour = flavour
        self.vanish: str | None = None

    async def get_status_counts(self):
        if self.flavour == "pg":
            counts: dict[str, int] = {}
            for row in self.rows.values():
                counts[row["status"]] = counts.get(row["status"], 0) + 1
            return counts
        counts = {s.value: 0 for s in DocStatus}
        for row in self.rows.values():
            counts[row["status"]] += 1
        return counts

    async def get_docs_by_statuses(self, statuses, strict=False):
        # Non-strict reads may hide a backend error behind a partial result.
        if not strict:
            raise AssertionError("doc_status must be listed with strict=True")
        wanted = {s.value for s in statuses}
        return {k: object() for k, v in self.rows.items() if v["status"] in wanted}

    async def get_by_ids(self, ids):
        return [
            None if i == self.vanish else copy.deepcopy(self.rows.get(i)) for i in ids
        ]


def make_side(source: bool, rows: dict[str, dict] | None = None) -> dict[str, Any]:
    side = {}
    for part in mkv.PARTS:
        cls = FakeDocStatus if part == mkv.DOC_STATUS else FakeKV
        side[part] = cls(part, (rows or {}).get(part), source=source)
    return side


def full_source() -> dict[str, Any]:
    return make_side(True, {part: rows_for(part) for part in mkv.PARTS})


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "part, row, expected_subset",
    [
        pytest.param(
            "full_docs",
            {"content": None, "file_path": None, "chunk_options": None},
            {"content": "", "file_path": "", "chunk_options": {}, "parse_format": None},
            id="full_docs-null-defaults",
        ),
        pytest.param(
            "text_chunks",
            {**ROW["text_chunks"], "heading": None, "sidecar": None}
            | {"llm_cache_list": ["k"]},
            {"heading": {}, "sidecar": {}, "llm_cache_list": ["k"]},
            id="text_chunks-null-json",
        ),
        pytest.param(
            "doc_status",
            {
                k: v
                for k, v in ROW["doc_status"].items()
                if k not in ("chunks_count", "chunks_list")
            }
            | {"created_at": "2026-12-05T09:20:09+05:30"},
            {
                "chunks_count": -1,
                "chunks_list": [],
                "created_at": "2026-12-05T03:50:09+00:00",
            },
            id="doc_status-defaults-and-utc",
        ),
    ],
)
def test_expected_target_row_applies_the_targets_defaults(part, row, expected_subset):
    """Each default is the one PostgreSQL's upsert or read SQL applies."""
    expected = mkv.expected_target_row(part, row)
    assert {k: expected[k] for k in expected_subset} == expected_subset
    # The projection and the read-back side must name the same fields.
    assert sorted(expected) == sorted(mkv.TARGET_FIELDS[part])


@pytest.mark.parametrize(
    "part, row, message, row_id",
    [
        pytest.param(
            "text_chunks",
            {k: v for k, v in ROW["text_chunks"].items() if k != "tokens"},
            "missing ['tokens']",
            "id-1",
            id="missing-required",
        ),
        pytest.param(
            "doc_status",
            {**ROW["doc_status"], "created_at": "yesterday"},
            "unparseable created_at",
            "id-1",
            id="bad-date-would-become-null",
        ),
        pytest.param(
            "full_docs",
            {**ROW["full_docs"], "content": "a\x00b"},
            "cannot store faithfully",
            "id-1",
            id="nul-in-text",
        ),
        pytest.param(
            "entity_chunks", ["not", "a", "row"], "not a mapping", "id-1", id="list"
        ),
        # Column limits come from postgres_schema.COMMON_TABLES, per table.
        pytest.param(
            "doc_status",
            {**ROW["doc_status"], "content_summary": "s" * 256},
            "content_summary has 256 characters, the column holds 255",
            "id-1",
            id="varchar-too-long",
        ),
        pytest.param(
            "entity_chunks",
            ROW["entity_chunks"],
            "id has 513 characters, the column holds 512",
            "E" * 513,
            id="id-wider-than-its-table",
        ),
        pytest.param(
            "full_docs",
            {**ROW["full_docs"], "file_path": "p" * 1025},
            "file_path has 1025 characters, the column holds 1024",
            "id-1",
            id="file_path-stored-as-doc_name",
        ),
        pytest.param(
            "doc_status",
            {**ROW["doc_status"], "track_id": 7},
            "track_id is not text",
            "id-1",
            id="varchar-not-text",
        ),
        pytest.param(
            "full_docs",
            {**ROW["full_docs"], "content": {"text": "c"}},
            "content is not text",
            "id-1",
            id="text-column-not-text",
        ),
        pytest.param(
            "text_chunks",
            {**ROW["text_chunks"], "heading": ["h1"]},
            "heading is not an object",
            "id-1",
            id="object-read-back-as-empty",
        ),
        pytest.param(
            "chunk_kg_refs",
            {**ROW["chunk_kg_refs"], "relation_pairs": None},
            "relation_pairs is not a list",
            "id-1",
            id="list-read-back-as-empty",
        ),
        pytest.param(
            "full_entities",
            {**ROW["full_entities"], "count": True},
            "count is not an integer",
            "id-1",
            id="int4-bool",
        ),
        pytest.param(
            "text_chunks",
            {**ROW["text_chunks"], "tokens": 2**31},
            "out of int4 range",
            "id-1",
            id="int4-out-of-range",
        ),
    ],
)
def test_validate_part_refuses_rows_the_target_would_reject_or_alter(
    part, row, message, row_id
):
    with pytest.raises(mkv.MigrationDataError, match=message.replace("[", r"\[")):
        mkv.validate_part(part, {row_id: row})
    # The limit is the column's own, not a global one: one character less passes.
    if row_id != "id-1":
        mkv.validate_part(part, {row_id[:-1]: row})


def test_target_fields_name_every_column_postgres_writes():
    """A column PostgreSQL gains must reach TARGET_FIELDS, or the tool drops it
    without reporting it and never compares it."""
    from lightrag.kg import postgres_schema

    columns = {
        part: sorted(
            mkv._PG_COLUMN.get((part, name), name) for name in mkv.TARGET_FIELDS[part]
        )
        for part in mkv.PARTS
    }
    not_payload = {"workspace", "id", "create_time", "update_time"}
    written = {
        part: sorted(
            set(postgres_schema.COMMON_TABLES[table])
            - not_payload
            - postgres_schema._INSERT_OMITTED_COLUMNS.get(table, set())
        )
        for part, table in mkv._PG_TABLE.items()
    }
    assert columns == written


def test_dropped_fields_ignore_bookkeeping():
    row = {**ROW["text_chunks"], "_id": "x", "create_time": 1, "source_id": "c"}
    assert mkv.dropped_fields("text_chunks", row) == ["source_id", "split_part"]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def test_migrate_copies_every_part_in_batches_and_never_writes_the_source():
    sources, targets = full_source(), make_side(False)
    report = run(mkv.migrate_kv(sources, targets, batch_size=2))

    assert report.verified
    for part in mkv.PARTS:
        # Storage-managed timestamps are not sent: the target stamps its own.
        assert targets[part].rows == {
            key: {
                k: v for k, v in row.items() if k not in ("create_time", "update_time")
            }
            for key, row in sources[part].rows.items()
        }
        # 5 rows in batches of 2: the last batch holds one row.
        assert targets[part].upsert_batches == [2, 2, 1]
        assert sources[part].writes == []
    assert report.parts["text_chunks"].dropped_fields == {"split_part": 5}


def test_legacy_status_rows_migrate_as_lightrag_shows_them():
    """New test: no existing one feeds a legacy row (the main copy test
    compares target rows with source rows verbatim). JSON reads a missing or
    empty ``file_path`` as "no-file-path" (PostgreSQL's upsert needs the key),
    and a processed row with ``multimodal_processed`` False as "preprocessed"
    (PostgreSQL has no column for the flag)."""
    sources = full_source()
    status = sources["doc_status"].rows
    del status["doc_status-0"]["file_path"]
    status["doc_status-1"]["file_path"] = ""
    status["doc_status-2"]["file_path"] = None
    status["doc_status-3"]["multimodal_processed"] = False
    status["doc_status-4"]["multimodal_processed"] = True
    before = copy.deepcopy(status)
    targets = make_side(False)

    report = run(mkv.migrate_kv(sources, targets))

    assert report.verified
    written = {k: r["file_path"] for k, r in targets["doc_status"].rows.items()}
    assert written == {
        "doc_status-0": "no-file-path",
        "doc_status-1": "no-file-path",
        "doc_status-2": "no-file-path",
        "doc_status-3": "guido.md",
        "doc_status-4": "guido.md",
    }
    statuses = {k: r["status"] for k, r in targets["doc_status"].rows.items()}
    assert statuses["doc_status-3"] == "preprocessed"
    assert statuses["doc_status-4"] == "processed"
    assert status == before  # the source rows are not mutated
    assert mkv._report_dict(report, "apply")["filled_fields"] == {
        "doc_status": {"file_path": 3, "status": 1}
    }


def test_gate_refuses_a_non_empty_target_part_even_when_is_empty_says_empty():
    sources = full_source()
    targets = make_side(False, {"relation_chunks": rows_for("relation_chunks", 1)})
    with pytest.raises(mkv.MigrationPreconditionError, match="relation_chunks"):
        run(mkv.migrate_kv(sources, targets))
    assert all(t.writes == [] for t in targets.values())


@pytest.mark.parametrize("drop_status", ["success", "error"])
def test_force_empty_target_drops_all_parts_and_requires_explicit_success(
    drop_status,
):
    sources = full_source()
    targets = make_side(False, {"full_docs": {"stale": ROW["full_docs"]}})
    # When the fifth part fails, the four before it are already gone.
    targets["entity_chunks"].drop_status = drop_status
    if drop_status == "success":
        report = run(mkv.migrate_kv(sources, targets, force_empty_target=True))
        assert report.verified and report.dropped_target_slice
        assert "stale" not in targets["full_docs"].rows
    else:
        with pytest.raises(
            mkv.MigrationPreconditionError,
            match=r"failed to drop the target entity_chunks.*already dropped: "
            r"\['full_docs', 'text_chunks', 'full_entities', 'full_relations'\]",
        ):
            run(mkv.migrate_kv(sources, targets, force_empty_target=True))
        assert all("upsert" not in t.writes for t in targets.values())


@pytest.mark.parametrize(
    "failure, delete_fails",
    [
        pytest.param(RuntimeError("injected"), False, id="error"),
        pytest.param(asyncio.CancelledError(), False, id="cancelled"),
        pytest.param(RuntimeError("injected"), True, id="compensation-fails"),
    ],
)
def test_failure_in_the_last_part_removes_every_row_this_run_wrote(
    failure, delete_fails
):
    sources, targets = full_source(), make_side(False)
    targets["doc_status"].fail_upsert = failure
    if delete_fails:
        # Compensation runs doc_status first, full_docs last: only that fails.
        targets["full_docs"].fail_delete = RuntimeError("delete refused")
    expected = (
        asyncio.CancelledError
        if isinstance(failure, asyncio.CancelledError)
        else mkv.MigrationWriteError
    )
    with pytest.raises(expected) as caught:
        run(mkv.migrate_kv(sources, targets))
    # The first six parts were written before the failure.
    assert all("upsert" in targets[p].writes for p in mkv.KV_NAMESPACES)
    left = {p: len(t.rows) for p, t in targets.items() if t.rows}
    if not delete_fails:
        assert left == {}
        if expected is mkv.MigrationWriteError:
            assert caught.value.report.compensated
        return
    # The report is honest about the rows still in the target, and names them.
    assert left == {"full_docs": 5}
    assert "COMPENSATION INCOMPLETE" in str(caught.value)
    out = mkv._report_dict(caught.value.report, "apply")
    assert out["compensated"] is False
    assert "delete refused" in out["compensation_error"]
    assert out["written_ids"]["full_docs"] == sorted(targets["full_docs"].rows)


def test_verification_failure_is_compensated_and_names_the_row():
    sources, targets = full_source(), make_side(False)
    targets["entity_chunks"].corrupt_on_write = "entity_chunks-3"
    with pytest.raises(mkv.MigrationWriteError) as caught:
        run(mkv.migrate_kv(sources, targets))
    report = caught.value.report
    assert report.parts["entity_chunks"].mismatched_ids == ["entity_chunks-3"]
    assert report.compensated and all(t.rows == {} for t in targets.values())


def _unknown_status(flavour):
    def corrupt(sources):
        sources["doc_status"].flavour = flavour
        sources["doc_status"].rows["odd"] = {**ROW["doc_status"], "status": "archived"}

    return corrupt


def _enumerate_twice(sources):
    sources["relation_chunks"].enumerate_twice = "relation_chunks-2"


def _vanish(sources):
    sources["doc_status"].vanish = "doc_status-3"


@pytest.mark.parametrize(
    "corrupt, message",
    [
        pytest.param(
            _unknown_status("json"), "unknown status", id="unknown-status-json"
        ),
        pytest.param(_unknown_status("pg"), "partial listing", id="unknown-status-pg"),
        pytest.param(_enumerate_twice, "enumerated twice", id="kv-id-twice"),
        pytest.param(_vanish, "vanished", id="doc-status-row-vanished"),
    ],
)
def test_an_incomplete_or_inconsistent_source_listing_is_refused(corrupt, message):
    sources = full_source()
    corrupt(sources)
    with pytest.raises(mkv.MigrationDataError, match=message):
        run(mkv.dry_run_migration(sources, make_side(False)))


def test_empty_source_is_refused():
    with pytest.raises(mkv.MigrationPreconditionError, match="no rows"):
        run(mkv.dry_run_migration(make_side(True), make_side(False)))


def test_dry_run_and_verify_write_nothing():
    sources = full_source()
    targets = make_side(False, {"full_docs": {"stale": ROW["full_docs"]}})
    report = run(mkv.dry_run_migration(sources, targets, force_empty_target=True))
    assert report.target_was_non_empty and not report.verified

    migrated = make_side(False, {p: s.rows for p, s in sources.items()})
    # PostgreSQL reads a date back as the same instant in another spelling.
    migrated["doc_status"].rows["doc_status-1"]["created_at"] = (
        "2026-12-05T09:20:09.064197+05:30"
    )
    report = run(mkv.verify_migration(sources, migrated))
    assert report.verified
    migrated["doc_status"].rows["doc_status-0"]["metadata"] = {}
    assert not run(mkv.verify_migration(sources, migrated)).verified
    assert all(t.writes == [] for t in [*targets.values(), *migrated.values()])


# ---------------------------------------------------------------------------
# CLI and workspace guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env, requested, refused",
    [
        pytest.param("wsb", "wsa", True, id="env-names-another"),
        pytest.param("wsa", "wsa", False, id="env-agrees"),
        pytest.param("prod", "", True, id="unnamed-but-env-moves-it"),
        pytest.param("default", "", False, id="unnamed-env-is-the-default"),
        pytest.param("", "wsa", False, id="env-empty"),
        pytest.param(" wsa ", "wsa", False, id="env-padded-like-postgres-strips"),
    ],
)
def test_postgres_workspace_precheck(monkeypatch, env, requested, refused):
    monkeypatch.setenv("POSTGRES_WORKSPACE", env)
    if refused:
        with pytest.raises(mkv.MigrationPreconditionError, match="outranks"):
            mkv._precheck_postgres_workspace(requested)
    else:
        mkv._precheck_postgres_workspace(requested)


def test_postgres_workspace_precheck_reads_config_ini(monkeypatch, tmp_path):
    monkeypatch.delenv("POSTGRES_WORKSPACE")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.ini").write_text("[postgres]\nworkspace = shared\n")
    with pytest.raises(mkv.MigrationPreconditionError, match="config.ini"):
        mkv._precheck_postgres_workspace("wsa")


@pytest.mark.parametrize(
    "requested, resolved, refused",
    [("", "default", False), ("wsa", "wsa", False), ("wsa", "prod", True)],
)
def test_resolved_workspace_backstop(requested, resolved, refused):
    storage = FakeKV("full_docs")
    storage.workspace = resolved
    if refused:
        with pytest.raises(mkv.MigrationPreconditionError, match="resolved"):
            mkv._check_resolved_workspaces(requested, "PGKVStorage", [storage])
    else:
        mkv._check_resolved_workspaces(requested, "PGKVStorage", [storage])


@pytest.mark.parametrize(
    "argv, held, message",
    [
        pytest.param(
            ["--source-backend", "MongoKVStorage"], False, "unsupported", id="pair"
        ),
        pytest.param(["--workspace", "wsa"], True, "already claimed", id="claimed"),
        pytest.param(
            ["--workspace", "../escaped"], False, "Invalid workspace", id="traversal"
        ),
        pytest.param(["--workspace", "wsx"], False, "does not exist", id="typo"),
    ],
)
def test_cli_refuses_before_building_any_storage(
    monkeypatch, tmp_path, capsys, argv, held, message
):
    # The only existing source workspace is "wsa".
    (tmp_path / "rag" / "wsa").mkdir(parents=True)
    from lightrag.exceptions import WorkingDirectoryInUseError
    from lightrag.kg import working_dir_lock

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORKING_DIR", str(tmp_path / "rag"))
    claims: list[str] = []

    def fake_acquire(path):
        claims.append(path)
        if held:
            raise WorkingDirectoryInUseError(f"directory {path!r} is already claimed")

    built: list[str] = []

    async def never_build(backend, _workspace):
        # Recorded as well as raised: the CLI's broad startup handler would
        # otherwise turn the AssertionError into an ordinary error report.
        built.append(backend)
        raise AssertionError("no storage may be built for a refused run")

    monkeypatch.setattr(working_dir_lock, "acquire_working_dir_lock", fake_acquire)
    monkeypatch.setattr(mkv, "_build_parts", never_build)
    with pytest.raises(SystemExit) as exit_info:
        mkv.main(argv)
    assert exit_info.value.code == 1
    assert message in capsys.readouterr().out
    assert built == []
    assert claims == ([str(tmp_path / "rag" / "wsa")] if held else [])
    # A refused run creates nothing: no stray workspace, no lock outside.
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        "rag",
        "rag/wsa",
    ]


@pytest.mark.parametrize(
    ("argv", "env_workspace", "expected"),
    [
        pytest.param([], "my-project", "my_project", id="env-default-sanitized"),
        pytest.param(
            ["--workspace", "my-project"],
            "other-ws",
            "my-project",
            id="explicit-workspace-exact",
        ),
        pytest.param(["--workspace", ""], "my-project", "", id="explicit-empty"),
    ],
)
def test_cli_workspace_default_matches_server_namespace(
    monkeypatch, argv, env_workspace, expected
):
    """The server sanitizes WORKSPACE (my-project -> my_project); env default
    must use the same namespace. An explicit --workspace stays exact."""
    seen: dict[str, str] = {}

    async def capture(args):
        seen["workspace"] = args.workspace
        return 0

    monkeypatch.setattr(mkv, "_async_main", capture)
    monkeypatch.setenv("WORKSPACE", env_workspace)
    mkv.main(argv)
    assert seen == {"workspace": expected}


def test_cli_reserved_env_workspace_reports_json(monkeypatch, capsys):
    monkeypatch.setenv("WORKSPACE", "$meta")
    with pytest.raises(SystemExit) as exit_info:
        mkv.main([])
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "Invalid workspace name" in out
    assert '"error"' in out


def test_cli_reports_a_backend_failure_before_writing_as_json(monkeypatch, tmp_path):
    import json

    from lightrag.kg import working_dir_lock

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORKING_DIR", str(tmp_path / "rag"))
    (tmp_path / "rag" / "ws").mkdir(parents=True)
    monkeypatch.setattr(working_dir_lock, "acquire_working_dir_lock", lambda _p: None)
    monkeypatch.setattr(working_dir_lock, "release_working_dir_lock", lambda _p: None)
    sources, targets = full_source(), make_side(False)

    async def failing_rows(*, page_size=200):
        raise ConnectionError("数据库 went away")
        yield  # pragma: no cover - makes this an async generator

    targets["full_docs"].iter_rows = failing_rows
    sides = iter([sources, targets])

    async def build(_backend, _workspace):
        return next(sides)

    monkeypatch.setattr(mkv, "_build_parts", build)
    # A cp1252 pipe cannot encode the message; the report must still print.
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr("sys.stdout", stdout)
    with pytest.raises(SystemExit) as exit_info:
        mkv.main(["--workspace", "ws", "--apply"])
    assert exit_info.value.code == 1
    report = json.loads(stdout.buffer.getvalue())
    assert report == {
        "mode": "apply",
        "error": "ConnectionError: 数据库 went away",
    }
    assert all(t.writes == [] for t in targets.values())


def test_cli_prints_the_cleanup_report_when_cancelled_mid_write(
    monkeypatch, tmp_path, capsys
):
    """Ctrl-C after writes began still propagates as a cancellation, but only
    after the report names the rows compensation could not remove."""
    import json

    from lightrag.kg import working_dir_lock

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WORKING_DIR", str(tmp_path / "rag"))
    (tmp_path / "rag" / "ws").mkdir(parents=True)
    monkeypatch.setattr(working_dir_lock, "acquire_working_dir_lock", lambda _p: None)
    monkeypatch.setattr(working_dir_lock, "release_working_dir_lock", lambda _p: None)
    sources, targets = full_source(), make_side(False)
    targets["doc_status"].fail_upsert = asyncio.CancelledError()
    targets["full_docs"].fail_delete = RuntimeError("delete refused")
    sides = iter([sources, targets])

    async def build(_backend, _workspace):
        return next(sides)

    monkeypatch.setattr(mkv, "_build_parts", build)
    with pytest.raises(asyncio.CancelledError):
        mkv.main(["--workspace", "ws", "--apply"])
    report = json.loads(capsys.readouterr().out)
    assert report["compensated"] is False
    assert "delete refused" in report["compensation_error"]
    assert report["written_ids"]["full_docs"] == sorted(targets["full_docs"].rows)
