"""Column widenings of the PostgreSQL schema: the CREATE DDL and the migration
of an existing narrower column.

LIGHTRAG_DOC_FULL.parse_engine must be TEXT (Phase 2): the field may carry an encoded engine-parameter directive
(``mineru(page_range=1-3,language=en)``) longer than the original VARCHAR(32),
so the CREATE DDL uses TEXT and the migration widens an existing VARCHAR(32)
column.  LIGHTRAG_RELATION_CHUNKS.id must hold a relation key of two names at
the entity-name cap.  (A real overflow round-trip against live Postgres is the separate
@pytest.mark.integration test; these mocked assertions cannot run real SQL.)
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from lightrag.kg.postgres_impl import TABLES, PostgreSQLDB


pytestmark = pytest.mark.offline


def test_create_ddl_uses_text_for_parse_engine():
    ddl = TABLES["LIGHTRAG_DOC_FULL"]["ddl"]
    assert "parse_engine TEXT" in ddl
    assert "parse_engine VARCHAR(32)" not in ddl


@pytest.mark.asyncio
async def test_migration_widens_existing_varchar_column_to_text():
    db = PostgreSQLDB.__new__(PostgreSQLDB)  # skip __init__/connection setup

    executed: list[str] = []

    async def fake_query(sql, *args, **kwargs):
        # All columns already present -> ADD COLUMN loop is a no-op; the
        # parse_engine column reports the legacy VARCHAR type so the widening
        # ALTER fires.
        if "information_schema.columns" in sql and "column_name = ANY" in sql:
            return [
                {"column_name": c}
                for c in (
                    "sidecar_location",
                    "parse_format",
                    "content_hash",
                    "process_options",
                    "chunk_options",
                    "parse_engine",
                )
            ]
        if "information_schema.columns" in sql:  # the parse_engine type probe
            return {"data_type": "character varying"}
        return None

    async def fake_execute(sql, *args, **kwargs):
        executed.append(sql)

    db.query = AsyncMock(side_effect=fake_query)
    db.execute = AsyncMock(side_effect=fake_execute)

    await db._migrate_doc_full_add_pipeline_fields()

    assert any("ALTER COLUMN parse_engine TYPE TEXT" in sql for sql in executed), (
        executed
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_length", "altered"), [(512, True), (1024, False)], ids=["512", "1024"]
)
async def test_relation_chunks_id_is_widened_for_two_capped_names(
    stored_length, altered
):
    """A relation tracking key is ``<src><SEP><tgt>``: two names at the 256
    character cap make 517 characters, over the original VARCHAR(512)."""
    assert "id VARCHAR(1024)" in TABLES["LIGHTRAG_RELATION_CHUNKS"]["ddl"]
    db = PostgreSQLDB.__new__(PostgreSQLDB)
    db.check_table_exists = AsyncMock(
        side_effect=lambda table: table == "LIGHTRAG_RELATION_CHUNKS"
    )
    db.query = AsyncMock(
        return_value=[
            {
                "table_name": "lightrag_relation_chunks",
                "column_name": "id",
                "data_type": "character varying",
                "character_maximum_length": stored_length,
                "is_nullable": "NO",
            }
        ]
    )
    db.execute = AsyncMock()

    await db._migrate_field_lengths()

    executed = [" ".join(call.args[0].split()) for call in db.execute.await_args_list]
    expected = "ALTER TABLE LIGHTRAG_RELATION_CHUNKS ALTER COLUMN id TYPE VARCHAR(1024)"
    assert executed == ([expected] if altered else [])


@pytest.mark.asyncio
async def test_migration_skips_alter_when_already_text():
    db = PostgreSQLDB.__new__(PostgreSQLDB)
    executed: list[str] = []

    async def fake_query(sql, *args, **kwargs):
        if "information_schema.columns" in sql and "column_name = ANY" in sql:
            return [
                {"column_name": c}
                for c in (
                    "sidecar_location",
                    "parse_format",
                    "content_hash",
                    "process_options",
                    "chunk_options",
                    "parse_engine",
                )
            ]
        if "information_schema.columns" in sql:
            return {"data_type": "text"}
        return None

    db.query = AsyncMock(side_effect=fake_query)
    db.execute = AsyncMock(side_effect=lambda sql, *a, **k: executed.append(sql))

    await db._migrate_doc_full_add_pipeline_fields()

    assert not any("ALTER COLUMN parse_engine" in sql for sql in executed)
