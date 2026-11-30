"""No-DDL mode separates runtime access from administrative provisioning."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.kg.postgres_impl import TABLES, ClientManager, PostgreSQLDB

pytestmark = pytest.mark.offline


def test_auto_migrate_configuration_precedence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("POSTGRES_AUTO_MIGRATE", raising=False)
    assert ClientManager.get_config()["auto_migrate"] is True
    (tmp_path / "config.ini").write_text("[postgres]\nauto_migrate=no\n")
    assert ClientManager.get_config()["auto_migrate"] is False
    monkeypatch.setenv("POSTGRES_AUTO_MIGRATE", " ON ")
    assert ClientManager.get_config()["auto_migrate"] is True
    monkeypatch.setenv("POSTGRES_AUTO_MIGRATE", "tru")
    with pytest.raises(ValueError, match="POSTGRES_AUTO_MIGRATE"):
        ClientManager.get_config()


_NO_DDL_DOC = "See docs/PostgreSQLNoDDL.md"


@pytest.mark.parametrize(
    ("index_type", "extensions", "error"),
    [
        pytest.param("HNSW", [None], "administrator install pgvector", id="no-vector"),
        pytest.param(
            "HNSW", [{"extversion": ""}], "administrator install pgvector", id="blank"
        ),
        pytest.param(
            "VCHORDRQ",
            [{"extversion": "0.8.7"}, None],
            "administrator install VectorChord",
            id="no-vchord",
        ),
        pytest.param(
            "VCHORDRQ",
            [{"extversion": "0.8.7"}, {"extversion": "0.4.3"}],
            None,
            id="vchord",
        ),
        # The automatic mode's pgvector version gate still applies.
        pytest.param(
            "HNSW_HALFVEC",
            [{"extversion": "0.6.2"}, {"extversion": "0.6.2"}],
            "pgvector >= 0.7.0",
            id="old-halfvec",
        ),
        pytest.param(
            "HNSW_HALFVEC",
            [{"extversion": "0.8.7"}, {"extversion": "0.8.7"}],
            None,
            id="halfvec",
        ),
    ],
)
@pytest.mark.asyncio
async def test_no_ddl_extension_requirements(index_type, extensions, error):
    db = object.__new__(PostgreSQLDB)
    db.auto_migrate = False
    db.vector_index_type = index_type
    db._probe_iterative_scan_support = AsyncMock()
    connection = AsyncMock()
    connection.fetchrow.side_effect = extensions
    if error is None:
        await db.configure_vector_extension(connection)
        db._probe_iterative_scan_support.assert_awaited_once_with(connection)
    else:
        with pytest.raises(RuntimeError, match=error) as raised:
            await db.configure_vector_extension(connection)
        if "administrator" in error:
            # No-DDL refusals point operators at the provisioning guide.
            assert _NO_DDL_DOC in str(raised.value)
        db._probe_iterative_scan_support.assert_not_awaited()
    assert connection.fetchrow.await_count == len(extensions)
    connection.execute.assert_not_awaited()


@pytest.mark.parametrize(
    "failure", [RuntimeError("schema rejected"), asyncio.CancelledError()]
)
@pytest.mark.asyncio
async def test_failed_shared_client_is_closed_and_not_published(monkeypatch, failure):
    db = MagicMock()
    db.initdb = AsyncMock()
    db.check_tables = AsyncMock(side_effect=failure)
    pool = db.pool
    pool.close = AsyncMock()
    db.pool_close_timeout = 1
    initial = {"db": None, "ref_count": 0, "vector_signature": None}
    monkeypatch.setattr(ClientManager, "_instances", dict(initial))
    monkeypatch.setattr("lightrag.kg.postgres_impl.PostgreSQLDB", lambda config: db)
    with pytest.raises(type(failure)):
        await ClientManager.get_client()
    pool.close.assert_awaited_once()
    assert db.pool is None
    assert ClientManager._instances == initial


@pytest.mark.asyncio
async def test_shared_client_rejects_migration_policy_change(monkeypatch):
    monkeypatch.setattr(
        ClientManager,
        "_instances",
        {"db": None, "ref_count": 0, "vector_signature": None},
    )
    db = MagicMock()
    db.initdb = AsyncMock()
    db.check_tables = AsyncMock()
    monkeypatch.setattr("lightrag.kg.postgres_impl.PostgreSQLDB", lambda config: db)
    monkeypatch.setenv("POSTGRES_AUTO_MIGRATE", "true")
    assert await ClientManager.get_client() is db
    monkeypatch.setenv("POSTGRES_AUTO_MIGRATE", "false")
    with pytest.raises(RuntimeError, match="process-wide"):
        await ClientManager.get_client()
    assert ClientManager._instances["ref_count"] == 1
    db.initdb.assert_awaited_once()


@pytest.mark.asyncio
async def test_no_ddl_common_validation_skips_all_migrations(monkeypatch):
    from lightrag.kg import postgres_schema

    validate = AsyncMock()
    monkeypatch.setattr(postgres_schema, "validate_table", validate)
    db = object.__new__(PostgreSQLDB)
    db.auto_migrate = False
    db.query = AsyncMock(return_value=None)
    db.execute = AsyncMock()
    migrations = {}
    for name in dir(PostgreSQLDB):
        if name.startswith(("_migrate_", "_create_")):
            migrations[name] = AsyncMock()
            monkeypatch.setattr(db, name, migrations[name])
    await db.check_tables()
    assert [c.args[1] for c in validate.await_args_list] == list(
        postgres_schema.COMMON_TABLES
    )
    assert [n for n, m in migrations.items() if m.await_count] == []
    db.execute.assert_not_awaited()
    # Every table automatic initialization creates is validated, and the
    # per-column write rules name only catalogued columns.
    catalogued = {**postgres_schema.COMMON_TABLES, **postgres_schema.VECTOR_TABLES}
    assert set(catalogued) == set(TABLES)
    assert set(postgres_schema.COMMON_TABLES).isdisjoint(postgres_schema.VECTOR_TABLES)
    for rules in (
        postgres_schema._NULLABLE_WRITES,
        postgres_schema._INSERT_OMITTED_COLUMNS,
    ):
        assert {
            table: sorted(columns - set(catalogued.get(table, ())))
            for table, columns in rules.items()
        } == {table: [] for table in rules}
    # Unflattened cache keys need an administrator, not a runtime rewrite.
    db.query.return_value = {"?column?": 1}
    with pytest.raises(RuntimeError, match="flattened.*docs/PostgreSQLNoDDL.md"):
        await db.check_tables()
    db.execute.assert_not_awaited()
    # A read failure cannot be misreported as a compatible cache.
    db.query.side_effect = RuntimeError("catalog unavailable")
    with pytest.raises(RuntimeError, match="catalog unavailable"):
        await db.check_tables()


@pytest.mark.asyncio
async def test_no_ddl_reconnect_registers_codec_without_extension_ddl(monkeypatch):
    from tests.kg.postgres_impl.test_postgres_pool_reconnect import make_db
    from pgvector.asyncpg import register_vector

    db = make_db()
    db.auto_migrate = False
    db.enable_vector = True
    db.vector_index_type = "HNSW"
    bootstrap = AsyncMock()
    bootstrap.fetchrow.return_value = {"extversion": "0.8.7"}
    monkeypatch.setattr(
        "lightrag.kg.postgres_impl.asyncpg.connect", AsyncMock(return_value=bootstrap)
    )
    register = AsyncMock(spec=register_vector)
    monkeypatch.setattr("pgvector.asyncpg.register_vector", register)
    physical = AsyncMock()
    physical.get_reset_query = lambda: "RESET ALL"
    pools = []

    async def create_pool(**kwargs):
        await kwargs["init"](physical)
        await kwargs["reset"](physical)
        pool = MagicMock(close=AsyncMock())
        pools.append(pool)
        return pool

    monkeypatch.setattr("lightrag.kg.postgres_impl.asyncpg.create_pool", create_pool)
    await db.initdb()
    await db._reset_pool()
    await db._ensure_pool()
    assert len(pools) == 2
    assert register.await_count == 2
    assert db.iterative_scan_supported is True
    bootstrap.execute.assert_not_awaited()
    assert [c.args[0] for c in physical.execute.await_args_list] == [
        "RESET ALL",
        "RESET ALL",
    ]
    assert bootstrap.close.await_count == 2


@pytest.mark.asyncio
async def test_age_no_ddl_is_rejected_before_opening_client(monkeypatch):
    from lightrag.kg.postgres_impl import PGGraphStorage

    storage = object.__new__(PGGraphStorage)
    storage.db = None
    storage.global_config = {}
    monkeypatch.setenv("POSTGRES_AUTO_MIGRATE", "false")
    get_client = AsyncMock()
    monkeypatch.setattr(ClientManager, "get_client", get_client)
    with pytest.raises(
        ValueError, match="PGTableGraphStorage.*docs/PostgreSQLNoDDL.md"
    ):
        await storage.initialize()
    get_client.assert_not_awaited()


def _vector_snapshot():
    return (
        731,
        {"content_vector": {"typname": "vector", "vector_type": True, "atttypmod": 8}},
        [
            {
                "usable": True,
                "amname": "hnsw",
                "predicate": None,
                "columns": ["content_vector"],
                "opclasses": ["vector_cosine_ops"],
            }
        ],
    )


@pytest.mark.parametrize(
    ("index_type", "part", "key", "value", "error"),
    [
        ("HNSW", "index", "usable", False, "usable nonpartial hnsw"),
        ("HNSW", "index", "amname", "btree", "usable nonpartial hnsw"),
        ("HNSW", "index", "opclasses", ["vector_l2_ops"], "usable nonpartial hnsw"),
        ("HNSW", "index", "predicate", "workspace = 'other'", "nonpartial hnsw"),
        # A physical dimension cannot be repaired by deleting rows: the rebuild
        # tool's drop-and-retry recovery must not be offered for it.
        ("HNSW", "column", "atttypmod", 7, "content_vector.*administrator"),
        ("IVFFLAT", "index", "amname", "ivfflat", None),
        ("VCHORDRQ", "index", "amname", "vchordrq", None),
    ],
)
@pytest.mark.asyncio
async def test_no_ddl_vector_table_definition(
    monkeypatch, index_type, part, key, value, error
):
    from lightrag.exceptions import VectorSpaceMismatchError
    from lightrag.kg import postgres_schema
    from lightrag.kg.postgres_impl import PGVectorStorage

    snapshot = _vector_snapshot()
    target = snapshot[2][0] if part == "index" else snapshot[1]["content_vector"]
    target[key] = value
    validate = AsyncMock(return_value=snapshot)
    monkeypatch.setattr(postgres_schema, "validate_table", validate)
    db = MagicMock(auto_migrate=False, vector_index_type=index_type)
    db.check_table_exists = AsyncMock(return_value=False)
    db.query = AsyncMock(return_value=[])
    db.execute = AsyncMock()
    call = PGVectorStorage.setup_table(
        db, "model_8d", "tenant", 8, "legacy", "LIGHTRAG_VDB_CHUNKS"
    )
    if error is None:
        await call
        db.check_table_exists.assert_awaited_once_with("legacy")
    else:
        with pytest.raises(RuntimeError, match=error) as raised:
            await call
        assert not isinstance(raised.value, VectorSpaceMismatchError)
        assert _NO_DDL_DOC in str(raised.value)
    validate.assert_awaited_once()
    db.execute.assert_not_awaited()


@pytest.mark.parametrize(
    ("source", "target", "marker", "refuses"),
    [
        (True, False, False, True),
        (True, True, True, True),
        (True, True, False, False),
        (False, False, True, False),
    ],
)
@pytest.mark.asyncio
async def test_no_ddl_legacy_migration_respects_accepted_residues(
    monkeypatch, source, target, marker, refuses
):
    from lightrag.kg import postgres_schema
    from lightrag.kg.postgres_impl import PGVectorStorage

    monkeypatch.setattr(
        postgres_schema, "validate_table", AsyncMock(return_value=_vector_snapshot())
    )
    migration = AsyncMock()
    monkeypatch.setattr(PGVectorStorage, "_pg_migrate_workspace_data", migration)
    monkeypatch.setattr(
        "lightrag.kg.postgres_impl._pg_vector_sibling_tables",
        AsyncMock(return_value=[]),
    )
    db = MagicMock(auto_migrate=False, vector_index_type="HNSW")
    db.check_table_exists = AsyncMock(return_value=True)
    responses = [{"relkind": "r", "permitted": True}, {"populated": source}]
    if source:
        responses.append({"populated": target})
        if target:
            responses.append({"in_progress": marker})
    db.query = AsyncMock(side_effect=responses)
    db.execute = AsyncMock()
    call = PGVectorStorage.setup_table(
        db, "model_8d", "tenant", 8, "legacy", "LIGHTRAG_VDB_CHUNKS"
    )
    if refuses:
        with pytest.raises(RuntimeError, match="legacy vector migration.*incomplete"):
            await call
    else:
        await call
    assert db.query.await_count == len(responses)
    migration.assert_not_awaited()
    db.execute.assert_not_awaited()
