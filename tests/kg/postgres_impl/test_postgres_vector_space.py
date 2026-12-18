"""PostgreSQL refuses a legacy table written in another embedding space.

Each test drives ``setup_table`` / ``initialize`` / ``drop`` against a mocked
``PostgreSQLDB`` -- no running PostgreSQL instance required.

The backend's CONTAINER NAME carries the embedding model (``{base_table}_{folded_model}_{dim}d``), so it
records no provenance marker: a model change lands in a different container by
construction. What it still owes issue #3978 is the other half of the contract:

* the embedding-space refusal is ``VectorSpaceMismatchError`` -- the type
  ``lightrag-rebuild-vdb`` matches on -- and never ``DataMigrationError`` or a
  generic ``RuntimeError``, both of which would make the condition
  indistinguishable from an outage and leave the tool no way to act;
* a refused instance can still serve ``drop()``, because ``drop()`` then
  ``initialize()`` IS the recovery. A refusal raised before the flush lock
  exists wedges the deployment instead of failing closed.

See docs/design/VectorSpaceProvenance.md.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip(
    "asyncpg", reason="asyncpg is required for PostgreSQL storage tests"
)

from lightrag.exceptions import (  # noqa: E402
    DataMigrationError,
    StorageCapabilityError,
    VectorSpaceMismatchError,
)
from lightrag.kg.shared_storage import initialize_share_data  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def _shared_storage():
    """The storages take their data-init and flush locks from shared storage."""
    initialize_share_data(workers=1)


def _embedding_func(dim: int = 768, model_name: str = "test-model") -> EmbeddingFunc:
    async def embed(texts, **kwargs):
        return np.array([[0.1] * dim for _ in texts])

    return EmbeddingFunc(embedding_dim=dim, func=embed, model_name=model_name)


_GLOBAL_CONFIG = {
    "embedding_batch_num": 10,
    "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.8},
}


class TestPostgresVectorSpaceRefusal:
    @staticmethod
    def _db(
        *,
        legacy_table,
        legacy_dim,
        legacy_rows,
        new_table_exists=False,
        target_rows=0,
        in_progress=False,
        target_table="LIGHTRAG_VDB_CHUNKS_test_model_768d",
    ):
        from lightrag.kg.postgres_impl import LEGACY_VECTOR_MIGRATION_STATE_TABLE

        db = AsyncMock()
        # Real default; an auto-created mock breaks _check_vector_index_dimension.
        db.vector_index_type = None
        state = {"legacy_rows": legacy_rows}

        def check_table_exists(name):
            lower = name.lower()
            if lower == LEGACY_VECTOR_MIGRATION_STATE_TABLE.lower():
                return in_progress
            if lower == legacy_table.lower():
                return True
            return new_table_exists and lower == target_table.lower()

        db.check_table_exists = AsyncMock(side_effect=check_table_exists)

        async def query(sql, params=None, multirows=False, **kwargs):
            if "in_progress" in sql:
                return {"in_progress": True} if in_progress else None
            if "pg_attribute" in sql:
                return [{"attname": c} for c in ("id", "workspace", "content_vector")]
            if sql.startswith("WITH guard"):
                return {"batch_rows": 0, "last_id": None, "active": True}
            if "AS cleared" in sql:
                return {"missing": 0, "cleared": 1}
            if "COUNT(*)" in sql:
                if (
                    target_table.lower() != legacy_table.lower()
                    and f"from {target_table.lower()}" in sql.lower()
                ):
                    return {"count": target_rows}
                return {"count": state["legacy_rows"]}
            if "content_vector" in sql:
                return {
                    "content_vector": None if legacy_dim is None else [0.1] * legacy_dim
                }
            return {}

        async def execute(sql, params=None, **kwargs):
            sql_lower = sql.lower()
            if (
                "delete from" in sql_lower
                and f"from {legacy_table.lower()} " in sql_lower
            ):
                state["legacy_rows"] = 0

        db.query = AsyncMock(side_effect=query)
        db.execute = AsyncMock(side_effect=execute)
        db._create_vector_index = AsyncMock()
        tx_cm = MagicMock()
        tx_cm.__aenter__ = AsyncMock(return_value=None)
        tx_cm.__aexit__ = AsyncMock(return_value=False)
        conn = AsyncMock()
        conn.transaction = MagicMock(return_value=tx_cm)
        conn.fetchrow = AsyncMock(return_value=None)
        pool = MagicMock()
        acquire_cm = MagicMock()
        acquire_cm.__aenter__ = AsyncMock(return_value=conn)
        acquire_cm.__aexit__ = AsyncMock(return_value=False)
        pool.acquire.return_value = acquire_cm
        db.pool = pool
        return db

    async def test_legacy_at_another_dimension_raises_the_typed_refusal(self):
        from lightrag.kg.postgres_impl import PGVectorStorage

        db = self._db(
            legacy_table="LIGHTRAG_VDB_CHUNKS", legacy_dim=1536, legacy_rows=100
        )

        with pytest.raises(VectorSpaceMismatchError) as excinfo:
            await PGVectorStorage.setup_table(
                db,
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                workspace="test_ws",
                embedding_dim=768,
                legacy_table_name="LIGHTRAG_VDB_CHUNKS",
                base_table="LIGHTRAG_VDB_CHUNKS",
            )

        error = excinfo.value
        assert not isinstance(error, DataMigrationError)
        assert error.container == "LIGHTRAG_VDB_CHUNKS"
        assert (error.stored_dim, error.expected_dim) == (1536, 768)

    async def test_an_undeclared_embedding_dimension_is_a_schema_error_not_a_refusal(
        self,
    ):
        """A dimension nobody declared is not evidence of a changed space.

        `1536 != None` would raise the typed refusal, which
        ``lightrag-rebuild-vdb`` answers by DROPPING the container -- deleting
        this workspace's legacy rows over a fact nobody reported. Same rule
        Milvus applies on both sides of its own comparison; see "Absent
        evidence never refuses" in docs/design/VectorSpaceProvenance.md.
        """
        from lightrag.kg.postgres_impl import PGVectorStorage

        db = self._db(
            legacy_table="LIGHTRAG_VDB_CHUNKS", legacy_dim=1536, legacy_rows=100
        )

        with pytest.raises(ValueError) as excinfo:
            await PGVectorStorage.setup_table(
                db,
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                workspace="test_ws",
                embedding_dim=None,
                legacy_table_name="LIGHTRAG_VDB_CHUNKS",
                base_table="LIGHTRAG_VDB_CHUNKS",
            )

        error = excinfo.value
        assert not isinstance(error, VectorSpaceMismatchError)
        assert not isinstance(error, DataMigrationError)
        # Raised before the first storage mutation, so nothing was written and
        # no table was probed for a dimension it could not be compared against.
        db.execute.assert_not_awaited()

    @pytest.mark.parametrize(
        (
            "table_name",
            "legacy_dim",
            "target_rows",
            "in_progress",
            "refuses",
            "probes_vector",
        ),
        [
            pytest.param(
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                1536,
                0,
                False,
                True,
                True,
                id="fresh-workspace-existing-target",
            ),
            pytest.param(
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                1536,
                0,
                True,
                True,
                True,
                id="stale-in-progress-marker",
            ),
            pytest.param(
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                1536,
                50,
                False,
                False,
                False,
                id="already-migrated-workspace",
            ),
            pytest.param(
                "LIGHTRAG_VDB_CHUNKS",
                1536,
                0,
                False,
                False,
                False,
                id="no-suffix-same-table",
            ),
            pytest.param(
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                None,
                0,
                False,
                False,
                True,
                id="null-legacy-vector",
            ),
            pytest.param(
                "LIGHTRAG_VDB_CHUNKS_test_model_768d",
                768,
                0,
                False,
                False,
                True,
                id="matching-dim-existing-target",
            ),
        ],
    )
    async def test_an_existing_target_still_refuses_what_it_would_migrate(
        self,
        table_name,
        legacy_dim,
        target_rows,
        in_progress,
        refuses,
        probes_vector,
    ):
        """The refusal does not depend on the target table being newly created.

        A shared target that already exists but holds nothing for this workspace
        (or carries an interrupted-migration marker) migrates legacy rows into
        it, so a legacy table in another embedding space must be refused before
        any migration marker or copy runs. Already-migrated and un-suffixed
        tables return without probing legacy vectors, and a NULL legacy vector
        never refuses.
        """
        from lightrag.kg.postgres_impl import PGVectorStorage

        db = self._db(
            legacy_table="LIGHTRAG_VDB_CHUNKS",
            legacy_dim=legacy_dim,
            legacy_rows=100,
            new_table_exists=True,
            target_rows=target_rows,
            in_progress=in_progress,
            target_table=table_name,
        )

        if refuses:
            with pytest.raises(VectorSpaceMismatchError) as excinfo:
                await PGVectorStorage.setup_table(
                    db,
                    table_name,
                    workspace="test_ws",
                    embedding_dim=768,
                    legacy_table_name="LIGHTRAG_VDB_CHUNKS",
                    base_table="LIGHTRAG_VDB_CHUNKS",
                )

            error = excinfo.value
            assert type(error) is VectorSpaceMismatchError
            assert error.container == "LIGHTRAG_VDB_CHUNKS"
            assert (error.stored_dim, error.expected_dim) == (1536, 768)
            db.execute.assert_not_awaited()
            queries = [call.args[0] for call in db.query.await_args_list if call.args]
            assert not any(
                "WITH guard" in sql or "AS cleared" in sql for sql in queries
            )
        else:
            await PGVectorStorage.setup_table(
                db,
                table_name,
                workspace="test_ws",
                embedding_dim=768,
                legacy_table_name="LIGHTRAG_VDB_CHUNKS",
                base_table="LIGHTRAG_VDB_CHUNKS",
            )
            probed = any(
                call.args and call.args[0].lstrip().startswith("SELECT content_vector")
                for call in db.query.await_args_list
            )
            assert probed is probes_vector
            if legacy_dim == 768:
                assert any(
                    call.args and "WITH guard" in call.args[0]
                    for call in db.query.await_args_list
                )

    @pytest.mark.parametrize(
        "new_table_exists",
        [
            pytest.param(False, id="target-absent"),
            pytest.param(True, id="target-exists"),
        ],
    )
    async def test_a_refused_instance_can_still_be_dropped(self, new_table_exists):
        from lightrag.kg.postgres_impl import PGVectorStorage

        db = self._db(
            legacy_table="LIGHTRAG_VDB_CHUNKS",
            legacy_dim=1536,
            legacy_rows=100,
            new_table_exists=new_table_exists,
        )
        db.workspace = None

        storage = PGVectorStorage(
            namespace="chunks",
            global_config=_GLOBAL_CONFIG,
            embedding_func=_embedding_func(),
            workspace="test_ws",
        )
        with patch(
            "lightrag.kg.postgres_impl.ClientManager.get_client",
            AsyncMock(return_value=db),
        ):
            with pytest.raises(VectorSpaceMismatchError):
                await storage.initialize()

            assert storage._flush_lock is not None
            result = await storage.drop()

            assert result["status"] == "success"
            cleared = [call.args[0] for call in db.execute.await_args_list if call.args]
            assert any("LIGHTRAG_VDB_CHUNKS" in sql for sql in cleared)
            assert any("test_model_768d" in sql for sql in cleared) is new_table_exists

            await storage.initialize()


class TestPostgresVectorEmptinessIsFailLoud:
    """``PGVectorStorage.is_empty()`` must not answer ``True`` from a failed
    read, and the class's two ``is_empty`` methods are opposites on purpose.

    ``PGKVStorage.is_empty()`` catches its transport errors and answers
    ``True`` -- an outage and an empty namespace arrive as the same value --
    which is exactly why the startup gate never takes a SOURCE verdict from it.
    The vector one is the container side, and its ``True`` is what lets a
    baseline be recorded as ``origin=empty``: an error-derived ``True`` there
    would stamp the configured model over vectors nobody probed, and later
    startups would trust that record instead of forcing a probe.
    """

    @staticmethod
    def _storage(db):
        from lightrag.kg.postgres_impl import PGVectorStorage

        storage = PGVectorStorage.__new__(PGVectorStorage)
        storage.workspace = "test_ws"
        storage.namespace = "entities"
        storage.table_name = "LIGHTRAG_VDB_ENTITY_test_model_768d"
        storage.db = db
        storage._pending_vector_docs = {}
        storage._pending_vector_deletes = set()
        storage._flush_lock = asyncio.Lock()
        return storage

    async def test_a_failed_query_propagates_instead_of_reading_as_empty(self):
        db = AsyncMock()
        db.query = AsyncMock(
            side_effect=ConnectionError("server closed the connection")
        )

        with pytest.raises(ConnectionError):
            await self._storage(db).is_empty()

    async def test_a_query_that_returns_no_row_is_also_a_failure(self):
        """``SELECT EXISTS(...)`` always produces one row, so no row means the
        read did not do what it claims -- not that the table is empty."""
        db = AsyncMock()
        db.query = AsyncMock(return_value=None)

        with pytest.raises(RuntimeError, match="returned no row"):
            await self._storage(db).is_empty()

    @pytest.mark.parametrize("has_data,expected", [(False, True), (True, False)])
    async def test_a_successful_read_answers_from_the_row(self, has_data, expected):
        db = AsyncMock()
        db.query = AsyncMock(return_value={"has_data": has_data})

        assert await self._storage(db).is_empty() is expected

    @pytest.mark.parametrize(
        "pending,row,expected",
        [
            (False, {"row_count": 7}, 7),
            (False, None, RuntimeError),
            (True, {"row_count": 7}, StorageCapabilityError),
        ],
        ids=["counts-the-workspace", "no-row-raises", "buffered-write-raises"],
    )
    async def test_exact_count(self, pending, row, expected):
        db = AsyncMock()
        db.query = AsyncMock(return_value=row)
        storage = self._storage(db)
        if pending:
            storage._pending_vector_deletes = {"ent-1"}

        if isinstance(expected, int):
            assert await storage.get_exact_count() == expected
            sql, params = db.query.await_args.args
            assert "WHERE workspace=$1" in sql and params == ["test_ws"]
        else:
            with pytest.raises(expected):
                await storage.get_exact_count()
            assert db.query.await_count == (0 if pending else 1)

    async def test_strict_read_raises_where_get_by_ids_reports_nothing(self):
        db = AsyncMock()
        db.query = AsyncMock(side_effect=ConnectionError("connection reset"))
        storage = self._storage(db)

        assert await storage.get_by_ids(["ent-1"]) == []
        with pytest.raises(ConnectionError):
            await storage.get_by_ids_strict(["ent-1"])

    async def test_a_buffered_upsert_makes_it_non_empty_without_a_query(self):
        db = AsyncMock()
        db.query = AsyncMock(side_effect=AssertionError("must not be reached"))
        storage = self._storage(db)
        storage._pending_vector_docs = {"ent-1": object()}

        assert await storage.is_empty() is False
