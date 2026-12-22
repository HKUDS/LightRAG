"""``lightrag-migrate-config``: the seven steps, driven with doubles.

The target's identity row is written first and is the ownership marker; the
anchor moves only after a strict flush and a full verification; a crash at
any step leaves the anchor on the source and a re-run converges the target to
the CURRENT source. See *Offline migration* in
docs/design/ConfigurationStorageContract.md.
"""

from __future__ import annotations

import io
import os
import sys

import pytest

from lightrag import config_anchor as ca
from lightrag import config_store as cs
from lightrag.exceptions import (
    ConfigurationAnchorLockError,
    ConfigurationStorageError,
    CorruptStorageRecordError,
)
from lightrag.kg import anchor_lock as al
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.namespace import SERVER_SCOPE
from lightrag.tools import migrate_config as mc
from tests.config_store.test_config_store import FakeConfigKV

pytestmark = pytest.mark.offline

UUID_A = "3f2b8c1e-6a4d-4e2f-9b7a-1c2d3e4f5a6b"
UUID_B = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
IDENTITY_KEY = "$meta/storage_identity"


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data(workers=1)
    yield
    finalize_share_data()


class Container(FakeConfigKV):
    """A configuration container: rows become visible on flush (the
    OpenSearch shape), deletes and enumeration included, plus the metadata a
    backend adds to every row it returns."""

    def __init__(self, rows=None, *, merge=False, **kwargs):
        super().__init__(rows, **kwargs)
        # Mongo's ``$set`` and OpenSearch's scripted upsert MERGE into an
        # existing document: a field the new row lacks survives the upsert.
        self.merge = merge
        self.iter_error_after: int | None = None
        self.upsert_calls = 0
        self.fail_upsert_at: int | None = None
        self.corrupt_on_flush: dict | None = None

    async def upsert(self, data):
        self.upsert_calls += 1
        if self.fail_upsert_at is not None and self.upsert_calls >= self.fail_upsert_at:
            raise ConnectionError("target went away mid-copy")
        if self.merge and self.visible_on_upsert:
            self.calls.append(("upsert", tuple(data)))
            for key, row in data.items():
                self.visible[key] = {**self.visible.get(key, {}), **row}
            return
        await super().upsert(data)

    async def index_done_callback(self):
        await super().index_done_callback()
        if self.corrupt_on_flush:
            self.visible.update(self.corrupt_on_flush)

    def iter_rows(self, *, page_size=200):
        async def _gen():
            for n, (key, row) in enumerate(list(self.visible.items())):
                if self.iter_error_after is not None and n >= self.iter_error_after:
                    raise ConnectionError("cursor lost")
                if isinstance(row, dict):
                    yield {**row, "_id": key, "create_time": 1, "update_time": 2}
                else:
                    yield row

        return _gen()


class _FailsOnIteration(Container):
    """A source whose ``fail_on_call``-th enumeration loses its cursor."""

    def __init__(self, rows=None, *, fail_on_call, **kwargs):
        super().__init__(rows, **kwargs)
        self.fail_on_call = fail_on_call
        self.iter_calls = 0

    def iter_rows(self, *, page_size=200):
        self.iter_calls += 1
        if self.iter_calls == self.fail_on_call:
            self.iter_error_after = 1
        else:
            self.iter_error_after = None
        return super().iter_rows(page_size=page_size)


class _CommitsThenFails(Container):
    """A target whose first upsert lands and is then reported as failed."""

    def __init__(self, rows=None, **kwargs):
        super().__init__(rows, **kwargs)
        self.fail_after_commit = True

    async def upsert(self, data):
        await super().upsert(data)
        if self.fail_after_commit:
            self.fail_after_commit = False
            await super().index_done_callback()
            raise ConnectionError("connection reset after commit")


class _TurnsMalformed(Container):
    """A source whose ``bad_from_call``-th enumeration yields one damaged row
    (the source changed after the first scan)."""

    def __init__(self, rows=None, *, bad_from_call, **kwargs):
        super().__init__(rows, **kwargs)
        self.bad_from_call = bad_from_call
        self.iter_calls = 0

    def iter_rows(self, *, page_size=200):
        self.iter_calls += 1
        rows = super().iter_rows(page_size=page_size)
        if self.iter_calls < self.bad_from_call:
            return rows

        async def _gen():
            async for row in rows:
                yield row
            yield {"_id": "alpha/embedding/late", "workspace": "alpha"}

        return _gen()


class _CorruptRecord(Container):
    """A backend that names a damaged record while enumerating, as
    ``JsonKVStorage`` does for a non-mapping value."""

    def iter_rows(self, *, page_size=200):
        async def _gen():
            raise CorruptStorageRecordError(
                "config record 'alpha/embedding/entities' is str, not a mapping"
            )
            yield  # pragma: no cover

        return _gen()


def _identity_row(storage_uuid=UUID_A):
    return cs.make_config_row(
        scope_workspace=SERVER_SCOPE,
        suffix=cs.STORAGE_IDENTITY_SUFFIX,
        value={"uuid": storage_uuid},
        updated_by="lightrag.initialize_storages",
    )


def _baseline(workspace, target="entities", model="bge-m3"):
    return {
        cs.embedding_baseline_key(workspace, target): cs.make_config_row(
            scope_workspace=workspace,
            suffix=cs.embedding_baseline_suffix(target),
            value={"model": model, "dim": 1024, "origin": "probe"},
            updated_by="lightrag.initialize_storages",
        )
    }


def _source_rows():
    rows = {IDENTITY_KEY: _identity_row()}
    for ws in ("alpha", "beta"):
        for target in cs.EMBEDDING_TARGETS:
            rows.update(_baseline(ws, target))
    # A server-scope data row under a different, legal suffix spelling is not
    # registrable today, so a hand-built one stands in for slice 2's keys.
    rows["_lightrag_server/embedding.current"] = {
        "schema_version": 1,
        "workspace": "_lightrag_server",
        "updated_at": "2026-09-01T00:00:00+00:00",
        "updated_by": "future",
        "value": {"model": "bge-m3"},
    }
    return rows


def _anchor(tmp_path, backend="PGKVStorage", storage_uuid=UUID_A):
    ca.publish_anchor(
        str(tmp_path),
        ca.StorageAnchor(backend=backend, storage_uuid=storage_uuid),
        replace=False,
    )


def _data(container):
    return {
        k: mc.row_payload(v) for k, v in container.visible.items() if k != IDENTITY_KEY
    }


async def _migrate(
    tmp_path,
    source,
    target,
    *,
    target_backend="MongoKVStorage",
    source_backend="PGKVStorage",
    **kw,
):
    async def _open_source(backend):
        assert backend == source_backend
        return source

    async def _open_target(backend):
        assert backend == target_backend
        return target

    return await mc.migrate_configuration(
        working_dir=str(tmp_path),
        target_backend=target_backend,
        open_source=_open_source,
        open_target=_open_target,
        out=lambda line: None,
        **kw,
    )


class TestTheHappyPath:
    @pytest.mark.parametrize(
        "workspace", ["config_storage_anchor.json", "t:prod", "..."], ids=repr
    )
    async def test_a_database_workspace_name_no_directory_needs_migrates(
        self, tmp_path, workspace
    ):
        """A deployment entirely on database backends may use names a
        workspace directory could not take; between two database backends
        their rows are well formed and move like any other. Only a JSON
        target refuses them (``JsonShardGroup.prepare_target``)."""
        _anchor(tmp_path)
        rows = {IDENTITY_KEY: _identity_row()}
        for target_name in cs.EMBEDDING_TARGETS:
            rows.update(_baseline(workspace, target_name))
        source = Container(rows)
        target = Container()

        result = await _migrate(tmp_path, source, target)

        assert result.switched
        assert _data(target) == _data(source)

    async def test_every_row_moves_and_the_anchor_follows_last(self, tmp_path):
        _anchor(tmp_path)
        source = Container(_source_rows())
        before = {k: dict(v) for k, v in source.visible.items()}
        target = Container()

        result = await _migrate(tmp_path, source, target)

        assert result.switched is True
        assert _data(target) == _data(source)
        assert result.source_scan.scopes == {
            "alpha": 3,
            "beta": 3,
            "_lightrag_server": 1,
        }
        # The same UUID, written by the migration, and the anchor on the target.
        assert target.visible[IDENTITY_KEY]["value"] == {"uuid": UUID_A}
        assert target.visible[IDENTITY_KEY]["updated_by"] == cs.UPDATED_BY_MIGRATE
        assert ca.read_anchor(str(tmp_path)) == ca.StorageAnchor(
            backend="MongoKVStorage", storage_uuid=UUID_A
        )
        # The source is kept, untouched.
        assert source.visible == before
        assert not [c for c in source.calls if c[0] in ("upsert", "delete")]
        # Both were released, and so was the lock.
        assert source.finalized == target.finalized == 1
        al.acquire_anchor_lock_exclusive(str(tmp_path)).release()

    async def test_the_identity_is_written_before_any_data_row(self, tmp_path):
        _anchor(tmp_path)
        target = Container()
        await _migrate(tmp_path, Container(_source_rows()), target)
        upserts = [c[1] for c in target.calls if c[0] == "upsert"]
        assert upserts[0] == (IDENTITY_KEY,)
        first_flush = target.calls.index(("flush",))
        first_data = next(
            i
            for i, c in enumerate(target.calls)
            if c[0] == "upsert" and c[1] != (IDENTITY_KEY,)
        )
        assert first_flush < first_data

    async def test_backend_metadata_is_not_content(self, tmp_path):
        _anchor(tmp_path)
        target = Container()
        await _migrate(tmp_path, Container(_source_rows()), target)
        for key, row in target.visible.items():
            assert "_id" not in row and "create_time" not in row, key

    async def test_a_dry_run_reports_and_writes_nothing(self, tmp_path):
        _anchor(tmp_path)
        before = open(ca.anchor_path(str(tmp_path)), "rb").read()
        source, target = Container(_source_rows()), Container()
        lines: list[str] = []

        async def _src(_):
            return source

        async def _tgt(_):
            return target

        result = await mc.migrate_configuration(
            working_dir=str(tmp_path),
            target_backend="MongoKVStorage",
            open_source=_src,
            open_target=_tgt,
            dry_run=True,
            out=lines.append,
        )
        assert result.switched is False
        assert result.verdict.state == "empty"
        assert target.calls and not _writes(target)
        assert open(ca.anchor_path(str(tmp_path)), "rb").read() == before
        report = "\n".join(lines)
        assert "7 row(s)" in report and "'alpha' (3)" in report
        assert "will claim" in report


def _writes(container):
    return [c for c in container.calls if c[0] in ("upsert", "delete", "flush")]


class TestRefusals:
    async def test_no_anchor_is_nothing_to_migrate(self, tmp_path):
        with pytest.raises(mc.MigrationRefused, match="nothing is bound"):
            await _migrate(tmp_path, Container(), Container())

    async def test_a_same_type_target_is_refused(self, tmp_path):
        _anchor(tmp_path)
        with pytest.raises(mc.MigrationRefused, match="dump/restore"):
            await _migrate(
                tmp_path, Container(), Container(), target_backend="PGKVStorage"
            )

    async def test_an_unadmitted_target_is_refused(self, tmp_path):
        _anchor(tmp_path)
        with pytest.raises(mc.MigrationRefused, match="not a configuration"):
            await _migrate(
                tmp_path, Container(), Container(), target_backend="RedisKVStorage"
            )

    @pytest.mark.parametrize(
        "rows", [{}, {IDENTITY_KEY: _identity_row(UUID_B)}], ids=["none", "other"]
    )
    async def test_a_source_that_is_not_the_anchored_container_is_refused(
        self, tmp_path, rows
    ):
        _anchor(tmp_path)
        target = Container()
        with pytest.raises(mc.MigrationRefused, match="never moved"):
            await _migrate(tmp_path, Container(rows), target)
        assert target.calls == []
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_an_unreadable_source_is_refused(self, tmp_path):
        _anchor(tmp_path)
        with pytest.raises(mc.MigrationRefused, match="restore or reconnect"):
            await _migrate(
                tmp_path, Container(read_error=ConnectionError("down")), Container()
            )
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_an_anchor_moved_since_the_caller_read_it_is_refused(self, tmp_path):
        """The CLI picks the source's connection settings from the anchor it
        read before the lock; a migration that ran in between leaves them
        describing another backend."""
        _anchor(tmp_path, backend="MongoKVStorage")
        source, target = Container(_source_rows()), Container()
        with pytest.raises(mc.MigrationRefused, match="anchor changed"):
            await mc.migrate_configuration(
                working_dir=str(tmp_path),
                target_backend="OpenSearchKVStorage",
                open_source=lambda backend: pytest.fail("opened a source"),
                open_target=lambda backend: pytest.fail("opened a target"),
                expected_anchor=ca.StorageAnchor(
                    backend="PGKVStorage", storage_uuid=UUID_A
                ),
                out=lambda line: None,
            )
        assert source.calls == [] and target.calls == []

    async def test_an_envelope_id_is_refused_for_a_postgresql_target(self, tmp_path):
        """PostgreSQL returns the key as ``id`` on every read: an envelope
        ``id`` stored there could never be read back, nor told apart from the
        mirror on a later migration out of it."""
        _anchor(tmp_path, backend="MongoKVStorage")
        rows = _source_rows()
        key = cs.embedding_baseline_key("alpha", "entities")
        rows[key] = {**rows[key], "id": key}
        target = Container()
        with pytest.raises(mc.MigrationRefused, match="cannot hold"):
            await _migrate(
                tmp_path,
                Container(rows),
                target,
                target_backend="PGKVStorage",
                source_backend="MongoKVStorage",
            )
        assert target.calls == []

    async def test_a_mirrored_id_field_is_refused_for_an_opensearch_target(
        self, tmp_path
    ):
        """OpenSearch writes the key as ``__mirrored_id`` and drops it from
        every read, so a row's own field of that name cannot be stored there."""
        _anchor(tmp_path)
        rows = _source_rows()
        key = cs.embedding_baseline_key("alpha", "entities")
        rows[key] = {**rows[key], "__mirrored_id": "the row's own"}
        target = Container()
        with pytest.raises(mc.MigrationRefused, match="__mirrored_id"):
            await _migrate(
                tmp_path, Container(rows), target, target_backend="OpenSearchKVStorage"
            )
        assert target.calls == []

    async def test_a_malformed_source_row_is_refused_and_listed(self, tmp_path):
        _anchor(tmp_path)
        rows = _source_rows()
        rows["alpha/embedding/entities"] = {"value": "no schema"}
        rows["beta/embedding/chunks"] = "not even a row"
        target = Container()
        with pytest.raises(mc.MigrationRefused) as excinfo:
            await _migrate(tmp_path, Container(rows), target)
        message = str(excinfo.value)
        assert "'alpha/embedding/entities'" in message
        assert "2 row(s)" in message
        assert not _writes(target)

    async def test_a_target_with_another_identity_is_refused(self, tmp_path):
        _anchor(tmp_path)
        target = Container({IDENTITY_KEY: _identity_row(UUID_B), **_baseline("x")})
        with pytest.raises(mc.MigrationRefused, match="another identity"):
            await _migrate(tmp_path, Container(_source_rows()), target)
        assert not _writes(target)

    async def test_a_non_empty_target_without_an_identity_is_refused(self, tmp_path):
        _anchor(tmp_path)
        target = Container(_baseline("someone-else"))
        with pytest.raises(mc.MigrationRefused, match="no identity"):
            await _migrate(tmp_path, Container(_source_rows()), target)
        assert not _writes(target)
        assert "someone-else/embedding/entities" in target.visible

    async def test_a_running_starter_refuses_the_migration(self, tmp_path):
        pytest.importorskip("fcntl")
        _anchor(tmp_path)
        al.acquire_anchor_lock_shared(str(tmp_path))
        try:
            with pytest.raises(ConfigurationAnchorLockError):
                await _migrate(tmp_path, Container(_source_rows()), Container())
        finally:
            al.release_anchor_lock_shared(str(tmp_path))


class TestRowPayload:
    def test_a_key_mirror_is_metadata_only_where_the_backend_adds_it(self):
        """``PGKVStorage`` returns the key as both ``id`` and ``_id``; any
        other backend's ``id`` equal to the key is the row's own."""
        row = {"id": "k", "_id": "k", "create_time": 1, "update_time": 2, "v": 1}
        assert mc.row_payload(row, id_mirror=True) == {"v": 1}
        assert mc.row_payload(row) == {"id": "k", "v": 1}

    async def test_an_id_equal_to_its_key_survives_a_non_pg_source(self, tmp_path):
        _anchor(tmp_path)
        rows = _source_rows()
        key = cs.embedding_baseline_key("alpha", "entities")
        rows[key] = {**rows[key], "id": key}
        target = Container()
        result = await _migrate(tmp_path, Container(rows), target)
        assert result.switched is True
        assert target.visible[key]["id"] == key

    async def test_a_mirrored_id_field_survives_a_non_opensearch_target(self, tmp_path):
        """No admitted backend yields ``__mirrored_id``: a row that carries one
        owns it, and it is copied and verified, not stripped from both sides."""
        _anchor(tmp_path)
        rows = _source_rows()
        key = cs.embedding_baseline_key("alpha", "entities")
        rows[key] = {**rows[key], "__mirrored_id": "the row's own"}
        target = Container()
        result = await _migrate(tmp_path, Container(rows), target)
        assert result.switched is True
        assert target.visible[key]["__mirrored_id"] == "the row's own"

    async def test_a_pg_source_mirror_is_not_copied(self, tmp_path):
        class PGKVStorage(Container):
            def iter_rows(self, *, page_size=200):
                rows = super().iter_rows(page_size=page_size)

                async def _gen():
                    async for row in rows:
                        yield {**row, "id": row["_id"]}

                return _gen()

        _anchor(tmp_path)
        target = Container()
        result = await _migrate(tmp_path, PGKVStorage(_source_rows()), target)
        assert result.switched is True
        assert all("id" not in row for row in target.visible.values())


class TestFailureAndResume:
    async def test_a_pagination_failure_leaves_the_anchor(self, tmp_path):
        _anchor(tmp_path)
        source = Container(_source_rows())
        source.iter_error_after = 3
        with pytest.raises(mc.MigrationRefused, match="enumerate"):
            await _migrate(tmp_path, source, Container())
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_a_copy_that_dies_midway_resumes_on_the_next_run(self, tmp_path):
        _anchor(tmp_path)
        source = Container(_source_rows())
        target = Container()
        target.fail_upsert_at = 2  # the identity lands, the first data batch dies
        with pytest.raises(mc.MigrationFailed):
            await _migrate(tmp_path, source, target, page_size=2)
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"
        assert target.visible[IDENTITY_KEY]["value"] == {"uuid": UUID_A}

        target.fail_upsert_at = None
        result = await _migrate(tmp_path, source, target, page_size=2)
        assert result.verdict.state == "resume"
        assert result.switched is True
        assert _data(target) == _data(source)

    async def test_a_claim_whose_write_landed_but_errored_resumes(self, tmp_path):
        """The server can commit the ownership marker before the client sees
        the connection fail: that is a resumable failure, never a refusal
        (which would mean nothing was written)."""
        _anchor(tmp_path)
        source, target = Container(_source_rows()), _CommitsThenFails()
        with pytest.raises(mc.MigrationFailed, match="claim the target"):
            await _migrate(tmp_path, source, target)
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

        target.fail_after_commit = False
        result = await _migrate(tmp_path, source, target)
        assert result.verdict.state == "resume"
        assert result.switched is True

    async def test_a_source_row_that_turned_bad_after_the_claim_is_a_failure(
        self, tmp_path
    ):
        """Steps 5-6 run after the claim: a row that is damaged by then is a
        resumable failure, never a refusal (which means nothing was written)."""
        _anchor(tmp_path)
        source = _TurnsMalformed(_source_rows(), bad_from_call=2)
        target = Container()
        with pytest.raises(mc.MigrationFailed, match="well-formed"):
            await _migrate(tmp_path, source, target)
        assert target.visible[IDENTITY_KEY]["value"] == {"uuid": UUID_A}
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_a_corrupt_record_is_a_refusal_that_names_it(self, tmp_path):
        """A backend's typed corruption is one damaged row, not a store
        failure: refused before anything is written, the row named."""
        _anchor(tmp_path)
        source = _CorruptRecord(_source_rows())
        target = Container()
        with pytest.raises(mc.MigrationRefused, match="alpha/embedding/entities"):
            await _migrate(tmp_path, source, target)
        assert target.calls == []

    async def test_a_corrupt_row_in_this_migrations_own_target_says_so(self, tmp_path):
        """No complete listing exists past the damaged record, so the claimed
        target cannot be converged automatically; the refusal says that it is
        this migration's residue and safe to clear."""
        _anchor(tmp_path)
        target = _CorruptRecord({IDENTITY_KEY: _identity_row()})
        with pytest.raises(mc.MigrationRefused, match="residue"):
            await _migrate(tmp_path, Container(_source_rows()), target)
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_a_corrupt_row_in_a_foreign_target_is_a_plain_refusal(self, tmp_path):
        _anchor(tmp_path)
        target = _CorruptRecord({IDENTITY_KEY: _identity_row(UUID_B)})
        with pytest.raises(mc.MigrationRefused) as excinfo:
            await _migrate(tmp_path, Container(_source_rows()), target)
        assert "residue" not in str(excinfo.value)

    async def test_a_target_identity_that_turned_bad_after_the_claim_is_a_failure(
        self, tmp_path, monkeypatch
    ):
        """Verification re-reads the target's identity; a malformed one there
        is past the claim, so it is a failure, not a refusal."""
        _anchor(tmp_path)
        real_read = cs.read_storage_identity
        reads = []

        async def _read(config):
            reads.append(config)
            # source, classification, the claim's read-back; the 4th is step 6
            if len(reads) > 3:
                raise ca.ConfigurationIdentityError(
                    "malformed identity", cause=ca.IDENTITY_ANCHOR_UNREADABLE
                )
            return await real_read(config)

        monkeypatch.setattr(cs, "read_storage_identity", _read)
        with pytest.raises(mc.MigrationFailed, match="malformed identity"):
            await _migrate(tmp_path, Container(_source_rows()), Container())
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_the_directory_claims_go_back_before_the_anchor_lock(
        self, tmp_path, monkeypatch
    ):
        _anchor(tmp_path)
        events = []
        real_acquire = mc.acquire_anchor_lock_exclusive

        def _acquire(*args, **kwargs):
            lock = real_acquire(*args, **kwargs)
            real_release = lock.release

            def _release():
                events.append("anchor lock")
                real_release()

            lock.release = _release
            return lock

        monkeypatch.setattr(mc, "acquire_anchor_lock_exclusive", _acquire)
        await _migrate(
            tmp_path,
            Container(_source_rows()),
            Container(),
            release_claims=lambda: events.append("claims"),
        )
        assert events == ["claims", "anchor lock"]

    async def test_a_flush_failure_leaves_the_anchor(self, tmp_path):
        _anchor(tmp_path)
        target = Container(flush_error=OSError("disk full"))
        with pytest.raises(ConfigurationStorageError):
            await _migrate(tmp_path, Container(_source_rows()), target)
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_a_verification_failure_leaves_the_anchor(self, tmp_path):
        _anchor(tmp_path)
        target = Container()
        # The server "lands" a different value than the one written.
        key = cs.embedding_baseline_key("alpha", "entities")
        target.corrupt_on_flush = _baseline("alpha", model="something-else")
        with pytest.raises(mc.MigrationFailed, match="does not match"):
            await _migrate(tmp_path, Container(_source_rows()), target)
        assert key in target.visible
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

    async def test_an_anchor_publish_failure_leaves_the_anchor_and_resumes(
        self, tmp_path, monkeypatch
    ):
        _anchor(tmp_path)
        source, target = Container(_source_rows()), Container()
        real = mc.publish_anchor

        def _fail(*args, **kwargs):
            raise ca.ConfigurationIdentityError(
                "injected", cause=ca.IDENTITY_ANCHOR_WRITE_FAILED
            )

        monkeypatch.setattr(mc, "publish_anchor", _fail)
        with pytest.raises(mc.MigrationFailed, match="could not be switched"):
            await _migrate(tmp_path, source, target)
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"

        monkeypatch.setattr(mc, "publish_anchor", real)
        result = await _migrate(tmp_path, source, target)
        assert result.switched and result.verdict.state == "resume"

    async def test_a_directory_fsync_failure_after_the_replace_is_still_switched(
        self, tmp_path, monkeypatch
    ):
        _anchor(tmp_path)
        real = mc.publish_anchor

        def _landed_then_fsync_failed(working_dir, anchor, *, replace):
            real(working_dir, anchor, replace=replace)
            raise ca.ConfigurationIdentityError(
                "fsync failed", cause=ca.IDENTITY_ANCHOR_WRITE_FAILED
            )

        monkeypatch.setattr(mc, "publish_anchor", _landed_then_fsync_failed)
        result = await _migrate(tmp_path, Container(_source_rows()), Container())
        assert result.switched is True
        assert ca.read_anchor(str(tmp_path)).backend == "MongoKVStorage"

    async def test_a_source_lost_during_the_copy_is_a_resumable_failure(self, tmp_path):
        """The copy re-enumerates the source after the first scan passed and
        the target was claimed: a cursor lost there is a migration failure
        (anchor unchanged, re-run resumes), never a raw backend error."""
        _anchor(tmp_path)
        source = _FailsOnIteration(_source_rows(), fail_on_call=2)
        target = Container()
        with pytest.raises(mc.MigrationFailed, match="during the copy"):
            await _migrate(tmp_path, source, target)
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"
        assert target.visible[IDENTITY_KEY]["value"] == {"uuid": UUID_A}

    async def test_an_anchor_that_cannot_be_read_back_is_indeterminate(
        self, tmp_path, monkeypatch
    ):
        """The replace may have landed before the error: with no read-back
        the outcome is reported as unknown, never as "anchor unchanged"."""
        _anchor(tmp_path)
        real = mc.publish_anchor
        real_read = mc.read_anchor
        published = []

        def _landed_then_failed(working_dir, anchor, *, replace):
            real(working_dir, anchor, replace=replace)
            published.append(anchor)
            raise ca.ConfigurationIdentityError(
                "fsync failed", cause=ca.IDENTITY_ANCHOR_WRITE_FAILED
            )

        def _unreadable(working_dir):
            # Step 1's read passes; only the read-back after the switch fails.
            if not published:
                return real_read(working_dir)
            raise ca.ConfigurationIdentityError(
                "EIO", cause=ca.IDENTITY_ANCHOR_UNREADABLE
            )

        monkeypatch.setattr(mc, "publish_anchor", _landed_then_failed)
        monkeypatch.setattr(mc, "read_anchor", _unreadable)
        with pytest.raises(mc.MigrationIndeterminate):
            await _migrate(tmp_path, Container(_source_rows()), Container())
        monkeypatch.undo()
        assert ca.read_anchor(str(tmp_path)).backend == "MongoKVStorage"

    async def test_a_source_that_changed_between_attempts_is_converged(self, tmp_path):
        _anchor(tmp_path)
        # Writes land as they are made, so the failed attempt leaves rows.
        source = Container(_source_rows())
        target = Container(visible_on_upsert=True, merge=True)
        target.fail_upsert_at = 3
        with pytest.raises(mc.MigrationFailed):
            await _migrate(tmp_path, source, target, page_size=2)
        target.fail_upsert_at = None

        # Between attempts: a row the target already copied is removed from
        # the source, one is changed, one is added -- and another copied row
        # carries a stale field from the first attempt.
        copied = [k for k in target.visible if k != IDENTITY_KEY]
        assert len(copied) == 2
        del source.visible[copied[0]]
        target.visible[copied[1]] = {**target.visible[copied[1]], "leftover": 1}
        source.visible.update(_baseline("alpha", "relationships", model="changed"))
        source.visible.update(_baseline("gamma"))

        result = await _migrate(tmp_path, source, target, page_size=2)
        assert result.switched is True
        assert _data(target) == _data(source)
        assert copied[0] not in target.visible
        assert result.deleted >= 2

    async def test_a_stale_copy_from_an_earlier_migration_is_reconciled(self, tmp_path):
        """PG -> Mongo, later Mongo -> OpenSearch, later OpenSearch -> Mongo:
        the old Mongo copy holds the same identity and is converged."""
        _anchor(tmp_path)
        old_copy = {IDENTITY_KEY: _identity_row(), **_baseline("alpha", model="old")}
        old_copy.update(_baseline("retired"))
        target = Container(old_copy)
        source = Container(_source_rows())
        result = await _migrate(tmp_path, source, target)
        assert result.verdict.state == "resume"
        assert _data(target) == _data(source)
        assert "retired/embedding/entities" not in target.visible


class TestEnvironments:
    def test_disjoint_connections_are_merged_per_side(self, tmp_path):
        overlay = mc.resolve_environments(
            source_backend="PGKVStorage",
            target_backend="MongoKVStorage",
            source_env={"POSTGRES_HOST": "old-db", "LLM_MODEL": "a"},
            target_env={"MONGO_URI": "mongodb://new", "LLM_MODEL": "b"},
            current={"WORKING_DIR": str(tmp_path)},
        )
        assert overlay == {"POSTGRES_HOST": "old-db", "MONGO_URI": "mongodb://new"}

    def test_a_conflicting_variable_either_backend_reads_is_refused(self, tmp_path):
        with pytest.raises(mc.MigrationRefused, match="POSTGRES_HOST"):
            mc.resolve_environments(
                source_backend="PGKVStorage",
                target_backend="MongoKVStorage",
                source_env={"POSTGRES_HOST": "a"},
                target_env={"POSTGRES_HOST": "b"},
                current={"WORKING_DIR": str(tmp_path)},
            )

    def test_an_irrelevant_difference_is_not_a_conflict(self, tmp_path):
        mc.resolve_environments(
            source_backend="PGKVStorage",
            target_backend="MongoKVStorage",
            source_env={"LLM_MODEL": "a"},
            target_env={"LLM_MODEL": "b"},
            current={"WORKING_DIR": str(tmp_path)},
        )

    # The source side is driven by test_an_env_file_with_an_empty_working_dir_is_compared_too.
    @pytest.mark.parametrize("side", ["target_env"])
    def test_another_working_dir_is_refused(self, tmp_path, side):
        envs = {"source_env": {}, "target_env": {}}
        envs[side] = {"WORKING_DIR": str(tmp_path / "other")}
        with pytest.raises(mc.MigrationRefused, match="WORKING_DIR"):
            mc.resolve_environments(
                source_backend="PGKVStorage",
                target_backend="MongoKVStorage",
                current={"WORKING_DIR": str(tmp_path)},
                **envs,
            )

    def test_the_same_working_dir_spelled_differently_passes(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path.parent)
        mc.resolve_environments(
            source_backend="PGKVStorage",
            target_backend="JsonKVStorage",
            source_env={"WORKING_DIR": tmp_path.name},
            target_env={},
            current={"WORKING_DIR": str(tmp_path)},
        )

    def test_an_empty_working_dir_is_the_start_directory(self, tmp_path, monkeypatch):
        """``WORKING_DIR=`` is the server's start directory, not the
        default: the tool must look for the anchor where that server did."""
        monkeypatch.chdir(tmp_path)
        assert mc.resolve_working_dir({"WORKING_DIR": ""}) == str(tmp_path)
        assert mc.resolve_working_dir({}) == os.path.abspath(mc.DEFAULT_WORKING_DIR)

    def test_an_env_file_with_an_empty_working_dir_is_compared_too(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(mc.MigrationRefused, match="WORKING_DIR"):
            mc.resolve_environments(
                source_backend="PGKVStorage",
                target_backend="MongoKVStorage",
                source_env={"WORKING_DIR": ""},
                target_env={},
                current={"WORKING_DIR": str(tmp_path / "rag_storage")},
            )


async def _register_json_workspace(working_dir, workspace, rows=None):
    """Register ``workspace`` in the JSON configuration group as a server
    start does (``bind_configuration_identity`` on its real snapshot), seed
    ``rows`` into that snapshot, and close it."""
    from lightrag.kg.json_kv_impl import JsonKVStorage

    storage = cs.create_configuration_storage(
        JsonKVStorage,
        global_config={"working_dir": str(working_dir), "workspace": workspace},
        embedding_func=None,
    )
    await storage.initialize()
    try:
        await cs.bind_configuration_identity(
            storage,
            working_dir=str(working_dir),
            backend="JsonKVStorage",
            container="json",
            workspace=workspace,
        )
        if rows:
            await storage.upsert(dict(rows))
            await cs.flush_configuration_storage(storage, "seed")
    finally:
        await storage.finalize()


class TestEndToEndOnJson:
    async def test_json_to_a_server_backend_and_the_next_start_passes(
        self, tmp_path, monkeypatch
    ):
        """A real JSON group -- two workspaces registered by real starts --
        opened as the source by the tool's own opener; the target stands in
        for a server backend. The target receives every member's rows and one
        identity, never the JSON owner rows. After the switch, a start with the
        target explicitly selected is judged by the target's identity."""
        from lightrag.config_shards import json_config_dir, json_config_path
        from lightrag.kg.working_dir_lock import holds_working_dir_lock

        seeded = {"alpha": _baseline("alpha"), "beta": _baseline("beta")}
        for workspace, rows in seeded.items():
            await _register_json_workspace(tmp_path, workspace, rows)
        anchor = ca.read_anchor(str(tmp_path))
        assert anchor.members == ("alpha", "beta")
        storage_uuid = anchor.storage_uuid
        target = Container()
        claims: list[str] = []

        async def _tgt(backend):
            return target

        result = await mc.migrate_configuration(
            working_dir=str(tmp_path),
            target_backend="MongoKVStorage",
            open_source=mc._opener(str(tmp_path), claims, source=True),
            open_target=_tgt,
            out=lambda line: None,
            release_claims=lambda: mc._release_claims(claims),
        )
        assert result.switched
        assert _data(target) == {
            k: mc.row_payload(v)
            for k, v in {**seeded["alpha"], **seeded["beta"]}.items()
        }
        assert target.visible[IDENTITY_KEY]["value"] == {"uuid": storage_uuid}
        assert cs.json_shard_owner_key() not in target.visible
        # The JSON source is kept, and its claims were handed back.
        for workspace in ("alpha", "beta"):
            assert os.path.exists(json_config_path(str(tmp_path), workspace))
            assert not holds_working_dir_lock(json_config_dir(str(tmp_path), workspace))
        assert ca.read_anchor(str(tmp_path)) == ca.StorageAnchor(
            backend="MongoKVStorage", storage_uuid=storage_uuid
        )
        # A start that did NOT set the target explicitly is refused by type...
        with pytest.raises(ca.ConfigurationIdentityError) as excinfo:
            cs.preflight_configuration_anchor(
                working_dir=str(tmp_path), backend="JsonKVStorage", container="json"
            )
        assert excinfo.value.cause == ca.IDENTITY_BACKEND_MISMATCH
        # ...and one that did is verified against the migrated container.
        binding = await cs.bind_configuration_identity(
            target,
            working_dir=str(tmp_path),
            backend="MongoKVStorage",
            container="mongo",
        )
        assert binding.action == "verified"


class TestCommandLine:
    """``async_main``: the refusals and the switch as the operator sees them.
    The storages are the doubles above, behind the tool's own opener."""

    def _wire(self, monkeypatch, source, target):
        source_storage, target_storage = source, target

        def _opener(working_dir, claims, *, source):
            async def _open(backend):
                return source_storage if backend == "PGKVStorage" else target_storage

            return _open

        monkeypatch.setattr(mc, "_opener", _opener)

    async def test_a_reserved_workspace_is_refused_with_exit_1(
        self, monkeypatch, capsys
    ):
        """``WORKSPACE=$prod`` refuses through the server's own rule; the
        tool reports it like every other refusal, never as a traceback."""
        _anchor(os.environ["WORKING_DIR"])
        target = Container()
        self._wire(monkeypatch, Container(_source_rows()), target)
        monkeypatch.setenv("WORKSPACE", "$prod")

        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        out = capsys.readouterr().out
        assert code == 1
        assert "Refused: WORKSPACE:" in out and "reserved" in out
        assert target.calls == []

    async def test_no_anchor_is_refused_with_exit_1(self, capsys):
        assert await mc.async_main(["--target-backend", "MongoKVStorage"]) == 1
        assert "nothing is bound" in capsys.readouterr().out

    async def test_an_empty_working_dir_finds_the_anchor_in_the_start_directory(
        self, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("WORKING_DIR", "")
        _anchor(str(tmp_path))
        self._wire(monkeypatch, Container(_source_rows()), Container())
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        assert code == 0, capsys.readouterr().out
        assert ca.read_anchor(str(tmp_path)).backend == "MongoKVStorage"

    async def test_a_migration_prints_the_next_step_and_exits_0(
        self, monkeypatch, capsys
    ):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        target = Container()
        self._wire(monkeypatch, Container(_source_rows()), target)
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        out = capsys.readouterr().out
        assert code == 0
        assert "Switched" in out
        assert "LIGHTRAG_CONFIG_STORAGE=MongoKVStorage" in out
        assert "kept" in out
        assert ca.read_anchor(working_dir).backend == "MongoKVStorage"

    def test_main_reports_the_switch_on_stdout_that_cannot_encode_status_marks(
        self, monkeypatch, tmp_path
    ):
        """A cp1252 pipe (Windows output redirected to a file) cannot encode
        the status marks. The first one used to raise after the anchor had
        switched, so a finished migration exited 1 without its next step.
        ``test_a_migration_prints_the_next_step_and_exits_0`` cannot take the
        case: it awaits ``async_main``, and ``main`` starts its own event loop."""
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        self._wire(monkeypatch, Container(_source_rows()), Container())
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(mc, "setup_logger", lambda *args, **kwargs: None)
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
        monkeypatch.setattr(sys, "stdout", stdout)
        # --assume-exclusive is how the command runs on Windows, which has no
        # shared file lock; where the lock is available it changes nothing.
        argv = ["--target-backend", "MongoKVStorage", "--yes", "--assume-exclusive"]
        monkeypatch.setattr(sys, "argv", ["lightrag-migrate-config", *argv])

        with pytest.raises(SystemExit) as excinfo:
            mc.main()

        output = stdout.buffer.getvalue().decode("cp1252")
        assert excinfo.value.code == 0
        assert "\\u2713 Switched" in output
        assert "LIGHTRAG_CONFIG_STORAGE=MongoKVStorage" in output
        assert ca.read_anchor(working_dir).backend == "MongoKVStorage"

    async def test_declining_the_prompt_writes_nothing(self, monkeypatch, capsys):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        target = Container()
        self._wire(monkeypatch, Container(_source_rows()), target)
        monkeypatch.setattr("builtins.input", lambda prompt="": "no")
        assert await mc.async_main(["--target-backend", "MongoKVStorage"]) == 0
        assert "nothing was written" in capsys.readouterr().out
        # The read-only preview classifies the target; nothing is written.
        assert [call for call in target.calls if call[0] != "read"] == []
        assert ca.read_anchor(working_dir).backend == "PGKVStorage"

    async def test_the_whole_inventory_is_shown_before_the_prompt(
        self, monkeypatch, capsys
    ):
        """The operator confirms the list of every workspace that moves, not
        only this server's WORKSPACE."""
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        # Without the hand-built stand-in for a future server key: an
        # unregistered key is classified by its ``workspace`` field, so it
        # would be listed as the tenant ``_lightrag_server``.
        rows = {
            k: v
            for k, v in _source_rows().items()
            if not k.endswith("embedding.current")
        }
        self._wire(monkeypatch, Container(rows), Container())
        monkeypatch.setenv("WORKSPACE", "alpha")
        seen_before_prompt: list[str] = []

        def _answer(prompt=""):
            seen_before_prompt.append(capsys.readouterr().out)
            return "no"

        monkeypatch.setattr("builtins.input", _answer)
        assert await mc.async_main(["--target-backend", "MongoKVStorage"]) == 0
        shown = seen_before_prompt[0]
        assert "the WHOLE configuration container moves" in shown
        assert "-- not only this server's WORKSPACE ('alpha')" in shown
        assert "Workspaces to migrate (2): 'alpha', 'beta'" in shown
        assert "not only this server's" in shown.split("Workspaces to migrate")[1]

    async def test_a_failure_says_the_anchor_is_unchanged(self, monkeypatch, capsys):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        target = Container(flush_error=OSError("disk full"))
        self._wire(monkeypatch, Container(_source_rows()), target)
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        assert code == 1
        assert "anchor is unchanged" in capsys.readouterr().out

    async def test_a_copy_time_source_failure_is_reported_not_raised(
        self, monkeypatch, capsys
    ):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        source = _FailsOnIteration(_source_rows(), fail_on_call=2)
        self._wire(monkeypatch, source, Container())
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        assert code == 1
        assert "anchor is unchanged" in capsys.readouterr().out

    async def test_an_indeterminate_switch_does_not_claim_the_anchor_is_unchanged(
        self, monkeypatch, capsys
    ):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        self._wire(monkeypatch, Container(_source_rows()), Container())

        async def _indeterminate(**kwargs):
            raise mc.MigrationIndeterminate("injected")

        monkeypatch.setattr(mc, "migrate_configuration", _indeterminate)
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        out = capsys.readouterr().out
        assert code == 1
        assert "Outcome unknown" in out
        assert "anchor is unchanged" not in out

    async def test_the_next_step_names_the_target_settings_to_persist(
        self, tmp_path, monkeypatch, capsys
    ):
        """A connection given by --target-env lives in this process only; the
        operator must be told to carry it over, by name, never by value."""
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        monkeypatch.delenv("MONGO_URI", raising=False)
        (tmp_path / "t.env").write_text(
            "MONGO_URI=mongodb://secret@target\nPOSTGRES_HOST=ignored\n"
        )
        self._wire(monkeypatch, Container(_source_rows()), Container())
        code = await mc.async_main(
            [
                "--target-backend",
                "MongoKVStorage",
                "--target-env",
                str(tmp_path / "t.env"),
                "--yes",
            ]
        )
        out = capsys.readouterr().out
        assert code == 0
        assert "MONGO_URI" in out
        assert "secret" not in out
        assert "POSTGRES_HOST" not in out

    async def test_a_failed_claim_is_reported_as_a_failure_not_a_refusal(
        self, monkeypatch, capsys
    ):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        self._wire(monkeypatch, Container(_source_rows()), _CommitsThenFails())
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        out = capsys.readouterr().out
        assert code == 1
        assert "Migration failed" in out and "Re-run to resume" in out
        assert "Refused" not in out

    async def test_a_newly_damaged_source_row_is_not_reported_as_refused(
        self, monkeypatch, capsys
    ):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        source = _TurnsMalformed(_source_rows(), bad_from_call=2)
        self._wire(monkeypatch, source, Container())
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        out = capsys.readouterr().out
        assert code == 1
        assert "Migration failed" in out and "Refused" not in out

    async def test_an_unreadable_source_is_not_reported_as_still_working(
        self, monkeypatch, capsys
    ):
        working_dir = os.environ["WORKING_DIR"]
        _anchor(working_dir)
        self._wire(
            monkeypatch, Container(read_error=ConnectionError("down")), Container()
        )
        code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
        out = capsys.readouterr().out
        assert code == 1
        assert "Refused" in out and "restore or reconnect" in out
        assert "still works on the source" not in out

    async def test_conflicting_env_files_are_refused(self, tmp_path, capsys):
        _anchor(os.environ["WORKING_DIR"])
        (tmp_path / "a.env").write_text("POSTGRES_HOST=a\n")
        (tmp_path / "b.env").write_text("POSTGRES_HOST=b\n")
        code = await mc.async_main(
            [
                "--target-backend",
                "MongoKVStorage",
                "--source-env",
                str(tmp_path / "a.env"),
                "--target-env",
                str(tmp_path / "b.env"),
                "--dry-run",
            ]
        )
        assert code == 1
        assert "POSTGRES_HOST" in capsys.readouterr().out


async def test_the_cli_opens_a_real_json_source_through_its_own_opener(
    monkeypatch, capsys
):
    """The tool's own opener on a real JSON source group (each member's
    snapshot directory claimed and handed back), with the server backend
    stood in for by a class behind the factory."""
    from lightrag.config_shards import json_config_dir
    from lightrag.kg import factory
    from lightrag.kg.working_dir_lock import holds_working_dir_lock

    working_dir = os.environ["WORKING_DIR"]
    seeded = _baseline("alpha")
    await _register_json_workspace(working_dir, "alpha", seeded)
    finalize_share_data()

    target = Container()

    class _TargetStorage:
        def __new__(cls, **kwargs):
            target.workspace = kwargs["workspace"]
            target.initialize = _noop
            return target

    async def _noop():
        return None

    real = factory.get_storage_class
    monkeypatch.setattr(
        factory,
        "get_storage_class",
        lambda name: _TargetStorage if name == "MongoKVStorage" else real(name),
    )
    code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
    assert code == 0, capsys.readouterr().out
    assert _data(target) == {k: mc.row_payload(v) for k, v in seeded.items()}
    assert ca.read_anchor(working_dir).backend == "MongoKVStorage"
    assert not holds_working_dir_lock(json_config_dir(working_dir, "alpha"))
    initialize_share_data(workers=1)


async def test_a_storage_that_fails_to_open_is_closed_and_reported(monkeypatch, capsys):
    """The opener's own failure path: the half-opened storage is finalized
    (a client acquired before the failure must not leak), and the operator
    gets a migration failure, not a traceback."""
    from lightrag.kg import factory

    working_dir = os.environ["WORKING_DIR"]
    _anchor(working_dir)
    finalized = []

    class _Unreachable:
        def __init__(self, **kwargs):
            self.workspace = kwargs["workspace"]

        async def initialize(self):
            raise ConnectionError("connection refused")

        async def finalize(self):
            finalized.append(True)

    monkeypatch.setattr(factory, "get_storage_class", lambda name: _Unreachable)
    code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
    out = capsys.readouterr().out
    assert code == 1
    assert "could not open the PGKVStorage configuration storage" in out
    # The source is what failed to open: the pre-claim refusal.
    assert "Nothing was written" in out and "restore or reconnect" in out
    assert finalized == [True]


async def test_a_backend_that_cannot_be_constructed_is_reported(monkeypatch, capsys):
    """A driver that is missing, or an environment value the constructor
    rejects, fails before anything is open: a migration failure, not a
    traceback."""
    from lightrag.kg import factory

    working_dir = os.environ["WORKING_DIR"]
    _anchor(working_dir)

    class _RejectsItsEnvironment:
        def __init__(self, **kwargs):
            raise ValueError("MONGO_UPSERT_MAX_PAYLOAD_BYTES must be an integer")

    monkeypatch.setattr(
        factory, "get_storage_class", lambda name: _RejectsItsEnvironment
    )
    code = await mc.async_main(["--target-backend", "MongoKVStorage", "--yes"])
    out = capsys.readouterr().out
    assert code == 1
    assert "could not create the PGKVStorage configuration storage" in out
    # The source is what failed to open: the pre-claim refusal.
    assert "Nothing was written" in out and "restore or reconnect" in out


@pytest.mark.parametrize("workspace", ["", "default", "meta", "_lightrag_server"])
def test_migration_envelopes_distinguish_metadata_from_business(workspace):
    rows = cs.json_shard_metadata_rows(workspace, UUID_A, updated_by="test")
    for key, row in rows.items():
        assert mc.is_well_formed(row, key=key)
        assert not mc.is_well_formed({**row, "workspace": workspace}, key=key)
    suffix = cs.embedding_baseline_suffix("entities")
    key = cs.config_key(workspace, suffix)
    row = cs.make_config_row(
        scope_workspace=workspace, suffix=suffix, value={}, updated_by="test"
    )
    assert mc.is_well_formed(row, key=key)
    del row["workspace"]
    assert not mc.is_well_formed(row, key=key)
