"""The per-workspace corpus version record.

The answer cache keys on this token, so its read/write rules are strict: an
absent row is the empty token, a malformed or unreadable row is a failure (not
absence), a write is flushed and read back, and the workspace drop leaves the
token alone.
"""

from __future__ import annotations

import asyncio

import pytest

from lightrag import config_store as cs
from lightrag.exceptions import ConfigurationStorageError

pytestmark = pytest.mark.offline


class _ConfigKV:
    supports_strict_point_reads = True

    def __init__(self, rows=None, *, read_error=None, write_error=None):
        self.rows = dict(rows or {})
        self.pending = {}
        self.calls = []
        self.read_error = read_error
        self.write_error = write_error
        self.during_flush = None

    async def get_by_id_strict(self, key):
        self.calls.append(("read", key))
        if self.read_error is not None:
            raise self.read_error
        return self.rows.get(key)

    async def upsert(self, data):
        self.calls.append(("upsert", tuple(data)))
        if self.write_error is not None:
            raise self.write_error
        self.pending.update(data)

    async def index_done_callback(self):
        self.calls.append(("flush",))
        if self.during_flush is not None:
            await self.during_flush()
        self.rows.update(self.pending)
        self.pending.clear()
        self.calls.append(("flushed",))

    async def drop_pending_index_ops(self):
        self.calls.append(("drop",))
        self.pending.clear()

    async def delete(self, ids):
        for key in ids:
            self.rows.pop(key, None)


def _row(token):
    return cs.make_config_row(
        scope_workspace="ws",
        suffix=cs.CORPUS_VERSION_SUFFIX,
        value={"token": token},
        updated_by="test",
    )


class TestCorpusVersion:
    async def test_an_absent_row_is_the_empty_token(self):
        kv = _ConfigKV()
        assert await cs.read_corpus_version(kv, "") == cs.CORPUS_VERSION_EMPTY
        assert kv.calls == [("read", "$default/corpus_version")]

    async def test_write_moves_the_token_and_flushes_it(self):
        key = cs.corpus_version_key("ws")
        kv = _ConfigKV({key: _row("old")})

        first = await cs.write_corpus_version(kv, "ws", updated_by="writer-a")
        second = await cs.write_corpus_version(kv, "ws", updated_by="writer-b")

        # Random, so two writes never share a token (a constant would pass
        # the first comparison alone).
        assert len({"old", "", first, second}) == 4
        assert kv.rows[key]["value"] == {"token": second}
        assert kv.rows[key]["updated_by"] == "writer-b"
        assert kv.pending == {} and kv.calls.count(("flush",)) == 2
        assert await cs.read_corpus_version(kv, "ws") == second

    @pytest.mark.parametrize("flush", ["lands", "fails", "cancelled"])
    async def test_a_token_being_published_is_unreadable_in_its_own_process(
        self, flush
    ):
        """A buffering backend answers a strict read from its unflushed
        writes. A query reading the token then would file its answer under a
        version no other process sees yet, and which may land AFTER a racing
        writer's: so until the flush ends the read fails (the query bypasses
        the answer cache), for this workspace only, and not afterwards."""
        kv = _ConfigKV({cs.corpus_version_key("other"): _row("theirs")})
        seen = []

        async def read_mid_flush():
            seen.append(await cs.read_corpus_version(kv, "other"))
            with pytest.raises(ConfigurationStorageError, match="not published"):
                await cs.read_corpus_version(kv, "ws")
            seen.append("refused")
            if flush == "fails":
                raise RuntimeError("bulk down")
            if flush == "cancelled":
                raise asyncio.CancelledError

        kv.during_flush = read_mid_flush
        if flush == "lands":
            await cs.write_corpus_version(kv, "ws")
        else:
            with pytest.raises(
                ConfigurationStorageError
                if flush == "fails"
                else asyncio.CancelledError
            ):
                await cs.write_corpus_version(kv, "ws")

        assert seen == ["theirs", "refused"]
        # A cancelled flush leaves no token behind in the buffer: it would be
        # readable here once the guard is gone, and replayed at shutdown.
        assert (("drop",) in kv.calls) is (flush == "cancelled")
        assert flush == "fails" or kv.pending == {}
        kv.during_flush = None
        assert isinstance(await cs.read_corpus_version(kv, "ws"), str)

    async def test_a_racing_writers_token_is_a_moved_version_too(self):
        """Two writers need no lock: whichever token is stored, no earlier
        answer was cached under it. The writer that lost the race must not
        report a failure for a version that did move."""

        class _Overwritten(_ConfigKV):
            async def index_done_callback(self):
                await super().index_done_callback()
                self.rows[cs.corpus_version_key("ws")] = _row("the-other-writer")

        kv = _Overwritten({cs.corpus_version_key("ws"): _row("old")})

        await cs.write_corpus_version(kv, "ws")

        assert await cs.read_corpus_version(kv, "ws") == "the-other-writer"

        # Two writers of THIS process take turns: a buffering backend's
        # flush asks whether anything is still pending, and the other
        # writer's fresh upsert would read as that flush's own failure.
        kv = _ConfigKV()
        second = []

        async def a_second_writer_arrives():
            if not second:
                second.append(asyncio.ensure_future(cs.write_corpus_version(kv, "ws")))
                queued = asyncio.ensure_future(cs.write_corpus_version(kv, "ws"))
                for _ in range(5):
                    await asyncio.sleep(0)
                # Cancelled while it waits its turn, it has buffered nothing:
                # cleaning up here would erase the token being flushed.
                queued.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await queued

        kv.during_flush = a_second_writer_arrives
        first = await cs.write_corpus_version(kv, "ws")
        later = await second[0]

        writes = [call[0] for call in kv.calls if call[0] in ("upsert", "flushed")]
        assert writes == ["upsert", "flushed", "upsert", "flushed"]
        assert first != later
        assert ("drop",) not in kv.calls
        # The lock is bound to this event loop, so it goes with its writers.
        assert cs._corpus_version_publication_locks == {}
        assert await cs.read_corpus_version(kv, "ws") == later

    @pytest.mark.parametrize(
        "row",
        [
            {"schema_version": 2, "value": {"token": "t"}},
            {"schema_version": 1, "value": {"token": 7}},
            {"schema_version": 1, "value": "not a mapping"},
            "not a row",
        ],
    )
    async def test_a_malformed_row_is_unreadable_not_absent(self, row):
        kv = _ConfigKV({cs.corpus_version_key("ws"): row})
        with pytest.raises(ConfigurationStorageError):
            await cs.read_corpus_version(kv, "ws")

    async def test_a_failed_read_is_a_failure_not_the_empty_token(self):
        kv = _ConfigKV(read_error=ConnectionError("down"))
        with pytest.raises(ConfigurationStorageError):
            await cs.read_corpus_version(kv, "ws")

    async def test_the_workspace_drop_leaves_the_token_alone(self):
        key = cs.corpus_version_key("ws")
        kv = _ConfigKV(
            {
                key: _row("keep-me"),
                **{
                    cs.embedding_baseline_key("ws", target): cs.make_config_row(
                        scope_workspace="ws",
                        suffix=cs.embedding_baseline_suffix(target),
                        value={"model": "m", "dim": 1, "origin": "probe"},
                        updated_by="test",
                    )
                    for target in cs.EMBEDDING_TARGETS
                },
            }
        )

        await cs.delete_workspace_configuration(kv, "ws")

        assert await cs.read_corpus_version(kv, "ws") == "keep-me"
        assert set(kv.rows) == {key}


class _Lock:
    """Records that the history line was appended while the lock was held."""

    def __init__(self):
        self.held = False
        self.entered = 0

    async def __aenter__(self):
        self.held = True
        self.entered += 1

    async def __aexit__(self, *exc):
        self.held = False


class _History(list):
    def __init__(self, lock):
        super().__init__()
        self.lock = lock
        self.appended_under_lock = []

    def extend(self, messages):
        self.appended_under_lock.append(self.lock.held)
        super().extend(messages)


class _LostWrite(_ConfigKV):
    """Accepts the write and the flush, and stores nothing."""

    async def index_done_callback(self):
        self.calls.append(("flush",))
        self.pending.clear()


class TestAdvanceCorpusVersion:
    async def test_success_writes_under_the_callers_name_and_stays_quiet(
        self, lightrag_log_records
    ):
        kv = _ConfigKV()
        status = {"history_messages": []}

        moved = await cs.advance_corpus_version(
            kv, "ws", source=cs.UPDATED_BY_DELETE, pipeline_status=status
        )

        assert moved is True
        row = kv.rows[cs.corpus_version_key("ws")]
        assert row["updated_by"] == cs.UPDATED_BY_DELETE and row["value"]["token"]
        assert status["history_messages"] == []
        assert [r for r in lightrag_log_records if r.levelname == "ERROR"] == []

    @pytest.mark.parametrize(
        "kv, detail",
        [
            pytest.param(
                _ConfigKV(write_error=OSError("read-only")), "read-only", id="write"
            ),
            pytest.param(_LostWrite(), "not visible", id="lost-after-flush"),
        ],
    )
    async def test_a_failure_is_reported_with_the_remedy_and_never_raised(
        self, kv, detail, lightrag_log_records
    ):
        """The caller's operation is durable by now, so its outcome must not
        change: the failure goes to the log and to the history clients read."""
        lock = _Lock()
        status = {"history_messages": _History(lock)}

        moved = await cs.advance_corpus_version(
            kv,
            "ws",
            source=cs.UPDATED_BY_INSERT,
            pipeline_status=status,
            pipeline_status_lock=lock,
        )

        assert moved is False
        errors = [
            r.getMessage() for r in lightrag_log_records if r.levelname == "ERROR"
        ]
        assert len(errors) == 1
        assert detail in errors[0] and cs.UPDATED_BY_INSERT in errors[0]
        history = status["history_messages"]
        # The client-visible line names the remedy and not the raw error.
        assert len(history) == 1
        assert "DELETE /documents/query_cache" in history[0]
        assert detail not in history[0]
        assert history.appended_under_lock == [True] and lock.entered == 1
