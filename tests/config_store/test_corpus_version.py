"""The per-workspace corpus version record.

The answer cache keys on this token, so its read/write rules are strict: an
absent row is the empty token, a malformed or unreadable row is a failure (not
absence), a write is flushed and read back, and the workspace drop leaves the
token alone.
"""

from __future__ import annotations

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
        self.rows.update(self.pending)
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
    def test_the_key_is_workspace_scoped(self):
        assert cs.corpus_version_key("ws") == "ws/corpus_version"
        assert cs.corpus_version_key("") == "$default/corpus_version"

    async def test_an_absent_row_is_the_empty_token(self):
        assert await cs.read_corpus_version(_ConfigKV(), "ws") == (
            cs.CORPUS_VERSION_EMPTY
        )

    async def test_write_moves_the_token_and_flushes_it(self):
        kv = _ConfigKV({cs.corpus_version_key("ws"): _row("old")})

        token = await cs.write_corpus_version(kv, "ws")

        assert token != "old"
        stored = kv.rows[cs.corpus_version_key("ws")]
        assert stored["value"] == {"token": token}
        assert ("flush",) in kv.calls
        assert await cs.read_corpus_version(kv, "ws") == token

    async def test_two_writes_produce_different_tokens(self):
        kv = _ConfigKV()
        first = await cs.write_corpus_version(kv, "ws")
        second = await cs.write_corpus_version(kv, "ws")
        assert first != second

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

    async def test_a_failed_write_raises(self):
        with pytest.raises(ConfigurationStorageError):
            await cs.write_corpus_version(
                _ConfigKV(write_error=OSError("read-only")), "ws"
            )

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
