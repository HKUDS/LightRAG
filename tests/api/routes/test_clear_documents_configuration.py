"""``/documents`` DELETE (clear all) and the workspace's configuration records.

The records go LAST, and only when every data drop succeeded: *data gone,
configuration remains* is loud and recoverable, *configuration gone, data
remains* lets the next startup adopt a wrong baseline over surviving vectors.
So a partial drop keeps all three records rather than deleting "the ones for
the parts that did drop". Scenarios 13 and 14 in
docs/design/ConfigurationStorageContract.md.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from uuid import uuid4

import pytest

from lightrag import config_store as cs

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

DocumentManager = _document_routes.DocumentManager
create_document_routes = _document_routes.create_document_routes

pytestmark = pytest.mark.offline


_TOKEN_BEFORE_CLEAR = "token-before-clear"


class _NoopStorage:
    namespace = "noop"

    async def drop(self):
        return {"status": "success", "message": "data dropped"}


class _FailingStorage:
    namespace = "failing"

    async def drop(self):
        return {"status": "error", "message": "backend refused the drop"}


class _CancelledStorage:
    """A drop whose task is cancelled while the others run.

    ``asyncio.gather(..., return_exceptions=True)`` hands such a child back as
    a ``CancelledError`` OBJECT in the results list, not as a raise -- and that
    inherits from ``BaseException``, not ``Exception``.
    """

    namespace = "cancelled"

    async def drop(self):
        task = asyncio.current_task()
        assert task is not None
        task.cancel()
        await asyncio.sleep(0)
        raise AssertionError("the drop was expected to be cancelled")


class _VectorStorage(_document_routes.BaseVectorStorage):
    """A real ``BaseVectorStorage`` with its abstract surface waived, so the
    endpoint's own ``isinstance`` test and the base ``drop_all_models`` are
    what run. ``calls`` records the order ``drop`` and the sibling sweep ran in."""

    namespace = "vectors"

    def __init__(self, workspace, sibling_result=None):
        self.workspace = workspace
        self.calls: list[str] = []
        self.sibling_result = sibling_result or {"status": "success", "message": ""}

    async def drop(self):
        self.calls.append("drop")
        return {"status": "success", "message": "data dropped"}

    async def drop_sibling_models(self, vouched=()):
        self.calls.append("siblings")
        return self.sibling_result


_VectorStorage.__abstractmethods__ = frozenset()


class _FakeConfigKV:
    supports_strict_point_reads = True

    def __init__(self, workspace):
        self.rows = {
            cs.embedding_baseline_key(workspace, t): cs.make_config_row(
                scope_workspace=workspace,
                suffix=cs.embedding_baseline_suffix(t),
                value={"model": "m", "dim": 8, "origin": "probe"},
                updated_by="test",
            )
            for t in cs.EMBEDDING_TARGETS
        }
        # The corpus version of a workspace that has already changed once: a
        # clear must REWRITE it, so neither "kept" nor "deleted" passes.
        self.version_key = cs.corpus_version_key(workspace)
        self.rows[self.version_key] = cs.make_config_row(
            scope_workspace=workspace,
            suffix=cs.CORPUS_VERSION_SUFFIX,
            value={"token": _TOKEN_BEFORE_CLEAR},
            updated_by="test",
        )
        self.deleted: list[list[str]] = []
        self.flushes = 0

    async def get_by_id_strict(self, key):
        row = self.rows.get(key)
        return None if row is None else dict(row)

    async def upsert(self, data):
        self.rows.update(data)

    async def delete(self, ids):
        self.deleted.append(list(ids))
        for key in ids:
            self.rows.pop(key, None)

    async def index_done_callback(self):
        self.flushes += 1

    def baseline_rows(self) -> int:
        return len(self.rows) - (self.version_key in self.rows)

    def version_moved(self) -> bool:
        """The version row is still there and carries a new token, written by
        the clear endpoint."""
        row = self.rows[self.version_key]
        return (
            row["value"]["token"] not in ("", _TOKEN_BEFORE_CLEAR)
            and row["updated_by"] == cs.DELETED_BY_CLEAR_ENDPOINT
        )


class _ClearRag:
    def __init__(
        self,
        workspace: str,
        *,
        failing_chunks: bool = False,
        failing_everything: bool = False,
        cancelled_chunks: bool = False,
        failing_cache: bool = False,
    ):
        self.workspace = workspace
        self.failing_cache = failing_cache
        self.cache_cleared = 0
        storage = _FailingStorage() if failing_everything else _NoopStorage()
        storage.workspace = workspace
        if failing_chunks or cancelled_chunks:
            chunks = _FailingStorage() if failing_chunks else _CancelledStorage()
            chunks.workspace = workspace
            self.text_chunks = chunks
        else:
            self.text_chunks = storage
        self.full_docs = storage
        self.full_entities = storage
        self.full_relations = storage
        self.entity_chunks = storage
        self.relation_chunks = storage
        self.chunk_kg_refs = storage
        self.entities_vdb = storage
        self.relationships_vdb = storage
        self.chunks_vdb = storage
        self.chunk_entity_relation_graph = storage
        self.doc_status = storage
        self.configuration_storage = _FakeConfigKV(workspace)

    async def aclear_cache(self):
        if self.failing_cache:
            raise RuntimeError("cache backend refused the drop")
        self.cache_cleared += 1


def _clear_endpoint(rag, input_dir):
    router = create_document_routes(rag, DocumentManager(str(input_dir)))
    return [
        route.endpoint
        for route in router.routes
        if getattr(route, "name", "") == "clear_documents"
    ][-1]


async def _init_workspace(workspace):
    shared_storage = importlib.import_module("lightrag.kg.shared_storage")
    shared_storage.initialize_share_data()
    await shared_storage.initialize_pipeline_status(workspace=workspace)


async def test_every_drop_succeeding_deletes_workspace_records_last(tmp_path):
    """Scenario 14, the endpoint's half."""
    workspace = f"clear-config-ok-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace)

    ownership_key = cs.config_key(workspace, cs.CHUNK_OWNERSHIP_SUFFIX)
    rag.configuration_storage.rows[ownership_key] = cs.make_config_row(
        scope_workspace=workspace,
        suffix=cs.CHUNK_OWNERSHIP_SUFFIX,
        value={"phase": "verified"},
        updated_by="test",
    )

    response = await _clear_endpoint(rag, tmp_path)()

    assert response.status == "success"
    config = rag.configuration_storage
    # The baselines go; the corpus version is rewritten, never deleted with
    # them (deleting it would make every earlier cached answer reachable).
    assert set(config.rows) == {config.version_key}
    assert config.version_moved()
    assert len(config.deleted) == 1
    assert set(config.deleted[0]) == {
        cs.embedding_baseline_key(workspace, t) for t in cs.EMBEDDING_TARGETS
    } | {ownership_key}
    assert config.flushes == 2  # the record delete, then the version write


@pytest.mark.parametrize("every_drop_fails", [False, True])
async def test_a_partial_drop_keeps_all_three_records(tmp_path, every_drop_fails):
    """Scenario 13. text_chunks refused to drop; the records for the ten
    storages that DID drop are kept too -- deleting them would let a later
    start bootstrap over the surviving chunk rows. The same holds when every
    drop reports an error."""
    workspace = f"clear-config-partial-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace, failing_chunks=True, failing_everything=every_drop_fails)

    response = await _clear_endpoint(rag, tmp_path)()

    assert response.status == ("fail" if every_drop_fails else "partial_success")
    config = rag.configuration_storage
    assert config.deleted == []
    assert config.baseline_rows() == 3
    # The storages that did drop changed the corpus, so the version moves
    # even though the baselines stay -- and a drop that reported an error
    # may have removed part of its data all the same.
    assert config.version_moved()


async def test_a_failed_version_write_is_reported_and_changes_nothing_else(
    tmp_path, lightrag_log_records
):
    class _ReadOnlyVersion(_FakeConfigKV):
        async def upsert(self, data):
            raise OSError("configuration storage is read-only")

    workspace = f"clear-config-version-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace)
    rag.configuration_storage = config = _ReadOnlyVersion(workspace)

    response = await _clear_endpoint(rag, tmp_path)()

    # The clear itself landed and says so; the stale-answer risk is reported
    # in the log and in the history clients read, with the remedy.
    assert response.status == "success"
    assert config.baseline_rows() == 0
    assert config.rows[config.version_key]["value"] == {"token": _TOKEN_BEFORE_CLEAR}
    errors = [
        r.getMessage()
        for r in lightrag_log_records
        if r.levelname == "ERROR" and "corpus version" in r.getMessage()
    ]
    assert len(errors) == 1 and "read-only" in errors[0]
    shared_storage = importlib.import_module("lightrag.kg.shared_storage")
    status = await shared_storage.get_namespace_data(
        "pipeline_status", workspace=workspace
    )
    remedies = [
        m for m in status["history_messages"] if "DELETE /documents/query_cache" in m
    ]
    assert len(remedies) == 1 and "read-only" not in remedies[0]


async def test_a_failed_record_delete_is_reported_not_hidden(tmp_path):
    class _Stubborn(_FakeConfigKV):
        async def delete(self, ids):
            self.deleted.append(list(ids))  # ...and nothing is removed

    workspace = f"clear-config-stuck-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace)
    rag.configuration_storage = _Stubborn(workspace)

    response = await _clear_endpoint(rag, tmp_path)()

    assert response.status == "partial_success"
    assert "configuration records could not be deleted" in response.message


async def test_a_failed_cache_drop_keeps_all_three_records(tmp_path):
    """The opt-in cache drop is a data drop too. Every storage dropped, but
    ``aclear_cache`` raised: the cache rows survive in this workspace, so the
    records stay with them rather than being deleted first and leaving the
    never-acceptable residue (configuration gone, data remains)."""
    workspace = f"clear-config-cache-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace, failing_cache=True)

    response = await _clear_endpoint(rag, tmp_path)(clear_llm_cache=True)

    assert response.status == "partial_success"
    assert "LLM response cache could not be cleared" in response.message
    config = rag.configuration_storage
    assert config.deleted == []
    assert config.baseline_rows() == 3


async def test_a_successful_cache_drop_still_lets_the_records_go(tmp_path):
    """Ordering only: the records are deleted AFTER the cache drop, not
    skipped because one was requested."""
    workspace = f"clear-config-cache-ok-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace)

    response = await _clear_endpoint(rag, tmp_path)(clear_llm_cache=True)

    assert response.status == "success"
    assert rag.cache_cleared == 1
    assert rag.configuration_storage.baseline_rows() == 0
    assert len(rag.configuration_storage.deleted) == 1


async def test_a_cancelled_drop_keeps_all_three_records(tmp_path):
    """A cancelled drop is a drop that did not happen.

    ``gather(return_exceptions=True)`` returns the cancellation as a value,
    and ``CancelledError`` is a ``BaseException``. Classified on
    ``Exception`` alone it reads as a SUCCESS, the endpoint concludes every
    drop landed, and the three records go -- leaving the one residue the
    ordering exists to prevent: configuration gone, data still there, and the
    next startup free to bootstrap a baseline over it.
    """
    workspace = f"clear-config-cancelled-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace, cancelled_chunks=True)

    response = await _clear_endpoint(rag, tmp_path)(clear_llm_cache=True)

    assert response.status == "partial_success"
    config = rag.configuration_storage
    assert config.deleted == [], (
        "a cancelled drop was counted as a success and the records went with it"
    )
    assert config.baseline_rows() == 3
    assert rag.cache_cleared == 0, (
        "a cancelled drop was counted as a success and the LLM cache went too"
    )


async def test_a_vector_storage_is_cleared_for_every_embedding_model(tmp_path):
    """``drop()`` empties one model's container. Left to that, a clear under
    model B keeps model A's vectors, and the records deleted below let the
    next start that names A adopt them."""
    workspace = f"clear-config-siblings-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace)
    vdbs = [_VectorStorage(workspace) for _ in range(3)]
    rag.entities_vdb, rag.relationships_vdb, rag.chunks_vdb = vdbs

    response = await _clear_endpoint(rag, tmp_path)()

    assert response.status == "success"
    assert [vdb.calls for vdb in vdbs] == [["drop", "siblings"]] * 3
    assert rag.configuration_storage.baseline_rows() == 0


async def test_a_sibling_left_behind_keeps_all_three_records(tmp_path):
    """Another model's vectors that could not be cleared are data that
    remains, exactly as a failed ``drop()`` is."""
    workspace = f"clear-config-sibling-left-{uuid4().hex[:8]}"
    await _init_workspace(workspace)
    rag = _ClearRag(workspace)
    rag.chunks_vdb = _VectorStorage(
        workspace, sibling_result={"status": "error", "message": "left a_chunks_x_8d"}
    )

    response = await _clear_endpoint(rag, tmp_path)()

    assert response.status == "partial_success"
    assert rag.chunks_vdb.calls == ["drop", "siblings"]
    config = rag.configuration_storage
    assert config.deleted == []
    assert config.baseline_rows() == 3
    # The backend's text names a container; it stays in the server log.
    assert "a_chunks_x_8d" not in response.message
