"""Admin graph writes are mutually exclusive with the pipeline (issue #3899 R2/R3).

``NetworkXStorage`` reloads the whole graph when a peer commit lands, and a
reload discards this process's uncommitted in-memory mutations. An admin write
that lands inside a running pipeline batch discards the batch's merge results;
the batch then commits and marks its documents PROCESSED with entities missing,
which nothing heals. ``check_pipeline_busy_or_raise`` only covers one direction
(a running pipeline refuses an admin write) and only at request entry.

``LightRAG._admin_write_gate`` closes the other direction in the core: on a
graph storage that declares ``requires_single_writer`` an admin write holds the
pipeline ``busy`` reservation (``kind="admin"``) for its whole body, so a
pipeline START arriving meanwhile is deferred into the ingress mailbox -- and,
because an admin holder runs no quiescence decision, the gate must drive the
queue once when it releases, or the deferred document sits PENDING forever.

These tests drive a real ``LightRAG`` on the default JSON / Nano / NetworkX
storages, offline, and pin:

- an admin reservation defers a pipeline start and the release-time drive runs
  (the document does NOT stay PENDING);
- the drive is skipped, and the mailbox flag left armed, when nothing was
  deferred and when the release path is cancelled;
- a running or scanning pipeline still refuses the admin write;
- a confirmed-dead admin owner is reclaimed WITHOUT ``recovery_required``, and
  the manual-freeze fields the reclaim clears were already false;
- the hold ceiling releases both gates and fails loud;
- the core-level gate fires for a direct SDK call with no router involved;
- ``ainsert_custom_kg`` takes both gates (R3).
"""

from __future__ import annotations

import asyncio
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

import lightrag.kg.shared_storage as shared_storage
from lightrag import LightRAG
from lightrag import lightrag as lightrag_module
from lightrag.base import DocStatus
from lightrag.config_store import (
    CORPUS_VERSION_REMEDY,
    UPDATED_BY_ADMIN_WRITE,
    corpus_version_key,
)
from lightrag.exceptions import (
    ADMIN_WRITE_PIPELINE_BUSY_PREFIX,
    AdminWriteGateRefusedError,
    AdminWriteHoldExceededError,
)
from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import (
    PipelineReservationConflict,
    acquire_processing_reservation,
    finalize_share_data,
    get_namespace_data,
    get_namespace_lock,
    get_pipeline_ingress,
    get_storage_keyed_lock,
    initialize_share_data,
    make_owner_record,
    reconcile_dead_pipeline_reservations,
)
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id

# ``check_pipeline_busy_or_raise`` is the preflight every /graph/* route runs
# before the core method, so the REST-path tests at the bottom need it. Import
# it under a clean argv: the router package parses ``sys.argv`` with argparse at
# import time and would choke on pytest's flags. Same idiom, and same reason, as
# tests/kg/test_reservation_dead_process_recovery.py; done via importlib (an
# assignment, not an ``import`` statement) so it is not flagged as a late
# module-level import (E402).
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv
check_pipeline_busy_or_raise = _document_routes.check_pipeline_busy_or_raise

pytestmark = pytest.mark.offline


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _dummy_embedding(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


async def _dummy_llm(*args, **kwargs) -> str:
    return "ok"


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data()
    yield
    finalize_share_data()


@pytest.fixture
async def rag(tmp_path):
    instance = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"admin-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
    )
    await instance.initialize_storages()
    # The default graph storage is the one storage the gate applies to.
    assert instance._admin_write_gate_required() is True
    yield instance
    # Let a release-time drive finish before the storages go away.
    await asyncio.gather(
        *lightrag_module._ADMIN_RELEASE_DRIVE_TASKS, return_exceptions=True
    )
    await instance.finalize_storages()


async def _status_handles(rag):
    return (
        await get_namespace_data("pipeline_status", workspace=rag.workspace),
        get_namespace_lock("pipeline_status", workspace=rag.workspace),
    )


def _status_value(status: object) -> str:
    if isinstance(status, DocStatus):
        return status.value
    return str(status).replace("DocStatus.", "").lower()


class _HeldAdminWrite:
    """Start an admin write and park it INSIDE the gate, at the embedding
    round-trip (``entities_vdb.upsert``), until ``release()`` is called."""

    def __init__(self, rag, coro_factory):
        self._rag = rag
        self._factory = coro_factory
        self.entered = asyncio.Event()
        self._release = asyncio.Event()
        self.task: asyncio.Task | None = None
        self._original = rag.entities_vdb.upsert

    async def _slow_upsert(self, data):
        self.entered.set()
        await self._release.wait()
        return await self._original(data)

    async def __aenter__(self):
        self._rag.entities_vdb.upsert = self._slow_upsert
        self.task = asyncio.create_task(self._factory())
        await asyncio.wait(
            {self.task, asyncio.create_task(self.entered.wait())},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if self.task.done():
            self.task.result()  # surface an early failure
        return self

    def release(self) -> None:
        self._release.set()

    async def __aexit__(self, exc_type, exc, tb):
        self._rag.entities_vdb.upsert = self._original
        if not self.task.done():
            self.release()
            try:
                await self.task
            except BaseException:
                pass
        return False


def _create_alice(rag):
    return rag.acreate_entity(
        "Alice", {"description": "a person", "entity_type": "PERSON"}
    )


async def _wait_for_status(rag, doc_id: str, wanted: str, timeout: float = 10.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        doc = await rag.doc_status.get_by_id(doc_id)
        if doc is not None and _status_value(doc["status"]) == wanted:
            return doc
        if asyncio.get_running_loop().time() > deadline:
            return doc
        await asyncio.sleep(0.05)


# ---------------------------------------------------------------------------
# R2.1 / R2.4 / R2.5 -- a deferred pipeline start is driven on release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_admin_reservation_defers_pipeline_start_and_release_drives_it(rag):
    """The regression that would otherwise ship: an admin holder of ``busy``
    turns a pipeline start into a mailbox flag that no quiescence decision
    will ever consume. The gate's release must drive the queue, so the
    document does NOT stay PENDING."""
    status, _lock = await _status_handles(rag)
    ingress = await get_pipeline_ingress(rag.workspace)
    await rag.apipeline_enqueue_documents(["hello world document"], ids=["doc-1"])

    async with _HeldAdminWrite(rag, lambda: _create_alice(rag)) as held:
        # The admin write owns the busy slot for its whole body (R2.1) ...
        assert status["busy"] is True
        assert status["busy_owner"]["kind"] == "admin"
        assert status.get("destructive_busy", False) is False  # enqueue allowed
        # ... so a pipeline start is deferred, not run, and not lost.
        await rag.apipeline_process_enqueue_documents()
        assert ingress.counts()["auto_rescan_pending"] is True
        doc = await rag.doc_status.get_by_id("doc-1")
        assert _status_value(doc["status"]) == "pending"
        held.release()
        await held.task

    # Release drove the queue once, in the background.
    doc = await _wait_for_status(rag, "doc-1", "processed")
    assert _status_value(doc["status"]) == "processed"
    assert await rag.chunk_entity_relation_graph.has_node("Alice") is True
    await asyncio.gather(*lightrag_module._ADMIN_RELEASE_DRIVE_TASKS)
    assert status["busy"] is False and status["busy_owner"] is None
    # The drive's own acquire consumed the flag.
    assert ingress.counts()["auto_rescan_pending"] is False


@pytest.mark.asyncio
async def test_release_drive_is_skipped_when_nothing_was_deferred(rag, monkeypatch):
    """No pipeline start during the hold -> no drive, and nothing else changes.

    The unpublished-mutation discard is keyed on a failure exit, so the
    ordinary path gives up nothing either: nothing is dirty once the gate
    exits."""
    scheduled: list[str] = []
    original = LightRAG._schedule_deferred_pipeline_drive

    def _spy(self, workspace):
        scheduled.append(workspace)
        return original(self, workspace)

    monkeypatch.setattr(LightRAG, "_schedule_deferred_pipeline_drive", _spy)
    ingress = await get_pipeline_ingress(rag.workspace)

    await _create_alice(rag)

    assert scheduled == []
    assert ingress.counts()["auto_rescan_pending"] is False
    graph = rag.chunk_entity_relation_graph
    assert graph._graph_dirty is False
    assert graph._recovery_reload_pending is False
    assert await graph.has_node("Alice") is True


@pytest.mark.asyncio
async def test_release_drive_is_skipped_on_cancellation_and_flag_stays_armed(
    rag, monkeypatch
):
    """A cancelled admin write must not start a processing run on its way
    out (shutdown may be waiting for it); the mailbox flag stays armed so the
    next scan or upload honours the deferred start.

    Nor does the cancelled write become durable later: its unpublished node is
    given up at the gate, so the next unrelated commit carries only its own
    change. A disconnected client or a shutdown reaches this exit."""
    scheduled: list[str] = []
    monkeypatch.setattr(
        LightRAG,
        "_schedule_deferred_pipeline_drive",
        lambda self, workspace: scheduled.append(workspace),
    )
    status, _lock = await _status_handles(rag)
    ingress = await get_pipeline_ingress(rag.workspace)
    await rag.apipeline_enqueue_documents(["hello world document"], ids=["doc-1"])

    async with _HeldAdminWrite(rag, lambda: _create_alice(rag)) as held:
        await rag.apipeline_process_enqueue_documents()
        assert ingress.counts()["auto_rescan_pending"] is True
        held.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await held.task

    assert scheduled == []
    assert ingress.counts()["auto_rescan_pending"] is True
    # Both gates released regardless.
    assert status["busy"] is False and status["busy_owner"] is None
    async with asyncio.timeout(2):
        async with get_storage_keyed_lock(
            ["admin"], namespace=f"{rag.workspace}:GraphAdmin"
        ):
            pass

    graph = rag.chunk_entity_relation_graph
    assert await graph.has_node("Alice") is False
    await rag.acreate_entity("Bob", {"description": "another", "entity_type": "PERSON"})
    on_disk = NetworkXStorage.load_nx_graph(graph._graphml_xml_file)
    assert sorted(on_disk.nodes()) == ["Bob"]


@pytest.mark.asyncio
async def test_a_refused_admin_write_drives_nothing(rag, monkeypatch):
    """The reservation was somebody else's, so no start was ever deferred.

    ``reserved`` is set BEFORE the acquire (a cancellation at its lock exit must
    still reach the release), which means a refusal has to clear it again --
    otherwise the write that never ran drives the queue on its way out, from a
    task that is already raising HTTP 409 at its caller.
    """
    drives: list[str] = []

    async def _spy(self, workspace):
        drives.append(workspace)

    monkeypatch.setattr(LightRAG, "_drive_pipeline_if_deferred", _spy)
    ingress = await get_pipeline_ingress(rag.workspace)
    # A start IS pending, so a drive would have real work to do: only the
    # refusal keeps it from running.
    ingress.request_auto_rescan()

    status, lock = await _status_handles(rag)
    async with lock:
        status.update(
            {"busy": True, "busy_owner": {"token": "p", "kind": "processing"}}
        )
    try:
        with pytest.raises(AdminWriteGateRefusedError):
            await _create_alice(rag)
    finally:
        async with lock:
            status.update({"busy": False, "busy_owner": None})

    assert drives == []
    # Still armed for whoever legitimately holds the pipeline next.
    assert ingress.counts()["auto_rescan_pending"] is True


@pytest.mark.asyncio
async def test_a_cancellation_during_the_acquire_drives_nothing(rag, monkeypatch):
    """The cancellation window covers the reservation, not just the body.

    A cancel landing at the reservation lock's exit can leave ``busy`` ours,
    which is exactly why ``reserved`` is set before the acquire. The drive that
    keys off it must therefore be suppressed for that window too: a cancelled
    admin write must not start a processing run on its way out.
    """
    drives: list[str] = []

    async def _spy(self, workspace):
        drives.append(workspace)

    monkeypatch.setattr(LightRAG, "_drive_pipeline_if_deferred", _spy)

    async def _cancel_inside_the_acquire(*args, **kwargs):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)  # deliver it while the acquire is in flight
        raise AssertionError("unreachable: the cancellation is delivered above")

    monkeypatch.setattr(
        lightrag_module, "acquire_reservation", _cancel_inside_the_acquire
    )
    ingress = await get_pipeline_ingress(rag.workspace)
    ingress.request_auto_rescan()

    with pytest.raises(asyncio.CancelledError):
        await _create_alice(rag)

    assert drives == []
    assert ingress.counts()["auto_rescan_pending"] is True
    status, _lock = await _status_handles(rag)
    assert status["busy"] is False and status["busy_owner"] is None
    async with asyncio.timeout(2):
        async with get_storage_keyed_lock(
            ["admin"], namespace=f"{rag.workspace}:GraphAdmin"
        ):
            pass


@pytest.mark.asyncio
async def test_an_external_cancel_alongside_the_expiry_is_not_swallowed():
    """The ceiling rewrites ITS cancellation, never somebody else's.

    ``uncancel()`` without a baseline drops whatever cancellation is
    outstanding, so a shutdown or a disconnected client arriving in the same
    window as the expiry would be consumed and the task would run on as if it
    had never been cancelled. Compared against ``cancelling()`` at entry, only
    the ceiling's own request is consumed.
    """
    if not hasattr(asyncio.Task, "uncancel"):  # pragma: no cover - 3.10 only
        pytest.skip("uncancel()/cancelling() require Python 3.11+")

    ceilings: list[object] = []
    entered = asyncio.Event()

    async def _body():
        # A ceiling far in the future: the expiry below is fired by hand, so
        # the two cancellations are guaranteed to land in the same window.
        async with lightrag_module._AdminHoldCeiling(3600, "Admin write `x`") as c:
            ceilings.append(c)
            entered.set()
            await asyncio.sleep(3600)

    task = asyncio.ensure_future(_body())
    await entered.wait()
    ceilings[0]._expire()  # the timer fires ...
    task.cancel()  # ... and something else cancels us too

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_a_lone_expiry_is_still_reported_as_the_ceiling():
    """The companion of the test above: with nothing else outstanding, the
    expiry is still rewritten into the loud, actionable error."""
    entered = asyncio.Event()

    async def _body():
        async with lightrag_module._AdminHoldCeiling(0.05, "Admin write `x`"):
            entered.set()
            await asyncio.sleep(3600)

    with pytest.raises(AdminWriteHoldExceededError):
        await _body()
    assert entered.is_set()


# ---------------------------------------------------------------------------
# R2.1 -- a running or scanning pipeline still refuses the admin write
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flags, conflict",
    [
        pytest.param(
            {"busy": True, "busy_owner": {"token": "p", "kind": "processing"}},
            PipelineReservationConflict.BUSY,
            id="busy",
        ),
        pytest.param(
            {"scanning": True, "scanning_owner": {"token": "s", "kind": "scan"}},
            PipelineReservationConflict.SCANNING,
            id="scanning",
        ),
    ],
)
async def test_busy_or_scanning_pipeline_refuses_the_admin_write(rag, flags, conflict):
    status, lock = await _status_handles(rag)
    async with lock:
        status.update(flags)
    try:
        with pytest.raises(AdminWriteGateRefusedError) as excinfo:
            await _create_alice(rag)
    finally:
        async with lock:
            status.update(
                {key: (None if key.endswith("_owner") else False) for key in flags}
            )

    assert str(excinfo.value).startswith(ADMIN_WRITE_PIPELINE_BUSY_PREFIX)
    assert excinfo.value.conflict is conflict
    assert excinfo.value.recovery_required is False
    assert await rag.chunk_entity_relation_graph.has_node("Alice") is False
    # The admin lock was released on the refusal path.
    async with asyncio.timeout(2):
        async with get_storage_keyed_lock(
            ["admin"], namespace=f"{rag.workspace}:GraphAdmin"
        ):
            pass


# ---------------------------------------------------------------------------
# R2.2 -- a dead admin owner is re-runnable, not a recovery fence
# ---------------------------------------------------------------------------


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    pid = proc.pid
    proc.kill()
    proc.wait()
    return pid


def test_dead_admin_owner_is_reclaimed_without_recovery_required(monkeypatch):
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: True)
    status = {
        "busy": True,
        "busy_owner": {
            "token": "t",
            "pid": _dead_pid(),
            "process_start_id": "gone",
            "kind": "admin",
        },
        # What an admin holder can coexist with: the manual-freeze fields are
        # already idle (see the test below), so the reclaim's clearing of them
        # changes nothing.
        "manual_freeze_requested": False,
        "manual_resetting": False,
        "manual_phase": shared_storage.MANUAL_PHASE_IDLE,
        "manual_owner": None,
    }
    reconcile_dead_pipeline_reservations(status)
    assert status["busy"] is False and status["busy_owner"] is None
    assert "recovery_required" not in status
    assert status["manual_freeze_requested"] is False
    assert status["manual_resetting"] is False
    assert status["manual_phase"] == shared_storage.MANUAL_PHASE_IDLE
    assert status["manual_owner"] is None


@pytest.mark.asyncio
async def test_manual_freeze_cannot_be_raised_while_an_admin_write_holds_busy(rag):
    """Pins the premise R2.2 rests on: the manual freeze is only ever set by
    the processing run that owns ``busy``, and an admin holder of ``busy``
    keeps any processing run from starting -- so while an admin write holds
    the slot the manual-freeze fields are, and stay, false."""
    status, lock = await _status_handles(rag)
    ingress = await get_pipeline_ingress(rag.workspace)

    async with _HeldAdminWrite(rag, lambda: _create_alice(rag)) as held:
        admin_token = status["busy_owner"]["token"]
        # A processing run cannot take the slot (its start is deferred) ...
        reservation = await acquire_processing_reservation(
            status,
            lock,
            token=uuid4().hex,
            already_held=False,
            pipeline_ingress=ingress,
            flags={},
        )
        assert reservation.acquired is False
        assert reservation.conflict is PipelineReservationConflict.BUSY
        # ... and the owner-checked freeze entry refuses a non-owner token.
        assert (
            await rag._begin_manual_drain(uuid4().hex, uuid4().hex, status, lock)
            is False
        )
        assert status.get("manual_freeze_requested", False) is False
        assert status.get("manual_owner") is None
        assert status["busy_owner"]["token"] == admin_token
        held.release()
        await held.task

    await asyncio.gather(
        *lightrag_module._ADMIN_RELEASE_DRIVE_TASKS, return_exceptions=True
    )


# ---------------------------------------------------------------------------
# R2.3 -- the hold ceiling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hold_ceiling_releases_both_gates_and_fails_loud(rag, monkeypatch):
    """A hung embedding endpoint must not fence ingestion indefinitely: past
    ``admin_write_max_hold_seconds`` the admin write fails (500 through the
    routes), and its ``finally`` releases the reservation AND the admin lock.

    It is also the clean-suspension half of a distinction the Codex review of
    PR #3901 asked for: a cancellation taken before the commit point must not
    read like one re-raised after a successful commit
    (``test_ceiling_firing_mid_commit_reports_the_commit_as_durable``), and
    neither may claim the operation wrote nothing -- a multi-step flow
    (``_merge_entities_impl`` commits the merged node before it removes the
    sources) can have committed at an earlier step even when the ceiling
    catches it at a clean await.

    The timed-out write does not become durable later either. ``acreate_entity``
    calls ``upsert_node`` -- in-memory only on NetworkX -- and then waits in
    ``entities_vdb.upsert``. A cancellation there runs none of the flow's
    ``except Exception`` handlers, so the node used to sit in the process-wide
    graph with nothing owing anything about it, and the next unrelated commit
    published it: an operation reported as a 500 becoming durable after the
    fact. Reported by the Codex review of PR #3901 on 07740a5a15."""
    monkeypatch.setattr(rag, "admin_write_max_hold_seconds", 0.2)
    status, _lock = await _status_handles(rag)
    graph = rag.chunk_entity_relation_graph

    never = asyncio.Event()

    async def _hung_upsert(data):
        await never.wait()

    original = rag.entities_vdb.upsert
    rag.entities_vdb.upsert = _hung_upsert
    try:
        with pytest.raises(AdminWriteHoldExceededError) as excinfo:
            await _create_alice(rag)
    finally:
        rag.entities_vdb.upsert = original

    message = str(excinfo.value)
    assert "LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS" in message
    # Stopped at a suspension point: no commit was in flight, and the message
    # says that rather than the mid-commit wording.
    assert "No commit of its own is known to have completed" in message
    assert "IS durable" not in message
    # It does not tell the caller the operation is undone either.
    assert "Re-read the entity or relation before retrying" in message
    assert "still durable" in message
    assert status["busy"] is False and status["busy_owner"] is None
    # Given up at the gate, while it still held the admin lock and the
    # reservation, so no reader can have seen it published either.
    assert await graph.has_node("Alice") is False
    # The admin lock is free again: the next admin write goes straight through,
    # and its commit -- the one that used to publish Alice -- carries only Bob.
    async with asyncio.timeout(5):
        result = await rag.acreate_entity(
            "Bob", {"description": "another person", "entity_type": "PERSON"}
        )
    assert result["entity_name"] == "Bob"
    await asyncio.gather(
        *lightrag_module._ADMIN_RELEASE_DRIVE_TASKS, return_exceptions=True
    )
    on_disk = NetworkXStorage.load_nx_graph(graph._graphml_xml_file)
    assert on_disk is not None
    assert sorted(on_disk.nodes()) == ["Bob"]


@pytest.mark.asyncio
async def test_a_cancel_before_the_reservation_leaves_the_pipeline_alone(rag):
    """The discard belongs to whoever holds the writer gate, nobody else.

    The graph is process-wide and shared with the pipeline. A cancellation
    landing BEFORE the reservation is taken -- waiting on ``get_namespace_data``
    or the reservation lock, while the PIPELINE holds ``busy`` and is mid-batch
    -- must not condemn the pipeline's own uncommitted mutations: they vanish
    through a reload that is deliberately exempt from the dirty-graph backstop,
    so its batch then commits successfully WITHOUT the changes it made. Silent
    loss, which is the one direction never acceptable.

    Reported by the Codex review of PR #3901 on 865e3c7b70.
    """
    graph = rag.chunk_entity_relation_graph
    status, lock = await _status_handles(rag)

    # A pipeline batch is running and holds legitimate uncommitted mutations.
    async with lock:
        status.update(
            {
                "busy": True,
                "busy_owner": make_owner_record("pipeline-token", kind="processing"),
            }
        )
    await graph.upsert_node(
        "PipelineEntity", {"entity_id": "PipelineEntity", "description": "mid-batch"}
    )
    assert graph._graph_dirty is True

    original = lightrag_module.acquire_reservation

    async def _slow_acquire(*args, **kwargs):
        await asyncio.sleep(5)
        return await original(*args, **kwargs)

    monkeypatch_target = lightrag_module
    monkeypatch_target.acquire_reservation = _slow_acquire
    try:
        task = asyncio.ensure_future(_create_alice(rag))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        monkeypatch_target.acquire_reservation = original
        async with lock:
            status.update({"busy": False, "busy_owner": None})

    # Nothing was owed, so the pipeline's work is intact and commits with it.
    assert graph._recovery_reload_pending is False
    assert await graph.has_node("PipelineEntity") is True
    assert await graph.index_done_callback() is True
    on_disk = NetworkXStorage.load_nx_graph(graph._graphml_xml_file)
    assert "PipelineEntity" in set(on_disk.nodes())


@pytest.mark.asyncio
async def test_a_timed_out_custom_kg_that_flushed_is_reported_as_durable(
    rag, monkeypatch
):
    """``ainsert_custom_kg`` flushes from a ``finally``, so its commit STARTS
    after the cancellation was delivered: nothing is pending for
    ``_wait_deferring_cancellation`` to withhold and stamp, and the ceiling used
    to report a custom KG that is on disk as one no commit is known for.

    Reported by the Codex review of PR #3901 on 865e3c7b70.
    """
    monkeypatch.setattr(rag, "admin_write_max_hold_seconds", 0.3)
    graph = rag.chunk_entity_relation_graph
    never = asyncio.Event()
    original = rag.entities_vdb.upsert

    async def _hung_upsert(data):
        await never.wait()

    rag.entities_vdb.upsert = _hung_upsert
    try:
        with pytest.raises(AdminWriteHoldExceededError) as excinfo:
            await rag.ainsert_custom_kg(
                {
                    "chunks": [],
                    "entities": [
                        {
                            "entity_name": "CustomAlice",
                            "entity_type": "PERSON",
                            "description": "from custom kg",
                            "source_id": "manual",
                        }
                    ],
                    "relationships": [],
                }
            )
    finally:
        rag.entities_vdb.upsert = original

    on_disk = NetworkXStorage.load_nx_graph(graph._graphml_xml_file)
    assert "CustomAlice" in set(on_disk.nodes())  # it really did land ...
    assert "IS durable" in str(excinfo.value)  # ... and the caller is told so
    assert "No commit of its own is known" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# R2.6 -- the gate is in the core, not the router
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_core_gate_fires_for_a_direct_sdk_call(rag):
    """No router, no ``check_pipeline_busy_or_raise``: a direct
    ``LightRAG.aedit_entity`` holds the admin reservation for its body."""
    await _create_alice(rag)
    await asyncio.gather(
        *lightrag_module._ADMIN_RELEASE_DRIVE_TASKS, return_exceptions=True
    )
    status, _lock = await _status_handles(rag)
    assert status["busy"] is False

    async with _HeldAdminWrite(
        rag, lambda: rag.aedit_entity("Alice", {"description": "edited"})
    ) as held:
        assert status["busy"] is True
        assert status["busy_owner"]["kind"] == "admin"
        # And the admin lock is held: a peer cannot take it meanwhile.
        with pytest.raises(asyncio.TimeoutError):
            async with asyncio.timeout(0.2):
                async with get_storage_keyed_lock(
                    ["admin"], namespace=f"{rag.workspace}:GraphAdmin"
                ):
                    pass
        held.release()
        result = await held.task

    assert result is not None
    node = await rag.chunk_entity_relation_graph.get_node("Alice")
    assert node["description"] == "edited"
    assert status["busy"] is False and status["busy_owner"] is None


# ---------------------------------------------------------------------------
# R3 -- ainsert_custom_kg is the eighth gated writer
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ainsert_custom_kg_takes_both_gates(rag):
    status, _lock = await _status_handles(rag)
    custom_kg = {
        "chunks": [
            {"content": "Alice knows Bob.", "source_id": "chunk-1", "file_path": "f"}
        ],
        "entities": [
            {
                "entity_name": "Alice",
                "entity_type": "PERSON",
                "description": "a person",
                "source_id": "chunk-1",
                "file_path": "f",
            }
        ],
        "relationships": [],
    }

    async with _HeldAdminWrite(rag, lambda: rag.ainsert_custom_kg(custom_kg)) as held:
        assert status["busy"] is True
        assert status["busy_owner"]["kind"] == "admin"
        with pytest.raises(asyncio.TimeoutError):
            async with asyncio.timeout(0.2):
                async with get_storage_keyed_lock(
                    ["admin"], namespace=f"{rag.workspace}:GraphAdmin"
                ):
                    pass
        held.release()
        await held.task

    assert status["busy"] is False and status["busy_owner"] is None
    assert await rag.chunk_entity_relation_graph.has_node("Alice") is True


# ---------------------------------------------------------------------------
# R2.3 -- the ceiling must not report a durable write as one that did not happen
# ---------------------------------------------------------------------------
#
# The ceiling stops an admin write by cancelling it, but the admin flows
# deliberately WITHHOLD a cancellation while a storage commit is in flight:
# ``commit_in_storage_io`` finishes the GraphML write and its publication hook
# before re-raising, and the edit/delete/merge paths wrap their commit in
# ``_finish_deferring_cancellation``. So a ceiling that fires mid-commit lets
# that commit land and only then gets its cancellation back. Reporting that as
# "aborted" would send the caller to retry a write that already happened -- into
# "entity already exists" for a create, or a re-applied edit -- and would break
# AGENTS.md *Consistency without transactions*: a durable write must never be
# reported as one that did not happen.


@pytest.mark.asyncio
async def test_ceiling_firing_mid_commit_reports_the_commit_as_durable(
    rag, monkeypatch
):
    """The entity IS on disk afterwards, the error says so, and the admin lock
    was held past the ceiling for the whole commit.

    Verified red before the fix: the ceiling used to rewrite every expiry
    cancellation into the same "was aborted" message.

    The lock hold matters beyond bookkeeping: any check that reasons "the
    ceiling releases the lock, so waiting longer than the ceiling is
    pointless" is wrong, and would push operators to shorten
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT`` into avoidable 409s. The admin lock
    is taken BEFORE the ceiling starts and released AFTER it ends, and
    ``commit_in_storage_io`` finishes an in-flight commit before letting the
    cancellation through. The caller sees the error only once the gate's
    ``finally`` has released both halves, so the elapsed time measured here
    IS the lock hold.
    """
    from lightrag.kg.networkx_impl import NetworkXStorage

    # The commit outlasts the ceiling twice over, so the timer fires inside it.
    ceiling, commit_work = 0.3, 0.6
    monkeypatch.setattr(rag, "admin_write_max_hold_seconds", ceiling)
    status, _lock = await _status_handles(rag)
    graphml_file = rag.chunk_entity_relation_graph._graphml_xml_file
    original_write = NetworkXStorage.write_nx_graph

    def _slow_write(graph, file_name, workspace="_"):
        # Runs in the storage-IO pool, so the ceiling's timer still fires: the
        # cancellation lands while commit_in_storage_io is deferring it.
        time.sleep(commit_work)
        return original_write(graph, file_name, workspace)

    monkeypatch.setattr(NetworkXStorage, "write_nx_graph", staticmethod(_slow_write))

    started = time.perf_counter()
    with pytest.raises(AdminWriteHoldExceededError) as excinfo:
        await _create_alice(rag)
    held = time.perf_counter() - started

    message = str(excinfo.value)
    assert "IS durable" in message
    assert "Re-read the entity or relation before retrying" in message
    # Not a claim that the write did not happen ...
    assert "aborted" not in message
    # ... because it did: the commit was allowed to finish.
    on_disk = NetworkXStorage.load_nx_graph(graphml_file)
    assert on_disk is not None and on_disk.has_node("Alice")

    # The lock outlived the ceiling by the in-flight commit, not by noise.
    assert held > ceiling
    assert held >= commit_work

    # Both gates still released, which is what the ceiling exists for.
    assert status["busy"] is False and status["busy_owner"] is None
    async with asyncio.timeout(5):
        async with get_storage_keyed_lock(
            ["admin"], namespace=f"{rag.workspace}:GraphAdmin"
        ):
            pass


# ---------------------------------------------------------------------------
# R1.5 over REST -- the router preflight must not swallow the admin queue
# ---------------------------------------------------------------------------
#
# Every /graph/* route calls check_pipeline_busy_or_raise before the core
# method. It refused on the raw ``busy`` flag, which an admin write now sets
# itself -- so a second concurrent REST admin write was refused with the
# pipeline-busy 409 and never reached the workspace admin lock. The bounded
# queueing R1.5 promises, and the distinct admin-lock refusal, existed only for
# direct SDK callers, and the message blamed document ingestion for what was
# actually another UI edit. Found by the Codex review of PR #3901 on d9ba12b.


async def _preflight(rag):
    """The exact call every /graph/* route makes before the core method."""
    await check_pipeline_busy_or_raise(rag)


@pytest.mark.asyncio
async def test_a_second_rest_admin_write_queues_instead_of_being_refused(rag):
    """End to end on the REST path: preflight, then the core gate. The second
    write WAITS for the first and then succeeds -- it is not refused, and it
    does not run concurrently.

    Verified red before the fix: the preflight raised the pipeline-busy 409.
    """
    order: list[str] = []

    async def _second_write():
        await _preflight(rag)
        order.append("second-entered-gate")
        result = await rag.acreate_entity(
            "Bob", {"description": "another person", "entity_type": "PERSON"}
        )
        order.append("second-done")
        return result

    async with _HeldAdminWrite(rag, lambda: _create_alice(rag)) as held:
        second = asyncio.create_task(_second_write())
        # Give it room to pass the preflight and park on the admin lock.
        await asyncio.sleep(0.2)
        assert order == ["second-entered-gate"]  # past the preflight ...
        assert second.done() is False  # ... and queued, not refused
        assert await rag.chunk_entity_relation_graph.has_node("Bob") is False

        order.append("first-releasing")
        held.release()
        await held.task

    result = await asyncio.wait_for(second, timeout=10)
    assert result["entity_name"] == "Bob"
    assert order == ["second-entered-gate", "first-releasing", "second-done"]
    assert await rag.chunk_entity_relation_graph.has_node("Alice") is True
    assert await rag.chunk_entity_relation_graph.has_node("Bob") is True
    await asyncio.gather(
        *lightrag_module._ADMIN_RELEASE_DRIVE_TASKS, return_exceptions=True
    )


# ---------------------------------------------------------------------------
# R2.4/R2.5 under the SYNCHRONOUS wrappers -- the drive must not outlive the loop
# ---------------------------------------------------------------------------
#
# ``_run_sync`` drives one coroutine with ``run_until_complete``, which stops the
# loop the moment that coroutine returns. A release-time drive created as a
# background task in the gate's ``finally`` is therefore left parked at its first
# await, resuming only if some later synchronous call happens to run the same
# loop. Measured, that is worse than never scheduling it: the drive gets far
# enough to CONSUME the mailbox's auto-rescan flag and take the ``busy``
# reservation, then parks forever -- so the workspace is held busy by a LIVE pid
# that dead-owner reclaim cannot reclaim, and the document has lost the sticky
# signal that would have recovered it. Found by the Codex review of PR #3901 on
# d667799.


def _sync_rag(tmp_path):
    """A LightRAG whose storages are initialized on a loop the SYNC wrappers
    will reuse -- the shape a plain script has."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    instance = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"sync-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
    )
    loop.run_until_complete(instance.initialize_storages())
    return instance, loop


def test_sync_wrapper_completes_the_deferred_drive_before_returning(tmp_path):
    """A synchronous admin write must leave the workspace usable.

    Verified red against the background-task version, which returned with the
    document PENDING, ``auto_rescan_pending`` consumed, ``busy`` held by this
    live process, and the drive task parked.
    """
    instance, loop = _sync_rag(tmp_path)
    try:
        loop.run_until_complete(
            instance.apipeline_enqueue_documents(
                ["hello world document"], ids=["doc-1"]
            )
        )

        # A peer's pipeline start, refused while the admin write holds ``busy``:
        # this is what arms the mailbox flag the release must then honour.
        original = instance.entities_vdb.upsert

        async def _upsert_with_a_deferred_start(data):
            await instance.apipeline_process_enqueue_documents()
            return await original(data)

        instance.entities_vdb.upsert = _upsert_with_a_deferred_start

        # THE SYNCHRONOUS WRAPPER -- what a script calls.
        instance.create_entity(
            "Alice", {"description": "a person", "entity_type": "PERSON"}
        )

        async def _inspect():
            status = await get_namespace_data(
                "pipeline_status", workspace=instance.workspace
            )
            ingress = await get_pipeline_ingress(instance.workspace)
            doc = await instance.doc_status.get_by_id("doc-1")
            return status, ingress.counts(), doc

        status, counts, doc = loop.run_until_complete(_inspect())

        # The drive actually ran, inside the call.
        assert _status_value(doc["status"]) == "processed"
        # And released everything it took.
        assert status["busy"] is False
        assert status["busy_owner"] is None
        assert counts["auto_rescan_pending"] is False
        # Nothing was left parked on a loop that has stopped.
        assert [
            t for t in lightrag_module._ADMIN_RELEASE_DRIVE_TASKS if not t.done()
        ] == []
        assert loop.run_until_complete(
            instance.chunk_entity_relation_graph.has_node("Alice")
        )
    finally:
        instance.entities_vdb.upsert = original
        loop.run_until_complete(instance.finalize_storages())
        loop.close()
        asyncio.set_event_loop(None)


def test_sync_wrapper_without_a_deferred_start_drives_nothing(tmp_path):
    """The inline path is still conditional: no deferred start, no drive, so an
    ordinary synchronous edit does not block on the queue."""
    instance, loop = _sync_rag(tmp_path)
    scheduled: list[str] = []
    original_inline = LightRAG._deferred_pipeline_drive

    async def _spy(self, workspace):
        scheduled.append(workspace)
        return await original_inline(self, workspace)

    LightRAG._deferred_pipeline_drive = _spy
    try:
        loop.run_until_complete(
            instance.apipeline_enqueue_documents(
                ["hello world document"], ids=["doc-1"]
            )
        )
        instance.create_entity(
            "Alice", {"description": "a person", "entity_type": "PERSON"}
        )
        assert scheduled == []

        async def _doc():
            return await instance.doc_status.get_by_id("doc-1")

        assert _status_value(loop.run_until_complete(_doc())["status"]) == "pending"
    finally:
        LightRAG._deferred_pipeline_drive = original_inline
        loop.run_until_complete(instance.finalize_storages())
        loop.close()
        asyncio.set_event_loop(None)


@pytest.mark.asyncio
async def test_a_failed_write_under_the_ceiling_is_not_reported_as_durable(
    rag, monkeypatch
):
    """The stamp means the region SUCCEEDED, not merely that it ran.

    ``commit_in_storage_io`` withholds the cancellation until the write is done
    and then gives it precedence over the write's own error, which it only logs.
    So a ceiling firing over a write that fails (a full disk, an I/O error)
    reaches the same exit path as one firing over a write that lands. Claiming
    durability there is the mirror of the defect the stamp exists to prevent: a
    caller told their write landed does not retry.

    Reported by the Codex review of PR #3901 on f26cd98. Verified red against
    the unconditional stamp, which said "IS durable" for a write that raised.
    """
    from lightrag.kg.networkx_impl import NetworkXStorage

    monkeypatch.setattr(rag, "admin_write_max_hold_seconds", 0.3)
    status, _lock = await _status_handles(rag)
    graph_store = rag.chunk_entity_relation_graph
    graphml_file = graph_store._graphml_xml_file

    def _slow_failing_write(graph, file_name, workspace="_"):
        # Slow enough for the ceiling to fire mid-write (twice the 0.3 s
        # ceiling), then fail: the cancel is withheld to the end of the region
        # and wins over this error.
        time.sleep(0.6)
        raise OSError(28, "No space left on device")

    original_write = NetworkXStorage.write_nx_graph
    monkeypatch.setattr(
        NetworkXStorage, "write_nx_graph", staticmethod(_slow_failing_write)
    )

    with pytest.raises(AdminWriteHoldExceededError) as excinfo:
        await _create_alice(rag)

    message = str(excinfo.value)
    assert "IS durable" not in message
    assert "No commit of its own is known to have completed" in message
    assert "Re-read the entity or relation before retrying" in message

    # Nothing landed ...
    on_disk = NetworkXStorage.load_nx_graph(graphml_file)
    assert on_disk is None or not on_disk.has_node("Alice")
    # ... and the process is not left holding the failed operation's mutations.
    # The CancelledError bypasses the write-failure handler's ``except
    # Exception``, so without the dedicated branch they would sit in the
    # in-memory graph with nothing owed, and the next commit would publish them.
    assert graph_store._graph_dirty is False
    assert await graph_store.has_node("Alice") is False

    # Prove that end to end: a later, unrelated commit must not carry Alice.
    monkeypatch.setattr(NetworkXStorage, "write_nx_graph", staticmethod(original_write))
    assert await graph_store.index_done_callback() is True
    on_disk = NetworkXStorage.load_nx_graph(graphml_file)
    assert on_disk is None or not on_disk.has_node("Alice")

    assert status["busy"] is False and status["busy_owner"] is None


# ---------------------------------------------------------------------------
# The two time bounds and how they are configured
# ---------------------------------------------------------------------------
#
# ``admin_write_max_hold_seconds`` and ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``
# bound different things and are not derived from each other: the ceiling
# bounds the worst LEGITIMATE write, the acquire timeout bounds how long a
# caller waits before being told to retry. The ceiling IS derived from the
# instance's embedding timeout, because that round-trip runs inside the hold
# and a ceiling that ignores it would stop the retries it was sized to allow.


def _build_rag(tmp_path, **overrides):
    """A ``LightRAG`` on the default storages, built but not initialized.

    ``__post_init__`` is where the ceiling is resolved and checked, so
    construction alone is what these cases need -- no storages, no event loop.
    """
    return LightRAG(
        working_dir=str(tmp_path / f"wd-{uuid4().hex[:8]}"),
        workspace=f"admin-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
        **overrides,
    )


@pytest.mark.parametrize(
    "embedding_timeout, expected",
    [
        (30, 180.0),  # the default: 6x30 == the floor, so nothing changes
        # A raised timeout carries the ceiling with it, from the constructor
        # alone. 300 is the value that tells right from wrong: a ceiling
        # derived from the environment (180) fell below it and refused this
        # legal construction outright.
        (300, 1800.0),
        (5, 180.0),  # the floor wins for a small timeout
    ],
)
def test_the_hold_ceiling_default_follows_the_embedding_timeout(
    tmp_path, embedding_timeout, expected
):
    """``max(180, 6 x embedding timeout)``, resolved from the INSTANCE's value.

    Asserted through a real construction rather than on the helper alone: the
    defect this pins was not the arithmetic but where the input came from.
    """
    assert (
        lightrag_module._default_admin_write_hold_seconds(embedding_timeout) == expected
    )

    instance = _build_rag(tmp_path, default_embedding_timeout=embedding_timeout)
    assert instance.admin_write_max_hold_seconds == expected


def test_the_default_ceiling_covers_one_embedding_retry_storm():
    """The floor is not arbitrary: it covers what one hold cannot split.

    ``openai_embed`` retries three times with a flat 4s wait, so one embedding
    can legitimately occupy ``3 x timeout + 8s`` -- and a whole-graph GraphML
    commit follows it inside the same hold. A ceiling under that turns a slow
    but healthy write into a failure whose commit may already have landed.
    """
    for embedding_timeout in (10, 30, 60, 120):
        ceiling = lightrag_module._default_admin_write_hold_seconds(embedding_timeout)
        assert ceiling > 3 * embedding_timeout + 8


def test_an_explicit_ceiling_wins_over_the_derivation(tmp_path):
    """An operator who names a value gets it, high or low, as long as it is legal."""
    instance = _build_rag(
        tmp_path, default_embedding_timeout=30, admin_write_max_hold_seconds=45.0
    )
    assert instance.admin_write_max_hold_seconds == 45.0


def test_admin_write_bounds_follow_dotenv_and_environment_overrides(tmp_path):
    """``.env`` feeds the ceiling's derivation; both explicit env vars win.

    ``load_dotenv`` runs when ``lightrag.base`` is imported, so a ``.env``
    reaches ``default_embedding_timeout``'s field default -- and the ceiling,
    resolved from that field, follows it without reading the environment again.
    The acquire timeout keeps its own default while the ceiling grows.

    One subprocess for both halves, because these are resolved at import:
    reloading ``lightrag.lightrag`` in-process would rebind ``LightRAG`` itself
    for every test that follows, while in a child nothing follows. Run from a
    scratch cwd, since ``load_dotenv(dotenv_path=".env")`` resolves relative to
    it. The child drops ``PYTHON_DOTENV_DISABLED``, which the test suite sets
    for itself (``tests/__init__.py``), because this test is about ``.env``
    loading.
    """
    (tmp_path / ".env").write_text("EMBEDDING_TIMEOUT=300\n", encoding="utf-8")
    bare = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "EMBEDDING_TIMEOUT",
            "LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS",
            "LIGHTRAG_ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT",
            "PYTHON_DOTENV_DISABLED",
        )
    }
    script = (
        "import importlib, os\n"
        "import lightrag.lightrag as m\n"
        "f = m.LightRAG.__dataclass_fields__\n"
        "print(f['default_embedding_timeout'].default,"
        " m.ADMIN_WRITE_MAX_HOLD_SECONDS_OVERRIDE,"
        " m._default_admin_write_hold_seconds("
        "f['default_embedding_timeout'].default),"
        " m.ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT)\n"
        "os.environ['LIGHTRAG_ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT'] = '7.5'\n"
        "os.environ['LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS'] = '600'\n"
        "importlib.reload(m)\n"
        "print(m.ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT,"
        " m.ADMIN_WRITE_MAX_HOLD_SECONDS_OVERRIDE)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env={**bare, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        capture_output=True,
        text=True,
        check=True,
    )

    derived, overridden = result.stdout.splitlines()
    assert derived.split() == ["300", "None", "1800.0", "30.0"]
    assert overridden.split() == ["7.5", "600.0"]


def test_an_explicit_ceiling_below_the_embedding_timeout_is_refused(tmp_path):
    """Fatal, and it names both numbers so the operator can see which to move.

    Only an explicit ceiling can reach this now -- the derived default is 6x
    the same instance's timeout -- so it refuses a hand-written mistake.
    """
    with pytest.raises(ValueError) as excinfo:
        _build_rag(
            tmp_path, default_embedding_timeout=90, admin_write_max_hold_seconds=20.0
        )

    message = str(excinfo.value)
    assert "LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS" in message
    assert "20s" in message and "90s" in message


def test_the_startup_check_is_scoped_to_storages_that_take_the_gate(
    tmp_path, monkeypatch
):
    """A server-backed graph store never takes the hold ceiling, so it is never refused.

    Same misconfiguration as the case above; only the storage's
    ``requires_single_writer`` declaration differs.
    """
    monkeypatch.setattr(NetworkXStorage, "requires_single_writer", False)

    instance = _build_rag(
        tmp_path, default_embedding_timeout=90, admin_write_max_hold_seconds=20.0
    )

    assert instance._admin_write_gate_required() is False
    assert instance.admin_write_max_hold_seconds == 20.0


def test_an_acquire_timeout_above_the_ceiling_does_not_warn(tmp_path, monkeypatch):
    """The admin lock outlives the ceiling, so a longer wait is NOT pointless.

    An earlier revision warned here, reasoning that the ceiling releases the
    lock first. It does not: the lock is taken before the ceiling starts and
    released after it ends, and a cancellation-resistant commit runs past the
    expiry (see ``test_ceiling_firing_mid_commit_reports_the_commit_as_durable``).
    The warning pushed operators toward shorter timeouts and avoidable 409s, so
    it is gone -- and this pins that it stays gone.
    """
    monkeypatch.setattr(lightrag_module, "ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT", 900.0)

    warned: list[str] = []
    monkeypatch.setattr(
        lightrag_module.logger,
        "warning",
        lambda message, *args, **kwargs: warned.append(str(message)),
    )

    instance = _build_rag(tmp_path)

    # Asserted BEFORE touching the new attribute, so this case goes red on the
    # warning itself rather than on the field not existing yet.
    assert not [
        message for message in warned if "ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT" in message
    ]
    assert instance._admin_write_gate_required() is True
    assert instance.admin_write_max_hold_seconds < 900.0


def test_the_hold_ceiling_accessor_never_returns_none(tmp_path):
    """A partially built instance still gets a ceiling, not a TypeError.

    ``LightRAG.__new__(LightRAG)`` rigs (used by
    tests/pipeline/test_graph_keyed_locks.py) skip ``__post_init__``, so the
    resolved field is absent. Reaching ``loop.call_later`` with ``None`` fails
    as "delay must not be None", which names nothing an author could act on.
    """
    resolved = _build_rag(tmp_path)
    assert resolved._admin_write_hold_ceiling() == 180.0

    bare = LightRAG.__new__(LightRAG)
    assert bare._admin_write_hold_ceiling() == 180.0

    resolved.admin_write_max_hold_seconds = None
    assert resolved._admin_write_hold_ceiling() == 180.0

    resolved.admin_write_max_hold_seconds = 42.0
    assert resolved._admin_write_hold_ceiling() == 42.0


# ---------------------------------------------------------------------------
# Chunk tracking on a KV storage that buffers per process
#
# The pipeline's tracking writes wait in its worker's buffer until the
# document is flushed, so an admin write on another worker would merge into a
# row that lacks them. Such a KV storage asks for the gate through
# ``buffers_writes_per_process``; the graph storage's own declaration is
# switched off here so only the KV declaration can be what turns the gate on.
# ---------------------------------------------------------------------------


def test_only_the_per_process_buffered_kv_backend_declares_it():
    from lightrag.base import BaseKVStorage
    from lightrag.kg.json_kv_impl import JsonKVStorage
    from lightrag.kg.opensearch_impl import OpenSearchKVStorage

    assert OpenSearchKVStorage.buffers_writes_per_process is True
    # One mapping shared by every worker: nothing is hidden from a peer.
    assert JsonKVStorage.buffers_writes_per_process is False
    assert BaseKVStorage.buffers_writes_per_process is False


def test_a_buffered_tracking_kv_turns_the_gate_on(tmp_path, monkeypatch):
    """The opposite case, an immediate tracking KV beside a server-backed graph
    leaving the gate off, is
    ``test_the_startup_check_is_scoped_to_storages_that_take_the_gate``."""
    from lightrag.kg.json_kv_impl import JsonKVStorage

    monkeypatch.setattr(NetworkXStorage, "requires_single_writer", False)
    monkeypatch.setattr(JsonKVStorage, "buffers_writes_per_process", True)

    assert _build_rag(tmp_path)._admin_write_gate_required() is True


async def test_custom_kg_is_refused_during_ingestion_on_a_buffered_tracking_kv(
    rag, monkeypatch
):
    """The race this closes needs the pipeline's tracking writes to be pending
    in another worker's buffer; holding ``busy`` is what rules that out."""
    from lightrag.kg.json_kv_impl import JsonKVStorage

    monkeypatch.setattr(NetworkXStorage, "requires_single_writer", False)
    custom_kg = {
        "chunks": [],
        "entities": [{"entity_name": "Alice", "description": "curated"}],
        "relationships": [],
    }
    status, lock = await _status_handles(rag)
    async with lock:
        status.update({"busy": True, "busy_owner": {"token": "p", "kind": "process"}})
    try:
        monkeypatch.setattr(JsonKVStorage, "buffers_writes_per_process", True)
        with pytest.raises(AdminWriteGateRefusedError) as excinfo:
            await rag.ainsert_custom_kg(custom_kg)
        assert str(excinfo.value).startswith(ADMIN_WRITE_PIPELINE_BUSY_PREFIX)
        assert await rag.chunk_entity_relation_graph.has_node("Alice") is False

        # Without the declaration the same call is not gated at all.
        monkeypatch.setattr(JsonKVStorage, "buffers_writes_per_process", False)
        await rag.ainsert_custom_kg(custom_kg)
        assert await rag.chunk_entity_relation_graph.has_node("Alice") is True
    finally:
        async with lock:
            status.update({"busy": False, "busy_owner": None})


@pytest.fixture
def _buffered_tracking(monkeypatch):
    """Make the tracking KV class look per-process buffered and record every
    synchronous discard the gate issues, by namespace."""
    from lightrag.kg.json_kv_impl import JsonKVStorage

    discarded: list[str] = []

    def _discard(self):
        discarded.append(self.namespace)
        return 1

    monkeypatch.setattr(JsonKVStorage, "buffers_writes_per_process", True)
    monkeypatch.setattr(JsonKVStorage, "discard_buffered_writes", _discard)
    return discarded


def _tracking_namespaces(rag) -> list[str]:
    return [rag.entity_chunks.namespace, rag.relation_chunks.namespace]


async def _corpus_version_writer(rag) -> str | None:
    """Who last moved the workspace's corpus version, the record the
    query-answer cache keys on; ``None`` while nothing has moved it."""
    row = await rag.configuration_storage.get_by_id_strict(
        corpus_version_key(rag.workspace)
    )
    return None if row is None else row["updated_by"]


async def test_a_failed_admin_write_discards_buffered_tracking(rag, _buffered_tracking):
    """A failed write's tracking rows must not stay in a per-process buffer:
    released from the gate, a later flush would publish them over a newer
    commit. Dropped on the gate's failure exit, for every admin writer."""
    with pytest.raises(RuntimeError, match="boom"):
        async with rag._admin_write_gate("test"):
            raise RuntimeError("boom")

    assert _buffered_tracking == _tracking_namespaces(rag)
    # It may have mutated the graph before it failed, so answers cached
    # before it are no longer served.
    assert await _corpus_version_writer(rag) == UPDATED_BY_ADMIN_WRITE


async def test_a_cancelled_admin_write_discards_buffered_tracking(
    rag, _buffered_tracking
):
    """The exit no flow-level handler sees: a cancellation delivered while the
    body awaits its tracking flush (the hold ceiling's, a disconnected
    client's)."""
    entered = asyncio.Event()

    async def _body():
        async with rag._admin_write_gate("test"):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(_body())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert _buffered_tracking == _tracking_namespaces(rag)
    # Its mutations were given up at the gate: nothing changed for a query.
    assert await _corpus_version_writer(rag) is None


async def test_a_successful_admin_write_discards_no_tracking(
    rag, _buffered_tracking, monkeypatch
):
    version_at_drive: list[str | None] = []

    async def _drive(self, workspace):
        version_at_drive.append(await _corpus_version_writer(self))

    monkeypatch.setattr(LightRAG, "_drive_pipeline_if_deferred", _drive)

    async with rag._admin_write_gate("test"):
        # Not while the write is still in flight: a query reading the new
        # token now would cache an answer built before the write's commit.
        assert await _corpus_version_writer(rag) is None

    assert _buffered_tracking == []
    # The corpus version moved once the write was out, and BEFORE a deferred
    # pipeline run could start, so that run does not add its length to how
    # long the answers cached before the edit stay reachable.
    assert version_at_drive == [UPDATED_BY_ADMIN_WRITE]


@pytest.mark.parametrize("rewrites_neighbour_edges", [False, True])
@pytest.mark.parametrize("fails", [False, True])
async def test_an_admin_write_outside_the_full_gate_moves_the_corpus_version(
    rag, monkeypatch, rewrites_neighbour_edges, fails
):
    """Where the storages need no reservation the gate takes the admin lock
    alone (a rename, a merge, an entity deletion) or nothing at all. The edit
    changes answers on those backends just the same."""
    monkeypatch.setattr(rag, "_admin_write_gate_required", lambda: False)

    async def _write():
        async with rag._admin_write_gate(
            "test", rewrites_neighbour_edges=rewrites_neighbour_edges
        ):
            assert await _corpus_version_writer(rag) is None
            if fails:
                raise RuntimeError("boom")

    if fails:
        with pytest.raises(RuntimeError, match="boom"):
            await _write()
    else:
        await _write()

    assert await _corpus_version_writer(rag) == UPDATED_BY_ADMIN_WRITE


@pytest.mark.parametrize("full_gate", [True, False])
async def test_a_failed_corpus_version_write_reaches_the_pipeline_history(
    rag, monkeypatch, full_gate
):
    """The edit is committed, so it still succeeds; but old answers stay
    reachable, and the operator learns that where the edit's own outcome is
    shown, with the remedy -- not only in the log."""
    status, _lock = await _status_handles(rag)

    async def _down(_data):
        raise RuntimeError("config store down")

    monkeypatch.setattr(rag.configuration_storage, "upsert", _down)
    if not full_gate:
        # Backends that need no reservation: the gate holds no status itself.
        monkeypatch.setattr(rag, "_admin_write_gate_required", lambda: False)

    async with rag._admin_write_gate("test"):
        pass

    assert await _corpus_version_writer(rag) is None
    assert [m for m in status["history_messages"] if CORPUS_VERSION_REMEDY in m]


async def test_a_refused_admin_write_discards_no_tracking(rag, _buffered_tracking):
    """Refused before the body ran: the buffer is not this write's to drop."""
    status, lock = await _status_handles(rag)
    async with lock:
        status.update({"busy": True, "busy_owner": {"token": "p", "kind": "process"}})
    try:
        with pytest.raises(AdminWriteGateRefusedError):
            async with rag._admin_write_gate("test"):
                raise AssertionError("the body must not run")  # pragma: no cover
    finally:
        async with lock:
            status.update({"busy": False, "busy_owner": None})

    assert _buffered_tracking == []
    assert await _corpus_version_writer(rag) is None


async def test_an_immediate_tracking_kv_is_never_asked_to_discard(rag, monkeypatch):
    from lightrag.kg.json_kv_impl import JsonKVStorage

    calls: list[str] = []
    monkeypatch.setattr(
        JsonKVStorage,
        "discard_buffered_writes",
        lambda self: calls.append(self.namespace) or 0,
    )
    with pytest.raises(RuntimeError, match="boom"):
        async with rag._admin_write_gate("test"):
            raise RuntimeError("boom")

    assert calls == []


# ---------------------------------------------------------------------------
# ainsert_custom_kg commits through _insert_done: a tracking write that commit
# kept after a transient failure must fail the call, not outlive the gate.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("lands_on_reflush", [False, True])
async def test_ainsert_custom_kg_fails_on_a_retained_tracking_write(
    rag, monkeypatch, lands_on_reflush
):
    from lightrag.exceptions import IndexFlushError

    monkeypatch.setattr(
        type(rag.entity_chunks), "buffers_writes_per_process", True, raising=False
    )
    monkeypatch.setattr(lightrag_module, "_TRACKING_RETAINED_FLUSH_BACKOFF_SECONDS", 0)
    asks = [0]

    async def has_retained_writes():
        asks[0] += 1
        return not (lands_on_reflush and asks[0] > 1)

    monkeypatch.setattr(rag.entity_chunks, "has_retained_writes", has_retained_writes)
    discarded: list[str] = []
    monkeypatch.setattr(
        rag, "_discard_buffered_tracking_writes", lambda op: discarded.append(op)
    )
    custom_kg = {
        "chunks": [
            {"content": "Alice knows Bob.", "source_id": "chunk-1", "file_path": "f"}
        ],
        "entities": [
            {
                "entity_name": "Alice",
                "entity_type": "PERSON",
                "description": "a person",
                "source_id": "chunk-1",
                "file_path": "f",
            }
        ],
        "relationships": [],
    }

    if lands_on_reflush:
        await rag.ainsert_custom_kg(custom_kg)
        assert asks[0] == 2
        assert discarded == []
    else:
        with pytest.raises(IndexFlushError, match="not made durable"):
            await rag.ainsert_custom_kg(custom_kg)
        assert asks[0] == lightrag_module._TRACKING_RETAINED_FLUSH_RETRIES + 1
        # The gate's failure exit drops the buffered tracking writes.
        assert discarded == ["ainsert_custom_kg"]

    status, _lock = await _status_handles(rag)
    assert status["busy"] is False and status["busy_owner"] is None


# ---------------------------------------------------------------------------
# Buffered vector writes: the exclusive gate drops them on every failure exit
# while it still holds the admin lock and reservation; it leaves them alone on
# successful and refused exits. Outside the full gate, each graph operation
# drops only the vector IDs it owns so a concurrent writer's buffered IDs
# survive.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exit_kind", ["exception", "cancelled", "hold_exceeded"])
async def test_an_aborted_admin_write_discards_buffered_vector_writes_under_the_hold(
    rag, monkeypatch, exit_kind
):
    status, _lock = await _status_handles(rag)
    calls: list[dict] = []
    second_entered = asyncio.Event()

    for name in ("entities_vdb", "relationships_vdb", "chunks_vdb"):

        def _discard(*, ids=None, _name=name):
            calls.append(
                {
                    "name": _name,
                    "ids": ids,
                    "busy": status.get("busy"),
                    "owner_kind": (status.get("busy_owner") or {}).get("kind"),
                    "second_entered": second_entered.is_set(),
                }
            )
            return 1

        monkeypatch.setattr(getattr(rag, name), "discard_buffered_writes", _discard)

    entered = asyncio.Event()
    proceed = asyncio.Event()
    second_started = asyncio.Event()

    async def _first():
        async with rag._admin_write_gate("test"):
            entered.set()
            if exit_kind == "cancelled":
                await asyncio.Event().wait()
            else:
                await proceed.wait()
                if exit_kind == "exception":
                    raise RuntimeError("boom")
                raise AdminWriteHoldExceededError("hold ceiling exceeded")

    async def _second():
        second_started.set()
        async with rag._admin_write_gate("second"):
            second_entered.set()

    first_task = asyncio.create_task(_first())
    await entered.wait()
    second_task = asyncio.create_task(_second())
    await second_started.wait()
    await asyncio.sleep(0)
    assert not second_entered.is_set()

    if exit_kind == "cancelled":
        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task
    elif exit_kind == "exception":
        proceed.set()
        with pytest.raises(RuntimeError, match="boom"):
            await first_task
    else:
        proceed.set()
        with pytest.raises(AdminWriteHoldExceededError, match="hold ceiling exceeded"):
            await first_task

    assert [call["name"] for call in calls] == [
        "entities_vdb",
        "relationships_vdb",
        "chunks_vdb",
    ]
    assert all(call["ids"] is None for call in calls)
    assert all(call["busy"] is True for call in calls)
    assert all(call["owner_kind"] == "admin" for call in calls)
    assert all(call["second_entered"] is False for call in calls)

    await second_task
    assert second_entered.is_set()
    assert status["busy"] is False and status["busy_owner"] is None


@pytest.mark.parametrize("outcome", ["success", "refused"])
async def test_a_successful_or_refused_admin_write_keeps_buffered_vector_writes(
    rag, outcome
):
    status, lock = await _status_handles(rag)
    storages = [rag.entities_vdb, rag.relationships_vdb, rag.chunks_vdb]
    for storage in storages:
        await storage.upsert({"unrelated-pending-upsert": {"content": "other writer"}})
        await storage.delete(["unrelated-pending-delete"])
        assert set(storage._pending_upserts) == {"unrelated-pending-upsert"}
        assert storage._pending_deletes == {"unrelated-pending-delete"}

    if outcome == "refused":
        async with lock:
            status.update(
                {"busy": True, "busy_owner": {"token": "p", "kind": "process"}}
            )
        try:
            with pytest.raises(AdminWriteGateRefusedError):
                async with rag._admin_write_gate("test"):
                    raise AssertionError("the body must not run")  # pragma: no cover
        finally:
            async with lock:
                status.update({"busy": False, "busy_owner": None})
    else:
        async with rag._admin_write_gate("test"):
            pass

    for storage in storages:
        assert set(storage._pending_upserts) == {"unrelated-pending-upsert"}
        assert storage._pending_deletes == {"unrelated-pending-delete"}


async def _seed_unrelated_pending(storage):
    await storage.upsert({"unrelated-pending-upsert": {"content": "other writer"}})
    await storage.delete(["unrelated-pending-delete"])
    assert set(storage._pending_upserts) == {"unrelated-pending-upsert"}
    assert storage._pending_deletes == {"unrelated-pending-delete"}


def _record_scoped_discards(monkeypatch, storage):
    calls: list[set[str] | None] = []
    original = storage.discard_buffered_writes

    def _record(*, ids=None):
        calls.append(None if ids is None else set(ids))
        return original(ids=ids)

    monkeypatch.setattr(storage, "discard_buffered_writes", _record)
    return calls


async def _seed_entities(rag):
    for name in ("Alice", "Bob"):
        await rag.chunk_entity_relation_graph.upsert_node(
            name,
            {"entity_id": name, "description": "old", "source_id": "chunk-1"},
        )


async def _seed_relation(rag):
    await _seed_entities(rag)
    await rag.chunk_entity_relation_graph.upsert_edge(
        "Alice",
        "Bob",
        {
            "description": "old",
            "keywords": "old",
            "weight": 1.0,
            "source_id": "chunk-1",
        },
    )


async def _run_scoped_abort_case(
    rag, monkeypatch, storage, expected_ids, call, outcome
):
    await _seed_unrelated_pending(storage)
    calls = _record_scoped_discards(monkeypatch, storage)
    entered = asyncio.Event()

    if outcome == "failure":

        async def _fail():
            raise RuntimeError("flush failed")

        monkeypatch.setattr(storage, "index_done_callback", _fail)
        with pytest.raises(RuntimeError, match="flush failed"):
            await call()
    else:

        async def _block():
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(storage, "index_done_callback", _block)
        task = asyncio.create_task(call())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert calls == [set(expected_ids)]
    assert set(storage._pending_upserts) == {"unrelated-pending-upsert"}
    assert storage._pending_deletes == {"unrelated-pending-delete"}


@pytest.mark.parametrize("outcome", ["failure", "cancelled"])
async def test_non_exclusive_acreate_entity_abort_discards_only_its_vector_id(
    rag, monkeypatch, outcome
):
    monkeypatch.setattr(rag, "_admin_write_gate_required", lambda: False)
    await _run_scoped_abort_case(
        rag,
        monkeypatch,
        rag.entities_vdb,
        {compute_mdhash_id("Alice", prefix="ent-")},
        lambda: rag.acreate_entity(
            "Alice", {"description": "a person", "entity_type": "PERSON"}
        ),
        outcome,
    )


@pytest.mark.parametrize("outcome", ["failure", "cancelled"])
async def test_non_exclusive_acreate_relation_abort_discards_only_its_vector_id(
    rag, monkeypatch, outcome
):
    monkeypatch.setattr(rag, "_admin_write_gate_required", lambda: False)
    await _seed_entities(rag)
    await _run_scoped_abort_case(
        rag,
        monkeypatch,
        rag.relationships_vdb,
        {compute_mdhash_id("Alice" + "Bob", prefix="rel-")},
        lambda: rag.acreate_relation(
            "Alice", "Bob", {"description": "knows", "keywords": "k"}
        ),
        outcome,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failure", "cancelled"])
async def test_non_exclusive_aedit_relation_abort_discards_only_its_vector_ids(
    rag, monkeypatch, outcome
):
    monkeypatch.setattr(rag, "_admin_write_gate_required", lambda: False)
    await _seed_relation(rag)
    await _run_scoped_abort_case(
        rag,
        monkeypatch,
        rag.relationships_vdb,
        {
            compute_mdhash_id("Alice" + "Bob", prefix="rel-"),
            compute_mdhash_id("Bob" + "Alice", prefix="rel-"),
        },
        lambda: rag.aedit_relation(
            "Alice", "Bob", {"description": "updated", "keywords": "updated"}
        ),
        outcome,
    )
