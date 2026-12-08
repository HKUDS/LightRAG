"""PR-1 组件一: unit tests for the cancellation-safe reservation primitives.

Covers acquire_reservation / acquire_enqueue_reservation (atomic single-update
take + reject-with-reason), with_reservation_lock / with_token_set_reservation_lock
(owner-checked, idempotent finalize), and run_to_completion (defers a caller
cancellation until the work finishes; restarts on work-task cancellation).
"""

import asyncio

import pytest

import lightrag.kg.shared_storage as shared_storage
from lightrag.kg.shared_storage import (
    acquire_enqueue_reservation,
    fence_workspace_for_recovery,
    acquire_processing_reservation,
    acquire_reservation,
    check_pipeline_status_mutation,
    has_scan_deferred_processing,
    finalize_share_data,
    get_namespace_data,
    get_namespace_lock,
    initialize_pipeline_status,
    initialize_share_data,
    release_owned_reservation,
    release_token_set_reservation,
    run_to_completion,
    with_reservation_lock,
    with_token_set_reservation_lock,
)


pytestmark = pytest.mark.offline


class _CountingStatus(dict):
    """DictProxy-shaped fake that counts remote-style method calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.copy_calls = 0
        self.get_calls = 0
        self.update_calls = 0

    def copy(self):
        self.copy_calls += 1
        return dict.copy(self)

    def get(self, key, default=None):
        self.get_calls += 1
        return super().get(key, default)

    def update(self, *args, **kwargs):
        self.update_calls += 1
        return super().update(*args, **kwargs)


class _IngressArmSpy:
    """Minimal pipeline-ingress stand-in counting auto-rescan arms."""

    def __init__(self):
        self.armed = 0

    def request_auto_rescan(self):
        self.armed += 1


# ---------------------------------------------------------------------------
# acquire_reservation — plain dict + asyncio.Lock (no shared-data needed)
# ---------------------------------------------------------------------------


@pytest.mark.offline
async def test_acquire_reservation_takes_atomically_and_rejects():
    ps = {"busy": False, "scanning": False, "busy_owner": None}
    lock = asyncio.Lock()

    result = await acquire_reservation(
        ps,
        lock,
        owner_key="busy_owner",
        owner="tok1",
        flags={"busy": True},
        reject_when=[("busy", "pipeline busy"), ("scanning", "scanning")],
    )
    assert result.acquired is True and result.message is None
    # flag and owner land together (single atomic update).
    assert ps["busy"] is True and ps["busy_owner"] == "tok1"

    result2 = await acquire_reservation(
        ps,
        lock,
        owner_key="busy_owner",
        owner="tok2",
        flags={"busy": True},
        reject_when=[("busy", "pipeline busy")],
    )
    assert result2.acquired is False and result2.message == "pipeline busy"
    assert ps["busy_owner"] == "tok1"  # untouched


@pytest.mark.offline
async def test_mutation_check_uses_one_snapshot_and_no_update_when_idle(monkeypatch):
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: False)
    ps = _CountingStatus(
        {
            "busy": False,
            "busy_owner": None,
            "scanning_owner": None,
            "pending_enqueue_tokens": {},
            "pending_enqueues": 0,
        }
    )

    result = await check_pipeline_status_mutation(ps, asyncio.Lock())

    assert result.acquired is True
    assert ps.copy_calls == 1
    assert ps.get_calls == 0
    assert ps.update_calls == 0


@pytest.mark.offline
async def test_enqueue_acquire_combines_recovery_and_reservation_update(monkeypatch):
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: True)
    monkeypatch.setattr(shared_storage, "_process_alive", lambda *_: False)
    ps = _CountingStatus(
        {
            "busy": False,
            "busy_owner": None,
            "scanning": False,
            "scanning_exclusive": False,
            "scanning_owner": None,
            "destructive_busy": False,
            "pending_enqueue_tokens": {"dead": {"pid": 999999}},
            "pending_enqueues": 1,
        }
    )

    result = await acquire_enqueue_reservation(
        ps,
        asyncio.Lock(),
        token="new",
        reject_when=(("destructive_busy", "destructive"),),
    )

    assert result.acquired is True
    assert set(ps["pending_enqueue_tokens"]) == {"new"}
    assert ps["pending_enqueues"] == 1
    assert ps.copy_calls == 1
    assert ps.get_calls == 0
    assert ps.update_calls == 1


@pytest.mark.offline
async def test_enqueue_acquire_rejects_under_manual_freeze():
    # LR2 Phase 3 §6.1/§7.2: a manual retry freeze rejects NEW enqueue
    # reservations with the dedicated MANUAL_FREEZE conflict (HTTP 409).
    ps = {
        "busy": False,
        "busy_owner": None,
        "scanning_owner": None,
        "destructive_busy": False,
        "manual_freeze_requested": True,
        "pending_enqueue_tokens": {},
        "pending_enqueues": 0,
    }

    result = await acquire_enqueue_reservation(
        ps,
        asyncio.Lock(),
        token="new",
        reject_when=(
            ("destructive_busy", "destructive"),
            ("manual_freeze_requested", "manual retry draining"),
        ),
    )

    assert result.acquired is False
    assert result.conflict is shared_storage.PipelineReservationConflict.MANUAL_FREEZE
    assert result.message == "manual retry draining"
    # No slot taken while frozen.
    assert ps["pending_enqueue_tokens"] == {} and ps["pending_enqueues"] == 0


async def test_enqueue_reservation_kind_survives_a_reweight():
    """A reservation's ``kind`` is set by the acquire that MINTS it.

    A re-weight passes no kind and must keep the stored one. Otherwise any
    caller re-weighting a token — the ``/texts`` body-parse adjustment, the
    enqueue guard narrowing to the deduped count — would silently relabel a
    source-conflict repair's guard as an ordinary enqueue, which is exactly the
    label a ``manual_drain_enqueue_stalled`` force_reset is allowed to drop.
    """
    ps = {
        "busy": False,
        "busy_owner": None,
        "scanning_owner": None,
        "destructive_busy": False,
        "pending_enqueue_tokens": {},
        "pending_enqueues": 0,
    }
    lock = asyncio.Lock()

    minted = await acquire_enqueue_reservation(
        ps,
        lock,
        token="guard",
        reject_when=(),
        weight=0,
        kind=shared_storage.SOURCE_REPAIR_RESERVATION_KIND,
    )
    assert minted.acquired

    reweighted = await acquire_enqueue_reservation(
        ps, lock, token="guard", reject_when=(), weight=4
    )
    assert reweighted.acquired

    meta = ps["pending_enqueue_tokens"]["guard"]
    assert meta["weight"] == 4
    assert (
        shared_storage.reservation_kind(meta)
        == shared_storage.SOURCE_REPAIR_RESERVATION_KIND
    )


async def test_enqueue_reservation_defaults_to_the_enqueue_kind():
    """An unlabelled holder reads as an ordinary enqueue, which is what every
    caller that takes no position on the question means."""
    ps = {
        "busy": False,
        "busy_owner": None,
        "scanning_owner": None,
        "destructive_busy": False,
        "pending_enqueue_tokens": {},
        "pending_enqueues": 0,
    }

    result = await acquire_enqueue_reservation(
        ps, asyncio.Lock(), token="upload", reject_when=(), weight=1
    )
    assert result.acquired
    assert (
        shared_storage.reservation_kind(ps["pending_enqueue_tokens"]["upload"])
        == shared_storage.ENQUEUE_RESERVATION_KIND
    )
    # Metadata that predates the field, or is not a mapping at all, reads the
    # same way rather than raising.
    assert (
        shared_storage.reservation_kind({"pid": 1})
        == shared_storage.ENQUEUE_RESERVATION_KIND
    )
    assert (
        shared_storage.reservation_kind(None) == shared_storage.ENQUEUE_RESERVATION_KIND
    )


@pytest.mark.offline
@pytest.mark.parametrize(
    "flag",
    ["scanning_exclusive", "destructive_busy", "manual_freeze_requested"],
)
async def test_reweight_of_a_registered_token_survives_a_fence_raised_after_it(
    flag,
):
    """LR2 §9.2: re-weighting a reservation taken before a fence appeared is
    NOT refused by that fence — only a brand-new reservation is.

    ``AGENTS.md`` (Pipeline concurrency contract) and the ``acquire_enqueue_reservation``
    docstring both single this out: holding a pending-enqueue reservation is
    itself the protection against every ingress fence, because
    ``scanning_exclusive``/``destructive_busy`` cannot even be raised while a
    reservation is held, and ``manual_freeze_requested``'s DRAIN_TO_IDLE is
    contractually required to wait for ``pending_enqueues`` to reach zero
    rather than refuse it. A regression that fenced re-weights too would make
    DRAIN_TO_IDLE's wait pointless: the very call it is waiting on would start
    failing instead of finishing, dropping an already-admitted request's write
    (e.g. a ``/texts`` body-parse weight correction, or the enqueue guard
    narrowing a coarse pre-body reservation to the deduped count).
    """
    reject_when = (
        ("scanning_exclusive", "classifying"),
        ("destructive_busy", "destructive"),
        ("manual_freeze_requested", "manual retry draining"),
    )
    ps = {
        "busy": False,
        "busy_owner": None,
        "scanning_owner": None,
        "scanning_exclusive": False,
        "destructive_busy": False,
        "manual_freeze_requested": False,
        "pending_enqueue_tokens": {},
        "pending_enqueues": 0,
    }
    lock = asyncio.Lock()

    # Admitted while every fence is clear.
    minted = await acquire_enqueue_reservation(
        ps, lock, token="t1", reject_when=reject_when, weight=1
    )
    assert minted.acquired

    # The fence appears AFTER the token is registered (e.g. a manual retry or
    # a scan/clear starting while this enqueue is still mid-flight).
    ps[flag] = True

    # A brand-new reservation is refused by it...
    refused = await acquire_enqueue_reservation(
        ps, lock, token="other", reject_when=reject_when, weight=1
    )
    assert refused.acquired is False
    assert set(ps["pending_enqueue_tokens"]) == {"t1"}

    # ...but re-weighting the ALREADY-REGISTERED token is not.
    reweighted = await acquire_enqueue_reservation(
        ps, lock, token="t1", reject_when=reject_when, weight=4
    )
    assert reweighted.acquired is True
    assert ps["pending_enqueue_tokens"]["t1"]["weight"] == 4
    assert set(ps["pending_enqueue_tokens"]) == {"t1"}
    assert ps["pending_enqueues"] == 1


async def test_fence_precondition_is_evaluated_inside_the_writing_lock():
    """A fence decided from evidence read under an earlier lock hold must be
    able to re-check that evidence where it writes. Otherwise a workspace that
    recovered in the gap is fenced anyway — and only a manual force_reset
    undoes that."""
    ps = {"pending_enqueue_tokens": {}}

    fenced = await fence_workspace_for_recovery(
        ps,
        asyncio.Lock(),
        kind="manual_drain_enqueue_stalled",
        message="stalled",
        precondition=lambda snapshot: bool(snapshot.get("pending_enqueue_tokens")),
    )

    assert fenced is False
    assert ps.get("recovery_required") is None


async def test_fence_writes_when_the_precondition_still_holds():
    ps = {"pending_enqueue_tokens": {"t": {"pid": 1}}}

    fenced = await fence_workspace_for_recovery(
        ps,
        asyncio.Lock(),
        kind="manual_drain_enqueue_stalled",
        message="stalled",
        precondition=lambda snapshot: bool(snapshot.get("pending_enqueue_tokens")),
    )

    assert fenced is True
    assert ps["recovery_required"]["kind"] == "manual_drain_enqueue_stalled"


async def test_an_existing_fence_is_kept_without_consulting_the_precondition():
    """First cause wins, as before: an earlier fence is more specific than a
    later generic one, and the caller still has to treat the workspace as
    fenced."""
    calls = []
    ps = {"recovery_required": {"kind": "delete", "message": "worker died"}}

    def _precondition(snapshot):
        calls.append(snapshot)
        return False

    fenced = await fence_workspace_for_recovery(
        ps,
        asyncio.Lock(),
        kind="manual_drain_enqueue_stalled",
        message="stalled",
        precondition=_precondition,
    )

    assert fenced is True
    assert ps["recovery_required"]["kind"] == "delete"
    assert calls == []


@pytest.mark.offline
def test_manual_freeze_flag_maps_to_manual_freeze_conflict():
    assert (
        shared_storage._conflict_for_status_flag("manual_freeze_requested")
        is shared_storage.PipelineReservationConflict.MANUAL_FREEZE
    )


@pytest.mark.offline
async def test_single_owner_acquire_always_honors_recovery_fence(monkeypatch):
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: True)
    monkeypatch.setattr(shared_storage, "_process_alive", lambda *_: False)
    ps = _CountingStatus(
        {
            "busy": True,
            "destructive_busy": True,
            "busy_owner": {
                "token": "dead",
                "pid": 999999,
                "kind": "clear",
            },
            "scanning_owner": None,
            "pending_enqueue_tokens": {},
            "pending_enqueues": 0,
        }
    )

    result = await acquire_reservation(
        ps,
        asyncio.Lock(),
        owner_key="busy_owner",
        owner="new",
        owner_kind="processing",
        flags={"busy": True},
        reject_when=(),
    )

    assert result.acquired is False
    assert (
        result.conflict is shared_storage.PipelineReservationConflict.RECOVERY_REQUIRED
    )
    assert ps["busy"] is False
    assert ps["busy_owner"] is None
    assert ps["recovery_required"]["kind"] == "clear"
    assert ps.copy_calls == 1
    assert ps.get_calls == 0
    assert ps.update_calls == 1


@pytest.mark.offline
async def test_owner_with_no_pid_fences_instead_of_holding_forever(monkeypatch):
    """LR2 §6.1: an owner whose liveness can NEVER be adjudicated fences the
    workspace with ``recovery_required`` and keeps its flags.

    A record with no PID has nothing to probe, ever — so ``_process_alive``
    answers ALIVE on every pass and the reclaim never fires. Left at that, the
    flags it holds (a manual freeze included) survive until the service is
    restarted, and callers see a bounded-window 409 forever with no documented
    way out. The fence turns that into a 503 plus
    ``/documents/recovery/force_reset``, WITHOUT lifting the reservation on a
    guess.
    """
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: True)
    ps = _CountingStatus(
        {
            "busy": True,
            "destructive_busy": False,
            "busy_owner": {"token": "orphan", "kind": "processing"},  # no pid
            "scanning_owner": None,
            "manual_freeze_requested": True,
            "pending_enqueue_tokens": {},
            "pending_enqueues": 0,
        }
    )

    result = await acquire_reservation(
        ps,
        asyncio.Lock(),
        owner_key="busy_owner",
        owner="new",
        owner_kind="processing",
        flags={"busy": True},
        reject_when=(),
    )

    assert result.acquired is False
    assert (
        result.conflict is shared_storage.PipelineReservationConflict.RECOVERY_REQUIRED
    )
    # Fenced, but NOT reclaimed: the flags and the owner stay put.
    assert ps["recovery_required"]["owner_key"] == "busy_owner"
    assert "no process identity" in ps["recovery_required"]["message"]
    assert ps["busy"] is True
    assert ps["busy_owner"] == {"token": "orphan", "kind": "processing"}
    assert ps["manual_freeze_requested"] is True


@pytest.mark.offline
async def test_dead_owner_without_start_id_is_still_reclaimed(monkeypatch):
    """A missing ``process_start_id`` is NOT undecidable: death is provable from
    the PID alone (only PID-*reuse* detection is lost). Such an owner must be
    reclaimed as before, never fenced — otherwise every deployment whose
    ``/proc`` start-time read failed would fence instead of recovering."""
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: True)
    monkeypatch.setattr(shared_storage, "_process_alive", lambda *_: False)
    ps = _CountingStatus(
        {
            "busy": True,
            "destructive_busy": False,
            "busy_owner": {"token": "dead", "pid": 999999, "kind": "processing"},
            "scanning_owner": None,
            "pending_enqueue_tokens": {},
            "pending_enqueues": 0,
        }
    )

    result = await acquire_reservation(
        ps,
        asyncio.Lock(),
        owner_key="busy_owner",
        owner="new",
        owner_kind="processing",
        flags={"busy": True},
        reject_when=(),
    )

    # processing is re-runnable: the slot is handed to the new owner, no fence.
    assert result.acquired is True
    assert ps.get("recovery_required") in (None, {}, False)


@pytest.mark.offline
async def test_processing_reservation_fences_busy_and_scanning(monkeypatch):
    """acquire_processing_reservation must NOT take the slot while a destructive
    op holds ``busy`` or a scan holds ``scanning_exclusive``: reading/processing
    doc_status then would race their storage rewrites. A handed-off run
    (``already_held``) already owns the slot and is exempt from both fences.
    """
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: False)
    lock = asyncio.Lock()
    flags = {"job_name": "Default Job"}
    ingress = _IngressArmSpy()

    # A clear/delete holds ``busy`` → the refusal arms the ingress auto-rescan
    # flag inside the same critical section; the destructive slot is untouched.
    busy_ps = {
        "busy": True,
        "scanning_exclusive": False,
        "busy_owner": {"token": "destructive", "pid": 1, "kind": "clear"},
        "history_messages": [],
    }
    busy_res = await acquire_processing_reservation(
        busy_ps,
        lock,
        token="proc",
        already_held=False,
        pipeline_ingress=ingress,
        flags=flags,
    )
    assert busy_res.acquired is False
    assert busy_res.conflict is shared_storage.PipelineReservationConflict.BUSY
    assert busy_ps["busy"] is True
    assert busy_ps["busy_owner"]["token"] == "destructive"
    assert ingress.armed == 1

    # A scan classification phase holds ``scanning_exclusive`` → processing is
    # refused without flipping ``busy`` mid-classification, and WITHOUT arming
    # auto-rescan (the scan_deferred_processing flag owns that handoff).
    scan_ps = {
        "busy": False,
        "scanning_exclusive": True,
        "scanning_owner": {"token": "scan", "pid": 1, "kind": "scan"},
        "history_messages": [],
    }
    scan_res = await acquire_processing_reservation(
        scan_ps,
        lock,
        token="proc",
        already_held=False,
        pipeline_ingress=ingress,
        flags=flags,
    )
    assert scan_res.acquired is False
    assert scan_res.conflict is shared_storage.PipelineReservationConflict.SCANNING
    assert scan_ps["busy"] is False
    assert scan_ps.get("busy_owner") is None
    # The turned-away request is recorded so the scan drives the queue on release.
    assert scan_ps["scan_deferred_processing"] is True
    assert ingress.armed == 1

    # A handed-off run already owns the slot: exempt from the scanning fence and
    # takes it over (owner stamped, history cleared).
    handoff_ps = {
        "busy": True,
        "scanning_exclusive": True,
        "busy_owner": {"token": "proc", "pid": 1, "kind": "processing"},
        "history_messages": ["stale"],
    }
    handoff_res = await acquire_processing_reservation(
        handoff_ps,
        lock,
        token="proc",
        already_held=True,
        pipeline_ingress=ingress,
        flags=flags,
    )
    assert handoff_res.acquired is True
    assert handoff_ps["busy"] is True
    assert handoff_ps["busy_owner"]["token"] == "proc"
    assert list(handoff_ps["history_messages"]) == []
    # Taking the slot clears any deferred-processing flag: this run drains it.
    assert handoff_ps["scan_deferred_processing"] is False
    assert ingress.armed == 1


@pytest.mark.offline
async def test_processing_reservation_busy_arm_failure_propagates(monkeypatch):
    """A busy refusal whose auto-rescan arm fails must RAISE, not return BUSY:
    a swallowed arm failure would tell the caller "the current holder will pick
    your docs up" while no committed signal exists — the loud failure leaves the
    docs PENDING for the next initial scan and tells the caller so.
    """
    monkeypatch.setattr(shared_storage, "_reservation_recovery_enabled", lambda: False)
    lock = asyncio.Lock()

    class _BrokenIngress:
        def request_auto_rescan(self):
            raise RuntimeError("manager connection lost")

    busy_ps = {
        "busy": True,
        "scanning_exclusive": False,
        "busy_owner": {"token": "destructive", "pid": 1, "kind": "clear"},
        "history_messages": [],
    }
    with pytest.raises(RuntimeError, match="manager connection lost"):
        await acquire_processing_reservation(
            busy_ps,
            lock,
            token="proc",
            already_held=False,
            pipeline_ingress=_BrokenIngress(),
            flags={"job_name": "Default Job"},
        )
    # The refusal never mutated the holder's slot.
    assert busy_ps["busy"] is True
    assert busy_ps["busy_owner"]["token"] == "destructive"


@pytest.mark.offline
async def test_has_scan_deferred_processing_is_read_only():
    """The deferred-processing check reports the flag WITHOUT clearing it — the
    clear is owned by acquire_processing_reservation when a run takes the slot, so
    a cancelled or failed post-scan drive keeps the flag for the next scan."""
    lock = asyncio.Lock()
    ps = {"scan_deferred_processing": True}
    assert await has_scan_deferred_processing(ps, lock) is True
    assert ps["scan_deferred_processing"] is True  # NOT cleared by the check
    # Missing / false → False.
    assert await has_scan_deferred_processing({}, lock) is False
    assert (
        await has_scan_deferred_processing({"scan_deferred_processing": False}, lock)
        is False
    )


# ---------------------------------------------------------------------------
# run_to_completion
# ---------------------------------------------------------------------------


@pytest.mark.offline
async def test_run_to_completion_returns_result():
    async def work():
        return 42

    assert await run_to_completion(work) == 42


@pytest.mark.offline
async def test_run_to_completion_defers_caller_cancel_until_work_done():
    gate = asyncio.Event()
    completed = False

    async def work():
        nonlocal completed
        await gate.wait()
        completed = True
        return "done"

    task = asyncio.ensure_future(run_to_completion(work))
    await asyncio.sleep(0)  # let the work task start and block on the gate

    task.cancel()
    for _ in range(3):
        await asyncio.sleep(0)

    # Deferred: the work is still running, so run_to_completion has NOT returned.
    assert not completed
    assert not task.done()

    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert completed  # work ran to completion despite the caller being cancelled


@pytest.mark.offline
async def test_run_to_completion_restarts_when_work_task_cancelled():
    calls = 0

    async def work():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncio.CancelledError()  # first attempt "cancelled"
        return "recovered"

    # A work-task cancellation is retried (idempotent release) and does NOT
    # surface as a spurious caller cancellation.
    assert await run_to_completion(work) == "recovered"
    assert calls == 2


# ---------------------------------------------------------------------------
# with_reservation_lock / with_token_set_reservation_lock (real namespace)
# ---------------------------------------------------------------------------


def _release_action(status):
    status.update({"busy": False, "busy_owner": None})
    return "released"


@pytest.mark.offline
async def test_with_reservation_lock_is_owner_checked():
    finalize_share_data()
    initialize_share_data(1)
    try:
        ws = "resv_ws"
        await initialize_pipeline_status(ws)
        ps = await get_namespace_data("pipeline_status", workspace=ws)
        lock = get_namespace_lock("pipeline_status", workspace=ws)

        result = await acquire_reservation(
            ps,
            lock,
            owner_key="busy_owner",
            owner="tok",
            flags={"busy": True},
            reject_when=[("busy", "busy")],
        )
        assert result.acquired

        # Correct owner → action runs and releases.
        res = await with_reservation_lock(
            ps, lock, owner_key="busy_owner", token="tok", action=_release_action
        )
        assert res == "released"
        assert ps["busy"] is False and ps["busy_owner"] is None

        # New owner takes the slot; a stale task with the WRONG token must no-op.
        await acquire_reservation(
            ps,
            lock,
            owner_key="busy_owner",
            owner="tok2",
            flags={"busy": True},
            reject_when=[("busy", "busy")],
        )
        ran = []

        def bad(status):
            ran.append(1)
            status.update({"busy": False, "busy_owner": None})
            return "oops"

        res2 = await with_reservation_lock(
            ps, lock, owner_key="busy_owner", token="WRONG", action=bad
        )
        assert res2 is None
        assert ran == []  # action never ran
        assert ps["busy"] is True and ps["busy_owner"] == "tok2"  # not clobbered
    finally:
        finalize_share_data()


@pytest.mark.offline
async def test_with_reservation_lock_matches_owner_record_token():
    finalize_share_data()
    initialize_share_data(1)
    try:
        ws = "resv_ws2"
        await initialize_pipeline_status(ws)
        ps = await get_namespace_data("pipeline_status", workspace=ws)
        lock = get_namespace_lock("pipeline_status", workspace=ws)

        owner = {
            "token": "tokX",
            "pid": 1,
            "process_start_id": None,
            "kind": "processing",
        }
        await acquire_reservation(
            ps,
            lock,
            owner_key="busy_owner",
            owner=owner,
            flags={"busy": True},
            reject_when=[("busy", "busy")],
        )
        assert ps["busy_owner"] == owner

        res = await with_reservation_lock(
            ps, lock, owner_key="busy_owner", token="tokX", action=_release_action
        )
        assert res == "released"
        assert ps["busy"] is False and ps["busy_owner"] is None
    finally:
        finalize_share_data()


@pytest.mark.offline
async def test_enqueue_token_set_acquire_and_idempotent_release():
    finalize_share_data()
    initialize_share_data(1)
    try:
        ws = "enq_ws"
        await initialize_pipeline_status(ws)
        ps = await get_namespace_data("pipeline_status", workspace=ws)
        lock = get_namespace_lock("pipeline_status", workspace=ws)

        res1 = await acquire_enqueue_reservation(
            ps, lock, token="e1", reject_when=[("destructive_busy", "d")]
        )
        res2 = await acquire_enqueue_reservation(
            ps, lock, token="e2", reject_when=[("destructive_busy", "d")]
        )
        assert res1.acquired and res2.acquired
        assert ps["pending_enqueues"] == 2
        assert set(ps["pending_enqueue_tokens"]) == {"e1", "e2"}

        # Release e1: count mirrors, e2 survives (concurrent enqueue contract).
        await with_token_set_reservation_lock(
            ps, lock, tokens_key="pending_enqueue_tokens", token="e1"
        )
        assert ps["pending_enqueues"] == 1
        assert set(ps["pending_enqueue_tokens"]) == {"e2"}

        # Releasing e1 again is a no-op (does not double-decrement e2's slot).
        await with_token_set_reservation_lock(
            ps, lock, tokens_key="pending_enqueue_tokens", token="e1"
        )
        assert ps["pending_enqueues"] == 1
        assert set(ps["pending_enqueue_tokens"]) == {"e2"}
    finally:
        finalize_share_data()


@pytest.mark.offline
async def test_release_owned_reservation_survives_fetch_cancellation(monkeypatch):
    """release_owned_reservation fetches pipeline_status INSIDE
    run_to_completion, so a caller cancelled while the fetch is in flight still
    releases the slot (the deferred cancel is re-raised only afterwards)."""
    finalize_share_data()
    initialize_share_data(1)
    try:
        ws = "rel_owned_cancel_ws"
        await initialize_pipeline_status(ws)
        ps = await get_namespace_data("pipeline_status", workspace=ws)
        lock = get_namespace_lock("pipeline_status", workspace=ws)
        await acquire_reservation(
            ps,
            lock,
            owner_key="busy_owner",
            owner="tok",
            flags={"busy": True, "destructive_busy": True},
            reject_when=[("busy", "busy")],
        )

        real_get = shared_storage.get_namespace_data
        entered = asyncio.Event()

        async def _slow_get(name, workspace=None):
            entered.set()
            await asyncio.sleep(0.05)
            return await real_get(name, workspace=workspace)

        monkeypatch.setattr(shared_storage, "get_namespace_data", _slow_get)

        def _release(status):
            status.update(
                {"busy": False, "destructive_busy": False, "busy_owner": None}
            )

        task = asyncio.ensure_future(
            release_owned_reservation(
                ws, owner_key="busy_owner", token="tok", action=_release
            )
        )
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert ps["busy"] is False
        assert ps["destructive_busy"] is False
        assert ps["busy_owner"] is None
    finally:
        finalize_share_data()


@pytest.mark.offline
async def test_release_token_set_reservation_survives_fetch_cancellation(monkeypatch):
    """release_token_set_reservation also fetches inside run_to_completion, so a
    cancellation during the fetch still removes the token from the set."""
    finalize_share_data()
    initialize_share_data(1)
    try:
        ws = "rel_tokset_cancel_ws"
        await initialize_pipeline_status(ws)
        ps = await get_namespace_data("pipeline_status", workspace=ws)
        lock = get_namespace_lock("pipeline_status", workspace=ws)
        await acquire_enqueue_reservation(
            ps, lock, token="e1", reject_when=[("destructive_busy", "d")]
        )
        assert ps["pending_enqueues"] == 1

        real_get = shared_storage.get_namespace_data
        entered = asyncio.Event()

        async def _slow_get(name, workspace=None):
            entered.set()
            await asyncio.sleep(0.05)
            return await real_get(name, workspace=workspace)

        monkeypatch.setattr(shared_storage, "get_namespace_data", _slow_get)

        task = asyncio.ensure_future(
            release_token_set_reservation(
                ws, tokens_key="pending_enqueue_tokens", token="e1"
            )
        )
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert ps["pending_enqueues"] == 0
        assert dict(ps["pending_enqueue_tokens"]) == {}
    finally:
        finalize_share_data()


# ---------------------------------------------------------------------------
# reservation_owner_kind -- who holds the flag, not just that it is held
# ---------------------------------------------------------------------------
#
# Public since issue #3899: `check_pipeline_busy_or_raise` has to let an
# ``admin`` holder of ``busy`` through (that request queues on the workspace
# admin lock instead of being refused) while still refusing a pipeline-owned
# one. A caller reading the record's shape itself would put that knowledge
# outside this layer, where `make_owner_record` keeps it.


@pytest.mark.parametrize(
    "kind",
    [
        "admin",
    ],
)
def test_reservation_owner_kind_reads_a_full_owner_record(kind):
    from lightrag.kg.shared_storage import make_owner_record, reservation_owner_kind

    assert reservation_owner_kind(make_owner_record("t", kind)) == kind


def test_reservation_owner_kind_is_none_when_unidentifiable():
    """Every one of these must read as "not exempt" at the call sites: a flag
    whose holder cannot be identified is exactly what a fence exists for."""
    from lightrag.kg.shared_storage import reservation_owner_kind

    assert reservation_owner_kind(None) is None  # no owner at all
    assert reservation_owner_kind("bare-token") is None  # legacy bare token
    assert reservation_owner_kind({"token": "t"}) is None  # record with no kind
    assert reservation_owner_kind({"token": "t", "kind": None}) is None
    assert reservation_owner_kind(42) is None
