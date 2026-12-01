"""Pipeline-busy guard tests for graph mutation endpoints.

These tests verify that all 7 graph-mutation endpoints refuse to operate
with HTTP 409 while the document pipeline is busy:

- POST /graph/entity/edit          (graph_routes)
- POST /graph/relation/edit        (graph_routes)
- POST /graph/entity/create        (graph_routes)
- POST /graph/relation/create      (graph_routes)
- POST /graph/entities/merge       (graph_routes)
- DELETE /graph/entity/delete      (graph_routes)
- DELETE /graph/relation/delete    (graph_routes)

The guard logic itself lives in
``lightrag.api.routers.document_routes.check_pipeline_busy_or_raise`` and is
exercised both at the endpoint integration layer (via monkeypatch, no
shared-storage dependency) and at the unit layer (against a real
``pipeline_status`` namespace).
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

# Importing routers loads ``lightrag.api.config`` which parses ``sys.argv`` via
# argparse. Stash argv so pytest's CLI flags don't trip the parser.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_graph_routes = importlib.import_module("lightrag.api.routers.graph_routes")
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

create_graph_routes = _graph_routes.create_graph_routes
create_document_routes = _document_routes.create_document_routes
check_pipeline_busy_or_raise = _document_routes.check_pipeline_busy_or_raise

pytestmark = pytest.mark.offline

_API_KEY = "test-key"
_HEADERS = {"X-API-Key": _API_KEY}


# ---------------------------------------------------------------------------
# Test scaffolding
# ---------------------------------------------------------------------------


def _make_mock_rag() -> SimpleNamespace:
    """Build a minimal LightRAG stand-in with the 7 mutation methods stubbed.

    Each ``AsyncMock`` returns a payload shaped enough to satisfy the
    endpoint's response model so the idle pass-through test can verify the
    full request path. Busy tests don't rely on these return values; the
    guard short-circuits before they're reached.
    """
    return SimpleNamespace(
        workspace="",
        aedit_entity=AsyncMock(
            return_value={
                "entity_name": "Alice",
                "description": "updated",
                "operation_summary": {
                    "merged": False,
                    "merge_status": "not_attempted",
                    "merge_error": None,
                    "operation_status": "success",
                    "target_entity": None,
                    "final_entity": "Alice",
                    "renamed": False,
                },
            }
        ),
        aedit_relation=AsyncMock(return_value={"description": "updated"}),
        acreate_entity=AsyncMock(return_value={"entity_name": "Alice"}),
        acreate_relation=AsyncMock(return_value={"src_id": "a", "tgt_id": "b"}),
        amerge_entities=AsyncMock(return_value={"merged_entity": "Alice"}),
        adelete_by_entity=AsyncMock(
            return_value=SimpleNamespace(
                status="success", message="deleted", doc_id="ignored"
            )
        ),
        adelete_by_relation=AsyncMock(
            return_value=SimpleNamespace(
                status="success", message="deleted", doc_id="ignored"
            )
        ),
    )


def _build_client(rag: SimpleNamespace) -> TestClient:
    app = FastAPI()
    app.include_router(create_graph_routes(rag, api_key=_API_KEY))
    app.include_router(create_document_routes(rag, SimpleNamespace(), api_key=_API_KEY))
    return TestClient(app)


async def _force_busy_guard(_rag) -> None:
    """Stand-in for ``check_pipeline_busy_or_raise`` that always refuses."""
    raise HTTPException(
        status_code=409,
        detail=(
            "Pipeline is busy with another operation. "
            "Wait for the running job to finish before editing "
            "the knowledge graph."
        ),
    )


async def _noop_guard(_rag) -> None:
    """Stand-in for ``check_pipeline_busy_or_raise`` that always permits."""
    return None


def _patch_guard(monkeypatch, replacement) -> None:
    """Replace the guard reference in BOTH consumer modules.

    ``graph_routes`` re-binds the name via ``from .document_routes import ...``
    so patching only ``document_routes`` would miss the graph endpoints.
    """
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", replacement)
    monkeypatch.setattr(_document_routes, "check_pipeline_busy_or_raise", replacement)


# ---------------------------------------------------------------------------
# Part A: endpoint integration -- guard refuses with 409
# ---------------------------------------------------------------------------

_ENDPOINTS = [
    pytest.param(
        "POST",
        "/graph/entity/edit",
        {"entity_name": "Alice", "updated_data": {"description": "x"}},
        id="update_entity",
    ),
    pytest.param(
        "POST",
        "/graph/relation/edit",
        {
            "source_id": "Alice",
            "target_id": "Bob",
            "updated_data": {"description": "x"},
        },
        id="update_relation",
    ),
    pytest.param(
        "POST",
        "/graph/entity/create",
        {"entity_name": "Alice", "entity_data": {"description": "x"}},
        id="create_entity",
    ),
    pytest.param(
        "POST",
        "/graph/relation/create",
        {
            "source_entity": "Alice",
            "target_entity": "Bob",
            "relation_data": {"description": "x"},
        },
        id="create_relation",
    ),
    pytest.param(
        "POST",
        "/graph/entities/merge",
        {"entities_to_change": ["Alic"], "entity_to_change_into": "Alice"},
        id="merge_entities",
    ),
    pytest.param(
        "DELETE",
        "/graph/entity/delete",
        {"entity_name": "Alice"},
        id="delete_entity",
    ),
    pytest.param(
        "DELETE",
        "/graph/relation/delete",
        {"source_entity": "Alice", "target_entity": "Bob"},
        id="delete_relation",
    ),
]


@pytest.mark.parametrize("method, path, body", _ENDPOINTS)
def test_endpoint_refuses_with_409_when_pipeline_busy(method, path, body, monkeypatch):
    rag = _make_mock_rag()
    client = _build_client(rag)
    _patch_guard(monkeypatch, _force_busy_guard)

    response = client.request(method, path, json=body, headers=_HEADERS)

    assert response.status_code == 409, response.text
    payload = response.json()
    assert "Pipeline is busy" in payload["detail"]
    # Guard must short-circuit before the underlying mutation runs.
    for attr in (
        "aedit_entity",
        "aedit_relation",
        "acreate_entity",
        "acreate_relation",
        "amerge_entities",
        "adelete_by_entity",
        "adelete_by_relation",
    ):
        getattr(rag, attr).assert_not_awaited()


def test_endpoint_passes_through_when_pipeline_idle(monkeypatch):
    """Sanity check: with an idle guard, the request reaches ``rag.aedit_entity``."""
    rag = _make_mock_rag()
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)

    response = client.post(
        "/graph/entity/edit",
        json={"entity_name": "Alice", "updated_data": {"description": "x"}},
        headers=_HEADERS,
    )

    assert response.status_code == 200, response.text
    rag.aedit_entity.assert_awaited_once()


def test_create_entity_message_uses_normalized_result_name(monkeypatch):
    rag = _make_mock_rag()
    rag.acreate_entity.return_value = {"entity_name": "A公司"}
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)

    response = client.post(
        "/graph/entity/create",
        json={
            "entity_name": "“Ａ 公 司”",
            "entity_data": {"description": "x"},
        },
        headers=_HEADERS,
    )

    assert response.status_code == 200, response.text
    assert response.json()["message"] == "Entity 'A公司' created successfully"


def test_merge_entity_message_uses_normalized_result_name(monkeypatch):
    rag = _make_mock_rag()
    rag.amerge_entities.return_value = {"entity_name": "T目标"}
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)

    response = client.post(
        "/graph/entities/merge",
        json={
            "entities_to_change": ["Ｓｏｕｒｃｅ 公 司"],
            "entity_to_change_into": "“Ｔ 目 标”",
        },
        headers=_HEADERS,
    )

    assert response.status_code == 200, response.text
    assert response.json()["message"] == ("Successfully merged 1 entities into 'T目标'")


# ---------------------------------------------------------------------------
# Part B: helper unit -- against real pipeline_status namespace
# ---------------------------------------------------------------------------


async def _with_pipeline_status(action):
    """Bootstrap pipeline_status, run ``action(pipeline_status)``, then tear down.

    ``initialize_share_data`` is idempotent within a process but
    ``finalize_share_data`` is required to release the Manager/lock state so
    repeated calls in subsequent tests start clean.
    """
    from lightrag.kg.shared_storage import (
        finalize_share_data,
        get_namespace_data,
        initialize_pipeline_status,
        initialize_share_data,
    )

    initialize_share_data()
    try:
        await initialize_pipeline_status(workspace="")
        pipeline_status = await get_namespace_data("pipeline_status", workspace="")
        await action(pipeline_status)
    finally:
        finalize_share_data()


# Only an ``admin`` holder of ``busy`` is exempt (a second REST admin write must
# reach the workspace admin lock and queue there; that is pinned end to end by
# tests/pipeline/test_admin_write_gate.py). One case per way a holder can fail
# to be identified as one: another kind, no kind, not a record, no owner.
@pytest.mark.parametrize(
    "owner",
    [
        pytest.param({"token": "p", "kind": "processing"}, id="non-admin-kind"),
        pytest.param({"token": "legacy"}, id="record-without-kind"),
        pytest.param("bare-token", id="not-a-record"),
        pytest.param(None, id="no-owner"),
    ],
)
async def test_helper_raises_409_when_busy_flag_set(owner):
    async def _do(pipeline_status):
        pipeline_status["busy"] = True
        pipeline_status["busy_owner"] = owner
        rag = SimpleNamespace(workspace="")
        with pytest.raises(HTTPException) as exc_info:
            await check_pipeline_busy_or_raise(rag)
        assert exc_info.value.status_code == 409
        assert "Pipeline is busy" in exc_info.value.detail

    await _with_pipeline_status(_do)


async def test_helper_returns_silently_when_pipeline_idle():
    async def _do(pipeline_status):
        pipeline_status["busy"] = False
        rag = SimpleNamespace(workspace="")
        # Should not raise.
        await check_pipeline_busy_or_raise(rag)

    await _with_pipeline_status(_do)


async def test_helper_raises_503_when_recovery_required():
    """A dead custom_chunks/delete/clear owner leaves ``recovery_required`` set
    and ``busy`` cleared; the graph-edit guard must still refuse (503), not wave
    the edit through onto a possibly partially-committed store."""

    async def _do(pipeline_status):
        pipeline_status["busy"] = False  # reconcile cleared it when fencing
        pipeline_status["recovery_required"] = {
            "kind": "delete",
            "owner_key": "busy_owner",
            "operation_record": {"kind": "delete", "doc_id": "doc-1"},
        }
        rag = SimpleNamespace(workspace="")
        with pytest.raises(HTTPException) as exc_info:
            await check_pipeline_busy_or_raise(rag)
        assert exc_info.value.status_code == 503
        assert "fenced" in exc_info.value.detail.lower()

    await _with_pipeline_status(_do)


async def test_helper_is_noop_when_pipeline_status_uninitialized():
    """When pipeline_status namespace was never bootstrapped the helper must pass.

    ``get_namespace_data`` raises ``PipelineNotInitializedError`` when the
    pipeline_status namespace is missing (share data initialized but the
    pipeline namespace never created); the helper swallows that error so test
    rigs without an end-to-end RAG bootstrap stay green. Mirrors the existing
    contract of ``_acquire_destructive_busy``.
    """
    from lightrag.kg.shared_storage import (
        finalize_share_data,
        initialize_share_data,
    )

    initialize_share_data()
    try:
        rag = SimpleNamespace(workspace="__never_bootstrapped__")
        # Intentionally skip ``initialize_pipeline_status``: helper should
        # catch ``PipelineNotInitializedError`` and return silently.
        await check_pipeline_busy_or_raise(rag)
    finally:
        finalize_share_data()


# ---------------------------------------------------------------------------
# Part C: the core-level admin-write gate (issue #3899) surfaces as 409 / 503
# ---------------------------------------------------------------------------
#
# ``LightRAG._admin_write_gate`` raises ``AdminWriteGateRefusedError`` from
# INSIDE the ``rag.a*`` method when another admin write holds the workspace
# admin lock past its acquire timeout, or when the pipeline holds busy /
# scanning. The routes must map it to 409 (503 when the workspace is fenced for
# recovery) and pass the gate's own wording through, since the two 409 causes
# are told apart by the leading phrase of ``detail``.

_GATE_METHOD_FOR_PATH = {
    "/graph/entity/edit": "aedit_entity",
    "/graph/relation/edit": "aedit_relation",
    "/graph/entity/create": "acreate_entity",
    "/graph/relation/create": "acreate_relation",
    "/graph/entities/merge": "amerge_entities",
    "/graph/entity/delete": "adelete_by_entity",
    "/graph/relation/delete": "adelete_by_relation",
}


@pytest.mark.parametrize("method, path, body", _ENDPOINTS)
def test_admin_lock_refusal_from_the_core_maps_to_409(method, path, body, monkeypatch):
    from lightrag.exceptions import (
        ADMIN_WRITE_LOCK_BUSY_PREFIX,
        AdminWriteGateRefusedError,
    )

    rag = _make_mock_rag()
    getattr(rag, _GATE_METHOD_FOR_PATH[path]).side_effect = AdminWriteGateRefusedError(
        f"{ADMIN_WRITE_LOCK_BUSY_PREFIX}: `x` waited 30s for the workspace admin lock.",
        fence="admin_lock",
    )
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)  # the router snapshot let it through

    response = client.request(method, path, json=body, headers=_HEADERS)

    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail.startswith(ADMIN_WRITE_LOCK_BUSY_PREFIX)
    assert not detail.startswith("Pipeline is busy")


def test_pipeline_busy_refusal_from_the_core_maps_to_409_with_its_own_phrase(
    monkeypatch,
):
    from lightrag.exceptions import (
        ADMIN_WRITE_LOCK_BUSY_PREFIX,
        ADMIN_WRITE_PIPELINE_BUSY_PREFIX,
        AdminWriteGateRefusedError,
    )
    from lightrag.kg.shared_storage import PipelineReservationConflict

    rag = _make_mock_rag()
    rag.acreate_entity.side_effect = AdminWriteGateRefusedError(
        f"{ADMIN_WRITE_PIPELINE_BUSY_PREFIX}. Wait for the running job to finish.",
        conflict=PipelineReservationConflict.BUSY,
        fence="busy",
    )
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)

    response = client.post(
        "/graph/entity/create",
        json={"entity_name": "Alice", "entity_data": {"description": "x"}},
        headers=_HEADERS,
    )

    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail.startswith(ADMIN_WRITE_PIPELINE_BUSY_PREFIX)
    assert not detail.startswith(ADMIN_WRITE_LOCK_BUSY_PREFIX)


def test_recovery_required_refusal_from_the_core_maps_to_503(monkeypatch):
    from lightrag.exceptions import AdminWriteGateRefusedError
    from lightrag.kg.shared_storage import PipelineReservationConflict

    rag = _make_mock_rag()
    rag.acreate_entity.side_effect = AdminWriteGateRefusedError(
        "Workspace is fenced for recovery.",
        conflict=PipelineReservationConflict.RECOVERY_REQUIRED,
    )
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)

    response = client.post(
        "/graph/entity/create",
        json={"entity_name": "Alice", "entity_data": {"description": "x"}},
        headers=_HEADERS,
    )

    assert response.status_code == 503, response.text


# ---------------------------------------------------------------------------
# Part D: the hold ceiling's outcome must REACH the client (issue #3899 R2.3)
# ---------------------------------------------------------------------------
#
# ``AdminWriteHoldExceededError`` is a ``TimeoutError``, so it is not a
# ``PipelineReservationConflictError`` and the endpoints' generic
# ``except Exception`` would route it through ``internal_server_error``, whose
# body is a generic message plus a correlation id. That drops the only thing the
# caller can act on: whether the storage commit was allowed to finish, and that
# the object must be re-read before the edit is retried. A client does not read
# server logs, so it would blindly retry a write that already landed -- into
# "entity already exists", or a re-applied edit. Found by the Codex review of
# PR #3901 on 81ea11d.


def _hold_exceeded(operation: str):
    """A ceiling expiry shaped like the real one: the mid-commit variant, whose
    wording is the whole point of surfacing it."""
    from lightrag.exceptions import AdminWriteHoldExceededError

    return AdminWriteHoldExceededError(
        f"Admin write `{operation}` exceeded the admin-write hold ceiling of 180s "
        "(LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS) and was stopped so it stops "
        "deferring document ingestion. It was inside a region that must not be "
        "interrupted, so that region ran to completion first: the storage commit "
        "it had started IS durable and only the work after it was skipped. "
        "Re-read the entity or relation before retrying. Raise the ceiling if "
        "the embedding round-trip legitimately takes that long."
    )


@pytest.mark.parametrize("method, path, body", _ENDPOINTS)
def test_hold_ceiling_expiry_reaches_the_client_with_actionable_detail(
    method, path, body, monkeypatch
):
    rag = _make_mock_rag()
    gate_method = _GATE_METHOD_FOR_PATH[path]
    getattr(rag, gate_method).side_effect = _hold_exceeded(gate_method)
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)  # the router snapshot let it through

    response = client.request(method, path, json=body, headers=_HEADERS)

    # 500, not a retry-suggesting status: the write may already be durable.
    assert response.status_code == 500, response.text
    detail = response.json()["detail"]
    # The two things the caller has to act on both survive the API boundary.
    assert "IS durable" in detail
    assert "Re-read the entity or relation before retrying" in detail
    assert "LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS" in detail
    # And it is NOT the sanitized generic body.
    assert "Internal server error" not in detail
    assert "error_id" not in detail


def test_an_ordinary_failure_still_gets_the_sanitized_500(monkeypatch):
    """The exemption is for the ceiling's self-authored message only. Anything
    else keeps the CWE-209 sanitized body, so a backend error still cannot leak
    hosts, paths or query fragments."""
    rag = _make_mock_rag()
    rag.acreate_entity.side_effect = RuntimeError(
        "connection to postgres://user:pw@db.internal:5432 failed"
    )
    client = _build_client(rag)
    _patch_guard(monkeypatch, _noop_guard)

    response = client.post(
        "/graph/entity/create",
        json={"entity_name": "Alice", "entity_data": {"description": "x"}},
        headers=_HEADERS,
    )

    assert response.status_code == 500, response.text
    detail = response.json()["detail"]
    assert "Internal server error" in detail
    assert "db.internal" not in detail
    assert "postgres" not in detail
