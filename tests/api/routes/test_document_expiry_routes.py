"""REST contract of document expiry (docs/DocumentExpiry.md).

The storage-side selection and the locked metadata write are pinned in
``tests/pipeline/test_document_expiry.py``. Here: the request models' validation,
the status codes ``PUT /documents/{doc_id}/expiry`` maps each core outcome to,
what ``/documents/expired/delete`` hands to the shared background deletion, and
the sweeper loop surviving a failed round.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_dr = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

from lightrag.exceptions import (  # noqa: E402
    DocumentExpiryConflictError,
    StorageRecordNotFoundError,
)

pytestmark = pytest.mark.offline

_HEADERS = {"X-API-Key": "test-key"}
_EXPIRED = {"doc-a": "2027-01-01T00:00:00+00:00", "doc-b": "2027-01-02T00:00:00+00:00"}


@pytest.fixture(autouse=True)
def _shared_storage():
    """The deletion hand-off releases its reservation through shared storage."""
    from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

    initialize_share_data()
    yield
    finalize_share_data()


class _ExpiryRag:
    """Core double: records what the routes ask of ``LightRAG``."""

    workspace = "expiry-test"

    def __init__(self, expired=None, set_error=None):
        self.expired = dict(expired or {})
        self.set_error = set_error
        self.set_calls: list[tuple[str, str | None]] = []
        self.expired_calls: list[int | None] = []

    async def aget_expired_doc_ids(self, now=None, *, limit=None, page_size=500):
        self.expired_calls.append(limit)
        return dict(list(self.expired.items())[:limit])

    async def aset_document_expiry(self, doc_id, expires_at):
        self.set_calls.append((doc_id, expires_at))
        if self.set_error is not None:
            raise self.set_error
        return expires_at


def _router(rag):
    return _dr.create_document_routes(rag, SimpleNamespace(), api_key="test-key")


def _client(rag) -> TestClient:
    app = FastAPI()
    app.state.background_tasks = set()
    app.include_router(_router(rag))
    return TestClient(app)


@pytest.mark.parametrize(
    "model, payload",
    [
        (_dr.InsertTextRequest, {"text": "body"}),
        (_dr.InsertTextsRequest, {"texts": ["body"]}),
        (_dr.DocumentExpiryRequest, {}),
    ],
)
def test_request_models_normalize_and_reject_expiry(model, payload):
    accepted = model(**payload, expires_at="2027-01-31T08:30:00+05:30")
    assert accepted.expires_at == "2027-01-31T03:00:00+00:00"
    with pytest.raises(ValidationError, match="Invalid expires_at"):
        model(**payload, expires_at="next tuesday")


@pytest.mark.parametrize(
    "set_error, status_code",
    [
        (None, 200),
        (StorageRecordNotFoundError("doc-a"), 404),
        (DocumentExpiryConflictError("pipeline is busy"), 409),
    ],
)
def test_put_expiry_maps_core_outcomes(set_error, status_code):
    rag = _ExpiryRag(set_error=set_error)
    response = _client(rag).put(
        "/documents/doc-a/expiry",
        json={"expires_at": "2027-01-31T00:00:00Z"},
        headers=_HEADERS,
    )
    assert response.status_code == status_code, response.text
    # The core receives the normalized value, never the raw string.
    assert rag.set_calls == [("doc-a", "2027-01-31T00:00:00+00:00")]
    if status_code == 200:
        assert response.json() == {
            "doc_id": "doc-a",
            "expires_at": "2027-01-31T00:00:00+00:00",
        }


def test_put_expiry_rejects_invalid_value_before_the_core():
    rag = _ExpiryRag()
    response = _client(rag).put(
        "/documents/doc-a/expiry", json={"expires_at": "soon"}, headers=_HEADERS
    )
    assert response.status_code == 422
    assert rag.set_calls == []


def test_expired_dry_run_over_http_deletes_nothing(monkeypatch):
    started = []

    async def _must_not_reserve(*args, **kwargs):
        started.append(args)
        raise AssertionError("a dry run must not reserve the pipeline")

    monkeypatch.setattr(_dr, "_acquire_destructive_busy", _must_not_reserve)
    rag = _ExpiryRag(expired=_EXPIRED)
    response = _client(rag).post(
        "/documents/expired/delete",
        json={"dry_run": True, "limit": 5},
        headers=_HEADERS,
    )
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "dry_run"
    assert response.json()["expired"] == _EXPIRED
    assert rag.expired_calls == [5]
    assert started == []


async def test_expired_delete_hands_ids_to_the_shared_deletion(monkeypatch):
    deleted = []

    async def _fake_delete(
        rag, doc_manager, doc_ids, delete_file, delete_llm_cache, token
    ):
        deleted.append((doc_ids, delete_file, delete_llm_cache))
        await _dr._release_destructive_busy(rag, token)

    monkeypatch.setattr(_dr, "background_delete_documents", _fake_delete)
    router = _router(_ExpiryRag(expired=_EXPIRED))
    tasks: set = set()

    result = await router.delete_expired_documents_once(
        _dr.DeleteExpiredDocumentsRequest(delete_file=True), tasks
    )
    await asyncio.gather(*tasks)

    assert result.status == "deletion_started"
    assert deleted == [(["doc-a", "doc-b"], True, False)]


@pytest.mark.parametrize(
    "expired, acquire, status",
    [
        ({}, None, "nothing_expired"),
        (_EXPIRED, (False, "Pipeline is busy with another operation."), "busy"),
    ],
)
async def test_expired_delete_schedules_nothing(monkeypatch, expired, acquire, status):
    deleted = []

    async def _fake_delete(*args):
        deleted.append(args)

    async def _fake_acquire(*args, **kwargs):
        return acquire

    monkeypatch.setattr(_dr, "background_delete_documents", _fake_delete)
    monkeypatch.setattr(_dr, "_acquire_destructive_busy", _fake_acquire)
    tasks: set = set()

    result = await _router(_ExpiryRag(expired=expired)).delete_expired_documents_once(
        _dr.DeleteExpiredDocumentsRequest(), tasks
    )

    assert result.status == status
    assert result.expired == expired
    assert tasks == set() and deleted == []


async def test_sweeper_keeps_running_after_a_failed_round():
    calls = []
    done = asyncio.Event()

    async def _delete_once(request, managed_tasks):
        calls.append((request.delete_file, managed_tasks))
        if len(calls) == 1:
            raise RuntimeError("doc_status unreachable")
        if len(calls) == 2:
            return SimpleNamespace(status="busy", expired=_EXPIRED, message="busy")
        done.set()
        return SimpleNamespace(status="nothing_expired", expired={}, message="")

    marker: set = set()
    sweeper = asyncio.create_task(
        _dr.run_document_expiry_sweeper(_delete_once, marker, 0, delete_file=True)
    )
    await asyncio.wait_for(done.wait(), timeout=5)
    sweeper.cancel()
    await asyncio.wait([sweeper])

    assert sweeper.cancelled()
    assert len(calls) >= 3
    assert all(call == (True, marker) for call in calls)
