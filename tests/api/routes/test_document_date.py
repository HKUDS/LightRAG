"""REST ingress validates a document date and forwards it to the enqueue.

The format matrix itself is pinned on ``normalize_document_date``
(``tests/pipeline/test_document_date.py``); here one bad value per endpoint
proves the endpoint runs that check before anything is written.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.chunker import chunking_by_token_size

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_dr = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

_HEADERS = {"X-API-Key": "test-key"}


class _DocStatus:
    async def get_doc_by_file_basename(self, _basename):
        return None


class _Rag:
    """Records what the routes hand to the pipeline, and runs nothing."""

    workspace = "document-date-api"
    addon_params: dict = {}
    chunking_func = chunking_by_token_size

    def __init__(self):
        self.doc_status = _DocStatus()
        self.enqueued: list[dict] = []
        self.error_documents: list = []

    async def apipeline_enqueue_documents(self, *args, **kwargs):
        self.enqueued.append(kwargs)
        return kwargs.get("track_id") or "generated-track"

    async def apipeline_process_enqueue_documents(self):
        return None

    async def apipeline_enqueue_error_documents(self, error_files, track_id=None):
        # Recorded as well as raised: the routes' broad handlers swallow the
        # exception, and the fixture checks the record.
        self.error_documents.append(error_files)
        raise AssertionError(f"unexpected enqueue error: {error_files}")


class _SpawnedTasks(set):
    """The app's managed-task set, remembering every task ever added.

    The routes drop a task from the set when it ends and only log its
    failure, so the live set alone cannot show that one failed.
    """

    def __init__(self) -> None:
        super().__init__()
        self.spawned: list[asyncio.Future] = []

    def add(self, task) -> None:
        self.spawned.append(task)
        super().add(task)


@pytest.fixture
def client(monkeypatch, tmp_path):
    async def _noop(*_args, **_kwargs):
        return None

    monkeypatch.delenv("LIGHTRAG_PARSER", raising=False)
    monkeypatch.setattr(_dr, "_reserve_enqueue_slot", _noop)
    monkeypatch.setattr(_dr, "_release_enqueue_slot", _noop)
    monkeypatch.setattr(_dr, "_reweight_enqueue_slot", _noop)
    monkeypatch.setattr(
        _dr,
        "global_args",
        SimpleNamespace(max_upload_size=None, max_texts_per_request=None),
    )
    rag = _Rag()
    app = FastAPI()
    app.state.background_tasks = _SpawnedTasks()
    app.include_router(
        _dr.create_document_routes(
            rag, _dr.DocumentManager(str(tmp_path)), api_key="test-key"
        )
    )
    with TestClient(app) as test_client:
        test_client.rag = rag
        test_client.input_dir = tmp_path
        yield test_client
    # No request of these tests may end in an error document, including one
    # written after the enqueue the test inspected.
    assert rag.error_documents == []


def _drain(client) -> None:
    """Run the routes' managed background tasks to completion and re-raise the
    failure of any of them, finished ones included.

    The endpoints answer before their enqueue runs; the tasks live on the
    app's event loop, which the TestClient portal drives.
    """

    async def _wait():
        await asyncio.gather(*client.app.state.background_tasks.spawned)

    client.portal.call(_wait)


def _post(client, path, **kwargs):
    response = client.post(path, headers=_HEADERS, **kwargs)
    _drain(client)
    return response


def _upload(client, **data):
    return _post(
        client,
        "/documents/upload",
        files={"file": ("organization.txt", b"historical facts", "text/plain")},
        data=data,
    )


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        pytest.param({"document_date": "2018-10"}, ["2018-10"], id="dated"),
        # A blank form field is an undated upload, like an omitted one.
        pytest.param({"document_date": ""}, None, id="blank"),
        pytest.param({}, None, id="omitted"),
    ],
)
def test_upload_forwards_the_form_date_to_the_enqueue(client, form, expected):
    response = _upload(client, **form)

    assert response.status_code == 200, response.text
    (enqueue,) = client.rag.enqueued
    assert enqueue["docs_format"] == "pending_parse"
    assert enqueue.get("document_dates") == expected


def test_upload_rejects_a_bad_date_before_writing_the_file(client):
    response = _upload(client, document_date="2018-02-30")

    assert response.status_code == 422
    assert "YYYY, YYYY-MM, or YYYY-MM-DD" in response.json()["detail"]
    assert client.rag.enqueued == []
    assert list(client.input_dir.iterdir()) == []


def test_text_endpoints_forward_dates_one_to_one(client):
    single = _post(
        client,
        "/documents/text",
        json={
            "text": "facts from 2018",
            "file_source": "organization-2018.txt",
            "document_date": "2018",
        },
    )
    batch = _post(
        client,
        "/documents/texts",
        json={
            "texts": ["facts from 2019", "undated facts", "blank date"],
            "file_sources": ["organization-2019.txt", "organization.txt", "blank.txt"],
            "document_dates": ["2019-10", None, ""],
        },
    )
    undated = _post(
        client,
        "/documents/text",
        json={"text": "undated facts", "file_source": "undated.txt"},
    )

    assert (single.status_code, batch.status_code, undated.status_code) == (
        200,
        200,
        200,
    )
    assert [call.get("document_dates") for call in client.rag.enqueued] == [
        ["2018"],
        # Aligned with ``texts``; a blank entry is an undated text.
        ["2019-10", None, None],
        None,
    ]


@pytest.mark.parametrize(
    ("path", "payload", "message"),
    [
        pytest.param(
            "/documents/text",
            {"text": "t", "file_source": "a.txt", "document_date": "2018/10/01"},
            "YYYY, YYYY-MM, or YYYY-MM-DD",
            id="text-bad-date",
        ),
        pytest.param(
            "/documents/texts",
            {
                "texts": ["valid", "invalid"],
                "file_sources": ["a.txt", "b.txt"],
                "document_dates": ["2018", "2018-02-30"],
            },
            "YYYY, YYYY-MM, or YYYY-MM-DD",
            id="texts-one-bad-date",
        ),
        pytest.param(
            "/documents/texts",
            {
                "texts": ["one", "two"],
                "file_sources": ["a.txt", "b.txt"],
                "document_dates": ["2018"],
            },
            "same number of items as texts",
            id="texts-misaligned",
        ),
    ],
)
def test_text_endpoints_reject_bad_dates_before_enqueue(client, path, payload, message):
    response = _post(client, path, json=payload)

    assert response.status_code == 422
    assert message in str(response.json()["detail"])
    assert client.rag.enqueued == []
