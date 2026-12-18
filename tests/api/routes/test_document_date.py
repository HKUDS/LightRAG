"""REST ingress validates a document date and forwards it to the enqueue.

The format matrix itself is pinned on ``normalize_document_date``
(``tests/pipeline/test_document_date.py``); here one bad value per endpoint
proves the endpoint runs that check before anything is written.
"""

from __future__ import annotations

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

    async def apipeline_enqueue_documents(self, *args, **kwargs):
        self.enqueued.append(kwargs)
        return kwargs.get("track_id") or "generated-track"

    async def apipeline_process_enqueue_documents(self):
        return None

    async def apipeline_enqueue_error_documents(self, error_files, track_id=None):
        raise AssertionError(f"unexpected enqueue error: {error_files}")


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
    app.state.background_tasks = set()
    app.include_router(
        _dr.create_document_routes(
            rag, _dr.DocumentManager(str(tmp_path)), api_key="test-key"
        )
    )
    with TestClient(app) as test_client:
        test_client.rag = rag
        test_client.input_dir = tmp_path
        yield test_client


def _upload(client, **data):
    return client.post(
        "/documents/upload",
        headers=_HEADERS,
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
    single = client.post(
        "/documents/text",
        headers=_HEADERS,
        json={
            "text": "facts from 2018",
            "file_source": "organization-2018.txt",
            "document_date": "2018",
        },
    )
    batch = client.post(
        "/documents/texts",
        headers=_HEADERS,
        json={
            "texts": ["facts from 2019", "undated facts", "blank date"],
            "file_sources": ["organization-2019.txt", "organization.txt", "blank.txt"],
            "document_dates": ["2019-10", None, ""],
        },
    )
    undated = client.post(
        "/documents/text",
        headers=_HEADERS,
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
    response = client.post(path, headers=_HEADERS, json=payload)

    assert response.status_code == 422
    assert message in str(response.json()["detail"])
    assert client.rag.enqueued == []
