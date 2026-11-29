"""Regression coverage for GET /documents/track_status/{track_id}.

WHY: ``status_summary`` is built by hand in the route handler rather than
through a Pydantic field, so nothing enforces that its keys match the
``status`` strings the SAME response puts on each item in ``documents``.

``doc_status.status`` is typed ``DocStatus`` (``class DocStatus(str, Enum)``
in ``lightrag/base.py``), and in a live server process it usually IS a real
enum member: ``JsonDocStatusStorage.upsert`` stores whatever object the
pipeline wrote (e.g. ``DocStatus.PROCESSED``) into its shared in-memory
dict, and the commit path never round-trips it back out of that dict,
because a str-mixin enum serializes to JSON without needing the
sanitize-then-reload path that would otherwise replace it with a plain
string (see ``JsonDocStatusStorage.index_done_callback``).

``str()`` on such an enum member returns ``"DocStatus.PROCESSED"`` on
Python 3.11 (``Enum.__str__`` wins over the ``str`` mixin for a plain
``class X(str, Enum)``, unlike ``enum.StrEnum``), not ``"processed"`` or
``"PROCESSED"``. The route's own ``get_doc_status_value`` helper already
handles exactly this enum-or-string duality correctly and is used at other
call sites in this file (e.g. the /upload and /text 409 conflict details);
this endpoint reinvented the check and got the enum branch wrong.

This was a regression introduced by 29e829113 ("Fix status key
serialization issue in get_rack_status"), which replaced
``doc_status.status.value`` with ``str(doc_status.status)`` to tolerate a
plain string status -- but broke the (more common) enum case it was
previously handling correctly.
"""

import importlib
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
_base = importlib.import_module("lightrag.base")
sys.argv = _original_argv

create_document_routes = _document_routes.create_document_routes
DocProcessingStatus = _base.DocProcessingStatus
DocStatus = _base.DocStatus

pytestmark = pytest.mark.offline


def _doc(status, suffix: str) -> DocProcessingStatus:
    return DocProcessingStatus(
        content_summary=f"{suffix} summary",
        content_length=10,
        file_path=f"{suffix}.pdf",
        status=status,
        created_at="2024-01-01T00:00:00+00:00",
        updated_at="2024-01-01T00:00:00+00:00",
        metadata={},
    )


class _FakeRagEnumStatus:
    """Mimics a live JsonDocStatusStorage: ``.status`` is a real DocStatus
    enum member, not a plain string -- see module docstring for why that is
    the realistic in-process shape, not an edge case."""

    async def aget_docs_by_track_id(self, track_id):
        return {
            "doc-1": _doc(DocStatus.PROCESSED, "doc1"),
            "doc-2": _doc(DocStatus.PROCESSED, "doc2"),
            "doc-3": _doc(DocStatus.FAILED, "doc3"),
        }


_app = FastAPI()
_app.include_router(
    create_document_routes(_FakeRagEnumStatus(), SimpleNamespace(), api_key="test-key")
)
_client = TestClient(_app)
_headers = {"X-API-Key": "test-key"}


def test_track_status_summary_keys_match_per_document_status_strings():
    response = _client.get("/documents/track_status/some-track", headers=_headers)

    assert response.status_code == 200
    payload = response.json()

    # Sanity: per-document status strings are the plain DocStatus values --
    # Pydantic serializes the DocStatusResponse.status enum field correctly.
    per_doc_statuses = {doc["status"] for doc in payload["documents"]}
    assert per_doc_statuses == {"processed", "failed"}

    # The bug: status_summary must use the SAME plain-value keys as the
    # per-document status strings above, not the Enum.__str__ spelling
    # ("DocStatus.PROCESSED") that a raw str(enum_member) produces.
    assert payload["status_summary"] == {"processed": 2, "failed": 1}
    for key in payload["status_summary"]:
        assert not key.startswith("DocStatus."), (
            f"status_summary key {key!r} leaked Enum.__str__ formatting "
            "instead of the plain DocStatus value"
        )
