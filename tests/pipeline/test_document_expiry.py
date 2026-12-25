"""Document expiry: storing ``metadata.expires_at`` and selecting expired docs.

Covers ``normalize_document_expiry``, the enqueue stamp, ``aget_expired_doc_ids``
and ``aset_document_expiry`` on the JSON doc_status backend. The REST layer is
pinned in ``tests/api/routes/test_document_expiry_routes.py``. Design:
docs/DocumentExpiry.md.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import pytest

from lightrag.base import DocStatus
from lightrag.exceptions import (
    DocumentExpiryConflictError,
    StorageRecordNotFoundError,
)
from lightrag.kg.shared_storage import get_namespace_data
from lightrag.lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer
from lightrag.utils_pipeline import normalize_document_expiry

pytestmark = pytest.mark.offline

_NOW = datetime(2027, 1, 15, 12, 0, tzinfo=timezone.utc)


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _embed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


async def _llm(*args, **kwargs) -> str:
    return "ok"


@pytest.fixture
async def rag(tmp_path):
    instance = LightRAG(
        working_dir=str(tmp_path / "rag"),
        workspace=f"expiry_{uuid4().hex[:8]}",
        llm_model_func=_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=_embed),
        tokenizer=Tokenizer("test-tokenizer", _CharTokenizer()),
    )
    await instance.initialize_storages()
    try:
        yield instance
    finally:
        await instance.finalize_storages()


async def _seed(rag: LightRAG, doc_id: str, status: DocStatus, metadata: dict) -> None:
    # created_at follows doc_id so the keyset sweep order is deterministic.
    created = f"2026-12-01T00:00:{doc_id[-2:]}+00:00"
    await rag.doc_status.upsert(
        {
            doc_id: {
                "status": status,
                "content_summary": doc_id,
                "content_length": 1,
                "created_at": created,
                "updated_at": created,
                "file_path": f"{doc_id}.txt",
                "metadata": metadata,
            }
        }
    )


def _expiry(offset_days: int) -> str:
    return (_NOW + timedelta(days=offset_days)).isoformat()


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2027-01-31T00:00:00Z", "2027-01-31T00:00:00+00:00"),
        # No time zone is read as UTC, not as server-local time.
        ("2027-01-31T08:30:00", "2027-01-31T08:30:00+00:00"),
        # An offset is converted, not dropped.
        ("2027-01-31T08:30:00+05:30", "2027-01-31T03:00:00+00:00"),
        (
            datetime(2027, 1, 31, 1, 0, tzinfo=timezone(timedelta(hours=-2))),
            "2027-01-31T03:00:00+00:00",
        ),
        (None, None),
        ("  ", None),
    ],
)
def test_normalize_document_expiry(value, expected):
    assert normalize_document_expiry(value) == expected


@pytest.mark.parametrize("value", ["next tuesday", 1767225600])
def test_normalize_document_expiry_rejects(value):
    with pytest.raises(ValueError, match="Invalid expires_at"):
        normalize_document_expiry(value)


async def test_enqueue_stamps_expiry_on_new_documents_only(rag):
    await rag.apipeline_enqueue_documents(
        ["first body", "second body"],
        file_paths=["first.txt", "second.txt"],
        expires_at=["2027-01-31T00:00:00Z", None],
    )
    pending = await rag.doc_status.get_docs_by_statuses([DocStatus.PENDING])
    metadata = {status.file_path: status.metadata for status in pending.values()}
    assert metadata["first.txt"]["expires_at"] == "2027-01-31T00:00:00+00:00"
    assert "expires_at" not in metadata["second.txt"]


@pytest.mark.parametrize(
    "expires_at, message",
    [
        ("not a date", "Invalid expires_at"),
        (["2027-01-31T00:00:00Z"], "must match the number of documents"),
    ],
)
async def test_enqueue_rejects_bad_expiry_before_writing(rag, expires_at, message):
    with pytest.raises(ValueError, match=message):
        await rag.apipeline_enqueue_documents(
            ["first body", "second body"],
            file_paths=["first.txt", "second.txt"],
            expires_at=expires_at,
        )
    assert await rag.doc_status.get_docs_by_statuses([DocStatus.PENDING]) == {}


async def test_expired_selection_reads_only_finished_documents(rag):
    await _seed(rag, "doc-01", DocStatus.PROCESSED, {"expires_at": _expiry(-1)})
    await _seed(rag, "doc-02", DocStatus.PROCESSED, {"expires_at": _expiry(+1)})
    await _seed(rag, "doc-03", DocStatus.FAILED, {"expires_at": _expiry(-3)})
    # Still in the pipeline: never selected, even past its expiry.
    await _seed(rag, "doc-04", DocStatus.PENDING, {"expires_at": _expiry(-5)})
    await _seed(rag, "doc-05", DocStatus.PROCESSED, {})
    # An external edit the sweep cannot read is never a reason to delete.
    await _seed(rag, "doc-06", DocStatus.PROCESSED, {"expires_at": "soon"})
    # Exactly at the deadline counts as expired.
    await _seed(rag, "doc-07", DocStatus.PROCESSED, {"expires_at": _expiry(0)})

    # page_size=2 makes the sweep cross page boundaries.
    expired = await rag.aget_expired_doc_ids(now=_NOW, page_size=2)

    # Earliest expiry first.
    assert list(expired) == ["doc-03", "doc-01", "doc-07"]
    assert expired["doc-03"] == _expiry(-3)

    assert list(await rag.aget_expired_doc_ids(now=_NOW, limit=2)) == [
        "doc-03",
        "doc-01",
    ]
    # A naive ``now`` is UTC, like a naive expiry.
    naive_now = _NOW.replace(tzinfo=None) - timedelta(days=2)
    assert list(await rag.aget_expired_doc_ids(now=naive_now)) == ["doc-03"]


async def test_set_document_expiry_sets_and_clears(rag):
    await _seed(rag, "doc-11", DocStatus.PROCESSED, {"process_options": "iF"})

    stored = await rag.aset_document_expiry("doc-11", "2027-02-01T00:00:00Z")
    assert stored == "2027-02-01T00:00:00+00:00"
    row = await rag.doc_status.get_by_id("doc-11")
    # The rest of the metadata is kept.
    assert row["metadata"] == {
        "process_options": "iF",
        "expires_at": "2027-02-01T00:00:00+00:00",
    }

    assert await rag.aset_document_expiry("doc-11", None) is None
    row = await rag.doc_status.get_by_id("doc-11")
    assert row["metadata"] == {"process_options": "iF"}


async def test_set_document_expiry_refusals_leave_the_row_unchanged(rag):
    await _seed(rag, "doc-21", DocStatus.PENDING, {"expires_at": _expiry(1)})
    await _seed(rag, "doc-22", DocStatus.FAILED, {"expires_at": _expiry(2)})

    with pytest.raises(DocumentExpiryConflictError, match="only processed or failed"):
        await rag.aset_document_expiry("doc-21", None)

    pipeline_status = await get_namespace_data(
        "pipeline_status", workspace=rag.workspace
    )
    pipeline_status["busy"] = True
    try:
        with pytest.raises(DocumentExpiryConflictError, match="pipeline is busy"):
            await rag.aset_document_expiry("doc-22", None)
    finally:
        pipeline_status["busy"] = False

    with pytest.raises(ValueError, match="Invalid expires_at"):
        await rag.aset_document_expiry("doc-22", "tomorrow")
    with pytest.raises(StorageRecordNotFoundError):
        await rag.aset_document_expiry("doc-missing", None)

    assert (await rag.doc_status.get_by_id("doc-21"))["metadata"] == {
        "expires_at": _expiry(1)
    }
    assert (await rag.doc_status.get_by_id("doc-22"))["metadata"] == {
        "expires_at": _expiry(2)
    }
    # The missing document was not created by the refused write.
    assert await rag.doc_status.get_by_id("doc-missing") is None
