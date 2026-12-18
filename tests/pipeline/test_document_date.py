"""A document date lives on the doc_status row and is part of the content.

``doc_status.metadata["document_date"]`` is its only copy: ``full_docs`` and
the chunk rows never carry it, extraction reads it from the status row, and
``content_hash`` folds it in so the same text under another date is another
document.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.parser.debug import DebugDocStatus, build_debug_rag
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id
from lightrag.utils_pipeline import (
    compute_text_content_hash,
    fold_document_date_into_content_hash,
    normalize_document_date,
)

pytestmark = pytest.mark.offline

_TEXT = "Alice has led Acme since the reorganisation."


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


async def _embedding(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


def _chunking(
    tokenizer,
    content,
    split_by_character,
    split_by_character_only,
    chunk_overlap_token_size,
    chunk_token_size,
) -> list[dict]:
    return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]


@pytest.fixture(autouse=True)
def _shared_storage():
    initialize_share_data()
    yield
    finalize_share_data()


@pytest.fixture
async def rag(tmp_path):
    prompts: list[str] = []

    async def _llm(prompt, **_kwargs) -> str:
        prompts.append(prompt)
        return "<|COMPLETE|>"

    instance = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"document-date-{uuid4().hex[:8]}",
        llm_model_func=_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_embedding
        ),
        tokenizer=Tokenizer("document-date-test", _CharTokenizer()),
        chunking_func=_chunking,
        max_parallel_insert=1,
        entity_extract_max_gleaning=0,
    )
    await instance.initialize_storages()
    instance.extraction_prompts = prompts
    try:
        yield instance
    finally:
        await instance.finalize_storages()


def _doc_id(file_path: str) -> str:
    return compute_mdhash_id(file_path, prefix="doc-")


@pytest.mark.parametrize(
    "document_date", ["2018", "2018-10", "2018-10-01", "2024-02-29"]
)
def test_normalize_keeps_a_valid_date_at_its_precision(document_date):
    assert normalize_document_date(document_date) == document_date


@pytest.mark.parametrize("document_date", [None, ""])
def test_normalize_reads_blank_as_no_date(document_date):
    assert normalize_document_date(document_date) is None


@pytest.mark.parametrize(
    "document_date",
    [
        "0000",
        "2018-0",
        "2018-00",
        "2018-13",
        "2018-00-01",
        "2018-10-00",
        "2019-02-29",
        "2018-02-30",
        " ",
        " 2018",
        "2018 ",
        "2018/10/01",
        "2018-10-01T00:00:00Z",
        pytest.param("2018?", id="edtf-uncertain"),
        pytest.param("201X", id="edtf-unspecified-digit"),
        pytest.param("2018/2020", id="edtf-interval"),
        pytest.param(2018, id="not-a-string"),
    ],
)
def test_normalize_rejects_anything_else(document_date):
    with pytest.raises(ValueError, match="YYYY, YYYY-MM, or YYYY-MM-DD"):
        normalize_document_date(document_date)


def test_content_hash_fold_leaves_undated_and_incomplete_hashes_alone():
    plain = compute_text_content_hash(_TEXT)
    assert fold_document_date_into_content_hash(plain, None) == plain
    assert fold_document_date_into_content_hash(plain, "") == plain
    assert fold_document_date_into_content_hash("incomplete:doc-1", "2018") == (
        "incomplete:doc-1"
    )
    by_date = {
        date: fold_document_date_into_content_hash(plain, date)
        for date in ("2018", "2018-10", "2018-10-01")
    }
    assert len({plain, *by_date.values()}) == 4


@pytest.mark.asyncio
async def test_dated_insert_keeps_the_date_on_the_status_row_only(rag):
    await rag.ainsert(_TEXT, file_paths="organization.txt", document_date="2018-10")

    # The document id is the one an undated insert of this file would get.
    doc_id = _doc_id("organization.txt")
    status = await rag.doc_status.get_by_id(doc_id)
    full_doc = await rag.full_docs.get_by_id(doc_id)

    # Written at enqueue, carried through every transition up to PROCESSED.
    assert status["status"] == DocStatus.PROCESSED
    assert status["metadata"]["document_date"] == "2018-10"
    assert "document_date" not in full_doc
    for chunk_id in status["chunks_list"]:
        assert "document_date" not in await rag.text_chunks.get_by_id(chunk_id)

    # The date is part of the content fingerprint, on both stores.
    dated_hash = fold_document_date_into_content_hash(
        compute_text_content_hash(_TEXT), "2018-10"
    )
    assert dated_hash != compute_text_content_hash(_TEXT)
    assert status["content_hash"] == full_doc["content_hash"] == dated_hash

    # Extraction got it from the status row the worker already holds.
    (prompt,) = rag.extraction_prompts
    assert "Document date: 2018-10\n" in prompt


@pytest.mark.asyncio
async def test_the_same_text_is_a_duplicate_only_under_the_same_date(rag):
    async def enqueue(file_path: str, document_date: str | None) -> dict:
        await rag.apipeline_enqueue_documents(
            _TEXT, file_paths=file_path, document_dates=[document_date]
        )
        return await rag.doc_status.get_by_id(_doc_id(file_path))

    first = await enqueue("report-2018.txt", "2018")
    other_date = await enqueue("report-2019.txt", "2019")
    undated = await enqueue("report.txt", None)
    same_date = await enqueue("copy-of-2018.txt", "2018")

    assert first["status"] == other_date["status"] == undated["status"]
    assert first["status"] == DocStatus.PENDING
    # An undated document keeps the fingerprint it had before dates existed.
    assert undated["content_hash"] == compute_text_content_hash(_TEXT)
    assert len({r["content_hash"] for r in (first, other_date, undated)}) == 3
    # No primary row: the copy is recorded as a duplicate of the first.
    assert same_date is None

    # Re-inserting a stored document never changes its date.
    kept = await enqueue("report-2018.txt", "2020")
    assert kept["metadata"]["document_date"] == "2018"
    assert kept["content_hash"] == first["content_hash"]


@pytest.mark.asyncio
async def test_batch_dates_are_aligned_and_validated_before_any_write(rag):
    await rag.apipeline_enqueue_documents(
        input=["facts from 2018", "facts without a date", "blank date"],
        ids=["doc-2018", "doc-undated", "doc-blank"],
        document_dates=["2018-10", None, ""],
    )
    rows = await rag.doc_status.get_by_ids(["doc-2018", "doc-undated", "doc-blank"])
    assert [row["metadata"].get("document_date") for row in rows] == [
        "2018-10",
        None,
        None,
    ]

    with pytest.raises(ValueError, match="Number of document_dates"):
        await rag.apipeline_enqueue_documents(
            input=["one", "two"], ids=["doc-one", "doc-two"], document_dates=["2018"]
        )
    with pytest.raises(ValueError, match="YYYY, YYYY-MM, or YYYY-MM-DD"):
        await rag.apipeline_enqueue_documents(
            input=["valid first", "invalid second"],
            ids=["doc-valid", "doc-invalid"],
            document_dates=["2018", "2018-02-30"],
        )
    # ainsert takes one date, so it takes one document.
    with pytest.raises(ValueError, match="exactly one document"):
        await rag.ainsert(
            ["one", "two"], ids=["doc-one", "doc-two"], document_date="2018"
        )

    assert await rag.doc_status.get_by_ids(
        ["doc-one", "doc-two", "doc-valid", "doc-invalid"]
    ) == [None, None, None, None]


class _UnreadableDocStatus(DebugDocStatus):
    """A backend that is down: the best-effort ``get_by_id`` inherited from the
    shim reports a miss, and only the strict read tells the caller."""

    supports_strict_point_reads = True

    def __init__(self) -> None:
        self.field_updates: list[tuple[str, dict]] = []

    async def get_by_id_strict(self, doc_id: str):
        raise ConnectionError("doc_status is unreachable")

    async def update_doc_status_fields(self, doc_id, fields, *, missing_ok=False):
        self.field_updates.append((doc_id, fields))


@pytest.mark.asyncio
async def test_parse_time_hash_fails_when_the_status_row_cannot_be_read():
    """The parse-time fingerprint needs the date from the status row. A read
    error taken for "undated" would store the undated fingerprint, so a dated
    document could be dropped as a duplicate of an undated one: the parse must
    fail instead, before anything is written."""
    rag = build_debug_rag()
    rag.doc_status = _UnreadableDocStatus()

    with pytest.raises(ConnectionError, match="unreachable"):
        await rag._persist_parsed_full_docs(
            "doc-organization",
            {
                "content": _TEXT,
                "file_path": "organization.txt",
                "parse_format": "raw",
                "parse_engine": "legacy",
            },
        )

    assert rag.full_docs.data == {}
    assert rag.doc_status.field_updates == []
