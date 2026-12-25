"""``get_document_chunks``: the read-only chunk inspector behind
``LightRAG.aget_document_chunks`` and ``GET /documents/{doc_id}/chunks``."""

import pytest

from lightrag.base import DocProcessingStatus, DocStatus
from lightrag.utils_pipeline import DOCUMENT_CHUNKS_MAX_LIMIT, get_document_chunks

pytestmark = pytest.mark.offline


class _FakeKV:
    """``get_by_ids`` aligned with the ids, ``None`` for an absent row."""

    def __init__(self, rows: dict[str, dict]):
        self.rows = rows
        self.calls: list[list[str]] = []

    async def get_by_ids(self, ids):
        self.calls.append(list(ids))
        return [self.rows.get(i) for i in ids]


class _FakeDocStatus:
    def __init__(self, docs: dict):
        self.docs = docs

    async def get_by_id(self, doc_id):
        return self.docs.get(doc_id)


def _stores(status_doc):
    text_chunks = _FakeKV(
        {
            "c-0": {
                "content": "Intro text.",
                "tokens": 3,
                "chunk_order_index": 0,
                "heading": {
                    "level": 2,
                    "heading": "Scope",
                    "parent_headings": ["Guide"],
                },
            },
            "c-1": {"content": "Body text.", "tokens": 7, "chunk_order_index": 1},
            # "c-2" is listed by the document but absent from text_chunks.
            "c-3": {"content": "Tail text.", "tokens": 11, "chunk_order_index": 3},
        }
    )
    kg_refs = _FakeKV(
        {
            "c-0": {
                "entity_names": ["Alice", "Bob"],
                "relation_pairs": [["Alice", "Bob"]],
            },
            # c-1's extraction produced nothing: an empty row, not no row.
            "c-1": {"entity_names": [], "relation_pairs": []},
            # c-3 has no row at all (indexed before chunk_kg_refs existed).
        }
    )
    return _FakeDocStatus({"doc-1": status_doc}), text_chunks, kg_refs


@pytest.mark.parametrize(
    "status_doc",
    [
        pytest.param(
            {
                "status": "processed",
                "file_path": "guide.md",
                "chunks_count": 4,
                "chunks_list": ["c-0", "c-1", "c-2", "c-1", "c-3"],
            },
            id="dict-row",
        ),
        pytest.param(
            DocProcessingStatus(
                content_summary="",
                content_length=0,
                file_path="guide.md",
                status=DocStatus.PROCESSED,
                created_at="2024-01-01T00:00:00+00:00",
                updated_at="2024-01-01T00:00:00+00:00",
                chunks_count=4,
                chunks_list=["c-0", "c-1", "c-2", "c-1", "c-3"],
            ),
            id="status-object",
        ),
    ],
)
async def test_pages_chunks_in_chunks_list_order(status_doc):
    doc_status, text_chunks, kg_refs = _stores(status_doc)

    page = await get_document_chunks(
        doc_id="doc-1",
        doc_status_storage=doc_status,
        text_chunks_storage=text_chunks,
        chunk_kg_refs_storage=kg_refs,
        offset=0,
        limit=2,
    )
    assert page.status == "processed"
    assert page.file_path == "guide.md"
    assert page.chunks_count == 4
    # The repeated "c-1" is listed once.
    assert page.total == 4
    first, second = page.chunks
    assert (first.chunk_id, first.content, first.tokens, first.chunk_order_index) == (
        "c-0",
        "Intro text.",
        3,
        0,
    )
    assert first.heading == "Guide → Scope"
    assert first.entity_names == ["Alice", "Bob"]
    assert first.relation_pairs == [["Alice", "Bob"]]
    # An empty refs row means "extracted nothing", reported as empty lists.
    assert (second.chunk_id, second.entity_names, second.relation_pairs) == (
        "c-1",
        [],
        [],
    )

    page = await get_document_chunks(
        doc_id="doc-1",
        doc_status_storage=doc_status,
        text_chunks_storage=text_chunks,
        chunk_kg_refs_storage=kg_refs,
        offset=2,
        limit=2,
    )
    missing, tail = page.chunks
    assert (missing.chunk_id, missing.missing, missing.content) == ("c-2", True, None)
    # No refs row: unknown, not empty.
    assert (tail.chunk_id, tail.missing, tail.entity_names, tail.relation_pairs) == (
        "c-3",
        False,
        None,
        None,
    )
    # Only each page's ids were read.
    assert text_chunks.calls == [["c-0", "c-1"], ["c-2", "c-3"]]
    assert kg_refs.calls == text_chunks.calls


async def test_unknown_document_returns_none_without_chunk_reads():
    text_chunks, kg_refs = _FakeKV({}), _FakeKV({})

    result = await get_document_chunks(
        doc_id="nope",
        doc_status_storage=_FakeDocStatus({}),
        text_chunks_storage=text_chunks,
        chunk_kg_refs_storage=kg_refs,
    )

    assert result is None
    assert text_chunks.calls == kg_refs.calls == []


@pytest.mark.parametrize(
    ("offset", "limit"),
    [(-1, 10), (0, 0), (0, DOCUMENT_CHUNKS_MAX_LIMIT + 1)],
)
async def test_rejects_out_of_range_paging(offset, limit):
    with pytest.raises(ValueError):
        await get_document_chunks(
            doc_id="doc-1",
            doc_status_storage=_FakeDocStatus({}),
            text_chunks_storage=_FakeKV({}),
            chunk_kg_refs_storage=_FakeKV({}),
            offset=offset,
            limit=limit,
        )
