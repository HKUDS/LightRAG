"""Query context dates recalled chunks from their documents' status rows."""

from __future__ import annotations

import pytest

from lightrag.base import DocSchedulingRecord, DocStatus, QueryParam
from lightrag.operate import _merge_all_chunks, naive_query
from lightrag.prompt import PROMPTS
from lightrag.utils import Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline

_GUIDANCE = PROMPTS["query_document_date_guidance"]


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


class _ChunksVDB:
    cosine_better_than_threshold = 0.0

    def __init__(self):
        # A date stored on a chunk row is never trusted: chunks do not carry one.
        self.rows = [
            {
                "id": f"chunk-{name}",
                "content": "Alice leads Acme.",
                "file_path": f"organization-{name}.txt",
                "full_doc_id": f"doc-{name}",
                "document_date": "1900-01-01",
            }
            for name in ("2018", "2024", "undated")
        ]

    async def query(self, *_args, **_kwargs):
        return [dict(row) for row in self.rows]


class _DocStatus:
    """Only the lightweight batch read the query path may use."""

    def __init__(self, dates: dict[str, str | None]):
        self.dates = dates
        self.requests: list[list[str]] = []

    async def get_docs_by_ids(self, doc_ids, *, strict: bool = False):
        self.requests.append(list(doc_ids))
        return {
            doc_id: DocSchedulingRecord(
                id=doc_id,
                status=DocStatus.PROCESSED,
                created_at="2026-01-01T00:00:00+00:00",
                updated_at="2026-01-01T00:00:00+00:00",
                file_path=None,
                track_id=None,
                has_custom_chunk_journal=False,
                document_date=self.dates[doc_id],
            )
            for doc_id in doc_ids
            if doc_id in self.dates
        }


_DATES = {"doc-2018": "2018-10", "doc-2024": "2024-10-01", "doc-undated": None}


async def _naive(doc_status_db):
    captured: dict[str, str] = {}

    async def _query_model(query, **kwargs):
        captured["system_prompt"] = kwargs["system_prompt"]
        return "answer"

    result = await naive_query(
        "Who leads Acme?",
        _ChunksVDB(),
        QueryParam(
            mode="naive", enable_rerank=False, chunk_top_k=3, max_total_tokens=100_000
        ),
        {
            "tokenizer": Tokenizer("document-date-test", _CharTokenizer()),
            "role_llm_funcs": {"query": _query_model},
            "max_total_tokens": 100_000,
            "min_rerank_score": 0.0,
            "enable_content_headings": False,
            "user_prompt_prefix": "",
        },
        doc_status_db=doc_status_db,
    )
    return result, captured["system_prompt"]


@pytest.mark.asyncio
async def test_naive_prompt_dates_chunks_and_explains_the_field_once():
    doc_status = _DocStatus(_DATES)

    result, prompt = await _naive(doc_status)

    # One batched read for the distinct documents, whatever the chunk count.
    assert doc_status.requests == [["doc-2018", "doc-2024", "doc-undated"]]
    assert '"document_date": "2018-10"' in prompt
    assert '"document_date": "2024-10-01"' in prompt
    assert prompt.count('"document_date"') == 2
    assert prompt.count(_GUIDANCE) == 1
    assert prompt.index(_GUIDANCE) > prompt.index("Reference Document List")
    # The paragraph states the format, as the extraction block does.
    assert "`YYYY-MM-DD` format, shortened to `YYYY-MM` or `YYYY`" in _GUIDANCE

    chunks_by_path = {
        chunk["file_path"]: chunk for chunk in result.raw_data["data"]["chunks"]
    }
    assert chunks_by_path["organization-2018.txt"]["document_date"] == "2018-10"
    assert chunks_by_path["organization-2024.txt"]["document_date"] == "2024-10-01"
    assert "document_date" not in chunks_by_path["organization-undated.txt"]
    assert all("full_doc_id" not in chunk for chunk in chunks_by_path.values())


@pytest.mark.asyncio
async def test_naive_prompt_without_a_dated_chunk_is_the_prompt_without_dates():
    """No dated chunk in the context: no field, no paragraph, not one byte more."""
    _, undated_prompt = await _naive(_DocStatus(dict.fromkeys(_DATES)))
    _, prompt_without_doc_status = await _naive(None)

    assert undated_prompt == prompt_without_doc_status
    assert "document_date" not in undated_prompt


@pytest.mark.asyncio
async def test_kg_chunk_merge_dates_every_retrieval_source(monkeypatch):
    async def _entity_chunks(*_args, **_kwargs):
        return [
            {
                "chunk_id": "chunk-entity",
                "content": "entity context",
                "file_path": "entity.txt",
                "full_doc_id": "doc-2018",
            }
        ]

    async def _relation_chunks(*_args, **_kwargs):
        return [
            {
                "chunk_id": "chunk-relation",
                "content": "relation context",
                "file_path": "relation.txt",
                "full_doc_id": "doc-undated",
            }
        ]

    monkeypatch.setattr(
        "lightrag.operate._find_related_text_unit_from_entities", _entity_chunks
    )
    monkeypatch.setattr(
        "lightrag.operate._find_related_text_unit_from_relations", _relation_chunks
    )
    doc_status = _DocStatus(_DATES)

    merged = await _merge_all_chunks(
        filtered_entities=[{"entity_name": "Alice"}],
        filtered_relations=[{"src_id": "Alice", "tgt_id": "Acme"}],
        vector_chunks=[
            {
                "chunk_id": "chunk-vector",
                "content": "vector context",
                "file_path": "vector.txt",
                "full_doc_id": "doc-2024",
            }
        ],
        text_chunks_db=type(
            "_TextChunks", (), {"global_config": {"enable_content_headings": False}}
        )(),
        query_param=QueryParam(mode="hybrid", enable_rerank=False),
        doc_status_db=doc_status,
    )

    assert {chunk["chunk_id"]: chunk.get("document_date") for chunk in merged} == {
        "chunk-vector": "2024-10-01",
        "chunk-entity": "2018-10",
        "chunk-relation": None,
    }
    assert len(doc_status.requests) == 1
