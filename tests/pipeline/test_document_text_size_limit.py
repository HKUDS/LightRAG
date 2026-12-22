"""``max_document_text_bytes``: one document's parsed text is bounded before chunking.

A document is processed as one unit, so its tokenization, chunks and extracted
entities all grow with its text; an unbounded text let one request drive the
chunker past 2 GB. The pipeline is the authoritative check (every ingestion
path reaches it); the text routes only pre-check it (tests/api/routes).
"""

import asyncio

import pytest

from lightrag.base import DocStatus
from tests.pipeline.test_custom_chunking_selector import _ingest, _new_rag

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "body, limit, expected",
    [
        # 4 characters, 12 UTF-8 bytes: a character count would let it through.
        ("汉字汉字", 10, DocStatus.FAILED),
        # Exactly at the limit (6 + 4 bytes): the bound is a maximum.
        ("汉字abcd", 10, DocStatus.PROCESSED),
        # 0 disables the check.
        ("汉字汉字", 0, DocStatus.PROCESSED),
    ],
    ids=["bytes-over", "bytes-at-limit", "disabled"],
)
def test_oversized_text_fails_before_the_chunker_runs(tmp_path, body, limit, expected):
    chunker_calls: list[str] = []

    def _chunker(tokenizer, content, split_by, split_only, overlap, size):
        chunker_calls.append(content)
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def _run():
        rag = _new_rag(tmp_path, chunking_func=_chunker, max_document_text_bytes=limit)
        await rag.initialize_storages()
        try:
            return await _ingest(rag, doc_id="doc-size", process_options="", body=body)
        finally:
            await rag.finalize_storages()

    row = asyncio.run(_run())

    assert DocStatus(row["status"]) is expected
    if expected is DocStatus.FAILED:
        assert chunker_calls == []
        assert "12 bytes" in row["error_msg"]
        assert "limit of 10" in row["error_msg"]
    else:
        assert chunker_calls == [body]
