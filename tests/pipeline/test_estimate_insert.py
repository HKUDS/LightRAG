"""Dry-run indexing estimates (``aestimate_insert`` / ``estimate_insert``)."""

from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id

pytestmark = pytest.mark.offline


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


async def _forbidden_embedding(texts: list[str]) -> np.ndarray:
    raise AssertionError("estimate must not call the embedding model")


async def _forbidden_llm(*args, **kwargs) -> str:
    raise AssertionError("estimate must not call the LLM")


async def _build_rag(tmp_path, name: str, max_gleaning: int = 1) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / name),
        workspace=f"{name}_{uuid4().hex[:8]}",
        llm_model_func=_forbidden_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=8192,
            func=_forbidden_embedding,
        ),
        tokenizer=Tokenizer("char-tokenizer", _CharTokenizer()),
        entity_extract_max_gleaning=max_gleaning,
    )
    await rag.initialize_storages()
    return rag


@pytest.mark.asyncio
async def test_estimate_insert_reports_chunk_prompt_and_embedding_totals(tmp_path):
    """New: no existing test calls a dry-run estimate (test_content_hash_dedup
    and test_chunking_snapshot_replay cover enqueue/process only)."""
    rag = await _build_rag(tmp_path, "estimate_totals")
    try:
        texts = ["abcdefghij " * 30, "second document"]
        file_paths = ["first.txt", "second.txt"]

        result = await rag.aestimate_insert(
            texts,
            file_paths=file_paths,
            chunk_options={
                "chunk_token_size": 100,
                "fixed_token": {
                    "chunk_token_size": 100,
                    "chunk_overlap_token_size": 0,
                },
            },
        )

        documents = result["documents"]
        assert [doc["file_path"] for doc in documents] == file_paths
        assert documents[0]["doc_id"] == compute_mdhash_id(
            "first.txt", prefix="doc-"
        )
        assert documents[1]["doc_id"] == compute_mdhash_id(
            "second.txt", prefix="doc-"
        )
        assert all(doc["duplicate_of"] is None for doc in documents)

        first, second = documents
        assert first["content_tokens"] == len(texts[0].strip())
        assert first["chunk_count"] >= 3
        assert first["min_chunk_tokens"] <= first["max_chunk_tokens"] <= 100
        assert first["extraction_calls"] == first["chunk_count"]
        assert first["max_gleaning_calls"] == first["chunk_count"]
        assert first["extraction_input_tokens"] > first["cacheable_prompt_tokens"] > 0
        assert first["embedding_tokens"] > 0

        assert second["chunk_count"] == 1
        assert second["max_gleaning_calls"] == 1
        assert second["max_chunk_tokens"] == len(texts[1])

        total = result["total"]
        assert total["documents"] == 2
        assert total["duplicate_documents"] == 0
        assert total["chunk_count"] == sum(
            doc["chunk_count"] for doc in documents
        )
        assert total["extraction_calls"] == sum(
            doc["extraction_calls"] for doc in documents
        )
        assert total["extraction_input_tokens"] == sum(
            doc["extraction_input_tokens"] for doc in documents
        )
        assert total["cacheable_prompt_tokens"] == sum(
            doc["cacheable_prompt_tokens"] for doc in documents
        )
        assert total["embedding_tokens"] == sum(
            doc["embedding_tokens"] for doc in documents
        )
        assert any("not estimated" in note for note in result["notes"])

        # Dry run: nothing was enqueued or written.
        assert await rag.doc_status.filter_keys(
            {doc["doc_id"] for doc in documents}
        ) == {doc["doc_id"] for doc in documents}
        assert await rag.full_docs.filter_keys(
            {doc["doc_id"] for doc in documents}
        ) == {doc["doc_id"] for doc in documents}
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_estimate_insert_reports_duplicates_and_excludes_them_from_totals(
    tmp_path,
):
    """New: extends test_content_hash_dedup's duplicate rules to a read-only
    estimate entry point that did not exist before."""
    rag = await _build_rag(tmp_path, "estimate_duplicates")
    try:
        await rag.apipeline_enqueue_documents(
            ["duplicate content"], file_paths=["original.txt"]
        )
        original_id = compute_mdhash_id("original.txt", prefix="doc-")

        result = await rag.aestimate_insert(
            ["duplicate content", "brand new content"],
            file_paths=["original.txt", "fresh.txt"],
        )

        original, fresh = result["documents"]
        assert original["duplicate_of"] == {
            "doc_id": original_id,
            "status": "pending",
            "match_kind": "file_path",
        }
        assert fresh["duplicate_of"] is None
        assert result["total"]["documents"] == 1
        assert result["total"]["duplicate_documents"] == 1
        assert result["total"]["extraction_calls"] == fresh["extraction_calls"]
        assert result["total"]["embedding_tokens"] == fresh["embedding_tokens"]

        # Same content under a different filename matches by content hash.
        content_dup = await rag.aestimate_insert(
            ["duplicate content"], file_paths=["renamed.txt"]
        )
        assert content_dup["documents"][0]["duplicate_of"]["doc_id"] == original_id
        assert content_dup["documents"][0]["duplicate_of"]["match_kind"] == "content_hash"
        assert content_dup["total"]["extraction_calls"] == 0
        assert content_dup["total"]["embedding_tokens"] == 0

        # A duplicate inside the same batch is detected against the first input.
        batch = await rag.aestimate_insert(
            ["same batch body", "same batch body"],
            file_paths=["one.txt", "two.txt"],
        )
        assert batch["documents"][0]["duplicate_of"] is None
        assert batch["documents"][1]["duplicate_of"]["status"] == "batch_duplicate"
        assert batch["documents"][1]["duplicate_of"]["match_kind"] == "content_hash"
        assert batch["total"]["documents"] == 1
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_estimate_insert_recursive_and_rejects_unsupported_chunkers(tmp_path):
    """New: sibling of test_document_routes_chunking's strategy validation,
    exercised through the estimate entry point."""
    rag = await _build_rag(tmp_path, "estimate_recursive")
    try:
        text = " ".join(f"word{i}" for i in range(80))
        result = await rag.aestimate_insert(
            [text],
            file_paths=["recursive.txt"],
            process_options="R",
            chunk_options={
                "chunk_token_size": 64,
                "recursive_character": {
                    "chunk_token_size": 64,
                    "chunk_overlap_token_size": 0,
                    "separators": [" ", ""],
                },
            },
        )
        doc = result["documents"][0]
        assert doc["chunk_count"] >= 2
        assert 0 < doc["min_chunk_tokens"] <= doc["max_chunk_tokens"] <= 64

        for unsupported in ("V", "P", "C"):
            with pytest.raises(ValueError, match="fixed_token.*recursive_character"):
                await rag.aestimate_insert(
                    [text], file_paths=["bad.txt"], process_options=unsupported
                )

        disabled_gleaning = await _build_rag(tmp_path, "estimate_gleaning", 0)
        try:
            result = await disabled_gleaning.aestimate_insert(
                ["short text"], file_paths=["short.txt"]
            )
            assert result["documents"][0]["max_gleaning_calls"] == 0
        finally:
            await disabled_gleaning.finalize_storages()
    finally:
        await rag.finalize_storages()
