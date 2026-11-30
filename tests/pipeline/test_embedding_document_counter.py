"""Ordinary ingestion must use the embedding adapter's document token budget."""

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, TiktokenTokenizer, Tokenizer

pytestmark = pytest.mark.offline


class _CharacterTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


@pytest.mark.asyncio
async def test_document_budget_is_enforced_before_vector_storage(tmp_path):
    document = "工单驳回"
    requests = []

    async def embed(texts: list[str]) -> np.ndarray:
        requests.extend("D:" + text for text in texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    async def unexpected_llm(*args, **kwargs):
        pytest.fail("Vector-only ingestion must not call the LLM.")

    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"document-budget-{tmp_path.name}",
        tokenizer=Tokenizer("chars", _CharacterTokenizer()),
        embedding_func=EmbeddingFunc(
            embedding_dim=2,
            func=embed,
            max_token_size=4,
            tokenizer=Tokenizer("embedding-chars", _CharacterTokenizer()),
            document_prefix="D:",
        ),
        embedding_chunk_overlap_token_size=0,
        llm_model_func=unexpected_llm,
    )
    await rag.initialize_storages()
    try:
        await rag.apipeline_enqueue_documents(
            document, ids=["doc-budget"], process_options="!"
        )
        await rag.apipeline_process_enqueue_documents()
        status = await rag.doc_status.get_by_id("doc-budget")
        assert status["status"] == "processed"
        chunks = [
            await rag.text_chunks.get_by_id(chunk_id)
            for chunk_id in status["chunks_list"]
        ]
        assert requests == ["D:工单", "D:驳回"]
        assert [(chunk["content"], chunk["tokens"]) for chunk in chunks] == [
            ("工单", 2),
            ("驳回", 2),
        ]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_openai_model_name_sets_the_embedding_budget_for_cjk(tmp_path):
    document = "请在工单详情页右上角点击驳回，并填写处理原因。"
    embedding_tokenizer = TiktokenTokenizer("text-embedding-3-large")
    limit = embedding_tokenizer.count(document) - 1
    received = []

    async def embed(texts: list[str]) -> np.ndarray:
        assert all(embedding_tokenizer.count(text) <= limit for text in texts)
        received.extend(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"openai-budget-{tmp_path.name}",
        llm_model_func=lambda: None,
        embedding_func=EmbeddingFunc(
            embedding_dim=2,
            func=embed,
            max_token_size=limit,
            model_name="text-embedding-3-large",
        ),
        embedding_chunk_overlap_token_size=0,
    )
    assert rag.tokenizer.count(document) <= limit
    await rag.initialize_storages()
    try:
        await rag.apipeline_enqueue_documents(
            document, ids=["doc-cjk"], process_options="!"
        )
        await rag.apipeline_process_enqueue_documents()
        assert (await rag.doc_status.get_by_id("doc-cjk"))["status"] == "processed"
        assert len(received) > 1
        assert "".join(received) == document
    finally:
        await rag.finalize_storages()
