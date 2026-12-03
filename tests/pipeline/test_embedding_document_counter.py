"""Ordinary ingestion must use the embedding adapter's document token budget."""

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, TiktokenTokenizer, Tokenizer

pytestmark = pytest.mark.offline

_OPENAI_MODEL = "text-embedding-3-large"


class _CharacterTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def _long_english_document(content_tokenizer: Tokenizer) -> str:
    """The reproduction text: 12,304 content tokens of English."""
    paragraph = (
        "The interoperability and parametrization of decentralized authentication "
        "systems depend on synchronization, reproducibility, and cross-organizational "
        "governance. Administrators validate multitenancy, anonymization, and "
        "interoperability. "
    )
    source = "".join(f"Record {index}. {paragraph}" for index in range(1000))
    document = content_tokenizer.decode(content_tokenizer.encode(source)[:12304])
    assert len(content_tokenizer.encode(document)) == 12304
    return document


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("document", "limit", "explicit_prefix"),
    [
        # An explicit counter object plus a document prefix: both tokenizers
        # count characters, so only the 2-token prefix forces the split.
        pytest.param("工单驳回", 4, "D:", id="explicit-counter-with-prefix"),
        # No configuration: the model name alone selects cl100k_base, which
        # counts more than the o200k_base content tokenizer on both texts.
        pytest.param(
            "请在工单详情页右上角点击驳回，并填写处理原因。",
            19,
            None,
            id="model-name-cjk",
        ),
        pytest.param(None, 8192, None, id="model-name-long-english"),
    ],
)
async def test_document_budget_is_enforced_before_vector_storage(
    tmp_path, document, limit, explicit_prefix
):
    if explicit_prefix:
        content_tokenizer = Tokenizer("chars", _CharacterTokenizer())
        embedding_tokenizer = Tokenizer("embedding-chars", _CharacterTokenizer())
        embedding_options = {
            "tokenizer": embedding_tokenizer,
            "document_prefix": explicit_prefix,
        }
        rag_options = {"tokenizer": content_tokenizer}
    else:
        content_tokenizer = TiktokenTokenizer("gpt-4o-mini")
        embedding_tokenizer = TiktokenTokenizer(_OPENAI_MODEL)
        embedding_options = {"model_name": _OPENAI_MODEL}
        rag_options = {}
    prefix = explicit_prefix or ""
    if document is None:
        document = _long_english_document(content_tokenizer)

    # The setup reaches the branch: the first chunk the content tokenizer
    # alone would cut is over the limit as the embedding model counts it.
    legacy_first_chunk = content_tokenizer.decode(
        content_tokenizer.encode(document)[:limit]
    )
    assert embedding_tokenizer.count(prefix + legacy_first_chunk) > limit
    received = []

    async def embed(texts: list[str]) -> np.ndarray:
        received.extend(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    async def unexpected_llm(*args, **kwargs):
        pytest.fail("Vector-only ingestion must not call the LLM.")

    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"document-budget-{tmp_path.name}",
        llm_model_func=unexpected_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=2, func=embed, max_token_size=limit, **embedding_options
        ),
        chunk_token_size=20000,
        embedding_chunk_overlap_token_size=0,
        **rag_options,
    )
    await rag.initialize_storages()
    try:
        await rag.apipeline_enqueue_documents(
            document, ids=["doc-budget"], process_options="F!"
        )
        await rag.apipeline_process_enqueue_documents()
        status = await rag.doc_status.get_by_id("doc-budget")
        assert status["status"] == "processed", status
        assert len(received) == 2
        assert [
            embedding_tokenizer.count(prefix + text) > limit for text in received
        ] == [
            False,
            False,
        ]
        assert "".join(received) == document
        chunks = [
            await rag.text_chunks.get_by_id(chunk_id)
            for chunk_id in status["chunks_list"]
        ]
        assert [chunk["content"] for chunk in chunks] == received
        assert [chunk["tokens"] for chunk in chunks] == [
            content_tokenizer.count(text) for text in received
        ]
    finally:
        await rag.finalize_storages()
