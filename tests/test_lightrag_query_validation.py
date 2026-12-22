from types import SimpleNamespace

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.query_validation import (
    EmptyQueryError,
    QueryTopKError,
    RAGQueryTooShortError,
)


pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["aquery_llm", "aquery_data"])
async def test_core_rag_query_entry_points_reject_short_queries_before_storage_access(
    method_name,
):
    rag = SimpleNamespace()

    with pytest.raises(RAGQueryTooShortError):
        await getattr(LightRAG, method_name)(
            rag,
            "中",
            param=QueryParam(mode="mix"),
        )


# Both entry points call validate_query_not_empty before they look at the
# mode, and the blank spellings are test_validate_query_not_empty_rejects_blank_text:
# one node per entry point, on bypass, the mode that skips the RAG minimum.
@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["aquery_llm", "aquery_data"])
async def test_core_query_entry_points_reject_empty_queries_in_every_mode(
    method_name,
):
    """`bypass` skips retrieval, so it skips the RAG minimum — but an empty
    prompt is nothing to send to an LLM, and reaching the provider with one
    only buys an upstream error or an answer to nothing."""
    rag = SimpleNamespace()

    with pytest.raises(EmptyQueryError):
        await getattr(LightRAG, method_name)(
            rag,
            "   ",
            param=QueryParam(mode="bypass"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["aquery_llm", "aquery_data"])
async def test_core_rag_query_entry_points_reject_a_non_positive_top_k_before_storage_access(
    method_name,
):
    """The bare namespace has no storages: reaching one raises AttributeError
    instead of the refusal."""
    rag = SimpleNamespace()

    with pytest.raises(QueryTopKError, match="top_k"):
        await getattr(LightRAG, method_name)(
            rag,
            "a long enough query",
            param=QueryParam(mode="mix", top_k=0),
        )
