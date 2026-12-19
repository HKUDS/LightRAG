"""HyDE: naive and mix search the chunk store with a hypothetical passage.

With ``QueryParam.hyde`` the query LLM writes a passage that could answer the
question; the chunk store is searched with the normalized mean of the
passage's document embedding and the question's query embedding. The passage
is cached, reported in ``metadata["hyde"]`` and keys the answer cache.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from lightrag import operate
from lightrag.base import QueryParam
from lightrag.utils import TiktokenTokenizer, Tokenizer, TruncatedResponse

pytestmark = pytest.mark.offline

QUESTION = "Which enzyme unwinds DNA at the replication fork?"
PASSAGE = "Helicase separates the two strands of the double helix ahead of the fork."

QUERY_VECTOR = [3.0, 0.0, 0.0]
PASSAGE_VECTOR = [0.0, 0.0, 0.5]
# Each normalized first, so the 6x norm difference does not tilt the mean.
EXPECTED = np.array([1.0, 0.0, 1.0], dtype=np.float32) / np.sqrt(2.0)


class _Characters:
    def encode(self, content):
        return list(map(ord, content))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


class _CacheKV:
    """The slice of BaseKVStorage that handle_cache / save_to_cache use."""

    def __init__(self, enable=True):
        self.rows = {}
        self.global_config = {"enable_llm_cache": enable}

    async def get_by_id(self, key):
        return self.rows.get(key)

    async def upsert(self, rows):
        self.rows.update(rows)


def _embedding_func():
    async def embed(texts, *, context=None, _priority=None):
        assert len(texts) == 1
        return np.array([QUERY_VECTOR if context == "query" else PASSAGE_VECTOR])

    return AsyncMock(side_effect=embed)


def _query_model(passage=PASSAGE):
    async def answer(prompt, **kwargs):
        if prompt.startswith("---Role---\nYou write short reference passages"):
            return passage
        return "final answer"

    return AsyncMock(side_effect=answer)


def _hyde_prompts(model):
    return [
        call.args[0]
        for call in model.await_args_list
        if "reference passages" in call.args[0]
    ]


@pytest.mark.parametrize(
    "query_vector,passage_vector,expected",
    [
        (QUERY_VECTOR, PASSAGE_VECTOR, EXPECTED),
        # A zero vector has no direction: the other one is used alone.
        ([0.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 1.0, 0.0]),
        ([2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
    ],
    ids=["equal-weight-mean", "zero-question", "zero-passage"],
)
def test_combine_hyde_embeddings_is_the_unit_mean_of_unit_vectors(
    query_vector, passage_vector, expected
):
    combined = operate.combine_hyde_embeddings(query_vector, passage_vector)

    np.testing.assert_allclose(combined, expected, atol=1e-6)
    assert combined.dtype == np.float32


def test_combine_hyde_embeddings_refuses_mismatched_dimensions():
    with pytest.raises(ValueError, match="different dimensions"):
        operate.combine_hyde_embeddings([1.0, 0.0], [1.0, 0.0, 0.0])


async def _naive(param_fields, model, kv=None, chunks=None):
    embed = _embedding_func()
    chunks_vdb = SimpleNamespace(
        cosine_better_than_threshold=0.2,
        embedding_func=embed,
        query=AsyncMock(
            return_value=chunks
            if chunks is not None
            else [{"id": "chunk-1", "content": "Helicase.", "file_path": "bio.md"}]
        ),
    )
    config = {
        "tokenizer": TiktokenTokenizer(),
        "role_llm_funcs": {"query": model},
        "addon_params": {"language": "English"},
    }
    result = await operate.naive_query(
        QUESTION,
        chunks_vdb,
        QueryParam(mode="naive", enable_rerank=False, **param_fields),
        config,
        hashing_kv=kv,
    )
    return result, chunks_vdb, embed


async def test_naive_query_searches_chunks_with_the_hyde_vector():
    model = _query_model()

    result, chunks_vdb, embed = await _naive(
        {"hyde": True, "only_need_context": True}, model
    )

    (prompt,) = _hyde_prompts(model)
    assert QUESTION in prompt and "English" in prompt
    assert sorted(call.kwargs["context"] for call in embed.await_args_list) == [
        "document",
        "query",
    ]
    assert [
        call.args[0]
        for call in embed.await_args_list
        if call.kwargs["context"] == "document"
    ] == [[PASSAGE]]
    sent = chunks_vdb.query.await_args.kwargs["query_embedding"]
    np.testing.assert_allclose(sent, EXPECTED, atol=1e-6)
    assert result.raw_data["metadata"]["hyde"] == {
        "applied": True,
        "passage": PASSAGE,
    }


async def test_naive_query_without_hyde_is_unchanged():
    model = _query_model()

    result, chunks_vdb, embed = await _naive({"only_need_context": True}, model)

    assert _hyde_prompts(model) == []
    embed.assert_not_awaited()
    assert chunks_vdb.query.await_args.kwargs["query_embedding"] is None
    assert "hyde" not in result.raw_data["metadata"]


async def test_an_empty_passage_falls_back_to_the_question(lightrag_log_records):
    model = _query_model(passage="<think>no idea</think>   ")

    result, chunks_vdb, embed = await _naive(
        {"hyde": True, "only_need_context": True}, model
    )

    embed.assert_not_awaited()
    assert chunks_vdb.query.await_args.kwargs["query_embedding"] is None
    assert result.raw_data["metadata"]["hyde"] == {"applied": False, "passage": ""}
    assert any(
        "wrote no passage" in record.getMessage() for record in lightrag_log_records
    )


async def test_the_passage_is_cached_and_keys_the_answer_cache():
    kv = _CacheKV()
    first_model = _query_model()
    await _naive({"hyde": True}, first_model, kv=kv)

    hyde_rows = {k: v for k, v in kv.rows.items() if k.startswith("naive:hyde:")}
    assert [row["return"] for row in hyde_rows.values()] == [PASSAGE]
    answer_rows = [k for k in kv.rows if k.startswith("naive:query:")]
    assert len(answer_rows) == 1

    # Same request again: both the passage and the answer come from the cache.
    second_model = _query_model(passage="a different passage")
    result, _, _ = await _naive({"hyde": True}, second_model, kv=kv)
    second_model.assert_not_awaited()
    assert result.content == "final answer"

    # Without HyDE the context may differ, so the HyDE answer is not served.
    plain_model = _query_model()
    await _naive({}, plain_model, kv=kv)
    assert _hyde_prompts(plain_model) == []
    assert plain_model.await_count == 1
    assert len([k for k in kv.rows if k.startswith("naive:query:")]) == 2


async def test_a_truncated_passage_is_used_but_not_cached():
    kv = _CacheKV()
    model = _query_model(passage=TruncatedResponse(PASSAGE))

    passage = await operate.generate_hyde_passage(
        QUESTION,
        QueryParam(mode="naive", hyde=True),
        {"role_llm_funcs": {"query": model}, "addon_params": {}},
        kv,
    )

    assert passage == PASSAGE
    assert not any(key.startswith("naive:hyde:") for key in kv.rows)


async def test_mix_runs_hyde_beside_keyword_extraction(monkeypatch):
    keyword_model = AsyncMock(
        return_value=json.dumps(
            {
                "high_level_keywords": ["DNA replication"],
                "low_level_keywords": ["helicase"],
            }
        )
    )
    query_model = _query_model()
    config = {
        "tokenizer": Tokenizer("characters", _Characters()),
        "role_llm_funcs": {"query": query_model, "keyword": keyword_model},
        "addon_params": {},
    }
    search = {
        "final_entities": [
            {
                "entity_name": "Helicase",
                "entity_type": "enzyme",
                "description": "Unwinds DNA",
                "source_id": "chunk-1",
            }
        ],
        "final_relations": [],
        "vector_chunks": [],
        "chunk_tracking": {},
        "query_embedding": None,
    }
    search_store = AsyncMock(return_value=search)
    monkeypatch.setattr(operate, "_perform_kg_search", search_store)
    monkeypatch.setattr(operate, "_merge_all_chunks", AsyncMock(return_value=[]))
    chunks_vdb = SimpleNamespace(embedding_func=_embedding_func())

    result = await operate.kg_query(
        QUESTION,
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        QueryParam(mode="mix", hyde=True, only_need_context=True, enable_rerank=False),
        config,
        chunks_vdb=chunks_vdb,
    )

    keyword_model.assert_awaited_once()
    assert len(_hyde_prompts(query_model)) == 1
    sent = search_store.await_args.kwargs["chunk_query_embedding"]
    np.testing.assert_allclose(sent, EXPECTED, atol=1e-6)
    assert result.raw_data["metadata"]["hyde"]["passage"] == PASSAGE


@pytest.mark.parametrize("mode", ["local", "global", "hybrid"])
async def test_graph_only_modes_ignore_hyde(monkeypatch, mode):
    keyword_model = AsyncMock(
        return_value=json.dumps(
            {
                "high_level_keywords": ["DNA replication"],
                "low_level_keywords": ["helicase"],
            }
        )
    )
    query_model = _query_model()
    config = {
        "tokenizer": Tokenizer("characters", _Characters()),
        "role_llm_funcs": {"query": query_model, "keyword": keyword_model},
        "addon_params": {},
    }
    search_store = AsyncMock(
        return_value={
            "final_entities": [
                {
                    "entity_name": "Helicase",
                    "entity_type": "enzyme",
                    "description": "Unwinds DNA",
                    "source_id": "chunk-1",
                }
            ],
            "final_relations": [],
            "vector_chunks": [],
            "chunk_tracking": {},
            "query_embedding": None,
        }
    )
    monkeypatch.setattr(operate, "_perform_kg_search", search_store)
    monkeypatch.setattr(operate, "_merge_all_chunks", AsyncMock(return_value=[]))

    result = await operate.kg_query(
        QUESTION,
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        QueryParam(mode=mode, hyde=True, only_need_context=True, enable_rerank=False),
        config,
        chunks_vdb=SimpleNamespace(embedding_func=_embedding_func()),
    )

    assert _hyde_prompts(query_model) == []
    assert search_store.await_args.kwargs["chunk_query_embedding"] is None
    assert "hyde" not in result.raw_data["metadata"]
