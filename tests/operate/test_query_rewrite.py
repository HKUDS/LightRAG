"""History-aware query rewriting (``QueryParam.rewrite_query_with_history``).

A follow-up such as "Where is it headquartered?" names nothing the index can
match. With the switch on and a conversation history present, the keyword LLM
rewrites it into a standalone query first; keyword extraction, vector search
and reranking use the rewrite, while the answer prompt keeps the original
question. Without the switch, or without history, nothing changes.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG, operate
from lightrag.base import QueryParam
from lightrag.constants import (
    DEFAULT_QUERY_REWRITE_HISTORY_MESSAGES,
    DEFAULT_QUERY_REWRITE_MESSAGE_CHARS,
)
from lightrag.utils import Tokenizer, TruncatedResponse

pytestmark = pytest.mark.offline

# Both >= 50 characters, so an empty keyword reply leaves mix mode with its
# chunk search alone instead of turning the query into a keyword.
_FOLLOW_UP = "And where exactly is that company headquartered these days?"
_STANDALONE = (
    "Where is Acme Robotics Corporation, the warehouse robot maker, headquartered?"
)
_HISTORY = [
    {"role": "user", "content": "Which company builds the Model K warehouse robot?"},
    {"role": "assistant", "content": "Acme Robotics Corporation builds it."},
]


def _keyword_model(rewrite_reply=_STANDALONE):
    """Answers the rewrite prompt with ``rewrite_reply`` and keywords with []."""

    async def reply(prompt, **_kwargs):
        if "---Standalone Query---" in prompt:
            if isinstance(rewrite_reply, Exception):
                raise rewrite_reply
            return rewrite_reply
        return json.dumps({"high_level_keywords": [], "low_level_keywords": []})

    return AsyncMock(side_effect=reply)


def _tokenizer():
    return Tokenizer(
        "utf8",
        SimpleNamespace(encode=str.encode, decode=lambda ids: bytes(ids).decode()),
    )


def _rag(keyword_model):
    config = {
        "role_llm_funcs": {"query": AsyncMock(), "keyword": keyword_model},
        "addon_params": {"language": "English"},
        "tokenizer": _tokenizer(),
    }
    hit = {"id": "chunk-1", "content": "Acme is based in Lyon.", "file_path": "a.md"}
    return SimpleNamespace(
        _build_global_config=lambda: config,
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        chunk_kg_refs=None,
        text_chunks=SimpleNamespace(global_config=config, embedding_func=None),
        chunks_vdb=SimpleNamespace(
            cosine_better_than_threshold=0.2,
            query=AsyncMock(return_value=[hit]),
        ),
        llm_response_cache=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["naive", "mix"])
@pytest.mark.parametrize(
    ("enabled", "history", "rewritten"),
    [
        (True, _HISTORY, True),
        (False, _HISTORY, False),
        (True, [], False),
        # Only a system turn: nothing a follow-up could refer to.
        (True, [{"role": "system", "content": "Be brief."}], False),
    ],
)
async def test_retrieval_uses_the_rewrite_only_when_enabled_with_history(
    monkeypatch, mode, enabled, history, rewritten
):
    rerank_spy = AsyncMock(wraps=operate.process_chunks_unified)
    monkeypatch.setattr(operate, "process_chunks_unified", rerank_spy)
    keyword_model = _keyword_model()
    rag = _rag(keyword_model)

    # Through aquery_data, which copies QueryParam field by field.
    result = await LightRAG.aquery_data(
        rag,
        _FOLLOW_UP,
        param=QueryParam(
            mode=mode,
            chunk_top_k=1,
            enable_rerank=False,
            conversation_history=history,
            rewrite_query_with_history=enabled,
        ),
    )

    searched = _STANDALONE if rewritten else _FOLLOW_UP
    rag.chunks_vdb.query.assert_awaited_once_with(
        searched, top_k=1, query_embedding=None
    )
    assert rerank_spy.await_args.kwargs["query"] == searched
    prompts = [call.args[0] for call in keyword_model.await_args_list]
    rewrite_prompts = [p for p in prompts if "---Standalone Query---" in p]
    assert len(rewrite_prompts) == int(rewritten)
    if mode != "naive":
        # Keyword extraction reads the rewrite, not the bare follow-up.
        (keyword_prompt,) = [p for p in prompts if p not in rewrite_prompts]
        assert f"User Query: {searched}\n" in keyword_prompt
    assert result["status"] == "success"
    metadata = result["metadata"]
    if rewritten:
        assert _HISTORY[0]["content"] in rewrite_prompts[0]
        assert rewrite_prompts[0].count(_FOLLOW_UP) == 1
        assert metadata["query_rewrite"] == {
            "original": _FOLLOW_UP,
            "rewritten": _STANDALONE,
            "applied": True,
        }
    else:
        assert "query_rewrite" not in metadata
    rag._build_global_config()["role_llm_funcs"]["query"].assert_not_awaited()


@pytest.mark.asyncio
async def test_kg_answer_prompt_keeps_the_original_question(monkeypatch):
    """Search and rerank see the rewrite; the prompt and its budget do not."""
    keyword_model = AsyncMock(
        side_effect=[
            _STANDALONE,
            json.dumps(
                {"high_level_keywords": ["headquarters"], "low_level_keywords": []}
            ),
        ]
    )
    config = {
        "tokenizer": _tokenizer(),
        "role_llm_funcs": {"query": AsyncMock(), "keyword": keyword_model},
    }
    chunk = {"chunk_id": "c1", "content": "Acme is based in Lyon.", "file_path": "a"}
    search = AsyncMock(
        return_value={
            "final_entities": [],
            "final_relations": [
                {
                    "src_id": "Acme",
                    "tgt_id": "Lyon",
                    "description": "headquartered in",
                    "keywords": "headquarters",
                    "source_id": "c1",
                }
            ],
            "vector_chunks": [],
            "chunk_tracking": {},
            "query_embedding": None,
        }
    )
    merge = AsyncMock(return_value=[chunk])
    rerank_spy = AsyncMock(wraps=operate.process_chunks_unified)
    monkeypatch.setattr(operate, "_perform_kg_search", search)
    monkeypatch.setattr(operate, "_merge_all_chunks", merge)
    monkeypatch.setattr(operate, "process_chunks_unified", rerank_spy)

    result = await operate.kg_query(
        _FOLLOW_UP,
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        QueryParam(
            mode="global",
            only_need_prompt=True,
            enable_rerank=False,
            conversation_history=_HISTORY,
            rewrite_query_with_history=True,
        ),
        config,
    )

    assert search.await_args.args[0] == _STANDALONE
    assert search.await_args.args[2] == "headquarters"
    assert merge.await_args.kwargs["query"] == _STANDALONE
    assert rerank_spy.await_args.kwargs["query"] == _STANDALONE
    assert result.content.endswith(f"---User Query---\n\n{_FOLLOW_UP}")
    assert _STANDALONE not in result.content
    assert result.raw_data["metadata"]["query_rewrite"]["rewritten"] == _STANDALONE


_PARAM = QueryParam(
    mode="hybrid", conversation_history=_HISTORY, rewrite_query_with_history=True
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (f"<think>The user means Acme.</think>\n{_STANDALONE}", _STANDALONE),
        (f"Standalone query: {_STANDALONE}", _STANDALONE),
        (f'"{_STANDALONE}"\n\nI replaced "it" with the company.', _STANDALONE),
        # Already standalone: kept, but not reported as a rewrite.
        (_FOLLOW_UP, _FOLLOW_UP),
    ],
)
async def test_rewrite_reply_is_cleaned_to_one_line(reply, expected):
    config = {"role_llm_funcs": {"keyword": _keyword_model(reply)}}

    query, report = await operate.resolve_retrieval_query(_FOLLOW_UP, _PARAM, config)

    assert query == expected
    assert report == {
        "original": _FOLLOW_UP,
        "rewritten": expected,
        "applied": expected != _FOLLOW_UP,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        RuntimeError("provider down"),
        "   ",
        "<think>only reasoning</think>",
        TruncatedResponse("And where exactly is Acme Robotics"),
    ],
    ids=["raises", "blank", "reasoning-only", "truncated"],
)
async def test_unusable_rewrite_falls_back_to_the_original_query(
    lightrag_log_records, reply
):
    config = {"role_llm_funcs": {"keyword": _keyword_model(reply)}}

    query, report = await operate.resolve_retrieval_query(_FOLLOW_UP, _PARAM, config)

    assert query == _FOLLOW_UP
    assert report["applied"] is False
    assert report["rewritten"] == _FOLLOW_UP
    assert ("error" in report) is isinstance(reply, Exception)
    assert any(
        "retrieving with the original query" in r.getMessage()
        for r in lightrag_log_records
    )


@pytest.mark.asyncio
async def test_bypass_mode_never_rewrites():
    keyword_model = _keyword_model()
    param = QueryParam(
        mode="bypass", conversation_history=_HISTORY, rewrite_query_with_history=True
    )

    query, report = await operate.resolve_retrieval_query(
        _FOLLOW_UP, param, {"role_llm_funcs": {"keyword": keyword_model}}
    )

    assert (query, report) == (_FOLLOW_UP, None)
    keyword_model.assert_not_awaited()


def test_rewrite_history_keeps_the_recent_tail_of_each_message():
    long_answer = "early detail " * 400 + "ends with Acme Robotics"
    history = [{"role": "system", "content": "Be brief."}]
    history += [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}
        for i in range(DEFAULT_QUERY_REWRITE_HISTORY_MESSAGES)
    ]
    history.append({"role": "assistant", "content": long_answer})

    lines = operate._format_rewrite_history(history).split("\n")

    assert len(lines) == DEFAULT_QUERY_REWRITE_HISTORY_MESSAGES
    # The oldest turn fell off the window; the system turn never enters it.
    assert lines[0] == "assistant: turn 1"
    assert not any(line.startswith("system:") for line in lines)
    assert lines[-1].startswith("assistant: ...")
    assert lines[-1].endswith("ends with Acme Robotics")
    assert len(lines[-1]) == len("assistant: ...") + DEFAULT_QUERY_REWRITE_MESSAGE_CHARS
