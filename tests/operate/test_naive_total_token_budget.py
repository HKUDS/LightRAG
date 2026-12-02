"""``max_total_tokens`` bounds the prompt a naive query sends, as it does for KG modes.

``naive_query`` sizes its chunks against ``max_total_tokens`` minus the empty
system prompt, the query and a fixed 200-token reserve, then renders the
context template and the reference list on top of them. The reserve does not
always cover that: a reference list with many or long paths, or a caller
template that renders ``{content_data}`` more than once, goes over the cap.
So the rendered prompt is checked and trailing chunks are dropped until it
fits. The KG modes do the same (``test_kg_total_token_budget.py``).
"""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import operate
from lightrag.base import QueryParam
from lightrag.utils import TiktokenTokenizer

pytestmark = pytest.mark.offline

QUERY = "What changed in the third quarter?"


@pytest.fixture(scope="module")
def tokenizer():
    return TiktokenTokenizer()


def _chunks(count):
    """Chunks of about 180 tokens each, every one from its own source file."""
    return [
        {
            "id": f"chunk-{index}",
            "content": f"Quarterly evidence number {index}. " * 30,
            "file_path": (
                f"/srv/shared/finance/reports/2026/q3/"
                f"regional-summary-{index:02d}-final-reviewed.pdf"
            ),
        }
        for index in range(count)
    ]


class _AnswerCache:
    def __init__(self):
        self.global_config = {"enable_llm_cache": True}
        self.store = {}

    async def get_by_id(self, key):
        return self.store.get(key)

    async def upsert(self, entries):
        self.store.update(entries)


async def _naive_query(
    tokenizer,
    chunks,
    max_total_tokens,
    system_prompt=None,
    hashing_kv=None,
    **param_fields,
):
    answer_model = AsyncMock(return_value="answer")
    config = {"tokenizer": tokenizer, "role_llm_funcs": {"query": answer_model}}
    chunks_vdb = SimpleNamespace(
        cosine_better_than_threshold=0.2,
        query=AsyncMock(return_value=chunks),
    )
    param = QueryParam(
        mode="naive",
        max_total_tokens=max_total_tokens,
        chunk_top_k=len(chunks),
        enable_rerank=False,
        **param_fields,
    )
    result = await operate.naive_query(
        QUERY,
        chunks_vdb,
        param,
        config,
        system_prompt=system_prompt,
        hashing_kv=hashing_kv,
    )
    return result, answer_model


@pytest.mark.parametrize(
    "system_prompt,max_total_tokens",
    [
        # Default template: the reference list outgrows the fixed reserve.
        (None, 4000),
        # The chunk limit counts the context once; this template sends it twice.
        ("{content_data}\n{content_data}\n{response_type}{user_prompt}", 3000),
    ],
    ids=["long-reference-list", "context-rendered-twice"],
)
async def test_naive_prompt_stays_within_max_total_tokens(
    tokenizer, system_prompt, max_total_tokens
):
    chunk_count = 20
    chunks = _chunks(chunk_count)

    result, answer_model = await _naive_query(
        tokenizer, chunks, max_total_tokens, system_prompt
    )

    assert result.content == "answer"
    sent_system_prompt = answer_model.await_args.kwargs["system_prompt"]
    sent_tokens = len(tokenizer.encode(sent_system_prompt)) + len(
        tokenizer.encode(QUERY)
    )
    assert sent_tokens <= max_total_tokens
    # The caller's template is what is sent: it carries the context twice.
    assert sent_system_prompt.count(chunks[0]["file_path"]) == (
        2 if system_prompt else 1
    )
    # The reference list is rebuilt from the chunks that are kept.
    data = result.raw_data["data"]
    assert 0 < len(data["chunks"]) < chunk_count
    assert [chunk["reference_id"] for chunk in data["chunks"]] == [
        reference["reference_id"] for reference in data["references"]
    ]
    first_dropped = chunks[len(data["chunks"])]
    assert first_dropped["file_path"] not in sent_system_prompt


async def test_naive_returns_no_result_when_no_rendered_chunk_fits(
    tokenizer, lightrag_log_records
):
    """The chunk passes the chunk limit; its reference path is what does not fit."""
    chunk = {
        "id": "chunk-0",
        "content": "Short evidence.",
        "file_path": "/".join(f"archive-{level:03d}" for level in range(150)),
    }

    result, answer_model = await _naive_query(tokenizer, [chunk], 1000)

    assert result is None
    answer_model.assert_not_awaited()
    warnings = [
        record.getMessage()
        for record in lightrag_log_records
        if record.levelno == logging.WARNING
        and "Token budget left no room" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "rendered into the prompt" in warnings[0]


@pytest.mark.parametrize("response_type", [None, ""], ids=["none", "empty"])
async def test_naive_blank_response_type_uses_the_default_prompt_and_cache_entry(
    tokenizer, response_type
):
    """A blank ``response_type`` falls back to the default in the prompt sent,
    and in the answer-cache key, so it shares the default's entry.

    The KG modes and the naive overhead estimate already apply that fallback.
    The budget test above cannot take this case: it runs the default
    ``response_type``, which hides the bug.
    """
    cache = _AnswerCache()
    result, answer_model = await _naive_query(
        tokenizer, _chunks(1), 4000, hashing_kv=cache, response_type=response_type
    )

    assert result.content == "answer"
    sent_system_prompt = answer_model.await_args.kwargs["system_prompt"]
    assert "presented in Multiple Paragraphs." in sent_system_prompt

    _, default_model = await _naive_query(
        tokenizer,
        _chunks(1),
        4000,
        hashing_kv=cache,
        response_type="Multiple Paragraphs",
    )
    default_model.assert_not_awaited()
    assert len(cache.store) == 1
