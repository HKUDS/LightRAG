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
from tests.llm.test_process_chunks_unified_two_stage_truncation import (
    _RecordingChunksDB,
    _doc_rows,
)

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


async def _naive_query(
    tokenizer,
    chunks,
    max_total_tokens,
    system_prompt=None,
    text_chunks_db=None,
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
        text_chunks_db=text_chunks_db,
    )
    return result, answer_model


@pytest.mark.parametrize(
    "system_prompt,max_total_tokens,response_type",
    [
        # Default template: the reference list outgrows the fixed reserve.
        (None, 4000, None),
        # The chunk limit counts the context once; this template sends it twice.
        # 3,000 em spaces exhaust the 3,000-token preliminary budget if charged
        # raw, pinning both the overhead estimate and Unicode whitespace fallback.
        (
            "{content_data}\n{content_data}\n{response_type}{user_prompt}",
            3000,
            "\u2003" * 3000,
        ),
    ],
    ids=["long-reference-list", "context-rendered-twice"],
)
async def test_naive_prompt_stays_within_max_total_tokens(
    tokenizer, system_prompt, max_total_tokens, response_type
):
    chunk_count = 20
    chunks = _chunks(chunk_count)

    # A blank response_type (None or whitespace-only) renders the same default
    # the overhead estimate charges, in the default template and in a caller's.
    result, answer_model = await _naive_query(
        tokenizer,
        chunks,
        max_total_tokens,
        system_prompt,
        response_type=response_type,
    )

    assert result.content == "answer"
    sent_system_prompt = answer_model.await_args.kwargs["system_prompt"]
    assert "Multiple Paragraphs" in sent_system_prompt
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


async def test_naive_expansion_neighbors_drop_first_under_rendered_budget(tokenizer):
    rows = _doc_rows(
        "docA", 5, content=lambda order: f"Quarterly evidence number {order}. " * 30
    )
    # Long unique reference paths on the neighbors: the rendered fit charges
    # them beyond the fixed reserve, so trailing neighbors drop first while
    # the seed (short path) keeps its place.
    long_path = "/".join(f"archive-{level:03d}" for level in range(150))
    for order in (0, 1, 3, 4):
        rows[f"docA-chunk-{order:03d}"]["file_path"] = f"{long_path}-{order}.md"
    db = _RecordingChunksDB(rows)
    seed_row = rows["docA-chunk-002"]
    seed_vdb = [
        {
            "id": "docA-chunk-002",
            "content": seed_row["content"],
            "file_path": seed_row["file_path"],
        }
    ]

    result, model = await _naive_query(
        tokenizer, seed_vdb, 20000, text_chunks_db=db, chunk_expand_neighbors=2
    )
    full_ids = [c["chunk_id"] for c in result.raw_data["data"]["chunks"]]
    assert full_ids == [
        "docA-chunk-002",
        "docA-chunk-000",
        "docA-chunk-001",
        "docA-chunk-003",
        "docA-chunk-004",
    ]
    full_prompt = model.await_args.kwargs["system_prompt"]
    assert rows["docA-chunk-000"]["content"] in full_prompt

    tight_result, tight_model = await _naive_query(
        tokenizer, seed_vdb, 2000, text_chunks_db=db, chunk_expand_neighbors=2
    )
    tight_ids = [c["chunk_id"] for c in tight_result.raw_data["data"]["chunks"]]
    assert 0 < len(tight_ids) < len(full_ids)
    assert tight_ids == full_ids[: len(tight_ids)]
    assert tight_ids[0] == "docA-chunk-002"
    tight_prompt = tight_model.await_args.kwargs["system_prompt"]
    assert len(tokenizer.encode(tight_prompt)) + len(tokenizer.encode(QUERY)) <= 2000
