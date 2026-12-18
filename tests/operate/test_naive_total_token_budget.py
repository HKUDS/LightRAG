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
from lightrag.prompt import PROMPTS
from lightrag.utils import TiktokenTokenizer
from tests.operate.test_operate_entity_chunk_selection import _DatedDocStatus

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
    doc_status_db=None,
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
        doc_status_db=doc_status_db,
    )
    return result, answer_model


@pytest.mark.parametrize(
    "system_prompt,max_total_tokens,response_type,reference_copies",
    [
        # Default template: the reference list outgrows the fixed reserve.
        (None, 4000, None, 1),
        # The chunk limit counts the context once; this template sends it twice.
        # 3,000 em spaces exhaust the 3,000-token preliminary budget if charged
        # raw, pinning both the overhead estimate and Unicode whitespace fallback.
        (
            "{content_data}\n{content_data}\n{response_type}{user_prompt}",
            3000,
            "\u2003" * 3000,
            2,
        ),
        # A template copied from the graph-mode default fills the same slot.
        ("{context_data}\n{response_type}{user_prompt}", 4000, None, 1),
    ],
    ids=["long-reference-list", "context-rendered-twice", "graph-mode-placeholder"],
)
async def test_naive_prompt_stays_within_max_total_tokens(
    tokenizer, system_prompt, max_total_tokens, response_type, reference_copies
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
        include_retrieval_diagnostics=True,
    )

    assert result.content == "answer"
    sent_system_prompt = answer_model.await_args.kwargs["system_prompt"]
    assert "Multiple Paragraphs" in sent_system_prompt
    sent_tokens = len(tokenizer.encode(sent_system_prompt)) + len(
        tokenizer.encode(QUERY)
    )
    assert sent_tokens <= max_total_tokens
    # The caller's template is what is sent, with the context once per slot.
    assert sent_system_prompt.count(chunks[0]["file_path"]) == reference_copies
    # The reference list is rebuilt from the chunks that are kept.
    data = result.raw_data["data"]
    assert 0 < len(data["chunks"]) < chunk_count
    assert [chunk["reference_id"] for chunk in data["chunks"]] == [
        reference["reference_id"] for reference in data["references"]
    ]
    first_dropped = chunks[len(data["chunks"])]
    assert first_dropped["file_path"] not in sent_system_prompt
    # Diagnostics report the fitted context, not the list the fit started from.
    diagnostics = result.raw_data["metadata"]["retrieval_diagnostics"]
    assert diagnostics["retrieved"] == [
        {"chunk_id": f"chunk-{index}", "source": "C", "order": index + 1}
        for index in range(chunk_count)
    ]
    stages = diagnostics["stages"]
    assert stages["merged"] == [f"chunk-{index}" for index in range(chunk_count)]
    assert stages["final_context"] == [chunk["chunk_id"] for chunk in data["chunks"]]
    assert len(stages["final_context"]) < len(stages["after_token_truncation"])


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


_DOCUMENT_DATES = {"doc-2018": "2018-10", "doc-2024": "2024-10-01", "doc-undated": None}


def _rows_of_three_documents():
    # A date stored on a chunk row is never trusted: chunks do not carry one.
    return [
        {
            "id": f"chunk-{name}",
            "content": "Alice leads Acme.",
            "file_path": f"organization-{name}.txt",
            "full_doc_id": f"doc-{name}",
            "document_date": "1900-01-01",
        }
        for name in ("2018", "2024", "undated")
    ]


async def test_naive_prompt_dates_chunks_and_explains_the_field_once(tokenizer):
    guidance = PROMPTS["query_document_date_guidance"]
    doc_status = _DatedDocStatus(_DOCUMENT_DATES)

    result, answer_model = await _naive_query(
        tokenizer, _rows_of_three_documents(), 100_000, doc_status_db=doc_status
    )
    prompt = answer_model.await_args.kwargs["system_prompt"]

    # One batched read for the distinct documents, whatever the chunk count.
    assert doc_status.requests == [["doc-2018", "doc-2024", "doc-undated"]]
    assert '"document_date": "2018-10"' in prompt
    assert '"document_date": "2024-10-01"' in prompt
    assert prompt.count('"document_date"') == 2
    assert prompt.count(guidance) == 1
    assert prompt.index(guidance) > prompt.index("Reference Document List")
    # The paragraph states the format, as the extraction block does.
    assert "`YYYY-MM-DD` format, shortened to `YYYY-MM` or `YYYY`" in guidance

    chunks_by_path = {
        chunk["file_path"]: chunk for chunk in result.raw_data["data"]["chunks"]
    }
    assert chunks_by_path["organization-2018.txt"]["document_date"] == "2018-10"
    assert chunks_by_path["organization-2024.txt"]["document_date"] == "2024-10-01"
    assert "document_date" not in chunks_by_path["organization-undated.txt"]
    assert all("full_doc_id" not in chunk for chunk in chunks_by_path.values())


async def test_naive_prompt_without_a_dated_chunk_is_the_prompt_without_dates(
    tokenizer,
):
    """No dated chunk in the context: no field, no paragraph, not one byte more."""
    _, undated_model = await _naive_query(
        tokenizer,
        _rows_of_three_documents(),
        100_000,
        doc_status_db=_DatedDocStatus(dict.fromkeys(_DOCUMENT_DATES)),
    )
    _, no_status_model = await _naive_query(
        tokenizer, _rows_of_three_documents(), 100_000
    )

    undated_prompt = undated_model.await_args.kwargs["system_prompt"]
    assert undated_prompt == no_status_model.await_args.kwargs["system_prompt"]
    assert "document_date" not in undated_prompt
