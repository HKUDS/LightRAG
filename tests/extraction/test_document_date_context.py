"""Entity extraction states a document date only for the chunks of dated documents."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from lightrag.operate import extract_entities
from lightrag.prompt import PROMPTS
from lightrag.utils import Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline

_SECTION_MARKER = "---Section Context---"


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def _config(use_json: bool):
    response = '{"entities": [], "relationships": []}' if use_json else "<|COMPLETE|>"
    llm = AsyncMock(return_value=response)
    return {
        "role_llm_funcs": {"extract": llm, "keyword": llm, "query": llm, "vlm": llm},
        "entity_extract_max_gleaning": 0,
        "entity_extract_max_records": 100,
        "entity_extract_max_entities": 40,
        "entity_extraction_use_json": use_json,
        "addon_params": {},
        "tokenizer": Tokenizer("document-date-test", _CharTokenizer()),
        "llm_model_max_async": 1,
    }, llm


def _chunk(doc_id: str, content: str) -> dict:
    return {
        "tokens": len(content),
        "content": content,
        "full_doc_id": doc_id,
        "chunk_order_index": 0,
        "heading": {
            "level": 2,
            "heading": "Leadership",
            "parent_headings": ["Organization"],
        },
    }


def _chunks() -> dict[str, dict]:
    # One call carries chunks of several documents, as a rebuild's does.
    return {
        "chunk-dated": _chunk("doc-dated", "Alice led Acme."),
        "chunk-undated": _chunk("doc-undated", "Bob led Initech."),
    }


async def _prompts(use_json: bool, **kwargs) -> dict[str, tuple[str, str]]:
    """chunk id -> (user prompt, system prompt) of one ``extract_entities`` run."""
    config, llm = _config(use_json)
    chunks = _chunks()
    await extract_entities(chunks=chunks, global_config=config, **kwargs)
    assert all("document_date" not in chunk for chunk in chunks.values())
    by_chunk = {}
    for call in llm.await_args_list:
        (chunk_id,) = [k for k, v in chunks.items() if v["content"] in call.args[0]]
        by_chunk[chunk_id] = (call.args[0], call.kwargs["system_prompt"])
    return by_chunk


@pytest.mark.asyncio
@pytest.mark.parametrize("use_json", [False, True], ids=["text", "json"])
async def test_date_block_is_rendered_only_for_the_dated_documents_chunks(use_json):
    """The date reaches the model through one block in the user prompt.

    Everything else is byte-identical to a run without dates: the undated
    chunk's prompt (so its extraction cache key is unchanged), and the system
    prompt of both chunks (so an undated extraction pays nothing for the
    feature).
    """
    baseline = await _prompts(use_json)
    dated_run = await _prompts(use_json, document_dates={"doc-dated": "2018-10"})

    assert dated_run["chunk-undated"] == baseline["chunk-undated"]

    block = PROMPTS["entity_extraction_document_context"].format(
        document_date="2018-10"
    )
    baseline_user, baseline_system = baseline["chunk-dated"]
    dated_user, dated_system = dated_run["chunk-dated"]
    assert baseline_user.count(_SECTION_MARKER) == 1
    assert dated_user == baseline_user.replace(_SECTION_MARKER, block + _SECTION_MARKER)
    assert dated_system == baseline_system
    assert "Document date" not in dated_system

    # The block explains itself, format included: the system prompt has no
    # rule for it.
    assert block.startswith("---Document Context---\nDocument date: 2018-10\n")
    assert "`YYYY-MM-DD`, shortened to `YYYY-MM` or `YYYY`" in block
    assert "not the date of ingestion" in block
    assert "never add a month or day it does not give" in block
    assert "do not extract the date itself as an entity or relationship" in block
