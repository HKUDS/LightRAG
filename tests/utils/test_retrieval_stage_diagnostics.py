"""Opt-in chunk-ID snapshots recorded by ``process_chunks_unified``.

A caller that passes ``diagnostics`` learns which chunk IDs survived each
stage of the same call. Without it nothing is recorded and the result is the
same as before.
"""

from __future__ import annotations

import pytest

from lightrag.base import QueryParam
from lightrag.utils import Tokenizer, TokenizerInterface, process_chunks_unified

pytestmark = pytest.mark.offline


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [0] * len(content)

    def decode(self, tokens: list[int]) -> str:
        return "x" * len(tokens)


def _chunks():
    return [
        {"content": "a" * 10, "file_path": "a.md", "chunk_id": "c1"},
        {"content": "b" * 10, "file_path": "b.md", "chunk_id": "c2"},
        {"content": "c" * 10, "file_path": "c.md", "chunk_id": "c3"},
        {"content": "d" * 10, "file_path": "d.md", "chunk_id": "c4"},
    ]


async def _run(diagnostics, chunk_top_k, token_limit):
    return await process_chunks_unified(
        query="q",
        unique_chunks=_chunks(),
        query_param=QueryParam(enable_rerank=False, chunk_top_k=chunk_top_k),
        global_config={"tokenizer": Tokenizer("char", _CharTokenizer())},
        chunk_token_limit=token_limit,
        diagnostics=diagnostics,
    )


async def test_each_stage_records_its_own_survivors():
    diagnostics: dict = {}
    result = await _run(diagnostics, chunk_top_k=3, token_limit=10_000)
    stages = diagnostics["stages"]
    assert stages["merged"] == ["c1", "c2", "c3", "c4"]
    assert stages["after_rerank"] == ["c1", "c2", "c3", "c4"]
    # chunk_top_k cuts c4 here, and only here.
    assert stages["after_top_k"] == ["c1", "c2", "c3"]
    assert stages["after_token_truncation"] == ["c1", "c2", "c3"]
    assert [c["chunk_id"] for c in result] == ["c1", "c2", "c3"]


async def test_token_budget_cut_is_distinguishable_from_top_k_cut():
    diagnostics: dict = {}
    await _run(diagnostics, chunk_top_k=3, token_limit=1)
    stages = diagnostics["stages"]
    assert stages["after_top_k"] == ["c1", "c2", "c3"]
    # Ran and kept nothing: an empty list, not a missing key.
    assert stages["after_token_truncation"] == []


async def test_recording_does_not_change_the_result():
    plain = await _run(None, chunk_top_k=3, token_limit=10_000)
    recorded = await _run({}, chunk_top_k=3, token_limit=10_000)
    assert recorded == plain


def test_query_param_default_is_off():
    assert QueryParam().include_retrieval_diagnostics is False
