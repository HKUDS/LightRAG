"""``operate._truncate_vdb_content`` uses the safe truncate contract.

Entity/relation VDB payloads used to be clamped with a fixed heuristic safety
margin (``threshold - min(256, max(32, threshold // 16))``) and
``tokenizer.decode(tokens[:effective_limit])`` with no independent
re-verification -- unsafe for any tokenizer/content combination where
decode(encode(x)[:k]) doesn't round-trip to <= k tokens. It now delegates to
``Tokenizer.truncate_by_token_limit``, which re-encodes and verifies the
actual candidate substring.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lightrag.operate import _truncate_vdb_content
from lightrag.utils import (
    EmbeddingFunc,
    Tokenizer,
    TokenBudgetError,
    TokenizerInterface,
)

pytestmark = pytest.mark.offline


class _CharTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [ord(ch) % 1000 for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


def _tok() -> Tokenizer:
    return Tokenizer("char", _CharTokenizer())


def test_no_op_without_a_configured_limit_or_tokenizer():
    assert _truncate_vdb_content("hello", {}, "entity:x") == "hello"
    assert (
        _truncate_vdb_content("hello", {"embedding_token_limit": 5}, "entity:x")
        == "hello"
    )  # no tokenizer -> no-op


def test_empty_content_is_a_no_op():
    gc = {"embedding_token_limit": 5, "tokenizer": _tok()}
    assert _truncate_vdb_content("", gc, "entity:x") == ""


def test_content_within_limit_is_unchanged():
    tok = _tok()
    gc = {"embedding_token_limit": 100, "tokenizer": tok}
    content = "entity_name\nshort description"
    assert _truncate_vdb_content(content, gc, "entity:x") == content


class _CountOnly:
    """A counter with no ``encode`` / ``decode``: one token per character."""

    def count(self, text: str) -> int:
        return len(text)


@pytest.mark.parametrize(
    ("content", "limit", "prefix", "expected"),
    [
        pytest.param("x" * 500, 10, None, "x" * 10, id="content-tokenizer"),
        # The embedding function's count-only counter measures the text as the
        # binding sends it, so the 2-token document prefix uses half the limit.
        pytest.param("实体描述", 4, "D:", "实体", id="embedding-counter-with-prefix"),
    ],
)
def test_oversized_content_is_truncated_to_an_independently_verified_prefix(
    content, limit, prefix, expected
):
    tok = _tok()
    gc = {"embedding_token_limit": limit, "tokenizer": tok}
    risk_checked = []
    if prefix:
        gc["embedding_func"] = EmbeddingFunc(
            embedding_dim=1,
            func=lambda: None,
            tokenizer=_CountOnly(),
            document_prefix=prefix,
            usage_monitor=SimpleNamespace(check_limit_risk=risk_checked.append),
        )
    out = _truncate_vdb_content(content, gc, "entity:x")
    assert out == expected
    # The kept payload's embedding count goes to the at-risk check.
    assert risk_checked == ([limit] if prefix else [])
    assert len(tok.encode((prefix or "") + out)) <= limit


def test_non_positive_limit_is_a_no_op():
    gc = {"embedding_token_limit": 0, "tokenizer": _tok()}
    content = "x" * 50
    assert _truncate_vdb_content(content, gc, "entity:x") == content


def test_impossible_budget_raises_token_budget_error():
    class _HeavyTokenizer(TokenizerInterface):
        def encode(self, content: str) -> list[int]:
            return [0] * (5 * len(content))

        def decode(self, tokens: list[int]) -> str:
            return ""

    tok = Tokenizer("heavy", _HeavyTokenizer())
    gc = {"embedding_token_limit": 1, "tokenizer": tok}
    with pytest.raises(TokenBudgetError):
        _truncate_vdb_content("hello", gc, "entity:x")
