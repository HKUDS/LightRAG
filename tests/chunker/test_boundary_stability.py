"""Boundary stability of recursive-character (R) vs fixed-token (F) chunking.

Characterization of existing behavior, not new behavior: both chunkers are
unchanged, and this test pins how a small head insertion propagates.

Fixture: eight paragraphs of exactly 150 tokens separated by ``\\n\\n``; the
revised version prepends a 30-token sentence to paragraph 1 (180 tokens, 2.4%
of the old document). Both chunkers receive explicit non-default targets --
R@200 and F@300, overlap 0 -- and a 1-char == 1-token tokenizer, so every
count below is exact and offline.

Metric: a new-version chunk is reusable iff its exact text appears among the
old-version chunks (strict byte-identical rule). The token-weighted
recompute fraction is (tokens of new chunks with no byte-identical old
chunk) / (total tokens of all new chunks).

Measured: R keeps one chunk per paragraph and recomputes 180/1230 ~ 0.146
(only the edited paragraph); F shifts every absolute-position window and
recomputes 1244/1244 = 1.0.
"""

from __future__ import annotations

import pytest

from lightrag.chunker import (
    chunking_by_fixed_token,
    chunking_by_recursive_character,
)
from lightrag.utils import Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline

# Explicit non-default targets. Both chunkers default to 1200 tokens with
# 100 tokens of overlap, which would produce different chunk counts here.
_R_TARGET = 200
_F_TARGET = 300
_PARAGRAPH_TOKENS = 150
_INSERTED_TOKENS = 30
_PARAGRAPH_COUNT = 8


class _CharTokenizer(TokenizerInterface):
    """One character is one token, so the fixture sizes below are exact."""

    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def _tokenizer() -> Tokenizer:
    return Tokenizer("char-tokenizer", _CharTokenizer())


def _paragraph(index: int) -> str:
    """A distinct, exactly ``_PARAGRAPH_TOKENS``-token paragraph."""
    body = f"Paragraph {index:02d} " + "x" * _PARAGRAPH_TOKENS
    return body[:_PARAGRAPH_TOKENS]


def _revision_pair() -> tuple[str, str, list[str], list[str]]:
    paragraphs = [_paragraph(index) for index in range(1, _PARAGRAPH_COUNT + 1)]
    old = "\n\n".join(paragraphs)
    insertion = "Revision note: " + "z" * 15
    assert len(insertion) == _INSERTED_TOKENS
    revised_first = insertion + paragraphs[0]
    new = "\n\n".join([revised_first, *paragraphs[1:]])
    return old, new, paragraphs, [revised_first, *paragraphs[1:]]


def _measure_recompute(
    new_chunks: list[dict], old_chunks: list[dict]
) -> tuple[list[dict], int, int, float]:
    """Return (reused chunks, reused tokens, total tokens, recompute fraction)."""
    old_bodies = {chunk["content"] for chunk in old_chunks}
    reused = [chunk for chunk in new_chunks if chunk["content"] in old_bodies]
    total_tokens = sum(chunk["tokens"] for chunk in new_chunks)
    reused_tokens = sum(chunk["tokens"] for chunk in reused)
    return (
        reused,
        reused_tokens,
        total_tokens,
        (total_tokens - reused_tokens) / total_tokens,
    )


def test_recursive_character_stays_byte_stable_while_fixed_token_drifts() -> None:
    tokenizer = _tokenizer()
    old, new, paragraphs, revised_paragraphs = _revision_pair()

    # (1) R@200 (overlap 0): one chunk per paragraph. The seven unchanged
    # paragraphs keep byte-identical chunks; only paragraph 1's chunk changes.
    old_r = chunking_by_recursive_character(
        tokenizer, old, chunk_token_size=_R_TARGET, chunk_overlap_token_size=0
    )
    new_r = chunking_by_recursive_character(
        tokenizer, new, chunk_token_size=_R_TARGET, chunk_overlap_token_size=0
    )

    assert [chunk["tokens"] for chunk in old_r] == [
        _PARAGRAPH_TOKENS
    ] * _PARAGRAPH_COUNT
    assert [chunk["content"] for chunk in old_r] == paragraphs
    assert [chunk["tokens"] for chunk in new_r] == [
        _PARAGRAPH_TOKENS + _INSERTED_TOKENS
    ] + [_PARAGRAPH_TOKENS] * (_PARAGRAPH_COUNT - 1)
    assert [chunk["content"] for chunk in new_r] == revised_paragraphs
    assert new_r[0]["content"] != old_r[0]["content"]
    assert [chunk["content"] for chunk in new_r[1:]] == [
        chunk["content"] for chunk in old_r[1:]
    ]

    # (2) F@300 (overlap 0): absolute-position windows. The 30-token head
    # insertion shifts every downstream window, so no chunk survives verbatim.
    old_f = chunking_by_fixed_token(
        tokenizer, old, chunk_token_size=_F_TARGET, chunk_overlap_token_size=0
    )
    new_f = chunking_by_fixed_token(
        tokenizer, new, chunk_token_size=_F_TARGET, chunk_overlap_token_size=0
    )

    assert len(old_f) == len(new_f) == 5
    assert all(chunk["tokens"] <= _F_TARGET for chunk in old_f + new_f)
    assert old_f[0]["content"].startswith(paragraphs[0])
    assert new_f[0]["content"].startswith(revised_paragraphs[0])
    old_bodies = {chunk["content"] for chunk in old_f}
    new_bodies = {chunk["content"] for chunk in new_f}
    assert old_bodies.isdisjoint(new_bodies)

    # (3) Token-weighted recompute fraction: R recomputes only the edited
    # paragraph (180/1230 ~ 0.146); F recomputes the whole document (1.0).
    r_reused, r_reused_tokens, r_total_tokens, r_fraction = _measure_recompute(
        new_r, old_r
    )
    f_reused, f_reused_tokens, f_total_tokens, f_fraction = _measure_recompute(
        new_f, old_f
    )

    assert len(r_reused) == 7
    assert r_reused_tokens == 1050
    assert r_total_tokens == 1230
    assert r_fraction == pytest.approx(180 / 1230)
    assert f_reused == []
    assert f_reused_tokens == 0
    assert f_total_tokens == 1244
    assert f_fraction == pytest.approx(1.0)
    assert f_fraction > r_fraction
