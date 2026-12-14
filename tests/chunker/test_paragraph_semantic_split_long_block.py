"""Regression tests for paragraph-semantic AnchorSplit anchor selection."""

import json

import pytest

from lightrag.chunker.paragraph_semantic import (
    _block_to_paragraphs,
    _split_long_block,
    chunking_by_paragraph_semantic,
)
from lightrag.utils import Tokenizer, TokenizerInterface


class _CharTokenizer(TokenizerInterface):
    """1:1 character-to-token mapping — keeps math obvious in assertions."""

    def encode(self, content: str):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _make_tokenizer() -> Tokenizer:
    return Tokenizer(model_name="char", tokenizer=_CharTokenizer())


class _AlnumWordTokenizer:
    """One token per whitespace word containing an alphanumeric character.

    Whitespace-only and punctuation-only paragraphs cost zero tokens, so
    consecutive anchors can share one cumulative position.
    """

    def encode(self, text: str) -> list[int]:
        return [1] * sum(any(ch.isalnum() for ch in w) for w in text.split())

    def decode(self, tokens: list[int]) -> str:
        return " ".join("w" for _ in tokens)


def _write_blocks_jsonl(tmp_path, rows: list[dict]) -> str:
    path = tmp_path / "doc.blocks.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.offline
def test_split_long_block_short_lead_then_huge_does_not_recurse():
    # Reproduces the case where the only ≤100-char paragraph is at index 0:
    # before the fix, the anchor at idx=0 was selected, slice_paras was
    # empty, the tail was the original input, and the recursive guard
    # re-entered _split_long_block with the same arguments forever.
    tokenizer = _make_tokenizer()
    paragraphs = [
        {"text": "Short lead anchor."},  # idx 0 — short, but unusable as a divider
        {"text": "x" * 4000},  # idx 1 — huge, no anchor inside
    ]

    blocks = _split_long_block(
        paragraphs,
        heading="Heading",
        parent_headings=[],
        level=2,
        table_chunk_role="none",
        tokenizer=tokenizer,
        target_max=1000,
        target_ideal=750,
    )

    # Falls through to the "no eligible anchor" branch and now defers to
    # recursive-character splitting so ``target_max`` is honored without
    # relying on the embedding-time hard fallback (which uses a different
    # threshold).  The original recursion-guard contract still holds: the
    # function returns a finite list rather than recursing forever.
    assert len(blocks) > 1
    assert all(b["tokens"] <= 1000 for b in blocks)
    # Heading hierarchy is preserved on every R-derived sub-block.
    assert all(b["heading"] == "Heading" for b in blocks)


@pytest.mark.offline
def test_split_long_block_no_anchor_pack_accounts_for_separator():
    # The no-anchor greedy pack joins pieces with ``"\n"``, which costs
    # tokens on its own. Without debiting that separator from the buffer
    # budget, two pieces summing to exactly target_max produced a final
    # chunk of ``target_max + 1`` tokens — silently violating the cap.
    tokenizer = _make_tokenizer()
    # Two paragraphs both > _MAX_ANCHOR_CANDIDATE_LENGTH (100 chars), so
    # neither qualifies as an anchor and the no-anchor branch fires.
    # Their lengths sum exactly to ``target_max`` (101 + 101 = 202),
    # so before the fix the joined output overflowed by the "\n" token.
    paragraphs = [
        {"text": "a" * 101},
        {"text": "b" * 101},
    ]

    blocks = _split_long_block(
        paragraphs,
        heading="Heading",
        parent_headings=[],
        level=2,
        table_chunk_role="none",
        tokenizer=tokenizer,
        target_max=202,
        target_ideal=150,
    )

    assert blocks, "expected at least one sub-block"
    assert all(b["tokens"] <= 202 for b in blocks), [b["tokens"] for b in blocks]


@pytest.mark.offline
def test_split_long_block_single_paragraph_oversized_is_character_split():
    # A single oversized paragraph used to trigger the early-return at
    # ``len(paragraphs) <= 1`` and the recursive-guard's ``> 1`` clause,
    # so the function emitted one ~total-token block that silently
    # blew past target_max. With both gates relaxed, the no-anchor
    # branch's character fallback honors the cap on this case too.
    tokenizer = _make_tokenizer()
    paragraphs = [{"text": "x" * 4000}]

    blocks = _split_long_block(
        paragraphs,
        heading="Heading",
        parent_headings=[],
        level=2,
        table_chunk_role="none",
        tokenizer=tokenizer,
        target_max=1000,
        target_ideal=750,
    )

    assert len(blocks) > 1, "single oversized paragraph must be split, not kept whole"
    assert all(b["tokens"] <= 1000 for b in blocks), [b["tokens"] for b in blocks]
    # Heading hierarchy is preserved on every R-derived sub-block.
    assert all(b["heading"] == "Heading" for b in blocks)


@pytest.mark.offline
def test_split_long_block_character_fallback_keeps_configured_overlap(monkeypatch):
    tokenizer = _make_tokenizer()
    captured: dict[str, int] = {}

    def fake_chunker(
        tokenizer,
        content,
        chunk_token_size: int = 1200,
        *,
        chunk_overlap_token_size: int = 100,
        separators=None,
    ):
        captured["chunk_overlap_token_size"] = chunk_overlap_token_size
        step = max(chunk_token_size - chunk_overlap_token_size, 1)
        tokens = tokenizer.encode(content)
        chunks = []
        for start in range(0, len(tokens), step):
            piece = tokenizer.decode(tokens[start : start + chunk_token_size])
            chunks.append(
                {
                    "tokens": len(tokenizer.encode(piece)),
                    "content": piece,
                    "chunk_order_index": len(chunks),
                }
            )
        return chunks

    import lightrag.chunker.recursive_character as rc_mod

    monkeypatch.setattr(rc_mod, "chunking_by_recursive_character", fake_chunker)

    blocks = _split_long_block(
        [{"text": "x" * 260}],
        heading="Heading",
        parent_headings=[],
        level=2,
        table_chunk_role="none",
        tokenizer=tokenizer,
        target_max=100,
        target_ideal=75,
        chunk_overlap_token_size=25,
    )

    assert captured["chunk_overlap_token_size"] == 25
    assert len(blocks) > 1
    assert blocks[0]["content"][-25:] == blocks[1]["content"][:25]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("paragraphs", "tokenizer", "target_max", "target_ideal", "expected_heading"),
    [
        pytest.param(
            [
                {"text": "x" * 1500},  # idx 0 — huge
                {"text": "Mid anchor."},  # idx 1 — short, eligible
                {"text": "y" * 1500},  # idx 2 — huge
            ],
            _make_tokenizer(),
            1000,
            750,
            "Mid anchor.",
            id="later-short-anchor",
        ),
        pytest.param(
            [
                {"text": "a " * 50},
                {"text": "   "},  # eligible (len>0), 0 alnum tokens -> tied at 50
                {"text": "..."},  # same cumulative position; earlier anchor must win
                {"text": "d " * 20},  # also at 50, before ideal (60)
                {"text": "e"},  # at 70, equidistant on the right (tests <= tie-break)
                {"text": "bb " * 49},  # not an anchor (>100 chars)
            ],
            _AlnumWordTokenizer(),
            80,
            60,
            "   ",
            id="tied-positions-pick-earliest",
        ),
    ],
)
def test_split_long_block_uses_later_short_anchor(
    paragraphs, tokenizer, target_max, target_ideal, expected_heading
):
    # Sanity check: a short paragraph at idx>0 is a valid divider, and tied
    # cumulative positions pick the earliest candidate (matching min()).
    blocks = _split_long_block(
        paragraphs,
        heading="Heading",
        parent_headings=[],
        level=2,
        table_chunk_role="none",
        tokenizer=tokenizer,
        target_max=target_max,
        target_ideal=target_ideal,
    )

    assert len(blocks) >= 2
    assert any(b["heading"] == expected_heading for b in blocks)


@pytest.mark.offline
def test_public_chunking_keeps_unsplit_heading_without_part_suffix(tmp_path):
    tokenizer = _make_tokenizer()
    blocks_path = _write_blocks_jsonl(
        tmp_path,
        [
            {
                "type": "content",
                "heading": "Heading",
                "parent_headings": [],
                "level": 2,
                "content": "short body",
            }
        ],
    )

    chunks = chunking_by_paragraph_semantic(
        tokenizer,
        "short body",
        chunk_token_size=100,
        blocks_path=blocks_path,
    )

    assert len(chunks) == 1
    assert chunks[0]["heading"]["heading"] == "Heading"


@pytest.mark.offline
def test_public_chunking_adds_part_suffixes_for_anchor_split(tmp_path):
    tokenizer = _make_tokenizer()
    body = "\n".join(["x" * 800, "Mid anchor.", "y" * 800])
    blocks_path = _write_blocks_jsonl(
        tmp_path,
        [
            {
                "type": "content",
                "heading": "Heading",
                "parent_headings": [],
                "level": 2,
                "content": body,
            }
        ],
    )

    chunks = chunking_by_paragraph_semantic(
        tokenizer,
        body,
        chunk_token_size=1000,
        blocks_path=blocks_path,
        chunk_overlap_token_size=0,
    )

    assert [chunk["heading"]["heading"] for chunk in chunks] == [
        "Heading [part 1]",
        "Mid anchor. [part 2]",
    ]
    assert all(
        all("[part " not in parent for parent in chunk["heading"]["parent_headings"])
        for chunk in chunks
    )


@pytest.mark.offline
@pytest.mark.parametrize("heading", ["Heading", "Heading [Part 2]"])
def test_public_chunking_adds_part_suffixes_for_long_text_fallback(
    tmp_path, monkeypatch, heading
):
    tokenizer = _make_tokenizer()

    def fake_chunker(
        tokenizer,
        content,
        chunk_token_size: int = 1200,
        *,
        chunk_overlap_token_size: int = 100,
        separators=None,
    ):
        tokens = tokenizer.encode(content)
        chunks = []
        for start in range(0, len(tokens), chunk_token_size):
            piece = tokenizer.decode(tokens[start : start + chunk_token_size])
            chunks.append(
                {
                    "tokens": len(tokenizer.encode(piece)),
                    "content": piece,
                    "chunk_order_index": len(chunks),
                }
            )
        return chunks

    import lightrag.chunker.recursive_character as rc_mod

    monkeypatch.setattr(rc_mod, "chunking_by_recursive_character", fake_chunker)

    body = "z" * 210
    blocks_path = _write_blocks_jsonl(
        tmp_path,
        [
            {
                "type": "content",
                "heading": heading,
                "parent_headings": [],
                "level": 2,
                "content": body,
            },
            {
                "type": "content",
                "heading": "Child",
                "parent_headings": [heading],
                "level": 3,
                "content": "### Child\nDetails",
            },
            {
                "type": "content",
                "heading": "Grandchild",
                "parent_headings": [heading, "Other"],
                "level": 4,
                "content": "#### Grandchild\nMore",
            },
        ],
    )

    chunks = chunking_by_paragraph_semantic(
        tokenizer,
        body,
        chunk_token_size=100,
        blocks_path=blocks_path,
        chunk_overlap_token_size=0,
    )

    assert [chunk["heading"]["heading"] for chunk in chunks] == [
        "Heading [part 1]",
        "Heading [part 2]",
        "Heading [part 3]",
    ]
    # The last part absorbs its child by the original path, even when the
    # displayed part number differs from one in the source heading. The
    # grandchild is absorbed only after that merge, so the merged block must
    # keep the original path too.
    assert chunks[-1]["content"].endswith("### Child\nDetails\n\n#### Grandchild\nMore")


@pytest.mark.offline
@pytest.mark.parametrize(
    ("section_heading", "tag"),
    [
        pytest.param(
            "Derivation",
            '<equation id="eq-0001" format="latex">$$\n\\begin{aligned}\na &= b + c \\\\\n\nd &= e + f\n\\end{aligned}\n$$</equation>',
            id="multiline-equation-with-blank-line",
        ),
        pytest.param(
            "Physics",
            '<equation id="eq-0002" format="latex">E = mc^2</equation>',
            id="short-single-line-equation",
        ),
        pytest.param(
            "Topology",
            '<drawing id="im-0001" format="png" caption="Coolant loop diagram" path="assets/loop.png" src="" />',
            id="short-single-line-drawing",
        ),
        pytest.param(
            "Architecture",
            '<drawing id="im-0002" format="png" caption="System\n\narchitecture" path="assets/arch.png" src="" />',
            id="multiline-drawing-caption",
        ),
    ],
)
def test_public_chunking_keeps_multimodal_tags_atomic_and_out_of_headings(
    tmp_path, section_heading: str, tag: str
):
    tokenizer = _make_tokenizer()
    lead_prose = (
        "Measured mass flow along the primary coolant loop remains steady "
        "across all nominal power bands and calibrated thermal sensors."
    )
    trailing_prose = (
        "Transient pressure drops across the secondary heat exchanger decay "
        "exponentially once the bypass valve reaches its equilibrium angle."
    )
    assert len(lead_prose) > 100 and len(trailing_prose) > 100

    body = "\n".join([lead_prose, tag, trailing_prose])
    blocks_path = _write_blocks_jsonl(
        tmp_path,
        [
            {
                "type": "content",
                "blockid": "blk-0001",
                "heading": section_heading,
                "parent_headings": [],
                "level": 2,
                "content": body,
            }
        ],
    )

    target_max = 280
    chunks = chunking_by_paragraph_semantic(
        tokenizer,
        body,
        chunk_token_size=target_max,
        blocks_path=blocks_path,
        chunk_overlap_token_size=0,
    )

    assert len(chunks) >= 2
    assert all(chunk["tokens"] <= target_max for chunk in chunks)
    assert [chunk["heading"]["heading"] for chunk in chunks] == [
        f"{section_heading} [part {idx}]" for idx in range(1, len(chunks) + 1)
    ]
    assert sum(1 for chunk in chunks if tag in chunk["content"]) == 1


@pytest.mark.offline
def test_split_long_block_keeps_prose_with_two_inline_equations_as_anchor():
    """Only a paragraph that is ONE whole tag is refused as an anchor.

    The standalone-tag refusal is pinned through the public path by
    ``test_public_chunking_keeps_multimodal_tags_atomic_and_out_of_headings``.
    """
    tokenizer = _make_tokenizer()
    lead = "Calibration measurements over the initial thermal stabilization cycle: " * 3
    inline_prose = '<equation format="latex">a</equation> and <equation format="latex">b</equation>'
    tail = (
        "Subsequent neutron flux readings remained within nominal tolerance limits: "
        * 3
    )
    assert len(inline_prose) <= 100

    blocks = _split_long_block(
        [{"text": lead}, {"text": inline_prose}, {"text": tail}],
        heading="Methods",
        parent_headings=[],
        level=2,
        table_chunk_role="none",
        tokenizer=tokenizer,
        target_max=340,
        target_ideal=255,
    )
    assert [b["heading"] for b in blocks] == ["Methods", inline_prose]


_REAL_EQUATION = '<equation id="eq-0004" format="latex">$$\nx = 1\n$$</equation>'
_REAL_DRAWING = (
    '<drawing id="im-0003" format="png" caption="Loop" path="a.png" src="" />'
)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("stray_line", "real_tag"),
    [
        pytest.param(
            "Write math inside an <equation> tag.",
            _REAL_EQUATION,
            id="unclosed-equation-body",
        ),
        pytest.param(
            "The <equation element is never opened.",
            _REAL_EQUATION,
            id="unclosed-equation-attributes",
        ),
        pytest.param(
            "The <drawing element has no end here.",
            _REAL_DRAWING,
            id="unclosed-drawing",
        ),
    ],
)
def test_block_to_paragraphs_stray_opener_keeps_line_boundaries(
    stray_line: str, real_tag: str
):
    """A literal opener in prose must not extend to a later real tag's end."""
    lines = [
        stray_line,
        "First paragraph between the stray opener and the real tag.",
        "Second paragraph between the stray opener and the real tag.",
        real_tag,
    ]
    paragraphs = _block_to_paragraphs("\n".join(lines))
    assert [p["text"] for p in paragraphs] == lines
