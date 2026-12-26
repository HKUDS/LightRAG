"""MinerU IR builder tests: content_list.json → IR translation."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from pathlib import Path

import pytest

from lightrag.chunker.paragraph_semantic import (
    _block_to_paragraphs,
    chunking_by_paragraph_semantic,
)
from lightrag.parser.external.mineru import MinerUIRBuilder
from lightrag.sidecar.writer import write_sidecar
from lightrag.utils import Tokenizer, TokenizerInterface
from lightrag.utils import logger as lightrag_logger
from tests._log_capture import capture_lightrag_logs


class _CharTokenizer(TokenizerInterface):
    """1:1 character-to-token mapping; no tiktoken download."""

    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


@contextmanager
def _captured_logs(caplog, level):
    """Capture lightrag logger records (see ``tests/_log_capture.py``)."""
    with capture_lightrag_logs(caplog):
        with caplog.at_level(level, logger=lightrag_logger.name):
            yield


def _distinct_records(caplog, needle: str, level: int) -> list[logging.LogRecord]:
    """Records at ``level`` whose message contains ``needle``, deduplicated.

    ``_captured_logs`` routes each record to caplog once, but deduplicating by
    identity keeps the count honest even if a record ever reaches caplog
    through a second handler: one ``logger`` call emits ONE ``LogRecord``
    object, so this counts calls — unlike deduplicating by message, which
    cannot tell one call from two.
    """
    seen: dict[int, logging.LogRecord] = {}
    for record in caplog.records:
        if record.levelno == level and needle in record.getMessage():
            seen.setdefault(id(record), record)
    return list(seen.values())


def _write_bundle(tmp_path: Path, content_list: list[dict]) -> Path:
    """Build a minimal *.mineru_raw/ directory."""
    raw = tmp_path / "doc.mineru_raw"
    raw.mkdir()
    (raw / "content_list.json").write_text(
        json.dumps(content_list, ensure_ascii=False), encoding="utf-8"
    )
    return raw


@pytest.mark.offline
def test_adapter_simple_text_and_heading(tmp_path: Path) -> None:
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "1 Introduction", "text_level": 1},
            {"type": "text", "text": "Body paragraph."},
            {"type": "text", "text": "1.1 Sub", "text_level": 2},
            {"type": "text", "text": "Sub body."},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="x.pdf")

    assert ir.doc_title == "1 Introduction"
    assert ir.document_format == "pdf"
    # Heading + body merge into a single block per heading.
    assert len(ir.blocks) == 2
    assert ir.blocks[0].heading == "1 Introduction"
    assert ir.blocks[0].level == 1
    # Heading line is rendered with markdown ``#`` prefix matching the level.
    assert ir.blocks[0].content_template == "# 1 Introduction\nBody paragraph."
    # Sub-heading updates stack and records parent.
    assert ir.blocks[1].heading == "1.1 Sub"
    assert ir.blocks[1].level == 2
    assert ir.blocks[1].parent_headings == ["1 Introduction"]
    assert ir.blocks[1].content_template == "## 1.1 Sub\nSub body."


@pytest.mark.offline
def test_adapter_preface_block_for_pre_heading_content(tmp_path: Path) -> None:
    """Items emitted before the first heading land in a synthetic
    ``Preface/Uncategorized`` block at level 0."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Floating intro line."},
            {"type": "list", "list_items": ["a", "b"]},
            {"type": "text", "text": "Section A", "text_level": 1},
            {"type": "text", "text": "A body."},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="p.pdf")

    assert len(ir.blocks) == 2
    preface = ir.blocks[0]
    assert preface.heading == "Preface/Uncategorized"
    assert preface.level == 0
    assert preface.parent_headings == []
    assert preface.content_template == "Floating intro line.\na\nb"

    section = ir.blocks[1]
    assert section.heading == "Section A"
    assert section.level == 1
    assert section.content_template == "# Section A\nA body."


@pytest.mark.offline
def test_adapter_merges_mixed_payloads_under_heading(tmp_path: Path) -> None:
    """Tables / images / equations / code under the same heading merge into
    one block; their placeholders appear in document order."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Methods", "text_level": 1},
            {"type": "text", "text": "We did stuff."},
            {
                "type": "table",
                "table_body": [["a", "b"], ["1", "2"]],
                "num_rows": 2,
                "num_cols": 2,
            },
            {"type": "image", "img_path": "images/fig1.png"},
            {"type": "equation", "text": "$$E = mc^2$$"},
            {
                "type": "code",
                "code_body": "print('ok')",
                "code_caption": ["Listing 1", "Smoke test"],
                "code_footnote": ["Python 3.12"],
            },
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")
    assert len(ir.blocks) == 1
    block = ir.blocks[0]
    assert block.heading == "Methods"
    assert block.level == 1
    assert len(block.tables) == 1
    assert len(block.drawings) == 1
    assert len(block.equations) == 1
    # Lines are joined in source order; the heading carries its ``#`` prefix.
    expected_lines = [
        "# Methods",
        "We did stuff.",
        f"{{{{TBL:{block.tables[0].placeholder_key}}}}}",
        f"{{{{IMG:{block.drawings[0].placeholder_key}}}}}",
        f"{{{{EQ:{block.equations[0].placeholder_key}}}}}",
        "Listing 1",
        "Smoke test",
        "print('ok')",
        "Python 3.12",
    ]
    assert block.content_template == "\n".join(expected_lines)


@pytest.mark.offline
def test_adapter_table_and_drawing_and_equation(tmp_path: Path) -> None:
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "table",
                "table_body": [["a", "b"], ["1", "2"]],
                "num_rows": 2,
                "num_cols": 2,
                "table_caption": ["Tbl", "Totals by group"],
                "header": [["a", "b"]],
            },
            {
                "type": "image",
                "img_path": "images/img_001.jpg",
                "image_caption": ["Fig 1", " ", "(a) before treatment"],
                "page_idx": 1,
                "bbox": [10, 20, 30, 40],
            },
            {"type": "equation", "text": "$E = mc^2$", "caption": "Eq 1"},
        ],
    )
    # The drawing references images/img_001.jpg — adapter accepts missing
    # files and produces an AssetSpec with source=None.
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="d.pdf")

    table_block = next(b for b in ir.blocks if b.tables)
    table = table_block.tables[0]
    assert table.rows == [["a", "b"], ["1", "2"]]
    assert table.num_rows == 2 and table.num_cols == 2
    assert table.caption == "Tbl / Totals by group"
    assert table.table_header == [["a", "b"]]
    assert table.self_ref == "content_list.json#/0"

    drawing_block = next(b for b in ir.blocks if b.drawings)
    drawing = drawing_block.drawings[0]
    assert drawing.fmt == "jpg"
    assert drawing.caption == "Fig 1 / (a) before treatment"
    assert drawing.self_ref == "content_list.json#/1"
    # Position carried through. The bbox-bearing item produces exactly one
    # fine-grained position (anchor + range) and is NOT also rolled into the
    # page-only summary channel — so the block has a single position entry,
    # not a duplicate summary + bbox pair.
    assert len(drawing_block.positions) == 1
    assert drawing_block.positions[0].type == "bbox"
    # Anchor is always serialized as a string (uniform on-disk format,
    # accommodates book pagination labels like Roman "ii").
    assert drawing_block.positions[0].anchor == "2"  # page_idx+1
    assert drawing_block.positions[0].range == [10.0, 20.0, 30.0, 40.0]

    # Asset is declared with the relative path as ref.
    assert any(a.ref == "images/img_001.jpg" for a in ir.assets)

    equation_block = next(b for b in ir.blocks if b.equations)
    eq = equation_block.equations[0]
    # IREquation.latex preserves MinerU's raw form so blocks.jsonl shows it
    # verbatim; equations.json strips the ``$`` wrappers downstream (writer).
    assert eq.latex == "$E = mc^2$"
    assert eq.is_block is True
    assert eq.caption == "Eq 1"
    assert eq.self_ref == "content_list.json#/2"


@pytest.mark.offline
def test_adapter_page_idx_aggregated_and_deduped_when_no_bbox(
    tmp_path: Path,
) -> None:
    """Real MinerU output carries ``page_idx`` on every item but rarely a
    ``bbox``. Each unique page contributing to a merged block must surface as
    one anchor-only ``{type:"bbox", anchor:<page+1>}`` entry, sorted, no
    duplicates, no ``range``.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Section", "text_level": 1, "page_idx": 0},
            {"type": "text", "text": "line A", "page_idx": 0},
            {"type": "text", "text": "line B", "page_idx": 1},
            {"type": "text", "text": "line C", "page_idx": 1},
            {"type": "text", "text": "line D", "page_idx": 2},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="p.pdf")

    assert len(ir.blocks) == 1
    block = ir.blocks[0]
    # Pages 0, 1, 2 → anchors "1", "2", "3" — one entry per unique page.
    # Anchors are persisted as strings for on-disk uniformity.
    assert len(block.positions) == 3
    anchors = [p.anchor for p in block.positions]
    assert anchors == ["1", "2", "3"]
    for pos in block.positions:
        assert pos.type == "bbox"
        # Page-only summary entries have no range; ``to_jsonable`` must omit
        # the key entirely.
        assert pos.range is None
        assert "range" not in pos.to_jsonable()


@pytest.mark.offline
def test_adapter_bbox_items_and_page_only_items_coexist(tmp_path: Path) -> None:
    """When a block merges both bbox-bearing and bbox-less items, the bbox
    items are emitted per-item (no dedupe, with ``range``) and only the
    bbox-less items contribute to the page-only summary. Ordering: summary
    first (sorted by anchor), bbox entries after (source order).
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Mixed", "text_level": 1, "page_idx": 1},
            {
                "type": "image",
                "img_path": "images/fig.png",
                "page_idx": 1,
                "bbox": [10, 20, 30, 40],
            },
            {"type": "text", "text": "tail line", "page_idx": 2},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")

    assert len(ir.blocks) == 1
    positions = ir.blocks[0].positions
    # One page-only summary for page 3 (the bbox-less tail line) and one
    # bbox entry for page 2 (the image). The heading item has page_idx=1
    # but no bbox, so it adds anchor 2 to the page set — combined with the
    # tail item's anchor 3 the summary section has TWO anchors (1+1, 2+1).
    assert [(p.anchor, p.range) for p in positions] == [
        ("2", None),
        ("3", None),
        ("2", [10.0, 20.0, 30.0, 40.0]),
    ]


@pytest.mark.offline
def test_adapter_page_sort_books_convention_with_mixed_anchors(
    tmp_path: Path,
) -> None:
    """Block merges items with Roman preface labels and Arabic numerals.

    Two guarantees:

    1. The adapter must not crash when sorting heterogeneous anchors — a
       previous bug surfaced ``TypeError: '<' not supported between
       instances of 'str' and 'int'`` whenever ``page_idx`` mixed types.
    2. Output order follows book pagination convention: Roman / letter
       labels first (lexical), then numeric pages by integer value, so
       ``"2"`` precedes ``"10"`` (not ``"10"`` before ``"2"`` as a naive
       lexical sort would do).
    """
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "text",
                "text": "Mixed Pagination",
                "text_level": 1,
                "page_idx": "i",
            },
            {"type": "text", "text": "preface intro", "page_idx": "i"},
            {"type": "text", "text": "preface tail", "page_idx": "ii"},
            {"type": "text", "text": "chapter line A", "page_idx": 1},  # → "2"
            {"type": "text", "text": "chapter line B", "page_idx": 9},  # → "10"
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="mix.pdf")

    assert len(ir.blocks) == 1
    anchors = [p.anchor for p in ir.blocks[0].positions]
    # Roman labels first (lex order), then numerics by int value.
    assert anchors == ["i", "ii", "2", "10"]


@pytest.mark.offline
def test_adapter_empty_text_item_does_not_leak_page_to_block(
    tmp_path: Path,
) -> None:
    """An item whose body is empty must NOT contribute its ``page_idx`` to
    the current block's positions — otherwise spurious pages from
    content-less items poison provenance.

    Regression: empty text on page 99 sits between two real headings; its
    page must not appear under either block.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Section A", "text_level": 1, "page_idx": 0},
            {"type": "text", "text": "real body", "page_idx": 0},
            # Empty body — should be silently dropped, page_idx not recorded.
            {"type": "text", "text": "", "page_idx": 98},
            {"type": "text", "text": "Section B", "text_level": 1, "page_idx": 1},
            {"type": "text", "text": "next body", "page_idx": 1},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="leak.pdf")

    assert len(ir.blocks) == 2
    a_anchors = [p.anchor for p in ir.blocks[0].positions]
    b_anchors = [p.anchor for p in ir.blocks[1].positions]
    # Section A only mentions page 1 (page_idx 0 + 1) — NOT 99 from the
    # dropped empty item.
    assert a_anchors == ["1"]
    assert "99" not in a_anchors and "99" not in b_anchors
    # Section B only mentions page 2 (page_idx 1 + 1).
    assert b_anchors == ["2"]


@pytest.mark.offline
def test_adapter_each_heading_starts_its_own_block(tmp_path: Path) -> None:
    """Every recognized heading starts its own block. Back-to-back headings
    with no body between them are NOT folded — each becomes a standalone
    block whose content is just the heading line; the heading that does have
    a following body merges that body in. Mirrors the native docx parser.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "1 Top", "text_level": 1},
            {"type": "text", "text": "1.1 Mid", "text_level": 2},
            {"type": "text", "text": "1.1.1 Deep", "text_level": 3},
            {"type": "text", "text": "Body for deep."},
            {"type": "text", "text": "2 Top Again", "text_level": 1},
            {"type": "text", "text": "More body."},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")

    summary = [
        (b.heading, b.content_template, b.level, b.parent_headings) for b in ir.blocks
    ]
    assert summary == [
        ("1 Top", "# 1 Top", 1, []),
        ("1.1 Mid", "## 1.1 Mid", 2, ["1 Top"]),
        (
            "1.1.1 Deep",
            "### 1.1.1 Deep\nBody for deep.",
            3,
            ["1 Top", "1.1 Mid"],
        ),
        ("2 Top Again", "# 2 Top Again\nMore body.", 1, []),
    ]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("headings", "expected_parents"),
    [
        # No level 1 (no detected doc_title): siblings, not parents.
        (
            [("Intro", 2), ("Methods", 2), ("Results", 2)],
            [[], [], []],
        ),
        # Skipped level: C2 is C1's sibling, B pops both level-3 headings.
        (
            [("A", 1), ("C1", 3), ("C2", 3), ("B", 2), ("B-sub", 3)],
            [[], ["A"], ["A"], ["A"], ["A", "B"]],
        ),
    ],
)
def test_adapter_parent_headings_are_ancestors_when_levels_skip(
    tmp_path: Path,
    headings: list[tuple[str, int]],
    expected_parents: list[list[str]],
) -> None:
    """``parent_headings`` lists only strictly shallower headings, even when
    the document starts below level 1 or skips a level."""
    content_list = []
    for title, level in headings:
        content_list += [
            {"type": "text", "text": title, "text_level": level},
            {"type": "text", "text": f"{title} body"},
        ]
    raw = _write_bundle(tmp_path, content_list)
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")

    assert [b.heading for b in ir.blocks] == [t for t, _ in headings]
    assert [b.parent_headings for b in ir.blocks] == expected_parents


@pytest.mark.offline
@pytest.mark.parametrize("level", [1, 2])
def test_adapter_sibling_sections_chunk_the_same_at_any_start_level(
    tmp_path: Path, level: int
) -> None:
    """End to end: sidecar → P chunker. Siblings starting at level 2 must
    share a parent path and merge exactly like siblings starting at level 1."""
    raw = _write_bundle(
        tmp_path,
        [
            item
            for title in ("Intro", "Methods", "Results")
            for item in (
                {"type": "text", "text": title, "text_level": level},
                {"type": "text", "text": f"{title} body"},
            )
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")
    parsed = write_sidecar(
        ir,
        parsed_dir=tmp_path / "doc.parsed",
        doc_id="doc-" + "0" * 32,
        engine="mineru",
    )
    chunks = chunking_by_paragraph_semantic(
        Tokenizer("char", _CharTokenizer()),
        parsed["content"],
        600,
        blocks_path=parsed["blocks_path"],
    )

    assert len(chunks) == 1
    assert chunks[0]["heading"]["parent_headings"] == []


@pytest.mark.offline
def test_adapter_heading_markdown_prefix_cap_and_existing_marker(
    tmp_path: Path,
) -> None:
    """Heading prefix is capped at six ``#`` and a heading whose text already
    carries a markdown prefix is not double-prefixed in content but is stored
    cleanly in metadata."""
    raw = _write_bundle(
        tmp_path,
        [
            # level 7 → clamped to six "#".
            {"type": "text", "text": "Deep", "text_level": 7},
            {"type": "text", "text": "deep body."},
            # Source text already a markdown heading → kept verbatim.
            {"type": "text", "text": "# Already MD", "text_level": 1},
            {"type": "text", "text": "md body."},
            {"type": "text", "text": "## Child MD", "text_level": 2},
            {"type": "text", "text": "child body."},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")

    first_lines = [b.content_template.split("\n")[0] for b in ir.blocks]
    assert first_lines == ["###### Deep", "# Already MD", "## Child MD"]
    assert [(b.heading, b.parent_headings) for b in ir.blocks] == [
        ("Deep", []),
        ("Already MD", []),
        ("Child MD", ["Already MD"]),
    ]


@pytest.mark.offline
def test_adapter_adjacent_shallower_heading_starts_new_block(
    tmp_path: Path,
) -> None:
    """Inverse case: when the second adjacent heading is shallower (level
    number smaller or equal), it must NOT merge — it starts a new block.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "1.1 Mid first", "text_level": 2},
            {"type": "text", "text": "2 Top after", "text_level": 1},
            {"type": "text", "text": "body"},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")

    # The first block is heading-only; the writer downstream will keep it
    # (the merged-heading rule only forwards DEEPER headings).
    assert len(ir.blocks) == 2
    assert ir.blocks[0].heading == "1.1 Mid first"
    assert ir.blocks[0].level == 2
    assert ir.blocks[0].content_template == "## 1.1 Mid first"

    assert ir.blocks[1].heading == "2 Top after"
    assert ir.blocks[1].level == 1
    assert ir.blocks[1].content_template == "# 2 Top after\nbody"


@pytest.mark.offline
def test_adapter_body_breaks_adjacent_heading_merge(tmp_path: Path) -> None:
    """Once any body content lands in the current block, the next heading —
    even a deeper one — must flush and open a fresh block (no merge)."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "1 Top", "text_level": 1},
            {"type": "text", "text": "Intro line under 1."},
            {"type": "text", "text": "1.1 Mid", "text_level": 2},
            {"type": "text", "text": "Mid body."},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="m.pdf")

    assert len(ir.blocks) == 2
    assert ir.blocks[0].content_template == "# 1 Top\nIntro line under 1."
    assert ir.blocks[1].heading == "1.1 Mid"
    assert ir.blocks[1].parent_headings == ["1 Top"]
    assert ir.blocks[1].content_template == "## 1.1 Mid\nMid body."


@pytest.mark.offline
def test_adapter_block_equation_preserves_dollar_wrappers(tmp_path: Path) -> None:
    """Block equations keep the ``$$`` markers verbatim on IREquation.latex
    so the writer renders blocks.jsonl's ``<equation>`` body byte-identical
    to MinerU's source. The downstream writer is responsible for stripping
    them when generating equations.json."""
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "equation",
                "text": "$$\n\\int_0^1 x dx = \\tfrac{1}{2}\n$$",
                "text_format": "block",
                "caption": "Eq A",
            },
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="b.pdf")
    eq = ir.blocks[0].equations[0]
    assert eq.is_block is True
    # No stripping in the adapter; whitespace.strip() only.
    assert eq.latex == "$$\n\\int_0^1 x dx = \\tfrac{1}{2}\n$$"


@pytest.mark.offline
def test_adapter_empty_equation_dropped(tmp_path: Path) -> None:
    """Fix 2: equation items with empty text MUST NOT enter the IR (and
    consequently not the sidecar). They previously left dangling sidecar
    entries."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "equation", "text": "", "caption": "ghost"},
            {"type": "equation", "text": "   ", "caption": "ghost"},
            {"type": "text", "text": "kept"},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="g.pdf")
    eq_count = sum(len(b.equations) for b in ir.blocks)
    assert eq_count == 0
    assert any(b.content_template == "kept" for b in ir.blocks)


@pytest.mark.offline
def test_adapter_empty_table_dropped(tmp_path: Path) -> None:
    """Table items with no usable body MUST NOT enter the IR, but their
    caption and footnote stay in the reading flow as ordinary text.

    MinerU sometimes misidentifies a page-number / blank region as a table
    and emits a body-less ``table`` item (missing ``table_body``/``rows``,
    or with an empty string / empty grid). Leaving such items in the IR
    would later trip the analyze worker's hard-failure path on empty
    ``content``. The IR builder filters them upstream.
    """
    raw = _write_bundle(
        tmp_path,
        [
            # 1) Body field completely absent. Its page must not leak into
            #    the block: nothing of it is written.
            {"type": "table", "num_rows": 0, "num_cols": 0, "page_idx": 6},
            # 2) Empty string body (matches the real m012-manual.pdf bug),
            #    here with a caption and a footnote, whose page is kept.
            {
                "type": "table",
                "table_body": "",
                "table_caption": ["Table 3", "Revenue"],
                "table_footnote": ["Unaudited"],
                "page_idx": 1,
            },
            # 3) Empty list body.
            {"type": "table", "rows": []},
            # 4) Grid with only blank cells.
            {"type": "table", "rows": [["", "  "], ["\t", ""]]},
            # 5) A real text item so the IR is not entirely empty.
            {"type": "text", "text": "kept"},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="t.pdf")
    table_count = sum(len(b.tables) for b in ir.blocks)
    assert table_count == 0
    # No table placeholder should leak into the rendered content either.
    joined = "\n".join(b.content_template for b in ir.blocks)
    assert "TBL:" not in joined
    assert "Table 3\nRevenue\nUnaudited" in joined
    assert "kept" in joined
    anchors = {p.anchor for b in ir.blocks for p in b.positions}
    assert anchors == {"2"}


@pytest.mark.offline
def test_adapter_logs_structural_item_dropped_without_text(
    tmp_path: Path, caplog
) -> None:
    """An item the dispatch does not know and that carries no usable text is
    lost without a trace — that is how the dropped ``chart`` items stayed
    invisible. Leave a debug breadcrumb for those, but not for text-typed
    items whose emptiness is ordinary layout noise.

    The breadcrumb carries ``self_ref`` and the item's key set: the type alone
    does not identify which item to look at, nor what payload shape the
    dispatch failed to map.
    """
    raw = _write_bundle(
        tmp_path,
        [
            # Picture-like type the dispatch does not handle: worth a log line.
            {"type": "header_image", "img_path": "images/logo.png", "page_idx": 3},
            # Blank running head: expected to be empty, must stay silent.
            {"type": "header", "text": "", "page_idx": 3},
        ],
    )
    with _captured_logs(caplog, logging.DEBUG):
        MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")

    records = _distinct_records(caplog, "no usable text", logging.DEBUG)
    assert len(records) == 1
    assert records[0].getMessage() == (
        "[mineru_ir_builder] 'h.pdf': dropping item with no usable text "
        "(type=header_image, page_idx=3, self_ref=content_list.json#/0, "
        "keys=['img_path', 'page_idx', 'type'])"
    )


@pytest.mark.offline
def test_adapter_warns_once_per_document_about_dropped_items(
    tmp_path: Path, caplog
) -> None:
    """The per-item breadcrumb is DEBUG, which a deployment running at INFO
    never sees. One WARNING per document names the types that went missing, so
    the loss is visible on the first ingest instead of after a manual audit.

    It names the document: parse workers run concurrently and no log formatter
    supplies per-document context, so a bare type/count line in an interleaved
    batch cannot be attributed to an input file.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "header_image", "img_path": "images/a.png", "page_idx": 1},
            {"type": "header_image", "img_path": "images/b.png", "page_idx": 2},
            # Neither ``type`` nor ``label``: renders as ``<untyped>``.
            {"img_path": "images/c.png", "page_idx": 2},
            # Layout noise on both counts: must not be counted nor logged.
            {"type": "header", "text": "", "page_idx": 1},
            {"type": "text", "text": "Kept body.", "page_idx": 1},
        ],
    )
    with _captured_logs(caplog, logging.DEBUG):
        ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="w.pdf")

    records = _distinct_records(caplog, "item(s) dropped", logging.WARNING)
    assert len(records) == 1
    assert records[0].getMessage() == (
        "[mineru_ir_builder] 'w.pdf': 3 content_list item(s) dropped with no "
        "usable text: <untyped>=1, header_image=2"
    )
    # The warning is a report, not a behaviour change: the body still carries
    # the text item and nothing else entered the IR.
    assert "Kept body." in "\n".join(b.content_template for b in ir.blocks)


@pytest.mark.offline
def test_adapter_no_warning_when_nothing_dropped(tmp_path: Path, caplog) -> None:
    """A document whose items the dispatch handles must stay silent — a
    per-document warning that fires on ordinary input is noise an operator
    learns to ignore.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Title", "text_level": 1},
            {"type": "text", "text": "Body."},
            {"type": "image", "img_path": "images/x.png", "page_idx": 1},
            # Empty text-typed items: known layout noise, not a drop to report.
            {"type": "header", "text": "", "page_idx": 1},
            {"type": "page_number", "text": "12", "page_idx": 1},
        ],
    )
    with _captured_logs(caplog, logging.DEBUG):
        MinerUIRBuilder().normalize_from_workdir(raw, document_name="q.pdf")

    assert _distinct_records(caplog, "dropped", logging.WARNING) == []
    assert _distinct_records(caplog, "no usable text", logging.DEBUG) == []


@pytest.mark.offline
def test_adapter_logs_empty_equation_dropped(tmp_path: Path, caplog) -> None:
    """An empty ``equation`` is dropped by its own branch so it never reaches
    the sidecar. That drop was the one silent hole left: the empty-table branch
    logs, the text fallback logs, this one did not.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Body."},
            {"type": "equation", "text": "   ", "page_idx": 4},
        ],
    )
    with _captured_logs(caplog, logging.DEBUG):
        ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="e.pdf")

    records = _distinct_records(caplog, "empty equation", logging.DEBUG)
    assert len(records) == 1
    assert records[0].getMessage() == (
        "[mineru_ir_builder] 'e.pdf': dropping empty equation item "
        "(page_idx=4, self_ref=content_list.json#/1)"
    )
    # A local drop of a known type stays out of the per-document summary.
    assert _distinct_records(caplog, "item(s) dropped", logging.WARNING) == []
    assert sum(len(b.equations) for b in ir.blocks) == 0


@pytest.mark.offline
def test_adapter_page_number_dropped(tmp_path: Path) -> None:
    """``page_number`` items are layout noise and MUST NOT enter the IR.

    MinerU emits a ``page_number`` item per page. Empty-text page numbers were
    already dropped by the fallback's _append_text guard, but page numbers that
    carry real text (``"12"``, ``"iii"``) previously leaked into block content
    and contaminated the block's positions with their page_idx. The IR builder
    now skips them outright regardless of text.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "kept", "page_idx": 0},
            # Page number carrying real text — the regression case.
            {"type": "page_number", "text": "12", "page_idx": 7},
            # Roman-numeral page number.
            {"type": "page_number", "text": "iii", "page_idx": 8},
            # Blank/whitespace page number.
            {"type": "page_number", "text": "- ", "page_idx": 9},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="p.pdf")
    joined = "\n".join(b.content_template for b in ir.blocks)
    assert "12" not in joined
    assert "iii" not in joined
    assert "kept" in joined
    # The page_idx of skipped page numbers must not leak into block positions.
    # Anchors are 1-based strings, so page_idx 7/8/9 would surface as 8/9/10.
    anchors = {pos.anchor for b in ir.blocks for pos in b.positions}
    assert anchors.isdisjoint({"8", "9", "10"})


@pytest.mark.offline
def test_adapter_bbox_attributes_default_and_override(tmp_path: Path) -> None:
    raw = _write_bundle(tmp_path, [{"type": "text", "text": "x"}])
    adapter = MinerUIRBuilder()
    ir = adapter.normalize_from_workdir(raw, document_name="x.pdf")
    assert ir.bbox_attributes == {"origin": "LEFTTOP", "max": 1000}


@pytest.mark.offline
def test_adapter_bbox_attributes_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "MINERU_BBOX_ATTRIBUTES",
        '{"origin": "LEFTBOTTOM", "max": 612}',
    )
    raw = _write_bundle(tmp_path, [{"type": "text", "text": "x"}])
    adapter = MinerUIRBuilder()
    ir = adapter.normalize_from_workdir(raw, document_name="x.pdf")
    assert ir.bbox_attributes == {"origin": "LEFTBOTTOM", "max": 612}


@pytest.mark.offline
def test_adapter_engine_version_recorded_in_split_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINERU_ENGINE_VERSION", "magic-pdf 1.5.4")
    raw = _write_bundle(tmp_path, [{"type": "text", "text": "x"}])
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="x.pdf")
    assert ir.split_option == {"engine_version": "magic-pdf 1.5.4"}


@pytest.mark.offline
def test_adapter_missing_content_list_raises(tmp_path: Path) -> None:
    raw_dir = tmp_path / "bad.mineru_raw"
    raw_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        MinerUIRBuilder().normalize_from_workdir(raw_dir, document_name="x.pdf")


def _single_block_paragraphs(tmp_path: Path, ir) -> list[dict]:
    """Write a single-block sidecar and recover its P-chunker paragraphs."""
    parsed = write_sidecar(
        ir,
        parsed_dir=tmp_path / "doc.parsed",
        doc_id="doc-" + "0" * 32,
        engine="mineru",
    )
    content_rows = [
        row
        for line in Path(parsed["blocks_path"]).read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line)).get("type") == "content"
    ]
    assert len(content_rows) == 1
    return _block_to_paragraphs(content_rows[0]["content"])


_HTML_MERGED_TABLE_CASES = [
    pytest.param(
        (
            '<table><thead><tr><th rowspan="2">Metric</th>'
            '<th colspan="2">Group</th></tr><tr><th>A</th><th>B</th></tr></thead>'
            "<tbody><tr><td>Accuracy</td><td>91%</td><td>93%</td></tr></tbody></table>"
        ),
        (
            '<table><thead><tr><th rowspan="2">Metric</th>'
            '<th colspan="2">Group</th></tr><tr><th>A</th><th>B</th></tr></thead>'
            "<tbody><tr><td>Accuracy</td><td>91%</td><td>93%</td></tr></tbody></table>"
        ),
        (
            '<thead><tr><th rowspan="2">Metric</th>'
            '<th colspan="2">Group</th></tr><tr><th>A</th><th>B</th></tr></thead>'
        ),
        id="single-line",
    ),
    pytest.param(
        (
            '<table>\r\n<thead>\n<tr><th rowspan="2">Metric</th>\r'
            '<th colspan="2">Group</th></tr>\n<tr><th>A</th><th>B</th></tr>\r\n</thead>\n'
            "<tbody>\r\n<tr><td>Accuracy</td><td>91%</td><td>93%</td></tr>\n</tbody>\r\n</table>"
        ),
        (
            '<table> <thead> <tr><th rowspan="2">Metric</th> '
            '<th colspan="2">Group</th></tr> <tr><th>A</th><th>B</th></tr> </thead> '
            "<tbody> <tr><td>Accuracy</td><td>91%</td><td>93%</td></tr> </tbody> </table>"
        ),
        (
            '<thead> <tr><th rowspan="2">Metric</th> '
            '<th colspan="2">Group</th></tr> <tr><th>A</th><th>B</th></tr> </thead>'
        ),
        id="multiline-line-breaks",
    ),
]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("table_html", "expected_html", "expected_thead"),
    _HTML_MERGED_TABLE_CASES,
)
def test_adapter_html_table_preserves_merged_cells_and_extracts_thead(
    tmp_path: Path,
    table_html: str,
    expected_html: str,
    expected_thead: str,
) -> None:
    """MinerU HTML table_body must stay single-line HTML so rowspan/colspan
    survive and P chunking recovers one intact table paragraph."""
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "table",
                "table_body": table_html,
                "table_caption": ["Tbl"],
            }
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]

    assert table.rows is None
    assert table.html == expected_html
    assert 'rowspan="2"' in table.html
    assert 'colspan="2"' in table.html
    assert (
        table.body_override
        == expected_html.removeprefix("<table>").removesuffix("</table>").strip()
    )
    assert table.num_rows == 3
    assert table.num_cols == 3
    assert table.caption == "Tbl"
    # The <thead> is preserved verbatim (raw HTML) so rowspan/colspan survive —
    # not flattened into a grid.
    assert table.table_header == expected_thead
    assert 'rowspan="2"' in table.table_header
    assert 'colspan="2"' in table.table_header

    # End-to-end sidecar -> P chunker paragraph recovery: the emitted <table>
    # tag must stay on a single line so split("\n") keeps is_table=True.
    paragraphs = _single_block_paragraphs(tmp_path, ir)
    assert len(paragraphs) == 1
    assert paragraphs[0]["is_table"] is True
    assert "\r" not in paragraphs[0]["text"]


@pytest.mark.offline
def test_adapter_html_table_header_preserves_spans(tmp_path: Path) -> None:
    """A spanned <thead> is stored verbatim — colspan/rowspan markup is kept
    intact rather than flattened into a rectangular grid (so merged-cell
    semantics survive into every repeated header chunk downstream)."""
    thead = (
        "<thead>"
        '<tr><th>ID</th><th colspan="3">Scores</th></tr>'
        '<tr><th>n</th><th>A</th><th colspan="2">BC</th></tr>'
        "</thead>"
    )
    table_html = (
        f"<table>{thead}<tbody>"
        "<tr><td>1</td><td>x</td><td>y</td><td>z</td></tr>"
        "</tbody></table>"
    )
    raw = _write_bundle(tmp_path, [{"type": "table", "table_body": table_html}])
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]
    assert table.num_cols == 4
    assert table.table_header == thead
    assert table.table_header.count('colspan="3"') == 1
    assert table.table_header.count('colspan="2"') == 1


@pytest.mark.offline
def test_adapter_html_table_without_thead_does_not_guess_header(
    tmp_path: Path,
) -> None:
    """Only a real HTML <thead> should populate table_header."""
    table_html = (
        "<table><tbody><tr><td>H1</td><td>H2</td></tr>"
        "<tr><td>a</td><td>b</td></tr></tbody></table>"
    )
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "table",
                "table_body": table_html,
                "num_rows": 1,
                "num_cols": 2,
            }
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]
    assert table.rows is None
    assert table.html == table_html
    assert table.table_header is None


@pytest.mark.offline
def test_adapter_html_table_without_thead_falls_back_to_header_grid(
    tmp_path: Path,
) -> None:
    """An HTML table whose markup carries no <thead> but for which MinerU
    supplied a separate ``header`` grid keeps that grid (the writer renders it to
    a span-less single-line <thead>) rather than silently dropping the recovered
    header or leaking embedded line breaks into ``tables.json``."""
    table_html = (
        "<table><tbody><tr><td>a</td><td>b</td></tr></tbody></table>"  # no <thead>
    )
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "table",
                "table_body": table_html,
                "header": [["H1\r\n(unit)", "H2\rA\nB"]],
                "num_rows": 1,
                "num_cols": 2,
            }
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]
    assert table.html == table_html
    assert table.table_header == [["H1 (unit)", "H2 A B"]]  # grid kept & flattened

    parsed_dir = tmp_path / "doc.parsed"
    write_sidecar(
        ir,
        parsed_dir=parsed_dir,
        doc_id="doc-" + "0" * 32,
        engine="mineru",
    )
    tables_json = json.loads((parsed_dir / "h.tables.json").read_text(encoding="utf-8"))
    table_entry = next(iter(tables_json["tables"].values()))
    assert (
        table_entry["table_header"]
        == "<thead><tr><th>H1 (unit)</th><th>H2 A B</th></tr></thead>"
    )


@pytest.mark.offline
def test_adapter_html_table_attr_with_gt_keeps_inner_body(tmp_path: Path) -> None:
    """A ``>`` inside a ``<table>`` attribute must not truncate the open tag,
    so ``body_override`` still strips the full ``<table …>`` wrapper."""
    table_html = '<table data-x="a>b"><tbody><tr><td>v</td></tr></tbody></table>'
    raw = _write_bundle(
        tmp_path,
        [{"type": "table", "table_body": table_html}],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]
    assert table.html == table_html
    assert table.body_override == "<tbody><tr><td>v</td></tr></tbody>"


@pytest.mark.offline
def test_adapter_empty_html_table_falls_back_to_full_html(tmp_path: Path) -> None:
    """A degenerate ``<table></table>`` has no inner body, so ``body_override``
    stays None and the writer renders ``table.html`` verbatim."""
    raw = _write_bundle(
        tmp_path,
        [{"type": "table", "table_body": "<table></table>"}],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]
    assert table.html == "<table></table>"
    assert table.body_override is None


@pytest.mark.offline
def test_adapter_html_table_strips_html_body_wrapper(tmp_path: Path) -> None:
    """MinerU's table model may wrap output in ``<html><body>``; the adapter
    must unwrap to a single ``<table>`` so the writer does not nest tables and
    ``TABLE_TAG_RE`` consumers are not truncated at the inner ``</table>``."""
    inner = (
        '<thead><tr><th colspan="2">G</th></tr></thead>'
        "<tbody><tr><td>a</td><td>b</td></tr></tbody>"
    )
    payload = f"<html><body><table>{inner}</table></body></html>"
    raw = _write_bundle(tmp_path, [{"type": "table", "table_body": payload}])
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="h.pdf")
    table = ir.blocks[0].tables[0]
    assert table.html == f"<table>{inner}</table>"  # <html>/<body> wrapper gone
    assert table.body_override == inner  # block text renders only the inner body
    assert table.num_cols == 2
    # The <thead> is kept verbatim (colspan preserved), not flattened to a grid.
    assert table.table_header == '<thead><tr><th colspan="2">G</th></tr></thead>'


@pytest.mark.offline
def test_adapter_list_items_joined_with_newline(tmp_path: Path) -> None:
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "list", "list_items": ["one", "two", "three"]},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="l.pdf")
    assert ir.blocks[0].content_template == "one\ntwo\nthree"


@pytest.mark.offline
def test_adapter_index_items_joined_and_positioned(tmp_path: Path) -> None:
    """``index`` (table of contents) items carry ``list_items`` in the
    content_list V1 vocabulary. They must be consumed like ``list``: labels
    survive into the block body in order and the item's page/bbox position is
    recorded. The generic text fallback finds no text key on an index item,
    so before the dispatch fix both the TOC labels and the page position were
    dropped from the sidecar.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Contents", "text_level": 1, "page_idx": 0},
            {
                "type": "index",
                "list_items": ["- [Intro](#intro)", "    - Sub A", "- Appendix"],
                "page_idx": 2,
                "bbox": [100, 200, 900, 700],
            },
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="toc.pdf")

    assert len(ir.blocks) == 1
    block = ir.blocks[0]
    assert block.content_template == (
        "# Contents\n- [Intro](#intro)\n    - Sub A\n- Appendix"
    )
    # The heading contributes the page-only anchor "1"; the index item's bbox
    # yields one fine-grained position with anchor page_idx+1 = "3".
    assert [(p.anchor, p.range) for p in block.positions] == [
        ("1", None),
        ("3", [100.0, 200.0, 900.0, 700.0]),
    ]


@pytest.mark.offline
@pytest.mark.parametrize("item_type", ["list", "index"])
@pytest.mark.parametrize(
    ("payload", "kept_text"),
    [
        ({"list_items": []}, None),
        ({}, None),
        ({"text": "fallback line"}, "fallback line"),
    ],
    ids=["empty-list-items", "missing-list-items", "text-fallback"],
)
def test_adapter_list_and_index_empty_or_missing_list_items(
    tmp_path: Path, item_type: str, payload: dict, kept_text: str | None
) -> None:
    """Empty or missing ``list_items`` behaves identically for ``list`` and
    ``index``: an empty join drops the item without leaking its ``page_idx``
    into the block, while missing ``list_items`` falls back to ``_coerce_text``
    exactly like the list branch does."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Sec", "text_level": 1, "page_idx": 0},
            {"type": "text", "text": "body", "page_idx": 0},
            {"type": item_type, "page_idx": 5, **payload},
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="e.pdf")

    assert len(ir.blocks) == 1
    block = ir.blocks[0]
    if kept_text is None:
        assert block.content_template == "# Sec\nbody"
        # The dropped item's page (5+1=6) must not leak into positions.
        assert [p.anchor for p in block.positions] == ["1"]
    else:
        assert block.content_template == f"# Sec\nbody\n{kept_text}"
        assert [p.anchor for p in block.positions] == ["1", "6"]


@pytest.mark.offline
def test_adapter_drawing_asset_source_only_when_file_exists(
    tmp_path: Path,
) -> None:
    """The adapter should declare an AssetSpec for the drawing in both
    cases, but ``source`` is set only when the bytes are on disk; the
    writer then warns and skips a missing-source asset."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "image", "img_path": "images/exists.png"},
            {"type": "image", "img_path": "images/missing.png"},
        ],
    )
    (raw / "images").mkdir()
    (raw / "images" / "exists.png").write_bytes(b"\x89PNG")

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="a.pdf")
    by_ref = {a.ref: a for a in ir.assets}
    assert by_ref["images/exists.png"].source is not None
    assert by_ref["images/missing.png"].source is None


@pytest.mark.offline
def test_adapter_chart_item_becomes_drawing(tmp_path: Path) -> None:
    """MinerU emits ``chart`` items (diagrams, plots, oscillograms) with
    ``img_path`` + ``chart_caption`` / ``chart_footnote`` and an often empty
    ``content``. They must become drawings like ``image`` items — otherwise
    the text fallback silently drops picture, caption and footnote.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "chart",
                "img_path": "images/chart_001.jpg",
                "content": "",
                "chart_caption": ["Abbildung 3-58"],
                "chart_footnote": [],
                "bbox": [57, 621, 318, 762],
                "page_idx": 125,
            },
            {
                "type": "chart",
                "img_path": "images/chart_002.jpg",
                "content": "",
                "chart_caption": [],
                "chart_footnote": ["Abbildung 4-17. Das obere Diagramm …"],
                "page_idx": 166,
            },
        ],
    )
    (raw / "images").mkdir()
    (raw / "images" / "chart_001.jpg").write_bytes(b"\xff\xd8\xffJPG")

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="c.pdf")

    drawings = [d for b in ir.blocks for d in b.drawings]
    assert len(drawings) == 2
    assert drawings[0].asset_ref == "images/chart_001.jpg"
    assert drawings[0].fmt == "jpg"
    assert drawings[0].caption == "Abbildung 3-58"
    assert drawings[0].self_ref == "content_list.json#/0"
    assert drawings[1].footnotes == ["Abbildung 4-17. Das obere Diagramm …"]

    # Placeholders are emitted into the block body like for images.
    body = "\n".join(b.content_template for b in ir.blocks)
    assert f"{{{{IMG:{drawings[0].placeholder_key}}}}}" in body

    # Both charts are declared as assets; bytes are attached when on disk.
    by_ref = {a.ref: a for a in ir.assets}
    assert by_ref["images/chart_001.jpg"].source is not None
    assert by_ref["images/chart_002.jpg"].source is None


@pytest.mark.offline
def test_adapter_drawing_body_content_kept_next_to_placeholder(
    tmp_path: Path,
) -> None:
    """MinerU fills ``content`` on ``chart`` / ``image`` items whenever the
    model recognised the picture's data (e.g. a chart's data table). That
    text must stay in the block body next to the ``{{IMG:k}}`` placeholder —
    it is the only retrievable form of it when no VLM analysis runs.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "text", "text": "Results", "text_level": 1},
            {
                "type": "chart",
                "img_path": "images/c1.jpg",
                "content": "| year | value |\n|---|---|\n| 2024 | 42 |",
                "chart_caption": ["Abb. 3-58"],
                "chart_footnote": ["src: X"],
            },
            {
                "type": "image",
                "img_path": "images/i1.jpg",
                "content": "OCR'd label text",
            },
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="c.pdf")

    block = ir.blocks[0]
    chart, image = block.drawings
    assert block.content_template == (
        "# Results\n"
        f"{{{{IMG:{chart.placeholder_key}}}}}\n"
        "| year | value |\n|---|---|\n| 2024 | 42 |\n"
        f"{{{{IMG:{image.placeholder_key}}}}}\n"
        "OCR'd label text"
    )
    # Caption / footnote still travel on the drawing, not in the body text.
    assert chart.caption == "Abb. 3-58"
    assert chart.footnotes == ["src: X"]


@pytest.mark.offline
def test_adapter_drawing_body_text_read_from_all_payload_keys(
    tmp_path: Path,
) -> None:
    """The picture body must be read the way the text fallback used to read
    it (``_coerce_text``), not from ``content`` alone. MinerU puts that text
    under ``text`` or ``body`` as well; before charts had their own branch the
    fallback surfaced it, so reading one key only would drop it.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "chart",
                "img_path": "images/c1.jpg",
                "text": "chart data table: 2024 = 42",
            },
            {
                "type": "chart",
                "img_path": "images/c2.jpg",
                "body": "oscillogram legend",
            },
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="c.pdf")

    chart_a, chart_b = ir.blocks[0].drawings
    assert ir.blocks[0].content_template == (
        f"{{{{IMG:{chart_a.placeholder_key}}}}}\n"
        "chart data table: 2024 = 42\n"
        f"{{{{IMG:{chart_b.placeholder_key}}}}}\n"
        "oscillogram legend"
    )


@pytest.mark.offline
def test_adapter_drawing_non_string_body_never_enters_block_text(
    tmp_path: Path,
) -> None:
    """A non-string ``content`` (MinerU's v2 content_list nests the path under
    ``content.image_source.path``) must NOT reach the block body: it would be
    ``str()``-ed into a Python repr that then gets chunked, embedded and
    returned by retrieval. ``_coerce_text``'s ``isinstance`` guard is what
    keeps it out.
    """
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "chart",
                "img_path": "images/a.png",
                "content": {"image_source": {"path": "images/a.png"}},
            },
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="c.pdf")

    drawing = ir.blocks[0].drawings[0]
    body = ir.blocks[0].content_template
    assert body == f"{{{{IMG:{drawing.placeholder_key}}}}}"
    assert "image_source" not in body


@pytest.mark.offline
def test_adapter_refuses_path_traversal_img_path(tmp_path: Path) -> None:
    """Untrusted img_path with ``..`` or absolute filesystem segments must
    not be allowed to point ``AssetSpec.source`` outside ``raw_dir``.

    Otherwise the writer would copy attacker-named files from the host into
    the sidecar's ``*.blocks.assets/`` directory (file-disclosure path).
    """
    # Place a "secret" file outside the raw bundle that should never be
    # selectable as an asset source.
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"private")
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "image", "img_path": "../secret.txt"},
            {"type": "image", "img_path": str(secret)},  # absolute path
        ],
    )
    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="x.pdf")
    by_ref = {a.ref: a for a in ir.assets}

    # Relative ``..`` escape is rejected outright.
    assert by_ref["../secret.txt"].source is None

    # Absolute filesystem path is reinterpreted as ``images/<basename>``
    # inside raw_dir. Since no such file exists, source must remain None
    # (and crucially must not point at the original secret file).
    abs_asset = by_ref[str(secret)]
    assert abs_asset.source is None


@pytest.mark.offline
@pytest.mark.parametrize(
    "img_path", ["..fig.png", "...fig.png", "..assets/fig.png", "images/..fig.png"]
)
def test_adapter_resolves_dot_prefixed_img_path_inside_raw_dir(
    tmp_path: Path, img_path: str
) -> None:
    """A name that merely starts with two dots is not a parent reference: the
    image inside ``raw_dir`` must be found, not dropped as unsafe."""
    raw = _write_bundle(tmp_path, [{"type": "image", "img_path": img_path}])
    image = raw / img_path
    image.parent.mkdir(parents=True, exist_ok=True)
    image.write_bytes(b"png")

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="x.pdf")

    assert ir.assets[0].source == image.resolve()


@pytest.mark.offline
@pytest.mark.parametrize("img_path", ["..", "../secret.png", "images/../../secret.png"])
def test_adapter_refuses_parent_component_img_path(
    tmp_path: Path, img_path: str
) -> None:
    (tmp_path / "secret.png").write_bytes(b"private")
    raw = _write_bundle(tmp_path, [{"type": "image", "img_path": img_path}])

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="x.pdf")

    assert ir.assets[0].source is None


@pytest.mark.offline
def test_adapter_absolute_url_img_path_resolves_to_images_basename(
    tmp_path: Path,
) -> None:
    """When MinerU emits an absolute URL in img_path, the downloader saves
    it as ``images/<basename>``; the adapter must look there too."""
    raw = _write_bundle(
        tmp_path,
        [
            {
                "type": "image",
                "img_path": "https://cdn.example.com/imgs/figure_42.png",
            },
        ],
    )
    (raw / "images").mkdir()
    (raw / "images" / "figure_42.png").write_bytes(b"\x89PNGfake")

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="u.pdf")
    asset = ir.assets[0]
    assert asset.ref == "https://cdn.example.com/imgs/figure_42.png"
    assert asset.suggested_name == "figure_42.png"
    assert asset.source is not None
    assert asset.source.read_bytes() == b"\x89PNGfake"


@pytest.mark.offline
def test_adapter_image_url_template_mode_maps_relative_to_images_basename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When MINERU_IMAGE_URL_TEMPLATE is set, MinerURawClient stores every
    image reference — including relative ones — at ``images/<basename>``.
    The adapter must mirror that lookup so the asset is wired up, otherwise
    the downloaded bytes are silently dropped from the sidecar."""
    monkeypatch.setenv(
        "MINERU_IMAGE_URL_TEMPLATE",
        "http://mineru.internal/assets/{name}",
    )
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "image", "img_path": "page/img.png"},
        ],
    )
    # Downloader's actual landing spot in template mode.
    (raw / "images").mkdir()
    (raw / "images" / "img.png").write_bytes(b"\x89PNGtemplate")
    # The "naive" location (raw_dir/page/img.png) does NOT exist; in
    # template mode the downloader does not write there.
    assert not (raw / "page" / "img.png").exists()

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="t.pdf")
    asset = ir.assets[0]
    assert asset.source is not None
    assert asset.source.read_bytes() == b"\x89PNGtemplate"


@pytest.mark.offline
def test_adapter_no_template_keeps_relative_path_lookup(
    tmp_path: Path,
) -> None:
    """Sanity: without MINERU_IMAGE_URL_TEMPLATE, a relative img_path still
    resolves under raw_dir at its original location (regression guard for
    the template-mode change above)."""
    raw = _write_bundle(
        tmp_path,
        [
            {"type": "image", "img_path": "page/img.png"},
        ],
    )
    (raw / "page").mkdir()
    (raw / "page" / "img.png").write_bytes(b"\x89PNGrel")

    ir = MinerUIRBuilder().normalize_from_workdir(raw, document_name="r.pdf")
    asset = ir.assets[0]
    assert asset.source is not None
    assert asset.source.read_bytes() == b"\x89PNGrel"
