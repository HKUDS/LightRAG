"""PaddleOCR-VL bundle → IRDoc.

The blocks are trimmed from real PaddleOCR-VL 1.6 output for pages of the
LightRAG paper (title page, the architecture figure with an equation, and
Table 1), so labels, box format and markdown title levels are the service's.
No test existed for this engine; the MinerU IR builder tests read MinerU's
``content_list.json`` shape, not PaddleOCR-VL's layout blocks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lightrag.parser.external._common import compute_size_and_hash
from lightrag.parser.external._manifest import Manifest, ManifestFile, write_manifest
from lightrag.parser.external.paddleocr_vl import PaddleOCRVLIRBuilder

pytestmark = pytest.mark.offline

IMAGE_KEY = "imgs/img_in_image_box_215_161_1006_312.jpg"
IMAGE_PATH = "images/p2/img_in_image_box_215_161_1006_312.jpg"
UNCAPTIONED_TABLE = "<table><tr><td>k</td><td>v</td></tr></table>"
TABLE_HTML = (
    '<table><tr><td></td><td colspan="2">Agriculture</td></tr>'
    "<tr><td>Comprehensiveness</td><td>32.4%</td><td>67.6%</td></tr></table>"
)


def _block(label, content, bbox):
    return {"block_label": label, "block_content": content, "block_bbox": bbox}


PAGES = [
    {
        "prunedResult": {
            "width": 1224,
            "height": 1584,
            "parsing_res_list": [
                _block(
                    "aside_text",
                    # A literal placeholder-shaped token in the source text:
                    # the builder must not allocate the same key (im1).
                    "arXiv:2410.05779v3 [cs.IR] {{IMG:im1}}",
                    [28, 432, 73, 1119],
                ),
                _block(
                    "doc_title",
                    "LIGHTRAG: SIMPLE AND FAST\nRETRIEVAL-AUGMENTED GENERATION",
                    [212, 159, 798, 233],
                ),
                _block("paragraph_title", "1 INTRODUCTION", [214, 920, 415, 943]),
                _block(
                    "text",
                    "RAG systems integrate external knowledge.",
                    [209, 971, 1013, 1215],
                ),
                _block("number", "1", [605, 1505, 617, 1523]),
            ],
        },
        "markdown": {
            "text": "# LIGHTRAG: SIMPLE AND FAST RETRIEVAL-AUGMENTED GENERATION\n\n"
            "## 1 INTRODUCTION\n\nRAG systems integrate external knowledge.",
            "images": {},
        },
    },
    {
        "prunedResult": {
            "width": 1224,
            "height": 1584,
            "parsing_res_list": [
                _block("image", "", [215, 161, 1006, 312]),
                _block(
                    "figure_title",
                    "Figure 1: Overall architecture of the proposed LightRAG framework.",
                    [300, 330, 920, 350],
                ),
                # A table with no caption of its own right after the figure
                # caption: "Figure 1" must stay with the picture.
                _block("table", UNCAPTIONED_TABLE, [214, 355, 1000, 390]),
                _block(
                    "paragraph_title",
                    "3.1 GRAPH-BASED TEXT INDEXING",
                    [214, 400, 600, 420],
                ),
                _block(
                    "display_formula",
                    "$$ \\hat{D}=(\\hat{V},\\hat{E}) $$",
                    [300, 500, 900, 540],
                ),
                _block("formula_number", "(2)", [950, 510, 990, 530]),
                _block(
                    "figure_title",
                    "Table 1: Win rates (%) of baselines.",
                    [214, 600, 1000, 620],
                ),
                _block("table", TABLE_HTML, [214, 630, 1000, 900]),
                _block(
                    "figure_title",
                    "A caption with nothing beside it.",
                    [214, 1000, 600, 1020],
                ),
                _block("paragraph_title", "UNLISTED TITLE", [214, 1100, 600, 1120]),
            ],
        },
        "markdown": {
            # Only the 3.1 title appears in the markdown; its depth is 3.
            "text": "### 3.1 GRAPH-BASED TEXT INDEXING",
            "images": {IMAGE_KEY: IMAGE_PATH},
        },
    },
]


def _write_bundle(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True)
    image = raw_dir / IMAGE_PATH
    image.parent.mkdir(parents=True)
    image.write_bytes(b"\xff\xd8\xffjpeg")
    main = raw_dir / "paper.json"
    main.write_text(json.dumps({"layoutParsingResults": PAGES}), encoding="utf-8")
    size, digest = compute_size_and_hash(main)
    write_manifest(
        raw_dir,
        Manifest(
            engine="paddleocr_vl",
            source_content_hash="sha256:0",
            source_size_bytes=0,
            source_filename_at_parse="paper.pdf",
            critical_file=ManifestFile(path="paper.json", size=size, sha256=digest),
            files=[],
            total_size_bytes=size,
        ),
    )


def test_real_page_shapes_become_heading_blocks(tmp_path):
    raw_dir = tmp_path / "paper.paddleocr_vl_raw"
    _write_bundle(raw_dir)

    ir = PaddleOCRVLIRBuilder().normalize_from_workdir(
        raw_dir, document_name="paper.pdf"
    )

    assert ir.document_format == "pdf"
    assert ir.doc_title == "LIGHTRAG: SIMPLE AND FAST RETRIEVAL-AUGMENTED GENERATION"
    assert ir.bbox_attributes == {"origin": "LEFTTOP", "max": 1000}
    by_heading = {b.heading: b for b in ir.blocks}
    assert [(b.heading, b.level, b.parent_headings) for b in ir.blocks] == [
        ("Preface/Uncategorized", 0, []),
        (ir.doc_title, 1, []),
        ("1 INTRODUCTION", 2, [ir.doc_title]),
        # Levels come from the markdown, across a page break.
        ("3.1 GRAPH-BASED TEXT INDEXING", 3, [ir.doc_title, "1 INTRODUCTION"]),
        # Not in the markdown: the paragraph_title default.
        ("UNLISTED TITLE", 2, [ir.doc_title]),
    ]

    # Page furniture is dropped; margin text is kept before the first title.
    preface = by_heading["Preface/Uncategorized"]
    assert preface.content_template == "arXiv:2410.05779v3 [cs.IR] {{IMG:im1}}"
    assert "1" not in by_heading["1 INTRODUCTION"].content_template.split("\n")

    # Boxes are scaled to 0-1000 per page and anchored on the 1-based page.
    intro = by_heading["1 INTRODUCTION"]
    # Positions: the title, its text (page 1), the picture and table (page 2).
    assert [p.anchor for p in intro.positions] == ["1", "1", "2", "2"]
    assert intro.positions[1].range == [171, 613, 828, 767]

    # The picture under the intro block (page 2, before the next title) has
    # its stored asset and the caption printed below it.
    (drawing,) = intro.drawings
    (uncaptioned,) = intro.tables
    assert uncaptioned.caption == ""
    assert drawing.placeholder_key != "im1"
    assert drawing.caption.startswith("Figure 1:")
    assert ir.assets[0].ref == IMAGE_PATH
    assert ir.assets[0].source == (raw_dir / IMAGE_PATH).resolve()
    assert f"{{{{IMG:{drawing.placeholder_key}}}}}" in intro.content_template

    # Formula number becomes the equation caption; table caption sits above
    # the table; a caption next to neither stays text.
    section = by_heading["3.1 GRAPH-BASED TEXT INDEXING"]
    (equation,) = section.equations
    assert equation.is_block and equation.caption == "(2)"
    assert equation.latex.startswith("$$")
    (table,) = section.tables
    assert table.caption == "Table 1: Win rates (%) of baselines."
    assert table.html == TABLE_HTML and table.num_cols == 3
    assert section.content_template.split("\n") == [
        "### 3.1 GRAPH-BASED TEXT INDEXING",
        f"{{{{EQ:{equation.placeholder_key}}}}}",
        f"{{{{TBL:{table.placeholder_key}}}}}",
        "A caption with nothing beside it.",
    ]
