"""Unit tests for the clean-room content_list V1 renderer.

Hand-authored ``docvortex.middle`` schema-2.0 fixtures (no upstream test data
is copied). Every case asserts the EXACT emitted item, so field presence AND
absence are both pinned. Behavior spec: docs/design/MinerUContentListV1.md.
"""

from __future__ import annotations

import logging

import pytest

from lightrag.parser.external.mineru.content_list_v1 import render_content_list_v1

pytestmark = pytest.mark.offline


# ---------------------------------------------------------------------------
# Fixture builders (schema 2.0 vocabulary)
# ---------------------------------------------------------------------------


def _envelope(pages: list[dict]) -> dict:
    return {"schema": "docvortex.middle", "schema_version": "2.0", "pages": pages}


def _page(page_idx: int, blocks: list[dict]) -> dict:
    return {"page_idx": page_idx, "blocks": blocks}


def _text(content: str, styles: list[str] | None = None) -> dict:
    span = {"type": "text", "content": content}
    if styles:
        span["styles"] = styles
    return span


def _body(btype: str, content, image_path: str | None = None) -> dict:
    child = {"type": btype, "content": content}
    if image_path is not None:
        child["image_path"] = image_path
    return child


def _annot(btype: str, content: list[dict], index: int | None = None) -> dict:
    child = {"type": btype, "content": content}
    if index is not None:
        child["index"] = index
    return child


def _render_block(block: dict, page_idx: int = 0) -> list[dict]:
    return render_content_list_v1(_envelope([_page(page_idx, [block])]))


# ---------------------------------------------------------------------------
# Envelope validation (fail closed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("middle", "match"),
    [
        pytest.param([], "JSON object", id="non_dict"),
        pytest.param(
            {"schema": "other", "schema_version": "2.0", "pages": []},
            "unsupported middle_json schema",
            id="wrong_schema",
        ),
        pytest.param(
            {"schema": "docvortex.middle", "schema_version": "1.0", "pages": []},
            "unsupported middle_json schema_version",
            id="wrong_version",
        ),
        pytest.param(
            {"schema": "docvortex.middle", "schema_version": "2.0"},
            "pages",
            id="missing_pages",
        ),
        pytest.param(
            {"schema": "docvortex.middle", "schema_version": "2.0", "pages": {}},
            "pages",
            id="pages_not_list",
        ),
        pytest.param(
            _envelope([{"page_idx": "0", "blocks": []}]),
            "malformed middle_json page",
            id="page_idx_not_int",
        ),
        pytest.param(
            _envelope([{"page_idx": 0, "blocks": {}}]),
            "malformed middle_json page",
            id="blocks_not_list",
        ),
    ],
)
def test_envelope_failures(middle, match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        render_content_list_v1(middle)


def test_empty_envelope_returns_empty_list() -> None:
    assert render_content_list_v1(_envelope([])) == []


# ---------------------------------------------------------------------------
# Malformed block structure: fail closed with RuntimeError (not KeyError /
# AttributeError / TypeError). page_idx=3 is non-default so the context
# passthrough is pinned, not a zero default.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocks", "match"),
    [
        pytest.param(
            ["not-a-block"],
            r"malformed middle_json block \(page_idx=3",
            id="non_dict_block_entry",
        ),
        pytest.param(
            [{"type": 123, "content": []}],
            r"malformed middle_json block \(page_idx=3",
            id="block_type_not_str",
        ),
        pytest.param(
            [{"type": "paragraph_title", "content": [_text("Section")]}],
            r"malformed 'paragraph_title' block \(page_idx=3\)",
            id="paragraph_title_missing_level",
        ),
        pytest.param(
            [{"type": "image", "content": ["not-a-child"]}],
            r"malformed 'image' block \(page_idx=3\)",
            id="visual_child_not_dict",
        ),
        pytest.param(
            [{"type": "ref_text", "content": [_text("Ref")], "bbox": {"x0": 0.1}}],
            r"malformed ref_text group \(page_idx=3\)",
            id="ref_text_bbox_not_list",
        ),
    ],
)
def test_malformed_block_raises_runtime_error(blocks: list, match: str) -> None:
    middle = _envelope([_page(3, blocks)])
    with pytest.raises(RuntimeError, match=match):
        render_content_list_v1(middle)


# ---------------------------------------------------------------------------
# bbox truncation / page_idx passthrough / ordering
# ---------------------------------------------------------------------------


def test_bbox_truncates_toward_zero_and_page_idx_zero() -> None:
    block = {
        "type": "text",
        "content": [_text("hello")],
        "bbox": [0.1239, 0.0001, 0.9999, 0.5],
    }
    # 0.1239 -> 123 (NOT 124); 0.9999 -> 999 (NOT 1000): truncation, not round.
    assert _render_block(block) == [
        {"type": "text", "text": "hello", "bbox": [123, 0, 999, 500], "page_idx": 0}
    ]


def test_pages_and_blocks_keep_order_and_page_idx() -> None:
    middle = _envelope(
        [
            _page(0, [{"type": "text", "content": [_text("p0")]}]),
            _page(2, [{"type": "text", "content": [_text("p2")]}]),
        ]
    )
    assert render_content_list_v1(middle) == [
        {"type": "text", "text": "p0", "page_idx": 0},
        {"type": "text", "text": "p2", "page_idx": 2},
    ]


# ---------------------------------------------------------------------------
# Per-block dispatch: exact emitted dicts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        pytest.param(
            {"type": "doc_title", "content": [_text("Document Title")]},
            {"type": "text", "text": "Document Title", "text_level": 1, "page_idx": 0},
            id="doc_title_level_1",
        ),
        pytest.param(
            {
                "type": "paragraph_title",
                "level": 4,
                "anchor": "sec-4",
                "content": [_text("Section")],
            },
            {
                "type": "text",
                "text": "Section",
                "text_level": 4,
                "anchor": "sec-4",
                "page_idx": 0,
            },
            id="paragraph_title_level_4_anchor",
        ),
    ],
)
def test_titles(block: dict, expected: dict) -> None:
    assert _render_block(block) == [expected]


def test_text_block_anchor_and_bbox_absent() -> None:
    block = {"type": "text", "content": [_text("Plain body")], "anchor": "p1"}
    assert _render_block(block) == [
        {"type": "text", "text": "Plain body", "anchor": "p1", "page_idx": 0}
    ]


def test_text_empty_anchor_omitted() -> None:
    block = {"type": "text", "content": [_text("body")], "anchor": ""}
    assert _render_block(block) == [{"type": "text", "text": "body", "page_idx": 0}]


@pytest.mark.parametrize("btype", ["header", "footer", "page_number", "aside_text"])
def test_aux_text_types(btype: str) -> None:
    block = {"type": btype, "content": [_text("aux text")]}
    assert _render_block(block) == [{"type": btype, "text": "aux text", "page_idx": 0}]


def test_page_footnote() -> None:
    block = {
        "type": "page_footnote",
        "content": [_text("footnote text")],
        "anchor": "fn1",
    }
    assert _render_block(block) == [
        {
            "type": "page_footnote",
            "text": "footnote text",
            "anchor": "fn1",
            "page_idx": 0,
        }
    ]


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        pytest.param(
            {"content": "  E=mc^2  ", "image_path": "images/eq1.png"},
            {
                "type": "equation",
                "img_path": "images/eq1.png",
                "text": "E=mc^2",
                "text_format": "latex",
                "page_idx": 0,
            },
            id="image_path_and_stripped_latex",
        ),
        pytest.param(
            {"content": "x^2", "image_url": "https://cdn/eq.png"},
            {
                "type": "equation",
                "img_path": "https://cdn/eq.png",
                "text": "x^2",
                "text_format": "latex",
                "page_idx": 0,
            },
            id="image_url_fallback",
        ),
        pytest.param(
            {"content": "a", "image_path": "images/p.png", "image_url": "https://u"},
            {
                "type": "equation",
                "img_path": "images/p.png",
                "text": "a",
                "text_format": "latex",
                "page_idx": 0,
            },
            id="image_path_wins_over_url",
        ),
        pytest.param(
            {"content": "y"},
            {
                "type": "equation",
                "img_path": "",
                "text": "y",
                "text_format": "latex",
                "page_idx": 0,
            },
            id="no_image_empty_path",
        ),
        pytest.param(
            {"content": "   ", "image_path": "images/e.png"},
            {"type": "equation", "img_path": "images/e.png", "page_idx": 0},
            id="empty_latex_no_text_keys",
        ),
        pytest.param(
            {"content": "z", "image_base64": "QUJD"},
            {
                "type": "equation",
                "img_path": "",
                "text": "z",
                "text_format": "latex",
                "page_idx": 0,
            },
            id="image_base64_ignored",
        ),
    ],
)
def test_equation(extra: dict, expected: dict) -> None:
    assert _render_block({"type": "equation", **extra}) == [expected]


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        pytest.param(
            {
                "type": "image",
                "sub_type": "photo",
                "content": [
                    _body("image_body", "OCR text", "images/img.png"),
                    _annot("image_caption", [_text("Cap")], index=1),
                    _annot("image_footnote", [_text("Note")], index=0),
                ],
            },
            {
                "type": "image",
                "img_path": "images/img.png",
                "image_caption": ["Cap"],
                "image_footnote": ["Note"],
                "content": "OCR text",
                "sub_type": "photo",
                "page_idx": 0,
            },
            id="image_with_content_and_sub_type",
        ),
        pytest.param(
            {"type": "image", "content": [_body("image_body", "", "images/b.png")]},
            {
                "type": "image",
                "img_path": "images/b.png",
                "image_caption": [],
                "image_footnote": [],
                "page_idx": 0,
            },
            id="image_empty_body_omits_content_and_sub_type",
        ),
    ],
)
def test_image(block: dict, expected: dict) -> None:
    assert _render_block(block) == [expected]


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        pytest.param(
            {
                "type": "table",
                "content": [
                    _body(
                        "table_body",
                        "<table><tr><td>7</td></tr></table>",
                        "images/tbl.png",
                    ),
                    _annot("table_caption", [_text("Table cap")]),
                ],
            },
            {
                "type": "table",
                "img_path": "images/tbl.png",
                "table_caption": ["Table cap"],
                "table_footnote": [],
                "table_body": "<table><tr><td>7</td></tr></table>",
                "page_idx": 0,
            },
            id="table_html_body",
        ),
        pytest.param(
            {"type": "table", "content": [_body("table_body", "", "images/t2.png")]},
            {
                "type": "table",
                "img_path": "images/t2.png",
                "table_caption": [],
                "table_footnote": [],
                "page_idx": 0,
            },
            id="table_empty_body_omits_table_body",
        ),
    ],
)
def test_table(block: dict, expected: dict) -> None:
    assert _render_block(block) == [expected]


def test_chart_content_always_present_even_empty() -> None:
    block = {
        "type": "chart",
        "sub_type": "bar",
        "content": [
            _body("chart_body", "", "images/chart.png"),
            _annot("chart_caption", [_text("Chart cap")]),
        ],
    }
    assert _render_block(block) == [
        {
            "type": "chart",
            "img_path": "images/chart.png",
            "content": "",
            "chart_caption": ["Chart cap"],
            "chart_footnote": [],
            "sub_type": "bar",
            "page_idx": 0,
        }
    ]


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        pytest.param(
            {
                "type": "code",
                "sub_type": "code",
                "guess_lang": "python",
                "content": [
                    _body("code_body", "print('hi')"),
                    _annot("code_caption", [_text("Code cap")]),
                ],
            },
            {
                "type": "code",
                "sub_type": "code",
                "code_body": "print('hi')",
                "code_caption": ["Code cap"],
                "code_footnote": [],
                "page_idx": 0,
            },
            id="code_raw_body_guess_lang_not_emitted",
        ),
        pytest.param(
            {
                "type": "code",
                "sub_type": "algorithm",
                "content": [_body("algorithm_body", [_text("step one")])],
            },
            {
                "type": "code",
                "sub_type": "algorithm",
                "code_body": "step one",
                "code_caption": [],
                "code_footnote": [],
                "page_idx": 0,
            },
            id="algorithm_rendered_body",
        ),
        pytest.param(
            {"type": "code", "content": [_body("code_body", "x=1")]},
            {
                "type": "code",
                "sub_type": "code",
                "code_body": "x=1",
                "code_caption": [],
                "code_footnote": [],
                "page_idx": 0,
            },
            id="code_default_sub_type",
        ),
    ],
)
def test_code(block: dict, expected: dict) -> None:
    assert _render_block(block) == [expected]


# ---------------------------------------------------------------------------
# list flattening / index indentation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sub_type", "expected_sub_type"), [(None, "text"), ("ordered", "ordered")]
)
def test_list_flatten_depth_first_no_bullets(sub_type, expected_sub_type: str) -> None:
    block = {
        "type": "list",
        "content": [
            {"type": "text", "content": [_text("- alpha")]},
            {
                "type": "list",
                "content": [
                    {"type": "text", "content": [_text("- beta")]},
                    {"type": "ref_text", "content": [_text("ref gamma")]},
                ],
            },
            {"type": "text", "content": []},  # empty leaf filtered out
            {"type": "text", "content": [_text("- delta")]},
        ],
    }
    if sub_type is not None:
        block["sub_type"] = sub_type
    assert _render_block(block) == [
        {
            "type": "list",
            "sub_type": expected_sub_type,
            "list_items": ["- alpha", "- beta", "ref gamma", "- delta"],
            "page_idx": 0,
        }
    ]


def test_index_depth_anchor_and_page_tail() -> None:
    block = {
        "type": "index",
        "content": [
            {"type": "text", "content": [_text("Intro\t1")], "anchor": "intro"},
            {
                "type": "index",
                "content": [
                    {"type": "text", "content": [_text("Sub A\t12")]},
                    {"type": "text", "content": [_text("Sub B")]},
                ],
            },
            {"type": "text", "content": [_text("")]},  # empty label skipped
            {"type": "text", "content": [_text("Appendix\tiv")]},  # roman tail
            {
                "type": "text",
                "content": [_text("Glossary\txyzword")],
            },  # not a page token
        ],
    }
    assert _render_block(block) == [
        {
            "type": "index",
            "list_items": [
                "- [Intro](#intro)",
                "    - Sub A",
                "    - Sub B",
                "- Appendix",
                "- Glossary xyzword",
            ],
            "page_idx": 0,
        }
    ]


# ---------------------------------------------------------------------------
# ref_text grouping
# ---------------------------------------------------------------------------


def test_ref_text_consecutive_grouping_and_envelope() -> None:
    # Exact binary fractions (k/8) so int(v*1000) is unambiguous; the envelope
    # is (min x0, min y0, max x1, max y1) over members, then truncated.
    blocks = [
        {
            "type": "ref_text",
            "content": [_text("Ref A")],
            "bbox": [0.125, 0.25, 0.5, 0.625],
        },
        {
            "type": "ref_text",
            "content": [_text("Ref B")],
            "bbox": [0.25, 0.125, 0.75, 0.5],
        },
        {"type": "text", "content": [_text("separator")]},
        {
            "type": "ref_text",
            "content": [_text("Ref C")],
            "bbox": [0.375, 0.125, 0.875, 0.25],
        },
    ]
    assert render_content_list_v1(_envelope([_page(0, blocks)])) == [
        {
            "type": "list",
            "sub_type": "ref_text",
            "list_items": ["Ref A", "Ref B"],
            "bbox": [125, 125, 750, 625],
            "page_idx": 0,
        },
        {"type": "text", "text": "separator", "page_idx": 0},
        {
            "type": "list",
            "sub_type": "ref_text",
            "list_items": ["Ref C"],
            "bbox": [375, 125, 875, 250],
            "page_idx": 0,
        },
    ]


def test_ref_text_no_bbox_omitted_and_empty_filtered() -> None:
    blocks = [
        {"type": "ref_text", "content": [_text("Ref A")]},
        {"type": "ref_text", "content": []},
    ]
    assert render_content_list_v1(_envelope([_page(0, blocks)])) == [
        {"type": "list", "sub_type": "ref_text", "list_items": ["Ref A"], "page_idx": 0}
    ]


# ---------------------------------------------------------------------------
# Caption / footnote ordering
# ---------------------------------------------------------------------------


def test_annotations_sorted_by_index_missing_last_empty_kept() -> None:
    block = {
        "type": "table",
        "content": [
            _body("table_body", "<table></table>", "images/t.png"),
            _annot("table_caption", [_text("second")], index=2),
            _annot("table_caption", [_text("first")], index=1),
            _annot("table_caption", [_text("noindex")]),  # missing index -> last
            _annot("table_caption", [], index=0),  # empty -> "" kept, sorts first
            _annot("table_caption", [_text("tieA")], index=3),
            _annot("table_caption", [_text("tieB")], index=3),  # source-order tie-break
            _annot("table_footnote", [_text("fn")], index=5),
        ],
    }
    assert _render_block(block) == [
        {
            "type": "table",
            "img_path": "images/t.png",
            "table_caption": ["", "first", "second", "tieA", "tieB", "noindex"],
            "table_footnote": ["fn"],
            "table_body": "<table></table>",
            "page_idx": 0,
        }
    ]


# ---------------------------------------------------------------------------
# Embedded HTML (<eq> rewriting, img src untouched)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            '<img src="images/f.png"/>A<eq>x&lt;y</eq>B',
            '<img src="images/f.png"/>A $x<y$ B',
            id="eq_entity_unescape_img_untouched",
        ),
        pytest.param(
            "A<EQ>p\nq</EQ>B",
            "A $p\nq$ B",
            id="eq_case_insensitive_dotall",
        ),
        pytest.param("  plain  ", "plain", id="outer_whitespace_stripped"),
    ],
)
def test_embedded_html(body: str, expected: str) -> None:
    block = {"type": "table", "content": [_body("table_body", body, "images/e.png")]}
    item = _render_block(block)[0]
    assert item["table_body"] == expected


# ---------------------------------------------------------------------------
# Inline span rendering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        pytest.param(_text("x", ["bold"]), "**x**", id="bold"),
        pytest.param(_text("x", ["italic"]), "*x*", id="italic"),
        pytest.param(_text("x", ["bold", "italic"]), "***x***", id="bold_italic"),
        pytest.param(_text("x", ["strikethrough"]), "~~x~~", id="strikethrough"),
        pytest.param(_text("x", ["underline"]), "<u>x</u>", id="underline"),
        pytest.param(_text("x", ["superscript"]), "<sup>x</sup>", id="superscript"),
        pytest.param(_text("x", ["subscript"]), "<sub>x</sub>", id="subscript"),
        pytest.param(_text("x", ["emphasis"]), "<em>x</em>", id="emphasis"),
        pytest.param(
            _text("x", ["bold", "underline"]),
            "<strong><u>x</u></strong>",
            id="bold_underline_html_order",
        ),
        pytest.param(
            _text("x", ["superscript", "bold"]),
            "<strong><sup>x</sup></strong>",
            id="sup_bold_html_order",
        ),
        pytest.param(
            _text("x", ["underline", "strikethrough"]),
            "<s><u>x</u></s>",
            id="underline_strike_html_order",
        ),
        pytest.param(
            _text("x", ["italic", "emphasis"]),
            "<em>x</em>",
            id="italic_emphasis_single_em",
        ),
        pytest.param(
            _text(" x ", ["bold"]), " **x** ", id="whitespace_outside_wrapper"
        ),
        pytest.param(_text("x"), "x", id="no_styles"),
        pytest.param(_text("a*b_c`d~e$f"), r"a\*b\_c\`d\~e\$f", id="specials_escaped"),
        pytest.param(
            {"type": "equation_inline", "content": "x^2"}, "$x^2$", id="equation_inline"
        ),
        pytest.param(
            {"type": "code_inline", "content": "a`b"},
            "``a`b``",
            id="code_single_backtick",
        ),
        pytest.param(
            {"type": "code_inline", "content": "`x`"},
            "`` `x` ``",
            id="code_starts_backtick_pad",
        ),
        pytest.param(
            {"type": "code_inline", "content": "a\nb"},
            "`a b`",
            id="code_newline_to_space",
        ),
        pytest.param(
            {"type": "code_inline", "content": " x "}, "`  x  `", id="code_space_pad"
        ),
        pytest.param(
            {"type": "code_inline", "content": "a``b"},
            "```a``b```",
            id="code_double_backtick_fence",
        ),
        pytest.param(
            {"type": "hyperlink", "url": "https://e.com", "content": [_text("link")]},
            "[link](https://e.com)",
            id="link",
        ),
        pytest.param(
            {"type": "hyperlink", "url": "", "content": [_text("plain")]},
            "plain",
            id="link_empty_url_plain_label",
        ),
        pytest.param(
            {"type": "hyperlink", "url": ".", "content": [_text("dot")]},
            "dot",
            id="link_dot_url_plain_label",
        ),
        pytest.param(
            {"type": "hyperlink", "url": "https://e.com", "content": []},
            "",
            id="link_empty_label",
        ),
        pytest.param(
            {
                "type": "hyperlink",
                "url": "https://e.com/a b(c)\\d",
                "content": [_text("L")],
            },
            "[L](https://e.com/a%20b%28c%29%5Cd)",
            id="link_url_escaping",
        ),
        pytest.param(
            {"type": "hyperlink", "url": "https://e.com", "content": [_text("a[b]c")]},
            r"[a\[b\]c](https://e.com)",
            id="link_label_bracket_escaping",
        ),
        pytest.param(
            {
                "type": "hyperlink",
                "url": "https://e.com",
                "content": [_text("bold", ["bold"])],
            },
            "[**bold**](https://e.com)",
            id="link_styled_label",
        ),
    ],
)
def test_inline_span_rendering(span: dict, expected: str) -> None:
    block = {"type": "text", "content": [span]}
    assert _render_block(block)[0]["text"] == expected


# ---------------------------------------------------------------------------
# Unknown block type: skip + warning
# ---------------------------------------------------------------------------


def test_unknown_block_skipped_with_warning(lightrag_caplog) -> None:
    middle = _envelope(
        [
            _page(
                0,
                [
                    {"type": "mystery", "index": 0},
                    {"type": "text", "content": [_text("kept")]},
                ],
            )
        ]
    )
    with lightrag_caplog.at_level(logging.WARNING, logger="lightrag"):
        out = render_content_list_v1(middle)
    assert out == [{"type": "text", "text": "kept", "page_idx": 0}]
    assert any(
        r.levelno == logging.WARNING and "mystery" in r.getMessage()
        for r in lightrag_caplog.records
    )
