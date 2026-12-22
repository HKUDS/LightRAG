"""Unit tests for native docx tracked-change / comment / empty-table handling.

Locks in the contract that:
- ``w:ins`` content survives (final revised text),
- ``w:del`` / ``w:moveFrom`` content is dropped,
- ``w:commentRangeStart`` / ``w:commentRangeEnd`` / ``w:commentReference`` /
  ``w:annotationRef`` markers are dropped,
- tables whose every cell is whitespace-only are omitted from the parser
  output (no ``<table>`` placeholder, so no IRTable downstream),
- an image inside ``mc:AlternateContent`` keeps its placeholder, and a
  wrapped text box or plain shape yields none.

These were previously emergent properties (skip lists in two places + a
run-level white-list); regressions now fail loudly.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree

from lightrag.parser.docx.parse_document import (
    DocxContentError,
    extract_docx_blocks,
    extract_paragraph_content,
)
from lightrag.parser.docx.smart_heading.features import StyleAttributes
from lightrag.parser.docx.table_extractor import (
    TableExtractor,
    extract_paragraph_content_table,
)
from tests.parser.docx._alternate_content import wrap_alternate

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
PARAGRAPH_NS = {
    "w": W_NS,
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
}


def _p(inner_xml: str):
    """Build a ``<w:p>`` lxml element from inner OOXML."""
    return etree.fromstring(f'<w:p xmlns:w="{W_NS}">{inner_xml}</w:p>'.encode("utf-8"))


@pytest.mark.offline
@pytest.mark.parametrize("in_table", [False, True])
def test_direct_list_level_with_style_inherited_numid(tmp_path, in_table) -> None:
    doc = Document()
    style = doc.styles.add_style("InheritedList", WD_STYLE_TYPE.PARAGRAPH)
    style.element.get_or_add_pPr().append(
        etree.fromstring(f'<w:numPr xmlns:w="{W_NS}"><w:numId w:val="42"/></w:numPr>')
    )
    doc.part.numbering_part.element.append(
        etree.fromstring(
            f'<w:abstractNum xmlns:w="{W_NS}" w:abstractNumId="42">'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/>'
            '<w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/>'
            '<w:pStyle w:val="InheritedList"/></w:lvl>'
            '<w:lvl w:ilvl="1"><w:start w:val="1"/>'
            '<w:numFmt w:val="lowerLetter"/><w:lvlText w:val="%2)"/>'
            "</w:lvl></w:abstractNum>"
        )
    )
    doc.part.numbering_part.element.append(
        etree.fromstring(
            f'<w:num xmlns:w="{W_NS}" w:numId="42">'
            '<w:abstractNumId w:val="42"/></w:num>'
        )
    )
    container = doc.add_table(rows=1, cols=1).cell(0, 0) if in_table else doc
    for text, level in [("nested", 1), ("next nested", 1), ("top", None)]:
        para = container.add_paragraph(text, style="InheritedList")
        if level is not None:
            para._p.get_or_add_pPr().append(
                etree.fromstring(
                    f'<w:numPr xmlns:w="{W_NS}"><w:ilvl w:val="{level}"/></w:numPr>'
                )
            )
    path = tmp_path / "inherited-list.docx"
    doc.save(path)

    content = "\n".join(block["content"] for block in extract_docx_blocks(str(path)))
    assert "a) nested" in content
    assert "b) next nested" in content
    assert "2. top" in content


@pytest.mark.offline
@pytest.mark.parametrize("in_table", [False, True])
def test_style_list_level_with_numid_from_base_style(tmp_path, in_table) -> None:
    # A child style writes only w:ilvl and inherits w:numId from its base style;
    # Word renders "1. a) b) 2." for this layout.
    doc = Document()
    base = doc.styles.add_style("ListBase", WD_STYLE_TYPE.PARAGRAPH)
    base.element.get_or_add_pPr().append(
        etree.fromstring(f'<w:numPr xmlns:w="{W_NS}"><w:numId w:val="43"/></w:numPr>')
    )
    child = doc.styles.add_style("ListChild", WD_STYLE_TYPE.PARAGRAPH)
    child.base_style = base
    child.element.get_or_add_pPr().append(
        etree.fromstring(f'<w:numPr xmlns:w="{W_NS}"><w:ilvl w:val="1"/></w:numPr>')
    )
    doc.part.numbering_part.element.append(
        etree.fromstring(
            f'<w:abstractNum xmlns:w="{W_NS}" w:abstractNumId="43">'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/>'
            '<w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl>'
            '<w:lvl w:ilvl="1"><w:start w:val="1"/>'
            '<w:numFmt w:val="lowerLetter"/><w:lvlText w:val="%2)"/>'
            "</w:lvl></w:abstractNum>"
        )
    )
    doc.part.numbering_part.element.append(
        etree.fromstring(
            f'<w:num xmlns:w="{W_NS}" w:numId="43">'
            '<w:abstractNumId w:val="43"/></w:num>'
        )
    )
    container = doc.add_table(rows=1, cols=1).cell(0, 0) if in_table else doc
    for text, style in [
        ("parent", "ListBase"),
        ("child", "ListChild"),
        ("next child", "ListChild"),
        ("next parent", "ListBase"),
    ]:
        container.add_paragraph(text, style=style)
    path = tmp_path / "style-level-list.docx"
    doc.save(path)

    content = "\n".join(block["content"] for block in extract_docx_blocks(str(path)))
    assert "1. parent" in content
    assert "a) child" in content
    assert "b) next child" in content
    assert "2. next parent" in content


# --- paragraph walker (parse_document.extract_paragraph_content) -----------


@pytest.mark.offline
def test_paragraph_keeps_w_ins_content() -> None:
    para = _p("<w:ins><w:r><w:t>kept</w:t></w:r></w:ins>")

    assert extract_paragraph_content(para, PARAGRAPH_NS) == "kept"


@pytest.mark.offline
def test_paragraph_drops_w_del_content() -> None:
    para = _p("<w:del><w:r><w:t>removed</w:t></w:r></w:del>")

    assert extract_paragraph_content(para, PARAGRAPH_NS) == ""


@pytest.mark.offline
def test_paragraph_drops_w_movefrom_content() -> None:
    para = _p("<w:moveFrom><w:r><w:t>moved away</w:t></w:r></w:moveFrom>")

    assert extract_paragraph_content(para, PARAGRAPH_NS) == ""


@pytest.mark.offline
def test_paragraph_drops_comment_markers_but_keeps_surrounding_text() -> None:
    para = _p(
        '<w:commentRangeStart w:id="0"/>'
        "<w:r><w:t>visible</w:t></w:r>"
        '<w:commentRangeEnd w:id="0"/>'
        "<w:r>"
        '  <w:rPr><w:rStyle w:val="CommentReference"/></w:rPr>'
        '  <w:commentReference w:id="0"/>'
        "</w:r>"
    )

    assert extract_paragraph_content(para, PARAGRAPH_NS) == "visible"


# Run elements the run walkers must read: a carriage return, an absolute
# position tab, a non-breaking hyphen and a symbol (w:sym, what Word's Insert
# Symbol writes) each stand for a character, and a phonetic guide (ruby, such
# as furigana) holds a word, read in place without the reading printed above
# it. Each one used to vanish and join the text around it ("line oneline two",
# "ReportPage 1", "COVID19", "50.2 m", "私はへ").
_CHARACTER_RUN_ELEMENTS = [
    pytest.param(
        "<w:t>line one</w:t><w:cr/><w:t>line two</w:t>", "line one\nline two", id="cr"
    ),
    pytest.param(
        '<w:t>Report</w:t><w:ptab w:relativeTo="margin" w:alignment="right"'
        ' w:leader="none"/><w:t>Page 1</w:t>',
        "Report\tPage 1",
        id="ptab",
    ),
    pytest.param(
        "<w:t>COVID</w:t><w:noBreakHyphen/><w:t>19</w:t>",
        "COVID-19",
        id="noBreakHyphen",
    ),
    # A Symbol-font w:sym carries the font's own code, F000 + its byte.
    pytest.param(
        '<w:t>5</w:t><w:sym w:font="Symbol" w:char="F0B1"/><w:t>0.2 </w:t>'
        '<w:sym w:font="Symbol" w:char="F06D"/><w:t>m</w:t>',
        "5±0.2 μm",
        id="sym-symbol-font",
    ),
    # The byte alone, without the F000 offset, names the same character; a
    # code with no Unicode reading (F060) is dropped.
    pytest.param(
        '<w:t>A</w:t><w:sym w:font="Symbol" w:char="00B1"/>'
        '<w:sym w:font="Symbol" w:char="F060"/><w:t>B</w:t>',
        "A±B",
        id="sym-symbol-font-unshifted",
    ),
    # Other symbol fonts have their own code pages; Wingdings F0FC and 00FC are
    # both its check mark, not U+00FC. Their characters stay out.
    pytest.param(
        '<w:t>done </w:t><w:sym w:font="Wingdings" w:char="F0FC"/>'
        '<w:sym w:font="Wingdings" w:char="00FC"/>',
        "done ",
        id="sym-other-font",
    ),
    pytest.param(
        "<w:t>私は</w:t><w:ruby><w:rubyPr/>"
        "<w:rt><w:r><w:t>とうきょう</w:t></w:r></w:rt>"
        "<w:rubyBase><w:r><w:t>東京</w:t></w:r></w:rubyBase>"
        "</w:ruby><w:t>へ</w:t>",
        "私は東京へ",
        id="ruby",
    ),
]


@pytest.mark.offline
@pytest.mark.parametrize(("run_xml", "expected"), _CHARACTER_RUN_ELEMENTS)
def test_paragraph_keeps_character_run_elements(run_xml: str, expected: str) -> None:
    para = _p(f"<w:r>{run_xml}</w:r>")

    assert extract_paragraph_content(para, PARAGRAPH_NS) == expected


# --- table-cell walker (table_extractor.extract_paragraph_content_table) ---


@pytest.mark.offline
def test_table_cell_keeps_w_ins_content() -> None:
    para = _p("<w:ins><w:r><w:t>kept</w:t></w:r></w:ins>")

    assert extract_paragraph_content_table(para, qn) == "kept"


@pytest.mark.offline
def test_table_cell_drops_w_del_content() -> None:
    para = _p("<w:del><w:r><w:t>removed</w:t></w:r></w:del>")

    assert extract_paragraph_content_table(para, qn) == ""


@pytest.mark.offline
@pytest.mark.parametrize(("run_xml", "expected"), _CHARACTER_RUN_ELEMENTS)
def test_table_cell_keeps_character_run_elements(run_xml: str, expected: str) -> None:
    para = _p(f"<w:r>{run_xml}</w:r>")

    assert extract_paragraph_content_table(para, qn) == expected


# --- complex fields, both walkers ---------------------------------------------
#
# A complex field is begin, code, separate, result, end, each piece in its own
# run, so _CHARACTER_RUN_ELEMENTS (one run per row) cannot hold these. A field
# nested in another field's code shows nothing of its own; only the outer
# result is shown. Both walkers share fields.hidden_content, so the table
# walker takes only the rows that reach its own branches (run, m:oMath,
# m:oMathPara); the matching rules are pinned through the paragraph walker.


def _field(code_runs: str, result_runs: str) -> str:
    return (
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f"{code_runs}"
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f"{result_runs}"
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )


_PAGE_FIELD = _field(
    "<w:r><w:instrText> PAGE </w:instrText></w:r>", "<w:r><w:t>1</w:t></w:r>"
)

_M_OPEN = (
    '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
)


# { IF { REF x } = "x" "one" "many" } whose REF result is the given XML.
def _if_over(nested_result: str) -> str:
    return _field(
        "<w:r><w:instrText> IF </w:instrText></w:r>"
        + _field("<w:r><w:instrText> REF x </w:instrText></w:r>", nested_result)
        + '<w:r><w:instrText> = "x" "one" "many" </w:instrText></w:r>',
        "<w:r><w:t>one</w:t></w:r>",
    )


_FIELD_WALKER_ROWS = [
    pytest.param(
        _field(
            "<w:r><w:instrText> IF </w:instrText></w:r>"
            + _PAGE_FIELD
            + '<w:r><w:instrText> = 1 "one" "many" </w:instrText></w:r>',
            "<w:r><w:t>one</w:t></w:r>",
        )
        + "<w:r><w:t> tail</w:t></w:r>",
        "one tail",
        id="field-nested-in-code",
    ),
    # The nested result may be an inline or a display equation.
    pytest.param(
        _if_over(_M_OPEN + "<m:r><m:t>x</m:t></m:r></m:oMath>"),
        "one",
        id="field-nested-equation-in-code",
    ),
    pytest.param(
        _if_over(
            '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
            + _M_OPEN
            + "<m:r><m:t>x</m:t></m:r></m:oMath></m:oMathPara>"
        ),
        "one",
        id="field-nested-display-equation-in-code",
    ),
    # Hidden text (w:vanish) is not shown either, also in an equation or as
    # a field's result; a w:vanish switched off is.
    pytest.param(
        "<w:r><w:t>Price: </w:t></w:r>"
        "<w:r><w:rPr><w:vanish/></w:rPr><w:t>120</w:t></w:r>"
        '<w:r><w:rPr><w:vanish w:val="false"/></w:rPr><w:t>90 USD</w:t></w:r>',
        "Price: 90 USD",
        id="hidden-text",
    ),
    pytest.param(
        _M_OPEN
        + "<m:r><m:t>x</m:t></m:r><m:r><w:rPr><w:vanish/></w:rPr><m:t>y</m:t></m:r>"
        "</m:oMath>"
        + _field(
            "<w:r><w:instrText> PAGE </w:instrText></w:r>",
            "<w:r><w:rPr><w:vanish/></w:rPr><w:t>7</w:t></w:r>",
        ),
        "<equation>x</equation>",
        id="hidden-text-in-equation-and-field-result",
    ),
]


def _ac_both_branches(run: str) -> str:
    return (
        '<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org/'
        'markup-compatibility/2006"><mc:Choice Requires="w14">'
        f"{run}</mc:Choice><mc:Fallback>{run}</mc:Fallback></mc:AlternateContent>"
    )


_FIELD_MATCHING_ROWS = [
    # A field nested in the result part is part of what Word shows.
    pytest.param(
        "<w:r><w:t>See </w:t></w:r>"
        + _field(
            '<w:r><w:instrText> HYPERLINK "#x" </w:instrText></w:r>',
            "<w:r><w:t>page </w:t></w:r>" + _PAGE_FIELD,
        ),
        "See page 1",
        id="field-nested-in-result",
    ),
    # The nested result may be a simple field.
    pytest.param(
        _field(
            "<w:r><w:instrText> IF </w:instrText></w:r>"
            '<w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>'
            '<w:r><w:instrText> = 1 "one" "many" </w:instrText></w:r>',
            "<w:r><w:t>one</w:t></w:r>",
        ),
        "one",
        id="simple-field-nested-in-code",
    ),
    # Text sharing a run with a delimiter keeps its own side of it.
    pytest.param(
        '<w:r><w:t>p. </w:t><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> PAGE </w:instrText></w:r>"
        '<w:r><w:fldChar w:fldCharType="separate"/><w:t>1</w:t>'
        '<w:fldChar w:fldCharType="end"/></w:r>',
        "p. 1",
        id="field-delimiters-share-runs",
    ),
    # A field left open keeps the text after it.
    pytest.param(
        "<w:r><w:t>keep </w:t></w:r>"
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> PAGE </w:instrText></w:r>"
        "<w:r><w:t>tail</w:t></w:r>",
        "keep tail",
        id="field-left-open",
    ),
    # A stray end inside a simple field closes nothing: the IF stays open.
    pytest.param(
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> IF </w:instrText></w:r>"
        + _PAGE_FIELD
        + '<w:fldSimple w:instr=" PAGE ">'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r><w:r><w:t>2</w:t></w:r>'
        "</w:fldSimple><w:r><w:t> tail</w:t></w:r>",
        "12 tail",
        id="field-delimiter-inside-simple-field",
    ),
    # Word's last-rendered page break marker is not shown text.
    pytest.param(
        _field(
            "<w:r><w:instrText> IF </w:instrText></w:r>"
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            "<w:r><w:instrText> PAGE </w:instrText></w:r>"
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            '<w:r><w:t>1</w:t><w:fldChar w:fldCharType="end"/>'
            "<w:lastRenderedPageBreak/></w:r>"
            '<w:r><w:instrText> = 1 "one" "many" </w:instrText></w:r>',
            "<w:r><w:t>one</w:t></w:r>",
        ),
        "one",
        id="field-nested-with-page-break-marker",
    ),
    # A run holding both the nested result and shown text is kept whole:
    # leaking "1" is accepted, dropping "one" is not.
    pytest.param(
        _field(
            "<w:r><w:instrText> IF </w:instrText></w:r>"
            '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            "<w:r><w:instrText> PAGE </w:instrText></w:r>"
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            '<w:r><w:t>1</w:t><w:fldChar w:fldCharType="end"/>'
            '<w:instrText> = 1 "one" "many" </w:instrText>'
            '<w:fldChar w:fldCharType="separate"/><w:t>one</w:t></w:r>',
            "",
        ),
        "1one",
        id="run-mixing-nested-result-and-shown-text",
    ),
    # A delimiter in a tracked deletion is not part of the final document: a
    # deleted end must not close the nested field before its result.
    pytest.param(
        _field(
            "<w:r><w:instrText> IF </w:instrText></w:r>"
            + _field(
                "<w:r><w:instrText> PAGE </w:instrText></w:r>",
                '<w:del w:id="1" w:author="a">'
                '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:del>'
                "<w:r><w:t>1</w:t></w:r>",
            )
            + '<w:r><w:instrText> = 1 "one" "many" </w:instrText></w:r>',
            "<w:r><w:t>one</w:t></w:r>",
        )
        + "<w:r><w:t> tail</w:t></w:r>",
        "one tail",
        id="deleted-delimiter-in-field-code",
    ),
    # Word wraps a run with w14 text effects in mc:AlternateContent, repeating
    # it in mc:Choice and mc:Fallback. Only one branch is read, so a delimiter
    # repeated there counts once: a plain field is not mistaken for a nested
    # one and keeps its result.
    pytest.param(
        "<w:r><w:t>p. </w:t></w:r>"
        + _ac_both_branches('<w:r><w:fldChar w:fldCharType="begin"/></w:r>')
        + "<w:r><w:instrText> PAGE </w:instrText></w:r>"
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        "<w:r><w:t>7</w:t></w:r>"
        + _ac_both_branches('<w:r><w:fldChar w:fldCharType="end"/></w:r>')
        + "<w:r><w:t> tail</w:t></w:r>",
        "p. 7 tail",
        id="field-delimiters-repeated-in-alternate-content",
    ),
]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("runs_xml", "expected"), _FIELD_WALKER_ROWS + _FIELD_MATCHING_ROWS
)
def test_paragraph_shows_only_field_results(runs_xml: str, expected: str) -> None:
    assert extract_paragraph_content(_p(runs_xml), PARAGRAPH_NS) == expected


@pytest.mark.offline
@pytest.mark.parametrize(("runs_xml", "expected"), _FIELD_WALKER_ROWS)
def test_table_cell_shows_only_field_results(runs_xml: str, expected: str) -> None:
    assert extract_paragraph_content_table(_p(runs_xml), qn) == expected


# --- mc:AlternateContent, both walkers ---------------------------------------
#
# Word wraps every shape, text box and group in mc:AlternateContent: mc:Choice
# holds the current w:drawing, mc:Fallback a legacy w:pict. The wrapper used to
# be skipped whole, so a picture used as a shape fill left no placeholder.

_AC_NS = (
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:v="urn:schemas-microsoft-com:vml"'
)
_AC_IMAGE_DRAWING = (
    '<w:drawing><wp:inline><wp:docPr id="7" name="Filled Shape"/>'
    '<a:blip r:embed="rId9"/></wp:inline></w:drawing>'
)
_AC_TEXT_BOX_DRAWING = (
    '<w:drawing><wp:anchor><wp:docPr id="8" name="Text Box 8"/>'
    "<w:txbxContent><w:p><w:r><w:t>boxed</w:t></w:r></w:p></w:txbxContent>"
    "</wp:anchor></w:drawing>"
)
_AC_IMAGE_PICT = (
    '<w:pict><v:shape id="s1" alt="legacy fig"><v:imagedata r:id="rId3"/>'
    "</v:shape></w:pict>"
)
_AC_TEXT_BOX_PICT = '<w:pict><v:shape id="s2" alt="legacy box"/></w:pict>'


def _alternate_content(choice: str | None, fallback: str) -> str:
    choice_xml = f'<mc:Choice Requires="wps">{choice}</mc:Choice>' if choice else ""
    return (
        f"<w:t>before</w:t><mc:AlternateContent {_AC_NS}>{choice_xml}"
        f"<mc:Fallback>{fallback}</mc:Fallback></mc:AlternateContent>"
    )


def _paragraph_walker(para) -> str:
    return extract_paragraph_content(para, PARAGRAPH_NS)


def _table_cell_walker(para) -> str:
    return extract_paragraph_content_table(para, qn)


_FILLED_SHAPE = 'before<drawing id="7" name="Filled Shape" />'


@pytest.mark.offline
@pytest.mark.parametrize(
    ("walker", "run_xml", "expected"),
    [
        # The Choice wins: reading the Fallback too, or instead, shows "s1".
        pytest.param(
            _paragraph_walker,
            _alternate_content(_AC_IMAGE_DRAWING, _AC_IMAGE_PICT),
            _FILLED_SHAPE,
            id="paragraph-choice-image",
        ),
        pytest.param(
            _table_cell_walker,
            _alternate_content(_AC_IMAGE_DRAWING, _AC_IMAGE_PICT),
            _FILLED_SHAPE,
            id="table-cell-choice-image",
        ),
        pytest.param(
            _paragraph_walker,
            _alternate_content(None, _AC_IMAGE_PICT),
            'before<drawing id="s1" name="legacy fig" />',
            id="fallback-only-image",
        ),
        # No image reference: no placeholder, and the shown branch is not
        # replaced by the other one's image.
        pytest.param(
            _paragraph_walker,
            _alternate_content(_AC_TEXT_BOX_DRAWING, _AC_IMAGE_PICT),
            "before",
            id="choice-text-box",
        ),
        pytest.param(
            _paragraph_walker,
            _alternate_content(None, _AC_TEXT_BOX_PICT),
            "before",
            id="fallback-only-text-box",
        ),
    ],
)
def test_alternate_content_yields_placeholders_for_images_only(
    walker, run_xml: str, expected: str
) -> None:
    assert walker(_p(f"<w:r>{run_xml}</w:r>")) == expected


def _run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


def _ac(*branches: str) -> str:
    return f"<mc:AlternateContent {_AC_NS}>{''.join(branches)}</mc:AlternateContent>"


def _choice(inner: str = "") -> str:
    return f'<mc:Choice Requires="wps">{inner}</mc:Choice>'


def _fallback(inner: str) -> str:
    return f"<mc:Fallback>{inner}</mc:Fallback>"


# Each walker carries its own wrapper check and comment guard, so those cases
# run on both; the branch rule itself lives in the shared helper.
_PARAGRAPH_AC_CASES = [
    # In place, in document order, and the Choice alone: "A5fiveB" reads both.
    (
        "choice-in-place",
        _run("A") + _ac(_choice(_run("5")), _fallback(_run("five"))) + _run("B"),
        "A5B",
    ),
    (
        "nested",
        _ac(
            _choice(_ac(_choice(_run("inner")), _fallback(_run("x")))),
            _fallback(_run("y")),
        ),
        "inner",
    ),
    # Only the markup-compatibility namespace is a wrapper.
    (
        "foreign-namespace",
        '<x:AlternateContent xmlns:x="http://example.com/x">'
        f"<x:Choice>{_run('a')}</x:Choice><x:Fallback>{_run('b')}</x:Fallback>"
        "</x:AlternateContent>",
        "ab",
    ),
    (
        "comment-child",
        _ac(
            "<!-- note -->",
            _choice("<!-- inner -->" + _run("5")),
            _fallback(_run("five")),
        ),
        "5",
    ),
    # A display equation wrapped inside its m:oMathPara is found as well.
    (
        "display-equation",
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/'
        '2006/math">'
        + _ac(
            _choice("<m:oMath><m:r><m:t>x=2</m:t></m:r></m:oMath>"),
            _fallback("<m:oMath><m:r><m:t>x=9</m:t></m:r></m:oMath>"),
        )
        + "<m:oMath><m:r><m:t>y=3</m:t></m:r></m:oMath></m:oMathPara>",
        "<equation>x=2</equation><equation>y=3</equation>",
    ),
]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("walker", "para_xml", "expected"),
    [
        pytest.param(walker, para_xml, expected, id=f"{case}-{walker.__name__}")
        for case, para_xml, expected in _PARAGRAPH_AC_CASES
        for walker in (_paragraph_walker, _table_cell_walker)
    ]
    + [
        # Choice-first is not "first branch with text": an empty Choice wins.
        pytest.param(
            _paragraph_walker,
            _ac(_choice(), _fallback(_run("five"))),
            "",
            id="empty-choice-wins",
        ),
    ],
)
def test_paragraph_level_alternate_content_reads_one_branch(
    walker, para_xml: str, expected: str
) -> None:
    assert walker(_p(para_xml)) == expected


@pytest.mark.offline
def test_table_cell_drops_comment_markers() -> None:
    para = _p(
        '<w:commentRangeStart w:id="0"/>'
        "<w:r><w:t>cell-text</w:t></w:r>"
        '<w:commentRangeEnd w:id="0"/>'
    )

    assert extract_paragraph_content_table(para, qn) == "cell-text"


def _pm(inner_xml: str):
    """Build a ``<w:p>`` element that also declares the ``m`` (math) namespace."""
    return etree.fromstring(
        f'<w:p xmlns:w="{W_NS}" xmlns:m="{PARAGRAPH_NS["m"]}">{inner_xml}</w:p>'.encode(
            "utf-8"
        )
    )


@pytest.mark.offline
def test_table_cell_converts_inline_equation() -> None:
    # Regression: the m:oMath branch used a bare ``from omml import`` (absolute)
    # that raised ModuleNotFoundError once a table cell actually contained an
    # equation. It must resolve the package-relative ``.omml`` module instead.
    para = _pm(
        "<w:r><w:t>before </w:t></w:r>"
        "<m:oMath><m:r><m:t>x+1</m:t></m:r></m:oMath>"
        "<w:r><w:t> after</w:t></w:r>"
    )

    assert (
        extract_paragraph_content_table(para, qn)
        == "before <equation>x+1</equation> after"
    )


@pytest.mark.offline
def test_table_cell_converts_block_equation() -> None:
    para = _pm(
        "<m:oMathPara><m:oMath><m:r><m:t>E=mc^2</m:t></m:r></m:oMath></m:oMathPara>"
    )

    assert extract_paragraph_content_table(para, qn) == "<equation>E=mc^2</equation>"


# --- end-to-end: empty tables vanish from blocks output --------------------


def _populate_cell(cell, text: str) -> None:
    cell.paragraphs[0].text = text


def _build_docx_with_three_tables() -> BytesIO:
    """One real table, one all-empty table, one whitespace-only table.

    Returns a BytesIO containing the rendered .docx so it can be fed to
    ``extract_docx_blocks`` via a tempfile-backed path or directly.
    """
    doc = Document()
    doc.add_paragraph("intro")

    real = doc.add_table(rows=1, cols=2)
    _populate_cell(real.rows[0].cells[0], "A")
    _populate_cell(real.rows[0].cells[1], "B")

    empty = doc.add_table(rows=2, cols=2)
    # leave every cell at python-docx default (empty paragraph)
    assert all(c.text == "" for row in empty.rows for c in row.cells)

    whitespace = doc.add_table(rows=1, cols=2)
    _populate_cell(whitespace.rows[0].cells[0], "   ")
    _populate_cell(whitespace.rows[0].cells[1], "\t")

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


@pytest.mark.offline
@pytest.mark.parametrize("continuation", [None, "continue"])
def test_empty_table_cell_ends_vertical_merge(continuation: str | None) -> None:
    document = Document()
    table = document.add_table(rows=3, cols=2)
    merged = table.cell(0, 0).merge(table.cell(1, 0))
    _populate_cell(merged, "Operations")
    _populate_cell(table.cell(0, 1), "Chair")
    _populate_cell(table.cell(1, 1), "Desk")
    _populate_cell(table.cell(2, 1), "Unassigned clipboard")

    restart, continued, independent = (row.tc_lst[0] for row in table._tbl.tr_lst)
    merge_marker = continued.tcPr.find(qn("w:vMerge"))
    if continuation is not None:
        merge_marker.set(qn("w:val"), continuation)
    para_ids = ("00000001", "00000002", "00000003")
    for cell, para_id in zip((restart, continued, independent), para_ids):
        cell.find(qn("w:p")).set(qn("w14:paraId"), para_id)

    source = BytesIO()
    document.save(source)
    source.seek(0)
    result = TableExtractor.extract_with_metadata(Document(source).tables[0])

    assert result["rows"] == [
        ["Operations", "Chair"],
        ["Operations", "Desk"],
        ["", "Unassigned clipboard"],
    ]
    assert [row[0] for row in result["para_ids"]] == [
        para_ids[0],
        para_ids[0],
        para_ids[2],
    ]
    assert [row[0] for row in result["para_ids_end"]] == list(para_ids)


def _filled_table(document, rows: int, cols: int):
    table = document.add_table(rows=rows, cols=cols)
    for row in range(rows):
        for column in range(cols):
            _populate_cell(table.cell(row, column), f"r{row}c{column}")
    return table


def _skip_grid_columns(row, *, before: int = 0, after: int = 0) -> None:
    """Drop cells from a row's ends and record them as gridBefore/gridAfter."""
    tr = row._tr
    for _ in range(before):
        tr.remove(tr.tc_lst[0])
    for _ in range(after):
        tr.remove(tr.tc_lst[-1])
    tr_pr = tr.get_or_add_trPr()
    for tag, count in (("w:gridBefore", before), ("w:gridAfter", after)):
        if count:
            node = OxmlElement(tag)
            node.set(qn("w:val"), str(count))
            tr_pr.append(node)


def _saved_table_metadata(document, **kwargs) -> dict:
    source = BytesIO()
    document.save(source)
    source.seek(0)
    return TableExtractor.extract_with_metadata(Document(source).tables[0], **kwargs)


@pytest.mark.offline
def test_grid_before_row_keeps_cells_in_their_columns() -> None:
    document = Document()
    table = _filled_table(document, 3, 3)
    _skip_grid_columns(table.rows[1], before=1)
    _skip_grid_columns(table.rows[2], after=2)
    skipped_row = table.rows[1]._tr
    for tc, para_id in zip(skipped_row.tc_lst, ("00000011", "00000012")):
        tc.find(qn("w:p")).set(qn("w14:paraId"), para_id)

    result = _saved_table_metadata(document)

    assert result["rows"] == [
        ["r0c0", "r0c1", "r0c2"],
        ["", "r1c1", "r1c2"],
        ["r2c0", "", ""],
    ]
    assert result["para_ids"][1] == [None, "00000011", "00000012"]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("grid", "widest_row"),
    [
        # Apache POI's createTable() writes no w:tblGrid at all.
        pytest.param("missing", "gridSpan", id="no-grid"),
        # pandoc before 2.14 writes <w:tblGrid/> when no column has a width.
        pytest.param("empty", "gridBefore", id="empty-grid"),
    ],
)
def test_table_without_grid_columns_is_as_wide_as_its_widest_row(
    grid: str, widest_row: str
) -> None:
    """A table without grid columns is as wide as its widest row; reading no
    columns from the missing grid dropped the whole table."""
    document = Document()
    table = _filled_table(document, 2, 3)
    if widest_row == "gridSpan":
        # Every row is two cells wide but three grid columns wide; the last
        # cell, in a content control, counts like a direct one.
        for row in range(2):
            table.cell(row, 0).merge(table.cell(row, 1)).text = f"r{row}c0-1"
        for tr in table._tbl.tr_lst:
            _wrap(tr.tc_lst[-1], "sdt")
        expected = [["r0c0-1", "", "r0c2"], ["r1c0-1", "", "r1c2"]]
    else:
        # The widest row starts late and sits in custom XML markup.
        _skip_grid_columns(table.rows[0], after=1)
        _skip_grid_columns(table.rows[1], before=1)
        _wrap(table.rows[1]._tr, "customXml")
        expected = [["r0c0", "r0c1", ""], ["", "r1c1", "r1c2"]]
    tbl_grid = table._tbl.find(qn("w:tblGrid"))
    if grid == "missing":
        table._tbl.remove(tbl_grid)
    else:
        for grid_col in list(tbl_grid):
            tbl_grid.remove(grid_col)

    assert _saved_table_metadata(document)["rows"] == expected


@pytest.mark.offline
def test_vertical_merge_below_grid_before_row() -> None:
    document = Document()
    table = _filled_table(document, 2, 3)
    table.cell(0, 2).merge(table.cell(1, 2)).text = "Total"
    _skip_grid_columns(table.rows[0], before=1)

    # The continuation in row 2 sits under grid column 2, which row 1
    # reaches only after its skipped first column.
    assert _saved_table_metadata(document)["rows"] == [
        ["", "r0c1", "Total"],
        ["r1c0", "r1c1", "Total"],
    ]


@pytest.mark.offline
def test_column_without_cell_ends_vertical_merge() -> None:
    document = Document()
    table = _filled_table(document, 3, 2)
    table.cell(0, 0).merge(table.cell(2, 0)).text = "Total"
    # Row 2 loses its continuation cell: grid column 0 has no cell there.
    _skip_grid_columns(table.rows[1], before=1)

    # Row 3's continuation has no merge directly above it to repeat.
    assert _saved_table_metadata(document)["rows"] == [
        ["Total", "r0c1"],
        ["", "r1c1"],
        ["", "r2c1"],
    ]


@pytest.mark.offline
@pytest.mark.parametrize("breaker", ["gridAfter", "normal cell"])
def test_orphaned_continuation_keeps_its_own_para_ids(breaker: str) -> None:
    document = Document()
    table = _filled_table(document, 3, 2)
    table.cell(0, 1).merge(table.cell(2, 1)).text = "Total"
    if breaker == "gridAfter":
        _skip_grid_columns(table.rows[1], after=1)
    else:
        tc_pr = table.rows[1]._tr.tc_lst[1].tcPr
        tc_pr.remove(tc_pr.find(qn("w:vMerge")))
    orphan = table.rows[2]._tr.tc_lst[1]
    paragraphs = orphan.findall(qn("w:p"))
    if len(paragraphs) == 1:
        orphan.append(OxmlElement("w:p"))
        paragraphs = orphan.findall(qn("w:p"))
    paragraphs[0].set(qn("w14:paraId"), "0000000A")
    paragraphs[-1].set(qn("w14:paraId"), "0000000B")

    result = _saved_table_metadata(document)

    # No merge reaches row 3: no text, but its paraIds still bound the range.
    assert [row[1] for row in result["rows"]] == ["Total", "", ""]
    assert result["para_ids"][2][1] == "0000000A"
    assert result["para_ids_end"][2][1] == "0000000B"


def _wrap(element, wrapper: str) -> None:
    """Move ``element`` into a content control or custom XML element."""
    parent = element.getparent()
    index = parent.index(element)
    if wrapper == "sdt":
        outer = OxmlElement("w:sdt")
        outer.append(OxmlElement("w:sdtPr"))
        inner = OxmlElement("w:sdtContent")
        outer.append(inner)
    else:
        outer = inner = OxmlElement("w:customXml")
        outer.set(qn("w:element"), "item")
    parent.remove(element)
    inner.append(element)
    parent.insert(index, outer)


@pytest.mark.offline
@pytest.mark.parametrize("wrapper", ["sdt", "customXml", "alternate"])
@pytest.mark.parametrize("merged_col", [0, 1])
def test_wrapped_continuation_cell_keeps_vertical_merge(
    wrapper: str, merged_col: int
) -> None:
    document = Document()
    table = _filled_table(document, 3, 2)
    table.cell(0, merged_col).merge(table.cell(2, merged_col)).text = "Total"
    row = table.rows[1]._tr
    if wrapper == "alternate":
        wrap_alternate(row.tc_lst[merged_col])
        wrap_alternate(row)
    else:
        _wrap(row.tc_lst[merged_col], wrapper)

    rows = _saved_table_metadata(document)["rows"]

    other = 1 - merged_col
    assert [row[merged_col] for row in rows] == ["Total"] * 3
    assert [row[other] for row in rows] == [f"r{i}c{other}" for i in range(3)]


@pytest.mark.offline
@pytest.mark.parametrize("wrapper", ["sdt", "customXml"])
def test_wrapped_row_counts_like_a_direct_row(wrapper: str) -> None:
    document = Document()
    table = _filled_table(document, 3, 2)
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    _wrap(table.rows[1]._tr, wrapper)

    result = _saved_table_metadata(document)

    assert result["rows"] == [
        ["r0c0", "r0c1"],
        ["r1c0", "r1c1"],
        ["r2c0", "r2c1"],
    ]
    # Skipping the wrapped row would give [0, 1].
    assert result["header_indices"] == [0, 1, 2]


def _wrap_in_placeholder(element) -> None:
    """Wrap ``element`` in a content control still showing its placeholder."""
    _wrap(element, "sdt")
    element.getparent().getparent().find(qn("w:sdtPr")).append(
        OxmlElement("w:showingPlcHdr")
    )


@pytest.mark.offline
def test_hidden_cells_keep_their_columns_without_text() -> None:
    document = Document()
    table = _filled_table(document, 2, 3)
    hidden = table.rows[0]._tr.tc_lst[1]
    _wrap_in_placeholder(hidden)
    wrap_alternate(hidden)
    table.rows[1]._tr.tc_lst[1].get_or_add_tcPr().append(OxmlElement("w:cellDel"))
    # A deletion in the old properties is not a deletion of the current cell.
    change = OxmlElement("w:tcPrChange")
    previous = OxmlElement("w:tcPr")
    previous.append(OxmlElement("w:cellDel"))
    change.append(previous)
    table.rows[1]._tr.tc_lst[2].get_or_add_tcPr().append(change)

    result = _saved_table_metadata(document, style_attributes=StyleAttributes())

    assert result["rows"] == [["r0c0", "", "r0c2"], ["r1c0", "", "r1c2"]]
    assert result["cell_features"][0][1] == ("", None, False)
    assert result["cell_features"][1][1] == ("", None, False)


@pytest.mark.offline
@pytest.mark.parametrize("hidden", ["placeholder", "deleted"])
def test_hidden_row_is_left_out(hidden: str) -> None:
    document = Document()
    table = _filled_table(document, 3, 2)
    for idx in (0, 2):
        table.rows[idx]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    if hidden == "placeholder":
        _wrap_in_placeholder(table.rows[1]._tr)
    else:
        table.rows[1]._tr.get_or_add_trPr().append(OxmlElement("w:del"))

    result = _saved_table_metadata(document)
    assert result["rows"] == [["r0c0", "r0c1"], ["r2c0", "r2c1"]]
    # The hidden row must not interrupt the run of repeating headers.
    assert result["header_indices"] == [0, 1]


@pytest.mark.offline
@pytest.mark.parametrize("with_numbering", [False, True])
def test_placeholder_cell_content_is_not_extracted(
    monkeypatch, with_numbering: bool
) -> None:
    """Nothing in a hidden cell is extracted: no image export, no list count."""
    import lightrag.parser.docx.table_extractor as table_extractor

    document = Document()
    table = _filled_table(document, 1, 2)
    hidden_tc = table.rows[0]._tr.tc_lst[1]
    hidden_tc.find(qn("w:p")).set(qn("w14:paraId"), "0000000C")
    _wrap_in_placeholder(hidden_tc)

    touched: list[str] = []
    real_extract = table_extractor.extract_paragraph_content_table

    def recording_extract(para_elem, *args, **kwargs):
        text = real_extract(para_elem, *args, **kwargs)
        touched.append(text)
        return text

    class RecordingResolver:
        def reset_tracking_state(self) -> None:
            pass

        def get_label(self, para_elem) -> str:
            touched.append("label:" + real_extract(para_elem, qn))
            return ""

    monkeypatch.setattr(
        table_extractor, "extract_paragraph_content_table", recording_extract
    )
    result = _saved_table_metadata(
        document, numbering_resolver=RecordingResolver() if with_numbering else None
    )

    assert result["rows"] == [["r0c0", ""]]
    assert result["para_ids"][0][1] == "0000000C"
    assert all("r0c1" not in entry for entry in touched)
    assert any("r0c0" in entry for entry in touched)


@pytest.mark.offline
@pytest.mark.parametrize("with_numbering", [False, True])
def test_nested_table_text_is_part_of_its_cell(with_numbering: bool) -> None:
    class NoLabelResolver:
        def reset_tracking_state(self) -> None:
            pass

        def get_label(self, para_elem) -> str:
            return ""

    document = Document()
    table = _filled_table(document, 1, 2)
    cell = table.cell(0, 1)
    cell.paragraphs[0].text = "Contacts"
    nested = _filled_table(cell, 3, 2)
    # A vertical merge in the nested table, and an empty row left out.
    nested.cell(0, 0).merge(nested.cell(1, 0)).text = "Office"
    _populate_cell(nested.cell(0, 1), "Phone")
    _populate_cell(nested.cell(1, 1), "Email")
    for column in range(2):
        _populate_cell(nested.cell(2, column), "")
    cell.add_paragraph("Updated 2024")

    result = _saved_table_metadata(
        document, numbering_resolver=NoLabelResolver() if with_numbering else None
    )

    assert result["rows"] == [
        ["r0c0", "Contacts\nOffice\tPhone\nOffice\tEmail\nUpdated 2024"]
    ]


@pytest.mark.offline
def test_nested_table_list_does_not_continue_into_its_cell(tmp_path) -> None:
    """Two numIds of one abstractNum: the cell's list goes 1. 2. 3. around a
    nested table numbered with the other numId, which must not take it over."""
    document = Document()
    numbering = document.part.numbering_part.element
    numbering.append(
        etree.fromstring(
            f'<w:abstractNum xmlns:w="{W_NS}" w:abstractNumId="44">'
            '<w:lvl w:ilvl="0"><w:start w:val="1"/>'
            '<w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/>'
            "</w:lvl></w:abstractNum>"
        )
    )
    for num_id in ("44", "45"):
        numbering.append(
            etree.fromstring(
                f'<w:num xmlns:w="{W_NS}" w:numId="{num_id}">'
                '<w:abstractNumId w:val="44"/></w:num>'
            )
        )

    def numbered(para, num_id: str) -> None:
        para._p.get_or_add_pPr().append(
            etree.fromstring(
                f'<w:numPr xmlns:w="{W_NS}"><w:ilvl w:val="0"/>'
                f'<w:numId w:val="{num_id}"/></w:numPr>'
            )
        )

    cell = document.add_table(rows=1, cols=1).cell(0, 0)
    cell.paragraphs[0].text = "one"
    numbered(cell.paragraphs[0], "44")
    numbered(cell.add_paragraph("two"), "44")
    inner = cell.add_table(rows=1, cols=1).cell(0, 0)
    inner.paragraphs[0].text = "inner"
    numbered(inner.paragraphs[0], "45")
    numbered(cell.add_paragraph("three"), "44")
    path = tmp_path / "nested-list.docx"
    document.save(path)

    content = "".join(block["content"] for block in extract_docx_blocks(str(path)))
    assert "1. one\\n2. two\\n1. inner\\n3. three" in content


# --- end-to-end: every heading becomes its own block ----------------------


def _add_heading(doc, text: str, level: int) -> None:
    """Append a heading paragraph with an explicit ``w:outlineLvl``.

    Setting outlineLvl directly on the paragraph (rather than relying on the
    template's built-in Heading styles) keeps ``get_heading_level`` detection
    deterministic. ``level`` is 1-based (1 = H1); outlineLvl val is 0-based.
    """
    para = doc.add_paragraph(text)
    pPr = para._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), str(level - 1))
    pPr.append(outline)


@pytest.mark.offline
def test_each_heading_becomes_its_own_block(tmp_path) -> None:
    """Headings with no body must each form a standalone block.

    Layout: H1 (no body) → H2 (no body) → H3 (with body) → H1 (no body, last).
    Previously the empty H1/H2 were folded into the next heading's block; now
    every recognized heading starts its own block. A heading with no following
    body yields a block whose ``content`` is just the heading text, while a
    heading with body merges that body into the same block. ``parent_headings``
    must track the outline hierarchy correctly.
    """
    doc = Document()
    _add_heading(doc, "Chapter One", level=1)
    _add_heading(doc, "Section 1.1", level=2)
    _add_heading(doc, "Subsection 1.1.1", level=3)
    doc.add_paragraph("Body text under subsection.")
    _add_heading(doc, "Appendix", level=1)

    buf = BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "headings.docx"
    docx_path.write_bytes(buf.getvalue())

    # The native parser splits at every heading level and never does
    # token-based splitting or small-block merging (that is the chunker's job).
    blocks = extract_docx_blocks(str(docx_path))

    # The content line carries a markdown ``#`` prefix matching the level,
    # while the ``heading`` field stays clean (no prefix).
    summary = [
        (b["heading"], b["content"], b["level"], b["parent_headings"]) for b in blocks
    ]
    assert summary == [
        ("Chapter One", "# Chapter One", 1, []),
        ("Section 1.1", "## Section 1.1", 2, ["Chapter One"]),
        (
            "Subsection 1.1.1",
            "### Subsection 1.1.1\nBody text under subsection.",
            3,
            ["Chapter One", "Section 1.1"],
        ),
        ("Appendix", "# Appendix", 1, []),
    ]


@pytest.mark.offline
def test_heading_markdown_prefix_capped_at_six(tmp_path) -> None:
    """Heading content lines get a markdown ``#`` prefix matching the level,
    capped at 6 ``#`` (a level-7 heading still renders ``######``)."""
    doc = Document()
    _add_heading(doc, "Top", level=1)
    doc.add_paragraph("body under top.")
    _add_heading(doc, "Deep Seven", level=7)
    doc.add_paragraph("body under deep.")

    buf = BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "deep.docx"
    docx_path.write_bytes(buf.getvalue())

    blocks = extract_docx_blocks(str(docx_path))

    summary = [(b["heading"], b["content"].split("\n")[0], b["level"]) for b in blocks]
    assert summary == [
        ("Top", "# Top", 1),
        # level 7 outline → clamped to six "#".
        ("Deep Seven", "###### Deep Seven", 7),
    ]


def _add_outline_para_with_softbreak(doc, head_text: str, body_text: str, level: int):
    """Append one ``<w:p>`` carrying an outline level whose runs are
    ``head_text`` + a soft line break (``<w:br/>``) + ``body_text``.

    Mirrors the real-world WPS/Word pattern where an author sets an outline
    level on a paragraph but types the body with Shift+Enter (a soft break)
    instead of a new paragraph, so heading + body live in a single paragraph.
    """
    para = doc.add_paragraph(head_text)
    pPr = para._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), str(level - 1))
    pPr.append(outline)
    para.add_run().add_break()  # default WD_BREAK.LINE → soft <w:br/> → '\n'
    para.add_run(body_text)
    return para


@pytest.mark.offline
def test_oversize_outline_heading_with_softbreak_splits(tmp_path) -> None:
    """An over-long heading paragraph that contains a soft break must split:
    the first line stays the heading, the remainder becomes body text. No
    DocxContentError, and the body content is preserved in full."""
    head = "A、处置程序"
    body = "施工现场一旦发生事故时应立即采取相应的应急处置措施并以最快速度报警。" * 8
    assert len(head) + 1 + len(body) > 200  # would trip validate_heading_length

    doc = Document()
    _add_outline_para_with_softbreak(doc, head, body, level=4)

    buf = BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "softbreak.docx"
    docx_path.write_bytes(buf.getvalue())

    blocks = extract_docx_blocks(str(docx_path))

    # The short first line becomes the heading; the long remainder is body.
    heading_block = next(b for b in blocks if b["heading"] == head)
    assert body in heading_block["content"]
    # Heading field carries only the first line, not the body.
    assert body not in heading_block["heading"]


@pytest.mark.offline
def test_oversize_outline_heading_no_softbreak_demoted_to_body(tmp_path) -> None:
    """A single-line over-long outline paragraph (no soft break) is demoted to
    body text rather than raising — content preserved, not treated as a heading."""
    long_text = "施工现场应急处置措施说明，" * 30  # well over 200 chars, no '\n'
    assert len(long_text) > 200

    doc = Document()
    _add_heading(doc, long_text, level=2)

    buf = BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "demote.docx"
    docx_path.write_bytes(buf.getvalue())

    blocks = extract_docx_blocks(str(docx_path))

    # The text survives as body content, and no block adopts it as a heading.
    assert any(long_text in b["content"] for b in blocks)
    assert all(b["heading"] != long_text for b in blocks)


@pytest.mark.offline
def test_short_outline_paragraph_still_heading(tmp_path) -> None:
    """A within-limit outline paragraph must still be recognized as a heading —
    the over-long handling never demotes short headings."""
    doc = Document()
    _add_heading(doc, "处置程序", level=3)
    doc.add_paragraph("body under heading.")

    buf = BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "short.docx"
    docx_path.write_bytes(buf.getvalue())

    blocks = extract_docx_blocks(str(docx_path))

    heading_block = next(b for b in blocks if b["heading"] == "处置程序")
    assert heading_block["level"] == 3
    assert heading_block["content"].startswith("### 处置程序")


@pytest.mark.offline
def test_existing_markdown_heading_keeps_content_but_metadata_is_clean(
    tmp_path,
) -> None:
    doc = Document()
    _add_heading(doc, "# Already MD", level=1)
    doc.add_paragraph("Body.")

    buf = BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "markdown-heading.docx"
    docx_path.write_bytes(buf.getvalue())

    parse_metadata: dict[str, str] = {}
    blocks = extract_docx_blocks(str(docx_path), parse_metadata=parse_metadata)

    assert parse_metadata["first_heading"] == "Already MD"
    assert blocks[0]["heading"] == "Already MD"
    assert blocks[0]["parent_headings"] == []
    assert blocks[0]["content"].splitlines()[0] == "# Already MD"


@pytest.mark.offline
def test_empty_tables_are_skipped(tmp_path) -> None:
    docx_bytes = _build_docx_with_three_tables()
    docx_path = tmp_path / "three_tables.docx"
    docx_path.write_bytes(docx_bytes.getvalue())

    blocks = extract_docx_blocks(str(docx_path))

    table_placeholders = sum(b["content"].count("<table>") for b in blocks)
    assert table_placeholders == 1, (
        "exactly one real table should survive; empty + whitespace tables "
        "must be dropped before the placeholder is emitted"
    )
    assert any('"A"' in b["content"] and '"B"' in b["content"] for b in blocks)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("value", "repeats"),
    [
        ("0", False),
        ("false", False),
        ("off", False),
        ("1", True),
    ],
)
def test_docx_table_header_respects_explicit_value(
    tmp_path: Path, value: str, repeats: bool
) -> None:
    doc = Document()
    table = doc.add_table(rows=3, cols=2)
    rows = [["Department", "Amount"], ["Operations", "100"], ["Inventory", "200"]]
    for row, values in zip(table.rows, rows):
        for cell, text in zip(row.cells, values):
            _populate_cell(cell, text)

    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    flag = OxmlElement("w:tblHeader")
    flag.set(qn("w:val"), value)
    table.rows[1]._tr.get_or_add_trPr().append(flag)
    path = tmp_path / "headers.docx"
    doc.save(path)

    (block,) = extract_docx_blocks(str(path))

    assert block["table_headers"] == [rows[:2] if repeats else rows[:1]]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("marked", "expected"),
    [
        ((0, 1), [0, 1]),
        ((0, 2), [0]),
        ((1,), []),
    ],
)
def test_docx_table_header_rows_start_at_the_first_row(
    marked: tuple[int, ...], expected: list[int]
) -> None:
    # Word repeats only the marked rows contiguous with the first row; a
    # marked row below an unmarked one is ignored (ISO/IEC 29500-1 tblHeader).
    document = Document()
    table = _filled_table(document, 3, 2)
    for idx in marked:
        table.rows[idx]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    assert _saved_table_metadata(document)["header_indices"] == expected


@pytest.mark.offline
def test_docx_table_without_leading_header_row_has_no_table_headers(
    tmp_path: Path,
) -> None:
    doc = Document()
    table = doc.add_table(rows=3, cols=2)
    rows = [["Department", "Amount"], ["Operations", "100"], ["Inventory", "200"]]
    for row, values in zip(table.rows, rows):
        for cell, text in zip(row.cells, values):
            _populate_cell(cell, text)
    table.rows[2]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    path = tmp_path / "late-header.docx"
    doc.save(path)

    (block,) = extract_docx_blocks(str(path))

    assert block.get("table_headers", [None]) == [None]


def _one_row_table_with_first_cell_span(span_val: str | None):
    """A 1x3 table (A, B, C) whose first cell carries ``w:gridSpan``.

    ``span_val=None`` emits the element without ``w:val``.
    """
    doc = Document()
    table = doc.add_table(rows=1, cols=3)
    for cell, text in zip(table.rows[0].cells, "ABC"):
        _populate_cell(cell, text)
    grid_span = OxmlElement("w:gridSpan")
    if span_val is not None:
        grid_span.set(qn("w:val"), span_val)
    table.rows[0].cells[0]._tc.get_or_add_tcPr().append(grid_span)
    return table


@pytest.mark.offline
@pytest.mark.parametrize("span_val", ["1", "0", None, "abc"])
def test_table_grid_span_below_one_or_malformed_is_one_column(span_val) -> None:
    """A ``w:gridSpan`` below 1, missing its value, or non-integer must not
    shift, overwrite, or drop cells, nor fail the document."""
    table = _one_row_table_with_first_cell_span(span_val)

    assert TableExtractor.extract(table) == [["A", "B", "C"]]


@pytest.mark.offline
def test_table_grid_span_valid_merge_still_advances() -> None:
    doc = Document()
    table = doc.add_table(rows=1, cols=3)
    merged = table.rows[0].cells[0].merge(table.rows[0].cells[1])
    _populate_cell(merged, "AB")
    _populate_cell(table.rows[0].cells[2], "C")

    assert TableExtractor.extract(table) == [["AB", "", "C"]]


@pytest.mark.offline
def test_table_grid_span_past_the_grid_keeps_first_cell() -> None:
    """An oversized span only pushes the remaining cells off the grid."""
    table = _one_row_table_with_first_cell_span("999999999")

    assert TableExtractor.extract(table) == [["A", "", ""]]


@pytest.mark.offline
@pytest.mark.parametrize(
    "before_val",
    [
        "0",
        "-2",
    ],
)
def test_table_grid_before_below_zero_or_malformed_skips_nothing(
    before_val,
) -> None:
    """``w:gridBefore`` shares the gridSpan parsing with a floor of 0."""
    document = Document()
    table = _filled_table(document, 1, 3)
    node = OxmlElement("w:gridBefore")
    if before_val is not None:
        node.set(qn("w:val"), before_val)
    table.rows[0]._tr.get_or_add_trPr().append(node)

    assert _saved_table_metadata(document)["rows"] == [["r0c0", "r0c1", "r0c2"]]


# --- invalid (non-ZIP) .docx files surface an accurate error ---------------


@pytest.mark.offline
@pytest.mark.parametrize(
    ("header", "format_hint"),
    [
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"junk", "Word 97-2003"),
        (b"{\\rtf1\\ansi}", "RTF"),
        (b"%PDF-1.7\n%binary", "PDF"),
        (b"<?xml version='1.0'?><html></html>", "HTML or XML"),
        (b"plain text masquerading as docx", "not a valid DOCX"),
    ],
)
def test_invalid_docx_raises_accurate_error(tmp_path, header, format_hint) -> None:
    """A file that exists but is not a ZIP/OOXML package must fail with an
    accurate message — never the misleading python-docx "Package not found".

    The native worker confirms the file exists before parsing, so the only way
    ``PackageNotFoundError`` can fire here is a corrupt file or a non-DOCX
    payload wearing a .docx extension. The error must name the real format and
    keep the file path.
    """
    docx_path = tmp_path / "masquerade.docx"
    docx_path.write_bytes(header)

    with pytest.raises(DocxContentError) as excinfo:
        extract_docx_blocks(str(docx_path))

    message = str(excinfo.value)
    assert "Package not found" not in message
    assert "valid DOCX" in message
    assert str(docx_path) in message
    assert format_hint in message


@pytest.mark.offline
def test_empty_docx_file_reports_truncation(tmp_path) -> None:
    """A 0-byte .docx must be diagnosed as empty/truncated, not 'not found'."""
    docx_path = tmp_path / "empty.docx"
    docx_path.write_bytes(b"")

    with pytest.raises(DocxContentError) as excinfo:
        extract_docx_blocks(str(docx_path))

    message = str(excinfo.value)
    assert "Package not found" not in message
    assert "empty" in message
    assert str(docx_path) in message


@pytest.mark.offline
def test_smart_heading_view_swaps_shadow_labels_and_restore_puts_them_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The smart pass reads shadow labels; its texts get Word's label back.

    Only a text that still opens with the shadow label is rewritten: one that
    lost it keeps the shadow rendering instead of a guessed label.
    """
    from types import SimpleNamespace

    from lightrag.parser.docx.parse_document import (
        ParagraphRecord,
        _restore_display_labels,
        _smart_heading_view,
    )
    from lightrag.parser.docx.smart_heading import nlp
    from lightrag.parser.docx.smart_heading.heading_flow import HeadingDecision

    # The numbering veto consults spaCy twice; neither answer vetoes here.
    monkeypatch.setattr(nlp, "leading_entity_label", lambda _text: None)
    monkeypatch.setattr(nlp, "token_following_leading_number", lambda _text: None)

    def numbered(label: str, shadow: str | None, title: str) -> ParagraphRecord:
        return ParagraphRecord(
            kind="para",
            text=f"{label} {title}",
            full_text_raw=f"{label} {title}\nraw tail",
            label=label,
            shadow_label=shadow,
        )

    records = [
        numbered("일.", "1.", "추진 배경"),
        numbered("1.이", "1.2", "세부 현황"),
        numbered("가.", None, "개요"),
        numbered("삼.", "3.", "목차 항목"),
        numbered("사.", "4.", "변형"),
        # lvlText=" %1.": the read pass strips the text, not the label.
        ParagraphRecord(kind="para", text="오. 공백", label=" 오.", shadow_label=" 5."),
        # A shadow label that reads as no numbering in decimal either: the
        # record keeps Word's label, so a title block or a merge that copies
        # its text has nothing to restore.
        numbered("제일차", "제1차", "Annual Report"),
        # lvlText="제%1장" reads as a chapter label once shadowed.
        numbered("제이장", "제2장", "총칙"),
        # lvlText="%1年度": a number the smart pass vetoes as a date phrase
        # is no numbered line either.
        ParagraphRecord(kind="para", text="일年度 보고", label="일", shadow_label="1"),
    ]
    # A Hangul letter shadow reads as a letter, never as Roman "i".
    letter = ParagraphRecord(
        kind="para",
        text="자. 세부 현황",
        label="자.",
        shadow_label="i.",
        numbering_format="ganada",
        letter_shadow_source=("10", 1),
    )
    records.append(letter)
    view = _smart_heading_view(records)

    assert [rec.text for rec in view] == [
        "1. 추진 배경",
        "1.2 세부 현황",
        "가. 개요",
        "3. 목차 항목",
        "4. 변형",
        "5. 공백",
        "제일차 Annual Report",
        "제2장 총칙",
        "일年度 보고",
        "i. 세부 현황",
    ]
    assert view[-1].numbering_format == "lowerLetter"
    assert all(rec.numbering_format is None for rec in view[:-1])
    assert letter.numbering_format == "ganada"
    assert view[0].full_text_raw == "1. 추진 배경\nraw tail"
    assert view[2] is records[2]
    assert view[6] is records[6]
    assert view[8] is records[8]
    assert records[0].text == "일. 추진 배경"  # the originals are untouched

    result = SimpleNamespace(
        decisions={
            # A merge appended an unnumbered continuation line.
            0: HeadingDecision(record_index=0, text=view[0].text + "\n계속"),
            1: HeadingDecision(record_index=1, text=view[1].text),
            2: HeadingDecision(record_index=2, text=view[2].text),
            # No longer opens with the shadow label: left as it is.
            4: HeadingDecision(record_index=4, text="변형된 제목"),
            5: HeadingDecision(record_index=5, text=view[5].text),
            # Not shadowed, so a text that happens to open with the shadow
            # label is not rewritten.
            6: HeadingDecision(record_index=6, text="제1차 Annual Report"),
            7: HeadingDecision(record_index=7, text=view[7].text),
        },
        toc_kept_text={3: "3. 목차 항목"},
    )
    _restore_display_labels(records, result)

    assert {i: d.text for i, d in result.decisions.items()} == {
        0: "일. 추진 배경\n계속",
        1: "1.이 세부 현황",
        2: "가. 개요",
        4: "변형된 제목",
        5: "오. 공백",
        6: "제1차 Annual Report",
        7: "제이장 총칙",
    }
    assert result.toc_kept_text == {3: "삼. 목차 항목"}


@pytest.mark.offline
@pytest.mark.parametrize(
    ("beside", "expected"),
    [
        # A Latin letter label is a second EnAlpha source; a decimal shadow
        # in the same document is still taken.
        pytest.param(
            [
                ("a. 상위 항목", "", None, "lowerLetter", None),
                ("일. 추진 배경", "일.", "1.", None, None),
            ],
            ["a. 상위 항목", "1. 추진 배경", "자. 세부 현황"],
            id="latin-series",
        ),
        pytest.param(
            [("가. 상위", "가.", "a.", "ganada", ("10", 0))],
            ["가. 상위", "자. 세부 현황"],
            id="two-list-levels",
        ),
        pytest.param(
            [("차. 세부", "차.", "j.", "ganada", ("10", 1))],
            ["j. 세부", "i. 세부 현황"],
            id="one-list-level",
        ),
        # 가) is a series of its own, beside the dotted one.
        pytest.param(
            [("가) 세부", "가)", "a)", "ganada", ("10", 2))],
            ["a) 세부", "i. 세부 현황"],
            id="paren-series",
        ),
        # A Latin a) blocks the single-paren letters only.
        pytest.param(
            [
                ("a) 기타", "", None, "lowerLetter", None),
                ("나) 세부", "나)", "b)", "ganada", ("10", 2)),
            ],
            ["a) 기타", "나) 세부", "i. 세부 현황"],
            id="latin-paren-series",
        ),
    ],
)
def test_smart_heading_view_takes_letter_shadows_from_one_source(
    beside, expected, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A letter shadow reads as a. / a) / (a), one series per form: the view
    takes a series' shadows only when they all come from one list level and
    no other label reads in that series; otherwise its Hangul labels stay as
    they are."""
    from lightrag.parser.docx.parse_document import (
        ParagraphRecord,
        _smart_heading_view,
    )
    from lightrag.parser.docx.smart_heading import nlp

    monkeypatch.setattr(nlp, "leading_entity_label", lambda _text: None)
    monkeypatch.setattr(nlp, "token_following_leading_number", lambda _text: None)

    records = [
        ParagraphRecord(
            kind="para",
            text=text,
            label=label,
            shadow_label=shadow,
            numbering_format=fmt,
            letter_shadow_source=source,
        )
        for text, label, shadow, fmt, source in [
            *beside,
            ("자. 세부 현황", "자.", "i.", "ganada", ("10", 1)),
        ]
    ]
    assert [rec.text for rec in _smart_heading_view(records)] == expected


# Lists L (paragraphs 0-4) and M (5-6): 1 -> 0, 3 -> 2, 4 -> 2, 6 -> 5.
_LIST_LEVELS = [
    ("L", 0),
    ("L", 1),
    ("L", 0),
    ("L", 1),
    ("L", 1),
    ("M", 0),
    ("M", 2),
    None,
    ("M", 1),  # no sibling: 6 is deeper
    ("M", 2),
    ("N", 0),
    ("N", 1),
    ("N", 2),
    ("N", 1),
]
# Plain: the parents of 1 and 3 right, roots 0 and 2 level, 3 and 4 not.
_PLAIN = {0: 1, 1: 2, 2: 1, 3: 2, 4: 3, 5: 1, 6: 1}


@pytest.mark.offline
@pytest.mark.parametrize(
    ("compound", "plain", "wins"),
    [
        # 8 shares a level with 6 only in the plain run, which is no
        # relation: 8 has no earlier sibling in list M.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 8: 3},
            {**_PLAIN, 8: 1},
            True,
            id="more-right",
        ),
        pytest.param(_PLAIN, _PLAIN, False, id="tie"),
        # Right on 3, 4 and 6, but 1 loses the parent the plain run gave it.
        pytest.param(
            {0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2},
            _PLAIN,
            False,
            id="breaks-a-right-parent",
        ),
        # Every list parent right, but the unnumbered heading 7 is lost.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2},
            {**_PLAIN, 7: 1},
            False,
            id="drops-a-heading",
        ),
        # More parents right, but the list's roots 0 and 2 lose the equal
        # level the plain run gave them.
        pytest.param(
            {0: 2, 1: 3, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2},
            _PLAIN,
            False,
            id="breaks-a-right-sibling",
        ),
        # As more-right, but heading 7, in no list, moves under 6.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 7: 3, 8: 3},
            {**_PLAIN, 7: 1, 8: 1},
            False,
            id="moves-a-heading-outside-lists",
        ),
        # As more-right, but the root 5 of list M, which the plain run put
        # under 2 of list L, loses that parent.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 8: 3},
            {**_PLAIN, 5: 2, 8: 1},
            False,
            id="moves-a-list-root",
        ),
        # The root 2 of list L, which the plain run wrongly nests under 1
        # of its own list, may move: its sibling 0 judges it.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 8: 3},
            {**_PLAIN, 2: 3, 8: 1},
            True,
            id="moves-a-root-out-of-its-own-list",
        ),
        # 6's list parent 5 is body text, so no list relation judges 6;
        # it loses the parent 4 the plain run gave it.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 6: 1, 8: 1},
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 3, 6: 4, 8: 1},
            False,
            id="moves-a-child-of-a-body-item",
        ),
        # 9's list parent 8 is body text; the plain run put 9 under 5, its
        # ancestor in list M, which is right and must be kept.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 9: 1},
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 3, 5: 1, 6: 2, 9: 2},
            False,
            id="moves-a-heading-off-its-list-ancestor",
        ),
        # 9's list parent 8 is body text in the plain run; the compound run
        # reads 8 as a heading and nests 9 under it, as list M says.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 8: 2, 9: 3},
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 3, 5: 1, 6: 2, 9: 2},
            True,
            id="nests-a-heading-under-its-new-list-parent",
        ),
        # Siblings 11 and 13 of list N share a level but not a parent: 13
        # lands under 12, the child of 11.
        pytest.param(
            {10: 1, 11: 2, 12: 1, 13: 2},
            {10: 2, 11: 2, 12: 2, 13: 2},
            False,
            id="splits-siblings-across-parents",
        ),
        # As more-right, but 12 loses 10, its list ancestor above its list
        # parent 11, which no run makes its parent.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2, 8: 3, 10: 1, 11: 3, 12: 1},
            {**_PLAIN, 8: 1, 10: 1, 11: 3, 12: 2},
            False,
            id="drops-a-list-ancestor",
        ),
        # Adds headings 3 and 4: one sibling kept, two parents broken.
        pytest.param(
            {0: 1, 1: 2, 2: 1, 3: 1, 4: 1, 5: 1},
            {0: 1, 1: 2, 2: 1, 5: 1},
            False,
            id="adds-wrong-relations",
        ),
        pytest.param(None, _PLAIN, False, id="no-compound-result"),
    ],
)
def test_compound_reading_wins_only_by_the_documents_lists(
    compound, plain, wins
) -> None:
    """The compound reading is kept only when, judged by each heading's
    parent, ancestors and sibling in its own list, it scores strictly higher and
    breaks nothing the plain reading got right, and it keeps every
    heading, each its list names no heading parent for under the plain
    reading's parent unless that parent is in its own list but no ancestor
    in it."""
    from types import SimpleNamespace

    from lightrag.parser.docx.parse_document import (
        ParagraphRecord,
        _compound_reading_wins,
    )
    from lightrag.parser.docx.smart_heading.heading_flow import HeadingDecision

    def result(levels):
        if levels is None:
            return None
        return SimpleNamespace(
            decisions={
                i: HeadingDecision(record_index=i, text="", is_heading=True, level=lv)
                for i, lv in levels.items()
            }
        )

    records = [
        ParagraphRecord(kind="para", text=f"p{i}", list_level=level)
        for i, level in enumerate(_LIST_LEVELS)
    ]
    assert _compound_reading_wins(records, result(compound), result(plain)) is wins


@pytest.mark.offline
@pytest.mark.parametrize("outcome", ["compound", "plain", "too-short"])
def test_run_smart_heading_runs_both_readings_with_one_judge(
    outcome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document with compound shadows is read both ways, plain first; a
    prompt both runs send reaches the LLM once, and only the kept run's
    result, records and warnings come back. A document the plain reading
    finds too short, or one without compound shadows, runs once."""
    from types import SimpleNamespace

    from lightrag.parser.docx import parse_document as pd
    from lightrag.parser.docx.smart_heading import heading_flow, nlp

    # The numbering veto consults spaCy twice; neither answer vetoes here.
    monkeypatch.setattr(nlp, "leading_entity_label", lambda _text: None)
    monkeypatch.setattr(nlp, "token_following_leading_number", lambda _text: None)
    compound_wins = outcome == "compound"
    monkeypatch.setattr(pd, "_compound_reading_wins", lambda *_: compound_wins)
    runs: list[str] = []

    def fake_run(view, *, llm_judge, warnings):
        reading = "compound" if view[-1].text.startswith("1.1") else "plain"
        runs.append(reading)
        warnings[reading] = 1
        if outcome == "too-short":
            return None
        llm_judge("title window", system_prompt="judge")
        llm_judge(view[-1].text, system_prompt="judge")
        return SimpleNamespace(reading=reading)

    monkeypatch.setattr(heading_flow, "run_smart_heading", fake_run)
    prompts: list[str] = []

    def llm(prompt, *, system_prompt=None):
        prompts.append(prompt)
        return "{}"

    records = [
        pd.ParagraphRecord(
            kind="para", text="1. 배경", label="1.", list_level=("7", 0)
        ),
        pd.ParagraphRecord(
            kind="para",
            text="1.가 현황",
            label="1.가",
            shadow_label="1.1",
            list_level=("7", 1),
            compound_shadow=True,
        ),
    ]
    warnings: dict = {}
    result, read = pd._run_smart_heading(records, llm, warnings)

    assert read[1].shadow_label == ("1.1" if compound_wins else None)
    assert read[0] is records[0]
    if outcome == "too-short":
        assert (runs, prompts, result, warnings) == (["plain"], [], None, {"plain": 1})
        return
    kept = "compound" if compound_wins else "plain"
    assert runs == ["plain", "compound"]
    assert sorted(prompts) == ["1.1 현황", "1.가 현황", "title window"]
    assert result.reading == kept
    assert warnings == {kept: 1}

    runs.clear()
    plain_only = [records[0]]
    pd._run_smart_heading(plain_only, llm, {})
    assert runs == ["plain"]
