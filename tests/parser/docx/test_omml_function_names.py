"""Preserve function names spread across multiple OMML text runs."""

from __future__ import annotations

from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import pytest
from docx import Document
from docx.oxml import parse_xml

from lightrag.parser.docx.omml import convert_omml_to_latex
from lightrag.parser.docx.parse_document import extract_docx_blocks

pytestmark = pytest.mark.offline

MATH_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def _function_xml(parts: tuple[str, ...], *, scripted: bool = False) -> str:
    runs = "".join(f"<m:r><m:t>{escape(part)}</m:t></m:r>" for part in parts)
    if scripted:
        runs = (
            f"<m:sSubSup><m:e>{runs}</m:e>"
            "<m:sub><m:r><m:t>1</m:t></m:r></m:sub>"
            "<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSubSup>"
        )
    return (
        f"<m:oMath {MATH_NS}><m:func><m:fName>{runs}</m:fName>"
        "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:func></m:oMath>"
    )


@pytest.mark.parametrize(
    ("parts", "scripted", "expected"),
    [
        (("c", "os"), False, r"\cos_{}^{}{x}"),
        (("l", "im"), False, r"\lim\limits_{}^{}{x}"),
        (("foo", "bar"), False, r"{foobar}^{}_{}{x}"),
        (("cos",), False, r"\cos_{}^{}{x}"),
        (("c", "os"), True, r"\cos_{1}^{2}{x}"),
        # A whitespace-only run parses to " "; it must not keep the name out
        # of FUNCTION_MAP or the limit forms.
        (("cos", " "), False, r"\cos_{}^{}{x}"),
        ((" ", "lim"), False, r"\lim\limits_{}^{}{x}"),
    ],
)
def test_function_name_keeps_all_runs(parts, scripted, expected):
    assert (
        convert_omml_to_latex(ET.fromstring(_function_xml(parts, scripted=scripted)))
        == expected
    )


def _raw_function_xml(fname: str | None) -> str:
    name = "" if fname is None else f"<m:fName>{fname}</m:fName>"
    return (
        f"<m:oMath {MATH_NS}><m:func>{name}"
        "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:func></m:oMath>"
    )


@pytest.mark.parametrize(
    ("fname", "expected"),
    [
        # A name wrapped in any structure the parser knows is read through it.
        ("<m:box><m:e><m:r><m:t>cos</m:t></m:r></m:e></m:box>", r"\cos_{}^{}{x}"),
        # A name that yields no text is never replaced by an invented "sin".
        ("<m:r><m:t/></m:r>", r"{}^{}_{}{x}"),
        ("<m:limUpp><m:e><m:r><m:t>lim</m:t></m:r></m:e></m:limUpp>", r"{}^{}_{}{x}"),
        (None, r"{}^{}_{}{x}"),
    ],
)
def test_function_name_is_read_not_invented(fname, expected):
    assert convert_omml_to_latex(ET.fromstring(_raw_function_xml(fname))) == expected


@pytest.mark.parametrize("parts", [("c", "os")])
def test_split_function_name_survives_docx_extraction(tmp_path, parts):
    doc = Document()
    paragraph = doc.add_paragraph("Before ")
    paragraph._p.append(parse_xml(_function_xml(parts)))
    paragraph.add_run(" after")
    path = tmp_path / "function.docx"
    doc.save(path)

    blocks = extract_docx_blocks(str(path))

    assert len(blocks) == 1
    assert r"Before <equation>\cos_{}^{}{x}</equation> after" in blocks[0]["content"]


@pytest.mark.parametrize(
    ("lim_xml", "expected"),
    [
        (
            "<m:r><m:t>x→</m:t></m:r>"
            "<m:sSup><m:e><m:r><m:t>0</m:t></m:r></m:e><m:sup><m:r><m:t>+</m:t></m:r></m:sup></m:sSup>",
            r"\lim\limits_{x→{0}^{+}}^{}{f(x)}",
        ),
        (
            "<m:r><m:t>x→</m:t></m:r>"
            "<m:f><m:num><m:r><m:t>1</m:t></m:r></m:num><m:den><m:r><m:t>2</m:t></m:r></m:den></m:f>",
            r"\lim\limits_{x→\frac{1}{2}}^{}{f(x)}",
        ),
        (
            "<m:r><m:t>x→</m:t></m:r>"
            "<m:sSub><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sub><m:r><m:t>0</m:t></m:r></m:sub></m:sSub>",
            r"\lim\limits_{x→{x}_{0}}^{}{f(x)}",
        ),
        (
            "<m:r><m:t>x→</m:t></m:r><m:rad><m:e><m:r><m:t>2</m:t></m:r></m:e></m:rad>",
            r"\lim\limits_{x→\sqrt{2}}^{}{f(x)}",
        ),
    ],
)
def test_lim_low_subscript_preserves_structured_math(lim_xml, expected):
    xml = (
        f"<m:oMath {MATH_NS}><m:func><m:fName><m:limLow>"
        "<m:e><m:r><m:t>lim</m:t></m:r></m:e>"
        f"<m:lim>{lim_xml}</m:lim>"
        "</m:limLow></m:fName>"
        "<m:e><m:r><m:t>f(x)</m:t></m:r></m:e></m:func></m:oMath>"
    )
    assert convert_omml_to_latex(ET.fromstring(xml)) == expected


@pytest.mark.parametrize(
    ("inner_xml", "expected"),
    [
        (
            "<m:sSup><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>",
            r"{x}^{2}",
        ),
        (
            "<m:f><m:num><m:r><m:t>1</m:t></m:r></m:num><m:den><m:r><m:t>2</m:t></m:r></m:den></m:f>",
            r"\frac{1}{2}",
        ),
        (
            "<m:rad><m:e><m:r><m:t>2</m:t></m:r></m:e></m:rad>",
            r"\sqrt{2}",
        ),
    ],
)
def test_parse_e_preserves_direct_structured_children(inner_xml, expected):
    xml = f"<m:oMath {MATH_NS}><m:e>{inner_xml}</m:e></m:oMath>"
    assert convert_omml_to_latex(ET.fromstring(xml)) == expected
