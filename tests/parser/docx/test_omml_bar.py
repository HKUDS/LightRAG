"""Place an OMML bar where m:pos says, defaulting to the bottom."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest

from lightrag.parser.docx.omml import convert_omml_to_latex

pytestmark = pytest.mark.offline

MATH_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


@pytest.mark.parametrize(
    ("bar_pr", "expected"),
    [
        # Word's own underbar: m:barPr without m:pos (ECMA-376 default "bot").
        ("<m:barPr><m:ctrlPr/></m:barPr>", r"\underline{T}"),
        ("", r"\underline{T}"),
        ("<m:barPr><m:pos/></m:barPr>", r"\underline{T}"),
        ('<m:barPr><m:pos m:val="bot"/></m:barPr>', r"\underline{T}"),
        ('<m:barPr><m:pos m:val="top"/></m:barPr>', r"\overline{T}"),
    ],
    ids=["word-underbar", "no-barPr", "pos-without-val", "bot", "top"],
)
def test_bar_position_defaults_to_bottom(bar_pr, expected):
    xml = (
        f"<m:oMath {MATH_NS}><m:bar>{bar_pr}"
        "<m:e><m:r><m:t>T</m:t></m:r></m:e></m:bar></m:oMath>"
    )
    assert convert_omml_to_latex(ET.fromstring(xml)) == expected
