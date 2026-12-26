"""Word equation arrays (``m:eqArr``) convert to an environment KaTeX renders."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest

from lightrag.parser.docx.omml import convert_omml_to_latex

pytestmark = pytest.mark.offline

MATH_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
WORD_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
MC_NS = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
ROWS = "<m:e><m:r><m:t>a=1</m:t></m:r></m:e><m:e><m:r><m:t>b=2</m:t></m:r></m:e>"


def _omath(body: str) -> ET.Element:
    return ET.fromstring(f"<m:oMath {MATH_NS}>{body}</m:oMath>")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # KaTeX, which the WebUI renders formulas with, has no eqnarray*.
        pytest.param(
            f"<m:eqArr>{ROWS}</m:eqArr>",
            r"\begin{aligned}a=1 \\ b=2\end{aligned}",
            id="bare-array",
        ),
        # An opening brace with no closing one around the array becomes cases.
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            f"<m:e><m:eqArr>{ROWS}</m:eqArr></m:e></m:d>",
            r"\begin{cases} a=1 \\ b=2 \end{cases}",
            id="brace-to-cases",
        ),
        # The numerator needs its own environment for its alignment points.
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            "<m:e><m:eqArr><m:e><m:f><m:num><m:eqArr>"
            "<m:e><m:r><m:t>&amp;a</m:t></m:r></m:e>"
            "<m:e><m:r><m:t>&amp;+b</m:t></m:r></m:e>"
            "</m:eqArr></m:num><m:den><m:r><m:t>c</m:t></m:r></m:den></m:f></m:e>"
            "<m:e><m:r><m:t>d</m:t></m:r></m:e></m:eqArr></m:e></m:d>",
            r"\begin{cases} \frac{\begin{aligned}&a \\ &+b\end{aligned}}{c} \\ d \end{cases}",
            id="aligned-numerator-in-cases",
        ),
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="["/><m:endChr m:val=""/></m:dPr>'
            f"<m:e><m:eqArr>{ROWS}</m:eqArr></m:e></m:d>",
            r"\left[ \begin{aligned}a=1 \\ b=2\end{aligned} \right.",
            id="one-sided-bracket-keeps-array",
        ),
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            f"<m:e><m:r><m:t>x+</m:t></m:r><m:eqArr>{ROWS}</m:eqArr></m:e></m:d>",
            r"\left\{ x+\begin{aligned}a=1 \\ b=2\end{aligned} \right.",
            id="array-beside-a-term",
        ),
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            f"<m:e><w:r {WORD_NS}><w:t>x+</w:t></w:r><m:eqArr>{ROWS}</m:eqArr></m:e></m:d>",
            r"\left\{ x+\begin{aligned}a=1 \\ b=2\end{aligned} \right.",
            id="array-beside-word-run",
        ),
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            f'<m:e><w:ins {WORD_NS} w:id="1" w:author="a">'
            f"<w:r><w:t>x+</w:t></w:r></w:ins><m:eqArr>{ROWS}</m:eqArr></m:e></m:d>",
            r"\left\{ x+\begin{aligned}a=1 \\ b=2\end{aligned} \right.",
            id="array-beside-inserted-term",
        ),
        pytest.param(
            '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
            f'<m:e><w:del {WORD_NS} w:id="2" w:author="a">'
            "<m:r><m:t>x+</m:t></m:r></w:del>"
            f'<w:moveFrom {WORD_NS} w:id="3" w:author="a">'
            f"<w:r><w:t>y+</w:t></w:r></w:moveFrom><m:eqArr>{ROWS}</m:eqArr></m:e></m:d>",
            r"\begin{cases} a=1 \\ b=2 \end{cases}",
            id="array-beside-deleted-and-moved-from",
        ),
        # Word stores an alignment point as a plain "&" in the row's runs: it
        # must reach the environment as LaTeX syntax, not as an escaped symbol.
        pytest.param(
            "<m:eqArr><m:e><m:r><m:t>x</m:t></m:r><m:r><m:t>&amp;=1</m:t></m:r></m:e>"
            "<m:e><m:r><m:t>y&amp;=2</m:t></m:r></m:e></m:eqArr>",
            r"\begin{aligned}x&=1 \\ y&=2\end{aligned}",
            id="alignment-point",
        ),
        # A backslash pair Word split across runs still escapes only itself.
        pytest.param(
            "<m:eqArr><m:e><m:r><m:t>x\\</m:t></m:r><m:r><m:t>\\&amp;=1</m:t></m:r>"
            "</m:e></m:eqArr>",
            r"\begin{aligned}x\\&=1\end{aligned}",
            id="alignment-point-after-split-backslashes",
        ),
        # ... while an "&" nested inside a row's fraction is text.
        pytest.param(
            "<m:eqArr><m:e><m:f><m:num><m:r><m:t>R&amp;D</m:t></m:r></m:num>"
            "<m:den><m:r><m:t>n</m:t></m:r></m:den></m:f>"
            "<m:r><m:t>&amp;=1</m:t></m:r></m:e></m:eqArr>",
            r"\begin{aligned}\frac{R\&D}{n}&=1\end{aligned}",
            id="nested-ampersand-is-text",
        ),
        # A Word wrapper is opened in place: under a tracked insertion or in
        # the shown branch of an mc:AlternateContent, an "&" in a math run is
        # an alignment point, one nested in a fraction or in a Word run is text.
        pytest.param(
            f'<m:eqArr><m:e><w:ins {WORD_NS} w:id="1" w:author="a"><m:f><m:num>'
            "<m:r><m:t>R&amp;D</m:t></m:r></m:num><m:den><m:r><m:t>n</m:t></m:r>"
            "</m:den></m:f><m:r><m:t>&amp;=1</m:t></m:r>"
            f"<w:r {WORD_NS}><w:t>P&amp;L</w:t></w:r></w:ins></m:e>"
            f"<m:e><mc:AlternateContent {MC_NS}><mc:Fallback><m:r><m:t>y&amp;=2"
            "</m:t></m:r></mc:Fallback></mc:AlternateContent></m:e></m:eqArr>",
            r"\begin{aligned}\frac{R\&D}{n}&=1P\&L \\ y&=2\end{aligned}",
            id="alignment-point-under-a-word-wrapper",
        ),
    ],
)
def test_equation_array_converts_to_a_katex_environment(body, expected):
    assert convert_omml_to_latex(_omath(body)) == expected
