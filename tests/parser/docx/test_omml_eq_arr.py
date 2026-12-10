"""Word equation arrays (``m:eqArr``) convert to an environment KaTeX renders."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest

from lightrag.parser.docx.omml import convert_omml_to_latex

pytestmark = pytest.mark.offline

MATH_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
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
    ],
)
def test_equation_array_converts_to_a_katex_environment(body, expected):
    assert convert_omml_to_latex(_omath(body)) == expected
