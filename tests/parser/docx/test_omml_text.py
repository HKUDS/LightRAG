"""Text runs (``m:t``) of Word equations reach LaTeX as valid math text."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest

from lightrag.parser.docx.omml import convert_omml_to_latex

pytestmark = pytest.mark.offline

MATH_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def _fraction(num: str | tuple[str, ...], den: str) -> ET.Element:
    """A fraction; a tuple ``num`` puts each part in a text run of its own."""
    parts = (num,) if isinstance(num, str) else num
    runs = "".join(f"<m:r><m:t>{part}</m:t></m:r>" for part in parts)
    return ET.fromstring(
        f"<m:oMath {MATH_NS}><m:f>"
        f"<m:num>{runs}</m:num>"
        f"<m:den><m:r><m:t>{den}</m:t></m:r></m:den>"
        "</m:f></m:oMath>"
    )


@pytest.mark.parametrize(
    ("num", "den", "expected"),
    [
        # An unescaped % comments out "}{100}" and unbalances the braces.
        ("50%", "100", r"\frac{50\%}{100}"),
        ("$5", "n", r"\frac{\$5}{n}"),
        ("#items", "n", r"\frac{\#items}{n}"),
        # A literal ampersand is an alignment tab in LaTeX: outside a matrix it
        # is a hard error, inside one it reads as the column separator.
        ("R&amp;D", "n", r"\frac{R\&D}{n}"),
        # Entities are decoded before parse_t runs, so a text that literally
        # spells "&lt;" is text: it renders as "&lt;" rather than "\lt".
        ("&amp;lt;", "n", r"\frac{\&lt;}{n}"),
        # Already escaped text is not escaped twice.
        (r"50\%", "100", r"\frac{50\%}{100}"),
        # ... also when Word split the backslash and the character into two runs.
        (("50\\", "%"), "100", r"\frac{50\%}{100}"),
        # An even run of backslashes escapes itself, not the character.
        (r"a\\%", "100", r"\frac{a\\\%}{100}"),
        # A literal brace is LaTeX grouping: it disappears or leaves the group
        # unbalanced, so text braces are escaped.
        ("set {x}", "n", r"\frac{set \{x\}}{n}"),
        ("x}", "n", r"\frac{x\}}{n}"),
        ("{x", "n", r"\frac{\{x}{n}"),
        # An already-escaped brace keeps its single backslash: adding another
        # would turn `\{` into `\\{` (a line break and an unbalanced group).
        ("\\{", "n", r"\frac{\{}{n}"),
        (("\\", "{"), "n", r"\frac{\{}{n}"),
        ("\\}", "n", r"\frac{\}}{n}"),
        (("\\", "}"), "n", r"\frac{\}}{n}"),
        # Two backslashes are a line break, so the brace still needs its own
        # escape: the parity rule must not degrade to "skip when preceded by
        # a backslash".
        ("\\\\{", "n", r"\frac{\\\{}{n}"),
        ("\\\\}", "n", r"\frac{\\\}}{n}"),
    ],
)
def test_latex_special_characters_in_text_are_escaped(num, den, expected):
    assert convert_omml_to_latex(_fraction(num, den)) == expected
