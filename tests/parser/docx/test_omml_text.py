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
        # An already-escaped brace keeps its single backslash, also when Word
        # split the two into separate runs: `\\{` would be a line break and an
        # unbalanced group.
        (("\\", "{"), "n", r"\frac{\{}{n}"),
        # Two backslashes are a line break, so the brace still needs its own
        # escape: the parity rule must not degrade to "skip when preceded by
        # a backslash".
        ("\\\\}", "n", r"\frac{\\\}}{n}"),
    ],
)
def test_latex_special_characters_in_text_are_escaped(num, den, expected):
    assert convert_omml_to_latex(_fraction(num, den)) == expected


_W_NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_MC_NS = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'


def _word_content(inner: str) -> ET.Element:
    return ET.fromstring(f"<m:oMath {MATH_NS} {_W_NS} {_MC_NS}>{inner}</m:oMath>")


def _math_run(text: str) -> str:
    return f"<m:r><m:t>{text}</m:t></m:r>"


def _word_run(text: str) -> str:
    return f"<w:r><w:t>{text}</w:t></w:r>"


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        pytest.param(
            _math_run("a")
            + '<w:ins w:id="1" w:author="a">'
            + _math_run("+b")
            + "</w:ins>"
            + _math_run("=c"),
            "a+b=c",
            id="tracked-insertion",
        ),
        pytest.param(
            _math_run("E=mc#(")
            + '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            + "<w:r><w:instrText> SEQ Eq \\* ARABIC </w:instrText></w:r>"
            + '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            + _word_run("1")
            + '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
            + _math_run(")"),
            r"E=mc\#(1)",
            id="complex-field-result",
        ),
        pytest.param(
            _math_run("x=")
            + '<w:fldSimple w:instr=" PAGE ">'
            + _word_run("7")
            + "</w:fldSimple>"
            + _math_run("+1"),
            "x=7+1",
            id="simple-field-result",
        ),
        pytest.param(
            _math_run("x+")
            + '<w:hyperlink w:anchor="eq">'
            + _word_run("2")
            + "</w:hyperlink>"
            + _math_run("=3"),
            "x+2=3",
            id="hyperlinked-run",
        ),
        pytest.param(
            _math_run("a")
            + '<w:moveTo w:id="2" w:author="a">'
            + _word_run("+b")
            + "</w:moveTo>"
            + _math_run("=c"),
            "a+b=c",
            id="moved-to-content",
        ),
        pytest.param(
            _math_run("a")
            + '<w:del w:id="3" w:author="a">'
            + _word_run(" OLD ")
            + "</w:del>"
            + '<w:moveFrom w:id="4" w:author="a">'
            + _word_run(" GONE ")
            + "</w:moveFrom>"
            + _math_run("=c"),
            "a=c",
            id="deleted-and-moved-from-skipped",
        ),
        pytest.param(
            _math_run("x=1")
            + '<mc:AlternateContent><mc:Choice Requires="w14">'
            + _word_run("+2")
            + "</mc:Choice><mc:Fallback>"
            + _word_run("+9")
            + "</mc:Fallback></mc:AlternateContent>",
            "x=1+2",
            id="alternate-content-choice",
        ),
        pytest.param(
            _math_run("x")
            + "<w:sdt><w:sdtPr><w:showingPlcHdr/></w:sdtPr><w:sdtContent>"
            + _word_run("+placeholder")
            + "</w:sdtContent></w:sdt>"
            + _math_run("=1"),
            "x=1",
            id="placeholder-control-skipped",
        ),
        pytest.param(
            _math_run("x")
            + "<w:sdt><w:sdtPr/><w:sdtContent>"
            + _word_run("+2")
            + "</w:sdtContent></w:sdt>"
            + _math_run("=3"),
            "x+2=3",
            id="content-control-read",
        ),
        pytest.param(
            _math_run("x")
            + '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            + "<w:r><w:instrText> IF </w:instrText></w:r>"
            + '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
            + "<w:r><w:instrText> PAGE </w:instrText></w:r>"
            + '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            + _word_run("9")
            + '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
            + '<w:r><w:instrText> = 1 "y" "n" </w:instrText></w:r>'
            + '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            + _word_run("+1")
            + '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
            + _math_run("=2"),
            "x+1=2",
            id="hidden-nested-field-result-skipped",
        ),
        # Hidden text, as a Word or a math run, also in a function's name.
        pytest.param(
            _math_run("x")
            + "<w:r><w:rPr><w:vanish/></w:rPr><w:t>+9</w:t></w:r>"
            + "<m:r><w:rPr><w:vanish/></w:rPr><m:t>+8</m:t></m:r>"
            + "<m:func><m:fName>"
            + "<m:r><w:rPr><w:vanish/></w:rPr><m:t>SECRET</m:t></m:r>"
            + _math_run("sin")
            + "</m:fName><m:e>"
            + _math_run("y")
            + "</m:e></m:func>",
            r"x\sin_{}^{}{y}",
            id="hidden-text-skipped",
        ),
    ],
)
def test_word_level_content_inside_equation(inner: str, expected: str) -> None:
    assert convert_omml_to_latex(_word_content(inner)) == expected
