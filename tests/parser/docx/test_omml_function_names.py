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
        (
            "<m:limUpp><m:e><m:r><m:t>min</m:t></m:r></m:e></m:limUpp>",
            r"{\min\limits^{}}^{}_{}{x}",
        ),
        # The space kept between the words of two runs stays out of a name.
        (
            "<m:limLow><m:e><m:r><m:t>li </m:t></m:r><m:r><m:t>m</m:t></m:r></m:e>"
            "<m:lim><m:r><m:t>n</m:t></m:r></m:lim></m:limLow>",
            r"\lim\limits_{n}^{}{x}",
        ),
        # A name that yields no text is never replaced by an invented "sin".
        ("<m:r><m:t/></m:r>", r"{}^{}_{}{x}"),
        (None, r"{}^{}_{}{x}"),
        # A structured element in the limit is parsed through its own parser,
        # not flattened to its children (which dropped the ^{+}).
        (
            "<m:limLow><m:e><m:r><m:t>lim</m:t></m:r></m:e>"
            "<m:lim><m:r><m:t>x→</m:t></m:r><m:sSup><m:e><m:r><m:t>0</m:t></m:r></m:e>"
            "<m:sup><m:r><m:t>+</m:t></m:r></m:sup></m:sSup></m:lim></m:limLow>",
            r"\lim\limits_{x→{0}^{+}}^{}{x}",
        ),
        # A bare m:e reaches parse_e through generic dispatch; its structured
        # child keeps its wrapper (the ^{2} was dropped).
        (
            "<m:e><m:sSup><m:e><m:r><m:t>f</m:t></m:r></m:e>"
            "<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:e>",
            r"{{f}^{2}}^{}_{}{x}",
        ),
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
    ("body", "expected"),
    [
        # Word's limit template outside m:func: the name and its label were
        # both dropped, leaving only the expression after them. With the "min"
        # case above, this names each operator that takes \limits.
        (
            "<m:limLow><m:e><m:r><m:t>lim</m:t></m:r></m:e>"
            "<m:lim><m:r><m:t>n→∞</m:t></m:r></m:lim></m:limLow>"
            "<m:limUpp><m:e><m:r><m:t>max</m:t></m:r></m:e>"
            "<m:lim><m:r><m:t>k</m:t></m:r></m:lim></m:limUpp>"
            "<m:r><m:t>a</m:t></m:r>",
            r"\lim\limits_{n→\infty }\max\limits^{k}a",
        ),
        # A label under or over any other base.
        (
            "<m:limLow><m:e><m:groupChr><m:e><m:r><m:t>a+b</m:t></m:r></m:e>"
            "</m:groupChr></m:e><m:lim><m:r><m:t>k</m:t></m:r></m:lim></m:limLow>",
            r"\underset{k}{\underbrace{a+b}}",
        ),
        (
            "<m:limUpp><m:e><m:r><m:t>x</m:t></m:r></m:e>"
            "<m:lim><m:r><m:t>n</m:t></m:r></m:lim></m:limUpp>",
            r"\overset{n}{x}",
        ),
        # A script's base is looked up as a name the same way.
        (
            "<m:sSub><m:e><m:r><m:t>lo </m:t></m:r><m:r><m:t>g</m:t></m:r></m:e>"
            "<m:sub><m:r><m:t>2</m:t></m:r></m:sub></m:sSub>",
            r"{\log}_{2}",
        ),
    ],
)
def test_limit_outside_a_function_keeps_base_and_label(body, expected):
    assert (
        convert_omml_to_latex(ET.fromstring(f"<m:oMath {MATH_NS}>{body}</m:oMath>"))
        == expected
    )
