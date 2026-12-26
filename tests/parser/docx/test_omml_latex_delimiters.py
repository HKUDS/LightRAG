"""Unit tests for OMML (Word equation) delimiter -> LaTeX conversion.

Locks in that ``m:d`` always emits delimiters LaTeX accepts:
- curly braces are escaped (``\\left\\{``), because ``\\left{`` is a parse error,
- ``\\left`` and ``\\right`` stay paired, using ``.`` when Word only gives one side,
- CJK and fullwidth delimiter characters select their own glyph instead of
  silently falling back to ``(`` / ``)``.
"""

from __future__ import annotations

import unicodedata
from xml.etree import ElementTree as ET

import pytest

from lightrag.parser.docx.omml import convert_omml_to_latex
from lightrag.parser.docx.omml.ommlparser import (
    DELIMITER_MAP,
    FIXED_SIZE_DELIMITER_MAP,
)

MATH_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def _chr(tag: str, val: str | None) -> str:
    """Write ``m:<tag>``; ``None`` leaves out its ``m:val`` attribute."""
    return f"<m:{tag}/>" if val is None else f'<m:{tag} m:val="{val}"/>'


def _delimited(beg: str | None, end: str | None) -> ET.Element:
    """Build an ``m:oMath`` holding a single delimited ``x``.

    Word writes the element with an empty value for a one-sided delimiter, so
    both are always emitted here; omitting them selects the ``(`` / ``)`` default.
    """
    return ET.fromstring(
        f"<m:oMath {MATH_NS}><m:d>"
        f"<m:dPr>{_chr('begChr', beg)}{_chr('endChr', end)}</m:dPr>"
        "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:d></m:oMath>"
    )


@pytest.mark.offline
def test_curly_brace_delimiters_are_escaped():
    # ``\left{`` is not valid LaTeX; the delimiter has to be ``\{``.
    assert convert_omml_to_latex(_delimited("{", "}")) == r"\left\{ x \right\}"


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        ("(", ")", r"\left( x \right)"),
        ("[", "]", r"\left[ x \right]"),
        ("⌊", "⌋", r"\left\lfloor x \right\rfloor"),
    ],
)
@pytest.mark.offline
def test_other_delimiters_are_unchanged(beg, end, expected):
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        ("{", "", r"\left\{ x \right."),
        ("", "}", r"\left. x \right\}"),
        # A malformed DOCX omits the schema-required m:val; Word draws that
        # side as empty, not as the "(" / ")" default.
        ("{", None, r"\left\{ x \right."),
        (None, "}", r"\left. x \right\}"),
        (None, None, "x"),
    ],
)
@pytest.mark.offline
def test_one_sided_delimiters_are_paired_with_the_empty_delimiter(beg, end, expected):
    # Word writes only one of begChr/endChr for e.g. a single opening brace;
    # an unmatched \left or \right is a parse error.
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        ("⟦", "⟧", r"[\![ x ]\!]"),
        ("⟦", "", r"[\![ x"),
        ("", "⟧", r"x ]\!]"),
        ("⟦", ")", r"\left. [\![ x \right)"),
        ("(", "⟧", r"\left( x ]\!] \right."),
    ],
)
@pytest.mark.offline
def test_fixed_size_double_brackets_only_pair_scalable_sides(beg, end, expected):
    # ``⟦``/``⟧`` render as fixed-size ``[\![``/``]\!]``, not \left/\right, so
    # the empty delimiter is added only opposite a side that is scalable.
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        # An opening character as endChr: Word writes this for a half-open
        # interval. Only ``[`` used to be handled, by a patch table.
        ("[", "[", r"\left[ x \right["),
        ("(", "(", r"\left( x \right("),
        ("{", "{", r"\left\{ x \right\{"),
        ("⌈", "⌊", r"\left\lceil x \right\lfloor"),
        # A closing character as begChr, the mirror image. Only ``]`` was
        # handled, by the other patch table.
        ("]", "[", r"\left] x \right["),
        (")", ")", r"\left) x \right)"),
        ("}", "}", r"\left\} x \right\}"),
        ("⌋", "⌉", r"\left\rfloor x \right\rceil"),
        # One-sided, with the side the old map did not anticipate.
        ("", "(", r"\left. x \right("),
        (")", "", r"\left) x \right."),
        ("", "{", r"\left. x \right\{"),
        ("}", "", r"\left\} x \right."),
    ],
)
@pytest.mark.offline
def test_delimiter_side_follows_position_not_character(beg, end, expected):
    # The character selects the glyph; the side it lands on selects \left or
    # \right. Baking the side into the map emitted \left in the end position
    # (and \right in the start position) for every entry the patch tables
    # missed, which is an unmatched or out-of-order delimiter either way.
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


_MATRIX = "<m:m><m:mr><m:e><m:r><m:t>a</m:t></m:r></m:e></m:mr></m:m>"
_MATRIX_ARG = f"<m:e>{_MATRIX}</m:e>"


def _matrix(beg: str, end: str, elements: str = _MATRIX_ARG) -> ET.Element:
    """Wrap the given matrix expression in a delimiter."""
    return ET.fromstring(
        f"<m:oMath {MATH_NS}><m:d>"
        f'<m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr>'
        f"{elements}</m:d></m:oMath>"
    )


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        ("｛", "｝", r"\left\{ x \right\}"),  # U+FF5B / U+FF5D
        ("｜", "｜", r"\left| x \right|"),  # U+FF5C
    ],
)
@pytest.mark.offline
def test_fullwidth_delimiters_fold_onto_their_ascii_counterparts(beg, end, expected):
    # Word stores the character the author typed, and a CJK IME types these.
    # They used to miss the map and fall back to the parenthesis pair - valid
    # LaTeX, wrong glyph. NFKC covers the group, including unenumerated forms.
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


@pytest.mark.parametrize(
    ("beg", "end"),
    [
        ("\u3008", "\u3009"),  # U+3008/U+3009, what NFC text carries
        ("\u2329", "\u232a"),  # U+2329/U+232A, indistinguishable on screen
    ],
)
@pytest.mark.offline
def test_both_angle_bracket_spellings_reach_the_map(beg, end):
    # The map used to be keyed on U+2329, which canonically decomposes to
    # U+3008: any text that has been through NFC carries U+3008, so the entry
    # was unreachable and the angle brackets it served fell back to parentheses.
    assert (
        convert_omml_to_latex(_delimited(beg, end)) == r"\left\langle x \right\rangle"
    )


@pytest.mark.offline
def test_a_text_ampersand_does_not_split_a_matrix_cell() -> None:
    # The row separator is " & ", so a literal & in a cell used to be emitted
    # verbatim: this 2x2 row holding R&D rendered as three cells.
    matrix = ET.fromstring(
        f"<m:oMath {MATH_NS}><m:m>"
        "<m:mr><m:e><m:r><m:t>R&amp;D</m:t></m:r></m:e>"
        "<m:e><m:r><m:t>b</m:t></m:r></m:e></m:mr>"
        "<m:mr><m:e><m:r><m:t>c</m:t></m:r></m:e>"
        "<m:e><m:r><m:t>d</m:t></m:r></m:e></m:mr>"
        "</m:m></m:oMath>"
    )

    assert (
        convert_omml_to_latex(matrix)
        == r"\begin{matrix} R\&D & b \\ c & d \end{matrix}"
    )


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        ("【", "】", r"\left[ x \right]"),  # U+3010 / U+3011
        ("〔", "〕", r"\left[ x \right]"),  # U+3014 / U+3015
    ],
)
@pytest.mark.offline
def test_cjk_brackets_use_the_nearest_scalable_delimiter(beg, end, expected):
    # These have no \left-compatible command of their own. The square bracket
    # is an approximate glyph; the parenthesis they used to get was a wrong one.
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        ("《", "》", r"\langle\!\langle x \rangle\!\rangle"),
    ],
)
@pytest.mark.offline
def test_double_angle_brackets_are_fixed_size(beg, end, expected):
    # U+300A/U+300B have no single-glyph delimiter to borrow, so they follow
    # ⟦/⟧: a fixed-size sequence that carries no \left / \right, and pairs the
    # empty delimiter only opposite a side that is scalable.
    assert convert_omml_to_latex(_delimited(beg, end)) == expected


@pytest.mark.parametrize(
    ("math", "expected"),
    [
        (_matrix("（", "）"), r"\begin{pmatrix} a \end{pmatrix}"),
        (_matrix("｜", "｜"), r"\begin{vmatrix} a \end{vmatrix}"),
        (_matrix("‖", "‖"), r"\begin{Vmatrix} a \end{Vmatrix}"),
        # bmatrix is reached through the square bracket these map to.
        (_matrix("[", "]"), r"\begin{bmatrix} a \end{bmatrix}"),
        (_matrix("【", "】"), r"\begin{bmatrix} a \end{bmatrix}"),
        (
            _matrix(
                "(",
                ")",
                f"<m:e><m:r><m:t>I+</m:t></m:r>{_MATRIX}<m:r><m:t>-B</m:t></m:r></m:e>",
            ),
            r"\left( I+\begin{matrix} a \end{matrix}-B \right)",
        ),
        (
            _matrix("[", "]", _MATRIX_ARG + "<m:e><m:r><m:t>y</m:t></m:r></m:e>"),
            r"\left[ \begin{matrix} a \end{matrix}|y \right]",
        ),
        (
            _matrix("(", ")", f"<m:e><m:m><m:mr>{_MATRIX_ARG}</m:mr></m:m></m:e>"),
            r"\begin{pmatrix} \begin{matrix} a \end{matrix} \end{pmatrix}",
        ),
        (
            _matrix(
                "(",
                ")",
                f"<m:e>{_MATRIX}<m:r><m:t>-B</m:t></m:r></m:e>",
            ),
            r"\left( \begin{matrix} a \end{matrix}-B \right)",
        ),
        # m:ctrlPr renders nothing, so it must not count as a second part.
        (
            _matrix("(", ")", f"<m:e>{_MATRIX}<m:ctrlPr/></m:e>"),
            r"\begin{pmatrix} a \end{pmatrix}",
        ),
    ],
    ids=[
        "fullwidth-parentheses",
        "fullwidth-bars",
        "double-bars",
        "square-brackets",
        "cjk-brackets",
        "terms-on-both-sides",
        "separate-arguments",
        "only-outer-matrix-gets-parentheses",
        "term-after-matrix",
        "control-properties-are-ignored",
    ],
)
@pytest.mark.offline
def test_matrix_flavour_follows_the_normalized_delimiter(math, expected):
    assert convert_omml_to_latex(math) == expected


@pytest.mark.parametrize(
    ("beg", "end", "expected"),
    [
        (
            "《",
            "》",
            r"\langle\!\langle \begin{matrix} a \end{matrix} \rangle\!\rangle",
        ),
        ("〈", "〉", r"\left\langle \begin{matrix} a \end{matrix} \right\rangle"),
        ("[", "", r"\left[ \begin{matrix} a \end{matrix} \right."),
    ],
)
@pytest.mark.offline
def test_matrix_without_a_named_environment_keeps_its_own_delimiters(
    beg, end, expected
):
    # A named environment carries its own brackets, so choosing one for a
    # delimiter it does not match asserts a glyph the author did not write -
    # every pair here used to come out as bmatrix, and the one-sided case had
    # a closing bracket invented for it.
    assert convert_omml_to_latex(_matrix(beg, end)) == expected


@pytest.mark.parametrize(
    ("sep", "expected"),
    [
        # sepChr is emitted verbatim between the elements, so a fullwidth bar
        # would otherwise put a CJK codepoint into math mode.
        ("｜", "|"),
        ("，", ","),
        ("；", ";"),
        ("：", ":"),
        ("．", "."),
        ("／", "/"),
        # An empty m:val is valid and means no separator; Word renders a
        # malformed sepChr without m:val the same way, so it must neither
        # raise and fail the whole document nor fall back to "|".
        (None, ""),
        ("", ""),
    ],
)
@pytest.mark.offline
def test_separator_is_normalized_or_defaulted(sep, expected):
    assert convert_omml_to_latex(_separated(sep)) == f"\\left( x{expected}y \\right)"


def _separated(sep: str | None) -> ET.Element:
    """Build an ``m:oMath`` holding two elements split by ``sep``.

    ``None`` writes an ``m:sepChr`` without its ``m:val`` attribute.
    """
    return ET.fromstring(
        f"<m:oMath {MATH_NS}><m:d>"
        f'<m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/>{_chr("sepChr", sep)}</m:dPr>'
        "<m:e><m:r><m:t>x</m:t></m:r></m:e>"
        "<m:e><m:r><m:t>y</m:t></m:r></m:e>"
        "</m:d></m:oMath>"
    )


@pytest.mark.parametrize(
    "sep",
    [
        # LaTeX's own special characters.
        "＃",
        "＄",
        "％",
        "＆",
        "＼",
        "＾",
        "＿",
        "｛",
        "｝",
        "～",
        # Structural in math mode without being special: ＇ becomes a prime on
        # the preceding symbol, and a letter or digit becomes a variable.
        "＇",
        "｀",
        "＂",
        "Ｘ",
        "５",
    ],
)
@pytest.mark.offline
def test_separator_keeps_the_character_word_wrote_unless_the_fold_is_plain(sep):
    # Unlike a delimiter, the separator is emitted verbatim, so the fold is
    # allowed only onto a plain printing mark. The unsafe half of 94 fullwidth
    # folds cannot be enumerated - ＆ is an alignment tab, ％ comments out the
    # rest of the line, ＇ silently primes x - so the allowlist is the guard.
    assert convert_omml_to_latex(_separated(sep)) == f"\\left( x{sep}y \\right)"


@pytest.mark.offline
def test_delimiter_of_a_latex_special_character_never_reaches_the_output():
    # The guard above is only needed for the separator: a delimiter character
    # is a lookup key, and one that is not in either map falls back to the
    # parenthesis instead of being emitted.
    assert convert_omml_to_latex(_delimited("＆", "％")) == r"\left( x \right)"


@pytest.mark.parametrize(
    ("lead", "phant_pr", "base", "expected"),
    [
        # Without m:show, or with it on, the base is shown (Word's \smash).
        ("a+", "", "x", r"a+x"),
        (
            "a+",
            '<m:phantPr><m:show m:val="1"/><m:zeroAsc m:val="1"/></m:phantPr>',
            "x",
            r"a+x",
        ),
        ("a+", "<m:phantPr><m:show/></m:phantPr>", "x", r"a+x"),
        # m:show off hides it but keeps its space (Word's \phantom).
        ("a+", '<m:phantPr><m:show m:val="0"/></m:phantPr>', "x", r"a+\phantom{x}"),
        ("a+", '<m:phantPr><m:show m:val="off"/></m:phantPr>', "x", r"a+\phantom{x}"),
        (
            "a+",
            '<m:phantPr><m:show m:val="false"/></m:phantPr>',
            "x",
            r"a+\phantom{x}",
        ),
        # The base is escaped with the whole equation: the backslash before it
        # already escapes its brace, which must not gain a second one.
        ("a\\", "", "{", r"a\{"),
    ],
    ids=[
        "no-show",
        "smash",
        "show-without-val",
        "hidden",
        "hidden-off",
        "hidden-false",
        "escape-spans-phantom",
    ],
)
@pytest.mark.offline
def test_phantom_keeps_its_base(lead, phant_pr, base, expected):
    # No existing test covers m:phant; the tests above build m:d.
    math = ET.fromstring(
        f"<m:oMath {MATH_NS}><m:r><m:t>{lead}</m:t></m:r>"
        f"<m:phant>{phant_pr}<m:e><m:r><m:t>{base}</m:t></m:r></m:e></m:phant></m:oMath>"
    )
    assert convert_omml_to_latex(math) == expected


_HIDE_ALL = "<m:hideTop/><m:hideBot/><m:hideLeft/><m:hideRight/>"


@pytest.mark.parametrize(
    ("box_pr", "expected"),
    [
        # A plain border box, and one whose hides are switched off, is boxed.
        ("", r"a+\boxed{x}"),
        (
            '<m:borderBoxPr><m:hideTop m:val="0"/><m:hideBot m:val="off"/>'
            '<m:hideLeft m:val="false"/><m:hideRight m:val="0"/></m:borderBoxPr>',
            r"a+\boxed{x}",
        ),
        # Hiding only some sides has no LaTeX form; the box stays.
        ("<m:borderBoxPr><m:hideTop/><m:hideBot/></m:borderBoxPr>", r"a+\boxed{x}"),
        # All four sides hidden: no box is drawn.
        (f"<m:borderBoxPr>{_HIDE_ALL}</m:borderBoxPr>", r"a+x"),
        # Word's cancel: no box, a diagonal strike.
        (f"<m:borderBoxPr>{_HIDE_ALL}<m:strikeBLTR/></m:borderBoxPr>", r"a+\cancel{x}"),
        (
            f'<m:borderBoxPr>{_HIDE_ALL}<m:strikeTLBR m:val="1"/></m:borderBoxPr>',
            r"a+\bcancel{x}",
        ),
        (
            f"<m:borderBoxPr>{_HIDE_ALL}<m:strikeBLTR/><m:strikeTLBR/></m:borderBoxPr>",
            r"a+\xcancel{x}",
        ),
        # A strike over a visible box keeps the box.
        ("<m:borderBoxPr><m:strikeBLTR/></m:borderBoxPr>", r"a+\cancel{\boxed{x}}"),
    ],
    ids=[
        "plain",
        "hides-off",
        "partial-hide",
        "all-hidden",
        "cancel",
        "bcancel",
        "xcancel",
        "strike-over-box",
    ],
)
@pytest.mark.offline
def test_border_box_honours_hidden_sides_and_strikes(box_pr, expected):
    # No existing test covers m:borderBox; built like test_phantom_keeps_its_base.
    math = ET.fromstring(
        f"<m:oMath {MATH_NS}><m:r><m:t>a+</m:t></m:r>"
        f"<m:borderBox>{box_pr}<m:e><m:r><m:t>x</m:t></m:r></m:e></m:borderBox></m:oMath>"
    )
    assert convert_omml_to_latex(math) == expected


@pytest.mark.offline
def test_delimiter_map_keys_are_nfkc_normalized():
    # Lookups are handed an NFKC-normalized character, so a key that is not in
    # NFKC form is unreachable - which is exactly how the U+2329 entry became
    # dead code. This guards every future entry, not just that one.
    keys = [*DELIMITER_MAP, *FIXED_SIZE_DELIMITER_MAP]
    assert [k for k in keys if unicodedata.normalize("NFKC", k) != k] == []


_ANGLED_X = (
    '<m:d><m:dPr><m:begChr m:val="⟨"/><m:endChr m:val="⟩"/></m:dPr>'
    "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:d>"
)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # \rangle is a control word: a letter written right after it extends
        # its name, and "\right\rangley" is an undefined command.
        (_ANGLED_X + "<m:r><m:t>y</m:t></m:r>", r"\left\langle x \right\rangle y"),
        # Only a letter does that, so every other follower stays as it was.
        (_ANGLED_X + "<m:r><m:t>2</m:t></m:r>", r"\left\langle x \right\rangle2"),
        # ... and so does a letter after a delimiter that is not a control word.
        (
            "<m:d><m:e><m:r><m:t>x</m:t></m:r></m:e></m:d><m:r><m:t>y</m:t></m:r>",
            r"\left( x \right)y",
        ),
        # The elements of a delimiter with an empty separator are joined too.
        (
            '<m:d><m:dPr><m:sepChr m:val=""/></m:dPr>'
            f"<m:e>{_ANGLED_X}</m:e><m:e><m:r><m:t>y</m:t></m:r></m:e></m:d>",
            r"\left( \left\langle x \right\rangle y \right)",
        ),
        # ... and the texts of one run, where the control word comes from m:t.
        ("<m:r><m:t>≜</m:t><m:t>y</m:t></m:r>", r"\triangleq y"),
    ],
    ids=["letter", "digit", "after-parenthesis", "empty-separator", "same-run"],
)
@pytest.mark.offline
def test_control_word_is_separated_from_a_following_letter(body, expected):
    # test_other_delimiters_are_unchanged has nothing after the delimiter.
    math = ET.fromstring(f"<m:oMath {MATH_NS}>{body}</m:oMath>")
    assert convert_omml_to_latex(math) == expected


@pytest.mark.parametrize(
    ("chr_val", "operator"),
    [
        # Word's large-operator gallery writes these as m:chr; each one used
        # to fall back to \sum, turning a direct sum into a sum.
        ("⨀", r"\bigodot"),
        ("⨁", r"\bigoplus"),
        ("⨂", r"\bigotimes"),
        ("⨄", r"\biguplus"),
        ("⨆", r"\bigsqcup"),
        # An operator with no command keeps its own glyph.
        ("∱", r"\mathop{∱}"),
        # ...escaped where the glyph is LaTeX syntax, or the formula would
        # not render at all.
        ("{", r"\mathop{\{}"),
        ("}", r"\mathop{\}}"),
        ("\\", r"\mathop{\backslash}"),
        ("_", r"\mathop{\_}"),
        ("^", r"\mathop{\text{\textasciicircum}}"),
        ("~", r"\mathop{\text{\textasciitilde}}"),
        # Without m:chr the operator is the integral.
        (None, r"\int"),
        ("∑", r"\sum"),
    ],
)
@pytest.mark.offline
def test_nary_operator_keeps_its_meaning(chr_val, operator):
    # No existing test covers m:nary; the delimiter tests above build m:d.
    pr = "" if chr_val is None else f"<m:naryPr>{_chr('chr', chr_val)}</m:naryPr>"
    math = ET.fromstring(
        f"<m:oMath {MATH_NS}><m:nary>{pr}"
        "<m:sub><m:r><m:t>i=1</m:t></m:r></m:sub>"
        "<m:sup><m:r><m:t>n</m:t></m:r></m:sup>"
        "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:nary></m:oMath>"
    )
    assert convert_omml_to_latex(math) == operator + "_{i=1}^{n}{x}"


@pytest.mark.parametrize(
    ("chr_val", "latex"),
    [
        # Combining marks the map lacked used to fall back to \hat, so a mean
        # x̄ was indexed as an estimate x̂.
        ("\u0304", r"\bar{x}"),
        ("\u030a", r"\mathring{x}"),
        ("\u20dc", r"\ddddot{x}"),
        # Spacing forms of the accents: pandoc writes U+203E for \bar, and
        # LibreOffice Math writes its accents as spacing characters.
        ("\u203e", r"\bar{x}"),
        ("\u00af", r"\bar{x}"),
        ("\u02da", r"\mathring{x}"),
        ("~", r"\tilde{x}"),
        ("^", r"\hat{x}"),
        ("\u02c7", r"\check{x}"),
        ("\u0330", r"\utilde{x}"),
        # An accent with no command keeps its own glyph over the base...
        ("\u2605", "\\overset{\u2605}{x}"),
        # ...escaped where the glyph is LaTeX syntax.
        ("{", r"\overset{\{}{x}"),
        # ...and named by code point where KaTeX would glue a combining mark
        # onto the brace before it.
        ("\u0311", r'\overset{\char"0311}{x}'),
        # Without m:chr the accent is the circumflex.
        (None, r"\hat{x}"),
    ],
)
@pytest.mark.offline
def test_accent_keeps_its_meaning(chr_val, latex):
    # No existing test covers m:acc; test_nary_operator_keeps_its_meaning
    # builds m:nary and test_omml_bar.py builds m:bar, neither of which can
    # take an accent character.
    pr = "" if chr_val is None else f"<m:accPr>{_chr('chr', chr_val)}</m:accPr>"
    math = ET.fromstring(
        f"<m:oMath {MATH_NS}><m:acc>{pr}"
        "<m:e><m:r><m:t>x</m:t></m:r></m:e></m:acc></m:oMath>"
    )
    assert convert_omml_to_latex(math) == latex
