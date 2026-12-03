"""Unit tests for NumberingResolver ilvl resolution and numFmt rendering.

Covers the ilvl-resolution priority when a paragraph's numPr omits w:ilvl:
(a) explicit ilvl inherited through the style basedOn chain, (b) the
abstractNum per-level w:pStyle link, (c) default 0, plus the direct-numPr
edge cases: (d) direct numId without ilvl still borrows the chain ilvl, and
an explicit direct ilvl=0 is preserved (NOT treated as missing).

Also covers numFmt rendering: the CJK counting families, the digit-by-digit
``ideographDigital`` family (which must NOT reuse the counting converter), the
Korean ganada / chosung / enclosed-circle formats, and the unknown-format and
out-of-domain diagnostics. These stay at unit level
deliberately — the resolver is the single chokepoint for every label the
parser emits, and an end-to-end fixture would mean hand-crafting a
numbering.xml into a .docx zip for no extra coverage of this logic.

The resolution logic is exercised directly on hand-built dicts + <w:p>
elements — no numbering.xml crafting — so the tests target the merge/fallback
behaviour rather than the XML parsers.
"""

from __future__ import annotations

import tracemalloc
import zipfile
from unittest.mock import patch

import pytest
from lxml import etree

from lightrag.parser.docx.numbering_resolver import NumberingResolver
from lightrag.parser.docx.smart_heading.style_key import (
    CN_CHAPTER,
    CN_CLAUSE,
    CN_NUM,
    CN_PARENT_NUM,
    MULTI_LEVEL_NUM,
    classify_numbering,
)


pytestmark = pytest.mark.offline

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# One all-decimal abstractNum ("10"): ilvl i renders "1.1...."(i+1 components).
_LEVELS = {
    i: {
        "start": 1,
        "numFmt": "decimal",
        "lvlText": ".".join(f"%{j + 1}" for j in range(i + 1)),
        "isLgl": False,
    }
    for i in range(4)
}


def _bare_resolver(levels: dict, *, pstyle: dict | None = None) -> NumberingResolver:
    """A real ``__init__`` with the file parsers stubbed out, wired to one
    abstractNum "10" (numId "100") holding ``levels``.

    Going through ``__init__`` keeps every attribute the resolver declares,
    so a helper can never miss one the code under test reads.
    """
    with (
        patch.object(NumberingResolver, "_parse_numbering_xml"),
        patch.object(NumberingResolver, "_parse_styles_xml"),
    ):
        r = NumberingResolver("unused.docx", warnings={})
    r.abstract_nums = {"10": levels}
    r.abstract_pstyle = {"10": pstyle or {}}
    r.num_to_abstract = {"100": "10"}
    return r


def _resolver() -> NumberingResolver:
    """A resolver wired to a synthetic single-abstract numbering scheme.

    Style graph (numId 100 → abstract 10 wherever a numId is written):
      H4       numId=100, ilvl absent  → basedOn H4alt
      H4alt    numId=100, ilvl=3       → basedOn H1
      H1       numId=100, ilvl=0       → basedOn Normal
      PS       numId=100, ilvl absent  → basedOn Normal   (only pStyle-linked)
      PSChild  no numPr                → basedOn PS
      ListP    numId=100, ilvl absent  → basedOn Normal   (no ilvl anywhere)
      LvlOnly  ilvl=1 only             → basedOn H1
      LvlNoNum ilvl=2 only             → basedOn Normal   (no numId anywhere)
      Mid      ilvl=1 only             → basedOn H1
      Leaf     ilvl=2 only             → basedOn Mid
      LeafBare no numPr                → basedOn Mid
      BadLvl   malformed ilvl (stored as _INVALID_ILVL) → basedOn H1
    abstract 10 pStyle link: level 3 → style "PS".
    """
    r = _bare_resolver(dict(_LEVELS), pstyle={"PS": 3})
    r.style_numpr = {
        "H4": {"numId": "100", "ilvl": None},
        "H4alt": {"numId": "100", "ilvl": 3},
        "H1": {"numId": "100", "ilvl": 0},
        "PS": {"numId": "100", "ilvl": None},
        "ListP": {"numId": "100", "ilvl": None},
        "LvlOnly": {"numId": None, "ilvl": 1},
        "LvlNoNum": {"numId": None, "ilvl": 2},
        "Mid": {"numId": None, "ilvl": 1},
        "Leaf": {"numId": None, "ilvl": 2},
        "BadLvl": {"numId": None, "ilvl": -1},
    }
    r.style_based_on = {
        "H4": "H4alt",
        "H4alt": "H1",
        "H1": "Normal",
        "PS": "Normal",
        "PSChild": "PS",
        "ListP": "Normal",
        "LvlOnly": "H1",
        "LvlNoNum": "Normal",
        "Mid": "H1",
        "Leaf": "Mid",
        "LeafBare": "Mid",
        "BadLvl": "H1",
    }
    return r


def _para(*, style: str | None = None, num_id: str | None = None, ilvl=None):
    """Build a <w:p> with optional pStyle and a direct numPr.

    ``ilvl`` is only emitted when not None, so ``num_id`` set + ``ilvl=None``
    reproduces a direct numPr that carries numId but omits w:ilvl.
    """
    inner = []
    if style is not None:
        inner.append(f'<w:pStyle w:val="{style}"/>')
    if num_id is not None or ilvl is not None:
        numpr = []
        if ilvl is not None:
            numpr.append(f'<w:ilvl w:val="{ilvl}"/>')
        if num_id is not None:
            numpr.append(f'<w:numId w:val="{num_id}"/>')
        inner.append(f"<w:numPr>{''.join(numpr)}</w:numPr>")
    return etree.fromstring(
        f'<w:p xmlns:w="{W}"><w:pPr>{"".join(inner)}</w:pPr>'
        f"<w:r><w:t>x</w:t></w:r></w:p>"
    )


@pytest.mark.parametrize(
    ("style", "num_id", "ilvl", "expected"),
    [
        # H4's numPr omits ilvl; the explicit ilvl=3 comes from basedOn H4alt
        # (H4 is not in the pStyle map, so this isolates the basedOn path).
        pytest.param("H4", None, None, "1.1.1.1", id="a-basedon-chain-ilvl"),
        # No explicit ilvl anywhere in PS's chain: the pStyle link supplies it.
        # A ``_get_numbering_from_style`` that reported the missing ilvl as 0
        # instead of None would render "1" here.
        pytest.param("PS", None, None, "1.1.1.1", id="b-pstyle-link"),
        # The pStyle link matches through the paragraph style's basedOn chain.
        pytest.param("PSChild", None, None, "1.1.1.1", id="b-pstyle-link-basedon"),
        pytest.param("ListP", None, None, "1", id="c-default-zero"),
        # A direct numId without ilvl keeps the numId and borrows the chain's
        # ilvl: guards against calling the style fallback only when num_id is
        # None.
        pytest.param("H4alt", "100", None, "1.1.1.1", id="d-direct-numid-chain-ilvl"),
        # Explicit direct ilvl=0 is NOT "missing" — neither where it is parsed
        # nor where the style fallback fills a missing ilvl (`x or None` trap).
        pytest.param("H4alt", None, 0, "1", id="direct-ilvl-zero-kept"),
        # A paragraph may override only the list level and inherit numId from
        # its style; the direct level also beats an abstract pStyle link.
        pytest.param("H1", None, 2, "1.1.1", id="direct-ilvl-over-style-ilvl"),
        pytest.param("PS", None, 1, "1.1", id="direct-ilvl-over-pstyle-link"),
        pytest.param(None, None, 2, "", id="direct-ilvl-without-numid"),
        # A style that writes only ilvl lends it to a direct numId, and yields
        # no numbering without one.
        pytest.param("LvlNoNum", "100", None, "1.1.1", id="level-only-style-ilvl"),
        pytest.param("LvlNoNum", None, None, "", id="level-only-style-no-numid"),
        # The parent's ilvl=0 must not show through a malformed child's level,
        # unless the paragraph writes a valid level of its own.
        pytest.param("BadLvl", None, None, "", id="malformed-style-ilvl"),
        pytest.param("BadLvl", None, 1, "1.1", id="malformed-style-ilvl-direct"),
    ],
)
def test_get_label_resolves_numid_and_ilvl(style, num_id, ilvl, expected) -> None:
    assert _resolver().get_label(_para(style=style, num_id=num_id, ilvl=ilvl)) == (
        expected
    )


@pytest.mark.parametrize(
    ("styles", "expected"),
    [
        # Level-only child style keeps the parent's numId (Word: 1. a) b) 2.).
        (["H1", "LvlOnly", "LvlOnly", "H1"], ["1", "1.1", "1.2", "2"]),
        # Nearest explicit ilvl wins down a chain; a bare leaf inherits Mid's.
        (["H1", "Mid", "Leaf", "LeafBare"], ["1", "1.1", "1.1.1", "1.2"]),
    ],
)
def test_style_level_without_numid_inherits_parent_numid(styles, expected) -> None:
    r = _resolver()
    assert [r.get_label(_para(style=s)) for s in styles] == expected


def test_styles_xml_records_level_only_numpr_and_survives_malformed_ilvl(
    tmp_path,
) -> None:
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE

    from lightrag.parser.docx.numbering_resolver import _INVALID_ILVL

    def numpr(inner: str):
        return etree.fromstring(f'<w:numPr xmlns:w="{W}">{inner}</w:numPr>')

    doc = Document()
    # Order matters: the malformed style comes first, so a parse that aborted
    # on it would lose every style after it.
    for sid, inner in [
        ("BadLvl", '<w:ilvl w:val="x"/>'),
        ("LvlOnly", '<w:ilvl w:val="1"/>'),
        ("WithNum", '<w:numId w:val="7"/>'),
    ]:
        style = doc.styles.add_style(sid, WD_STYLE_TYPE.PARAGRAPH)
        style.element.get_or_add_pPr().append(numpr(inner))
    path = tmp_path / "styles.docx"
    doc.save(str(path))

    resolver = NumberingResolver(str(path))
    numpr_by_style = resolver.style_numpr
    assert numpr_by_style["BadLvl"] == {"numId": None, "ilvl": _INVALID_ILVL}
    assert numpr_by_style["LvlOnly"] == {"numId": None, "ilvl": 1}
    assert numpr_by_style["WithNum"] == {"numId": "7", "ilvl": None}
    # The label provenance is part of the read surface before any get_label
    # call: a consumer must see "no numbering here", not an AttributeError.
    assert resolver.last_label_format is None


# w:ilvl is defined for 0-8 (ECMA-376 ST_DecimalNumber). A crafted document
# can define a level at the same out-of-range ilvl in both numbering.xml and
# the paragraph's direct numPr, so the "ilvl not in levels" check alone would
# not catch it -- it would flow straight into range(ilvl). A non-integer ilvl
# yields no label by design: it must not fall back to the style's level (H1
# alone would render "1").
@pytest.mark.parametrize(
    ("ilvl", "num_id", "expected"),
    [(ilvl, num_id, "") for ilvl in (-1, 9, "x") for num_id in ("100", None)]
    + [(8, "100", "1.")],
)
def test_direct_ilvl_outside_ooxml_domain_yields_no_label(
    ilvl, num_id, expected
) -> None:
    r = _resolver()
    if isinstance(ilvl, int):
        r.abstract_nums["10"][ilvl] = {
            "start": 1,
            "numFmt": "decimal",
            "lvlText": "%1.",
            "isLgl": False,
        }
    assert r.get_label(_para(style="H1", num_id=num_id, ilvl=ilvl)) == expected


def _restart_lvl(ilvl: int, restart: str | None) -> str:
    """A decimal w:lvl whose template shows every level down to ``ilvl``."""
    text = ".".join(f"%{j + 1}" for j in range(ilvl + 1)) + "."
    restart_xml = "" if restart is None else f'<w:lvlRestart w:val="{restart}"/>'
    return (
        f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
        f'{restart_xml}<w:lvlText w:val="{text}"/></w:lvl>'
    )


_DEFAULT_RESTART = (
    "1.",
    "1.1.",
    "1.1.1.",
    "1.2.",
    "1.2.1.",
    "2.",
    "2.1.1.",
    "2.1.1.1.",
)
_NEVER_RESTART = ("1.", "1.1.", "1.1.1.", "1.2.", "1.2.2.", "2.", "2.1.3.", "2.1.3.1.")
_HIDDEN_LEVEL = ("1.", "1.1.", "", "1.2.", "", "2.", "", "2.1..1.")


# Expected labels are Word for Mac's rendering of the same lists.
@pytest.mark.parametrize(
    ("restart", "override", "expected"),
    [
        pytest.param(None, None, _DEFAULT_RESTART, id="absent-restarts-after-any"),
        pytest.param("0", None, _NEVER_RESTART, id="zero-never-restarts"),
        pytest.param(
            "1",
            None,
            ("1.", "1.1.", "1.1.1.", "1.2.", "1.2.2.", "2.", "2.1.1.", "2.1.1.1."),
            id="below-level-restarts-after-levels-1-to-n",
        ),
        pytest.param("2", None, _HIDDEN_LEVEL, id="naming-parent-hides-level"),
        pytest.param("3", None, _HIDDEN_LEVEL, id="naming-itself-hides-level"),
        pytest.param("4", None, _NEVER_RESTART, id="beyond-itself-never-restarts"),
        pytest.param("x", None, _DEFAULT_RESTART, id="non-integer-ignored"),
        pytest.param("-1", None, _DEFAULT_RESTART, id="negative-ignored"),
        pytest.param("0", "", _NEVER_RESTART, id="num-override-ignored"),
    ],
)
def test_lvl_restart_selects_which_higher_levels_reset(
    tmp_path, restart, override, expected
) -> None:
    # Read from a real numbering.xml so the w:lvlRestart parse is covered too.
    lvls = "".join(_restart_lvl(i, restart if i == 2 else None) for i in range(4))
    override_xml = (
        ""
        if override is None
        else '<w:lvlOverride w:ilvl="2">'
        + _restart_lvl(2, override or None)
        + "</w:lvlOverride>"
    )
    path = tmp_path / "restart.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "word/numbering.xml",
            f'<w:numbering xmlns:w="{W}"><w:abstractNum w:abstractNumId="1">'
            f'{lvls}</w:abstractNum><w:num w:numId="1">'
            f'<w:abstractNumId w:val="1"/>{override_xml}</w:num></w:numbering>',
        )
    r = NumberingResolver(str(path))

    sequence = (0, 1, 2, 1, 2, 0, 2, 3)
    labels = tuple(r.get_label(_para(num_id="1", ilvl=i)) for i in sequence)

    assert labels == expected


# ---------------------------------------------------------------------------
# numFmt rendering
# ---------------------------------------------------------------------------


def _fmt_resolver(num_fmt: str, lvl_text: str = "（%1）") -> NumberingResolver:
    """A resolver whose single abstract level uses ``num_fmt``."""
    return _bare_resolver(
        {0: {"start": 1, "numFmt": num_fmt, "lvlText": lvl_text, "isLgl": False}}
    )


def _label(r: NumberingResolver, count: int) -> str:
    r.counters["100"] = {0: count}
    return r._format_label("100", 0, r.abstract_nums["10"])


_LETTER_LABELS = {1: "a", 26: "z", 27: "aa", 28: "bb", 52: "zz", 53: "aaa", 78: "zzz"}


@pytest.mark.parametrize("num_fmt", ["lowerLetter", "upperLetter"])
@pytest.mark.parametrize("lvl_text", ["%1.", "(%1)", "%1)"])
def test_letter_labels_preserve_ordinals_after_first_alphabet(num_fmt, lvl_text):
    """Every label of the 1-78 domain classifies back to its own count — the
    repeated-letter runs that look Roman (ii, vv, xx) included."""
    resolver = _fmt_resolver(num_fmt, lvl_text)
    labels = {}
    mismatches = []
    for count in range(1, 79):
        label = resolver.get_label(_para(num_id="100", ilvl=0))
        labels[count] = label
        match = classify_numbering(
            f"{label} Heading", numbering_format=resolver.last_label_format
        )
        ordinal = None if match is None else match.ordinal
        if ordinal != count:
            mismatches.append((count, label, ordinal))
    assert mismatches == []

    def letters(text: str) -> str:
        return text.upper() if num_fmt == "upperLetter" else text

    assert {count: labels[count] for count in _LETTER_LABELS} == {
        count: lvl_text.replace("%1", letters(text))
        for count, text in _LETTER_LABELS.items()
    }


@pytest.mark.parametrize(
    ("count", "override"),
    [
        pytest.param(2147483647, False, id="abstract-start-int32-max"),
        pytest.param(79, True, id="start-override"),
    ],
)
def test_letter_start_falls_back_before_allocating(count, override):
    """An untrusted w:start / w:startOverride can be a 32-bit integer: it falls
    back to decimal AND is recorded, without allocating a label proportional to
    it (int32 max would be an ~80 MB repeated-letter string)."""
    resolver = _fmt_resolver("lowerLetter", "%1.")
    if override:
        resolver.start_overrides = {"100": {0: count}}
    else:
        resolver.abstract_nums["10"][0]["start"] = count
    tracemalloc.start()
    try:
        label = resolver.get_label(_para(num_id="100", ilvl=0))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert label == f"{count}."
    assert peak < 1_000_000
    assert resolver.out_of_range_formats == {"lowerLetter"}
    assert resolver._warnings == {"numbering_out_of_range_formats": 1}


def test_read_pass_retains_letter_provenance_and_clears_it_on_plain_text():
    from docx import Document

    from lightrag.parser.docx.parse_document import _read_document_records
    from lightrag.parser.docx.smart_heading.features import StyleAttributes

    doc = Document()
    para = doc.add_paragraph("Heading")
    para._p.get_or_add_pPr().append(
        _para(num_id="100", ilvl=0).find(f"{{{W}}}pPr/{{{W}}}numPr")
    )
    doc.add_paragraph("II. Typed Roman heading")
    resolver = _fmt_resolver("lowerLetter", "%1.")
    resolver.abstract_nums["10"][0]["start"] = 35
    records = _read_document_records(
        doc, resolver, {}, None, {}, style_attributes=StyleAttributes()
    )
    assert records[0].text == "ii. Heading"
    assert records[0].numbering_format == "lowerLetter"
    assert records[1].numbering_format is None


def _cross_level_resolver(
    parent_fmt: str, parent_start: int, child_fmt: str, lvl_text: str
):
    """A two-level abstractNum whose ilvl-1 template is `lvl_text`."""
    return _bare_resolver(
        {
            0: {
                "start": parent_start,
                "numFmt": parent_fmt,
                "lvlText": "%1.",
                "isLgl": False,
            },
            1: {"start": 35, "numFmt": child_fmt, "lvlText": lvl_text, "isLgl": False},
        }
    )


@pytest.mark.parametrize(
    ("parent_fmt", "parent_start", "child_fmt", "lvl_text", "label", "classified"),
    [
        # Child is alphabetic but its template renders the Roman parent: the
        # visible "ii" is Roman 2, NOT the alphabetic 35 the child would give.
        pytest.param(
            "lowerRoman",
            2,
            "lowerLetter",
            "%1.",
            "ii.",
            ("RomanNum", 2),
            id="ancestor-only-roman",
        ),
        # The inverse: a decimal child rendering its lowerLetter parent, seeded
        # to 35, which renders "ii" alphabetically.
        pytest.param(
            "lowerLetter",
            35,
            "decimal",
            "%1.",
            "ii.",
            ("EnAlpha", 35),
            id="ancestor-only-letter",
        ),
        # With "%1.%2." the leading token comes from level 0, so "current
        # level" and "first placeholder" differ even though both render.
        pytest.param(
            "lowerLetter",
            27,
            "decimal",
            "%1.%2.",
            "aa.35.",
            ("EnAlpha", 27),
            id="multi-level-first-placeholder",
        ),
    ],
)
def test_provenance_follows_the_leading_placeholder_not_the_current_level(
    parent_fmt, parent_start, child_fmt, lvl_text, label, classified
) -> None:
    """The classifier reads the label's LEADING token, so the provenance must
    name the placeholder that produced it. Taking the current level's numFmt
    instead makes a Roman-looking token classify as its own inverse.
    """
    r = _cross_level_resolver(parent_fmt, parent_start, child_fmt, lvl_text)
    assert r.get_label(_para(num_id="100", ilvl=1)) == label
    assert r.last_label_format == parent_fmt
    cls = classify_numbering(f"{label} Heading", numbering_format=r.last_label_format)
    assert (cls.style_key, cls.ordinal) == classified


def test_provenance_skips_placeholders_that_render_nothing() -> None:
    """A `none` level occupies a template slot but contributes no token.

    Picking the leftmost SUBSTITUTED placeholder is not enough: with
    lvlText "%1%2." and a numFmt "none" level 0, level 0 wins on position
    while rendering "". The visible leading token comes from level 1, so
    attributing the label to "none" drops the alpha provenance and sends
    "ii" back to the Roman branch.
    """
    r = _bare_resolver(
        {
            0: {"start": 1, "numFmt": "none", "lvlText": "%1", "isLgl": False},
            1: {
                "start": 35,
                "numFmt": "lowerLetter",
                "lvlText": "%1%2.",
                "isLgl": False,
            },
        }
    )
    label = r.get_label(_para(num_id="100", ilvl=1))

    assert label == "ii."
    assert r.last_label_format == "lowerLetter"
    cls = classify_numbering(f"{label} Heading", numbering_format=r.last_label_format)
    assert (cls.style_key, cls.ordinal) == ("EnAlpha", 35)


def test_provenance_is_none_when_nothing_renders() -> None:
    """An all-empty render has no token to attribute a format to."""
    r = _fmt_resolver("none", "%1")
    assert r.get_label(_para(num_id="100", ilvl=0)) == ""
    assert r.last_label_format is None


# The counting families all render 一/二/十/十一/… — [MS-DOCX] gives
# japaneseCounting as 一,二,三 and chineseCounting / taiwaneseCounting as
# 一 (1) / 十 (10). Chinese-locale Word writes 一二三 auto-numbering as
# japaneseCounting, the value that made test21 emit （1） instead of （一）.
_COUNTING_FORMATS = (
    "japaneseCounting",
    "chineseCounting",
    "taiwaneseCounting",
    "chineseCountingThousand",
)


# All four counting families convert through the same ``_to_chinese``, so its
# branches are swept on japaneseCounting and each other family keeps 10, the
# value that tells positional counting from digit-by-digit.
@pytest.mark.parametrize(
    ("num_fmt", "count", "expected"),
    [
        ("japaneseCounting", count, expected)
        for count, expected in (
            (2, "二"),
            (10, "十"),
            (11, "十一"),
            (20, "二十"),
            (99, "九十九"),
        )
    ]
    + [
        (num_fmt, 10, "十")
        for num_fmt in _COUNTING_FORMATS
        if num_fmt != "japaneseCounting"
    ]
    # ideographDigital is NOT a counting system: per [MS-DOCX] 1/10/100 are
    # U+4E00 / U+4E00U+3007 / U+4E00U+3007U+3007, and it has no upper limit.
    + [
        ("ideographDigital", count, expected)
        for count, expected in ((10, "一〇"), (99, "九九"), (100, "一〇〇"))
    ]
    # koreanDigital2 is the same digit-by-digit scheme with 零 as its zero:
    # per [MS-DOCX] 1 / 10 / 100 are 一 / 一零 / 一零零.
    + [
        ("koreanDigital2", count, expected)
        for count, expected in ((10, "一零"), (99, "九九"), (100, "一零零"))
    ]
    # Korean outlines (1. / 가. / 1) / 가) / (1) / (가) / ①) put a ganada
    # level under each decimal one, so the decimal fallback rendered 가. as
    # 1., the label of its parent level. ganada and chosung share
    # ``_to_hangul_cycle``: ganada keeps 14 (하) and 15, where Word restarts
    # at 가 instead of repeating (가가) per [MS-OI29500] 17.18.59 notes r / u;
    # chosung keeps 15. ① is pinned by its row in
    # test_count_past_a_limited_domain_is_recorded.
    + [("ganada", 14, "하"), ("ganada", 15, "가"), ("chosung", 15, "ㄱ")]
    # decimalEnclosedCircleChinese: Word draws ①-⑩ and then decimal
    # ([MS-OI29500] 17.18.59 note s), so 11 renders "11" WITHOUT a diagnostic.
    + [
        ("decimalEnclosedCircleChinese", 10, "⑩"),
        ("decimalEnclosedCircleChinese", 11, "11"),
    ],
)
def test_cjk_formats_render_in_domain_without_diagnostics(
    num_fmt, count, expected
) -> None:
    """Regression: `numFmt="japaneseCounting"` + `lvlText="（%1）"` used to fall
    through to the decimal default and emit （1） where Word shows （一）."""
    r = _fmt_resolver(num_fmt)
    assert _label(r, count) == f"（{expected}）"
    assert r.unsupported_formats == set()
    assert r.out_of_range_formats == set()
    assert r._warnings == {}


@pytest.mark.parametrize("num_fmt", ["ideographDigital", "koreanDigital2"])
@pytest.mark.parametrize(
    ("lvl_text", "style_key"),
    [
        ("%1.", CN_NUM),
        ("（%1）", CN_PARENT_NUM),
        ("%1)", CN_PARENT_NUM),
        ("第%1章", CN_CHAPTER),
        ("第%1条", CN_CLAUSE),
    ],
    ids=["single", "double-paren", "single-paren", "chapter", "clause"],
)
@pytest.mark.parametrize("count", [1, 10, 11, 100])
def test_digit_by_digit_labels_classify_back_to_their_count(
    num_fmt, lvl_text, style_key, count
) -> None:
    """The resolver's digit-by-digit render must classify to the same count.

    `NumberingResolver` emits the label and `classify_numbering` consumes it;
    together they must preserve the ordinal across every recognised template,
    or item 10 restarts the heading series at 一.

    Extends test_cjk_formats_render_in_domain_without_diagnostics, which stops
    at the rendered string, by running that string through the classifier.
    """
    r = _fmt_resolver(num_fmt, lvl_text)
    label = _label(r, count)
    assert r.last_label_format == num_fmt
    cls = classify_numbering(f"{label} 标题", numbering_format=r.last_label_format)
    assert cls is not None, f"unclassified {label!r} under {num_fmt}"
    assert cls.style_key == style_key
    assert cls.ordinal == count


@pytest.mark.parametrize("num_fmt", ["ideographDigital", "koreanDigital2"])
def test_digit_by_digit_multilevel_label_keeps_its_level(num_fmt) -> None:
    """Both leading levels are digit-by-digit: `%1.%2.` must stay multi-level.

    Without decoding, the second component is not a digit and the label
    collapses to a single CnNum, losing the nesting level.

    Extends test_provenance_follows_the_leading_placeholder_not_the_current_level,
    whose multi-level case uses a letter child and decimal parent.
    """
    r = _bare_resolver(
        {
            0: {"start": 10, "numFmt": num_fmt, "lvlText": "%1.", "isLgl": False},
            1: {"start": 1, "numFmt": num_fmt, "lvlText": "%1.%2.", "isLgl": False},
        }
    )
    label = r.get_label(_para(num_id="100", ilvl=1))
    expected = "一〇.一." if num_fmt == "ideographDigital" else "一零.一."
    assert label == expected
    cls = classify_numbering(f"{label} 标题", numbering_format=r.last_label_format)
    assert cls is not None
    assert (cls.style_key, cls.raw_level, cls.top_ordinal) == (
        MULTI_LEVEL_NUM,
        2,
        10,
    )


def _warning_count(records) -> int:
    return sum(r.levelname == "WARNING" for r in records)


def test_unknown_format_degrades_to_decimal_but_is_reported(
    lightrag_log_records,
) -> None:
    """An unknown numFmt is a legitimate OOXML value we do not implement, so the
    label still degrades to decimal — but it is recorded instead of silently
    producing a plausible-looking wrong label."""
    r = _fmt_resolver("koreanCounting")
    assert _label(r, 1) == "（1）"
    assert r.unsupported_formats == {"koreanCounting"}
    assert r._warnings == {"numbering_unsupported_formats": 1}
    # Re-hitting the same format neither re-warns nor double-counts.
    assert _label(r, 2) == "（2）"
    assert r._warnings == {"numbering_unsupported_formats": 1}
    assert _warning_count(lightrag_log_records) == 1
    # A second unknown format bumps the count to the number of DISTINCT values.
    r.abstract_nums["10"][0]["numFmt"] = "thaiCounting"
    assert _label(r, 3) == "（3）"
    assert r.unsupported_formats == {"koreanCounting", "thaiCounting"}
    assert r._warnings == {"numbering_unsupported_formats": 2}
    # An unmapped format is NOT also reported as out-of-range: the two branches
    # are mutually exclusive (no converter at all vs. a converter with a domain).
    assert r.out_of_range_formats == set()


# One row per LIMITED_DOMAIN_FORMATS entry, as literals so that dropping an
# entry from the table goes red instead of dropping its row.
@pytest.mark.parametrize(
    ("num_fmt", "limit", "last"),
    [
        ("lowerLetter", 78, "zzz"),
        ("upperLetter", 78, "ZZZ"),
        # Regression for #3934: ``_to_roman`` already degraded at 4000, but the
        # Roman formats were missing from the table, so the fallback was silent.
        ("lowerRoman", 3999, "mmmcmxcix"),
        ("upperRoman", 3999, "MMMCMXCIX"),
        # Regression for #3934: ``(n - 1) % 10`` made item 11 render 甲 like
        # item 1.
        ("ideographTraditional", 10, "癸"),
        ("decimalEnclosedCircle", 20, "⑳"),
    ]
    + [(num_fmt, 99, "九十九") for num_fmt in _COUNTING_FORMATS],
)
def test_count_past_a_limited_domain_is_recorded(num_fmt, limit, last) -> None:
    """Past its limit a converter degrades to the decimal string.

    That degradation is legible (nobody reads `100` as a Chinese numeral,
    unlike `1` passing for `一`), so it is not corrected here — the counting
    families do NOT share one rendering past 99 and no corpus document reaches
    it. It IS recorded, so a real document that gets there becomes findable
    evidence.
    """
    r = _fmt_resolver(num_fmt, "%1")
    assert _label(r, limit) == last  # in domain: nothing recorded
    assert r.out_of_range_formats == set()
    assert r._warnings == {}

    assert _label(r, limit + 1) == str(limit + 1)
    assert r.out_of_range_formats == {num_fmt}
    assert r._warnings == {"numbering_out_of_range_formats": 1}
    # The format stays supported — nothing lands in the unsupported ledger.
    assert r.unsupported_formats == set()


def test_out_of_range_ledger_counts_each_distinct_format_once(
    lightrag_log_records,
) -> None:
    """The counter is the number of DISTINCT formats, like its unsupported twin."""
    r = _fmt_resolver("chineseCounting")
    assert _label(r, 100) == "（100）"
    # Re-hitting the same format neither re-warns nor double-counts.
    assert _label(r, 101) == "（101）"
    assert r._warnings == {"numbering_out_of_range_formats": 1}
    assert _warning_count(lightrag_log_records) == 1
    r.abstract_nums["10"][0]["numFmt"] = "japaneseCounting"
    assert _label(r, 100) == "（100）"
    assert r.out_of_range_formats == {"chineseCounting", "japaneseCounting"}
    assert r._warnings == {"numbering_out_of_range_formats": 2}


def test_ideograph_traditional_renders_the_ten_stems() -> None:
    r = _fmt_resolver("ideographTraditional", "%1")
    assert [_label(r, n) for n in range(1, 11)] == list("甲乙丙丁戊己庚辛壬癸")
    assert r.out_of_range_formats == set()


# The out-of-range check is one ``count < 1`` test shared by every format, so
# every format is checked at 0 and the first one also at -1.
@pytest.mark.parametrize(
    ("num_fmt", "count"),
    [(num_fmt, 0) for num_fmt in sorted(NumberingResolver.POSITIVE_DOMAIN_FORMATS)]
    + [(sorted(NumberingResolver.POSITIVE_DOMAIN_FORMATS)[0], -1)],
)
def test_non_positive_counts_are_recorded_for_every_positive_domain_format(
    num_fmt, count
) -> None:
    """A counter below 1 is as far outside a converter's domain as one above its
    limit, and reaches the resolver the same way — an untrusted w:start /
    w:startOverride. Every converter already degrades to decimal there; this
    pins that the event is also RECORDED, which is the whole point of the
    limited-domain table.
    """
    r = _fmt_resolver(num_fmt, "%1")
    assert _label(r, count) == str(count)
    assert r.out_of_range_formats == {num_fmt}
    assert r._warnings == {"numbering_out_of_range_formats": 1}
    # Still a supported format — nothing lands in the unsupported ledger.
    assert r.unsupported_formats == set()


@pytest.mark.parametrize(
    ("num_fmt", "rendered"), [("decimal", "0"), ("bullet", "•"), ("none", "")]
)
def test_formats_without_a_domain_render_zero_and_stay_unrecorded(
    num_fmt, rendered
) -> None:
    """decimal / bullet / none have no domain to fall out of: what they render at
    0 is what Word renders, not a degradation, so warning about it would be
    noise."""
    r = _fmt_resolver(num_fmt, "%1")
    assert _label(r, 0) == rendered
    assert r.out_of_range_formats == set()
    assert r._warnings == {}


def test_only_decimal_bullet_none_are_outside_the_positive_domain() -> None:
    """POSITIVE_DOMAIN_FORMATS is derived by exclusion; a converter added to the
    exclusion must be one that genuinely renders 0, so the list is pinned."""
    excluded = set(NumberingResolver.FORMAT_CONVERTERS) - set(
        NumberingResolver.POSITIVE_DOMAIN_FORMATS
    )
    assert excluded == {"decimal", "bullet", "none"}
