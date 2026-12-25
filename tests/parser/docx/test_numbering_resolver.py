"""Unit tests for NumberingResolver ilvl resolution and numFmt rendering.

Covers the ilvl-resolution priority when a paragraph's numPr omits w:ilvl:
(a) explicit ilvl inherited through the style basedOn chain, (b) the
abstractNum per-level w:pStyle link, (c) default 0, plus the direct-numPr
edge cases: (d) direct numId without ilvl still borrows the chain ilvl, and
an explicit direct ilvl=0 is preserved (NOT treated as missing).

Also covers numFmt rendering: the CJK counting families, the digit-by-digit
``ideographDigital`` family (which must NOT reuse the counting converter), the
Korean ganada / chosung / enclosed-circle / counting / digital / legal
formats, and the unknown-format and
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
from lightrag.parser.docx.smart_heading.style_key import classify_numbering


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


def _lvl(ilvl: int, num_fmt: str, text: str) -> str:
    return (
        f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="1"/><w:numFmt w:val="{num_fmt}"/>'
        f'<w:lvlText w:val="{text}"/></w:lvl>'
    )


_LISTS = _lvl(0, "decimal", "Article %1.") + _lvl(1, "decimal", "%1.%2")


@pytest.mark.parametrize(
    ("link", "override", "expected"),
    [
        pytest.param(
            "<w:numStyleLink w:val='Outline'/>",
            "",
            ("Article 1.", "1.1", "Article 2."),
            id="linked-list-style",
        ),
        pytest.param(
            "<w:numStyleLink w:val='Derived'/>",
            "",
            ("Article 1.", "1.1", "Article 2."),
            id="linked-list-style-inherits-num",
        ),
        pytest.param(
            "<w:numStyleLink w:val='Missing'/>", "", ("", "", ""), id="unknown-style"
        ),
        pytest.param(
            _LISTS,
            _lvl(0, "upperLetter", "Appendix %1:"),
            ("Appendix A:", "A.1", "Appendix B:"),
            id="level-redefined-by-num",
        ),
        pytest.param(
            "<w:numStyleLink w:val='Outline'/>",
            _lvl(0, "upperLetter", "Appendix %1:"),
            ("Appendix A:", "A.1", "Appendix B:"),
            id="linked-list-style-with-redefined-level",
        ),
    ],
)
def test_levels_defined_outside_the_abstract_num(
    tmp_path, link, override, expected
) -> None:
    # numId 1 is the list style "Outline", which "Derived" is based on; numId 2
    # is the list under test.
    if override:
        override = f'<w:lvlOverride w:ilvl="0">{override}</w:lvlOverride>'
    path = tmp_path / "levels.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "word/numbering.xml",
            f'<w:numbering xmlns:w="{W}"><w:abstractNum w:abstractNumId="1">'
            f'<w:styleLink w:val="Outline"/>{_LISTS}</w:abstractNum>'
            f'<w:abstractNum w:abstractNumId="2">{link}</w:abstractNum>'
            '<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>'
            f'<w:num w:numId="2"><w:abstractNumId w:val="2"/>{override}</w:num>'
            "</w:numbering>",
        )
        zf.writestr(
            "word/styles.xml",
            f'<w:styles xmlns:w="{W}"><w:style w:type="numbering" w:styleId="Outline">'
            '<w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr></w:style>'
            '<w:style w:type="numbering" w:styleId="Derived">'
            '<w:basedOn w:val="Outline"/></w:style></w:styles>',
        )
    r = NumberingResolver(str(path))

    labels = tuple(r.get_label(_para(num_id="2", ilvl=i)) for i in (0, 1, 0))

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


@pytest.mark.parametrize(
    ("num_fmt", "start", "text", "shadow_label"),
    [
        pytest.param("lowerLetter", 35, "ii. Heading", None, id="letter"),
        # A SHADOW_DECIMAL_FORMATS label keeps Word's text and also carries
        # the decimal rendering the smart pass reads.
        pytest.param("koreanCounting", 11, "십일. Heading", "11.", id="shadow"),
    ],
)
def test_read_pass_retains_letter_provenance_and_clears_it_on_plain_text(
    num_fmt, start, text, shadow_label
):
    from docx import Document

    from lightrag.parser.docx.parse_document import _read_document_records
    from lightrag.parser.docx.smart_heading.features import StyleAttributes

    doc = Document()
    para = doc.add_paragraph("Heading")
    para._p.get_or_add_pPr().append(
        _para(num_id="100", ilvl=0).find(f"{{{W}}}pPr/{{{W}}}numPr")
    )
    doc.add_paragraph("II. Typed Roman heading")
    resolver = _fmt_resolver(num_fmt, "%1.")
    resolver.abstract_nums["10"][0]["start"] = start
    records = _read_document_records(
        doc, resolver, {}, None, {}, style_attributes=StyleAttributes()
    )
    assert records[0].text == text
    assert records[0].numbering_format == num_fmt
    assert records[0].shadow_label == shadow_label
    assert records[1].numbering_format is None
    assert records[1].shadow_label is None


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


@pytest.mark.parametrize(
    ("fmts", "starts", "lvl_text", "label", "shadow", "classified"),
    [
        # Each row is a template the heading classifier misread or skipped
        # when it read Word's Korean label (positional 一一, compound 1.일,
        # unit-bearing 第一零章); the shadow classifies as the decimal
        # fallback did before these formats were mapped.
        pytest.param(
            ("koreanDigital2", "decimal"),
            (11, 1),
            "%1.",
            "一一.",
            "11.",
            ("EnNum", 11),
            id="single-digit-by-digit",
        ),
        # Full-width digits read as decimal, as before the format rendered.
        pytest.param(
            ("decimalFullWidth",),
            (12,),
            "（%1）",
            "（１２）",
            "（12）",
            ("EnDoubleParen", 12),
            id="single-full-width",
        ),
        pytest.param(
            ("decimal", "koreanCounting"),
            (1, 2),
            "%1.%2",
            "1.이",
            "1.2",
            ("MultiLevelNum", None),
            id="compound-decimal-parent",
        ),
        pytest.param(
            ("koreanLegal", "decimal"),
            (1, 2),
            "%1.%2.",
            "하나.2.",
            "1.2.",
            ("MultiLevelNum", None),
            id="compound-shadowed-parent",
        ),
        pytest.param(
            ("koreanDigital2", "koreanLegal"),
            (10, 1),
            "第%1章",
            "第一零章",
            "第10章",
            ("CnChapter", 10),
            id="unit-bearing",
        ),
        # Only shadowed placeholders change: a leading letter keeps its text,
        # because 2.10 would rank above a parent labelled b.
        pytest.param(
            ("lowerLetter", "koreanDigital"),
            (2, 10),
            "%1.%2",
            "b.일영",
            "b.10",
            ("EnAlpha", 2),
            id="leading-token-not-shadowed",
        ),
        # A compound label that leads with a number shadows every
        # placeholder in decimal: it cannot collide with its parent, and
        # Word's 1.나 / 1.b otherwise read as the parent's own label.
        pytest.param(
            ("decimal", "ganada"),
            (1, 2),
            "%1.%2",
            "1.나",
            "1.2",
            ("MultiLevelNum", None),
            id="compound-hangul-letter-child",
        ),
        pytest.param(
            ("decimal", "lowerLetter"),
            (1, 2),
            "%1.%2.",
            "1.b.",
            "1.2.",
            ("MultiLevelNum", None),
            id="compound-latin-letter-child",
        ),
        pytest.param(
            ("koreanDigital", "lowerLetter"),
            (1, 2),
            "%1.%2",
            "일.b",
            "1.2",
            ("MultiLevelNum", None),
            id="compound-shadowed-number-parent",
        ),
        # A zero-padded parent leads with a number too: 01.b is not 01.
        pytest.param(
            ("decimalZero", "lowerLetter"),
            (1, 2),
            "%1.%2.",
            "01.b.",
            "1.2.",
            ("MultiLevelNum", None),
            id="compound-zero-padded-parent",
        ),
        # A hidden level renders empty in the shadow as in Word's label.
        pytest.param(
            ("hidden", "koreanCounting"),
            (1, 2),
            "%1%2.",
            "이.",
            "2.",
            ("EnNum", 2),
            id="hidden-parent",
        ),
        # No shadowed placeholder: no shadow at all.
        pytest.param(
            ("decimal", "decimal"), (1, 2), "%1.%2", "1.2", None, None, id="no-shadow"
        ),
        pytest.param(
            ("decimal", "lowerLetter"),
            (1, 2),
            "%2.",
            "b.",
            None,
            None,
            id="single-letter",
        ),
        # Only placeholders that render count toward a compound: a hidden or
        # "none" middle level leaves 1..b, and a level the abstractNum does
        # not define leaves its placeholder as literal text.
        pytest.param(
            ("decimal", "hidden", "lowerLetter"),
            (1, 1, 2),
            "%1.%2.%3",
            "1..b",
            None,
            None,
            id="compound-hidden-middle",
        ),
        pytest.param(
            ("decimal", "none", "lowerLetter"),
            (1, 1, 2),
            "%1.%2.%3",
            "1..b",
            None,
            None,
            id="compound-empty-middle",
        ),
        pytest.param(
            ("missing", "lowerLetter"),
            (1, 2),
            "%1.%2",
            "%1.b",
            None,
            None,
            id="compound-undefined-level",
        ),
        # isLgl renders the Roman ancestor in decimal, but its own label
        # stays I., which 1.2 would rank above.
        pytest.param(
            ("upperRoman", "lgl:lowerLetter"),
            (1, 2),
            "%1.%2",
            "1.b",
            None,
            None,
            id="compound-legal-numbering-roman-parent",
        ),
        # A level in between must label itself with the compound's prefix:
        # 1.A under 1., not a. whose child 1.1.1 would rank above it.
        pytest.param(
            ("decimal", "upperLetter", "lowerLetter"),
            (1, 1, 2),
            ("%1.", "%1.%2", "%1.%2.%3"),
            "1.A.b",
            "1.1.2",
            ("MultiLevelNum", None),
            id="compound-under-compound-parent",
        ),
        pytest.param(
            ("decimal", "lowerLetter", "lowerRoman"),
            (1, 1, 2),
            "%1.%2.%3",
            "1.a.ii",
            None,
            None,
            id="compound-under-single-letter-parent",
        ),
        # So must a level the template skips, in between or above, and the
        # first level must read as a class 1.2 nests under: (1) is none.
        pytest.param(
            ("decimal", "lowerLetter", "lowerRoman"),
            (1, 1, 2),
            "%1.%3",
            "1.ii",
            None,
            None,
            id="compound-skips-parent-level",
        ),
        pytest.param(
            ("upperLetter", "decimal", "lowerLetter"),
            (1, 1, 2),
            ("%1.", "%2.", "%2.%3"),
            "1.b",
            None,
            None,
            id="compound-skips-outer-level",
        ),
        pytest.param(
            ("decimal", "lowerLetter"),
            (1, 2),
            ("(%1)", "%1.%2"),
            "1.b",
            None,
            None,
            id="compound-under-parenthesized-parent",
        ),
        # Only a dotted compound: 一、二 in decimal would read as EnNum 1.
        pytest.param(
            ("chineseCounting", "chineseCounting"),
            (1, 2),
            "%1、%2",
            "一、二",
            None,
            None,
            id="compound-not-dotted",
        ),
        # A dotted Hangul letter label reads as lowerLetter.
        pytest.param(
            ("decimal", "ganada"),
            (1, 3),
            "%2.",
            "다.",
            "c.",
            ("EnAlpha", 3),
            id="letter-dotted",
        ),
        # Parenthesized Hangul letters read as Latin ones; series grouping
        # keeps them apart from 1) and (1).
        pytest.param(
            ("decimal", "ganada"),
            (1, 1),
            "%2)",
            "가)",
            "a)",
            ("EnSingleParen", 1),
            id="letter-paren",
        ),
        pytest.param(
            ("decimal", "chosung"),
            (1, 2),
            "(%2)",
            "(ㄴ)",
            "(b)",
            ("EnDoubleParen", 2),
            id="letter-double-paren",
        ),
        # Any other form keeps Word's label: 가、 is no Korean outline form.
        pytest.param(
            ("decimal", "ganada"),
            (1, 1),
            "%2、",
            "가、",
            None,
            None,
            id="letter-other-form",
        ),
        # Past lowerLetter's 78 the shadow would degrade to decimal "79.".
        pytest.param(
            ("decimal", "chosung"),
            (1, 79),
            "%2.",
            "ㅈ.",
            None,
            None,
            id="letter-past-domain",
        ),
    ],
)
def test_shadow_label_classifies_like_the_decimal_fallback(
    fmts, starts, lvl_text, label, shadow, classified
) -> None:
    """Shadowed placeholders render Word's label for the text and the
    smart pass's rendering beside it: decimal for SHADOW_DECIMAL_FORMATS
    across every template shape, lowerLetter for a SHADOW_LETTER_FORMATS
    label of the forms %N. / %N) / (%N) only, and decimal for every placeholder of a
    compound label that leads with a numbered level and has any non-decimal
    one. The carried numFmt stays the label's own, as it was when these
    rendered decimal. A "lgl:" prefix marks the level as w:isLgl; a tuple
    of templates gives every level's own, where the default is "%N."."""
    last = len(fmts) - 1
    if isinstance(lvl_text, str):
        lvl_text = (*(f"%{i + 1}." for i in range(last)), lvl_text)
    lgl = [fmt.startswith("lgl:") for fmt in fmts]
    fmts = [fmt.removeprefix("lgl:") for fmt in fmts]
    levels = {
        i: {
            "start": start,
            "numFmt": "decimal" if fmt == "hidden" else fmt,
            "hidden": fmt == "hidden",
            "lvlText": lvl_text[i],
            "isLgl": lgl[i],
        }
        for i, (fmt, start) in enumerate(zip(fmts, starts))
        if fmt != "missing"
    }
    r = _bare_resolver(levels)
    for i in range(last):
        if i in levels:
            r.get_label(_para(num_id="100", ilvl=i))
    assert r.get_label(_para(num_id="100", ilvl=last)) == label
    assert r.last_shadow_label == shadow
    if shadow is None:
        return
    cls = classify_numbering(f"{shadow} Heading", numbering_format=r.last_label_format)
    assert (cls.style_key, cls.ordinal) == classified


def test_letter_shadow_source_names_the_shadowed_list_level() -> None:
    """The letter series a label joins is the list level of the placeholder
    it renders, not the paragraph's own level: an ilvl-1 "%1." label is
    level 0's series. Other labels carry no source."""
    levels = {
        0: {"start": 1, "numFmt": "ganada", "lvlText": "%1.", "isLgl": False},
        1: {"start": 1, "numFmt": "ganada", "lvlText": "%2.", "isLgl": False},
        2: {"start": 1, "numFmt": "ganada", "lvlText": "%1.", "isLgl": False},
        3: {"start": 1, "numFmt": "decimal", "lvlText": "%4.", "isLgl": False},
    }
    r = _bare_resolver(levels)
    sources = []
    for ilvl in (0, 1, 2, 3):
        r.get_label(_para(num_id="100", ilvl=ilvl))
        sources.append(r.last_letter_shadow_source)
    r.get_label(_para())

    assert sources == [("10", 0), ("10", 1), ("10", 0), None]
    assert r.last_letter_shadow_source is None


def test_compound_shadow_reports_list_level_and_plain_shadow() -> None:
    """Every numbered paragraph names its own list level, also when its
    label renders empty (a hidden level, numFmt none); a compound shadow is
    flagged and carries the shadow the label has without it, which is what
    the caller falls back to. A label whose plain shadow is already all
    decimal (일.일) is no compound. A paragraph with no label resets all
    three. A numId that continues another's counters numbers in that one's
    list; after a break (a table) a numId of the same abstractNum starts a
    list of its own."""
    levels = {
        0: {"start": 1, "numFmt": "koreanDigital", "lvlText": "%1.", "isLgl": False},
        1: {"start": 1, "numFmt": "ganada", "lvlText": "%1.%2", "isLgl": False},
        2: {"start": 1, "numFmt": "decimal", "lvlText": "%1.%2.%3", "isLgl": False},
    }
    r = _bare_resolver(levels)
    seen = []
    for ilvl in (0, 1, 2):
        label = r.get_label(_para(num_id="100", ilvl=ilvl))
        seen.append(
            (
                label,
                r.last_list_level,
                r.last_shadow_label,
                r.last_shadow_is_compound,
                r.last_plain_shadow_label,
            )
        )
    r.get_label(_para())

    assert seen == [
        ("일.", ("100", 0), "1.", False, None),
        ("일.가", ("100", 1), "1.1", True, "1.가"),
        ("일.가.1", ("100", 2), "1.1.1", True, "1.가.1"),
    ]
    assert (
        r.last_list_level,
        r.last_shadow_is_compound,
        r.last_plain_shadow_label,
    ) == (None, False, None)

    counting = _bare_resolver(
        {
            0: {
                "start": 1,
                "numFmt": "koreanDigital",
                "lvlText": "%1.",
                "isLgl": False,
            },
            1: {
                "start": 1,
                "numFmt": "koreanDigital",
                "lvlText": "%1.%2",
                "isLgl": False,
            },
        }
    )
    counting.get_label(_para(num_id="100", ilvl=0))
    assert (
        counting.get_label(_para(num_id="100", ilvl=1)),
        counting.last_shadow_label,
        counting.last_shadow_is_compound,
        counting.last_plain_shadow_label,
    ) == ("일.일", "1.1", False, None)

    r.num_to_abstract.update({"200": "10", "300": "10"})
    r.reset_tracking_state()
    lists = []
    for num_id in ("200", "300"):  # 300 continues 200
        r.get_label(_para(num_id=num_id, ilvl=0))
        lists.append(r.last_list_level)
    r.reset_tracking_state()
    r.get_label(_para(num_id="100", ilvl=0))
    lists.append(r.last_list_level)
    assert lists == [("200", 0), ("200", 0), ("100", 0)]

    blank = _bare_resolver(
        {
            0: {
                "start": 1,
                "numFmt": "decimal",
                "lvlText": "%1.",
                "isLgl": False,
                "hidden": True,
            },
            1: {"start": 1, "numFmt": "none", "lvlText": "", "isLgl": False},
        }
    )
    assert [
        (blank.get_label(_para(num_id="100", ilvl=ilvl)), blank.last_list_level)
        for ilvl in (0, 1)
    ] == [("", ("100", 0)), ("", ("100", 1))]


# Every case below was rendered by Word from a probe document (one
# abstractNum per case, numIds "100" and "200" here).
@pytest.mark.parametrize(
    ("steps", "overrides", "expected", "last_list"),
    [
        pytest.param(
            [("100", 0), ("100", 0), ("200", 0), ("200", 0)],
            {0: 1},
            ["1", "2", "1", "2"],
            ("200", 0),
            id="merged-restart-at-level-0",
        ),
        pytest.param(
            [("100", 0), ("200", 0), ("100", 0), ("200", 0)],
            {0: 1},
            ["1", "1", "2", "3"],
            None,
            id="reentry-does-not-restart-again",
        ),
        pytest.param(
            [("200", 0), ("200", 1), ("200", 1)],
            {1: 5},
            ["1", "1.1", "1.2"],
            None,
            id="deeper-override-without-level-0-is-ignored",
        ),
        pytest.param(
            [("100", 0), ("100", 1), ("200", 1), ("200", 0)],
            {0: 5},
            ["1", "1.1", "1.2", "5"],
            ("200", 0),
            id="merged-restart-waits-for-overridden-level",
        ),
        pytest.param(
            [("200", 1), ("200", 0), ("200", 1)],
            {0: 5},
            ["1.1", "5", "5.1"],
            None,
            id="skipped-parent-takes-abstract-start-before-restart",
        ),
        pytest.param(
            [("100", 0), ("100", 1), ("200", 1), ("200", 0), ("200", 1)],
            {0: 5, 1: 7},
            ["1", "1.1", "1.7", "2", "2.7"],
            None,
            id="merged-restart-at-level-1-keeps-level-0-counting",
        ),
        pytest.param(
            [("200", 0), ("200", 1), ("200", 0), ("200", 1)],
            {0: 5, 1: 7},
            ["5", "5.7", "6", "6.7"],
            None,
            id="overrides-are-start-values-after-restart",
        ),
        pytest.param(
            [("200", 1), ("200", 1), ("200", 0)],
            {0: 5, 1: 7},
            ["1.7", "1.8", "6"],
            None,
            id="parent-skipped-by-restart-shows-abstract-start",
        ),
        pytest.param(
            [("200", 0), ("200", 2), ("200", 1)],
            {0: 5, 1: 7},
            ["5", "5.7.1", "5.8"],
            None,
            id="parent-skipped-after-restart-takes-override",
        ),
    ],
)
def test_start_override_matches_word(steps, overrides, expected, last_list) -> None:
    """numId "200" (abstractNum "10", like "100") carries the w:startOverride
    values; the docstring of get_label states the rules these pin."""
    r = _bare_resolver(dict(_LEVELS))
    r.num_to_abstract["200"] = "10"
    r.start_overrides = {"200": overrides}
    labels = [r.get_label(_para(num_id=n, ilvl=lvl)) for n, lvl in steps]
    assert labels == expected
    if last_list is not None:
        assert r.last_list_level == last_list


def test_restart_drops_shown_parent_copied_from_merged_numid() -> None:
    """A parent shown at its abstract start under numId "200" travels with the
    merged counters, but the next numId's own restart re-initialises that
    level from its override, so the copied display value must not survive it
    (w:lvlRestart 0 keeps the level-0 item from resetting level 1 first)."""
    levels = {k: dict(v) for k, v in _LEVELS.items()}
    levels[1]["restartAfter"] = 0
    r = _bare_resolver(levels)
    r.num_to_abstract.update({"200": "10", "300": "10"})
    r.start_overrides = {"200": {0: 5, 1: 7, 2: 9}, "300": {0: 6, 1: 7}}
    steps = [("200", 2), ("300", 0), ("300", 2)]
    labels = [r.get_label(_para(num_id=n, ilvl=lvl)) for n, lvl in steps]
    assert labels == ["1.1.9", "6", "6.7.1"]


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
    ]
    # The Korean number formats. [MS-DOCX] "numFmt Extensions" gives the first
    # three values of each; 10 / 11 and the koreanLegal tens words follow
    # LibreOffice's i18npool tests and tables for tdf#143526.
    # koreanCounting is positional like the CJK counting families (10 십, not
    # 일십), so it keeps 10 and 11; 23 / 45 / 67 / 89 put every Hangul reading
    # of the translation table in a label once (99 is in the limit test).
    + [
        ("koreanCounting", count, expected)
        for count, expected in (
            (10, "십"),
            (11, "십일"),
            (23, "이십삼"),
            (45, "사십오"),
            (67, "육십칠"),
            (89, "팔십구"),
        )
    ]
    # koreanDigital / koreanDigital2 go digit by digit with no upper limit, so
    # these counts put every glyph of each digit table in a label once.
    # koreanDigital2 stays at or below 999,999, past which Word draws nothing
    # ([MS-OI29500] 17.18.59 note j), and its zero is U+96F6 零, not
    # ideographDigital's U+3007 〇.
    + [
        ("koreanDigital", 1234567890, "일이삼사오육칠팔구영"),
        ("koreanDigital2", 120345, "一二零三四五"),
        ("koreanDigital2", 6789, "六七八九"),
    ]
    # koreanLegal 하나, 둘, 셋 counts in native Korean words: 1 has no tens
    # word and 10 no units word; the rows after them put every tens word and
    # every units word from 1 to 8 in a label once, composed as LibreOffice's
    # lcl_formatKoreanLegalWord does (tens word + units word). 아홉 / 아흔 are
    # in the limit test (99).
    + [
        ("koreanLegal", count, expected)
        for count, expected in (
            (1, "하나"),
            (10, "열"),
            (21, "스물하나"),
            (32, "서른둘"),
            (43, "마흔셋"),
            (54, "쉰넷"),
            (65, "예순다섯"),
            (76, "일흔여섯"),
            (87, "여든일곱"),
            (98, "아흔여덟"),
        )
    ]
    # The other decimal spellings rendered as plain decimal and were reported
    # as unsupported: Word's 01, 02 list (decimalZero) and the full-width
    # digits of Japanese and Chinese templates. They render 0 too.
    + [
        ("decimalZero", 0, "00"),
        ("decimalZero", 9, "09"),
        ("decimalZero", 10, "10"),
        ("decimalFullWidth", 0, "０"),
        ("decimalFullWidth", 123, "１２３"),
        ("decimalFullWidth2", 10, "１０"),
        ("decimalHalfWidth", 10, "10"),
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


def _warning_count(records) -> int:
    return sum(r.levelname == "WARNING" for r in records)


def test_unknown_format_degrades_to_decimal_but_is_reported(
    lightrag_log_records,
) -> None:
    """An unknown numFmt is a legitimate OOXML value we do not implement, so the
    label still degrades to decimal — but it is recorded instead of silently
    producing a plausible-looking wrong label."""
    r = _fmt_resolver("vietnameseCounting")
    assert _label(r, 1) == "（1）"
    assert r.unsupported_formats == {"vietnameseCounting"}
    assert r._warnings == {"numbering_unsupported_formats": 1}
    # Re-hitting the same format neither re-warns nor double-counts.
    assert _label(r, 2) == "（2）"
    assert r._warnings == {"numbering_unsupported_formats": 1}
    assert _warning_count(lightrag_log_records) == 1
    # A second unknown format bumps the count to the number of DISTINCT values.
    r.abstract_nums["10"][0]["numFmt"] = "thaiCounting"
    assert _label(r, 3) == "（3）"
    assert r.unsupported_formats == {"vietnameseCounting", "thaiCounting"}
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
    + [(num_fmt, 99, "九十九") for num_fmt in _COUNTING_FORMATS]
    + [("koreanCounting", 99, "구십구"), ("koreanLegal", 99, "아흔아홉")],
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


def test_only_the_decimal_family_bullet_none_are_outside_the_positive_domain() -> None:
    """POSITIVE_DOMAIN_FORMATS is derived by exclusion; a converter added to the
    exclusion must be one that genuinely renders 0, so the list is pinned."""
    excluded = set(NumberingResolver.FORMAT_CONVERTERS) - set(
        NumberingResolver.POSITIVE_DOMAIN_FORMATS
    )
    assert excluded == {
        "decimal",
        "decimalZero",
        "decimalFullWidth",
        "decimalFullWidth2",
        "decimalHalfWidth",
        "bullet",
        "none",
    }
