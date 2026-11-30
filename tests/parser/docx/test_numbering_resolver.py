"""Unit tests for NumberingResolver ilvl resolution and numFmt rendering.

Covers the ilvl-resolution priority when a paragraph's numPr omits w:ilvl:
(a) explicit ilvl inherited through the style basedOn chain, (b) the
abstractNum per-level w:pStyle link, (c) default 0, plus the two direct-numPr
edge cases: (d) direct numId without ilvl still borrows the chain ilvl, and
(e) an explicit direct ilvl=0 is preserved (NOT treated as missing).

Also covers numFmt rendering: the CJK counting families, the digit-by-digit
``ideographDigital`` family (which must NOT reuse the counting converter), and
the unknown-format diagnostic. These stay at unit level deliberately — the
resolver is the single chokepoint for every label the parser emits, and an
end-to-end fixture would mean hand-crafting a numbering.xml into a .docx zip
for no extra coverage of this logic.

The resolution logic is exercised directly on hand-built dicts + <w:p>
elements — no numbering.xml crafting — so the tests target the merge/fallback
behaviour rather than the XML parsers.
"""

from __future__ import annotations

import zipfile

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


def _resolver() -> NumberingResolver:
    """A resolver wired to a synthetic single-abstract numbering scheme.

    Style graph (all point at numId 100 → abstract 10):
      H4    numId=100, ilvl absent  → basedOn H4alt
      H4alt numId=100, ilvl=3       → basedOn H1
      H1    numId=100, ilvl=0       → basedOn Normal
      PS    numId=100, ilvl absent  → basedOn Normal   (only pStyle-linked)
      ListP numId=100, ilvl absent  → basedOn Normal   (no ilvl anywhere)
    abstract 10 pStyle link: level 3 → style "PS".
    """
    r = NumberingResolver.__new__(NumberingResolver)
    r.abstract_nums = {"10": dict(_LEVELS)}
    r.abstract_pstyle = {"10": {"PS": 3}}
    r.num_to_abstract = {"100": "10"}
    r.counters = {}
    r.start_overrides = {}
    r.style_numpr = {
        "H4": {"numId": "100", "ilvl": None},
        "H4alt": {"numId": "100", "ilvl": 3},
        "H1": {"numId": "100", "ilvl": 0},
        "PS": {"numId": "100", "ilvl": None},
        "ListP": {"numId": "100", "ilvl": None},
    }
    r.style_based_on = {
        "H4": "H4alt",
        "H4alt": "H1",
        "H1": "Normal",
        "PS": "Normal",
        "ListP": "Normal",
    }
    r.last_numId = None
    r.last_abstract_id = None
    r.last_style_id = None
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


def test_a_basedon_chain_supplies_missing_ilvl() -> None:
    # H4's numPr omits ilvl; the explicit ilvl=3 is inherited from basedOn H4alt
    # (H4 is not in the pStyle map, so this isolates the basedOn path).
    assert _resolver().get_label(_para(style="H4")) == "1.1.1.1"


def test_b_pstyle_link_supplies_missing_ilvl() -> None:
    # PS has no explicit ilvl anywhere in its chain; the abstract's pStyle link
    # (level 3 → PS) supplies it.
    assert _resolver().get_label(_para(style="PS")) == "1.1.1.1"


def test_c_default_ilvl_zero_when_no_signal() -> None:
    # ListP: no explicit ilvl in the chain, no pStyle link → default 0.
    assert _resolver().get_label(_para(style="ListP")) == "1"


def test_d_direct_numid_without_ilvl_borrows_chain_ilvl() -> None:
    # Direct numPr carries numId but omits ilvl: the direct numId is kept and
    # the ilvl is borrowed from the style chain (H4alt → ilvl 3). Guards against
    # only calling the style fallback when num_id is None.
    assert _resolver().get_label(_para(style="H4alt", num_id="100")) == "1.1.1.1"


def test_e_explicit_direct_ilvl_zero_is_preserved() -> None:
    # Explicit direct ilvl=0 must NOT be treated as "missing" (the `x or None`
    # truthy trap): it renders level 0 ("1"), NOT the chain's level 3.
    assert _resolver().get_label(_para(style="H4alt", num_id="100", ilvl=0)) == "1"


@pytest.mark.parametrize(
    ("style", "ilvl", "expected"),
    [("H4alt", 0, "1"), ("H1", 2, "1.1.1"), ("PS", 1, "1.1")],
)
def test_direct_ilvl_without_numid_overrides_inherited_level(
    style, ilvl, expected
) -> None:
    # A paragraph may override only the list level and inherit numId from its
    # style. The direct level also takes precedence over an abstract pStyle link.
    assert _resolver().get_label(_para(style=style, ilvl=ilvl)) == expected


def test_direct_ilvl_without_any_numid_does_not_create_numbering() -> None:
    assert _resolver().get_label(_para(ilvl=2)) == ""


def _resolver_with_level_only_styles() -> NumberingResolver:
    """``_resolver()`` plus styles whose numPr writes only w:ilvl.

    LvlOnly   ilvl=1 only → basedOn H1 (numId=100, ilvl=0)
    LvlNoNum  ilvl=2 only → basedOn Normal (no numId anywhere)
    Mid       ilvl=1 only → basedOn H1
    Leaf      ilvl=2 only → basedOn Mid
    LeafBare  no numPr    → basedOn Mid
    BadLvl    malformed ilvl (stored as _INVALID_ILVL) → basedOn H1
    """
    r = _resolver()
    r.style_numpr.update(
        {
            "LvlOnly": {"numId": None, "ilvl": 1},
            "LvlNoNum": {"numId": None, "ilvl": 2},
            "Mid": {"numId": None, "ilvl": 1},
            "Leaf": {"numId": None, "ilvl": 2},
            "BadLvl": {"numId": None, "ilvl": -1},
        }
    )
    r.style_based_on.update(
        {
            "LvlOnly": "H1",
            "LvlNoNum": "Normal",
            "Mid": "H1",
            "Leaf": "Mid",
            "LeafBare": "Mid",
            "BadLvl": "H1",
        }
    )
    return r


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
    r = _resolver_with_level_only_styles()
    assert [r.get_label(_para(style=s)) for s in styles] == expected


def test_style_level_without_numid_applies_to_direct_numid() -> None:
    r = _resolver_with_level_only_styles()
    assert r.get_label(_para(style="LvlNoNum", num_id="100")) == "1.1.1"


def test_style_level_without_any_numid_does_not_create_numbering() -> None:
    assert _resolver_with_level_only_styles().get_label(_para(style="LvlNoNum")) == ""


def test_direct_ilvl_overrides_level_only_style() -> None:
    r = _resolver_with_level_only_styles()
    assert r.get_label(_para(style="Mid", ilvl=0)) == "1"


def test_malformed_style_ilvl_yields_no_label_unless_paragraph_sets_level() -> None:
    r = _resolver_with_level_only_styles()
    # The parent's ilvl=0 must not show through the malformed child's level.
    assert r.get_label(_para(style="BadLvl")) == ""
    assert r.get_label(_para(style="BadLvl", ilvl=1)) == "1.1"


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

    numpr_by_style = NumberingResolver(str(path)).style_numpr
    assert numpr_by_style["BadLvl"] == {"numId": None, "ilvl": _INVALID_ILVL}
    assert numpr_by_style["LvlOnly"] == {"numId": None, "ilvl": 1}
    assert numpr_by_style["WithNum"] == {"numId": "7", "ilvl": None}


def test_get_numbering_from_style_merges_numid_and_explicit_ilvl() -> None:
    # numId from the nearest ancestor defining it, ilvl from the nearest with an
    # EXPLICIT ilvl — inherited independently down the basedOn chain.
    r = _resolver()
    assert r._get_numbering_from_style("H4") == {"numId": "100", "ilvl": 3}
    # A chain with no explicit ilvl anywhere returns ilvl=None (not 0).
    assert r._get_numbering_from_style("ListP") == {"numId": "100", "ilvl": None}


def test_ilvl_outside_ooxml_domain_is_rejected_not_looped() -> None:
    """w:ilvl is defined for 0-8 (ECMA-376 ST_DecimalNumber). A malicious
    document can define a level at the same out-of-range ilvl in both
    numbering.xml and the paragraph's direct numPr, so the "ilvl not in
    levels" check alone would not catch it -- it would flow straight into
    range(ilvl) and blow up into a CPU-bound loop of that many iterations."""
    r = NumberingResolver.__new__(NumberingResolver)
    r.abstract_nums = {
        "10": {
            1000: {"start": 1, "numFmt": "decimal", "lvlText": "%1.", "isLgl": False}
        }
    }
    r.abstract_pstyle = {}
    r.num_to_abstract = {"100": "10"}
    r.counters = {}
    r.start_overrides = {}
    r.style_numpr = {}
    r.style_based_on = {}
    r.last_numId = None
    r.last_abstract_id = None
    r.last_style_id = None
    r._warnings = None

    assert r.get_label(_para(num_id="100", ilvl=1000)) == ""
    assert r.last_numId is None
    assert r.last_abstract_id is None


# One ``0 <= ilvl <= 8`` check; a large looped value is
# test_ilvl_outside_ooxml_domain_is_rejected_not_looped.
@pytest.mark.parametrize("ilvl", [-1, 9])
@pytest.mark.parametrize("num_id", ["100", None])
def test_out_of_range_ilvl_values_are_rejected(ilvl, num_id) -> None:
    r = _resolver()
    r.abstract_nums["10"][ilvl] = {
        "start": 1,
        "numFmt": "decimal",
        "lvlText": "%1.",
        "isLgl": False,
    }
    assert r.get_label(_para(style="H1", num_id=num_id, ilvl=ilvl)) == ""


@pytest.mark.parametrize("num_id", ["100", None])
def test_malformed_direct_ilvl_yields_no_label(num_id) -> None:
    # By design: an unusable direct ilvl must not fall back to the style's level
    # (H1 alone would render "1").
    assert _resolver().get_label(_para(style="H1", num_id=num_id, ilvl="x")) == ""


def test_boundary_ilvl_eight_still_renders() -> None:
    r = _resolver()
    r.abstract_nums["10"][8] = {
        "start": 1,
        "numFmt": "decimal",
        "lvlText": "%1.",
        "isLgl": False,
    }
    assert r.get_label(_para(num_id="100", ilvl=8)) == "1."


def test_resolve_ilvl_by_pstyle_walks_basedon_ancestors() -> None:
    r = _resolver()
    # direct style match
    assert r._resolve_ilvl_by_pstyle("100", "PS") == 3
    # a descendant of PS also matches via the basedOn walk
    r.style_based_on["Child"] = "PS"
    assert r._resolve_ilvl_by_pstyle("100", "Child") == 3
    # no link for H4 → None
    assert r._resolve_ilvl_by_pstyle("100", "H4") is None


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
        pytest.param(
            "2",
            None,
            ("1.", "1.1.", "", "1.2.", "", "2.", "", "2.1..1."),
            id="naming-parent-hides-level",
        ),
        pytest.param(
            "3",
            None,
            ("1.", "1.1.", "", "1.2.", "", "2.", "", "2.1..1."),
            id="naming-itself-hides-level",
        ),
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
    r = NumberingResolver.__new__(NumberingResolver)
    r.abstract_nums = {
        "10": {0: {"start": 1, "numFmt": num_fmt, "lvlText": lvl_text, "isLgl": False}}
    }
    r.abstract_pstyle = {}
    r.num_to_abstract = {"100": "10"}
    r.counters = {}
    r.start_overrides = {}
    r.style_numpr = {}
    r.style_based_on = {}
    r.last_numId = None
    r.last_abstract_id = None
    r.last_style_id = None
    r.unsupported_formats = set()
    r.out_of_range_formats = set()
    r._warnings = None
    return r


def _label(r: NumberingResolver, count: int) -> str:
    r.counters["100"] = {0: count}
    return r._format_label("100", 0, r.abstract_nums["10"])


@pytest.mark.parametrize("num_fmt", ["lowerLetter", "upperLetter"])
@pytest.mark.parametrize("lvl_text", ["%1.", "(%1)", "%1)"])
def test_letter_labels_preserve_ordinals_after_first_alphabet(num_fmt, lvl_text):
    from lightrag.parser.docx.smart_heading.style_key import classify_numbering

    resolver = _fmt_resolver(num_fmt, lvl_text)
    for count in range(1, 79):
        label = resolver.get_label(_para(num_id="100", ilvl=0))
        match = classify_numbering(
            f"{label} Heading", numbering_format=resolver.last_label_format
        )
        assert match is not None
        assert match.ordinal == count
        if count in {1, 26, 27, 28, 52, 53, 78}:
            letters = {
                1: "a",
                26: "z",
                27: "aa",
                28: "bb",
                52: "zz",
                53: "aaa",
                78: "zzz",
            }[count]
            if num_fmt == "upperLetter":
                letters = letters.upper()
            assert label == lvl_text.replace("%1", letters)


# The start source only picks the counter before the shared range and
# ``_to_alpha`` checks: every count on lowerLetter from the abstract start,
# plus one case for the override source and one for upperLetter.
@pytest.mark.parametrize(
    ("num_fmt", "count", "override"),
    [("lowerLetter", count, False) for count in (0, 79, 2147483647)]
    + [("lowerLetter", 79, True), ("upperLetter", 79, False)],
)
def test_large_letter_starts_fall_back_before_allocating(num_fmt, count, override):
    """Every count here is outside ``_to_alpha``'s 1-78 domain — below it as well
    as above — so each falls back to decimal AND is recorded."""
    resolver = _fmt_resolver(num_fmt, "%1.")
    resolver._warnings = {}
    if override:
        resolver.start_overrides = {"100": {0: count}}
    else:
        resolver.abstract_nums["10"][0]["start"] = count
    assert resolver.get_label(_para(num_id="100", ilvl=0)) == f"{count}."
    assert resolver.out_of_range_formats == {num_fmt}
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


def test_label_format_provenance_is_readable_before_any_label(tmp_path):
    """A freshly constructed resolver must already expose the attribute.

    The read pass today always calls ``get_label`` before reading the
    provenance (empty paragraphs ``continue`` before the read), so no
    production path hits this. The defect is that the attribute is part of
    the resolver's read surface while being declared only inside
    ``get_label``: any other consumer, or a future reordering of the read
    pass, gets an AttributeError instead of "no numbering here".
    """
    from docx import Document

    path = tmp_path / "empty.docx"
    Document().save(str(path))
    assert NumberingResolver(str(path)).last_label_format is None


def _cross_level_resolver(parent_fmt: str, child_fmt: str, lvl_text: str):
    """A two-level abstractNum whose ilvl-1 template is `lvl_text`."""
    r = _fmt_resolver(child_fmt, lvl_text)
    r.abstract_nums["10"] = {
        0: {"start": 2, "numFmt": parent_fmt, "lvlText": "%1.", "isLgl": False},
        1: {"start": 35, "numFmt": child_fmt, "lvlText": lvl_text, "isLgl": False},
    }
    return r


@pytest.mark.parametrize(
    ("parent_fmt", "child_fmt", "expected_fmt", "expected"),
    [
        # Child is alphabetic but its template renders the Roman parent: the
        # visible "ii" is Roman 2, NOT the alphabetic 35 the child would give.
        ("lowerRoman", "lowerLetter", "lowerRoman", ("RomanNum", 2)),
        # The inverse: a decimal child rendering its lowerLetter parent. The
        # parent's counter is seeded to 35, which renders "ii" alphabetically.
        ("lowerLetter", "decimal", "lowerLetter", ("EnAlpha", 35)),
    ],
)
def test_provenance_follows_the_leading_placeholder_not_the_current_level(
    parent_fmt, child_fmt, expected_fmt, expected
) -> None:
    """lvlText may reference only an ancestor level.

    The classifier reads the label's LEADING token, so the provenance must
    name the placeholder that produced it. Taking the current level's numFmt
    instead makes a Roman-looking token classify as its own inverse.
    """
    r = _cross_level_resolver(parent_fmt, child_fmt, "%1.")
    if parent_fmt == "lowerLetter":
        r.abstract_nums["10"][0]["start"] = 35
    label = r.get_label(_para(num_id="100", ilvl=1))

    assert label == "ii."
    assert r.last_label_format == expected_fmt
    cls = classify_numbering(f"{label} Heading", numbering_format=r.last_label_format)
    assert (cls.style_key, cls.ordinal) == expected


def test_provenance_is_the_first_placeholder_of_a_multi_level_template() -> None:
    """Guards the single-level coincidence: with "%1.%2." the leading token
    comes from level 0, so "current level" and "first placeholder" differ."""
    r = _cross_level_resolver("lowerLetter", "decimal", "%1.%2.")
    r.abstract_nums["10"][0]["start"] = 27
    label = r.get_label(_para(num_id="100", ilvl=1))

    assert label == "aa.35."
    assert r.last_label_format == "lowerLetter"


def test_provenance_skips_placeholders_that_render_nothing() -> None:
    """A `none` level occupies a template slot but contributes no token.

    Picking the leftmost SUBSTITUTED placeholder is not enough: with
    lvlText "%1%2." and a numFmt "none" level 0, level 0 wins on position
    while rendering "". The visible leading token comes from level 1, so
    attributing the label to "none" drops the alpha provenance and sends
    "ii" back to the Roman branch.
    """
    r = _fmt_resolver("lowerLetter", "%1%2.")
    r.abstract_nums["10"] = {
        0: {"start": 1, "numFmt": "none", "lvlText": "%1", "isLgl": False},
        1: {"start": 35, "numFmt": "lowerLetter", "lvlText": "%1%2.", "isLgl": False},
    }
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


# The classifier's full 1-39 sweep over both formats and paren shapes is
# test_parenthesized_roman_list_full_domain (test_smart_heading_style_key.py);
# here, the resolver's wiring at 2 ("ii", which reads as alphabetic 35 without
# the carried numFmt), once per format and per paren shape.
@pytest.mark.parametrize(
    ("lvl_text", "num_fmt", "count"),
    [("(%1)", "lowerRoman", 2), ("%1)", "upperRoman", 2)],
)
def test_parenthesized_roman_lists_keep_roman_ordinals(lvl_text, num_fmt, count):
    """The widened paren patterns accept repeated letters, so "(ii)" from a
    Roman list reaches them. _P_ROMAN cannot claim it — it only matches a
    "." / "、" terminator — so the carried numFmt is the only evidence that
    "ii" is 2 and not the alphabetic 35."""
    r = _fmt_resolver(num_fmt, lvl_text)
    r.abstract_nums["10"][0]["start"] = count
    label = r.get_label(_para(num_id="100", ilvl=0))

    assert r.last_label_format == num_fmt
    cls = classify_numbering(f"{label} Heading", numbering_format=r.last_label_format)
    assert cls is not None
    assert cls.ordinal == count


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


def test_japanese_counting_renders_chinese_numerals() -> None:
    """Regression: `numFmt="japaneseCounting"` + `lvlText="（%1）"` used to fall
    through to the decimal default and emit （1） where Word shows （一）."""
    r = _fmt_resolver("japaneseCounting")
    assert _label(r, 1) == "（一）"
    assert _label(r, 2) == "（二）"
    assert _label(r, 11) == "（十一）"
    assert r.unsupported_formats == set()


# All four families convert through the same ``_to_chinese``, so the values
# are swept on japaneseCounting (the regression's format) and each other family
# keeps 10, the value that tells positional counting from digit-by-digit.
@pytest.mark.parametrize(
    ("num_fmt", "count", "expected"),
    [
        ("japaneseCounting", count, expected)
        # 1, 2 and 11 are test_japanese_counting_renders_chinese_numerals.
        for count, expected in (
            (10, "十"),
            (20, "二十"),
            (99, "九十九"),
        )
    ]
    + [
        (num_fmt, 10, "十")
        for num_fmt in _COUNTING_FORMATS
        if num_fmt != "japaneseCounting"
    ],
)
def test_counting_families_are_positional(num_fmt, count, expected) -> None:
    """10 must render 十, not 一〇: only values past 9 tell a positional counting
    system apart from the digit-by-digit ideograph one."""
    assert _label(_fmt_resolver(num_fmt, "%1"), count) == expected


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (1, "一"),
        (10, "一〇"),
        (20, "二〇"),
        (99, "九九"),
    ],
)
def test_ideograph_digital_is_digit_by_digit(count, expected) -> None:
    """``ideographDigital`` is NOT a counting system: per [MS-DOCX] 1/10/100 are
    U+4E00 / U+4E00U+3007 / U+4E00U+3007U+3007 (一 / 一〇 / 一〇〇)."""
    assert _label(_fmt_resolver("ideographDigital", "%1"), count) == expected


def test_unknown_format_degrades_to_decimal_but_is_reported() -> None:
    """An unknown numFmt is a legitimate OOXML value we do not implement, so the
    label still degrades to decimal — but it is recorded instead of silently
    producing a plausible-looking wrong label."""
    warnings: dict = {}
    r = _fmt_resolver("koreanCounting")
    r._warnings = warnings
    assert _label(r, 1) == "（1）"
    assert r.unsupported_formats == {"koreanCounting"}
    assert warnings == {"numbering_unsupported_formats": 1}
    # Re-hitting the same format neither re-warns nor double-counts.
    assert _label(r, 2) == "（2）"
    assert warnings == {"numbering_unsupported_formats": 1}
    # A second unknown format bumps the count to the number of DISTINCT values.
    r.abstract_nums["10"][0]["numFmt"] = "thaiCounting"
    assert _label(r, 3) == "（3）"
    assert r.unsupported_formats == {"koreanCounting", "thaiCounting"}
    assert warnings == {"numbering_unsupported_formats": 2}
    # An unmapped format is NOT also reported as out-of-range: the two branches
    # are mutually exclusive (no converter at all vs. a converter with a domain).
    assert r.out_of_range_formats == set()


@pytest.mark.parametrize("num_fmt", _COUNTING_FORMATS)
def test_counting_family_past_its_domain_is_recorded(num_fmt) -> None:
    """``_to_chinese`` renders 1-99 and degrades to the decimal string above it.

    That degradation is legible (nobody reads `（100）` as a Chinese numeral, unlike
    `（1）` passing for `（一）`), so it is not corrected here — the families do NOT
    share one rendering past 99 and no corpus document reaches it. It IS recorded,
    so a real document that gets there becomes findable evidence.
    """
    warnings: dict = {}
    r = _fmt_resolver(num_fmt)
    r._warnings = warnings
    assert _label(r, 99) == "（九十九）"  # in domain: nothing recorded
    assert warnings == {}
    assert r.out_of_range_formats == set()

    assert _label(r, 100) == "（100）"  # out of domain: decimal, but noisy
    assert r.out_of_range_formats == {num_fmt}
    assert warnings == {"numbering_out_of_range_formats": 1}
    # Re-hitting the same format neither re-warns nor double-counts.
    assert _label(r, 101) == "（101）"
    assert warnings == {"numbering_out_of_range_formats": 1}
    # The format stays supported — nothing lands in the unsupported ledger.
    assert r.unsupported_formats == set()


def test_out_of_range_counts_distinct_formats() -> None:
    """The counter is the number of DISTINCT formats, like its unsupported twin."""
    warnings: dict = {}
    r = _fmt_resolver("chineseCounting")
    r._warnings = warnings
    assert _label(r, 100) == "（100）"
    r.abstract_nums["10"][0]["numFmt"] = "japaneseCounting"
    assert _label(r, 100) == "（100）"
    assert r.out_of_range_formats == {"chineseCounting", "japaneseCounting"}
    assert warnings == {"numbering_out_of_range_formats": 2}


def test_ideograph_digital_has_no_domain_limit() -> None:
    """``ideographDigital`` renders every count digit-by-digit, so it must NOT be
    in the limited-domain table: 100 is a correct 一〇〇, not a degraded label."""
    warnings: dict = {}
    r = _fmt_resolver("ideographDigital", "%1")
    r._warnings = warnings
    assert _label(r, 100) == "一〇〇"
    assert _label(r, 1000) == "一〇〇〇"
    assert r.out_of_range_formats == set()
    assert warnings == {}
    assert "ideographDigital" not in NumberingResolver.LIMITED_DOMAIN_FORMATS
    # No UPPER limit is not no domain: the converter still starts at 1, so a
    # non-positive count degrades to decimal and is recorded like any other.
    assert "ideographDigital" in NumberingResolver.POSITIVE_DOMAIN_FORMATS
    assert _label(r, 0) == "0"
    assert r.out_of_range_formats == {"ideographDigital"}
    assert warnings == {"numbering_out_of_range_formats": 1}


@pytest.mark.parametrize(
    ("num_fmt", "last"), [("lowerRoman", "mmmcmxcix"), ("upperRoman", "MMMCMXCIX")]
)
def test_roman_past_3999_is_recorded(num_fmt, last) -> None:
    """Regression for #3934: ``_to_roman`` already degrades to decimal at 4000,
    but the Roman formats were missing from the limited-domain table, so the
    fallback was silent."""
    warnings: dict = {}
    r = _fmt_resolver(num_fmt, "%1")
    r._warnings = warnings
    assert _label(r, 3999) == last  # in domain: nothing recorded
    assert r.out_of_range_formats == set()
    assert warnings == {}

    assert _label(r, 4000) == "4000"
    assert r.out_of_range_formats == {num_fmt}
    assert warnings == {"numbering_out_of_range_formats": 1}


def test_ideograph_traditional_renders_the_ten_stems() -> None:
    r = _fmt_resolver("ideographTraditional", "%1")
    r._warnings = {}
    assert [_label(r, n) for n in range(1, 11)] == list("甲乙丙丁戊己庚辛壬癸")
    assert r.out_of_range_formats == set()


@pytest.mark.parametrize(
    "count",
    [
        11,
    ],
)
def test_ideograph_traditional_falls_back_instead_of_wrapping(count) -> None:
    """Regression for #3934: ``(n - 1) % 10`` made item 11 render 甲 like item 1,
    and kept zero / negative counts inside the stem string. Both directions
    degrade to decimal, and both are recorded."""
    warnings: dict = {}
    r = _fmt_resolver("ideographTraditional", "%1")
    r._warnings = warnings
    assert _label(r, count) == str(count)
    assert r.out_of_range_formats == {"ideographTraditional"}
    assert warnings == {"numbering_out_of_range_formats": 1}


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
    warnings: dict = {}
    r = _fmt_resolver(num_fmt, "%1")
    r._warnings = warnings
    assert _label(r, count) == str(count)
    assert r.out_of_range_formats == {num_fmt}
    assert warnings == {"numbering_out_of_range_formats": 1}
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
    noise. They are the only three POSITIVE_DOMAIN_FORMATS leaves out."""
    warnings: dict = {}
    r = _fmt_resolver(num_fmt, "%1")
    r._warnings = warnings
    assert _label(r, 0) == rendered
    assert r.out_of_range_formats == set()
    assert warnings == {}
    assert num_fmt not in NumberingResolver.POSITIVE_DOMAIN_FORMATS


def test_positive_domain_membership_matches_converter_behavior() -> None:
    """Pin the derived set against what the converters actually do, so adding a
    numFmt cannot quietly put the wrong entry in either bucket."""
    for num_fmt in NumberingResolver.POSITIVE_DOMAIN_FORMATS:
        convert = NumberingResolver.FORMAT_CONVERTERS[num_fmt]
        assert convert(0) == "0", num_fmt
        assert convert(-1) == "-1", num_fmt
    excluded = set(NumberingResolver.FORMAT_CONVERTERS) - set(
        NumberingResolver.POSITIVE_DOMAIN_FORMATS
    )
    assert excluded == {"decimal", "bullet", "none"}
