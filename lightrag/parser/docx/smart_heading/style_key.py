"""Numbering styleKey classification and FS_base statistics.

Twelve numbering shapes, each with a unique ``styleKey``, a priority order
(smaller = shallower level when font sizes tie), optional unit-word sub-order
(篇/部/编/卷 > 章 > 节; 条 > 款 > 项; volume/part > chapter > section), and an
"allow empty title" flag. Classification is pure text analysis — candidacy
(font size / outline / bold gates) and homophone defenses (NER, blacklists)
live in the algorithm layer.

Matching order: ``MultiLevelNum`` first (so ``1.1.2`` is not clipped by the
single-number rule), then the table order top-down, first hit wins
(``Section 3`` stops at EnChapter and never tries EnClause). Single-char
roman numerals (``I.`` / ``v.``) default to EnAlpha and are reclassified to
RomanNum by a deferred second scan only when a multi-char/Unicode RomanNum
companion exists in the same sub-document.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

# --- styleKey constants ------------------------------------------------------

CN_CHAPTER = "CnChapter"
EN_CHAPTER = "EnChapter"
MULTI_LEVEL_NUM = "MultiLevelNum"
CN_CLAUSE = "CnClause"
EN_CLAUSE = "EnClause"
CN_NUM = "CnNum"
CN_PARENT_NUM = "CnParentNum"
ROMAN_NUM = "RomanNum"
EN_NUM = "EnNum"
EN_ALPHA = "EnAlpha"
EN_DOUBLE_PAREN = "EnDoubleParen"
EN_SINGLE_PAREN = "EnSingleParen"

#: styleKey -> level priority (smaller = shallower).
STYLE_KEY_PRIORITY: dict[str, int] = {
    CN_CHAPTER: 1,
    EN_CHAPTER: 1,
    MULTI_LEVEL_NUM: 2,
    CN_CLAUSE: 3,
    EN_CLAUSE: 3,
    CN_NUM: 4,
    CN_PARENT_NUM: 5,
    ROMAN_NUM: 6,
    EN_NUM: 7,
    EN_ALPHA: 8,
    EN_DOUBLE_PAREN: 9,
    EN_SINGLE_PAREN: 10,
}

#: styleKeys whose heading may consist of the numbering alone (spec table Y).
ALLOW_EMPTY_TITLE = frozenset({CN_CHAPTER, EN_CHAPTER, CN_CLAUSE, EN_CLAUSE})

_CN_ORD = "一二三四五六七八九十百千万"

#: numFmt -> its own zero. The digit-by-digit families render a count as a
#: positional sequence of digits (10 -> 一〇 / 一零), so they must not be read
#: as the counting numerals in _CN_ORD (10 -> 十). Only the carried
#: ``numbering_format`` can tell them apart, and each family has its own zero:
#: ideographDigital uses U+3007 〇, koreanDigital2 uses U+96F6 零.
_CN_DIGITAL_ZEROS = {
    "ideographDigital": "〇",
    "koreanDigital2": "零",
}
_CN_DIGITAL_DIGITS = "一二三四五六七八九"

#: One-to-one translation to ASCII digits, applied only when the resolver
#: carried one of the formats above. Both zeros are decoded: reading the other
#: family's zero as a digit is better than leaving it in place, where the
#: leading digit would match alone and invent a one-item ordinal. Translating
#: the whole paragraph is safe because each digit maps to one character, so
#: match spans stay aligned with the original text and label/title are sliced
#: from the original.
_CN_DIGITAL_TRANSLATION = str.maketrans(
    {
        ord("〇"): "0",
        ord("零"): "0",
        **{
            ord(digit): str(value)
            for value, digit in enumerate(_CN_DIGITAL_DIGITS, 1)
        },
    }
)
_CN_DIGITAL_FORMATS = frozenset(_CN_DIGITAL_ZEROS)

# --- the twelve patterns -----------------------------------------------------
# Group 1 always captures the numbering prefix (label); the remainder of the
# paragraph after the full match is the title text.

_P_MULTI_LEVEL = re.compile(
    # Separator "." must not be followed by a digit — otherwise a bare
    # trailing component ("1.2.3" as a whole paragraph) would backtrack into
    # "1.2" + separator "." + title "3" and defeat the no-empty-title rule.
    r"^\s*((?:§+\s*)?\d+(?:\.\d+)+)(?:[、\s]|\.(?!\d)|(?=[一-龥]))"
)
# Shape probe: any multi-level number opener claims the paragraph for
# MultiLevelNum exclusively — when the full rule then rejects it (bare "1.2",
# "3.14"), the paragraph is body, and single-number rules (EnNum "1." +
# title "2") must NOT re-capture it.
_P_MULTI_LEVEL_SHAPE = re.compile(r"^\s*(?:§+\s*)?\d+(?:\.\d+)+")
_P_CN_CHAPTER = re.compile(
    rf"^\s*(第\s*[{_CN_ORD}\d]+\s*[章节篇卷部编])(?:\s|、|：|:|$|(?=[一-龥]))"
)
_P_EN_CHAPTER = re.compile(
    r"^\s*((?:Chapter|Section|Part|Volume)(?![A-Za-z])\s*(?:\d+|[A-Za-z]+))"
    r"(?:\s|:|[.、]|$)",
    re.IGNORECASE,
)
_P_CN_CLAUSE = re.compile(
    rf"^\s*(第\s*[{_CN_ORD}\d]+\s*[条款项])(?:\s|、|：|:|$|(?=[一-龥]))"
)
_P_EN_CLAUSE = re.compile(
    r"^\s*((?:(?:Art(?:icle)?|Sec(?:tion)?|Clause|Para(?:graph)?)(?![A-Za-z])\.?"
    r"|§+|¶+)\s*(?:\d+|[A-Za-z]+))(?:\s|:|[.、]|$)",
    re.IGNORECASE,
)
_P_CN_NUM = re.compile(rf"^\s*([{_CN_ORD}]+)[.、\s]")
_P_CN_PARENT = re.compile(rf"^\s*([（(][{_CN_ORD}]+[）)]|[{_CN_ORD}]+[）)])")
_P_ROMAN = re.compile(r"^\s*([IVX]{2,}|[ivx]{2,}|[Ⅰ-Ⅻⅰ-ⅻ])[.、]")
_P_EN_NUM = re.compile(r"^\s*(\d+)(?:\s|[.、]|(?=[一-龥]))")
# Bounded repeated-letter group: Word list labels repeat the SAME letter
# (a, z, aa, zz, aaa). Mixed runs like "CV" or "MD" are abbreviations and
# must not classify as EnAlpha.
_P_EN_ALPHA = re.compile(r"^\s*(([A-Za-z])\2{0,2})[.、]")
_P_EN_DOUBLE_PAREN = re.compile(r"^\s*([（(](?:\d+|([A-Za-z])\2{0,2})[）)])")
_P_EN_SINGLE_PAREN = re.compile(r"^\s*((?:\d+|([A-Za-z])\2{0,2}))[）)]")
# Provenance-gated: mixed IVX runs (iv, vii, ix) are valid Roman list labels.
# The alphabetic backref above deliberately rejects those as non-Word alpha
# (CV. / MD. abbreviations); only lowerRoman/upperRoman numFmt may use these.
# Case-homogeneous like _P_ROMAN — a real label renders in one case. The \d+
# branch is kept: a Roman numFmt still renders decimal when the resolver's
# _to_roman is out of domain (count <= 0 or >= 4000), and that label carries
# the Roman provenance, so dropping the branch would unclassify it.
_P_EN_DOUBLE_PAREN_ROMAN = re.compile(r"^\s*([（(](?:\d+|[IVX]+|[ivx]+|[Ⅰ-Ⅻⅰ-ⅻ])[）)])")
_P_EN_SINGLE_PAREN_ROMAN = re.compile(r"^\s*((?:\d+|[IVX]+|[ivx]+|[Ⅰ-Ⅻⅰ-ⅻ]))[）)]")

#: Try order: MultiLevelNum first, then the table order top-down.
_MATCH_ORDER: tuple[tuple[str, re.Pattern], ...] = (
    (MULTI_LEVEL_NUM, _P_MULTI_LEVEL),
    (CN_CHAPTER, _P_CN_CHAPTER),
    (EN_CHAPTER, _P_EN_CHAPTER),
    (CN_CLAUSE, _P_CN_CLAUSE),
    (EN_CLAUSE, _P_EN_CLAUSE),
    (CN_NUM, _P_CN_NUM),
    (CN_PARENT_NUM, _P_CN_PARENT),
    (ROMAN_NUM, _P_ROMAN),
    (EN_NUM, _P_EN_NUM),
    (EN_ALPHA, _P_EN_ALPHA),
    (EN_DOUBLE_PAREN, _P_EN_DOUBLE_PAREN),
    (EN_SINGLE_PAREN, _P_EN_SINGLE_PAREN),
)

#: Paren-slot overrides applied when ``numbering_format`` is lowerRoman /
#: upperRoman. Derived from ``_MATCH_ORDER`` so a pattern added there also
#: reaches the Roman path.
_ROMAN_PAREN_OVERRIDES: dict[str, re.Pattern] = {
    EN_DOUBLE_PAREN: _P_EN_DOUBLE_PAREN_ROMAN,
    EN_SINGLE_PAREN: _P_EN_SINGLE_PAREN_ROMAN,
}

_MATCH_ORDER_ROMAN_PAREN: tuple[tuple[str, re.Pattern], ...] = tuple(
    (style_key, _ROMAN_PAREN_OVERRIDES.get(style_key, pattern))
    for style_key, pattern in _MATCH_ORDER
)

#: Digit-by-digit provenance translates the label's CJK digits to ASCII, so a
#: title that begins with a CJK numeral ("第一章二〇二四年") would otherwise
#: look like a digit continuation and fail the chapter/clause boundary. Allow a
#: digit there only for the translated forms; hand-typed labels keep the
#: existing strictness.
_DIGITAL_UNIT_OVERRIDES: dict[str, re.Pattern] = {
    CN_CHAPTER: re.compile(
        rf"^\s*(第\s*[{_CN_ORD}\d]+\s*[章节篇卷部编])"
        r"(?:\s|、|：|:|$|(?=[一-龥\d]))"
    ),
    CN_CLAUSE: re.compile(
        rf"^\s*(第\s*[{_CN_ORD}\d]+\s*[条款项])"
        r"(?:\s|、|：|:|$|(?=[一-龥\d]))"
    ),
}

_MATCH_ORDER_DIGITAL: tuple[tuple[str, re.Pattern], ...] = tuple(
    (style_key, _DIGITAL_UNIT_OVERRIDES.get(style_key, pattern))
    for style_key, pattern in _MATCH_ORDER
)

#: Non-ASCII-letter, non-digit characters that can follow the ``^\s*`` every
#: pattern above opens with. ``classify_numbering`` rejects any other first
#: character without running a pattern, so a pattern or alternative that can
#: open with a new character MUST add it here (digits and ASCII letters are
#: accepted separately). "ſ" is here because IGNORECASE folds it to "s" for
#: the Section/Sec keywords. ``test_first_char_gate_covers_every_pattern``
#: fails when this set misses a character a pattern accepts.
_NUMBERING_MARKER_HEADS = frozenset(
    "§¶第（(ſ"
    + _CN_ORD
    + "".join(chr(cp) for cp in range(0x2160, 0x216C))  # Ⅰ..Ⅻ
    + "".join(chr(cp) for cp in range(0x2170, 0x217C))  # ⅰ..ⅻ
)


def _may_open_numbering(head: str) -> bool:
    """Whether ``head`` (first non-space character) can open any pattern."""
    return (
        head.isdecimal()
        or (head.isascii() and head.isalpha())
        or head in _NUMBERING_MARKER_HEADS
    )


# --- ordinal / unit parsing ---------------------------------------------------

_CN_DIGIT_VALUES = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNIT_VALUES = {"十": 10, "百": 100, "千": 1000, "万": 10000}

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10}
_UNICODE_ROMAN_BASE = {
    # U+2160-216B Ⅰ..Ⅻ and U+2170-217B ⅰ..ⅻ map to 1..12
}
for i in range(12):
    _UNICODE_ROMAN_BASE[chr(0x2160 + i)] = i + 1
    _UNICODE_ROMAN_BASE[chr(0x2170 + i)] = i + 1


def parse_cn_ordinal(text: str) -> int | None:
    """Parse a Chinese numeral (no 零 forms — the regex class excludes it)."""
    text = text.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total = 0
    section = 0  # value accumulated below the current 万
    num = 0
    for ch in text:
        if ch in _CN_DIGIT_VALUES:
            num = _CN_DIGIT_VALUES[ch]
        elif ch in _CN_UNIT_VALUES:
            unit = _CN_UNIT_VALUES[ch]
            if unit == 10000:
                section = (section + (num or 0)) or 1
                total += section * unit
                section = 0
                num = 0
            else:
                section += (num or 1) * unit
                num = 0
        else:
            return None
    return total + section + num or None


def parse_roman(text: str) -> int | None:
    """Strict-ish subtractive roman parse over I/V/X; invalid forms → None."""
    text = text.strip()
    if not text:
        return None
    if len(text) == 1 and text in _UNICODE_ROMAN_BASE:
        return _UNICODE_ROMAN_BASE[text]
    upper = text.upper()
    if any(ch not in _ROMAN_VALUES for ch in upper):
        return None
    total = 0
    prev = 0
    for ch in reversed(upper):
        val = _ROMAN_VALUES[ch]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    # Round-trip check rejects malformed sequences like IIX.
    if _to_roman(total) != upper:
        return None
    return total


def _to_roman(num: int) -> str | None:
    if not 0 < num < 40:  # I..XXXIX covers the [IVX] alphabet
        return None
    out = []
    for value, sym in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while num >= value:
            out.append(sym)
            num -= value
    return "".join(out)


def parse_alpha_ordinal(text: str) -> int | None:
    """Parse a homogeneous ASCII-letter run like ``a``, ``z``, ``aa``, ``zz``.

    Word repeated-letter labels run the letter through the alphabet and count
    the run length as the round: ``a``/``z`` are 1/26, ``aa``/``zz`` are
    27/52, ``aaa`` is 53. Mixed runs (``ab``) and runs longer than 3 letters
    are not list labels and return None.
    """
    text = text.strip()
    if not (text.isalpha() and text.isascii()):
        return None
    if not 1 <= len(text) <= 3:
        return None
    lowered = text.lower()
    if len(set(lowered)) != 1:
        return None
    letter_index = ord(lowered[0]) - ord("a") + 1
    return letter_index + 26 * (len(lowered) - 1)


#: Normalized unit ranks (smaller = shallower). Spec: 篇/部/编/卷 > 章 > 节;
#: 条 > 款 > 项; volume/part > chapter > section. EnClause units carry no
#: defined sub-order.
_UNIT_RANKS: dict[str, dict[str, int]] = {
    CN_CHAPTER: {"篇": 0, "部": 0, "编": 0, "卷": 0, "章": 1, "节": 2},
    CN_CLAUSE: {"条": 0, "款": 1, "项": 2},
    EN_CHAPTER: {"volume": 0, "part": 0, "chapter": 1, "section": 2},
}

#: EnClause abbreviation normalization (case-insensitive): Art ≡ Article,
#: Sec ≡ Section; § / ¶ are distinct units from the keyword forms.
_EN_CLAUSE_CANONICAL = {
    "art": "article",
    "article": "article",
    "sec": "section",
    "section": "section",
    "clause": "clause",
    "para": "paragraph",
    "paragraph": "paragraph",
}


def unit_rank(style_key: str, unit: str | None) -> int | None:
    """Sub-order rank of a unit word within its styleKey (None = no order)."""
    if unit is None:
        return None
    return _UNIT_RANKS.get(style_key, {}).get(unit)


@dataclass(frozen=True)
class NumberingClassification:
    """Result of classifying a paragraph's leading numbering."""

    style_key: str
    label_text: str  # the numbering prefix as written
    title_text: str  # remainder after the full pattern match
    unit: str | None = None  # normalized unit word (章/条/chapter/§/…)
    ordinal: int | None = None  # parsed ordinal value, when parseable
    raw_level: int | None = None  # MultiLevelNum: dot count + 1
    top_ordinal: int | None = None  # MultiLevelNum: leading component value
    automatic_alpha: bool = False  # explicit DOCX numFmt wins over Roman heuristics

    @property
    def priority(self) -> int:
        return STYLE_KEY_PRIORITY[self.style_key]

    def series_key(self) -> tuple:
        """Grouping key for the "same-series numbering" judgment.

        Unit-bearing styleKeys require the same normalized unit;
        MultiLevelNum groups by raw level.
        """
        if self.style_key == MULTI_LEVEL_NUM:
            return (self.style_key, self.raw_level)
        if self.style_key in (CN_CHAPTER, EN_CHAPTER, CN_CLAUSE, EN_CLAUSE):
            return (self.style_key, self.unit)
        return (self.style_key,)


def _extract_unit_and_ordinal(
    style_key: str, label: str, *, numbering_format: str | None = None
) -> tuple[str | None, int | None]:
    if style_key in (CN_CHAPTER, CN_CLAUSE):
        m = re.match(rf"^第\s*([{_CN_ORD}\d]+)\s*(.)$", label.strip())
        if not m:
            return None, None
        return m.group(2), parse_cn_ordinal(m.group(1))
    if style_key == EN_CHAPTER:
        m = re.match(r"^([A-Za-z]+)\s*(.+)$", label.strip())
        if not m:
            return None, None
        unit = m.group(1).lower()
        return unit, _parse_latin_ordinal(m.group(2), numbering_format=numbering_format)
    if style_key == EN_CLAUSE:
        stripped = label.strip()
        sym = re.match(r"^([§¶]+)\s*(.+)$", stripped)
        if sym:
            return sym.group(1)[0], _parse_latin_ordinal(
                sym.group(2), numbering_format=numbering_format
            )
        m = re.match(r"^([A-Za-z]+)\.?\s*(.+)$", stripped)
        if not m:
            return None, None
        unit = _EN_CLAUSE_CANONICAL.get(m.group(1).lower(), m.group(1).lower())
        return unit, _parse_latin_ordinal(m.group(2), numbering_format=numbering_format)
    if style_key == CN_NUM:
        return None, parse_cn_ordinal(label)
    if style_key == CN_PARENT_NUM:
        return None, parse_cn_ordinal(re.sub(r"[（()）]", "", label))
    if style_key == ROMAN_NUM:
        return None, parse_roman(label)
    if style_key == EN_NUM:
        return None, int(label) if label.strip().isdigit() else None
    if style_key == EN_ALPHA:
        return None, parse_alpha_ordinal(label)
    if style_key in (EN_DOUBLE_PAREN, EN_SINGLE_PAREN):
        inner = re.sub(r"[（()）]", "", label).strip()
        if inner.isdigit():
            return None, int(inner)
        return None, _parse_marker_ordinal(inner, numbering_format=numbering_format)
    return None, None


def _parse_marker_ordinal(
    text: str, *, numbering_format: str | None = None
) -> int | None:
    """Parse a bare list marker (no unit word), honoring DOCX provenance.

    The parenthesized patterns accept repeated-letter runs, so an automatic
    lowerRoman/upperRoman list with lvlText "(%1)" hands "(ii)" here; read as
    alphabetic that is 35, not 2. _P_ROMAN cannot claim those labels (it only
    matches a "." or "、" terminator), so the carried numFmt is the only
    evidence available. When that provenance is Roman but ``parse_roman``
    declines (a malformed run such as "vv" / "iiii"), return None — do not
    fall back to the alphabetic reading, which would invent a wrong ordinal
    ("vv" is not 48). Out-of-domain L/C/D/M labels no longer reach here at
    all: the Roman paren patterns do not accept those letters.

    Without that provenance the alphabetic reading stands, which keeps
    hand-typed markers on their existing behavior: "(i)" stays 9, disambiguated
    downstream by reclassify_single_char_romans rather than guessed here.
    """
    if numbering_format in ("lowerRoman", "upperRoman"):
        return parse_roman(text)
    return parse_alpha_ordinal(text)


def _parse_latin_ordinal(
    text: str, *, numbering_format: str | None = None
) -> int | None:
    text = text.strip()
    if text.isdigit():
        return int(text)
    if numbering_format in ("lowerLetter", "upperLetter"):
        alpha = parse_alpha_ordinal(text)
        if alpha is not None:
            return alpha
    roman = parse_roman(text)
    if roman is not None:
        return roman
    return parse_alpha_ordinal(text)


def classify_numbering(
    text: str, *, numbering_format: str | None = None
) -> NumberingClassification | None:
    """Classify the leading numbering of a paragraph (first hit wins).

    Returns None when no pattern matches OR when the matched styleKey does
    not allow an empty title and nothing follows the numbering — such a
    paragraph "falls back to body", it does NOT retry later patterns.
    """
    if not text:
        return None
    automatic_alpha = numbering_format in ("lowerLetter", "upperLetter")
    automatic_roman = numbering_format in ("lowerRoman", "upperRoman")
    match_order = _MATCH_ORDER_ROMAN_PAREN if automatic_roman else _MATCH_ORDER
    # Digit-by-digit CJK formats (ideographDigital / koreanDigital2) are only
    # decodable with the provenance the resolver carried alongside the label.
    # Translate their digits to ASCII for matching and ordinal parsing, then
    # map a bare/parenthesized hit back to its Chinese styleKey. Without
    # provenance the text is left untouched, so hand-typed labels keep their
    # existing reading.
    translation = (
        _CN_DIGITAL_TRANSLATION if numbering_format in _CN_DIGITAL_FORMATS else None
    )
    if translation is not None:
        match_order = _MATCH_ORDER_DIGITAL
    match_text = text if translation is None else text.translate(translation)
    # str.lstrip() strips exactly what the patterns' ``^\s*`` skips.
    head = match_text.lstrip()[:1]
    if not _may_open_numbering(head):
        return None
    if (head == "§" or head.isdecimal()) and _P_MULTI_LEVEL_SHAPE.match(match_text):
        # A multi-level opener is claimed by MultiLevelNum exclusively; if
        # its full rule rejects the text, the paragraph is body.
        match_order = match_order[:1]
    else:
        # Without that opener MultiLevelNum cannot match: _P_MULTI_LEVEL
        # opens with the shape (test_multi_level_opener_is_digit_or_section_sign).
        match_order = match_order[1:]
    for style_key, pattern in match_order:
        if automatic_alpha and style_key == ROMAN_NUM:
            continue
        m = pattern.match(match_text)
        if m is None:
            continue
        matched_label = m.group(1)
        # Translation is one-for-one, so spans from match_text select the same
        # characters in the original text.
        label = text[m.start(1) : m.end(1)]
        title = text[m.end() :].strip()
        if not title and style_key not in ALLOW_EMPTY_TITLE:
            return None
        unit, ordinal = _extract_unit_and_ordinal(
            style_key, matched_label, numbering_format=numbering_format
        )
        raw_level = None
        top_ordinal = None
        if style_key == MULTI_LEVEL_NUM:
            digits = re.sub(r"[§\s]", "", matched_label)
            parts = digits.split(".")
            raw_level = len(parts)
            try:
                top_ordinal = int(parts[0])
            except ValueError:
                top_ordinal = None
        if translation is not None:
            # A decoded CJK number is a Chinese list label, even though the
            # matched shape was the decimal one.
            if style_key == EN_NUM:
                style_key = CN_NUM
            elif style_key in (EN_DOUBLE_PAREN, EN_SINGLE_PAREN):
                if style_key == EN_SINGLE_PAREN:
                    # EN_SINGLE_PAREN captures only the number; the Chinese
                    # parenthesized label keeps the trailing ） it sits in.
                    label = text[m.start(1) : m.end()]
                style_key = CN_PARENT_NUM
        return NumberingClassification(
            style_key=style_key,
            label_text=label,
            title_text=title,
            unit=unit,
            ordinal=ordinal,
            raw_level=raw_level,
            top_ordinal=top_ordinal,
            automatic_alpha=automatic_alpha,
        )
    return None


_SINGLE_ROMAN_CHARS = frozenset("IVXivx")


def reclassify_single_char_romans(
    items: Sequence[NumberingClassification | None],
) -> list[NumberingClassification | None]:
    """Deferred second scan: promote ``I.``-style EnAlpha items
    to RomanNum when the same sub-document already contains at least one
    multi-char or Unicode RomanNum companion."""
    has_roman_companion = any(
        item is not None and item.style_key == ROMAN_NUM for item in items
    )
    if not has_roman_companion:
        return list(items)
    out: list[NumberingClassification | None] = []
    for item in items:
        if (
            item is not None
            and item.style_key == EN_ALPHA
            and item.label_text in _SINGLE_ROMAN_CHARS
            and not item.automatic_alpha
        ):
            out.append(
                replace(
                    item,
                    style_key=ROMAN_NUM,
                    ordinal=parse_roman(item.label_text),
                )
            )
        else:
            out.append(item)
    return out


# --- FS_base ------------------------------------------------------------------


@dataclass(frozen=True)
class FsBase:
    """Char-weighted dominant body font size and its confidence."""

    size_pt: float | None
    dominant_ratio: float  # weight share of the dominant size, 0.0-1.0
    confidence_high: bool  # dominant_ratio >= confidence threshold (CB5)


def compute_fs_base(
    weighted_sizes: Iterable[tuple[float, int]],
    *,
    confidence_ratio: float = 0.60,
) -> FsBase:
    """Compute FS_base from ``(size_pt, char_weight)`` pairs.

    The dominant size is the one covering the most characters; ties break
    toward the LARGER size. Confidence is "high" when the dominant size
    covers at least ``confidence_ratio`` of all weighted characters.
    """
    weights: dict[float, int] = {}
    total = 0
    for size_pt, chars in weighted_sizes:
        if size_pt is None or chars <= 0:
            continue
        weights[size_pt] = weights.get(size_pt, 0) + chars
        total += chars
    if not weights or total <= 0:
        return FsBase(size_pt=None, dominant_ratio=0.0, confidence_high=False)
    size, weight = max(weights.items(), key=lambda kv: (kv[1], kv[0]))
    ratio = weight / total
    return FsBase(
        size_pt=size,
        dominant_ratio=ratio,
        confidence_high=ratio >= confidence_ratio,
    )
