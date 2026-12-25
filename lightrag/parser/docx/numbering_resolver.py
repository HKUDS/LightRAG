#!/usr/bin/env python3
"""
ABOUTME: Resolves automatic numbering labels from DOCX documents
ABOUTME: Parses numbering.xml and computes rendered number strings
"""

import re
import zipfile
from defusedxml import ElementTree as ET
from typing import Dict

from lightrag.utils import logger

from .ooxml import is_on

NSMAP = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

#: lvlText of a dotted compound label once its empty placeholders are gone.
_DOTTED_COMPOUND_TEMPLATE = re.compile(r"\s*%[1-9](?:\.%[1-9])+\.?\s*")


def _parse_lvl_restart(lvl, ilvl: int) -> tuple[int | None, bool]:
    """Return ``(restartAfter, hidden)`` for an abstract w:lvl's w:lvlRestart.

    ``restartAfter`` is None for the default restart, 0 for never, else N:
    restart only after one-based levels 1..N. ``hidden`` means Word shows no
    number for the level. The mapping is in ``get_label``'s docstring.
    """
    restart_elem = lvl.find("w:lvlRestart", NSMAP)
    if restart_elem is None:
        return None, False
    try:
        value = int(restart_elem.get(f"{{{NSMAP['w']}}}val", ""))
    except ValueError:
        return None, False
    if value < 0:
        return None, False
    if value == 0 or value > ilvl + 1:
        return 0, False
    if value >= ilvl:
        return None, True
    return value, False


def _parse_level_format(lvl) -> dict:
    """Return the start value and label format a ``w:lvl`` defines."""

    def val(tag: str, default: str) -> str | None:
        elem = lvl.find(f"w:{tag}", NSMAP)
        return default if elem is None else elem.get(f"{{{NSMAP['w']}}}val")

    is_lgl = lvl.find("w:isLgl", NSMAP)
    return {
        "start": int(val("start", "1")),
        "numFmt": val("numFmt", "decimal"),
        "lvlText": val("lvlText", "%1."),
        "isLgl": is_lgl is not None and is_on(is_lgl),
    }


# Hangul readings of the ideographs ``_to_chinese`` emits (koreanCounting).
_SINO_KOREAN_READINGS = str.maketrans("一二三四五六七八九十", "일이삼사오육칠팔구십")
# ASCII digits -> their full-width forms (decimalFullWidth).
_FULLWIDTH_DIGITS = str.maketrans("0123456789", "０１２３４５６７８９")
# Native Korean number words (koreanLegal), indexed by digit; 0 is empty.
_KOREAN_LEGAL_ONES = ("", *"하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉".split())
_KOREAN_LEGAL_TENS = ("", *"열 스물 서른 마흔 쉰 예순 일흔 여든 아흔".split())


# Stored for a style whose w:ilvl is not an integer. It lies outside the OOXML
# 0-8 range, so get_label rejects it like any other out-of-range level, and as
# an explicit value it stops the basedOn chain from lending a parent's level.
_INVALID_ILVL = -1


class NumberingResolver:
    """
    Resolves paragraph numbering to rendered label strings.

    DOCX stores numbering definitions in numbering.xml:
    - abstractNum: Defines format templates (lvlText like "%1.%2.")
    - num: Links numId to abstractNumId

    Each paragraph references: numId (which definition) + ilvl (which level)
    """

    # Number format converters.
    #
    # The CJK families are NOT interchangeable — see [MS-DOCX] "numFmt
    # Extensions" for the authoritative 1 / 10 / 100 sequences:
    #   japaneseCounting / chineseCounting / taiwaneseCounting /
    #   chineseCountingThousand  -> positional counting: 一 / 十 / …
    #   ideographDigital         -> DIGIT-BY-DIGIT:      一 / 一〇 / 一〇〇
    # Chinese-locale Word/WPS writes 一二三 auto-numbering as japaneseCounting
    # (not chineseCounting), which is why both are mapped here.
    FORMAT_CONVERTERS = {
        "decimal": lambda n: str(n),
        # The other decimal spellings (ECMA-376 17.18.59): decimalZero pads
        # to two digits (01 ... 09, 10), decimalFullWidth / decimalFullWidth2
        # write each digit full width (U+FF10..U+FF19, as Japanese and
        # Chinese templates do), decimalHalfWidth is plain decimal. Each
        # renders any count, 0 included. Smart heading reads the first three
        # in plain decimal (SHADOW_DECIMAL_FORMATS).
        "decimalZero": lambda n: f"{n:02d}",
        "decimalFullWidth": lambda n: str(n).translate(_FULLWIDTH_DIGITS),
        "decimalFullWidth2": lambda n: str(n).translate(_FULLWIDTH_DIGITS),
        "decimalHalfWidth": lambda n: str(n),
        # Word repeats a letter after each alphabet: a...z, aa...zz, aaa...
        "lowerLetter": lambda n: NumberingResolver._to_alpha(n),
        "upperLetter": lambda n: NumberingResolver._to_alpha(n).upper(),
        "lowerRoman": lambda n: NumberingResolver._to_roman(n).lower(),
        "upperRoman": lambda n: NumberingResolver._to_roman(n),
        "chineseCounting": lambda n: NumberingResolver._to_chinese(n),
        "chineseCountingThousand": lambda n: NumberingResolver._to_chinese(n),
        "japaneseCounting": lambda n: NumberingResolver._to_chinese(n),
        "taiwaneseCounting": lambda n: NumberingResolver._to_chinese(n),
        "ideographDigital": lambda n: NumberingResolver._to_ideograph_digital(n),
        "ideographTraditional": lambda n: NumberingResolver._to_heavenly_stem(n),
        # Korean outline numbering (1. / 가. / 1) / 가) / (1) / (가) / ①) puts
        # these between decimal levels; rendered as decimal, 가. reads 1. like
        # its parent. Sequences per [MS-DOCX] "numFmt Extensions": ganada
        # U+AC00, U+B098, U+B2E4, ...; chosung U+3131, U+3134, U+3137, ...
        "ganada": lambda n: NumberingResolver._to_hangul_cycle(
            n, "가나다라마바사아자차카타파하"
        ),
        "chosung": lambda n: NumberingResolver._to_hangul_cycle(
            n, "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ"
        ),
        # The Korean number formats. [MS-DOCX] "numFmt Extensions" gives the
        # first three values of each: koreanCounting U+C77C, U+C774, U+C0BC
        # (일, 이, 삼); koreanDigital 일 / 일영 / 일영영 and koreanDigital2
        # 一 / 一零 / 一零零 (digit by digit); koreanLegal U+D558U+B098,
        # U+B458, U+C14B (하나, 둘, 셋). The positional counting past those
        # (10 십, 11 십일, 20 이십) and koreanLegal's native tens words (열,
        # 스물, ... 아흔) follow LibreOffice's i18npool tests and tables for
        # tdf#143526, which were checked against Word.
        # All four are in SHADOW_DECIMAL_FORMATS: smart heading detection reads
        # their labels in decimal, as before they were mapped.
        "koreanCounting": lambda n: NumberingResolver._to_korean_counting(n),
        "koreanDigital": lambda n: NumberingResolver._to_digit_by_digit(
            n, "영일이삼사오육칠팔구"
        ),
        "koreanDigital2": lambda n: NumberingResolver._to_digit_by_digit(
            n, "零一二三四五六七八九"
        ),
        "koreanLegal": lambda n: NumberingResolver._to_korean_legal(n),
        "decimalEnclosedCircle": lambda n: NumberingResolver._to_enclosed_circle(n, 20),
        # Per [MS-OI29500] 17.18.59 note s, Word draws only ①-⑩ for this one
        # and renders decimal from 11 on, so the fallback past ⑩ IS Word's
        # rendering and needs no LIMITED_DOMAIN_FORMATS entry.
        "decimalEnclosedCircleChinese": lambda n: NumberingResolver._to_enclosed_circle(
            n, 10
        ),
        "bullet": lambda n: "•",
        "none": lambda n: "",
    }

    #: numFmt -> the largest count its converter actually renders. Outside the
    #: domain the label degrades to the decimal string, which is legible and
    #: obviously not a Chinese numeral (unlike the silent decimal default for an
    #: UNMAPPED numFmt, where `（1）` passes for `（一）`). The counting families
    #: all share ``_to_chinese``'s 1-99 domain, but they do NOT share a single
    #: rendering above it: per [MS-DOCX] "numFmt Extensions" chineseCounting /
    #: taiwaneseCounting switch to a U+25CB digit-by-digit form at 100 (一○○)
    #: while chineseCountingThousand keeps counting (一百) — three renderings, no
    #: corpus document that reaches any of them, so none is implemented. This
    #: table exists to make the event FINDABLE: a real document that gets there
    #: is the evidence needed to implement the right one. The Roman cutoff is
    #: the converter's own (standard Roman numerals stop at 3999), not a
    #: rendering choice; ideographTraditional renders only the ten Heavenly
    #: Stems, and what Word shows past 癸 is likewise unimplemented. So is
    #: decimalEnclosedCircle past ⑳: ECMA-376 lets the sequence drop the circle
    #: from 21, and [MS-OI29500] does not say what Word draws there.
    #: ganada / chosung need no entry: Word restarts them after 14 (see
    #: :meth:`_to_hangul_cycle`), so every positive count has a rendering.
    #: Nor does decimalEnclosedCircleChinese, whose decimal past ⑩ is what
    #: Word itself draws ([MS-OI29500] 17.18.59 note s).
    #: koreanCounting shares ``_to_chinese``'s 1-99 domain and koreanLegal's
    #: native words stop at 아흔아홉 (99); what Word draws from 100 on is
    #: unimplemented for both. Per [MS-OI29500] 17.18.59 note bb Word renders
    #: koreanLegal >= 100 with the koreanCounting procedure (and per note n
    #: nothing past 9,999,999); that is left unimplemented and recorded here
    #: rather than guessed. koreanDigital / koreanDigital2 go digit by digit
    #: with no upper bound here, although Word renders nothing for
    #: koreanDigital2 above 999,999 (note j) or for any format above
    #: 2,147,483,647 (note o) -- the same unmodelled gap ideographDigital has.
    #:
    #: This table carries the UPPER bound only; the lower one is shared by
    #: every converter and lives in :data:`POSITIVE_DOMAIN_FORMATS`.
    LIMITED_DOMAIN_FORMATS = {
        "lowerLetter": 78,
        "upperLetter": 78,
        "lowerRoman": 3999,
        "upperRoman": 3999,
        "ideographTraditional": 10,
        "chineseCounting": 99,
        "chineseCountingThousand": 99,
        "japaneseCounting": 99,
        "taiwaneseCounting": 99,
        "koreanCounting": 99,
        "koreanLegal": 99,
        "decimalEnclosedCircle": 20,
    }

    #: numFmts smart heading detection reads in decimal. Hangul and
    #: digit-by-digit CJK labels are not something smart_heading can read: its
    #: patterns skip them or read them positionally (一一 as 1) in every
    #: template (일., 1.일, 一.一., 第一零章), and its prose checks take the
    #: unrecognized label for a sentence (일. 추진 배경 counts two). So
    #: :meth:`get_label` also renders :attr:`last_shadow_label` with these
    #: placeholders in decimal, and the smart pass runs on that rendering
    #: while the document text keeps Word's label
    #: (``parse_document._smart_heading_view``). Decimal is what these
    #: formats rendered as before they had converters, so smart heading
    #: results for them are unchanged. ganada / chosung are not here: a
    #: decimal shadow would repeat the parent level's "1." and merge the two
    #: levels; they have :attr:`SHADOW_LETTER_FORMATS` instead.
    #: decimalZero and the full-width decimals are here for the same reason:
    #: they rendered as plain decimal before they had converters, and only a
    #: shadowed format counts as a number leading a compound label, so
    #: without one 01.b would read as its parent's 01. instead of as 1.2.
    #: One accepted difference: where the homophone veto rejects the decimal
    #: reading (spaCy tags 2.2.1 基础设施层), ``_shadow_text`` keeps Word's
    #: label, and unlike a Hangul one 02.02.01 / ２.２.１ still reads as
    #: numbering. An automatic label is real numbering, so this only removes
    #: a level gap the decimal reading leaves.
    SHADOW_DECIMAL_FORMATS = frozenset(
        {
            "koreanCounting",
            "koreanDigital",
            "koreanDigital2",
            "koreanLegal",
            "decimalZero",
            "decimalFullWidth",
            "decimalFullWidth2",
        }
    )

    #: numFmts smart heading detection reads as lowerLetter, and only in a
    #: single-placeholder label of one of the three forms Korean outlines use
    #: (lvlText "%N.", "%N)" or "(%N)": 가. reads as a., 가) as a), (가) as
    #: (a), ㄱ. as a.). The rules a change must keep:
    #:
    #: - These three forms only. 가) and (가) share EnSingleParen /
    #:   EnDoubleParen with 1) and (1); series grouping keeps their letter
    #:   and digit markers apart (``NumberingClassification.series_key``),
    #:   which is what lets them be read at all.
    #: - The shadow follows the counter, not Word's 14-letter cycle: item 15
    #:   shows 가. in Word and reads as o., so it is not taken for item 1.
    #: - The shadow stops at lowerLetter's 78: past it :meth:`_to_alpha`
    #:   degrades to decimal, which would read as the parent's "1." level.
    #:   Such a label keeps Word's rendering and has no shadow.
    #: - The smart pass must also read the record's format as lowerLetter
    #:   (``parse_document._smart_heading_view``); otherwise i. / v. / x. are
    #:   promoted to Roman numerals beside a Roman heading such as Ⅰ.
    #: - One source per letter series. A letter shadow reads as a. / a) / (a)
    #:   whatever it came from, so a.-parents over 가.-children, 가. over ㄱ.,
    #:   or 가) at two list levels would collapse into one series and one
    #:   level. A letter shadow is therefore taken only when every
    #:   letter-shadowed label of its series (the shadow's ``series_key``:
    #:   the dotted, the single-paren and the double-paren letters are three)
    #:   comes from one list level (:attr:`last_letter_shadow_source`) and
    #:   no other label reads in that series
    #:   (``parse_document._allowed_letter_shadows``); otherwise that
    #:   series' Hangul labels stay unread, as before they had a shadow.
    #:
    #: Accepted residue: where a series falls back, its labels stay
    #: mis-levelled as before they had a shadow.
    SHADOW_LETTER_FORMATS = frozenset({"ganada", "chosung"})

    #: numFmts whose converter renders from 1 upward and degrades to the decimal
    #: string below that, exactly as an over-limit count degrades above the
    #: LIMITED_DOMAIN_FORMATS entry. A zero or negative counter is reachable from
    #: an untrusted w:start / w:startOverride, so the fallback is load-bearing —
    #: and, like the upper bound, must be RECORDED rather than silent.
    #:
    #: Derived by exclusion so a newly mapped numFmt is covered by default: only
    #: the decimal family, bullet and none render any count faithfully and are
    #: left out. A future converter that genuinely renders 0 must be excluded
    #: here too — the derivation errs toward a spurious warning rather than a
    #: silent wrong label.
    POSITIVE_DOMAIN_FORMATS = frozenset(FORMAT_CONVERTERS) - {
        "decimal",
        "decimalZero",
        "decimalFullWidth",
        "decimalFullWidth2",
        "decimalHalfWidth",
        "bullet",
        "none",
    }

    def __init__(self, docx_path: str, *, warnings: Dict | None = None):
        self.abstract_nums: Dict[str, dict] = {}  # abstractNumId -> level definitions
        # abstractNumId -> {styleId -> ilvl}: per-level w:pStyle links. Word ties
        # a multilevel list's levels to heading styles here; used to recover a
        # paragraph's ilvl when its (direct or style-inherited) numPr omits it.
        self.abstract_pstyle: Dict[str, Dict[str, int]] = {}
        self.num_to_abstract: Dict[str, str] = {}  # numId -> abstractNumId
        self.counters: Dict[
            str, Dict[int, int]
        ] = {}  # numId -> {ilvl -> current_count}
        # numId -> the list it numbers in: the first numId of a run of
        # numIds that continue one another's counters (see the merge in
        # get_label). Two numIds of one abstractNum that do not continue
        # each other (a table between them) are two lists.
        self.list_of_num: Dict[str, str] = {}
        self.start_overrides: Dict[
            str, Dict[int, int]
        ] = {}  # numId -> {ilvl -> start_value}
        # numId -> {ilvl -> level format} from w:lvlOverride/w:lvl.
        self.level_overrides: Dict[str, Dict[int, dict]] = {}
        # abstractNumId -> numbering style whose list it uses (w:numStyleLink).
        self.num_style_links: Dict[str, str] = {}
        # numIds whose w:startOverride restart has happened (see get_label).
        self.restarted_nums: set[str] = set()
        # numId -> {ilvl -> number shown for that level in deeper labels} when
        # it differs from the counter (a parent the restart skipped over).
        # Every write of a counter clears its entry, so none outlives it.
        self.shown_counts: Dict[str, Dict[int, int]] = {}
        self.style_numpr: Dict[
            str, dict
        ] = {}  # styleId -> {numId, ilvl} from styles.xml
        self.style_based_on: Dict[str, str] = {}  # styleId -> basedOn styleId
        # Smart numbering merge state (Word's rendering behavior)
        self.last_numId: str = None  # Previous paragraph's numId
        self.last_abstract_id: str = None  # Previous paragraph's abstractNumId
        self.last_style_id: str = None  # Previous paragraph's style ID
        # numFmt of the label get_label() rendered most recently; None when
        # that paragraph carried no automatic numbering. Reset on every
        # get_label call, so a reader never sees an earlier paragraph's value.
        self.last_label_format: str | None = None
        # The label as smart heading reads it: SHADOW_DECIMAL_FORMATS
        # placeholders in decimal, a SHADOW_LETTER_FORMATS label in
        # lowerLetter, and a compound label that leads with a number and has
        # any non-decimal placeholder all in decimal. None when no
        # placeholder was shadowed. Reset with last_label_format.
        self.last_shadow_label: str | None = None
        # (abstractNumId, level) of the placeholder a SHADOW_LETTER_FORMATS
        # shadow rendered, None for any other label: which list level the
        # letter series comes from. Reset with last_label_format.
        self.last_letter_shadow_source: tuple[str, int] | None = None
        # (list, level) of a numbered paragraph's own list level, the list
        # named as in list_of_num, None for a paragraph in no list (its label
        # may render empty); and whether
        # last_shadow_label is a compound shadow (all placeholders in
        # decimal). The caller judges compound shadows by the document's
        # lists. Reset with last_label_format.
        self.last_list_level: tuple[str, int] | None = None
        self.last_shadow_is_compound = False
        # For a compound shadow, the shadow the label would have without it
        # (None when no placeholder is shadowed then): what the caller falls
        # back to when it leaves the compound shadow out.
        self.last_plain_shadow_label: str | None = None
        # numFmt values this resolver cannot render, collected the first time
        # each is hit. An unknown numFmt is a legitimate OOXML value we simply
        # do not implement (not corruption), so the label still degrades to
        # decimal — but never silently: a wrong-looking-yet-plausible label is
        # harder to notice than an outright error.
        self.unsupported_formats: set[str] = set()
        # numFmt values that ARE implemented but were asked for a count outside
        # their converter's domain — above LIMITED_DOMAIN_FORMATS or, for a
        # POSITIVE_DOMAIN_FORMATS member, below 1 — collected the first time
        # each is hit.
        self.out_of_range_formats: set[str] = set()
        self._warnings = warnings
        self._parse_numbering_xml(docx_path)
        self._parse_styles_xml(docx_path)
        self._resolve_num_style_links()

    def _resolve_num_style_links(self) -> None:
        """Give each abstractNum that only names a list style that style's levels.

        A list with a Word list style applied writes ``w:numStyleLink`` in place
        of its levels. The style's numPr names the numId that has them.
        """
        for abstract_id, style_id in self.num_style_links.items():
            entry = self._get_numbering_from_style(style_id) or {}
            target = self.num_to_abstract.get(entry.get("numId"))
            if target in self.abstract_nums:
                self.abstract_nums[abstract_id] = self.abstract_nums[target]
                if target in self.abstract_pstyle:
                    self.abstract_pstyle[abstract_id] = self.abstract_pstyle[target]

    def _levels_of(self, num_id: str, abstract_id: str) -> dict:
        """The levels ``num_id`` numbers with: its abstractNum's, with the
        format of each level that a ``w:lvlOverride/w:lvl`` redefines."""
        levels = self.abstract_nums[abstract_id]
        overrides = self.level_overrides.get(num_id)
        if not overrides:
            return levels
        return levels | {i: levels.get(i, {}) | o for i, o in overrides.items()}

    def _note_unsupported_format(self, num_fmt: str) -> None:
        """Record an unrenderable numFmt once. Must never raise: the callers
        (:meth:`get_label` / :meth:`_format_label`) swallow exceptions to keep
        document parsing alive, so a raise here would be invisible."""
        if not num_fmt or num_fmt in self.unsupported_formats:
            return
        self.unsupported_formats.add(num_fmt)
        logger.warning(
            "Unsupported numbering format '%s' rendered as decimal; "
            "auto-numbering labels for those paragraphs may be wrong",
            num_fmt,
        )
        if self._warnings is not None:
            self._warnings["numbering_unsupported_formats"] = len(
                self.unsupported_formats
            )

    def _note_out_of_range(self, num_fmt: str, count: int) -> None:
        """Record a count a SUPPORTED numFmt cannot render, once per numFmt.

        BOTH ends of the domain count: a converter degrades to decimal below 1
        just as it does above its LIMITED_DOMAIN_FORMATS limit, and a caller
        reading the warnings must be able to see either.

        Same contract as :meth:`_note_unsupported_format`: must never raise
        (the callers swallow exceptions, so a raise here would be invisible),
        and the label still renders — as decimal — rather than failing the
        document.
        """
        limit = self.LIMITED_DOMAIN_FORMATS.get(num_fmt)
        out_of_range = (count < 1 and num_fmt in self.POSITIVE_DOMAIN_FORMATS) or (
            limit is not None and count > limit
        )
        if not out_of_range or num_fmt in self.out_of_range_formats:
            return
        self.out_of_range_formats.add(num_fmt)
        logger.warning(
            "Numbering format '%s' cannot render count %d (renders %s); "
            "those labels fall back to decimal",
            num_fmt,
            count,
            f"1-{limit}" if limit is not None else "1 and up",
        )
        if self._warnings is not None:
            self._warnings["numbering_out_of_range_formats"] = len(
                self.out_of_range_formats
            )

    def _parse_numbering_xml(self, docx_path: str):
        """Parse numbering.xml from DOCX archive"""
        try:
            with zipfile.ZipFile(docx_path, "r") as zf:
                if "word/numbering.xml" not in zf.namelist():
                    return

                tree = ET.parse(zf.open("word/numbering.xml"))
                root = tree.getroot()

                # Parse abstractNum definitions
                for abstract in root.findall(".//w:abstractNum", NSMAP):
                    abstract_id = abstract.get(f"{{{NSMAP['w']}}}abstractNumId")
                    levels = {}
                    pstyle_map: Dict[str, int] = {}

                    for lvl in abstract.findall("w:lvl", NSMAP):
                        ilvl = int(lvl.get(f"{{{NSMAP['w']}}}ilvl"))

                        # Per-level style link (multilevel-list-linked-to-styles).
                        # First binding wins on conflict; never raise on bad XML.
                        pstyle_elem = lvl.find("w:pStyle", NSMAP)
                        if pstyle_elem is not None:
                            pstyle_val = pstyle_elem.get(f"{{{NSMAP['w']}}}val")
                            if pstyle_val and pstyle_val not in pstyle_map:
                                pstyle_map[pstyle_val] = ilvl

                        restart_after, hidden = _parse_lvl_restart(lvl, ilvl)
                        levels[ilvl] = {
                            **_parse_level_format(lvl),
                            "restartAfter": restart_after,
                            "hidden": hidden,
                        }

                    self.abstract_nums[abstract_id] = levels
                    if pstyle_map:
                        self.abstract_pstyle[abstract_id] = pstyle_map
                    link = abstract.find("w:numStyleLink", NSMAP)
                    if link is not None and not levels:
                        self.num_style_links[abstract_id] = link.get(
                            f"{{{NSMAP['w']}}}val"
                        )

                # Parse num -> abstractNum mapping and startOverride
                for num in root.findall(".//w:num", NSMAP):
                    num_id = num.get(f"{{{NSMAP['w']}}}numId")
                    abstract_ref = num.find("w:abstractNumId", NSMAP)
                    if abstract_ref is not None:
                        self.num_to_abstract[num_id] = abstract_ref.get(
                            f"{{{NSMAP['w']}}}val"
                        )

                    # Parse lvlOverride for this num: a start value, a new
                    # definition of the level, or both
                    for lvl_override in num.findall("w:lvlOverride", NSMAP):
                        ilvl = int(lvl_override.get(f"{{{NSMAP['w']}}}ilvl"))
                        start_override = lvl_override.find("w:startOverride", NSMAP)
                        if start_override is not None:
                            start_val = int(start_override.get(f"{{{NSMAP['w']}}}val"))
                            if num_id not in self.start_overrides:
                                self.start_overrides[num_id] = {}
                            self.start_overrides[num_id][ilvl] = start_val
                        lvl = lvl_override.find("w:lvl", NSMAP)
                        if lvl is not None:
                            self.level_overrides.setdefault(num_id, {})[ilvl] = (
                                _parse_level_format(lvl)
                            )
        except Exception:
            # Silently ignore parsing errors - document may not have numbering
            pass

    def _parse_styles_xml(self, docx_path: str):
        """Parse styles.xml to get style-inherited numbering definitions"""
        try:
            with zipfile.ZipFile(docx_path, "r") as zf:
                if "word/styles.xml" not in zf.namelist():
                    return

                tree = ET.parse(zf.open("word/styles.xml"))
                root = tree.getroot()

                # Parse style definitions
                for style in root.findall(".//w:style", NSMAP):
                    style_id = style.get(f"{{{NSMAP['w']}}}styleId")
                    if not style_id:
                        continue

                    # Check for basedOn (style inheritance)
                    based_on = style.find("w:basedOn", NSMAP)
                    if based_on is not None:
                        parent_id = based_on.get(f"{{{NSMAP['w']}}}val")
                        if parent_id:
                            self.style_based_on[style_id] = parent_id

                    # Check for numPr in style's pPr. numId and ilvl are
                    # recorded independently: a style may write only one of
                    # them and inherit the other down the basedOn chain. None
                    # marks "absent" (distinct from an explicit ilvl=0).
                    pPr = style.find("w:pPr", NSMAP)
                    if pPr is not None:
                        numPr = pPr.find("w:numPr", NSMAP)
                        if numPr is not None:
                            num_id_elem = numPr.find("w:numId", NSMAP)
                            ilvl_elem = numPr.find("w:ilvl", NSMAP)
                            num_id = (
                                num_id_elem.get(f"{{{NSMAP['w']}}}val")
                                if num_id_elem is not None
                                else None
                            )
                            ilvl = None
                            if ilvl_elem is not None:
                                try:
                                    ilvl = int(ilvl_elem.get(f"{{{NSMAP['w']}}}val"))
                                except (TypeError, ValueError):
                                    # Treated like an out-of-range level: the
                                    # style's paragraphs get no label, and the
                                    # rest of styles.xml is still parsed.
                                    ilvl = _INVALID_ILVL
                            if num_id is not None or ilvl is not None:
                                self.style_numpr[style_id] = {
                                    "numId": num_id,
                                    "ilvl": ilvl,
                                }
        except Exception:
            # Silently ignore parsing errors
            pass

    def _get_numbering_from_style(self, style_id: str, visited=None) -> dict:
        """
        Get numbering definition from style, following the basedOn chain.

        numId and ilvl are inherited INDEPENDENTLY (OOXML numPr child-level
        merge), as Word renders it: a derived style that writes only numId
        keeps the parent's ilvl, and one that writes only ilvl keeps the
        parent's numId. ``numId`` is taken from the nearest ancestor (incl.
        self) that defines it; ``ilvl`` from the nearest ancestor that defines
        it EXPLICITLY (styles that omit w:ilvl store ilvl=None).

        Args:
            style_id: Style ID to look up
            visited: Set of visited style IDs (to prevent circular references)

        Returns:
            dict with 'numId' and 'ilvl', either of which may be None (a chain
            that writes only ilvl still lends it to a paragraph's direct
            numId), or None if no style in the chain writes either.
        """
        if visited is None:
            visited = set()

        num_id = None
        ilvl = None
        sid = style_id
        while sid and sid not in visited:
            visited.add(sid)
            entry = self.style_numpr.get(sid)
            if entry:
                if num_id is None and entry.get("numId") is not None:
                    num_id = entry["numId"]
                if ilvl is None and entry.get("ilvl") is not None:
                    ilvl = entry["ilvl"]
            if num_id is not None and ilvl is not None:
                break
            sid = self.style_based_on.get(sid)

        if num_id is None and ilvl is None:
            return None
        return {"numId": num_id, "ilvl": ilvl}

    def _resolve_ilvl_by_pstyle(self, num_id: str, style_id: str):
        """
        Recover ilvl from the abstractNum's per-level w:pStyle link.

        When a paragraph's numbering omits ilvl, Word derives it from the
        multilevel list's style link: the level whose w:pStyle matches the
        paragraph's style (or one of its basedOn ancestors). Returns the
        matched ilvl, or None.
        """
        if not style_id:
            return None
        abstract_id = self.num_to_abstract.get(num_id)
        pstyle_map = self.abstract_pstyle.get(abstract_id)
        if not pstyle_map:
            return None
        sid = style_id
        seen = set()
        while sid and sid not in seen:
            seen.add(sid)
            if sid in pstyle_map:
                return pstyle_map[sid]
            sid = self.style_based_on.get(sid)
        return None

    def reset_tracking_state(self):
        """
        Reset numbering tracking state.

        Call this when encountering structural breaks that should
        interrupt numbering continuity:
        - Section breaks (sectPr)
        - Table boundaries (before and after tables)

        This prevents incorrect numbering continuation across
        document structure boundaries.
        """
        self.last_numId = None
        self.last_abstract_id = None
        self.last_style_id = None

    def get_label(self, para_element) -> str:
        """
        Get rendered numbering label for a paragraph.

        Checks both direct numPr and style-inherited numbering. Direct numPr
        is a paragraph-local override and applies only to the current
        paragraph; subsequent paragraphs that carry only pStyle fall back to
        the style's numPr declared in styles.xml.

        These rules match Microsoft Word's rendering (checked by opening probe
        documents in Word); keep them when changing this method:

        - numId and ilvl are independent overrides: a paragraph that writes
          only ``w:ilvl`` keeps the numId of its style and renders at its own
          level (style list ``1.``/``a)``, paragraph ilvl=1 -> ``a)``). The
          same holds down the style's basedOn chain: each of the two comes
          from the nearest style that writes it, so a style that writes only
          ilvl lends its level to an inherited or direct numId (base style
          numId, child style ilvl=1: base, child, child, base -> ``1. a) b)
          2.``). With no numId anywhere there is no label.
        - A list may start below level 0. The skipped parent levels take their
          start value and count as used, so the next parent-level item shows
          the following number: ``a) b)`` then ``2.``, and ``1.1.1.`` then
          ``2.`` then ``2.1.``. Do not "fix" this to restart at ``1.``.
        - By default, a deeper level restarts after any item at a higher level
          (``a) b) 2. a)``).
        - ``w:lvlRestart`` on abstract level ``i`` (zero-based) changes that,
          as Word for Mac renders it: ``0`` never restarts (``a) b) 2. c)``);
          ``N`` below ``i`` restarts only after an item at one-based levels
          1..N (only N = 1 checked); ``N`` equal to ``i`` or ``i + 1`` hides
          the level's number, in its own label and as a placeholder of a
          deeper level (``1.1..1.``); a larger ``N`` never restarts. Word
          ignores the element inside ``w:lvlOverride/w:lvl``. WPS Office
          differs: it renders ``N`` equal to ``i`` as the default.
        - ``w:startOverride`` (Word's "Restart numbering" writes a new numId
          carrying one) counts only when the numId overrides level 0; a
          numId overriding deeper levels alone numbers as if it had none.
          It restarts the list once, at the numId's first paragraph on an
          overridden level, and only from that level down: a merged numId's
          earlier items continue the shared counters (``1. 1.1.`` then the
          new numId ``1.2.`` then ``5.``), a skipped parent shows its
          abstract start until then (``1.1. 5. 5.1.``), and a level above
          the restart keeps counting (overrides 5/7, first item at level 1:
          ``1.7.`` then ``2.``). A parent the restart itself skips counts
          from its override but shows its abstract start (overrides 5/7,
          standalone, first item at level 1: ``1.7. 1.8. 6.``). Afterwards
          the overrides are the numId's start values (``5. 5.7. 6. 6.7.``,
          and a skipped level 1: ``5. 5.7.1. 5.8.``), and switching back to
          the original numId continues the restarted count (``1. 1. 2. 3.``).

        By design, not from Word: a direct ilvl that is not an integer or lies
        outside 0-8 yields no label. It does not fall back to the style's
        level, which would show a number the document never asked for. A
        style's ilvl is treated the same way: an unusable one yields no label
        for that style's paragraphs (not its parent's level), unless the
        paragraph writes a valid ilvl of its own.

        Args:
            para_element: lxml Element for <w:p>

        Returns:
            Rendered label string (e.g., "1.1", "a)", "第一章") or empty string
        """
        self.last_label_format = None
        self.last_shadow_label = None
        self.last_letter_shadow_source = None
        self.last_list_level = None
        self.last_shadow_is_compound = False
        self.last_plain_shadow_label = None
        try:
            pPr = para_element.find(f"{{{NSMAP['w']}}}pPr")
            if pPr is None:
                return ""

            num_id = None
            ilvl = None  # None = "unresolved"; a real ilvl may legitimately be 0
            style_id = None

            # Get pStyle (if present)
            pStyle = pPr.find(f"{{{NSMAP['w']}}}pStyle")
            if pStyle is not None:
                style_id = pStyle.get(f"{{{NSMAP['w']}}}val")

            # numId and ilvl are independent paragraph-local overrides. Either
            # may inherit from the style when absent; explicit ilvl=0 is kept.
            numPr = pPr.find(f"{{{NSMAP['w']}}}numPr")
            if numPr is not None:
                num_id_elem = numPr.find(f"{{{NSMAP['w']}}}numId")
                ilvl_elem = numPr.find(f"{{{NSMAP['w']}}}ilvl")

                if num_id_elem is not None:
                    num_id = num_id_elem.get(f"{{{NSMAP['w']}}}val")
                if ilvl_elem is not None:
                    ilvl = int(ilvl_elem.get(f"{{{NSMAP['w']}}}val"))

            # Fall back to style-inherited numbering for a MISSING numId AND/OR
            # a missing ilvl. Gating on ``ilvl is None`` too (not just num_id)
            # covers a direct numPr that carries numId but omits ilvl: the
            # direct numId is preserved, only the ilvl is borrowed from the
            # style's basedOn chain. Direct numPr stays a paragraph-local
            # override — the tracking state below keys off the resolved num_id.
            if num_id is None or ilvl is None:
                if style_id:
                    style_num = self._get_numbering_from_style(style_id)
                    if style_num:
                        if num_id is None:
                            num_id = style_num["numId"]
                        if ilvl is None:
                            ilvl = style_num["ilvl"]

            # If still no numbering found, clear state and return empty
            if num_id is None:
                # We should use list structure breaking logic to reset last_numId, last_abstract_id and last_style_id
                return ""

            # ilvl still unresolved: recover from the abstractNum's per-level
            # pStyle link (multilevel-list-linked-to-styles), else default 0.
            if ilvl is None:
                ilvl = self._resolve_ilvl_by_pstyle(num_id, style_id)
            if ilvl is None:
                ilvl = 0

            # OOXML defines w:ilvl over 0-8 (ECMA-376 ST_DecimalNumber for
            # numbering levels). ilvl can reach here from numbering.xml,
            # styles.xml, or a direct paragraph numPr -- none of those parse
            # sites bound it, so a crafted document can smuggle an
            # arbitrarily large value through. Below, it drives range(ilvl)
            # and _format_label's range(ilvl + 1): unbounded, that turns one
            # tiny paragraph into a CPU-bound loop of that many iterations.
            if not 0 <= ilvl <= 8:
                self.last_numId = None
                self.last_abstract_id = None
                return ""

            # Get abstract definition
            abstract_id = self.num_to_abstract.get(num_id)
            if abstract_id is None or abstract_id not in self.abstract_nums:
                # Clear state for invalid numbering
                self.last_numId = None
                self.last_abstract_id = None
                return ""

            levels = self._levels_of(num_id, abstract_id)
            if ilvl not in levels:
                # Clear state for invalid level
                self.last_numId = None
                self.last_abstract_id = None
                return ""

            # Smart numbering merge: (Word's rendering behavior)
            # When consecutive paragraphs have different numId but same abstractNumId,
            # Word continues the numbering sequence rather than restarting.
            # This happens regardless of whether the numId is new or style matches.
            # w:startOverride restarts it as the docstring states.

            if (
                self.last_numId is not None
                and self.last_numId != num_id
                and self.last_abstract_id == abstract_id
                and self.last_numId in self.counters
            ):
                # Merge: copy previous numId's counter to current numId
                self.counters[num_id] = self.counters[self.last_numId].copy()
                self.shown_counts[num_id] = dict(
                    self.shown_counts.get(self.last_numId, {})
                )
                self.list_of_num[num_id] = self.list_of_num.get(
                    self.last_numId, self.last_numId
                )

            # Initialize/update counter
            if num_id not in self.counters:
                self.counters[num_id] = {}

            # w:startOverride counts only on a numId that overrides level 0.
            # Its restart happens once, at the numId's first paragraph on an
            # overridden level; from then on the overrides are the numId's
            # start values.
            overrides = self.start_overrides.get(num_id, {})
            if 0 not in overrides:
                overrides = {}
            restarting = ilvl in overrides and num_id not in self.restarted_nums
            if restarting:
                self.restarted_nums.add(num_id)
                for k in [k for k in self.counters[num_id] if k >= ilvl]:
                    del self.counters[num_id][k]
                if ilvl == 0:
                    self.list_of_num[num_id] = num_id
            if num_id not in self.restarted_nums:
                overrides = {}

            # Initialize all parent levels if not present (for deep nested
            # numbering). They count as used, as in Word: see the docstring.
            shown = self.shown_counts.setdefault(num_id, {})
            for i in range(ilvl):
                if i not in self.counters[num_id] and i in levels:
                    self.counters[num_id][i] = overrides.get(i, levels[i]["start"])
                    shown.pop(i, None)
                    # A parent skipped by the restart counts from its
                    # override but shows its abstract start.
                    if restarting and i in overrides:
                        shown[i] = levels[i]["start"]

            # Reset the deeper levels this item restarts: every one by
            # default; one with w:lvlRestart N only when ilvl < N (0 = never).
            for i in range(ilvl + 1, 10):
                restart_after = levels.get(i, {}).get("restartAfter")
                if restart_after is None or ilvl < restart_after:
                    self.counters[num_id].pop(i, None)

            # Initialize current level if needed
            shown.pop(ilvl, None)
            if ilvl not in self.counters[num_id]:
                self.counters[num_id][ilvl] = overrides.get(ilvl, levels[ilvl]["start"])
            else:
                self.counters[num_id][ilvl] += 1

            # Format the label using lvlText template. _format_label records
            # last_label_format itself: only it knows which placeholder
            # actually supplied the leading token.
            label = (
                ""
                if levels[ilvl].get("hidden")
                else self._format_label(num_id, ilvl, levels)
            )
            # The list level holds even when the label renders empty (a
            # hidden level, numFmt none): the paragraph is still in the list.
            self.last_list_level = (self.list_of_num.get(num_id, num_id), ilvl)

            # Update tracking state for next paragraph
            self.last_numId = num_id
            self.last_abstract_id = abstract_id
            self.last_style_id = style_id

            return label
        except Exception:
            # Return empty on any error to avoid breaking document parsing
            return ""

    def _format_label(self, num_id: str, ilvl: int, levels: dict) -> str:
        """Format label string by replacing %1, %2, etc.

        Also records :attr:`last_label_format`: the numFmt of the placeholder
        that supplied the label's LEADING token. That is not necessarily the
        current level's numFmt — a valid lvlText may reference only an
        ancestor level (an ilvl-1 lowerLetter level with lvlText "%1." renders
        its lowerRoman parent), and the heading classifier reads the leading
        token, so tagging it with the current level's format makes it read
        "ii" as alphabetic 35 instead of Roman 2.

        A placeholder that renders empty (numFmt "none") contributes no token
        and is skipped, so the leading token of "%1%2." with a "none" level 0
        is still attributed to level 1.
        """
        try:
            lvl_text = levels[ilvl]["lvlText"]
            result = lvl_text
            # The smart-heading rendering, built alongside Word's label.
            shadow = lvl_text
            shadowed = False
            letter_source: tuple[str, int] | None = None
            # The all-decimal rendering, for a mixed compound label (below),
            # and the template less its empty placeholders.
            decimal_shadow = lvl_text
            rendered_template = lvl_text
            rendered = 0
            non_decimal = False
            compound = False
            plain_shadow: str | None = None
            current_is_lgl = levels[ilvl].get("isLgl", False)
            # numFmt of the leftmost placeholder that actually substituted a
            # NON-EMPTY token, by its position in the ORIGINAL template
            # (earlier substitutions shift offsets in `result`).
            leading_fmt: str | None = None
            leading_pos: int | None = None
            # Whether the smart pass reads that level's own label as a number.
            leading_decimal = False

            for i in range(ilvl + 1):
                if levels.get(i, {}).get("hidden"):
                    # A level Word hides renders empty in deeper templates.
                    result = result.replace(f"%{i + 1}", "")
                    shadow = shadow.replace(f"%{i + 1}", "")
                    decimal_shadow = decimal_shadow.replace(f"%{i + 1}", "")
                    rendered_template = rendered_template.replace(f"%{i + 1}", "")
                elif i in levels and i in self.counters.get(num_id, {}):
                    num_fmt = levels[i]["numFmt"]
                    if current_is_lgl and i < ilvl:
                        num_fmt = "decimal"
                    count = self.shown_counts.get(num_id, {}).get(
                        i, self.counters[num_id][i]
                    )
                    converter = self.FORMAT_CONVERTERS.get(num_fmt)
                    if converter is None:
                        self._note_unsupported_format(num_fmt)
                        converter = str
                    else:
                        self._note_out_of_range(num_fmt, count)
                    formatted = converter(count)
                    placeholder = f"%{i + 1}"
                    pos = lvl_text.find(placeholder)
                    if (
                        formatted
                        and pos != -1
                        and (leading_pos is None or pos < leading_pos)
                    ):
                        leading_pos = pos
                        leading_fmt = num_fmt
                        # By the level's own format: isLgl renders an
                        # ancestor in decimal here, not in its own label.
                        own_fmt = levels[i]["numFmt"]
                        own = self.FORMAT_CONVERTERS.get(own_fmt, str)
                        leading_decimal = (
                            own(count) == str(count)
                            or own_fmt in self.SHADOW_DECIMAL_FORMATS
                        )
                    if num_fmt in self.SHADOW_DECIMAL_FORMATS and pos != -1:
                        shadowed = True
                        shadow = shadow.replace(placeholder, str(count))
                    elif (
                        num_fmt in self.SHADOW_LETTER_FORMATS
                        and lvl_text.strip()
                        in (f"{placeholder}.", f"{placeholder})", f"({placeholder})")
                        and 1 <= count <= self.LIMITED_DOMAIN_FORMATS["lowerLetter"]
                    ):
                        # Rules and bounds: SHADOW_LETTER_FORMATS.
                        shadowed = True
                        letter_source = (self.num_to_abstract.get(num_id, num_id), i)
                        shadow = shadow.replace(placeholder, self._to_alpha(count))
                    else:
                        shadow = shadow.replace(placeholder, formatted)
                    result = result.replace(placeholder, formatted)
                    if formatted and pos != -1:
                        rendered += 1
                        non_decimal = non_decimal or formatted != str(count)
                        decimal_shadow = decimal_shadow.replace(placeholder, str(count))
                    else:
                        decimal_shadow = decimal_shadow.replace(placeholder, "")
                        rendered_template = rendered_template.replace(placeholder, "")

            # A dotted compound label (two or more rendered placeholders
            # joined by ".") that leads with a numbered level and has any
            # non-decimal placeholder is shadowed all in decimal: 1.가 / 1.a
            # / 1.A.b then read as multi-level numbers, like 1.1 under the
            # same parent, instead of as a label of their own class. A
            # compound cannot collide with its parent, so decimal is safe
            # for letters too. A compound that leads with a letter or a
            # numeral word (A.1, 가.1, I.1, 一.2) stays as it is: its
            # parent's own label is no number, so a decimal child would
            # rank above it. So does one whose ancestors' own labels are
            # not its prefixes (1.a.i or 1.i under a parent labelled a.):
            # _ancestors_read_as_prefixes. Other joiners stay as they are too: 一、一 or
            # A 1 in decimal would read as a single number, the parent's
            # count.
            if (
                rendered >= 2
                and non_decimal
                and leading_decimal
                and self._ancestors_read_as_prefixes(levels, ilvl, lvl_text)
                and _DOTTED_COMPOUND_TEMPLATE.fullmatch(rendered_template)
                # 일.일 already has 1.1: no second reading to weigh.
                and not (shadowed and shadow == decimal_shadow)
            ):
                plain_shadow = shadow if shadowed else None
                shadowed = True
                shadow = decimal_shadow
                compound = True

            # An empty render carries no token to attribute a format to.
            self.last_label_format = leading_fmt if result else None
            if shadowed and result:
                self.last_shadow_label = shadow
                self.last_letter_shadow_source = letter_source
                self.last_shadow_is_compound = compound
                self.last_plain_shadow_label = plain_shadow
            return result
        except Exception:
            return ""

    @staticmethod
    def _ancestors_read_as_prefixes(levels: dict, ilvl: int, lvl_text: str) -> bool:
        """Whether the levels above a compound label read as its prefixes.

        The template must name every level from the first down to its own.
        The first must label itself as a class smart heading puts above a
        multi-level number or nests one under (1., Chapter 1, Article 1,
        not (1) or 1)), and each one in between with the template's prefix
        up to it. Otherwise some ancestor's own label is not what the
        decimal shadow nests under.
        """
        from .smart_heading.style_key import (
            CN_CHAPTER,
            CN_CLAUSE,
            EN_CHAPTER,
            EN_CLAUSE,
            EN_NUM,
            classify_numbering,
        )

        template = lvl_text.strip()
        found = list(re.finditer(r"%([1-9])", template))
        named = [int(match.group(1)) - 1 for match in found]
        if named != list(range(ilvl + 1)):
            return False
        leading = levels.get(0, {}).get("lvlText", "").replace("%1", "1")
        cls = classify_numbering(f"{leading} Heading")
        if cls is None or cls.style_key not in (
            EN_NUM,
            CN_CHAPTER,
            EN_CHAPTER,
            CN_CLAUSE,
            EN_CLAUSE,
        ):
            return False
        for match, level in list(zip(found, named))[1:-1]:
            own = levels.get(level, {}).get("lvlText", "")
            if own.strip().rstrip(".") != template[: match.end()]:
                return False
        return True

    @staticmethod
    def _to_alpha(n: int) -> str:
        """Render Word's repeated letters within the classifier's 1-78 domain.

        Check before multiplying: an untrusted DOCX startOverride can be a
        32-bit integer, which must not allocate a label proportional to it.
        """
        if not 1 <= n <= 78:
            return str(n)
        return chr(ord("a") + (n - 1) % 26) * ((n - 1) // 26 + 1)

    @staticmethod
    def _to_heavenly_stem(n: int) -> str:
        """Render the ten Heavenly Stems (甲…癸) and fall back to the decimal
        string outside 1-10. Never wrap: item 11 must not pass for item 1."""
        if not 1 <= n <= 10:
            return str(n)
        return "甲乙丙丁戊己庚辛壬癸"[n - 1]

    @staticmethod
    def _to_hangul_cycle(n: int, letters: str) -> str:
        """Render ganada (가…하) / chosung (ㄱ…ㅎ), restarting after the 14th.

        Unlike the Heavenly Stems this wraps, because Word does: the standard
        says to repeat the character past 14 (가가), but per [MS-OI29500]
        Part 1 Section 17.18.59 notes r and u "Word does not repeat any
        characters for values above 14; instead it simply restarts at 1", so
        item 15 shows 가 in Word and has to here too.
        """
        if n < 1:
            return str(n)
        return letters[(n - 1) % len(letters)]

    @staticmethod
    def _to_enclosed_circle(n: int, limit: int) -> str:
        """Render ①… (from U+2460) for 1..``limit`` (at most 20, ⑳ U+2473) and
        fall back to the decimal string outside it. Whether that fallback is
        recorded is the format's :data:`LIMITED_DOMAIN_FORMATS` entry, not this
        function's concern."""
        if not 1 <= n <= limit:
            return str(n)
        return chr(0x2460 + n - 1)

    @staticmethod
    def _to_roman(n: int) -> str:
        """Convert integer to Roman numeral"""
        if n <= 0 or n >= 4000:
            return str(n)
        values = [
            (1000, "M"),
            (900, "CM"),
            (500, "D"),
            (400, "CD"),
            (100, "C"),
            (90, "XC"),
            (50, "L"),
            (40, "XL"),
            (10, "X"),
            (9, "IX"),
            (5, "V"),
            (4, "IV"),
            (1, "I"),
        ]
        result = ""
        for value, numeral in values:
            while n >= value:
                result += numeral
                n -= value
        return result

    @staticmethod
    def _to_chinese(n: int) -> str:
        """Convert integer to a POSITIONAL Chinese numeral (10 -> 十).

        Backs the counting families (japaneseCounting / chineseCounting /
        taiwaneseCounting / chineseCountingThousand). Covers 1-99 and falls back
        to the decimal string beyond that: [MS-DOCX] switches chineseCounting /
        taiwaneseCounting to a U+25CB digit-by-digit form at 100 (一○○) which is
        NOT what this produces, and list numbering practically never gets there.
        For the digit-by-digit ideograph family use
        :meth:`_to_ideograph_digital` — 10 renders 一〇 there, not 十.
        """
        digits = "零一二三四五六七八九"
        if n <= 0 or n > 99:
            return str(n)
        if n < 10:
            return digits[n]
        if n < 20:
            return "十" + (digits[n % 10] if n % 10 else "")
        if n < 100:
            tens = n // 10
            ones = n % 10
            return digits[tens] + "十" + (digits[ones] if ones else "")
        return str(n)

    @staticmethod
    def _to_ideograph_digital(n: int) -> str:
        """Convert integer to DIGIT-BY-DIGIT ideographs (10 -> 一〇).

        The ``ideographDigital`` format is positional in the decimal sense, not
        a counting system: per [MS-DOCX] "numFmt Extensions" the sequence for
        1 / 10 / 100 is U+4E00 / U+4E00 U+3007 / U+4E00 U+3007 U+3007, i.e.
        一 / 一〇 / 一〇〇. Zero is U+3007 IDEOGRAPHIC NUMBER ZERO 〇 — note this
        differs from the U+25CB WHITE CIRCLE ○ that chineseCounting /
        taiwaneseCounting use at 100.
        """
        return NumberingResolver._to_digit_by_digit(n, "〇一二三四五六七八九")

    @staticmethod
    def _to_digit_by_digit(n: int, digits: str) -> str:
        """Write each decimal digit of ``n`` with ``digits[0..9]`` (10 -> 一〇).

        Shared by ideographDigital and koreanDigital / koreanDigital2, which
        differ only in their digit glyphs (koreanDigital2's zero is U+96F6 零,
        ideographDigital's U+3007 〇). Non-positive counts fall back to decimal.
        There is no upper bound here, but Word has one: per [MS-OI29500]
        17.18.59 note j it renders nothing for koreanDigital2 above 999,999,
        and per note o nothing for any format above 2,147,483,647.
        """
        if n <= 0:
            return str(n)
        return "".join(digits[int(ch)] for ch in str(n))

    @staticmethod
    def _to_korean_counting(n: int) -> str:
        """Render koreanCounting: the Sino-Korean reading of :meth:`_to_chinese`.

        Same positional 1-99 domain (10 십, 11 십일, 20 이십), each ideograph
        replaced by its Hangul reading; outside it the decimal string passes
        through unchanged.
        """
        return NumberingResolver._to_chinese(n).translate(_SINO_KOREAN_READINGS)

    @staticmethod
    def _to_korean_legal(n: int) -> str:
        """Render koreanLegal in native Korean words (하나, 둘, ... 아흔아홉).

        Tens word then units word (11 열하나, 20 스물). Covers 1-99 and falls
        back to the decimal string beyond that.
        """
        if not 1 <= n <= 99:
            return str(n)
        tens, ones = divmod(n, 10)
        return _KOREAN_LEGAL_TENS[tens] + _KOREAN_LEGAL_ONES[ones]
