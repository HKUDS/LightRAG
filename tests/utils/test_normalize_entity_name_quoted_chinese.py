"""Tests for the space that removing inner quotes leaves in an entity name.

``normalize_extracted_info`` removes the space between Chinese characters, and
between Chinese and Latin text, before it removes the quotes next to Chinese
characters. In ``Apple "苹果"`` the space sits next to the quote, so no rule
matched it: the quoted spelling became ``Apple 苹果`` and the unquoted one
``Apple苹果``, two names for one entity. The space rules now run once more on
the final single-line result.

The outer quote rule ran before the inner quote removal and the strip too, so
``《三体》”`` kept its book title marks while ``《三体》`` lost them, and
``'"Hamlet"'`` kept its double quotes while ``"'Hamlet'"`` lost both pairs. It
now runs once more on the final single-line result as well, and that run also
removes the guillemets ``« »``, which the first run does not know: ``«الأم»``
and ``الأم`` were two names for one entity.

Korean statutes write the interpunct as the letter ``ㆍ`` (U+318D), and an LLM
writes ``·`` (U+00B7) in some chunks, so ``일ㆍ가정`` and ``일·가정`` were two
names for one entity. A rule after the second pass now writes ``ㆍ`` as ``·``.

Justified Arabic text and many PDFs stretch words with the tatweel ``ـ``
(U+0640), and an LLM copies it in some chunks only, so ``الكتـاب`` and
``الكتاب`` were two names for one entity. A last rule now removes a tatweel
joined to an Arabic letter.

A letter can also be written as a base letter and a combining mark, which
looks the same as the precomposed letter: ``São Paulo`` and ``São Paulo``, or
``آ`` as ``ا`` and U+0653, were two names. A last rule now writes the name in
Unicode NFC.

Urdu and Persian text is often typed with the Arabic kaf and yeh, so
``پاكستان`` and ``پاکستان`` were two names. A last rule now writes the letters
of those languages where the name shows it is not Arabic.

A change to what a name normalizes to may only merge names that used to
differ, never split names that used to be equal (see "Entity name normalization
changes" in docs/design/PurgeRecoveryContract.md).
``_name_before_the_second_pass`` is the baseline for that.
"""

from __future__ import annotations

import itertools
import re

import pytest

from lightrag.utils import normalize_entity_name, sanitize_text_for_encoding

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "spelling, expected",
    [
        ("Apple 苹果", "Apple苹果"),
        ('Apple "苹果"', "Apple苹果"),
        ("Apple '苹果'", "Apple苹果"),
        ("Apple “苹果”", "Apple苹果"),
        ("Apple ‘苹果’", "Apple苹果"),
        ('"苹果" Apple', "苹果Apple"),
        ("'苹果' Apple", "苹果Apple"),
        ("“苹果” Apple", "苹果Apple"),
        ("苹果 公司", "苹果公司"),
        ('"苹果" 公司', "苹果公司"),
        ('苹果 "公司"', "苹果公司"),
        ("‘苹果’ 公司", "苹果公司"),
        # The Korean interpunct ㆍ (U+318D) is written · (U+00B7), every one.
        (
            "장애인ㆍ노인ㆍ임산부 등의 편의증진 보장에 관한 법률",
            "장애인·노인·임산부 등의 편의증진 보장에 관한 법률",
        ),
        # Straight quotes next to a Hangul syllable go, as next to Chinese,
        # but the space stays: Korean separates words with spaces.
        ('"삼성"전자', "삼성전자"),
        ("'삼성'전자", "삼성전자"),
        ('Apple "사과"', "Apple 사과"),
        ('"사과" Apple', "사과 Apple"),
        ('"카카오" 뱅크', "카카오 뱅크"),
        # A pair the inner quote removal exposes at the edges is removed too,
        # as when nothing hid it.
        ("《三体》”", "三体"),
        ("“《三体》", "三体"),
        ("'\"Hamlet\"'", "Hamlet"),
        ("“'Hamlet'", "Hamlet"),
        # Guillemets around the whole name go in the same pass, and inside a
        # name they stay, as book title marks do.
        ("«الأم»", "الأم"),
        ("« Le Monde »", "Le Monde"),
        ('"«الأم»"', "الأم"),
        ("كتاب «الأم» للشافعي", "كتاب «الأم» للشافعي"),
        ("«الأم» و«الرسالة»", "«الأم» و«الرسالة»"),
        ("«»", "«»"),
        ("«12»", "«12»"),
        # ...and they come in a loop of their own, behind the other pairs:
        # one loop for all would keep both pairs here, since removing them
        # leaves nothing, while the name was stored as «».
        ('"«»"”', "«»"),
        # ...but only behind the Hangul rule, which removes this closing quote
        # first: the name was stored as '".삼', like the spelling without it.
        ('".삼"‘', '".삼'),
        # A tatweel joined to an Arabic letter or mark goes, wherever it is
        # in the word and however many there are.
        ("الكتـاب", "الكتاب"),
        ("الــــكتاب", "الكتاب"),
        ("مُـحَـمَّـد", "مُحَمَّد"),
        # Presentation forms, as PDF text extraction gives them.
        ("ﺍﻟﻜﺘـﺎﺏ", "ﺍﻟﻜﺘﺎﺏ"),
        ('"الكتـاب"', "الكتاب"),
        # A letter and a combining mark become the precomposed letter.
        ("Sa\u0303o Paulo", "São Paulo"),
        ("\u0627\u0653زاد کشمیر", "آزاد کشمیر"),
        ("\u1109\u1165\u110b\u116e\u11af", "서울"),
        ('"Vie\u0323\u0302t Nam"', "Việt Nam"),
        # An invisible format character goes: bidi marks, zero width space,
        # soft hyphen, word joiner, BOM.
        ("محمد\u200f", "محمد"),
        ("Paris\u200e", "Paris"),
        ("Open\u200bAI", "OpenAI"),
        ("Micro\u00adsoft", "Microsoft"),
        ("\ufeffNATO", "NATO"),
        ("\u2068Tesla\u2069 Inc", "Tesla Inc"),
        # ...and the space it stood next to is not left double or at an edge.
        ("New \u200b York \u200e", "New York"),
        # The zero width non-joiner and joiner spell words: they stay.
        ("می\u200cخواهم", "می\u200cخواهم"),
        # Nothing, or a number the filters reject, would be left: it stays.
        ("\u200e", "\u200e"),
        ("12\u200b", "12\u200b"),
        # The Arabic kaf and yeh become the Urdu ones in every word of a name
        # with an Urdu letter.
        ("محمد عل\u064a جناح روڈ", "محمد عل\u06cc جناح روڈ"),
        *((f"\u0643\u064a {c}", f"\u06a9\u06cc {c}") for c in "ٹڈڑںہۂ"),
        # The kaf alone does in a name with ی or ے: Pashto writes ي with them.
        ("بان\u0643 مل\u06cc", "بان\u06a9 مل\u06cc"),
        *((f"\u0643\u064a {c}", f"\u06a9\u064a {c}") for c in "یےۓ"),
        # ...and in a word with a Persian letter, but not in the next word.
        ("پا\u0643ستان", "پا\u06a9ستان"),
        *((f"\u0643\u064a{c} \u0643", f"\u06a9\u064a{c} \u0643") for c in "پچژگ"),
        ("شر\u0643ة گوگل", "شر\u0643ة گوگل"),
        # Uyghur writes the Arabic kaf with those letters.
        ("ناۋا\u064a \u0643وچا", "ناۋا\u064a \u0643وچا"),
        *((f"\u0643وچا {c}", f"\u0643وچا {c}") for c in "ىېەۆۇۈڭۋ"),
        # A name that shows nothing keeps the Arabic letters.
        ("مل\u0643 عل\u064a", "مل\u0643 عل\u064a"),
        # One standing alone, or between spaces, stays: nothing joins it.
        ("ـ", "ـ"),
        ("ابن ـ سينا", "ابن ـ سينا"),
    ],
)
def test_a_quoted_spelling_lands_on_the_unquoted_name(spelling, expected):
    name = normalize_entity_name(spelling)

    assert name == expected
    assert normalize_entity_name(name) == name


def test_a_space_next_to_a_quote_that_stays_is_kept():
    # No Chinese character touches these quotes, so they are not removed and
    # the space next to them is still not one the space rules match.
    assert normalize_entity_name('Apple "Inc" 苹果') == 'Apple "Inc" 苹果'
    assert normalize_entity_name("Apple Inc") == "Apple Inc"


def _name_before_the_second_pass(raw: str) -> str:
    """``normalize_entity_name`` as it was before the second pass. Frozen.

    A copy of the single-line path of ``normalize_extracted_info`` with
    ``remove_inner_quotes=True``, taken at 75d6a0c. It is the "old result" of
    the merge-only rule, so it must not follow later changes to the function.
    """
    name = sanitize_text_for_encoding(raw)
    if not name:
        return ""

    name = re.sub(r"</p\s*>|<p\s*/?>", "", name, flags=re.IGNORECASE)
    name = re.sub(r"</br\s*>|<br\s*/?>", "", name, flags=re.IGNORECASE)
    name = name.translate(
        str.maketrans(
            "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        )
    )
    name = name.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    name = name.replace("－", "-")
    name = name.replace("＋", "+")
    name = name.replace("／", "/")
    name = name.replace("＊", "*")
    name = name.replace("（", "(").replace("）", ")")
    name = name.replace("—", "-").replace("－", "-")
    name = name.replace("　", " ")

    name = re.sub(r"(?<=[\u4e00-\u9fa5])\s+(?=[\u4e00-\u9fa5])", "", name)
    name = re.sub(
        r"(?<=[\u4e00-\u9fa5])\s+(?=[a-zA-Z0-9\(\)\[\]@#$%!&\*\-=+_])", "", name
    )
    name = re.sub(
        r"(?<=[a-zA-Z0-9\(\)\[\]@#$%!&\*\-=+_])\s+(?=[\u4e00-\u9fa5])", "", name
    )

    if len(name) >= 2:
        if name.startswith('"') and name.endswith('"'):
            inner_content = name[1:-1]
            if '"' not in inner_content:
                name = inner_content
        if name.startswith("'") and name.endswith("'"):
            inner_content = name[1:-1]
            if "'" not in inner_content:
                name = inner_content
        if name.startswith("“") and name.endswith("”"):
            inner_content = name[1:-1]
            if "“" not in inner_content and "”" not in inner_content:
                name = inner_content
        if name.startswith("‘") and name.endswith("’"):
            inner_content = name[1:-1]
            if "‘" not in inner_content and "’" not in inner_content:
                name = inner_content
        if name.startswith("《") and name.endswith("》"):
            inner_content = name[1:-1]
            if "《" not in inner_content and "》" not in inner_content:
                name = inner_content

    name = name.replace("“", "").replace("”", "").replace("‘", "").replace("’", "")
    name = re.sub(r"['\"]+(?=[\u4e00-\u9fa5])", "", name)
    name = re.sub(r"(?<=[\u4e00-\u9fa5])['\"]+", "", name)
    name = name.replace("\u00a0", " ")
    name = re.sub(r"(?<=[^\d])\u202F", " ", name)

    name = re.sub(r"[ \t\n\r\x85\u2028\u2029]+", " ", name)
    name = name.strip()

    if len(name) < 3 and re.match(r"^[0-9]+$", name):
        return ""
    if len(name) < 6 and "." in name and all(c.isdigit() or c == "." for c in name):
        return ""
    return name


# Latin, digit and Chinese text, a few things the normalizer rewrites, and
# every quote it removes. Four pieces reach both sides of the bug: 'A "苹' has
# the space before the quote, '苹" A' has it after.
_PIECES = ["A", "1", "苹", " ", "(", ".", "<br>", "\n", *"\"'“”‘’《》"]

# Every kind of whitespace the rules treat differently: the second pass matches
# any \s, the collapse only spaces, tabs and line breaks, U+00A0 becomes a
# space, U+202F only after a non-digit, U+3000 before the first pass.
_WHITESPACE_PIECES = ["A", "1", "苹", " ", "\t", "\u00a0", "\u202f", "\u3000", '"', "“"]

# Hangul next to every quote the Hangul rule removes and every one it leaves.
_HANGUL_PIECES = ["A", "가", "苹", " ", "ㆍ", *"\"'“”"]

# Arabic letters and a harakah next to the tatweel, a space, digits and quotes.
_ARABIC_PIECES = ["A", "ب", "\u0640", "\u064e", " ", "1", '"', "“"]

# Precomposed letters next to the base letter and combining mark they
# decompose to, Latin and Arabic, with a space and a quote.
_COMBINING_PIECES = ["A", "e", "\u0301", "é", "\u0627", "\u0653", "\u0622", " ", '"']

# The guillemets next to text, a digit and a dot (the numeric filters), a space
# (the strip of the exposed edges) and the quotes of the first pass.
_GUILLEMET_PIECES = ["A", "1", ".", " ", '"', "“", "《", "«", "»"]

# Invisible format characters next to text, a digit and a dot (the numeric
# filters), a space, a quote and a Chinese character.
_INVISIBLE_PIECES = ["A", "1", ".", " ", '"', "苹", "\u200b", "\u200f", "\u00ad"]

# The Arabic kaf and yeh next to their Urdu and Persian letters, a letter of
# each kind the rule looks for (Urdu, Persian, Uyghur), a space and a quote.
_KAF_AND_YEH_PIECES = [
    *("\u0643", "\u06a9", "\u064a", "\u06cc", "\u0679", "\u067e", "\u06d0"),
    *(" ", '"'),
]


def _generated_names(pieces):
    for length in range(1, 5):
        for combination in itertools.product(pieces, repeat=length):
            yield "".join(combination)


@pytest.mark.parametrize(
    "pieces",
    [
        _PIECES,
        _WHITESPACE_PIECES,
        _HANGUL_PIECES,
        _ARABIC_PIECES,
        _GUILLEMET_PIECES,
        _COMBINING_PIECES,
        _INVISIBLE_PIECES,
        _KAF_AND_YEH_PIECES,
    ],
    ids=[
        "quotes",
        "whitespace",
        "hangul",
        "arabic",
        "guillemets",
        "combining",
        "invisible",
        "kaf_and_yeh",
    ],
)
def test_the_second_pass_only_merges_names(pieces):
    new_name_by_old_name: dict[str, str] = {}
    split: list[str] = []
    for raw in _generated_names(pieces):
        old_name = _name_before_the_second_pass(raw)
        new_name = normalize_entity_name(raw)

        # Two spellings that shared a name must still share one.
        if new_name_by_old_name.setdefault(old_name, new_name) != new_name:
            split.append(raw)

    assert split == []
    # ...and the pass did merge some: the check above is not vacuous.
    assert len(set(new_name_by_old_name.values())) < len(new_name_by_old_name)
