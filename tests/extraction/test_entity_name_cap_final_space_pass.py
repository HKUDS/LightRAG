"""The final space pass of an entity name must run after the length cap.

The extraction parsers cut a name to ``DEFAULT_ENTITY_NAME_MAX_LENGTH``
characters (and a byte limit) after normalizing it. The final space pass of
``normalize_extracted_info`` shortens a name, so running it before the cut gave
two spellings different keys where the cut of the previous rules gave them one:
with ``p = "A" * 255``, ``p + " B"`` and ``p + ' "苹果"'`` were both stored as
``p + " "``, and the second one became ``p + "苹"``. A rebuild then matched the
stored node with only one of its records and dropped the facts of the other.
The parsers now cap first and run the pass on the capped key.

The interpunct rule (``ㆍ`` to ``·``) makes a name shorter in bytes, so the
parsers run it after the cap as well, behind the second pass, and the Hangul
quote rule behind that. The second outer quote pass, which also removes the
guillemets ``« »``, runs behind the Hangul quote rule.

The Arabic tatweel rule shortens a name too, so it runs after the cap.

NFC runs after it. It can lengthen a few characters (U+0958 becomes two
code points), so the composed key is cut again. The invisible character rule
and, last of all, the corner bracket rule (``「」``, ``『』``) run on that cut.

The merge-only rule is in "Entity name normalization changes",
docs/design/PurgeRecoveryContract.md.
"""

from __future__ import annotations

import itertools
import json

import pytest

from lightrag.constants import (
    DEFAULT_ENTITY_NAME_MAX_BYTES,
    DEFAULT_ENTITY_NAME_MAX_LENGTH,
)
from lightrag.operate import (
    _finalize_extracted_identifier,
    _process_extraction_result,
    _process_json_extraction_result,
    _truncate_entity_identifier,
)
from lightrag.utils import normalize_entity_name
from tests.utils.test_normalize_entity_name_quoted_chinese import (
    _name_before_the_second_pass,
)

pytestmark = pytest.mark.offline

_PREFIX = "A" * (DEFAULT_ENTITY_NAME_MAX_LENGTH - 1)


def _stored_key_before_the_second_pass(raw: str) -> str:
    return _truncate_entity_identifier(
        _name_before_the_second_pass(raw),
        DEFAULT_ENTITY_NAME_MAX_LENGTH,
        "chunk-1",
        "Entity name",
    )


def _stored_key(raw: str) -> str:
    return _finalize_extracted_identifier(
        normalize_entity_name(raw, final_space_pass=False), "chunk-1", "Entity name"
    )


async def _text_path(entities=(), relations=(), description="A company."):
    records = [
        f"entity<|#|>{name}<|#|>organization<|#|>{description}" for name in entities
    ]
    records += [
        f"relation<|#|>{source}<|#|>{target}<|#|>supplies<|#|>One supplies the other."
        for source, target in relations
    ]
    return await _process_extraction_result(
        "\n".join(records) + "\n<|COMPLETE|>", "chunk-1", 1, "doc.txt"
    )


async def _json_path(entities=(), relations=(), description="A company."):
    payload = {
        "entities": [
            {"name": name, "type": "organization", "description": description}
            for name in entities
        ],
        "relationships": [
            {
                "source": source,
                "target": target,
                "keywords": "supplies",
                "description": "One supplies the other.",
            }
            for source, target in relations
        ],
    }
    return await _process_json_extraction_result(
        json.dumps(payload, ensure_ascii=False), "chunk-1", 1, "doc.json"
    )


_PATHS = pytest.mark.parametrize(
    "parse", [_text_path, _json_path], ids=["text", "json"]
)


_BRACKETED = "「" + "A" * (DEFAULT_ENTITY_NAME_MAX_LENGTH - 3) + "」"


@pytest.mark.asyncio
@_PATHS
@pytest.mark.parametrize(
    "spellings, key",
    [
        (
            [_PREFIX + " B", _PREFIX + ' "苹果"'],
            _stored_key_before_the_second_pass(_PREFIX + " B"),
        ),
        # The cut keeps the zero width space and drops X, and the invisible
        # character rule removes it: both were stored as _BRACKETED, so the
        # corner bracket rule, behind it, takes both brackets off both.
        ([_BRACKETED, _BRACKETED + "\u200bX"], _BRACKETED[1:-1]),
    ],
    ids=["second_space_pass", "corner_brackets"],
)
async def test_spellings_cut_to_one_key_still_share_it(parse, spellings, key):
    nodes, _edges = await parse(entities=spellings)

    assert list(nodes) == [key]
    assert len(nodes[key]) == 2


@pytest.mark.asyncio
@_PATHS
@pytest.mark.parametrize(
    "spellings, name",
    [
        (['Apple "苹果"', "Apple 苹果"], "Apple苹果"),
        (
            [
                "남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률",
                "남녀고용평등과 일·가정 양립 지원에 관한 법률",
            ],
            "남녀고용평등과 일·가정 양립 지원에 관한 법률",
        ),
        (['"삼성"전자', "삼성전자", "“삼성”전자"], "삼성전자"),
        (["《三体》", "《三体》”", "“《三体》"], "三体"),
        (["«الأم»", "الأم", '"«الأم»"'], "الأم"),
        (
            [
                "「東京タワー」",
                "東京タワー",
                '"「東京タワー」"',
                "「東京タワー」\u200b",
            ],
            "東京タワー",
        ),
        # The outer quote pass runs behind the Hangul rule: in front of it, it
        # would take the first spelling's pair and split these two.
        (['".삼"‘', '".삼'], '".삼'),
        # A pair around nothing, or around what the numeric filters reject,
        # stays: the empty-name check has already run.
        (["'\"\"'", '“""'], '""'),
        (["'\"12\"'", '“"12"'], '"12"'),
        (["مكتبة الكتـاب", "مكتبة الكتاب", '"مكتبة الكتـاب"'], "مكتبة الكتاب"),
        (["Sa\u0303o Paulo", "São Paulo", '"Sa\u0303o Paulo"'], "São Paulo"),
        (["Open\u200bAI", "OpenAI", '"Open\u200bAI"', "\ufeffOpenAI\u200e"], "OpenAI"),
    ],
    ids=[
        "quotes",
        "middle_dots",
        "hangul_quotes",
        "exposed_outer_quotes",
        "guillemets",
        "cjk_quotes",
        "outer_quotes_after_hangul_rule",
        "outer_quotes_around_nothing",
        "outer_quotes_around_filtered_number",
        "arabic_tatweel",
        "nfc",
        "invisible_characters",
    ],
)
async def test_a_name_within_the_cap_still_gets_the_final_passes(
    parse, spellings, name
):
    # A description is not an identifier: it keeps the letter.
    description = "일ㆍ가정 양립을 지원한다."

    nodes, _edges = await parse(entities=spellings, description=description)

    assert list(nodes) == [name]
    # Every spelling's record landed there: the JSON parser skips a record
    # that raises, which would leave the same key behind.
    assert [record["description"] for record in nodes[name]] == [description] * len(
        spellings
    )


@pytest.mark.asyncio
@_PATHS
async def test_endpoints_the_second_pass_makes_equal_are_a_self_loop(parse):
    _nodes, edges = await parse(relations=[('A "苹果"', "A苹果"), ('A "苹果"', "B")])

    assert list(edges) == [("A苹果", "B")]


# Prefixes that put the cut in front of, inside and behind a short tail, by the
# character limit (Latin) and by the byte limit (3-byte Chinese characters).
_PREFIXES = [
    *(
        "A" * n
        for n in range(
            DEFAULT_ENTITY_NAME_MAX_LENGTH - 5, DEFAULT_ENTITY_NAME_MAX_LENGTH + 1
        )
    ),
    *("苹" * n for n in range(167, 172)),
]
_TAIL_PIECES = ["A", "苹", " ", '"', "“", "ㆍ", "가", "ب", "\u0640"]
# NFC runs last on the previous key, so its own sweep needs no other rule's
# pieces: a combining mark (composes, shorter), a letter it composes with and
# the letter that gives, and U+0958 (composes to two code points, longer).
_NFC_TAIL_PIECES = ["e", "é", "\u0301", "\u0958"]
# The invisible character rule runs after NFC on the cut key: the format
# character next to a space (collapsed, stripped), a quote and a digit (the
# numeric filters). One is enough: the rule removes them all alike.
_INVISIBLE_TAIL_PIECES = ["A", "苹", " ", '"', "1", "\u200b"]


@pytest.mark.parametrize(
    "tail_pieces",
    [_TAIL_PIECES, _NFC_TAIL_PIECES, _INVISIBLE_TAIL_PIECES],
    ids=["rules", "nfc", "invisible"],
)
def test_the_capped_key_only_merges_names(tail_pieces):
    new_key_by_old_key: dict[str, str] = {}
    split: list[tuple[str, int, str]] = []
    over_limit: list[tuple[str, int, str]] = []
    for prefix in _PREFIXES:
        for length in range(1, 4):
            for pieces in itertools.product(tail_pieces, repeat=length):
                raw = prefix + "".join(pieces)
                old_key = _stored_key_before_the_second_pass(raw)
                new_key = _stored_key(raw)
                # Name the case by its prefix and tail, not the 250-char raw.
                case = (prefix[0], len(prefix), "".join(pieces))

                # Two spellings that shared a key must still share one.
                if new_key_by_old_key.setdefault(old_key, new_key) != new_key:
                    split.append(case)
                # ...and NFC, which lengthens U+0958, keeps the key in limits.
                if (
                    len(new_key) > DEFAULT_ENTITY_NAME_MAX_LENGTH
                    or len(new_key.encode()) > DEFAULT_ENTITY_NAME_MAX_BYTES
                ):
                    over_limit.append(case)

    assert split == []
    assert over_limit == []
    # ...and the pass did merge some: the check above is not vacuous.
    assert len(set(new_key_by_old_key.values())) < len(new_key_by_old_key)
