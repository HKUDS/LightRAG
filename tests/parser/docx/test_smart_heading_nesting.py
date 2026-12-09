"""Tests for numbered-list re-nesting and chapter-top backfill.

The covered entry points are ``nest_numbered_under_parent``,
``nest_dotted_under_clauses`` and the ``backfill_top_level`` chapter-top
guard.

The nesting pass repairs same-font-size layouts where `assign_levels_by_size`
places a non-MultiLevelNum numbered class (EnNum, EnAlpha, …) at a flat class
slot ABOVE the deep MultiLevelNum heading it should nest under. Decisions are
built directly with post-anchor levels so the pass is exercised in isolation.
"""

from __future__ import annotations

from lightrag.parser.docx.smart_heading.heading_flow import (
    HeadingDecision,
    backfill_top_level,
    nest_dotted_under_clauses,
    nest_numbered_under_parent,
)
from lightrag.parser.docx.smart_heading.style_key import classify_numbering

import pytest


pytestmark = pytest.mark.offline


def _d(idx, text, level, *, size=12.0, outline=None, plain=False, anchored=False):
    return HeadingDecision(
        record_index=idx,
        text=text,
        is_heading=True,
        level=level,
        font_size_pt=size,
        numbering=None if plain else classify_numbering(text),
        outline_level=outline,
        anchored=anchored or outline is not None,
    )


def _absorbed(idx, text, level, **kw):
    """A parent the way ``backfill_top_level`` leaves it: MultiLevelNum raw
    level 1 with the rule note."""
    from dataclasses import replace

    d = _d(idx, text, level, **kw)
    d.numbering = replace(
        d.numbering,
        style_key="MultiLevelNum",
        raw_level=1,
        top_ordinal=d.numbering.ordinal,
    )
    d.note("backfill_top_level")
    return d


def _body(idx, text, level, **kw):
    """A numbered paragraph an earlier pass demoted to body text."""
    d = _d(idx, text, level, **kw)
    d.is_heading = False
    return d


def _series_pinned(idx, text, level, **kw):
    """A heading without an outline of its own whose series the outline
    anchor pinned."""
    d = _d(idx, text, level, **kw)
    d.outline_anchored = True
    return d


# ---------------------------------------------------------------------------
# nest_dotted_under_clauses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # The family moves below its clause with what it holds (小标题);
        # a heading that closes the family's subtree (附注, 说明) stays, and
        # so does the clause. Demoted paragraphs are neither clauses nor
        # dotted headings, and an outline on one pins nothing. The clauses
        # are outlined, as they are when the pipeline leaves a clause level
        # with its dotted children.
        pytest.param(
            [
                (_d, "第1条 总则", 2, {"outline": 1}),
                (_d, "1.1 范围", 2, {}),
                (_body, "第9条规定的情形；", 2, {}),
                (_body, "7.1 正文段落。", 1, {"outline": 0}),
                (_d, "小标题", 3, {"plain": True}),
                (_d, "附注", 2, {"plain": True}),
                (_d, "说明", 3, {"plain": True}),
                (_d, "1.2 定义", 2, {}),
                (_d, "第2条 要求", 2, {"outline": 1}),
                (_d, "2.1 基本要求", 2, {}),
                (_d, "第3条 附则", 2, {"outline": 1}),
            ],
            [2, 3, 2, 1, 4, 2, 3, 3, 2, 3, 2],
            id="pushed-below-clause",
        ),
        # A heading pinned through its series (a)) inside one scope leaves
        # the whole series as it is, the scope without a pin (Article 2)
        # included. The outlines on the clauses themselves are in no scope.
        pytest.param(
            [
                (_d, "Article 1 Scope", 1, {"outline": 0}),
                (_series_pinned, "a) Sub-item", 2, {}),
                (_d, "1.1 Item", 1, {}),
                (_d, "Article 2 Terms", 1, {"outline": 0}),
                (_d, "2.1 Item", 1, {}),
            ],
            [1, 2, 1, 1, 1],
            id="series-pin-in-one-scope",
        ),
        # So does one pinned by its own outline, below the dotted family.
        pytest.param(
            [
                (_d, "Article 1 Scope", 2, {}),
                (_d, "1.1 Item", 2, {}),
                (_d, "Article 2 Terms", 2, {}),
                (_d, "2.1 Item", 2, {}),
                (_d, "Own", 3, {"plain": True, "outline": 2}),
            ],
            [2, 2, 2, 2, 3],
            id="own-outline-pin-in-one-scope",
        ),
        # A parent class backfill absorbed and the outline anchor flattened.
        pytest.param(
            [
                (_absorbed, "1. 概述", 1, {"outline": 0}),
                (_d, "1.1 背景", 1, {}),
                (_absorbed, "2. 方案", 1, {"outline": 0}),
                (_d, "2.1 目标", 1, {}),
            ],
            [1, 2, 1, 2],
            id="absorbed-parent-flattened",
        ),
        # An absorbed chapter between the clauses is no dotted heading: it
        # neither moves nor refutes the clause it follows.
        pytest.param(
            [
                (_d, "Article 1 Scope", 3, {}),
                (_d, "1.1 Item", 2, {}),
                (_d, "Article 2 Terms", 3, {}),
                (_d, "2.1 Item", 2, {}),
                (_absorbed, "Chapter 3 Final", 1, {}),
                (_d, "Article 3 More", 3, {}),
                (_d, "3.1 Item", 2, {}),
            ],
            [3, 4, 3, 4, 1, 3, 4],
            id="absorbed-chapter-is-not-dotted",
        ),
        # One clause with children is no evidence.
        pytest.param(
            [
                (_d, "第1条 总则", 2, {}),
                (_d, "1.1 范围", 1, {}),
                (_d, "第2条 要求", 2, {}),
            ],
            [2, 1, 2],
            id="single-linked-clause",
        ),
        # Unless that one clause holds a list of its own: at least two
        # dotted headings counting from 1. The lone parent may also be an
        # absorbed ``1.`` the outline anchor flattened.
        pytest.param(
            [
                (_absorbed, "1. 概述", 1, {"outline": 0}),
                (_d, "1.1 背景", 1, {}),
                (_d, "1.1.1 细节", 2, {}),
                (_d, "1.2 目标", 1, {}),
            ],
            [1, 2, 3, 2],
            id="single-clause-holds-a-list",
        ),
        # Two that do not count from 1 are no list,
        pytest.param(
            [
                (_d, "第1条 总则", 2, {}),
                (_d, "1.2 范围", 1, {}),
                (_d, "1.3 定义", 1, {}),
            ],
            [2, 1, 1],
            id="single-clause-list-not-from-one",
        ),
        # nor are two deeper headings from different branches.
        pytest.param(
            [
                (_d, "Article 1 Scope", 2, {}),
                (_d, "1.1.1 Item", 1, {}),
                (_d, "1.2.2 Item", 1, {}),
            ],
            [2, 1, 1],
            id="single-clause-list-split-prefix",
        ),
        # A foreign leading number refutes the whole series.
        pytest.param(
            [
                (_d, "第1条 总则", 2, {}),
                (_d, "1.1 范围", 1, {}),
                (_d, "第2条 要求", 2, {}),
                (_d, "2.1 基本要求", 1, {}),
                (_d, "第3条 附则", 2, {}),
                (_d, "5.1 错位", 1, {}),
            ],
            [2, 1, 2, 1, 2, 1],
            id="foreign-number-refutes",
        ),
        # So does a clause number that does not rise: a restart.
        pytest.param(
            [
                (_d, "Article 1 Intro", 2, {}),
                (_d, "1.1.1 Item", 2, {}),
                (_d, "Article 1 Other", 2, {}),
                (_d, "1.1 Item", 2, {}),
            ],
            [2, 2, 2, 2],
            id="repeated-clause-number",
        ),
        # So does a dotted heading in front of the first clause: there the
        # dotted sections hold the clauses, not the reverse.
        pytest.param(
            [
                (_d, "1.1 General", 1, {}),
                (_d, "Article 1 Scope", 2, {}),
                (_d, "1.2 Terms", 1, {}),
                (_d, "Article 2 Scope", 2, {}),
                (_d, "2.1 Rules", 1, {}),
            ],
            [1, 2, 1, 2, 1],
            id="dotted-before-first-clause",
        ),
        # A deeper family member does not hide the outer one: a heading
        # below 1.1 but above 1.1.1 still travels with 1.1.
        # So does one shallower than the clause (小标题 at 2 under a level-3
        # clause): it is 1.1's, and does not close the clause.
        pytest.param(
            [
                (_d, "第1条 总则", 3, {}),
                (_d, "1.1 范围", 1, {}),
                (_d, "1.1.1 细则", 4, {}),
                (_d, "小标题", 2, {"plain": True}),
                (_d, "第2条 要求", 3, {}),
                (_d, "2.1 基本要求", 1, {}),
            ],
            [3, 4, 7, 5, 3, 4],
            id="nested-member-keeps-outer-holder",
        ),
        # A heading shallower than the clause closes it: the dotted heading
        # after it is not the clause's, and as an orphan refutes the series.
        pytest.param(
            [
                (_d, "Article 1 Scope", 2, {}),
                (_d, "1.1 Item", 1, {}),
                (_d, "Article 2 Terms", 2, {}),
                (_d, "2.1 Item", 1, {}),
                (_d, "Final provisions", 1, {"plain": True}),
                (_d, "2.2 Late item", 1, {}),
            ],
            [2, 1, 2, 1, 1, 1],
            id="shallower-heading-closes-clause",
        ),
        # So does a heading an outline put level with the clause; an
        # unpinned one at that level (附注 above) only closes 1.1.
        pytest.param(
            [
                (_d, "Article 1 Scope", 2, {}),
                (_d, "1.1 Item", 2, {}),
                (_d, "Article 2 Terms", 2, {}),
                (_d, "2.1 Item", 2, {}),
                (_d, "Overview", 2, {"plain": True, "outline": 1}),
                (_d, "2.2 Late item", 2, {}),
            ],
            [2, 2, 2, 2, 2, 2],
            id="outlined-peer-closes-clause",
        ),
        # So does a repair the next pass would answer by moving another
        # heading: with 1.1 and 2.1 below their clauses it aligns Article 3
        # with them, level with the child an outline pinned.
        pytest.param(
            [
                (_d, "Article 1 Scope", 4, {}),
                (_d, "1.1 Item", 1, {}),
                (_d, "Article 2 Terms", 4, {}),
                (_d, "2.1 Item", 1, {}),
                (_d, "Article 3 More", 2, {}),
                (_d, "Pinned", 4, {"plain": True, "outline": 3}),
            ],
            [4, 1, 4, 1, 2, 4],
            id="later-nesting-would-move-a-clause",
        ),
        # Or by pulling a moved heading away again: b) travels with 1.1,
        # and the next pass would align it with a) above the clauses.
        pytest.param(
            [
                (_d, "a) Overview", 2, {}),
                (_d, "Article 1 Intro", 3, {"outline": 2}),
                (_d, "1.1 General", 1, {}),
                (_d, "b) Detail", 4, {}),
                (_d, "Article 2 Terms", 3, {"outline": 2}),
                (_d, "2.1 Rules", 1, {}),
            ],
            [2, 3, 1, 4, 3, 1],
            id="later-nesting-would-pull-a-moved-heading",
        ),
        # A family already below its clause is left alone.
        pytest.param(
            [
                (_d, "第1条 总则", 2, {}),
                (_d, "1.1 范围", 4, {}),
                (_d, "第2条 要求", 2, {}),
                (_d, "2.1 基本要求", 2, {}),
            ],
            [2, 4, 2, 3],
            id="already-below",
        ),
    ],
)
def test_nest_dotted_under_clauses(rows, expected) -> None:
    ds = [
        build(i, text, level, **kw) for i, (build, text, level, kw) in enumerate(rows)
    ]
    warnings: dict = {}
    nest_dotted_under_clauses(ds, warnings=warnings)
    assert [d.level for d in ds] == expected
    moved = sum("nest_under_clause" in d.rule_trail for d in ds)
    before = [level for _build, _t, level, _k in rows]
    assert moved == sum(a != b for a, b in zip(before, expected))
    assert bool(warnings.get("smart_nest_under_clause")) == bool(moved)


# ---------------------------------------------------------------------------
# nest_numbered_under_parent
# ---------------------------------------------------------------------------


def test_i_ennum_nests_under_deep_mln_parent() -> None:
    # EnNum mis-leveled shallower than the deep MLN it follows → parent + 1.
    ds = [_d(0, "2.1.1.1.1.2 密钥管理规则", 6, outline=5), _d(1, "1. 密钥产生", 5)]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 7
    assert "nest_under_parent" in ds[1].rule_trail


def test_ii_two_lists_each_align_to_own_parent() -> None:
    ds = [
        _d(0, "2.1.1 A", 5, outline=4),
        _d(1, "1. x", 4),
        _d(2, "2. y", 4),
        _d(3, "2.1.1.1 B", 6, outline=5),
        _d(4, "1. p", 4),
        _d(5, "2. q", 4),
    ]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 6 and ds[2].level == 6  # under A (L5)
    assert ds[4].level == 7 and ds[5].level == 7  # under B (L6)


def test_iii_already_deeper_is_not_raised() -> None:
    # EnNum already nested deeper than its parent → untouched.
    ds = [_d(0, "2.1.1 A", 5, outline=4), _d(1, "1. x", 6)]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 6
    assert ds[1].rule_trail == []


def test_iv_outlined_ennum_is_not_touched() -> None:
    # An EnNum carrying an outline level is anchoring/I3's job, not this pass.
    ds = [_d(0, "2.1.1 A", 5, outline=4), _d(1, "1. x", 7, outline=6)]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 7
    assert ds[1].rule_trail == []


def test_v_locked_descendant_not_dragged() -> None:
    # An outline-locked descendant under the EnNum must NOT move with it.
    ds = [
        _d(0, "2.1.1 A", 6, outline=5),
        _d(1, "1. x", 5),
        _d(2, "child", 7, outline=6, anchored=True),
    ]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 7  # x nested under A (L6)
    assert ds[2].level == 7  # locked child stayed put (not shifted to 9)


def test_v2_nonoutline_anchored_child_moves_with_parent() -> None:
    # After anchoring round 2, ordinary NON-outline headings are flagged
    # anchored=True (bookkeeping, not an outline lock). A genuine non-outline
    # child MUST still move with its re-nested parent — only physical-outline
    # descendants stay pinned. Regression for the `anchored`-vs-`outline_level`
    # stop condition.
    ds = [
        _d(0, "2.1.1 A", 6, outline=5),
        _d(1, "1. x", 5),
        _d(2, "小节", 6, plain=True, anchored=True),  # non-outline, round-2 anchored
    ]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 7  # x nested under A (L6)
    assert ds[2].level == 8  # non-outline child followed x (+2), still under it


def test_vi_unnumbered_parent_no_reattach_to_earlier_numbered() -> None:
    # Nearest parent is an unnumbered non-outline heading → nest under IT,
    # never walk back to the earlier MLN.
    ds = [
        _d(0, "2.1 MLN", 2, outline=1),
        _d(1, "小结", 5, plain=True),
        _d(2, "1. x", 4),
    ]
    nest_numbered_under_parent(ds)
    assert ds[2].level == 6  # under 小结 (L5), not under 2.1 (L2)


def test_vii_peer_aligns_across_deeper_child() -> None:
    # 1. A -> a. child (deeper) -> 2. B : B aligns to A, NOT nested under child.
    ds = [
        _d(0, "2.1.1 P", 6, outline=5),
        _d(1, "1. A", 5),
        _d(2, "a. child", 6),
        _d(3, "2. B", 5),
    ]
    nest_numbered_under_parent(ds)
    assert ds[3].level == ds[1].level  # 2. B == 1. A (peer)
    assert ds[2].level == ds[1].level + 1  # a. child under 1. A


def test_vii_b_nested_restart_nests_under_child_not_outer() -> None:
    # 1. A -> a. child -> 1. subitem : the RESET ordinal (1 after 1) starts a
    # new nested sublist under `a. child`, NOT a peer of the outer `1. A`.
    ds = [
        _d(0, "2.1.1 P", 5, outline=4),
        _d(1, "1. A", 5),
        _d(2, "a. child", 6),
        _d(3, "1. subitem", 5),
    ]
    nest_numbered_under_parent(ds)
    assert ds[1].level == 6  # 1. A under P (L5)
    assert ds[2].level == 7  # a. child under 1. A
    assert ds[3].level == 8  # 1. subitem RESTARTS under a. child (not peer of A)
    assert ds[3].level != ds[1].level


def test_viii_same_level_heading_breaks_the_list() -> None:
    # 1. first -> 小结(same level) -> 1. redo : the same-level heading closes the
    # scope, so 1. redo starts a NEW list nested under 小结 (not peer of first).
    ds = [
        _d(0, "2.1 P", 5, outline=4),
        _d(1, "1. first", 6),
        _d(2, "小结", 6, plain=True),
        _d(3, "1. redo", 6),
        _d(4, "2. redo2", 6),
    ]
    nest_numbered_under_parent(ds)
    assert ds[3].level == 7  # under 小结 (L6), not aligned to 1. first
    assert "nest_under_parent" in ds[3].rule_trail
    assert ds[4].level == ds[3].level  # redo2 aligns to redo


# ---------------------------------------------------------------------------
# backfill_top_level chapter-top guard (Fix 2)
# ---------------------------------------------------------------------------


def test_backfill_linked_chapter_beats_linked_ennum() -> None:
    # BOTH a CnChapter top AND an EnNum series carry ≥2 ordinal linkages (the
    # latent case the guard targets). The chapter must win as MLN level-1; EnNum
    # must NOT be rewritten. Layout keeps each series' scopes free of foreign
    # top ordinals so both reach linkage 2.
    from lightrag.parser.docx.smart_heading.style_key import EN_NUM, MULTI_LEVEL_NUM

    ds = [
        _d(0, "第一章 X", 2, size=14.0),  # CnChapter ord1
        _d(1, "1. foo", 2, size=14.0),  # EnNum ord1
        _d(2, "1.1 a", 3),  # MLN top1
        _d(3, "1.2 b", 3),  # MLN top1
        _d(4, "第二章 Y", 2, size=14.0),  # CnChapter ord2
        _d(5, "2. bar", 2, size=14.0),  # EnNum ord2
        _d(6, "2.1 c", 3),  # MLN top2
        _d(7, "2.2 d", 3),  # MLN top2
    ]
    backfill_top_level(ds)

    foo, bar = ds[1], ds[5]
    chap1, chap2 = ds[0], ds[4]
    # EnNum untouched (chapter wins on the priority tie-break)…
    assert foo.numbering.style_key == EN_NUM
    assert bar.numbering.style_key == EN_NUM
    assert "backfill_top_level" not in foo.rule_trail
    # …CnChapter absorbed as the MLN raw-1 top.
    assert chap1.numbering.style_key == MULTI_LEVEL_NUM
    assert "backfill_top_level" in chap1.rule_trail
    assert chap2.numbering.style_key == MULTI_LEVEL_NUM
