"""G11/G12 end-to-end tests: real .docx fixtures through the full smart path.

Fixtures are committed binaries (decoupled from python-docx version drift);
regenerate deliberately with:

    python tests/parser/docx/test_smart_heading_e2e.py --regen

The LLM is a deterministic mock; spaCy judgments are the real ones, so these
tests skip when the pinned models are absent (see test_smart_heading_guards).
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

FIXTURE_ROOT = Path(__file__).resolve().parent / "golden" / "smart_heading"


pytestmark = [
    pytest.mark.offline,
    pytest.mark.requires_spacy_models,
]


# ---------------------------------------------------------------------------
# fixture builders (used only by --regen)
# ---------------------------------------------------------------------------


def _p(
    doc,
    text: str,
    *,
    size: float = 12.0,
    bold: bool = False,
    center: bool = False,
    outline: int | None = None,
    page_break: bool = False,
    pad: str = "",
):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    para = doc.add_paragraph()
    if pad:
        # Leading whitespace in its OWN run (python-docx sets
        # xml:space="preserve" for it), matching how WPS/Word write the
        # 空格排版 shape: the pad and the text are separate runs.
        pad_run = para.add_run(pad)
        pad_run.font.size = Pt(size)
    run = para.add_run(text)
    if page_break:
        # explicit page break at the start of the run (before the text)
        br = OxmlElement("w:br")
        br.set(qn("w:type"), "page")
        run._r.insert(0, br)
    run.font.size = Pt(size)
    run.bold = bold
    p_pr = para._p.get_or_add_pPr()
    if center:
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "center")
        p_pr.append(jc)
    if outline is not None:
        el = OxmlElement("w:outlineLvl")
        el.set(qn("w:val"), str(outline))
        p_pr.append(el)
    return para


def _body_filler(doc, n: int, *, prefix: str = "正文", size: float = 12.0) -> None:
    for i in range(n):
        _p(
            doc,
            f"{prefix}第{i}段，本段用于撑起文档的基准字号统计与篇幅门槛，内容以句号结尾。",
            size=size,
        )


def _build_redhead():
    from docx import Document

    doc = Document()
    _p(doc, "某某市人民政府文件", size=22.0, center=True)
    _p(doc, "关于加强某某管理的通知", size=16.0, center=True)
    _p(doc, "某政发〔2026〕5号", size=12.0, center=True)
    doc.add_paragraph("")
    _p(doc, "为了加强管理工作，现将有关事项通知如下。", size=12.0)
    _p(doc, "一、总体要求", size=14.0, bold=True)
    _body_filler(doc, 6)
    _p(doc, "（一）提高认识", size=12.0, bold=True)
    _body_filler(doc, 5)
    _p(doc, "（二）加强领导", size=12.0, bold=True)
    _body_filler(doc, 5)
    _p(doc, "二、工作重点", size=14.0, bold=True)
    _body_filler(doc, 6)
    _p(doc, "（一）突出重点任务", size=12.0, bold=True)
    _body_filler(doc, 5)
    return doc


def _build_signature_pad():
    """Controlled contrast for the space-padded 落款 rule.

    Both centered lines sit at the body size (12pt), are equally short and
    equally free of body signals — the ONLY difference is that 某某市科学技术局
    carries a wide leading space pad, the 公文 author's way of parking a
    signature at the bottom right of a centered paragraph. Body paragraphs
    separate the centered lines so neither joins the other's centered run (the
    anti-poetry cap must not be what decides this test).
    """
    from docx import Document

    doc = Document()
    _p(doc, "关于开展某某专项工作的函", size=18.0, center=True)
    _body_filler(doc, 6, prefix="缘由")
    _p(doc, "一、工作安排", size=12.0)
    _body_filler(doc, 6, prefix="安排")
    _p(doc, "编制说明", size=12.0, center=True)  # genuinely centered heading
    _body_filler(doc, 6, prefix="说明")
    _p(doc, "二、联系方式", size=12.0)
    _body_filler(doc, 6, prefix="联系")
    _p(doc, "某某市科学技术局", size=12.0, center=True, pad=" " * 29)
    _p(doc, "2026年7月31日", size=12.0, center=True, pad=" " * 30)
    return doc


def _build_citation_swallows_heading():
    """A citation line adjacent to an outlineLvl heading (the test21 shape).

    `（2）《…》。` is admitted as a candidate through the numbered-series channel
    — its strong-body verdict is DEFERRED to the post-merge sweep — and sits
    right before `【政策内容】`, an outlineLvl=0 baseline heading. The merge pass
    runs between admission and the sweep, so without the strong-body gates it
    absorbs that heading, the sweep then demotes the join, and the stranded
    outline member trips I2 — costing the WHOLE document its smart output,
    cover title block included.

    `【政策执行期】` / `【办理方式】` are the untouched siblings: whatever level
    they land on, `【政策内容】` must land on the same one.
    """
    from docx import Document

    doc = Document()
    _p(doc, "某某省支持某某产业园", size=22.0, center=True)
    _p(doc, "发展税费政策措施指引", size=22.0, center=True)
    _p(doc, "某某省某某局", size=14.0, center=True)
    _p(doc, "2026年7月", size=14.0, center=True)
    _p(doc, "为便于纳税人全面了解税费政策，特编写本指引。", size=12.0)
    _body_filler(doc, 6, prefix="序言")
    _p(doc, "5.4为农户及小型微型企业提供融资担保业务免征增值税", size=12.0, outline=3)
    _p(doc, "【政策依据】", size=12.0)
    _p(doc, "（1）《某某部关于某某增值税政策的通知》（某税〔2017〕90号）；", size=12.0)
    _p(
        doc,
        "（2）《某某部 某某局 某某委员会 某某部关于印发中小企业划型标准规定的通知》"
        "（某部联企业〔2011〕300号）。",
        size=12.0,
    )
    _p(doc, "【政策内容】", size=12.0, outline=0)
    _body_filler(doc, 5, prefix="政策内容")
    _p(doc, "【政策执行期】", size=12.0, outline=0)
    _body_filler(doc, 5, prefix="执行期")
    _p(doc, "【办理方式】", size=12.0, outline=0)
    _body_filler(doc, 5, prefix="办理方式")
    return doc


def _build_regulation():
    from docx import Document

    doc = Document()
    _p(doc, "某某管理条例", size=20.0, center=True)
    _p(doc, "（2026年修订）", size=12.0, center=True)
    _p(doc, "本条例经相关会议审议通过，自发布之日起施行。", size=12.0)
    _p(doc, "第一章 总则", size=14.0, bold=True)
    _p(doc, "第一条", size=12.0, bold=True)
    _body_filler(doc, 5, prefix="总则条文")
    _p(doc, "第二条", size=12.0, bold=True)
    _body_filler(doc, 5, prefix="适用范围条文")
    _p(doc, "第二章 管理规范", size=14.0, bold=True)
    _p(doc, "第三条", size=12.0, bold=True)
    _body_filler(doc, 5, prefix="管理规范条文")
    _p(doc, "第四条", size=12.0, bold=True)
    _body_filler(doc, 5, prefix="监督检查条文")
    return doc


def _build_outline_intact():
    from docx import Document

    doc = Document()
    _p(doc, "系统设计说明书", size=12.0, outline=0)
    _body_filler(doc, 5, prefix="概述")
    _p(doc, "总体结构", size=12.0, outline=1)
    _body_filler(doc, 5, prefix="结构")
    _p(doc, "接口设计", size=12.0, outline=1)
    _body_filler(doc, 5, prefix="接口")
    _p(doc, "数据结构", size=12.0, outline=2)
    _body_filler(doc, 5, prefix="数据")
    return doc


def _build_question_bank():
    from docx import Document

    doc = Document()
    for i in range(60):
        _p(doc, f"{i + 1}. 下面关于某某概念的说法正确的是", size=12.0)
        _p(doc, "A. 选项甲的描述  B. 选项乙的描述", size=10.5)
    return doc


def _build_spliced():
    from docx import Document

    doc = Document()
    _p(doc, "数字化转型研究综述", size=18.0, center=True)
    _body_filler(doc, 8, prefix="第一篇正文")
    _p(doc, "供应链韧性分析报告", size=18.0, center=True, page_break=True)
    _body_filler(doc, 8, prefix="第二篇正文")
    return doc


def _build_oversize_outline():
    from docx import Document
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    # with soft break: first line stays a heading
    para = doc.add_paragraph()
    head = para.add_run("含软回车的超长大纲标题首行")
    head.font.size = Pt(14)
    head.add_break(WD_BREAK.LINE)
    tail = para.add_run("余部内容" * 60)
    tail.font.size = Pt(12)
    p_pr = para._p.get_or_add_pPr()
    el = OxmlElement("w:outlineLvl")
    el.set(qn("w:val"), "0")
    p_pr.append(el)
    _body_filler(doc, 4)
    # without soft break: whole paragraph demotes
    _p(doc, "无软回车的超长大纲标题" + "延长内容" * 60, size=12.0, outline=0)
    _body_filler(doc, 4)
    return doc


def _build_demoted_parent():
    """test14 shape: 句号-terminated CnNum parents (一、/二、) demote in the
    post-merge sweep; their non-strong CnParentNum children (（一）/（二）) must
    cascade down with them instead of surviving as orphan level-2 headings."""
    from docx import Document

    doc = Document()
    _p(doc, "某某税费优惠通知", size=18.0, center=True)
    _p(doc, "为落实税费优惠政策，现将有关事项通知如下。", size=12.0)
    _p(doc, "一、对节能汽车，减半征收车船税。", size=14.0, bold=True)
    _p(
        doc,
        "（一）减半征收车船税的节能乘用车应同时符合以下标准：",
        size=12.0,
        bold=True,
    )
    _body_filler(doc, 5, prefix="乘用车标准")
    _p(
        doc,
        "（二）减半征收车船税的节能商用车应同时符合以下标准：",
        size=12.0,
        bold=True,
    )
    _body_filler(doc, 5, prefix="商用车标准")
    _p(doc, "二、对新能源车船，免征车船税。", size=14.0, bold=True)
    _body_filler(doc, 5, prefix="免征说明")
    return doc


def _build_demoted_parent_survivor():
    """Same as demoted_parent plus a shallower surviving heading (larger font,
    no numbering, no 句号 → its own level-1 band, above the demoted 14pt
    chapters): the title block must own the content up to it, and it opens its
    own block — the subtree cascade must not reach a same-or-shallower sibling."""
    doc = _build_demoted_parent()
    _p(doc, "综合说明", size=16.0, bold=True)
    _body_filler(doc, 5, prefix="综合说明")
    return doc


SCENARIOS = {
    "redhead": _build_redhead,
    "regulation": _build_regulation,
    "outline_intact": _build_outline_intact,
    "question_bank": _build_question_bank,
    "spliced": _build_spliced,
    "oversize_outline": _build_oversize_outline,
    "demoted_parent": _build_demoted_parent,
    "demoted_parent_survivor": _build_demoted_parent_survivor,
    "signature_pad": _build_signature_pad,
    "citation_swallows_heading": _build_citation_swallows_heading,
}


def _regen() -> None:
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    for name, builder in sorted(SCENARIOS.items()):
        buf = io.BytesIO()
        builder().save(buf)
        (FIXTURE_ROOT / f"{name}.docx").write_bytes(buf.getvalue())
        print(f"regenerated {name}")


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


class _Runtime:
    def __init__(self, llm):
        self.engine_params = {"smart_heading": True}
        self.llm_invoke = llm


def _make_llm(title_responses: dict[str, dict], counter: list | None = None):
    """Deterministic judge: keyed on a needle found in the prompt; unmatched
    windows answer 'not a title block, everything is body'."""

    def _llm(prompt: str, *, system_prompt: str | None = None) -> str:
        if counter is not None:
            counter.append(prompt)
        for needle, resp in title_responses.items():
            if needle in prompt:
                return json.dumps(resp, ensure_ascii=False)
        ids = [int(m) for m in re.findall(r"^\[(\d+)\]", prompt, re.M)]
        return json.dumps(
            {"is_title_block": False, "headings": [], "body": ids},
            ensure_ascii=False,
        )

    return _llm


def _extract(
    name: str,
    llm,
    monkeypatch,
    *,
    min_tokens: int = 50,
    subdoc_min_tokens: int | None = None,
):
    from lightrag.parser.docx.parse_document import extract_docx_blocks

    # The whole-document and per-sub-document CB4 gates read separate env vars;
    # these fixtures are tiny, so force both low (sub defaults to the whole-doc
    # value) or the sub-document gate falls the fixture back to outline-only.
    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", str(min_tokens))
    monkeypatch.setenv(
        "DOCX_SMART_SUBDOC_MIN_TOKENS",
        str(min_tokens if subdoc_min_tokens is None else subdoc_min_tokens),
    )
    warnings: dict = {}
    metadata: dict = {}
    blocks = extract_docx_blocks(
        str(FIXTURE_ROOT / f"{name}.docx"),
        parse_warnings=warnings,
        parse_metadata=metadata,
        smart_heading_runtime=_Runtime(llm),
    )
    return blocks, warnings, metadata


def _summary(blocks) -> list[tuple]:
    return [
        (b["heading"], b["level"], bool(b.get("is_title_block", False))) for b in blocks
    ]


def _baseline(name: str):
    from lightrag.parser.docx.parse_document import extract_docx_blocks

    warnings: dict = {}
    metadata: dict = {}
    blocks = extract_docx_blocks(
        str(FIXTURE_ROOT / f"{name}.docx"),
        parse_warnings=warnings,
        parse_metadata=metadata,
    )
    return blocks, warnings, metadata


# ---------------------------------------------------------------------------
# G11 scenarios
# ---------------------------------------------------------------------------

_REDHEAD_TITLE = {
    # Red-header: the masthead 某某市人民政府文件 is the largest line but names
    # the issuing agency — it belongs in "publisher"; the real (smaller) title
    # line is the main title (the masthead clause steers the judge here).
    "关于加强某某管理的通知": {
        "is_title_block": True,
        "main_title": "关于加强某某管理的通知",
        "doc_number": "某政发〔2026〕5号",
        "publisher": "某某市人民政府文件",
    }
}


def test_redhead_document_structure(monkeypatch) -> None:
    """G11-1: title block + 一、/（一） hierarchy.

    Red-header masthead → publisher; the block heading is the plain main title
    (doc-number / publisher ride the composed heading, not the block heading).
    The same run also pins I1 (no baseline body text is lost) and G12-3 (the
    audit payload is byte-identical across repeated parses).
    """
    blocks, warnings, metadata = _extract(
        "redhead", _make_llm(_REDHEAD_TITLE), monkeypatch
    )
    summary = _summary(blocks)
    assert summary[0] == ("关于加强某某管理的通知", 0, True)
    by_heading = {h: (lv, tb) for h, lv, tb in summary}
    assert by_heading["一、总体要求"] == (1, False)
    assert by_heading["二、工作重点"] == (1, False)
    assert by_heading["（一）提高认识"] == (2, False)
    assert by_heading["（二）加强领导"] == (2, False)
    # parent chains: （一） under 一、 under the main title
    sub = next(b for b in blocks if b["heading"] == "（一）提高认识")
    assert sub["parent_headings"] == ["关于加强某某管理的通知", "一、总体要求"]
    assert metadata["first_heading"] == "关于加强某某管理的通知"
    assert metadata["doc_title"] == "关于加强某某管理的通知"

    # I1: every baseline character sequence survives (no TOC in this fixture).
    from lightrag.parser.docx.smart_heading.guardrails import (
        canonicalize_paragraph_text,
    )

    def _canon_all(blocks) -> str:
        return "".join(
            canonicalize_paragraph_text(line)
            for b in blocks
            for line in b["content"].split("\n")
        )

    base_blocks, _w, _m = _baseline("redhead")
    assert len(_canon_all(blocks)) >= len(_canon_all(base_blocks)) * 0.99
    assert "smart_fallback_baseline" not in warnings

    # G12-3: a second parse produces a byte-identical audit payload.
    _b2, _w2, metadata2 = _extract("redhead", _make_llm(_REDHEAD_TITLE), monkeypatch)
    assert json.dumps(
        metadata["smart_audit"], ensure_ascii=False, sort_keys=True
    ) == json.dumps(metadata2["smart_audit"], ensure_ascii=False, sort_keys=True)


_DEMOTED_PARENT_TITLE = {
    "某某税费优惠通知": {
        "is_title_block": True,
        "main_title": "某某税费优惠通知",
    }
}


def test_demoted_parent_cascades_to_subtree(monkeypatch) -> None:
    """test14 regression: 句号-terminated CnNum parents (一、/二、) demote in the
    post-merge sweep and take their non-strong （一）/（二） children down with
    them. Without the cascade the orphan level-2 children survive, re-anchor to
    the L0 title block, and the last one swallows everything to EOF.

    Every numbered heading demotes and no surviving heading follows, so the
    assembler (a title block owns its content until the next surviving heading
    or EOF) correctly places the whole body in the single L0 title block — the
    fix's point is that no （二） structural block is left to swallow it.
    """
    blocks, warnings, metadata = _extract(
        "demoted_parent", _make_llm(_DEMOTED_PARENT_TITLE), monkeypatch
    )
    summary = _summary(blocks)
    # every numbered heading demoted ⇒ the sole block is the title block
    assert summary == [("某某税费优惠通知", 0, True)]
    tb = blocks[0]
    assert tb["parent_headings"] == []
    # no orphan structural block opened by any numbered heading
    assert not any(
        mark in (b["heading"] or "")
        for b in blocks
        for mark in ("（一）", "（二）", "一、", "二、")
    )
    # content intact and in order, all under the title block
    assert "（二）减半征收车船税的节能商用车" in tb["content"]
    assert "二、对新能源车船，免征车船税。" in tb["content"]
    assert tb["content"].index("（二）") < tb["content"].index("二、")
    # only （一）/（二） cascaded via subtree; 一、/二、 demoted by own/CB2 evidence
    assert warnings.get("smart_subtree_demotions") == 2
    assert "smart_fallback_baseline" not in warnings  # smart did not fall back
    assert metadata["doc_title"] == "某某税费优惠通知"


def test_demoted_parent_subtree_stops_at_surviving_sibling(monkeypatch) -> None:
    """The cascade stops at a same-or-shallower surviving sibling: the title
    block owns the demoted 一、…二、 span, and 综合说明 (a shallower 16pt heading)
    opens its own block instead of being swallowed."""
    blocks, warnings, metadata = _extract(
        "demoted_parent_survivor", _make_llm(_DEMOTED_PARENT_TITLE), monkeypatch
    )
    summary = _summary(blocks)
    assert summary == [("某某税费优惠通知", 0, True), ("综合说明", 1, False)]
    assert not any(
        mark in (b["heading"] or "")
        for b in blocks
        for mark in ("（一）", "（二）", "一、", "二、")
    )
    tb, surv = blocks[0], blocks[1]
    # demoted span (incl. 二、 and its filler) belongs to the title block
    assert "二、对新能源车船，免征车船税。" in tb["content"]
    assert "免征说明" in tb["content"]
    # the surviving sibling opens its own block and does not swallow the span
    assert "综合说明第0段" in surv["content"]
    assert "免征说明" not in surv["content"]
    assert warnings.get("smart_subtree_demotions") == 2
    assert "smart_fallback_baseline" not in warnings


def test_regulation_chapters_and_clauses(monkeypatch) -> None:
    """G11-3: 第X章 level 1, bare 第X条 (empty title allowed) level 2.

    The +1pt multi-window tier (A7) makes the 14pt chapter lines open LLM
    windows too; a faithful judge classifies them as headings — the blunt
    "everything is body" default would now revoke them for real (A10).
    """
    responses = {
        "某某管理条例": {
            "is_title_block": True,
            "main_title": "某某管理条例",
            "sub_title": "（2026年修订）",
        },
        "第一章 总则": {"is_title_block": False, "headings": [0, 1], "body": []},
        "第二章 管理规范": {"is_title_block": False, "headings": [0, 1], "body": []},
    }
    blocks, warnings, metadata = _extract(
        "regulation", _make_llm(responses), monkeypatch
    )
    by_heading = {b["heading"]: b["level"] for b in blocks}
    assert by_heading["第二章 管理规范"] == 1
    for clause in ("第一条", "第二条", "第三条", "第四条"):
        assert by_heading[clause] == 2, by_heading
    # The sub-title merges into the level-0 doc title with a double-space
    # separator, and fans out consistently to the meta doc_title and every
    # descendant's parent_headings root.
    merged = "某某管理条例  （2026年修订）"
    title = next(b for b in blocks if b.get("is_title_block"))
    assert (title["heading"], title["level"]) == (merged, 0)
    assert metadata["doc_title"] == merged
    chapter = next(b for b in blocks if b["heading"] == "第一章 总则")
    assert chapter["level"] == 1
    assert chapter["parent_headings"] == [merged]


def test_outline_intact_structure_equivalent(monkeypatch) -> None:
    """G11-6: a well-outlined doc keeps its baseline structure under smart."""
    base_blocks, _bw, _bm = _baseline("outline_intact")
    smart_blocks, warnings, _m = _extract("outline_intact", _make_llm({}), monkeypatch)
    base = [(b["heading"], b["level"], b["content"]) for b in base_blocks]
    smart = [(b["heading"], b["level"], b["content"]) for b in smart_blocks]
    assert smart == base
    assert "smart_fallback_baseline" not in warnings


def test_question_bank_cb1_yields_no_phantom_headings(monkeypatch) -> None:
    """G11-4: the CB1 breaker keeps a question bank heading-free.

    The invariant is "CB1 engages and no phantom heading survives", NOT the
    specific mechanism. CB1 may recover via graduated demotion (peel the en_num
    question-number tier off — the path taken here, 0 candidates remain), via
    blanket re-estimation, or by tripping to outline-only; all keep the bank
    heading-free. Assert the engagement + outcome, not the branch."""
    blocks, warnings, metadata = _extract("question_bank", _make_llm({}), monkeypatch)
    assert (
        warnings.get("smart_cb1_reestimated", 0) >= 1
        or warnings.get("smart_cb1_graduated_demotions", 0) >= 1
    )
    # No phantom heading blocks: everything stays one preface block.
    assert all(not b.get("is_title_block") for b in blocks)
    assert {b["heading"] for b in blocks} == {"Preface/Uncategorized"}
    # Accepted smart output with no title block: doc_title is explicitly empty.
    assert metadata["doc_title"] == ""


def test_spliced_articles_only_opening_line_is_title_block(monkeypatch) -> None:
    """A page break in a spliced document does not create another level-0
    root; the later large line remains an ordinary structural heading."""
    responses = {
        "数字化转型研究综述": {
            "is_title_block": True,
            "main_title": "数字化转型研究综述",
        },
        "供应链韧性分析报告": {
            "is_title_block": True,
            "main_title": "供应链韧性分析报告",
        },
    }
    blocks, warnings, metadata = _extract("spliced", _make_llm(responses), monkeypatch)
    titles = [b for b in blocks if b.get("is_title_block")]
    assert [t["heading"] for t in titles] == ["数字化转型研究综述"]
    assert titles[0]["level"] == 0
    second = next(b for b in blocks if b["heading"] == "供应链韧性分析报告")
    assert not second.get("is_title_block")
    assert second["level"] == 1
    assert metadata["first_heading"] == "数字化转型研究综述"
    assert metadata["doc_title"] == "数字化转型研究综述"


def test_space_padded_centered_signature_is_not_a_heading(monkeypatch) -> None:
    """A 落款 the author positioned by padding a centered paragraph with spaces
    is not a heading, while an unpadded centered line at the same size is.

    Fix-proof: 某某市科学技术局 is centered, at FS_base, short, and free of
    numbering / strong-body / caption / date signals, so before
    ``is_visually_centered`` the solo centered channel promoted it — the
    difference from 编制说明 is the leading pad and nothing else.
    """
    responses = {
        "关于开展某某专项工作的函": {
            "is_title_block": True,
            "main_title": "关于开展某某专项工作的函",
        }
    }
    blocks, warnings, metadata = _extract(
        "signature_pad", _make_llm(responses), monkeypatch
    )
    headings = {b["heading"] for b in blocks}
    assert "某某市科学技术局" not in headings
    assert "2026年7月31日" not in headings
    # The unpadded centered line at the SAME size still takes the channel —
    # this rule narrows the centered channel, it does not close it.
    assert "编制说明" in headings
    # Both padded lines are reported; the count is over centered paragraphs the
    # pad disqualified, not only those that would otherwise have been promoted.
    assert warnings.get("smart_center_pad_offset") == 2
    # Nothing is dropped: the signature and date land as body text.
    body = "\n".join(b["content"] for b in blocks)
    assert "某某市科学技术局" in body
    assert "2026年7月31日" in body
    assert "smart_fallback_baseline" not in warnings
    assert metadata["doc_title"] == "关于开展某某专项工作的函"
    # The disqualified paragraphs match no rule afterwards and so leave NO
    # decision — the audit row is their only trace. Record order, and only
    # ints/floats/strs, so the artifact stays deterministic across runs.
    events = [
        e
        for e in metadata["smart_audit"]["rule_events"]
        if e["rule"] == "center_pad_offset"
    ]
    assert [e["index"] for e in events] == sorted(e["index"] for e in events)
    assert [e["pad_em"] for e in events] == [14.5, 15.0]


def test_citation_line_does_not_swallow_an_outline_heading(monkeypatch) -> None:
    """A body-shaped citation line must not absorb the outlineLvl heading next
    to it — one such merge used to cost the WHOLE document its smart output.

    Chain being locked: `（2）《…》。` is admitted through the numbered-series
    channel with its strong-body verdict deferred to the post-merge sweep; the
    merge pass runs in between and swallowed `【政策内容】`; the sweep then
    demoted the join, stranding that outlineLvl paragraph without a decision;
    invariant I2 tripped and the document fell back to baseline assembly, which
    has no notion of title blocks.

    Fix-proof: with the merge gates reverted this fixture reports
    ``guardrail violation (I1 missing=0, I2=[15], ...)`` — no title block, no
    ``doc_title``, and the cover lines land in a `Preface/Uncategorized` block.
    The three assertions below all flip on that revert. Note that `【政策内容】`
    stays a heading either way (baseline splits on outlineLvl), which is exactly
    why the fallback is the safe outcome and why it is NOT the discriminator.
    """
    responses = {
        "某某省支持某某产业园": {
            "is_title_block": True,
            "main_title": "某某省支持某某产业园发展税费政策措施指引",
            "publisher": "某某省某某局",
        }
    }
    blocks, warnings, metadata = _extract(
        "citation_swallows_heading", _make_llm(responses), monkeypatch
    )
    assert "smart_fallback_baseline" not in warnings
    assert blocks[0]["level"] == 0
    assert blocks[0]["is_title_block"] is True
    assert metadata["doc_title"] == "某某省支持某某产业园发展税费政策措施指引"
    # The merge never happens, so no member is stranded and nothing is unwound.
    assert "smart_heading_merges" not in warnings
    assert "smart_merge_outline_stranded" not in warnings

    levels = {b["heading"]: b["level"] for b in blocks}
    # 【政策内容】 keeps its own heading identity at its siblings' level.
    assert levels["【政策内容】"] == levels["【政策执行期】"] == levels["【办理方式】"]
    # The citation lines stay body text and are not lost.
    body = "\n".join(b["content"] for b in blocks)
    assert "（某部联企业〔2011〕300号）。" in body
    assert "（2）《某某部" not in {b["heading"][:7] for b in blocks}


# ---------------------------------------------------------------------------
# G12 environment / gates
# ---------------------------------------------------------------------------


def test_short_document_skips_smart_with_zero_llm_calls(
    monkeypatch, lightrag_caplog
) -> None:
    """G12-2: below the whole-doc token gate smart never runs.

    The skip must also be visible in the server log, not only in the
    smart_audit.json sidecar: the output is otherwise identical to
    smart_heading being off, which reads as "the switch does nothing".
    ``lightrag_caplog``, not bare ``caplog``: the ``lightrag`` logger does not
    propagate, and pytest < 9.1 would capture nothing (tests/_log_capture.py).
    """
    import logging

    calls: list = []
    with lightrag_caplog.at_level(logging.INFO, logger="lightrag"):
        blocks, warnings, metadata = _extract(
            "redhead",
            _make_llm(_REDHEAD_TITLE, counter=calls),
            monkeypatch,
            min_tokens=100000,
        )
    skipped = [
        r.getMessage() for r in lightrag_caplog.records if "skipped" in r.getMessage()
    ]
    assert len(skipped) == 1
    assert "DOCX_SMART_MIN_TOKENS=100000" in skipped[0]
    assert warnings.get("smart_skipped_short_document") == 1
    assert calls == []  # zero LLM calls
    # CB4 skip ships baseline output — baseline doc_title semantics with it.
    assert "doc_title" not in metadata
    base_blocks, _w, _m = _baseline("redhead")
    assert _summary(blocks) == _summary(base_blocks)


def test_oversize_outline_paragraphs_never_crash(monkeypatch) -> None:
    """G12-4: >200-char outline paragraphs — soft-break keeps the first line
    as a heading; no soft break demotes to body; no DocxContentError."""
    blocks, warnings, _ = _extract("oversize_outline", _make_llm({}), monkeypatch)
    headings = {b["heading"] for b in blocks}
    assert "含软回车的超长大纲标题首行" in headings
    assert not any("无软回车" in h for h in headings)
    joined = "\n".join(b["content"] for b in blocks)
    assert "无软回车的超长大纲标题" in joined  # preserved as body (I1)
    assert "余部内容" in joined


if __name__ == "__main__":
    import sys

    if "--regen" in sys.argv:
        _regen()
    else:
        print(__doc__)


def test_softbreak_heading_lands_single_line(monkeypatch, tmp_path) -> None:
    """A heading paragraph that keeps its soft-break lines is one title.

    Pass3 renders it as a single CJK-joined line. Multi-line
    headings could never match their I1 source paragraph and would fall the
    whole document back to baseline."""
    from docx import Document
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    para = doc.add_paragraph()
    r1 = para.add_run("年度工作总结")
    r1.add_break(WD_BREAK.LINE)
    r2 = para.add_run("与下年度展望")
    for r in (r1, r2):
        r.font.size = Pt(16)
    lvl = OxmlElement("w:outlineLvl")
    lvl.set(qn("w:val"), "0")
    para._p.get_or_add_pPr().append(lvl)
    _body_filler(doc, 6)
    path = tmp_path / "softbreak.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert "smart_fallback_baseline" not in warnings  # I1 held
    headings = [b["heading"] for b in blocks]
    assert "年度工作总结与下年度展望" in headings
    assert all("\n" not in h for h in headings)
    joined = "\n".join(b["content"] for b in blocks)
    assert "# 年度工作总结与下年度展望" in joined


def test_heading_starting_with_hash_keeps_smart_result(monkeypatch, tmp_path) -> None:
    """A heading whose own text starts with "#" ("#1 Safety procedures") is
    rendered "# #1 Safety procedures". The I1 check must strip only that
    prefix, or the source paragraph reads as lost and the whole document falls
    back to baseline. The soft-break test above covers a different I1 mismatch
    (a multi-line heading), so this case gets its own document."""
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    for title in ("Overview", "#1 Safety procedures"):
        para = doc.add_paragraph()
        para.add_run(title).font.size = Pt(16)
        lvl = OxmlElement("w:outlineLvl")
        lvl.set(qn("w:val"), "0")
        para._p.get_or_add_pPr().append(lvl)
        _body_filler(doc, 4)
    path = tmp_path / "hash_heading.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    monkeypatch.setenv("DOCX_SMART_SUBDOC_MIN_TOKENS", "10")
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert "smart_fallback_baseline" not in warnings
    assert [b["heading"] for b in blocks] == ["Overview", "#1 Safety procedures"]


def test_softbreak_title_block_lands_single_line(monkeypatch, tmp_path) -> None:
    """A soft-break COVER title (no outline level — the LLM title-block
    channel, not the plain-heading one) echoed by the LLM with its ``\\n``
    intact must land single-line in the block heading, the meta doc_title
    and every descendant's parent_headings."""
    from docx import Document
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    para = doc.add_paragraph()
    r1 = para.add_run("年度述职")
    r1.add_break(WD_BREAK.LINE)
    r2 = para.add_run("报告")
    for r in (r1, r2):
        r.font.size = Pt(22)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    para._p.get_or_add_pPr().append(jc)
    # A strong-body line right after the title pins the single-paragraph
    # title-block channel (same trick as the mixed G11-7 fixture).
    _p(doc, "本篇为年度述职报告正文的开篇说明，请结合材料审阅。", size=12.0)
    _p(doc, "一、工作回顾", size=14.0, bold=True)
    _body_filler(doc, 6, prefix="工作回顾正文")
    _p(doc, "二、来年计划", size=14.0, bold=True)
    _body_filler(doc, 6, prefix="来年计划正文")
    path = tmp_path / "softbreak_title.docx"
    doc.save(str(path))

    responses = {"年度述职": {"is_title_block": True, "main_title": "年度述职\n报告"}}
    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "50")
    monkeypatch.setenv("DOCX_SMART_SUBDOC_MIN_TOKENS", "50")
    warnings: dict = {}
    metadata: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata=metadata,
        smart_heading_runtime=_Runtime(_make_llm(responses)),
    )
    assert "smart_fallback_baseline" not in warnings
    title = next(b for b in blocks if b.get("is_title_block"))
    assert title["heading"] == "年度述职报告"
    assert metadata["doc_title"] == "年度述职报告"
    sub = next(b for b in blocks if b["heading"] == "一、工作回顾")
    assert sub["parent_headings"] == ["年度述职报告"]
    for b in blocks:
        assert "\n" not in b["heading"]
        assert all("\n" not in h for h in b["parent_headings"])


def test_extreme_length_fallback_g9_4(monkeypatch, tmp_path) -> None:
    """G9-4: smart output shrinking below 30% of the baseline (a TOC-
    dominated document) falls the WHOLE document back to baseline output —
    TOC lines included — with the fallback warning."""
    from docx import Document

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    for i in range(40):
        _p(doc, f"第{i + 1}章 目录条目标题的完整章节文字............{i + 3}", size=12.0)
    _body_filler(doc, 4)
    path = tmp_path / "toc_dominated.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    metadata: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata=metadata,
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert warnings.get("smart_fallback_baseline") == 1
    # Fallback output keeps the TOC, so the removal claim must not land.
    assert "smart_toc_removed_paragraphs" not in warnings
    # The smart-only doc_title key must not survive the fallback either.
    assert "doc_title" not in metadata
    joined = "\n".join(b["content"] for b in blocks)
    assert "第1章 目录条目标题" in joined  # baseline keeps the TOC lines

    baseline = extract_docx_blocks(str(path), parse_warnings={}, parse_metadata={})
    assert [(b["heading"], b["level"], b["content"]) for b in blocks] == [
        (b["heading"], b["level"], b["content"]) for b in baseline
    ]


def test_toc_retention_short_toc_kept_as_body(monkeypatch, tmp_path) -> None:
    """A 3-line TOC within the keep budget is retained entirely as body.

    There is no removal claim or ellipsis, and none of its entries becomes a
    heading. The CB4 short-document skip still ships baseline output (TOC
    intact) with no content claims. (Fallback side: test_extreme_length_...)"""
    from docx import Document

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    _p(doc, "第一章 绪论............3", size=12.0)
    _p(doc, "第二章 方法............12", size=12.0)
    _p(doc, "第三章 结论............25", size=12.0)
    _body_filler(doc, 12)
    path = tmp_path / "toc_small.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert "smart_fallback_baseline" not in warnings
    # 3 ≤ keep(5): all kept as body, nothing removed, no ellipsis.
    assert "smart_toc_removed_paragraphs" not in warnings
    assert "smart_toc_removed_lines" not in warnings
    assert warnings.get("smart_toc_kept_lines") == 3
    joined = "\n".join(b["content"] for b in blocks)
    assert "第一章 绪论" in joined  # retained as body, not dropped
    assert "……" not in joined  # nothing elided → no ellipsis line
    assert all(b["heading"] != "第一章 绪论............3" for b in blocks)

    # CB4 skip on the same document: baseline output keeps the TOC, so no
    # content claim appears even though detection saw the TOC run.
    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "100000")
    skip_warnings: dict = {}
    skip_blocks = extract_docx_blocks(
        str(path),
        parse_warnings=skip_warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert skip_warnings.get("smart_skipped_short_document") == 1
    assert "smart_toc_removed_paragraphs" not in skip_warnings
    assert "smart_toc_kept_lines" not in skip_warnings
    assert "第一章 绪论" in "\n".join(b["content"] for b in skip_blocks)


def test_toc_retention_long_toc_truncates_with_ellipsis(monkeypatch, tmp_path) -> None:
    """A TOC longer than the keep budget keeps its first 5 lines as body under
    the 目录 heading and collapses the tail to a single '……'; the removal claim
    is line-accurate (5 kept, 3 removed lines, 3 fully-dropped paragraphs)."""
    from docx import Document

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    _p(doc, "目录", size=16.0)
    for i in range(8):
        _p(doc, f"第{i + 1}章 标题............{i + 3}", size=12.0)
    _body_filler(doc, 12)
    path = tmp_path / "toc_long.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert "smart_fallback_baseline" not in warnings
    assert warnings.get("smart_toc_kept_lines") == 5
    assert warnings.get("smart_toc_removed_lines") == 3
    assert warnings.get("smart_toc_removed_paragraphs") == 3
    lines = [ln for b in blocks for ln in b["content"].split("\n")]
    kept = [ln for ln in lines if ln.startswith("第") and "章 标题" in ln]
    assert len(kept) == 5
    assert any(ln.startswith("第1章") for ln in kept)
    assert any(ln.startswith("第5章") for ln in kept)
    assert not any(ln.startswith("第6章") for ln in lines)  # 6-8 elided
    assert lines.count("……") == 1  # a single standalone ellipsis line
    # retained entries land under the 目录 heading, not orphaned
    toc_block = next(b for b in blocks if b["heading"] == "目录")
    assert "……" in toc_block["content"]


def test_mixed_document_keeps_one_title_root(monkeypatch, tmp_path) -> None:
    """A later page-broken single line stays below the document title instead
    of splitting the document into a second level-0 sub-document."""
    from docx import Document

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    _p(doc, "管理工作指引手册", size=18.0, center=True)
    # A strong-body line right after each big title pins the title-block
    # window to the single-paragraph channel (otherwise the multi window
    # would swallow the following headings/questions as block members).
    _p(doc, "本篇给出管理工作的总体指引，请结合实际执行。", size=12.0)
    _p(doc, "一、总体要求", size=14.0, bold=True)
    _body_filler(doc, 6, prefix="总体要求正文")
    _p(doc, "二、工作安排", size=14.0, bold=True)
    _body_filler(doc, 6, prefix="工作安排正文")
    _p(doc, "附录题库", size=18.0, center=True, page_break=True)
    _p(doc, "以下为附录题库内容，请按要求作答。", size=12.0)
    for i in range(60):
        _p(doc, f"{i + 1}. 下面关于某某概念的说法正确的是", size=12.0)
        _p(doc, "A. 选项甲的描述  B. 选项乙的描述", size=10.5)
    path = tmp_path / "mixed.docx"
    doc.save(str(path))

    responses = {
        "管理工作指引手册": {"is_title_block": True, "main_title": "管理工作指引手册"},
        "附录题库": {"is_title_block": True, "main_title": "附录题库"},
    }
    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "50")
    # The healthy sub-document (一、总体要求 / 二、工作安排) is short; keep the
    # per-sub-document CB4 gate low too or it falls back to outline-only and
    # drops these size/bold headings.
    monkeypatch.setenv("DOCX_SMART_SUBDOC_MIN_TOKENS", "50")
    warnings: dict = {}
    metadata: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata=metadata,
        smart_heading_runtime=_Runtime(_make_llm(responses)),
    )

    titles = [b["heading"] for b in blocks if b.get("is_title_block")]
    assert titles == ["管理工作指引手册"]
    assert metadata["first_heading"] == "管理工作指引手册"
    assert metadata["doc_title"] == "管理工作指引手册"

    by_heading = {b["heading"]: b for b in blocks}
    assert "一、总体要求" in by_heading  # the healthy sub-doc kept smart
    assert by_heading["一、总体要求"]["level"] >= 1

    # Question lines remain body, owned by the ordinary appendix heading.
    assert "1. 下面关于某某概念的说法正确的是" not in by_heading
    appendix = by_heading["附录题库"]
    assert not appendix.get("is_title_block")
    assert appendix["level"] >= 1
    assert "下面关于某某概念" in appendix["content"]

    audit = metadata["smart_audit"]
    # CB1 still protects the question-bank portion from phantom headings, but
    # the whole document now has one structural scope rooted at the real title.
    # Recovery may be graduated demotion (en_num tier) or blanket re-estimation.
    assert (
        warnings.get("smart_cb1_reestimated", 0) >= 1
        or warnings.get("smart_cb1_graduated_demotions", 0) >= 1
    )
    assert len(audit["sub_documents"]) == 1
    assert audit["sub_documents"][0].get("headings") == 3


def test_subdoc_gate_follows_lowered_whole_doc_gate(monkeypatch, tmp_path) -> None:
    """The per-sub-document CB4 gate DEFAULTS to min(1000, DOCX_SMART_MIN_TOKENS):
    lowering only DOCX_SMART_MIN_TOKENS (the "run smart on short documents" knob)
    must also pull the sub-document floor down. Otherwise a short document clears
    the whole-document gate only to have its sub-documents silently fall back to
    outline-only — with the old independent 1000 default this asserts-false."""
    from docx import Document

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    _p(doc, "管理工作指引手册", size=18.0, center=True)
    # Strong body pins the title block to the single-paragraph channel so the
    # window does not swallow the headings below.
    _p(doc, "本篇给出管理工作的总体指引，请结合实际执行。", size=12.0)
    _p(doc, "一、总体要求", size=14.0, bold=True)
    _body_filler(doc, 4, prefix="总体要求正文")
    _p(doc, "二、工作安排", size=14.0, bold=True)
    _body_filler(doc, 4, prefix="工作安排正文")
    path = tmp_path / "short_subdoc.docx"
    doc.save(str(path))

    # The sub-document (everything under the title block) is far shorter than the
    # 1000-token default sub-gate; lower ONLY the whole-document gate and leave
    # the sub-gate env unset so the follow-down default (min(1000, 50)=50) applies.
    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "50")
    monkeypatch.delenv("DOCX_SMART_SUBDOC_MIN_TOKENS", raising=False)
    responses = {
        "管理工作指引手册": {"is_title_block": True, "main_title": "管理工作指引手册"}
    }
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm(responses)),
    )
    by_heading = {b["heading"] for b in blocks}
    # The short sub-document kept smart leveling (not outline-only), so its
    # size/bold headings survived.
    assert "一、总体要求" in by_heading
    assert "二、工作安排" in by_heading


def test_object_only_paragraph_stays_body_at_chain_sz(monkeypatch, tmp_path) -> None:
    """The test11 offender end to end, on a freshly built docx (no committed
    fixture needed): a paragraph whose style carries only ``w:szCs=28`` over
    a basedOn parent with ``w:sz=24``, holding a single bare ``w:object`` run
    (embedded OLE image, no rPr, no text). It must stay body content (I1) —
    never a heading block — and the audit must carry no promoted placeholder
    row: its size resolves through the sz TRACK to 12pt (= FS_base), and the
    zero-visible-char gate rejects every promotion channel regardless."""
    from docx import Document
    from docx.enum.style import WD_STYLE_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    doc = Document()
    base = doc.styles.add_style("SzBase", WD_STYLE_TYPE.PARAGRAPH)
    base.font.size = Pt(12)  # sz=24
    caption = doc.styles.add_style("CsCaption", WD_STYLE_TYPE.PARAGRAPH)
    caption.base_style = base
    rpr = caption.element.get_or_add_rPr()
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), "28")  # szCs only — the "10 图片及图题" shape
    rpr.append(szcs)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    caption.element.get_or_add_pPr().append(jc)

    _p(doc, "装配流程说明", size=16.0, outline=0)
    _body_filler(doc, 6)
    obj_para = doc.add_paragraph(style="CsCaption")
    obj_para.add_run()._r.append(OxmlElement("w:object"))
    _body_filler(doc, 6, prefix="后续")
    path = tmp_path / "object_only.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    metadata: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata=metadata,
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    assert "smart_fallback_baseline" not in warnings  # I1 held
    # Never a heading block…
    assert all(not b["heading"].lstrip().startswith("<drawing") for b in blocks)
    # …but the placeholder tag itself survives in body content (I1).
    joined = "\n".join(b["content"] for b in blocks)
    assert "<drawing" in joined
    # No audit row promoted the placeholder (no size_strong/base_center row).
    audit = metadata["smart_audit"]
    placeholder_rows = [
        r
        for r in audit["decisions"]
        if r["summary"].lstrip().startswith(("<drawing", "<equation"))
    ]
    assert all(r["is_heading"] is False for r in placeholder_rows)


@pytest.mark.parametrize(
    ("letter_fmt", "first", "second"),
    [
        pytest.param("lowerLetter", "a", "b", id="latin"),
        pytest.param("ganada", "가", "나", id="ganada"),
    ],
)
def test_paren_digit_and_letter_lists_keep_their_siblings_level(
    letter_fmt, first, second, tmp_path, monkeypatch
) -> None:
    """In a 1. a. 1) a) (1) (a) outline, (2) is (1)'s sibling and 2) is 1)'s.

    1) and a) share EnSingleParen, (1) and (a) EnDoubleParen. Grouped as one
    series, (2) took the level of the (a) before it and 2) dropped below
    everything (RFC #4863 proposal 1b). The Korean outline 1. 가. 1) 가) (1)
    (가) reads the same through its letter shadows, three letter series from
    three list levels (proposal 1). Depths are counted over the levels in
    use: the size band leaves one level unused under a., which is out of
    scope here.
    """
    from docx import Document
    from docx.oxml import parse_xml

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    doc = Document()
    levels = "".join(
        f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/>'
        f'<w:lvlText w:val="{text}"/></w:lvl>'
        for ilvl, (fmt, text) in enumerate(
            [
                ("decimal", "%1."),
                (letter_fmt, "%2."),
                ("decimal", "%3)"),
                (letter_fmt, "%4)"),
                ("decimal", "(%5)"),
                (letter_fmt, "(%6)"),
            ]
        )
    )
    numbering = doc.part.numbering_part.element
    numbering.append(
        parse_xml(
            f'<w:abstractNum xmlns:w="{w}" w:abstractNumId="91">{levels}</w:abstractNum>'
        )
    )
    numbering.append(
        parse_xml(
            f'<w:num xmlns:w="{w}" w:numId="91"><w:abstractNumId w:val="91"/></w:num>'
        )
    )
    outline = [
        (0, "Overview"),
        (1, "Background"),
        (2, "Current state"),
        (3, "Data collection"),
        (4, "Survey design"),
        (5, "Sampling"),
        (4, "Pilot run"),
        (3, "Analysis plan"),
        (2, "Reporting"),
        (1, "Budget"),
    ]
    for ilvl, title in outline:
        _p(doc, title, bold=True)._p.get_or_add_pPr().append(
            parse_xml(
                f'<w:numPr xmlns:w="{w}"><w:ilvl w:val="{ilvl}"/>'
                '<w:numId w:val="91"/></w:numPr>'
            )
        )
        for _ in range(2):
            _p(
                doc,
                "This paragraph describes the planned work in enough detail to "
                "read as body text. It names the schedule, the owner and the "
                "budget line for the item.",
            )
    path = tmp_path / "paren_outline.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings={},
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    level = {b["heading"]: b["level"] for b in blocks}
    in_use = sorted(set(level.values()))
    assert {heading: in_use.index(lv) + 1 for heading, lv in level.items()} == {
        "1. Overview": 1,
        f"{first}. Background": 2,
        "1) Current state": 3,
        f"{first}) Data collection": 4,
        "(1) Survey design": 5,
        f"({first}) Sampling": 6,
        "(2) Pilot run": 5,
        f"{second}) Analysis plan": 4,
        "2) Reporting": 3,
        f"{second}. Budget": 2,
    }


def _numbered_outline_blocks(
    num_fmt: str,
    tmp_path,
    monkeypatch,
    *,
    letter_start: int | None = None,
    parent_fmt: str | None = None,
    chapter_outline: int | None = 0,
    chapters: int = 2,
):
    """Extract a two-level auto-numbered outline rendered in ``num_fmt``
    (the parent level in ``parent_fmt`` when given), the first ``chapters``
    parents of two, with ``chapter_outline`` as their outline level."""
    from docx import Document
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import qn

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    doc = Document()
    numbering = doc.part.numbering_part.element
    if parent_fmt is None:
        parent_fmt = "decimal" if letter_start is not None else num_fmt
    child_label = "%2." if letter_start is not None else "%1.%2"
    child_start = 1 if letter_start is None else letter_start
    numbering.append(
        parse_xml(
            f'<w:abstractNum xmlns:w="{w}" w:abstractNumId="90">'
            f'<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="{parent_fmt}"/>'
            '<w:lvlText w:val="%1."/></w:lvl>'
            f'<w:lvl w:ilvl="1"><w:start w:val="{child_start}"/>'
            f'<w:numFmt w:val="{num_fmt}"/>'
            f'<w:lvlText w:val="{child_label}"/></w:lvl></w:abstractNum>'
        )
    )
    numbering.append(
        parse_xml(
            f'<w:num xmlns:w="{w}" w:numId="90"><w:abstractNumId w:val="90"/></w:num>'
        )
    )

    def numbered(text: str, ilvl: int, *, outline: int | None = None) -> None:
        ppr = _p(doc, text)._p.get_or_add_pPr()
        ppr.append(
            parse_xml(
                f'<w:numPr xmlns:w="{w}"><w:ilvl w:val="{ilvl}"/>'
                '<w:numId w:val="90"/></w:numPr>'
            )
        )
        if outline is not None:
            lvl = OxmlElement("w:outlineLvl")
            lvl.set(qn("w:val"), str(outline))
            ppr.append(lvl)

    for chapter in ("추진 배경", "추진 계획")[:chapters]:
        numbered(chapter, 0, outline=chapter_outline)
        _body_filler(doc, 3)
        for section in ("세부 현황", "세부 항목"):
            numbered(section, 1)
            _body_filler(doc, 3)
    path = tmp_path / f"{parent_fmt}-{num_fmt}.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    return blocks, warnings


@pytest.mark.parametrize(
    ("parent_fmt", "child_fmt", "labels", "chapter_outline", "levels"),
    [
        pytest.param(
            "koreanCounting",
            "koreanCounting",
            ("일.", "일.일", "일.이", "이.", "이.일", "이.이"),
            0,
            (1, 2, 2, 1, 2, 2),
            id="korean-counting",
        ),
        # A mixed compound label: a Hangul letter child under a decimal
        # parent. Read as Word renders it, 1.가 takes the leading "1." for
        # the parent's own label (1.a alike; the resolver test pins that
        # shadow). Without outline levels the decimal outline nests 1.1
        # under 1., so the case shows the nesting.
        pytest.param(
            "decimal",
            "ganada",
            ("1.", "1.가", "1.나", "2.", "2.가", "2.나"),
            None,
            (1, 2, 2, 1, 2, 2),
            id="ganada-child",
        ),
        # A document with one outlined parent: its two children are a list
        # of their own, which nests them under it. Left beside the parent,
        # the shadow would nest worse than the plain reading and be dropped.
        pytest.param(
            "decimal",
            "ganada",
            ("1.", "1.가", "1.나"),
            0,
            (1, 2, 2),
            id="ganada-child-lone-parent",
        ),
    ],
)
def test_shadow_format_outline_matches_decimal_except_for_labels(
    parent_fmt, child_fmt, labels, chapter_outline, levels, monkeypatch, tmp_path
) -> None:
    """An outline whose labels have a decimal shadow gets the decimal
    outline's smart result, with Word's labels in the text.

    Read with its Hangul labels, the smart pass takes "일." for a sentence and
    demotes the first outline heading to body (strong_body_multi_sentence),
    and "일.일" is no multi-level number. A mixed compound child (1.가, 1.a)
    reads as its leading "1.", the parent's own label. On the shadow
    rendering the pass sees what the decimal outline shows, and the labels
    are restored afterwards.
    """
    decimal, decimal_warnings = _numbered_outline_blocks(
        "decimal",
        tmp_path,
        monkeypatch,
        chapter_outline=chapter_outline,
        chapters=len(labels) // 3,
    )
    shadowed, shadowed_warnings = _numbered_outline_blocks(
        child_fmt,
        tmp_path,
        monkeypatch,
        parent_fmt=parent_fmt,
        chapter_outline=chapter_outline,
        chapters=len(labels) // 3,
    )

    titles = (
        "추진 배경",
        "세부 현황",
        "세부 항목",
        "추진 계획",
        "세부 현황",
        "세부 항목",
    )
    assert [(b["heading"], b["level"]) for b in shadowed] == [
        (f"{label} {title}", level)
        for label, title, level in zip(labels, titles, levels)
    ]
    expected = json.dumps(decimal, ensure_ascii=False)
    decimal_labels = ("1.", "1.1", "1.2", "2.", "2.1", "2.2")
    for decimal_label, label, title in zip(decimal_labels, labels, titles):
        decimal_line = f"{decimal_label} {title}"
        assert decimal_line in expected
        expected = expected.replace(decimal_line, f"{label} {title}")
    assert json.dumps(shadowed, ensure_ascii=False) == expected
    assert shadowed_warnings == decimal_warnings


def test_korean_letter_children_keep_word_labels_and_outline_levels(
    tmp_path, monkeypatch
) -> None:
    """Dotted chosung children get the lowerLetter outline's smart result,
    with Word's labels in the text. Starting at 14 crosses Word's restart:
    item 15 shows ㄱ. again but reads as o., not as a second item 1.
    """
    latin, latin_warnings = _numbered_outline_blocks(
        "lowerLetter", tmp_path, monkeypatch, letter_start=14
    )
    korean, korean_warnings = _numbered_outline_blocks(
        "chosung", tmp_path, monkeypatch, letter_start=14
    )
    assert [(block["heading"], block["level"]) for block in korean] == [
        ("1. 추진 배경", 1),
        ("ㅎ. 세부 현황", 2),
        ("ㄱ. 세부 항목", 2),
        ("2. 추진 계획", 1),
        ("ㅎ. 세부 현황", 2),
        ("ㄱ. 세부 항목", 2),
    ]
    expected = json.dumps(latin, ensure_ascii=False)
    expected = expected.replace("n. 세부 현황", "ㅎ. 세부 현황")
    expected = expected.replace("o. 세부 항목", "ㄱ. 세부 항목")
    assert json.dumps(korean, ensure_ascii=False) == expected
    assert korean_warnings == latin_warnings


@pytest.mark.parametrize(
    ("lists", "paragraphs", "expected"),
    [
        # Outlined 1.a children under Article parents: read as 1.1 the
        # children cannot nest under the clauses, and the Articles would
        # sink below them.
        pytest.param(
            {"90": [("decimal", "Article %1"), ("lowerLetter", "%1.%2")]},
            [("90", 0, None), ("90", 1, 1), ("90", 0, None), ("90", 1, 1)],
            [("Article 1", 1), ("1.a", 2), ("Article 2", 1), ("2.a", 2)],
            id="outlined-children-under-clauses",
        ),
        # A second list whose compound children do nest: reading it as 1.1
        # makes the first list's 1.a children rank as its parents.
        pytest.param(
            {
                "90": [
                    ("decimal", "Article %1"),
                    ("lowerLetter", "%1.%2"),
                    ("lowerRoman", "%3."),
                ],
                "91": [("decimal", "%1."), ("lowerLetter", "%1.%2")],
            },
            [("90", 0, None), ("90", 1, None), ("90", 2, None)] * 2
            + [("91", 0, None), ("91", 1, None)] * 2,
            [
                ("Article 1", 1),
                ("1.a", 2),
                ("i.", 3),
                ("Article 2", 1),
                ("2.a", 2),
                ("i.", 3),
            ],
            id="second-list-shares-the-series",
        ),
    ],
)
def test_compound_shadows_are_dropped_when_they_break_the_lists_nesting(
    lists, paragraphs, expected, monkeypatch, tmp_path
) -> None:
    """A document whose compound labels (1.a) would nest worse read as 1.1
    than as Word renders them keeps the plain reading: its first list
    nests as the list levels say."""
    from docx import Document
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import qn

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    doc = Document()
    numbering = doc.part.numbering_part.element
    for num_id, list_levels in lists.items():
        body = "".join(
            f'<w:lvl w:ilvl="{ilvl}"><w:start w:val="1"/>'
            f'<w:numFmt w:val="{fmt}"/><w:lvlText w:val="{text}"/></w:lvl>'
            for ilvl, (fmt, text) in enumerate(list_levels)
        )
        numbering.append(
            parse_xml(
                f'<w:abstractNum xmlns:w="{w}" w:abstractNumId="{num_id}">'
                f"{body}</w:abstractNum>"
            )
        )
        numbering.append(
            parse_xml(
                f'<w:num xmlns:w="{w}" w:numId="{num_id}">'
                f'<w:abstractNumId w:val="{num_id}"/></w:num>'
            )
        )
    for k, (num_id, ilvl, outline) in enumerate(paragraphs):
        ppr = _p(doc, f"Topic {k}", bold=True)._p.get_or_add_pPr()
        ppr.append(
            parse_xml(
                f'<w:numPr xmlns:w="{w}"><w:ilvl w:val="{ilvl}"/>'
                f'<w:numId w:val="{num_id}"/></w:numPr>'
            )
        )
        if outline is not None:
            lvl = OxmlElement("w:outlineLvl")
            lvl.set(qn("w:val"), str(outline))
            ppr.append(lvl)
        _body_filler(doc, 3)
    path = tmp_path / "compound.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings={},
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )

    headings = [
        (b["heading"].split(" Topic")[0], b["level"])
        for b in blocks
        if b.get("heading")
    ]
    assert headings[: len(expected)] == expected


def _typed_statute_blocks(lang: str, tmp_path, monkeypatch):
    """Extract a two-chapter statute whose labels are typed at body size."""
    from docx import Document

    from lightrag.parser.docx.parse_document import extract_docx_blocks

    if lang == "ko":
        chapters = (
            (
                "제1장 총칙",
                (
                    "제1조(목적) 이 법은 공공기록물의 관리에 필요한 사항을 정함을 목적으로 한다.",
                    "제2조(정의) 이 법에서 사용하는 용어의 뜻은 다음과 같다.",
                ),
            ),
            (
                "제2장 기록물관리기관",
                (
                    "제3조(설치) 중앙기록물관리기관을 둔다.",
                    "제4조(기능) 기관은 다음 각 호의 업무를 수행한다.",
                ),
            ),
        )
        filler = "본문 내용을 설명하는 문장입니다. 세부 사항은 시행령으로 정한다."
    else:
        chapters = (
            (
                "第一章 总则",
                (
                    "第一条 为了加强公共档案管理，制定本法。",
                    "第二条 本法所称档案，是指下列材料。",
                ),
            ),
            (
                "第二章 档案机构",
                ("第三条 设立中央档案管理机构。", "第四条 机构履行下列职责。"),
            ),
        )
        filler = "正文内容说明句子。具体事项由实施条例规定。"
    doc = Document()
    for chapter, articles in chapters:
        _p(doc, chapter)
        for article in articles:
            _p(doc, article)
            _p(doc, filler)
            _p(doc, filler)
    path = tmp_path / f"statute_{lang}.docx"
    doc.save(str(path))

    monkeypatch.setenv("DOCX_SMART_MIN_TOKENS", "10")
    warnings: dict = {}
    blocks = extract_docx_blocks(
        str(path),
        parse_warnings=warnings,
        parse_metadata={},
        smart_heading_runtime=_Runtime(_make_llm({})),
    )
    return blocks, warnings


def test_typed_korean_statute_labels_read_like_chinese(monkeypatch, tmp_path) -> None:
    """제N장 / 제N조 get the decisions 第N章 / 第N条 get.

    With no size, bold or outline evidence the chapter labels are the only
    heading signal; a pass that cannot read them leaves the whole statute
    under one preface block.
    """
    chinese, chinese_warnings = _typed_statute_blocks("zh", tmp_path, monkeypatch)
    korean, korean_warnings = _typed_statute_blocks("ko", tmp_path, monkeypatch)

    assert [b["heading"] for b in chinese] == ["第一章 总则", "第二章 档案机构"]
    assert [b["heading"] for b in korean] == ["제1장 총칙", "제2장 기록물관리기관"]
    assert [b["level"] for b in korean] == [b["level"] for b in chinese]
    assert korean_warnings == chinese_warnings
