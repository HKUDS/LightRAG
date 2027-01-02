"""Heading candidacy, font-size leveling, and numbering alignment.

This module hosts the per-sub-document pipeline steps:

  step 1  candidate gate — outline / font-size tiers / numbering / bold /
          centered-companion channels, strong-body demotion, homophone and
          caption vetoes, CB5 low-confidence tier gating, CB1 density
          re-estimation;
  step 2  pure font-size leveling (size bands → consecutive levels; intra-
          band order: centered-unnumbered < numbered (priority / unit
          sub-order / MultiLevelNum raw level on an independent track) <
          uncentered-unnumbered);
  step 3  top-level backfill (CnChapter/EnChapter/EnNum absorbed as
          MultiLevelNum raw level 1 on ordinal-linkage evidence);
  step 4  same-series numbering level alignment (open-interval series,
          level mode with shallow tie-break, subtree shift).

Anchoring (two-round outline locking), merge/demote and skeleton
correction build on these decisions in later steps.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lightrag.constants import (
    DEFAULT_DOCX_SMART_CB2_BODY_RATIO,
    DEFAULT_DOCX_SMART_CB2_OUTLINE_RATIO,
    DEFAULT_DOCX_SMART_CONFIDENCE_RATIO,
    DEFAULT_DOCX_SMART_DENSITY_BASELINE_MARGIN,
    DEFAULT_DOCX_SMART_DENSITY_MAX,
    DEFAULT_DOCX_SMART_MIN_INTER_HEADING_CHARS,
    DEFAULT_DOCX_SMART_SEQ_BREAK_PARAS,
)
from lightrag.utils import get_content_summary, logger

from . import guardrails
from .features import effective_font_size_pt
from .title_block import _join_heading_texts
from .style_key import (
    CN_CHAPTER,
    CN_CLAUSE,
    CN_NUM,
    CN_PARENT_NUM,
    EN_ALPHA,
    EN_CHAPTER,
    EN_CLAUSE,
    EN_DOUBLE_PAREN,
    EN_NUM,
    EN_SINGLE_PAREN,
    MULTI_LEVEL_NUM,
    ROMAN_NUM,
    FsBase,
    NumberingClassification,
    classify_numbering,
    compute_fs_base,
    reclassify_single_char_romans,
    unit_rank,
)

_CENTER_RUN_MAX = 4  # anti-poetry: runs of >= this many centered lines lose the channel

#: The re-judgment ledger stores a bounded plaintext preview alongside each
#: content hash for human-readable auditing. This is its maximum length.
_AUDIT_SUMMARY_CHARS = 60


def _env_float(env_name: str, default: float) -> float:
    try:
        return float(os.getenv(env_name, "") or default)
    except ValueError:
        return default


def _env_int(env_name: str, default: int) -> int:
    try:
        return int(os.getenv(env_name, "") or default)
    except ValueError:
        return default


_OUTLINE_MULTISENTENCE_SPARED = "outline_multisentence_spared"


def _strong_body_with_outline_context(
    text: str,
    outline_level: int | None,
    strong_body: Callable[[str], str | None],
) -> tuple[str | None, bool]:
    """Apply the narrow physical-outline guard to a strong-body verdict.

    Pinned spaCy models sometimes create sentence boundaries from dependency
    ROOTs alone (``承诺`` | ``书``, ``总`` | ``则``, ``AD_`` fragments). A
    physical outline outweighs that NLP-only signal unless the title prose
    also contains a visible internal sentence terminator. All other
    strong-body reasons retain their original force.

    NOTE: as of the same-terminator gate added to
    :func:`guardrails.strong_body_reason`, the DEFAULT ``strong_body`` never
    returns ``strong_body_multi_sentence`` without a visible internal
    terminator, so this guard's sparing branch is unreachable on the default
    path (the same corroboration now runs at the source, and covers non-outline
    lines too). It is retained as defense-in-depth for INJECTED ``strong_body``
    callbacks (e.g. test stubs) that bypass the source gate.
    """
    reason = strong_body(text)
    spared = (
        outline_level is not None
        and reason == "strong_body_multi_sentence"
        and not guardrails.has_explicit_internal_sentence_boundary(text)
    )
    return (None, True) if spared else (reason, False)


def _note_once(decision: HeadingDecision, rule: str) -> None:
    if rule not in decision.rule_trail:
        decision.note(rule)


def _para_hash(text: str) -> str:
    """Audit hash for one paragraph (same shape as the TOC audit rows)."""
    import hashlib

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------


@dataclass
class HeadingDecision:
    """Mutable per-record heading verdict threaded through the pipeline."""

    record_index: int
    text: str
    is_heading: bool = False
    level: int | None = None
    font_size_pt: float | None = None
    outline_level: int | None = None  # 0-based physical outline
    numbering: NumberingClassification | None = None
    centered: bool = False
    all_bold: bool = False
    anchored: bool = False  # outline-locked bookkeeping (both anchoring rounds)
    #: level derives from PHYSICAL OUTLINE evidence — set only by
    #: anchor_outline_levels round 1
    #: (a member of a numbered series that has ≥1 outlined member, so the whole
    #: series is anchored to the outline mode). Distinct from ``anchored``,
    #: which also covers round-2 size-only propagation. Used as a hard boundary
    #: by the subtree demotion (demote_strong_body_headings) so an
    #: outline-anchored series is not split
    #: (a no-outline member 1) is not demoted while its outlined 2)/3) survive).
    outline_anchored: bool = False
    pre_anchor_level: int | None = None  # level before round-1 anchoring
    is_title_block: bool = False
    composed_heading: str | None = None  # title block: the compound heading
    #: title block: main + sub, double-space joined and length-bounded — the
    #: value that lands as the H1 and the doc_title (see compose_doc_title).
    doc_title_heading: str | None = None
    title_parts: tuple[str, ...] = ()
    member_indices: tuple[int, ...] = ()
    use_raw_text: bool = False
    absorbed: bool = False  # merged into a preceding heading (merge_split_headings)
    rule_trail: list[str] = field(default_factory=list)

    def note(self, rule: str) -> None:
        self.rule_trail.append(rule)

    @property
    def anchor_delta(self) -> int:
        """Round-1 level shift (post - pre); 0 when not anchored."""
        if not self.anchored or self.pre_anchor_level is None or self.level is None:
            return 0
        return self.level - self.pre_anchor_level


# ---------------------------------------------------------------------------
# FS_base statistics over records
# ---------------------------------------------------------------------------


def _record_weight(rec: Any) -> int:
    """Char weight for FS_base statistics.

    Prefers the visible source-text count (source run text only) so
    auto-numbering labels and ``<sup>``/``<equation>``/``<drawing>``/``<table>``
    placeholder markup never skew the body-size mode. Falls back to the stripped assembly text
    when the count was not computed (manually built records / smart-off)."""
    vc = getattr(rec, "visible_char_count", None)
    if vc is not None:
        return vc
    return len((rec.text or "").strip())


def _stat_paragraphs(records: Sequence[Any], indices: Sequence[int]) -> list[int]:
    """Record indices that participate in FS_base statistics:
    paragraphs only — tables/cells, empty paragraphs and TOC lines are out."""
    out = []
    for i in indices:
        rec = records[i]
        if rec.kind != "para" or rec.is_toc_field or rec.is_toc_link:
            continue
        if _record_weight(rec) <= 0:
            continue
        out.append(i)
    return out


def document_fs_base(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    confidence_ratio: float | None = None,
) -> FsBase:
    ratio = (
        confidence_ratio
        if confidence_ratio is not None
        else _env_float(
            "DOCX_SMART_CONFIDENCE_RATIO", DEFAULT_DOCX_SMART_CONFIDENCE_RATIO
        )
    )
    pairs = [
        (records[i].font_size_pt, _record_weight(records[i]))
        for i in _stat_paragraphs(records, indices)
        if records[i].font_size_pt is not None
    ]
    return compute_fs_base(pairs, confidence_ratio=ratio)


def _log_physical_feature_summary(
    records: Sequence[Any], body_indices: Sequence[int], doc_fs: FsBase
) -> None:
    """Emit a one-line document-level summary once physical features are
    extracted: the body FS_base (over body paragraphs, its natural scope),
    the total paragraph count and the per-outline-level histogram (over all
    ``para`` records, the physical view). Outline levels are shown 1-based
    (``L1`` == outline_level 0, i.e. Word "Level 1"); paragraphs without an
    outline fall in the ``none`` bucket."""
    total_paras = 0
    outline_hist: dict[int | None, int] = {}
    for rec in records:
        if rec.kind != "para":
            continue
        total_paras += 1
        lv = rec.outline_level
        outline_hist[lv] = outline_hist.get(lv, 0) + 1

    parts = [
        f"L{lv + 1}: {outline_hist[lv]}"
        for lv in sorted(k for k in outline_hist if k is not None)
    ]
    if None in outline_hist:
        parts.append(f"none: {outline_hist[None]}")
    levels_str = ", ".join(parts) if parts else "(none)"

    fs_str = f"{doc_fs.size_pt}pt" if doc_fs.size_pt is not None else "unknown"
    confidence = "high" if doc_fs.confidence_high else "low"
    logger.info(
        "[smart_heading] physical features: FS_base=%s (confidence=%s), "
        "%d paragraphs {%s}",
        fs_str,
        confidence,
        total_paras,
        levels_str,
    )


def _center_pad_events(
    records: Sequence[Any], body_indices: Sequence[int]
) -> list[dict]:
    """Audit rows for paragraphs whose ``w:jc=center`` a leading space pad
    defeated (``guardrails.is_visually_centered``).

    Emitted from ``run_smart_heading`` — a per-document terminal point — and
    NOT from ``gate_candidates``, whose first pass may be discarded by a CB1
    re-estimation (a counter incremented there would drift or double). The
    property is purely physical, so one scan of the records is equivalent to
    what every gate pass sees.

    This is the only trace such a paragraph leaves: it matches no rule
    afterwards and so takes ``gate_candidates``' silent ``continue`` without
    producing a decision, leaving a later "why did my centered heading vanish"
    with nothing to read. Values are ints/floats/strs in scan order —
    deterministic and replayable.
    """
    return [
        {
            "rule": "center_pad_offset",
            "index": i,
            "pad_em": round(records[i].leading_pad_em, 2),
        }
        for i in body_indices
        if records[i].alignment == "center"
        and not guardrails.is_visually_centered(records[i])
    ]


# ---------------------------------------------------------------------------
# step 1 — candidate gate
# ---------------------------------------------------------------------------

#: styleKeys whose strong-body check runs at recognition time — per-paragraph,
#: with NO series propagation. Reserved for the CHAPTER classes: a chapter is
#: almost always a real heading, so a single long chapter title must not drag
#: its whole series to body via the post-merge CB2 majority rule; demoting only
#: itself is safer. CLAUSE classes (条/款/项, Article/§) are NOT here — they
#: defer to the post-merge sweep like CnParentNum / MultiLevelNum / EnNum, so a
#: run of body-in-disguise clauses is demoted as a whole series and short
#: colon-lead survivors don't leak through as headings.
EARLY_STRONG_BODY_KEYS = frozenset({CN_CHAPTER, EN_CHAPTER})


@dataclass
class GateResult:
    decisions: list[HeadingDecision]  # admitted candidates, document order
    fs_base: FsBase
    density: float  # candidates / non-empty paragraphs
    non_empty: int = 0  # denominator behind ``density`` (non-empty, non-TOC paras)
    cb1_reestimated: bool = False
    cb1_tripped: bool = False  # still too dense after one re-estimation
    #: CB1 spared the sub-document without re-estimation: the raw first-pass
    #: density was over threshold, but a look-ahead of the downstream
    #: strong-body + CB2 series-propagation sweep projected it back under the
    #: bar, so the trip was withheld. Real demotion is left to the
    #: normal post-merge sweep.
    cb1_strong_body_recovered: bool = False
    cb1_new_fs: float | None = None  # re-estimated FS_base (audit)
    #: Second-pass mean body chars between adjacent candidates (observational
    #: only — the CB1 recheck is density-only; None when < 2 candidates).
    cb1_new_inter_chars: float | None = None
    #: Recognition-time strong-body demotions. Kept apart from ``decisions``
    #: (they must not be leveled/anchored) but carry a rule-tagged
    #: ``HeadingDecision`` so every demotion is explicit and audited, never a
    #: silent drop. OUTLINE members bear the I2 weight — they were
    #: baseline headings, so they re-render from ``full_text_raw``
    #: (``use_raw_text``) and the retention check sees the rule trail.
    #: NON-outline members were never baseline headings: they exist purely
    #: so the per-paragraph audit ledger matches the demotion counter, and stay
    #: output-neutral (``use_raw_text`` off → same body rendering as no
    #: decision).
    demoted: list[HeadingDecision] = field(default_factory=list)
    #: Paragraphs whose numbering identity was revoked by ``numbering_veto`` and
    #: which then matched no promotion rule (silently dropped at recognition).
    #: Rule-tagged output-neutral (``is_heading=False``) decisions carrying the
    #: veto reason, kept purely so the audit ledger records WHY a would-be
    #: numbered candidate became body — otherwise the veto leaves no trace.
    #: Always non-outline (outline paragraphs are never numbering-vetoed, P3).
    veto_suppressed: list[HeadingDecision] = field(default_factory=list)
    #: Paragraphs the title-block LLM named a heading (``llm_heading_grants``)
    #: that then matched no promotion rule. The LLM vote is NOT an admission
    #: rule (only its body veto has force), so these are ledger-only,
    #: output-neutral decisions tagged ``llm_grant_rejected`` — the audit
    #: records that an LLM heading vote was overruled by the normal gate.
    #: A paragraph whose numbering was ALSO homophone-vetoed lands here (one
    #: decision carrying both marks), not in ``veto_suppressed``. Grants
    #: stopped earlier by the caption / LLM-body vetoes are deliberately NOT
    #: recorded: those vetoes carry their own semantics.
    grant_rejected: list[HeadingDecision] = field(default_factory=list)
    #: CB1 graduated demotion: the ladder stages actually applied, in
    #: demotion order. Empty unless the ladder ran AND found a converging prefix
    #: (see ``_try_cb1_graduated_demotion``). When non-empty the three
    #: breaker/recovery flags above (``cb1_reestimated`` / ``cb1_tripped`` /
    #: ``cb1_strong_body_recovered``) stay False — the first-pass result is kept
    #: and the normal downstream sweep runs; the ladder's members move into
    #: ``demoted``.
    cb1_graduated_stages: list[str] = field(default_factory=list)
    cb1_graduated_demoted: int = 0  # count of candidates the ladder demoted
    #: Projected density / mean inter-heading body chars at the ladder's
    #: stopping point (measured on the strong-body+CB2 projection — the DECISION
    #: basis). Deliberately NOT written back to ``density``, which keeps its
    #: real-decisions definition (the projection can drop more than the real
    #: result, whose remaining strong-body candidates the downstream sweep
    #: handles).
    cb1_graduated_density: float | None = None
    cb1_graduated_inter_chars: float | None = None
    #: The same-size EnNum series was folded into the MLN family as its implicit
    #: level-1 root and demoted last (see ``_cb1_ennum_is_mln_root``).
    cb1_graduated_ennum_root: bool = False


def _effective_size(rec: Any) -> float | None:
    """Candidate size (shared with title_block via features)."""
    return effective_font_size_pt(rec)


def gate_candidates(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    fs_base: FsBase,
    strong_body: Callable[[str], str | None] | None = None,
    numbering_veto: Callable[[Any, str], str | None] | None = None,
    caption_veto: Callable[[str], str | None] | None = None,
    warnings: dict | None = None,
    force_low_confidence: bool = False,
    cb1_reestimate: bool = False,
    llm_heading_grants: set[int] = frozenset(),
    llm_body_vetoes: set[int] = frozenset(),
) -> GateResult:
    """Candidate gate (step 1) over one sub-document (``indices`` into ``records``).

    ``llm_heading_grants`` are record indices the title-block LLM classified
    as plain headings. The vote carries NO admission force — a granted
    paragraph must still pass the normal promotion rules below (an LLM
    heading vote proved unreliable: running headers / TOC lines got granted).
    The set is kept for auditing only: a grant that then matches no rule is
    recorded in ``GateResult.grant_rejected``.
    ``llm_body_vetoes`` are indices the LLM classified as body — candidate
    identity revoked (only the veto side of the partition has force);
    outline paragraphs never appear here (title_block already reroutes them
    per I2).

    ``cb1_reestimate`` switches to the CB1 second-pass semantics:
    same-size composite paths (series / bold / centered) are all disabled,
    while sizes strictly above the re-estimated FS_base remain auto-admitted;
    outline pass-through is unaffected.

    Zero-visible-char paragraphs (pure ``<drawing>``/``<object>``/
    ``<equation>`` placeholder lines) are never candidates and never lend
    companion evidence (numbering series / weak pair / centered runs).
    Non-outline ones are skipped silently (output-neutral) — EXCEPT a
    granted one, which still lands in ``grant_rejected`` with a
    ``zero_visible_chars`` mark. Outline ones take an explicit rule-tagged
    ``placeholder_demoted`` decision in ``demoted`` (I2); the caller counts
    and logs those at final adoption, since this gate may run twice per
    sub-document under CB1.
    """
    strong_body = strong_body or guardrails.strong_body_reason
    numbering_veto = numbering_veto or guardrails.numbering_homophone_reason
    caption_veto = caption_veto or guardrails.caption_prefix_reason

    high_conf = fs_base.confidence_high and not force_low_confidence
    fs = fs_base.size_pt

    para_indices = [
        i
        for i in indices
        if records[i].kind == "para"
        and not records[i].is_toc_field
        and not records[i].is_toc_link
    ]

    # Pre-classify numbering (with homophone veto) for every paragraph.
    # Zero-visible-char paragraphs (pure <drawing>/<object>/<equation>
    # placeholders) classify as None: an auto-numbered image line must not
    # lend a second series vote to an otherwise-singleton numbered paragraph
    # (base_series / weak_plus_series / lowconf_series).
    numbering: dict[int, NumberingClassification | None] = {}
    veto_notes: dict[int, str] = {}
    for i in para_indices:
        if _record_weight(records[i]) <= 0:
            numbering[i] = None
            continue
        cls = classify_numbering(
            records[i].text, numbering_format=records[i].numbering_format
        )
        if cls is not None:
            veto = numbering_veto(cls, records[i].text)
            if veto is not None:
                veto_notes[i] = veto
                cls = None
        numbering[i] = cls
    # Deferred single-char roman reclassification (needs the whole list).
    reclassified = reclassify_single_char_romans([numbering[i] for i in para_indices])
    for i, cls in zip(para_indices, reclassified):
        numbering[i] = cls

    # Series population per key (含自身): the "成套编号" gate.
    series_count: dict[tuple, int] = {}
    for i in para_indices:
        cls = numbering[i]
        if cls is not None:
            series_count[cls.series_key()] = series_count.get(cls.series_key(), 0) + 1

    def _in_series(i: int) -> bool:
        cls = numbering[i]
        return cls is not None and series_count.get(cls.series_key(), 0) >= 2

    # The EFFECTIVE verdict is cached deliberately: an outline paragraph
    # spared from an NLP-only pseudo split also participates as valid evidence
    # in centered/weak-size companion checks below. That is a narrow behavioral
    # spillover, but it is consistent with treating the physical-outline line
    # as a genuine heading rather than strong-body evidence.
    strong_cache: dict[int, tuple[str | None, bool]] = {}

    def _strong(i: int) -> str | None:
        if i not in strong_cache:
            rec = records[i]
            strong_cache[i] = _strong_body_with_outline_context(
                rec.text, rec.outline_level, strong_body
            )
        return strong_cache[i][0]

    def _outline_multisentence_spared(i: int) -> bool:
        cached = strong_cache.get(i)
        return cached is not None and cached[1]

    def _short(i: int) -> bool:
        # Candidate shortness reuses the strong-body length cap.
        return (
            guardrails.weighted_char_length(records[i].text.strip())
            <= guardrails.heading_max_chars()
        )

    def _title_short(i: int) -> bool:
        from .title_block import TITLE_LINE_MAX_WEIGHTED_CHARS

        return (
            guardrails.weighted_char_length(records[i].text.strip())
            <= TITLE_LINE_MAX_WEIGHTED_CHARS
        )

    # Solo centered channel: under a HIGH-confidence FS_base, a
    # centered short line free of every body signal is heading-shaped on its
    # own — no companion needed (a two-line centered title has none). The
    # shape gate carries the exclusions that make solo admission safe: strong
    # body, genuine numbering, captions (图*/表*), a bare 成文日期 (a centered
    # 落款 date), letter-free decoration lines (page numbers ``- 1 -``,
    # separators ``***``), and — via is_visually_centered — a line whose
    # w:jc=center is defeated by a wide leading space pad (the 落款/署名 an
    # author positions bottom-right by padding a centered paragraph).
    # Known residue (documented, not coded around): a centered issuer/signature
    # line or slogan that is NOT space-padded is shape-identical to a real
    # title — strong-body / LLM-veto / imprint-preceding cover most, and the
    # CB1 density breaker backstops centered-heavy documents.
    # Lines still group into runs (consecutive without an intervening body
    # paragraph): a run of >= _CENTER_RUN_MAX centered lines is a poem /
    # poster cluster and the whole run loses THIS channel — losing the
    # channel is not a veto; outline / numbering / size / bold paths stay
    # open. Under a LOW-confidence FS_base the companion requirement stands
    # (require_companion=True): a same-size centered line from a DIFFERENT
    # run (adjacent centered lines are never companions).
    centered_shape: dict[int, bool] = {}
    for i in para_indices:
        rec = records[i]
        centered_shape[i] = (
            guardrails.is_visually_centered(rec)
            # A zero-visible-char placeholder is not a centered "line": it
            # neither takes the channel nor joins a centered run (a decorative
            # image between title lines must not push the run over the
            # anti-poetry cap). It does not BREAK runs either — the run-build
            # loop below only breaks on weighted paragraphs.
            and _record_weight(rec) > 0
            and i not in llm_body_vetoes  # confirmed body is no companion
            and _title_short(i)
            and _strong(i) is None
            and numbering[i] is None
            and caption_veto(records[i].text) is None
            and not guardrails.is_document_date(records[i].text)
            and not guardrails.is_symbolic_line(records[i].text)
        )
    runs: list[list[int]] = []
    current_run: list[int] = []
    for i in para_indices:
        if centered_shape[i]:
            current_run.append(i)
        elif records[i].kind == "para" and _record_weight(records[i]) > 0:
            if current_run:
                runs.append(current_run)
                current_run = []
    if current_run:
        runs.append(current_run)
    run_of: dict[int, int] = {}
    for ridx, run in enumerate(runs):
        for i in run:
            run_of[i] = ridx

    def _centered_channel(i: int, *, require_companion: bool = False) -> bool:
        if not centered_shape.get(i):
            return False
        my_run = run_of.get(i)
        if my_run is None or len(runs[my_run]) >= _CENTER_RUN_MAX:
            return False  # anti-poetry: a long centered cluster, whole run out
        if not require_companion:
            return True
        my_size = _effective_size(records[i])
        for ridx, run in enumerate(runs):
            if ridx == my_run or len(run) >= _CENTER_RUN_MAX:
                continue
            for j in run:
                if _effective_size(records[j]) == my_size:
                    return True
        return False

    # Weak-signal companions (P2): count of same-size weak-tier paragraphs.
    # A strong-body paragraph will be demoted and so is NOT a companion —
    # only weak-signal paragraphs free of strong-body features count. Excluding it
    # here prevents a lone +0.5 paragraph from falsely pairing with a same-size
    # sentence/long paragraph that is about to be dropped.
    weak_size_count: dict[float, int] = {}
    if fs is not None:
        for i in para_indices:
            size = _effective_size(records[i])
            if (
                size is not None
                and size == fs + 0.5
                and _strong(i) is None
                # A placeholder's synthesized style size is no weak-signal
                # evidence — it cannot be the companion vote.
                and _record_weight(records[i]) > 0
            ):
                weak_size_count[size] = weak_size_count.get(size, 0) + 1

    decisions: list[HeadingDecision] = []
    demoted: list[HeadingDecision] = []
    veto_suppressed: list[HeadingDecision] = []
    grant_rejected: list[HeadingDecision] = []
    admitted: set[int] = set()

    for i in para_indices:
        rec = records[i]
        text = rec.text
        size = _effective_size(rec)
        cls = numbering[i]
        rule: str | None = None

        if _record_weight(rec) <= 0:
            # Zero visible source characters — a pure <drawing>/<object>/
            # <equation> placeholder paragraph. It carries no textual heading
            # evidence: its "font size" is style metadata synthesized by the
            # fallback cascade, not measured off text. Never a
            # heading, including outline members (user ruling) — but an
            # outline member was a baseline heading, so it takes an EXPLICIT
            # I2 demotion (use_raw_text re-renders the tag as body), never a
            # silent skip. Counting/logging happens at the FINAL adoption
            # merge, not here: gate_with_cb1 may run this gate twice.
            if rec.outline_level is not None:
                dem = HeadingDecision(
                    record_index=i,
                    text=text,
                    is_heading=False,
                    outline_level=rec.outline_level,
                    use_raw_text=True,
                )
                dem.note("zero_visible_chars")
                dem.note("placeholder_demoted")
                demoted.append(dem)
            elif i in llm_heading_grants:
                # LLM audit contract: a granted line that gets no rule must
                # land in grant_rejected, not vanish silently.
                supp = HeadingDecision(
                    record_index=i,
                    text=text,
                    is_heading=False,
                    outline_level=None,
                )
                supp.note("zero_visible_chars")
                supp.note("llm_grant_rejected")
                grant_rejected.append(supp)
            # Other non-outline placeholders: silent continue, output-neutral
            # (the caption_veto P3 precedent — body rendering is unchanged).
            continue

        if rec.outline_level is not None:
            # P3 never vetoes an outline paragraph — the one exception is the
            # zero-visible-char demotion above, which is rule-tagged and I2-
            # explicit, not a silent skip. Silently skipping here would strip
            # a baseline heading without a decision/warning and trip the I2
            # machine check. Wrong captions with an outline fall to the
            # strong-body / guardrail path like any outline para.
            rule = "outline"
        elif i in llm_body_vetoes:
            continue  # LLM body vote revokes candidate identity
        elif caption_veto(text) is not None:
            continue  # P3: never a heading
        elif fs is None or size is None:
            rule = None
        elif cb1_reestimate:
            # CB1 second pass: only a size strictly above the re-estimated
            # body size auto-admits; all same-size composite paths are off.
            if size > fs:
                rule = "cb1_size"
        elif high_conf:
            if size >= fs + 1.0:
                rule = "size_strong"
            elif size == fs + 0.5:
                if _in_series(i):
                    rule = "weak_plus_series"
                elif rec.all_bold and _short(i):
                    rule = "weak_plus_bold"
                elif _centered_channel(i):
                    rule = "weak_plus_center"
                elif weak_size_count.get(size, 0) >= 2:
                    rule = "weak_pair"  # P2 companions
            elif size == fs:
                if _in_series(i):
                    rule = "base_series"
                elif rec.all_bold and _short(i):
                    rule = "base_bold"
                elif _centered_channel(i):
                    rule = "base_center"
            # size < fs without outline: never a heading (necessary
            # condition under high confidence)
        else:
            # Low confidence (CB5 / CB1): no size tier stands alone; require
            # size >= fs AND a composite signal.
            if size >= fs:
                if _in_series(i):
                    rule = "lowconf_series"
                elif rec.all_bold and _short(i):
                    rule = "lowconf_bold"
                elif _centered_channel(i, require_companion=True):
                    rule = "lowconf_center"

        if rule is None:
            # Two ledger-only cases, NEVER a silent drop (both output-neutral:
            # use_raw_text stays off → same body rendering as no decision, and
            # both are non-outline — outline paragraphs took rule="outline"):
            # - a numbering veto revoked this paragraph's numbering identity
            #   and it then matched no promotion rule → record WHY;
            # - the title-block LLM named it a heading but the vote carries no
            #   admission force and no normal rule matched → record that the
            #   grant was overruled (``llm_grant_rejected``). A paragraph
            #   hitting BOTH gets ONE decision carrying both marks (a second
            #   decision would be dropped by the caller's setdefault merge)
            #   and lands in ``grant_rejected``.
            if i in veto_notes or i in llm_heading_grants:
                supp = HeadingDecision(
                    record_index=i,
                    text=text,
                    is_heading=False,
                    outline_level=rec.outline_level,
                )
                if i in veto_notes:
                    supp.note(veto_notes[i])
                    supp.note("numbering_veto_suppressed")
                if i in llm_heading_grants:
                    supp.note("llm_grant_rejected")
                    grant_rejected.append(supp)
                else:
                    veto_suppressed.append(supp)
            continue

        # Strong-body demotion at recognition time: unnumbered candidates
        # and chapter-class numbered ones; clause-class and all other numbered
        # styleKeys defer to the post-merge sweep so CB2 series propagation can
        # demote a body-in-disguise run as a whole (see EARLY_STRONG_BODY_KEYS).
        check_now = cls is None or cls.style_key in EARLY_STRONG_BODY_KEYS
        if check_now:
            reason = _strong(i)
            if reason is not None:
                if warnings is not None:
                    warnings["smart_strong_body_demotions"] = (
                        warnings.get("smart_strong_body_demotions", 0) + 1
                    )
                # Every recognition-time strong-body demotion leaves an
                # EXPLICIT, rule-tagged, per-paragraph decision — never a
                # silent drop — so the per-paragraph audit ledger matches the
                # demotion counter above. The demoted decision is kept out of
                # the leveled candidate list. Outline members bear the I2
                # weight: they were baseline headings, so they
                # re-render from full_text_raw (``use_raw_text``), the retention
                # check sees the rule trail, and the demotion is
                # warned. Non-outline candidates were never baseline headings —
                # they stay output-neutral (``use_raw_text`` off → same body
                # rendering as no decision) and emit no I2 warning.
                is_outline = rec.outline_level is not None
                dem = HeadingDecision(
                    record_index=i,
                    text=text,
                    is_heading=False,
                    outline_level=rec.outline_level,
                    numbering=cls,
                    use_raw_text=is_outline,
                )
                dem.note(reason)
                dem.note("strong_body_demoted")
                if i in veto_notes:
                    dem.note(veto_notes[i])
                demoted.append(dem)
                if is_outline:
                    logger.warning(
                        "[smart_heading] I2: outline paragraph demoted to body "
                        "by strong-body feature (%s)",
                        reason,
                    )
                continue

        decision = HeadingDecision(
            record_index=i,
            text=text,
            is_heading=True,
            font_size_pt=size,
            outline_level=rec.outline_level,
            numbering=cls,
            centered=guardrails.is_visually_centered(rec),
            all_bold=rec.all_bold,
        )
        decision.note(rule)
        if i in veto_notes:
            decision.note(veto_notes[i])
        if _outline_multisentence_spared(i):
            decision.note(_OUTLINE_MULTISENTENCE_SPARED)
        decisions.append(decision)
        admitted.add(i)

    non_empty = sum(1 for i in para_indices if _record_weight(records[i]) > 0)
    density = (len(decisions) / non_empty) if non_empty else 0.0
    return GateResult(
        decisions=decisions,
        fs_base=fs_base,
        density=density,
        non_empty=non_empty,
        demoted=demoted,
        veto_suppressed=veto_suppressed,
        grant_rejected=grant_rejected,
    )


def _compute_baseline_density(records: Sequence[Any], indices: Sequence[int]) -> float:
    """Baseline outline density over statistical (non-empty) paragraphs.

    Uses the same ``_record_weight(rec) > 0`` denominator as
    :func:`gate_candidates` so ``baseline_density`` and ``GateResult.density``
    stay on the same scale when a sub-document contains blank or placeholder
    paragraphs.
    """
    stat_non_empty = sum(1 for i in indices if _record_weight(records[i]) > 0)
    if not stat_non_empty:
        return 0.0
    baseline_headings = sum(
        1
        for i in indices
        if records[i].outline_level is not None and _record_weight(records[i]) > 0
    )
    return baseline_headings / stat_non_empty


def _avg_inter_heading_body_chars(
    records: Sequence[Any], indices: Sequence[int], result: GateResult
) -> float | None:
    """Mean visible body chars between adjacent admitted candidates.

    ``None`` when fewer than two candidates (no adjacent pair exists).
    """
    cand = sorted(d.record_index for d in result.decisions)
    if len(cand) < 2:
        return None
    admitted = set(cand)
    body_chars = 0
    for i in indices:
        if cand[0] < i < cand[-1] and i not in admitted:
            rec = records[i]
            if rec.kind == "para":
                # CJK-weighted (1 Chinese = 3 English, 1 Hangul syllable = 2);
                # see guardrails.body_weighted_length.
                body_chars += guardrails.body_weighted_length(rec.text)
    return body_chars / (len(cand) - 1)


# ---------------------------------------------------------------------------
# CB1 graduated demotion
# ---------------------------------------------------------------------------
# When CB1 would otherwise blanket-re-estimate FS_base and wipe EVERY same-size
# numbered heading (the "1 范围 / 5.2 版面 / 7.2.1 份号" GB/T shape), demote
# same-size candidates ONE evidence tier at a time in a fixed order (weakest
# body-prior first), re-checking density + inter-heading spacing after each
# tier, and STOP at the first prefix that brings both back within bounds.
# Deterministic: fixed ladder, no LLM. MultiLevelNum is demoted LAST and
# deepest-raw-level-first, so a numbered outline never loses a whole set at
# once (demoting "5" while keeping "5.2" would orphan the sub-levels).

#: Non-MLN, non-chapter styleKey -> ladder stage tag.
_CB1_STAGE_BY_STYLE: dict[str, str] = {
    EN_SINGLE_PAREN: "en_single_paren",
    EN_DOUBLE_PAREN: "en_double_paren",
    EN_ALPHA: "en_alpha",
    ROMAN_NUM: "roman_num",
    EN_NUM: "en_num",
    CN_PARENT_NUM: "cn_parent_num",
    CN_NUM: "cn_num",
    CN_CLAUSE: "clause",
    EN_CLAUSE: "clause",
}

#: Fixed non-MLN ladder order (weakest body-prior first). ``mln_raw{k}`` stages
#: are appended dynamically (deepest first) after this base; ``en_num`` moves to
#: the very end when it is the MLN family's implicit root (see below).
_CB1_BASE_LADDER: tuple[str, ...] = (
    "en_single_paren",
    "en_double_paren",
    "en_alpha",
    "center",
    "bold",
    "roman_num",
    "en_num",
    "cn_parent_num",
    "cn_num",
    "clause",
)

#: EnNum-as-MLN-root needs >= 2 distinct overlapping ordinals AND >= half the
#: MLN leading components covered. The >=2 floor mirrors ``backfill_top_level``
#: ("exactly one linked pair never waives — too weak"); a lone {1} overlap is
#: near-zero evidence (every document starts at 1).
_CB1_ROOT_MIN_OVERLAP = 2
_CB1_ROOT_OVERLAP_RATIO = 0.5


def _cb1_stage_tag(d: HeadingDecision, fs: float | None) -> str | None:
    """The graduated-demotion ladder stage for a candidate, or ``None`` if it is
    EXEMPT (never demoted by the ladder):

    - a physical-outline heading (I2 — outline is never CB1-demoted);
    - a candidate whose size is strictly above FS_base (real size evidence, and
      exactly what a blanket re-estimation would itself keep);
    - a chapter-class numbered heading (strongest numbering evidence, already
      guarded at recognition time by EARLY_STRONG_BODY_KEYS);
    - anything that maps to no stage (fail-safe: keep it, fall back to blanket).

    Numbering is authoritative over the admitting rule: a numbered candidate is
    binned by its styleKey regardless of whether series / bold / centered
    admitted it (a bold list item is still a list item).
    """
    if d.rule_trail and d.rule_trail[0] == "outline":
        return None
    if d.font_size_pt is not None and fs is not None and d.font_size_pt > fs:
        return None
    cls = d.numbering
    if cls is not None:
        if cls.style_key in (CN_CHAPTER, EN_CHAPTER):
            return None
        if cls.style_key == MULTI_LEVEL_NUM:
            return f"mln_raw{cls.raw_level or 2}"
        return _CB1_STAGE_BY_STYLE.get(cls.style_key)
    rule = d.rule_trail[0] if d.rule_trail else ""
    if rule.endswith("_center"):
        return "center"
    if rule.endswith("_bold"):
        return "bold"
    return None


def _cb1_ennum_is_mln_root(
    survivors: Sequence[HeadingDecision],
    ennum_members: Sequence[HeadingDecision],
) -> bool:
    """True when the same-size EnNum series is the implicit level-1 root of the
    MultiLevelNum family (``1 范围`` parents ``5.2``/``7.2.1``): its ordinals
    cover the MLN leading components. Such a root must be demoted LAST, after
    the whole MLN family — demoting it first orphans every sub-level.
    """
    tops = {
        d.numbering.top_ordinal
        for d in survivors
        if d.numbering is not None
        and d.numbering.style_key == MULTI_LEVEL_NUM
        and d.numbering.top_ordinal is not None
    }
    if not tops:
        return False
    ennums = {
        d.numbering.ordinal
        for d in ennum_members
        if d.numbering is not None and d.numbering.ordinal is not None
    }
    overlap = tops & ennums
    return (
        len(overlap) >= _CB1_ROOT_MIN_OVERLAP
        and len(overlap) / len(tops) >= _CB1_ROOT_OVERLAP_RATIO
    )


def _cb1_ladder(stage_members: dict[str, list], ennum_root: bool) -> list[str]:
    """Order the non-empty stages: fixed base order, then MLN raw levels deepest
    first, with ``en_num`` relocated to the very end when it is the MLN root."""
    ladder = [t for t in _CB1_BASE_LADDER if t in stage_members]
    if ennum_root and "en_num" in ladder:
        ladder.remove("en_num")
    ladder += sorted(
        (t for t in stage_members if t.startswith("mln_raw")),
        key=lambda t: -int(t[len("mln_raw") :]),
    )
    if ennum_root and "en_num" in stage_members:
        ladder.append("en_num")
    return ladder


def _try_cb1_graduated_demotion(
    records: Sequence[Any],
    indices: Sequence[int],
    result: GateResult,
    survivors: list[HeadingDecision],
    *,
    fs_base: FsBase,
    threshold: float,
    min_inter: int,
    warnings: dict | None = None,
) -> bool:
    """CB1 graduated demotion, run after the look-ahead fails and before the
    blanket re-estimation. Demote same-size candidates one evidence tier at a
    time (fixed weakest-first ladder) on the strong-body+CB2 PROJECTION
    (``survivors``), re-checking density + inter-heading spacing after each tier.

    On the first prefix that brings BOTH back within bounds, materialize those
    demotions on the REAL ``result`` (move them from ``decisions`` to
    ``demoted``, output-neutral, tagged for audit) and return True — the caller
    keeps the first-pass result and lets the normal downstream sweep run. Return
    False (leaving ``result`` untouched) when no prefix converges, so the caller
    falls back to blanket re-estimation.
    """
    fs = fs_base.size_pt
    stage_of: dict[int, str] = {}
    stage_members: dict[str, list[HeadingDecision]] = {}
    for d in survivors:
        tag = _cb1_stage_tag(d, fs)
        if tag is None:
            continue
        stage_of[d.record_index] = tag
        stage_members.setdefault(tag, []).append(d)
    if not stage_members:
        return False  # every candidate is exempt — nothing to graduate

    ennum_root = _cb1_ennum_is_mln_root(survivors, stage_members.get("en_num", []))
    ladder = _cb1_ladder(stage_members, ennum_root)

    remaining = {d.record_index: d for d in survivors}
    non_empty = result.non_empty
    applied: list[str] = []
    for tag in ladder:
        for d in stage_members[tag]:
            remaining.pop(d.record_index, None)
        applied.append(tag)
        proj_density = (len(remaining) / non_empty) if non_empty else 0.0
        proj = GateResult(
            decisions=sorted(remaining.values(), key=lambda d: d.record_index),
            fs_base=fs_base,
            density=proj_density,
        )
        proj_inter = _avg_inter_heading_body_chars(records, indices, proj)
        proj_sparse = proj_inter is not None and proj_inter < min_inter
        if proj_density > threshold or proj_sparse:
            continue

        # Converged — materialize the demotions on the real first-pass result.
        # The loop above never mutated ``result``, so a non-converging exit
        # leaves it byte-for-byte intact for the blanket fallback.
        demoted_idx = {d.record_index for tg in applied for d in stage_members[tg]}
        kept: list[HeadingDecision] = []
        for d in result.decisions:
            if d.record_index in demoted_idx:
                # Output-neutral: non-outline (exempt), so use_raw_text stays
                # off → same body rendering as no decision. The rule trail keeps
                # the original admitting rule plus the demotion marks so the
                # per-paragraph audit ledger explains WHY it became body.
                d.is_heading = False
                d.note("cb1_graduated_demoted")
                d.note(f"cb1_stage:{stage_of[d.record_index]}")
                result.demoted.append(d)
            else:
                kept.append(d)
        result.decisions = kept
        result.density = (len(kept) / non_empty) if non_empty else 0.0
        result.cb1_graduated_stages = applied
        result.cb1_graduated_demoted = len(demoted_idx)
        result.cb1_graduated_density = proj_density
        result.cb1_graduated_inter_chars = proj_inter
        result.cb1_graduated_ennum_root = ennum_root
        if warnings is not None:
            warnings["smart_cb1_graduated_demotions"] = warnings.get(
                "smart_cb1_graduated_demotions", 0
            ) + len(demoted_idx)
        logger.info(
            "[smart_heading] CB1 graduated: demoted %d candidate(s) over stages "
            "%s%s, projected density %.0f%%->%.0f%% (threshold %.0f%%), inter %s "
            "— kept first-pass result",
            len(demoted_idx),
            applied,
            " (en_num=mln-root)" if ennum_root else "",
            result.density * 100,  # informational; real ratio after demotion
            proj_density * 100,
            threshold * 100,
            f"{proj_inter:.0f}" if proj_inter is not None else "n/a",
        )
        return True
    return False


def gate_with_cb1(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    fs_base: FsBase,
    baseline_density: float = 0.0,
    warnings: dict | None = None,
    **gate_kwargs: Any,
) -> GateResult:
    """Run the gate; on CB1 overflow (density > threshold, or the average
    body chars between adjacent candidates below
    ``DOCX_SMART_MIN_INTER_HEADING_CHARS`` — trigger side only):

    1. Look-ahead: project the downstream strong-body + CB2 series-propagation
       sweep onto a throwaway copy of the candidates and re-measure density.
       The raw first-pass density counts numbered body-in-disguise (e.g. a run
       of ``CnParentNum`` "(一)…。" clauses) whose strong-body demotion is
       deferred to that post-merge sweep — and the sweep is skipped once the
       breaker trips. If the projected density falls back under threshold, the
       sub-document is not truly over-detected: withhold the trip, keep the
       first-pass decisions (``cb1_strong_body_recovered``), and let the normal
       sweep do the real demotion. Genuine same-size numbered headings (``一、``)
       survive instead of being wiped by the blanket re-estimation below.
    2. Graduated demotion: if the projection still overflows, demote same-size
       candidates one evidence tier at a time (weakest body-prior first;
       MultiLevelNum last and deepest-level-first) until density + spacing fall
       back within bounds, keeping the first-pass result. This recovers the
       upper tiers of a numbered outline whose lower tiers pushed density over
       the bar (the ``1 范围 / 5.2 版面`` GB/T shape) instead of losing them
       all. See ``_try_cb1_graduated_demotion``.
    3. Otherwise re-estimate FS_base once by folding the candidates' dominant
       size into the body and re-gate in ``cb1_reestimate`` mode (composite
       same-size paths off, sizes above the new body size still auto-admit).
       Still over the density threshold → mark the breaker tripped.

    The density threshold is baseline-aware: ``max(floor, baseline_density +
    margin)`` where the floor is ``DOCX_SMART_DENSITY_MAX`` and the margin is
    ``DOCX_SMART_DENSITY_BASELINE_MARGIN``. A richly-outlined sub-document
    admits more candidates by construction, so its baseline outline density
    (plus the margin) raises the ceiling above the flat floor. The SAME
    threshold gates both the first-pass trip and the re-gate recheck.
    """
    density_floor = _env_float("DOCX_SMART_DENSITY_MAX", DEFAULT_DOCX_SMART_DENSITY_MAX)
    baseline_margin = _env_float(
        "DOCX_SMART_DENSITY_BASELINE_MARGIN", DEFAULT_DOCX_SMART_DENSITY_BASELINE_MARGIN
    )
    threshold = max(density_floor, baseline_density + baseline_margin)
    min_inter = _env_int(
        "DOCX_SMART_MIN_INTER_HEADING_CHARS",
        DEFAULT_DOCX_SMART_MIN_INTER_HEADING_CHARS,
    )
    result = gate_candidates(
        records, indices, fs_base=fs_base, warnings=warnings, **gate_kwargs
    )
    inter_chars = _avg_inter_heading_body_chars(records, indices, result)
    sparse_body = inter_chars is not None and inter_chars < min_inter
    if result.density <= threshold and not sparse_body:
        return result

    # CB1 look-ahead: the raw first-pass density is over the bar, but
    # numbered body-in-disguise (e.g. a run of ``CnParentNum`` "(一)…。" clauses)
    # is still counted as candidates here — its strong-body demotion is deferred
    # to the post-merge sweep, which runs LATER and is skipped entirely once the
    # breaker trips. Project that sweep forward on a throwaway copy (strong-body
    # + CB2 series propagation) and re-measure: if the projected density falls
    # back under threshold, the sub-document is not truly over-detected once
    # body-in-disguise is removed. Withhold the trip and let the normal
    # downstream sweep do the real demotion — this keeps genuine same-size
    # numbered headings (``一、``) that the blanket re-estimation would wipe out.
    #
    # The projection runs the FULL strong-body check (so multi-sentence body is
    # caught too), but ``strong_body`` is a per-parse memo (run_smart_heading):
    # every verdict computed here is cached by paragraph text, so the
    # authoritative post-merge sweep reads them back instead of re-invoking
    # spaCy. Net spaCy cost stays one pass per unique paragraph across the gate,
    # this look-ahead, and the downstream sweep.
    scratch = [copy.deepcopy(d) for d in result.decisions]
    assign_levels_by_size(scratch)  # CB2 series-group intervals need d.level
    demote_strong_body_headings(
        scratch, strong_body=gate_kwargs.get("strong_body"), warnings=None
    )
    survivors = [d for d in scratch if d.is_heading]
    proj_density = (len(survivors) / result.non_empty) if result.non_empty else 0.0
    proj = GateResult(decisions=survivors, fs_base=fs_base, density=proj_density)
    proj_inter = _avg_inter_heading_body_chars(records, indices, proj)
    proj_sparse = proj_inter is not None and proj_inter < min_inter
    if proj_density <= threshold and not proj_sparse:
        result.cb1_strong_body_recovered = True
        if warnings is not None:
            warnings["smart_cb1_strong_body_recovered"] = (
                warnings.get("smart_cb1_strong_body_recovered", 0) + 1
            )
        logger.info(
            "[smart_heading] CB1: raw density %.0f%% over threshold %.0f%%, but "
            "strong-body + series propagation projects %.0f%% — not tripping "
            "(deferred to the post-merge demotion sweep)",
            result.density * 100,
            threshold * 100,
            proj_density * 100,
        )
        return result

    # Graduated demotion (step 2): the projection still overflows, but a
    # numbered outline may be over-dense only because its LOWER tiers (list
    # items, deep MLN levels) crowd the upper ones. Peel same-size candidates
    # off one evidence tier at a time until density + spacing recover, keeping
    # the first-pass result and its upper tiers, instead of the blanket
    # re-estimation below which wipes every same-size numbered heading.
    if _try_cb1_graduated_demotion(
        records,
        indices,
        result,
        survivors,
        fs_base=fs_base,
        threshold=threshold,
        min_inter=min_inter,
        warnings=warnings,
    ):
        return result

    # CB1: the dominant "heading" size is body in disguise. Fold it in:
    # the new FS_base is the candidates' char-weighted dominant size when
    # larger than the current one.
    cand_pairs = [
        (d.font_size_pt, _record_weight(records[d.record_index]))
        for d in result.decisions
        if d.font_size_pt is not None
    ]
    cand_mode = compute_fs_base(cand_pairs).size_pt
    new_size = fs_base.size_pt
    if cand_mode is not None and (new_size is None or cand_mode > new_size):
        new_size = cand_mode
    reestimated = FsBase(
        size_pt=new_size,
        dominant_ratio=fs_base.dominant_ratio,
        confidence_high=fs_base.confidence_high,
    )
    if warnings is not None:
        warnings["smart_cb1_reestimated"] = warnings.get("smart_cb1_reestimated", 0) + 1
    logger.warning(
        "[smart_heading] CB1 tripped (density %.0f%% vs threshold %.0f%%%s); "
        "re-estimated FS_base to %s and disabled same-size composite paths",
        result.density * 100,
        threshold * 100,
        (
            f", avg body chars between headings {inter_chars:.0f} < {min_inter}"
            if sparse_body
            else ""
        ),
        new_size,
    )
    second = gate_candidates(
        records,
        indices,
        fs_base=reestimated,
        warnings=warnings,
        cb1_reestimate=True,
        **gate_kwargs,
    )
    second.cb1_reestimated = True
    second.cb1_new_fs = new_size
    # Second-pass inter-heading spacing: observational only (the CB1
    # recheck stays density-only — this does NOT feed the trip decision).
    second.cb1_new_inter_chars = _avg_inter_heading_body_chars(records, indices, second)
    if second.density > threshold:
        second.cb1_tripped = True
        if warnings is not None:
            warnings["smart_cb1_tripped"] = warnings.get("smart_cb1_tripped", 0) + 1
    # Re-gate outcome: the first warning above fires BEFORE this second pass
    # runs, so it can only report the first-pass density. Surface the
    # post-re-estimation density AND inter-heading spacing here — WARNING when
    # it stayed over the bar (this sub-document falls back to outline-only),
    # INFO when it converged.
    log = logger.warning if second.cb1_tripped else logger.info
    inter_str = (
        f"{second.cb1_new_inter_chars:.0f}"
        if second.cb1_new_inter_chars is not None
        else "n/a"
    )
    log(
        "[smart_heading] CB1 re-gate: density %.0f%%->%.0f%% (threshold %.0f%%), "
        "avg body chars between headings %s, %s",
        result.density * 100,
        second.density * 100,
        threshold * 100,
        inter_str,
        (
            "still over -> outline-only fallback for this sub-document"
            if second.cb1_tripped
            else "converged, kept re-estimated pass"
        ),
    )
    return second


# ---------------------------------------------------------------------------
# step 2 — pure font-size leveling
# ---------------------------------------------------------------------------


def assign_levels_by_size(decisions: list[HeadingDecision]) -> None:
    """Assign levels from size bands (step 2), in place.

    Bands are the distinct effective sizes, descending; each band expands
    into consecutive levels: centered-unnumbered first (shallowest), then
    the numbering classes — non-MultiLevelNum keys ordered by (priority,
    unit sub-order) on one track while MultiLevelNum raw levels advance an
    independent track anchored at the numbering base (collisions between
    the two tracks are legal) — and uncentered-unnumbered last (deepest).
    The next band starts one below the previous band's deepest level.
    """
    if not decisions:
        return
    sized = [d for d in decisions if d.font_size_pt is not None]
    unsized = [d for d in decisions if d.font_size_pt is None]
    bands = sorted({d.font_size_pt for d in sized}, reverse=True)

    next_level = 1
    band_levels: dict[float, dict[str, Any]] = {}
    for band in bands:
        members = [d for d in sized if d.font_size_pt == band]
        has_centered_plain = any(d.centered and d.numbering is None for d in members)
        has_uncentered_plain = any(
            (not d.centered) and d.numbering is None for d in members
        )
        numbered = [d for d in members if d.numbering is not None]

        level_map: dict[str, Any] = {}
        cursor = next_level
        if has_centered_plain:
            level_map["centered_plain"] = cursor
            cursor += 1

        # Numbering classes present in this band, ordered by
        # (priority, unit sub-order); MultiLevelNum occupies ONE slot on
        # this track while its raw levels advance independently.
        class_keys: list[tuple] = []
        seen_keys: set[tuple] = set()
        for d in numbered:
            cls = d.numbering
            if cls.style_key == MULTI_LEVEL_NUM:
                key = (MULTI_LEVEL_NUM,)
            else:
                key = (cls.style_key, cls.unit)
            if key not in seen_keys:
                seen_keys.add(key)
                class_keys.append(key)

        def _class_sort(key: tuple):
            from .style_key import STYLE_KEY_PRIORITY

            style = key[0]
            rank = unit_rank(style, key[1]) if len(key) > 1 else None
            return (STYLE_KEY_PRIORITY[style], rank if rank is not None else 99)

        class_keys.sort(key=_class_sort)

        numbering_base = cursor
        class_level: dict[tuple, int] = {}
        for offset, key in enumerate(class_keys):
            class_level[key] = numbering_base + offset
        cursor = numbering_base + len(class_keys) if class_keys else cursor

        mln_raws = sorted(
            {
                d.numbering.raw_level
                for d in numbered
                if d.numbering.style_key == MULTI_LEVEL_NUM
                and d.numbering.raw_level is not None
            }
        )
        mln_base_level = class_level.get((MULTI_LEVEL_NUM,))
        mln_raw_level: dict[int, int] = {}
        if mln_base_level is not None and mln_raws:
            min_raw = mln_raws[0]
            for raw in mln_raws:
                mln_raw_level[raw] = mln_base_level + (raw - min_raw)
            cursor = max(cursor, max(mln_raw_level.values()) + 1)

        if has_uncentered_plain:
            level_map["uncentered_plain"] = cursor
            cursor += 1

        band_levels[band] = {
            "map": level_map,
            "classes": class_level,
            "mln": mln_raw_level,
        }
        next_level = cursor

    for d in sized:
        info = band_levels[d.font_size_pt]
        cls = d.numbering
        if cls is None:
            key = "centered_plain" if d.centered else "uncentered_plain"
            d.level = info["map"][key]
        elif cls.style_key == MULTI_LEVEL_NUM and cls.raw_level in info["mln"]:
            d.level = info["mln"][cls.raw_level]
        elif cls.style_key == MULTI_LEVEL_NUM:
            d.level = info["classes"][(MULTI_LEVEL_NUM,)]
        else:
            d.level = info["classes"][(cls.style_key, cls.unit)]
    # Size-traceless candidates park at the deepest assigned level.
    if unsized:
        deepest = max((d.level or 1) for d in sized) if sized else 1
        for d in unsized:
            d.level = deepest


# ---------------------------------------------------------------------------
# step 3 — top-level backfill
# ---------------------------------------------------------------------------

_BACKFILL_KEYS = (EN_NUM, CN_CHAPTER, EN_CHAPTER)


def backfill_top_level(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Absorb a parent numbering class as MultiLevelNum raw level 1 (step 3),
    in place. Runs per main-title scope (callers pass decisions of
    one scope). No-op without multi-level numbering."""
    mln = [
        d
        for d in decisions
        if d.numbering is not None and d.numbering.style_key == MULTI_LEVEL_NUM
    ]
    if not mln:
        return
    min_raw = min(
        (d.numbering.raw_level for d in mln if d.numbering.raw_level is not None),
        default=None,
    )
    if min_raw is None:
        return
    shallowest = [d for d in mln if d.numbering.raw_level == min_raw]
    # Size threshold: the mode of the shallowest-raw sizes; ties toward the
    # SMALLER size (spec: 以字号众数最小者为准).
    size_weights: dict[float, int] = {}
    for d in shallowest:
        if d.font_size_pt is not None:
            size_weights[d.font_size_pt] = size_weights.get(d.font_size_pt, 0) + 1
    if not size_weights:
        return
    threshold = min(
        (s for s, w in size_weights.items() if w == max(size_weights.values())),
    )
    shallow_level = min(
        (d.level for d in shallowest if d.level is not None), default=None
    )

    # Group ALL parent-class headings; the size threshold is one of two
    # admission channels below (ordinal linkage can waive it — parents typed
    # smaller than their children are a real-world anomaly).
    groups: dict[tuple, list[HeadingDecision]] = {}
    for d in decisions:
        cls = d.numbering
        if cls is not None and cls.style_key in _BACKFILL_KEYS:
            groups.setdefault(cls.series_key(), []).append(d)
    if not groups:
        return

    def _ordinal_linkage(members: list[HeadingDecision]) -> set[int]:
        """The record indices of parents whose scope holds top-value-matching
        MultiLevelNum members; empty set on any counter-example.

        Returns parent RECORD INDICES (identity), not ordinal values: bare
        ordinals collide (a real top ``1/2/3`` and a body list ``1./2./3.``
        share the values), so a value-membership test would misidentify body
        items as linked parents. The per-member backfill gate keys on this
        identity set."""
        ordered = sorted(members, key=lambda d: d.record_index)
        linked: set[int] = set()
        for pos, parent in enumerate(ordered):
            n = parent.numbering.ordinal
            if n is None:
                continue
            scope_start = parent.record_index
            scope_end = (
                ordered[pos + 1].record_index
                if pos + 1 < len(ordered)
                else float("inf")
            )
            tops = {
                d.numbering.top_ordinal
                for d in mln
                if scope_start < d.record_index < scope_end
                and d.numbering.top_ordinal is not None
            }
            if not tops:
                continue
            if tops == {n}:
                linked.add(parent.record_index)
            else:
                return set()  # counter-example: foreign top value in scope
        return linked

    from .style_key import STYLE_KEY_PRIORITY

    # Two admission channels per class: size threshold OR ≥2 ordinal-linkage
    # pairs (waives the size gate). Exactly one linked pair never waives —
    # too weak, surfaced as a warning.
    eligible: list[tuple[tuple, list[HeadingDecision], set[int]]] = []
    for key, members in groups.items():
        sizes = [d.font_size_pt for d in members if d.font_size_pt is not None]
        size_ok = bool(sizes) and max(sizes) >= threshold
        linked = _ordinal_linkage(members)
        if size_ok or len(linked) >= 2:
            eligible.append((key, members, linked))
        elif len(linked) == 1:
            if warnings is not None:
                warnings["smart_backfill_single_linkage"] = (
                    warnings.get("smart_backfill_single_linkage", 0) + 1
                )
            logger.warning(
                "[smart_heading] top-level backfill: only one ordinal "
                "linkage pair for %s — size threshold not waived",
                key,
            )
    if not eligible:
        return

    # EnNum's unconditional linkage boost (element A below) must not let it
    # usurp a genuine chapter top when a CnChapter/EnChapter is also present:
    # a real chapter class is the document's level-1, so EnNum stays a child of
    # the MLN family. Suppressing the boost drops EnNum to the generic-linkage
    # tier (element B) and the priority tie-break (element C, CnChapter=1 <
    # EnNum=7). A DISTRACTOR chapter with no linkage still loses — EnNum with
    # linkage beats it on element B, preserving the intended parent preference.
    chapter_present = any(k[0] in (CN_CHAPTER, EN_CHAPTER) for k, _m, _l in eligible)

    def _preference(item):
        key, members, linked = item
        max_size = max((d.font_size_pt or 0.0) for d in members)
        return (
            0 if (len(linked) >= 2 and key[0] == EN_NUM and not chapter_present) else 1,
            0 if len(linked) >= 2 else 1,
            STYLE_KEY_PRIORITY[key[0]],
            -max_size,
        )

    eligible.sort(key=_preference)
    _key, members, linked_records = eligible[0]

    from dataclasses import replace as _replace

    def _is_top_level_member(d: HeadingDecision) -> bool:
        """Only the class's genuine TOP-level parents are absorbed as MLN raw
        level 1 — a nested body list sharing the bare numbering key is not.
        Three channels: a linkage-confirmed parent (its scope holds matching
        MLN children — by record identity, not colliding ordinal value); a
        shallowest physical outline (``== 0``, not any level — a deep
        outline-2/3 heading is not a top-level parent); or, as the heuristic
        fallback that mirrors the class-level size gate, a size at/above the
        threshold. A member failing all three (a smaller-font, non-outlined,
        unlinked body list item) keeps its original class/level."""
        return (
            d.record_index in linked_records
            or d.outline_level == 0
            or (d.font_size_pt is not None and d.font_size_pt >= threshold)
        )

    for d in members:
        if not _is_top_level_member(d):
            continue
        d.numbering = _replace(
            d.numbering,
            style_key=MULTI_LEVEL_NUM,
            raw_level=1,
            top_ordinal=d.numbering.ordinal,
        )
        d.note("backfill_top_level")
        if shallow_level is not None and d.level is not None:
            if d.level >= shallow_level:
                new_level = max(1, shallow_level - 1)
                if shallow_level - 1 < 1 and warnings is not None:
                    warnings["smart_backfill_cannot_raise"] = (
                        warnings.get("smart_backfill_cannot_raise", 0) + 1
                    )
                if new_level != d.level:
                    d.level = new_level


# ---------------------------------------------------------------------------
# step 4 — same-series level alignment
# ---------------------------------------------------------------------------


def _collect_series_group(
    decisions: list[HeadingDecision], start_pos: int
) -> list[int]:
    """Open-interval members of the series starting at ``start_pos``.

    Walk forward from the series head: same-key headings join; any heading
    STRICTLY shallower than every current member closes the interval
    (level returned to an ancestor scope); title blocks (level 0) are hard
    boundaries. Deeper/equal headings of other kinds are allowed inside.
    """
    head = decisions[start_pos]
    key = head.numbering.series_key()
    group = [start_pos]
    min_level = head.level if head.level is not None else 1
    # DOCX_SMART_SEQ_BREAK_PARAS: a long run of body paragraphs
    # between same-key members closes the open sequence. Record-index gaps
    # are the proxy for "consecutive body paragraphs" (records between two
    # heading decisions are body/tables). 0 (the default) disables the rule.
    try:
        seq_break = int(
            os.getenv("DOCX_SMART_SEQ_BREAK_PARAS", "")
            or DEFAULT_DOCX_SMART_SEQ_BREAK_PARAS
        )
    except ValueError:
        seq_break = DEFAULT_DOCX_SMART_SEQ_BREAK_PARAS
    last_member_record = head.record_index
    for pos in range(start_pos + 1, len(decisions)):
        d = decisions[pos]
        if not d.is_heading:
            continue  # demoted/absorbed members are transparent
        if d.is_title_block or d.level == 0:
            break
        if d.numbering is not None and d.numbering.series_key() == key:
            if seq_break > 0 and d.record_index - last_member_record - 1 > seq_break:
                break  # the intervening body run closed this sequence
            group.append(pos)
            last_member_record = d.record_index
            if d.level is not None:
                min_level = min(min_level, d.level)
            continue
        if d.level is not None and d.level < min_level:
            break
    return group


def _shift_subtree(
    decisions: list[HeadingDecision], pos: int, old_level: int, delta: int
) -> None:
    """Shift the heading at ``pos`` by ``delta`` and its subtree with it."""
    decisions[pos].level = decisions[pos].level + delta
    for k in range(pos + 1, len(decisions)):
        d = decisions[k]
        if d.level is None or d.level <= old_level or d.is_title_block:
            break
        d.level += delta


def align_numbering_series(
    decisions: list[HeadingDecision], *, skip_anchored: bool = False
) -> None:
    """Step 4: align every same-series numbering group to its level
    mode (ties toward the SHALLOWER level), shifting subtrees along, in
    place. Scanning is head-to-tail; each group aligns once.

    ``skip_anchored=True`` keeps outline-locked members fixed (used by the
    smoothing pass: unanchored members align to the anchored mode).
    """
    aligned: set[int] = set()
    pos = 0
    while pos < len(decisions):
        d = decisions[pos]
        if (
            d.numbering is None
            or pos in aligned
            or d.level is None
            or d.is_title_block
            or not d.is_heading
        ):
            pos += 1
            continue
        group = _collect_series_group(decisions, pos)
        aligned.update(group)
        anchored_levels = [decisions[g].level for g in group if decisions[g].anchored]
        pool = (
            anchored_levels
            if (skip_anchored and anchored_levels)
            else [decisions[g].level for g in group]
        )
        weights: dict[int, int] = {}
        for lv in pool:
            weights[lv] = weights.get(lv, 0) + 1
        top = max(weights.values())
        mode = min(lv for lv, w in weights.items() if w == top)
        # Align members (deepest first so subtree walks see pre-shift levels
        # of later members consistently; document order within same depth).
        for g in group:
            member = decisions[g]
            if member.level == mode:
                continue
            if skip_anchored and member.anchored:
                continue
            old = member.level
            _shift_subtree(decisions, g, old, mode - old)
            member.note("series_align")
        pos += 1


# ---------------------------------------------------------------------------
# two-round physical-outline anchoring
# ---------------------------------------------------------------------------


def _all_series_groups(decisions: list[HeadingDecision]) -> list[list[int]]:
    """All same-series open-interval groups, in first-member order."""
    seen: set[int] = set()
    groups: list[list[int]] = []
    for pos, d in enumerate(decisions):
        if d.numbering is None or pos in seen or d.is_title_block or not d.is_heading:
            continue
        group = _collect_series_group(decisions, pos)
        seen.update(group)
        groups.append(group)
    return groups


def anchor_outline_levels(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> bool:
    """Re-anchor size-derived levels onto the physical outline.

    Round 1 — non-numbered outlined headings snap to ``outlineLvl + 1``;
    a numbered series with ≥1 outlined member snaps the WHOLE series to the
    mode of its members' outline levels (ties toward the shallower level;
    CB3 warns when fewer than half the members carry an outline but still
    propagates). Anchored headings record their pre-anchor level.

    Round 2 — every maximal run of unanchored headings between anchors is
    adjusted: the leading anchor's shift is followed by its immediate
    subtree (stopping at the first heading not deeper than the anchor's
    new level); when the trailing anchor moved SHALLOWER (R2 < R1), the
    remaining sub-window shifts with it — as a whole when it still holds
    levels ≥ R1, else just enough (max(0, L0 - R2 + 1)) to close the gap.
    A trailing anchor that moved deeper adjusts nothing. Levels floor at 1
    (a floored shift records a compression warning). Every heading ends
    the pass outline-locked.

    Returns False (and changes nothing) when no heading carries an outline.
    """
    if not any(d.outline_level is not None and not d.is_title_block for d in decisions):
        return False

    # --- round 1 -----------------------------------------------------------
    for d in decisions:
        if d.is_title_block or d.numbering is not None:
            continue
        if d.outline_level is not None:
            d.pre_anchor_level = d.level
            d.level = d.outline_level + 1
            d.anchored = True
            d.note("anchor_outline_direct")

    for group in _all_series_groups(decisions):
        members = [decisions[p] for p in group]
        outlined = [m for m in members if m.outline_level is not None]
        if not outlined:
            continue
        weights: dict[int, int] = {}
        for m in outlined:
            lv = m.outline_level + 1
            weights[lv] = weights.get(lv, 0) + 1
        top = max(weights.values())
        mode = min(lv for lv, w in weights.items() if w == top)
        if len(outlined) * 2 < len(members):
            if warnings is not None:
                warnings["smart_cb3_low_outline_ratio"] = (
                    warnings.get("smart_cb3_low_outline_ratio", 0) + 1
                )
            logger.warning(
                "[smart_heading] CB3: only %d/%d members of a numbering "
                "series carry a physical outline; propagating level %d anyway",
                len(outlined),
                len(members),
                mode,
            )
        for m in members:
            m.pre_anchor_level = m.level
            m.level = mode
            m.anchored = True
            # whole series' level derives from physical outline evidence — a
            # no-outline member (1) must not be split off by the subtree
            # demotion while its outlined siblings (2)/3) survive.
            m.outline_anchored = True
            m.note("anchor_outline_series")

    # --- round 2 -----------------------------------------------------------
    def _floor_shift(d: HeadingDecision, delta: int) -> None:
        new_level = d.level + delta
        if new_level < 1:
            new_level = 1
            if warnings is not None:
                warnings["smart_anchor_floor_compressions"] = (
                    warnings.get("smart_anchor_floor_compressions", 0) + 1
                )
        d.level = new_level

    seq = [d for d in decisions if not d.is_title_block and d.level is not None]
    pos = 0
    n = len(seq)
    while pos < n:
        if seq[pos].anchored:
            pos += 1
            continue
        window_start = pos
        window_end = pos
        while window_end < n and not seq[window_end].anchored:
            window_end += 1
        window = seq[window_start:window_end]
        front = seq[window_start - 1] if window_start > 0 else None
        back = seq[window_end] if window_end < n else None

        cut = 0  # boundary between follow-zone and the trailing sub-window
        if front is not None and front.anchor_delta != 0:
            delta = front.anchor_delta
            # round 2: the follow stops at a heading whose level is
            # equal to or shallower than the front anchor's PRE-adjust level,
            # matching the back-anchor branch's use of the pre-adjust level.
            stop_level = (
                front.pre_anchor_level
                if front.pre_anchor_level is not None
                else front.level
            )
            for k, d in enumerate(window):
                if d.level <= stop_level:
                    break
                _floor_shift(d, delta)
                d.note("anchor_follow_front")
                cut = k + 1

        if cut and warnings is not None:  # window shift events
            warnings["smart_anchor_window_shifts"] = (
                warnings.get("smart_anchor_window_shifts", 0) + 1
            )

        sub = window[cut:]
        if back is not None and sub:
            r1 = (
                back.pre_anchor_level
                if back.pre_anchor_level is not None
                else back.level
            )
            r2 = back.level
            if r2 < r1:  # trailing anchor moved shallower
                if any(d.level >= r1 for d in sub):
                    delta = r2 - r1
                else:
                    deepest = max(d.level for d in sub)
                    delta = -max(0, deepest - r2 + 1)
                if delta:
                    for d in sub:
                        _floor_shift(d, delta)
                        d.note("anchor_follow_back")
                    if warnings is not None:
                        warnings["smart_anchor_window_shifts"] = (
                            warnings.get("smart_anchor_window_shifts", 0) + 1
                        )

        for d in window:
            d.anchored = True
        pos = window_end
    return True


# ---------------------------------------------------------------------------
# heading merge and strong-body demotion sweep
# ---------------------------------------------------------------------------

_MERGE_MAX_LINES = 4

#: How much heavier than the merge owner its members must COLLECTIVELY be for
#: the owner's own physical outline to arm the joined-text gate. Both sides of
#: the comparison are fixed points — the owner's ORIGINAL weight and the running
#: total of everything absorbed — never the accumulated join: comparing each
#: member against a window that already swallowed the previous ones makes the
#: criterion path-dependent and monotonically harder to meet, so members that
#: individually stay under the ratio can still swamp the owner together (14 +
#: 20 + 60 + 100 clears a 180 cap while every successive 2x check passes).
#: Calibrated against the two measured shapes (weighted en-equivalent chars,
#: cap 180):
#:   - 【政策内容】 (14) absorbing a 312-char citation — ratio 22: the join reads
#:     as body entirely because of the NEIGHBOUR, and committing it costs a real
#:     baseline heading its identity;
#:   - _Medical Graph RAG.docx's author line (96) absorbing its affiliation line
#:     (103) — ratio 1.07: two comparably meaty lines that only cross the body
#:     threshold TOGETHER, exactly the merge-then-demote-together case the gate
#:     must not break (that .docx marks the author list as outlineLvl=1, so the
#:     outline evidence itself is dirty and cannot be trusted on its own).
#: 2.0 sits in the wide gap between them. Raising it toward 22 or lowering it
#: toward 1.07 narrows one of those margins — do not tune without re-running the
#: corpus A/B.
_MERGE_OUTLINE_OWNER_OUTWEIGH_RATIO = 2.0


def _members_outweigh_owner(owner_weight: int, absorbed_weight: int) -> bool:
    """Have the absorbed members collectively swamped the merge owner?

    ``owner_weight`` is the owner's ORIGINAL weighted length and
    ``absorbed_weight`` the running total of every member taken so far,
    including the one under consideration. True means whatever makes the joined
    text read as body comes from the MEMBERS, not from the owner — so a merge
    that the sweep would then demote trades a real heading for a body paragraph.

    Monotonic in ``absorbed_weight``, hence sticky by construction: once the
    members outweigh the owner they cannot un-outweigh it later in the window.
    """
    if owner_weight <= 0:
        return False
    return absorbed_weight >= _MERGE_OUTLINE_OWNER_OUTWEIGH_RATIO * owner_weight


def merge_split_headings(
    decisions: list[HeadingDecision],
    records: Sequence[Any],
    *,
    strong_body: Callable[[str], str | None] | None = None,
    warnings: dict | None = None,
) -> list[HeadingDecision]:
    """Re-join headings the author split for line-spacing looks.

    Adjacent same-level headings with the same font size (bold ignored)
    merge — "adjacent" tolerates ONE empty paragraph between them; a
    numbered heading may only START a merge (never be absorbed); the merged
    text (soft-break lines + paragraph splits) is capped at 4 lines.
    Returns the compacted decision list (absorbed members removed).

    Two strong-body gates keep a merge from destroying a real heading. They
    exist because this pass sits BETWEEN candidate admission and
    :func:`demote_strong_body_headings`, and admission DEFERS the strong-body
    check for clause-class numbered candidates (see ``EARLY_STRONG_BODY_KEYS``)
    — so a candidate whose body verdict is still pending can reach this pass:

    - a ``cur`` that already reads as body may not absorb anything: re-joining
      "a heading the author split for looks" is meaningless for a line that is
      a full sentence, and absorbing a neighbour would hide that neighbour's
      text inside a paragraph the sweep is about to demote;
    - once the window holds (or is about to take) a member carrying a physical
      outline level, every further join is rejected when the JOINED text reads
      as body. The flag is STICKY on purpose: the window grows up to
      ``_MERGE_MAX_LINES`` members, so an outline member absorbed early must
      keep protecting the window when a later, outline-free member is what
      finally pushes the join over the body threshold. Committing such a merge
      would let the sweep undo it and strand the outline member without a
      decision — an invariant-I2 violation that costs the WHOLE document its
      smart output (see :func:`_register_merge_members`);
    - the same gate arms when the OWNER is the one carrying the outline and the
      members COLLECTIVELY outweigh it (:func:`_members_outweigh_owner`, fed the
      owner's original weight and the running member total — never the
      accumulated join, which would let members that each stay under the ratio
      swamp the owner together). This mirror image
      fails differently and more quietly: the owner is what the sweep demotes,
      and ``strong_body_demoted`` IS whitelisted by
      :func:`guardrails.verify_baseline_heading_retention`, so I2 does NOT trip
      and no fallback rescues the document — a real baseline heading just
      becomes body. Owner outline alone is NOT enough to arm it: a .docx that
      marks a 96-char author list as ``outlineLvl=1`` is dirty evidence, and the
      merge-then-demote-together outcome is right there. The weight ratio is
      what separates the two.

    The joined-text gate is verdict-identical to the sweep's own test: same
    predicate, same ``(text, outline_level)`` arguments, and nothing mutates
    either between the two calls. It is scoped to outline-carrying windows
    deliberately — an unconditional version would break the useful case where
    two body-ish lines are only long enough to be demoted TOGETHER (each would
    then survive alone as a spurious heading).
    """
    strong_body = strong_body or guardrails.strong_body_reason
    out: list[HeadingDecision] = []
    pos = 0
    while pos < len(decisions):
        cur = decisions[pos]
        if not cur.is_heading or cur.is_title_block:
            out.append(cur)
            pos += 1
            continue
        owner_reason, _owner_spared = _strong_body_with_outline_context(
            cur.text, cur.outline_level, strong_body
        )
        if owner_reason is not None:
            out.append(cur)  # a body line absorbs nothing
            pos += 1
            continue
        lines = cur.text.count("\n") + 1
        merged_members = [cur.record_index]
        absorbed_outline = False  # sticky: a baseline heading is in the window
        owner_weight = guardrails.weighted_char_length(cur.text.strip())
        absorbed_weight = 0  # running total of the members taken so far
        k = pos + 1
        while k < len(decisions):
            nxt = decisions[k]
            if not nxt.is_heading or nxt.is_title_block:
                break
            if nxt.numbering is not None:
                break  # a numbered heading only ever starts a merge
            if nxt.level != cur.level or nxt.font_size_pt != cur.font_size_pt:
                break
            # A bibliography control's edge is a hard boundary: its blocks are
            # marked for drop_references, so a merge across it would carry
            # outside text into (or out of) the droppable block.
            if (
                records[nxt.record_index].in_references
                != records[cur.record_index].in_references
            ):
                break
            # Adjacency: between the two records only empty paragraphs, at
            # most one.
            between = records[merged_members[-1] + 1 : nxt.record_index]
            if len(between) > 1 or any(r.kind != "empty_para" for r in between):
                break
            nxt_lines = nxt.text.count("\n") + 1
            if lines + nxt_lines > _MERGE_MAX_LINES:
                break
            joined = _join_heading_texts(cur.text, nxt.text)
            absorbed_weight += guardrails.weighted_char_length(nxt.text.strip())
            # Outer guard: a window with no outline at stake never pays for this
            # extra NLP judgment.
            if (
                absorbed_outline
                or nxt.outline_level is not None
                or (
                    cur.outline_level is not None
                    and _members_outweigh_owner(owner_weight, absorbed_weight)
                )
            ):
                joined_reason, _joined_spared = _strong_body_with_outline_context(
                    joined, cur.outline_level, strong_body
                )
                if joined_reason is not None:
                    break
            cur.text = joined
            if nxt.outline_level is not None:
                absorbed_outline = True
            lines += nxt_lines
            merged_members.append(nxt.record_index)
            cur.note("heading_merge")
            if warnings is not None:
                warnings["smart_heading_merges"] = (
                    warnings.get("smart_heading_merges", 0) + 1
                )
            k += 1
        if len(merged_members) > 1:
            cur.member_indices = tuple(merged_members)
        out.append(cur)
        pos = k if k > pos + 1 else pos + 1
    return out


def _register_merge_members(
    decisions: dict[int, HeadingDecision],
    d: HeadingDecision,
    records: Sequence[Any],
    warnings: dict,
) -> None:
    """Register the absorbed members of a merged heading — three cases.

    - the merged heading SURVIVED → an ``absorbed`` sentinel per member, so the
      assembler skips its standalone row (its text is already inside the
      heading);
    - the merge was UNDONE by a later stage (the post-merge strong-body sweep or
      clamping) and the member carries NO physical outline → the joined text is
      never rendered, so the member emits its own paragraph text. Record that
      with an AUDIT-ONLY ``merge_unwound`` decision: ``absorbed`` and
      ``use_raw_text`` both stay off, which is the same assembler path an
      absent decision takes, so the output is byte-identical — the row only
      replaces an anonymous gap with a traceable one. Invariant I2 never
      inspects a non-outline record, so retention semantics are untouched;
    - the merge was UNDONE and the member IS a baseline (outlineLvl) heading →
      write NOTHING, deliberately. The member must not be silently
      re-classified as body: leaving the gap is what makes I2 trip and hand the
      document to the baseline assembler, which still emits that paragraph AS a
      heading. Whitelisting a demotion rule here would suppress the fallback
      and genuinely lose the heading boundary.

    The strong-body gates in :func:`merge_split_headings` close the direct
    sweep route into the third case. What remains is the sweep's
    ``subtree_demoted`` cascade (a NUMBERED merge owner inside a demoted
    parent's subtree) and :func:`clamp_deep_levels` (level > 9); both are
    warned about so the event is diagnosable instead of mysterious.

    Separately, an undone merge whose OWNER carries a physical outline is
    counted as ``smart_merge_outline_owner_demoted``. That case does not violate
    I2 — the owner holds a whitelisted ``strong_body_demoted`` /
    ``clamp_gt9_demoted`` tag, so nothing trips and no fallback runs — which is
    exactly why it needs its own counter: the heading is gone and the only other
    trace is an aggregate ``smart_strong_body_demotions`` that cannot be
    attributed to a merge. The weight-ratio gate in
    :func:`merge_split_headings` closes the direct route here too; the residual
    routes are the same cascade and clamp.

    A member's own decision is NOT restored as a heading: its level is the
    product of the whole per-sub-document pipeline (series alignment,
    anchoring, gap closing, nesting, clamping — all cross-paragraph set
    operations), so re-inserting one after the fact cannot be shown coherent.
    Likewise the surviving owner keeps the JOINED text in ``d.text`` after an
    undone merge; that value only feeds the audit summary (output reads
    ``rec.text``), and restoring it would mean teaching the merge about
    downstream demotion.
    """
    if not d.is_heading and records[d.record_index].outline_level is not None:
        warnings["smart_merge_outline_owner_demoted"] = (
            warnings.get("smart_merge_outline_owner_demoted", 0) + 1
        )
        logger.warning(
            "[smart_heading] outline paragraph %d lost its heading identity as "
            "the owner of an undone heading merge; I2 does not cover this case "
            "(the demotion rule is whitelisted), so nothing else reports it",
            d.record_index,
        )
    for m in d.member_indices[1:]:
        if d.is_heading:
            member = HeadingDecision(record_index=m, text="", absorbed=True)
            member.note("merged_absorbed")
            decisions[m] = member
            continue
        if records[m].outline_level is not None:
            warnings["smart_merge_outline_stranded"] = (
                warnings.get("smart_merge_outline_stranded", 0) + 1
            )
            logger.warning(
                "[smart_heading] I2: outline paragraph %d stranded by an undone "
                "heading merge — deferring to the baseline fallback",
                m,
            )
            continue  # no decision on purpose: the I2 fallback keeps the heading
        member = HeadingDecision(record_index=m, text=records[m].text)
        member.note("merge_unwound")
        warnings["smart_merge_unwound"] = warnings.get("smart_merge_unwound", 0) + 1
        decisions[m] = member


def demote_strong_body_headings(
    decisions: list[HeadingDecision],
    *,
    strong_body: Callable[[str], str | None] | None = None,
    warnings: dict | None = None,
) -> None:
    """Post-merge sweep: every remaining heading is re-checked for
    strong-body features; hits demote to body. A numbered hit propagates the
    demotion to its whole same-series group unless CB2 trips (fewer than 20%
    of the group hit, or ≥50% of the group carries a physical outline) — a
    tripped breaker demotes only the hits themselves, with a warning.

    Finally each demoted heading takes its NUMBERED subtree (the deeper
    numbered headings it parents) down with it — an orphaned deeper numbered
    child would otherwise re-anchor to the wrong parent and swallow the
    following content. An unnumbered deeper heading is NOT cascaded (its depth
    is only a size/style heuristic — it is left to close_unnumbered_level_gaps);
    a heading with physical-outline evidence (its own outlineLvl, or a
    same-series member anchored to the outline in anchor_outline_levels round 1)
    is a hard
    boundary that is never demoted by ancestor propagation nor split off from
    its series (it keeps only whatever its own strong-body / CB2 evidence
    already gave it). The scan stops at either kind of boundary.

    One numbered child is kept instead: a bold child of another series under a
    non-bold parent (:func:`_is_independent_series_child`) whose series has a
    surviving heading before the demoted one, with the headings it parents. Each level its demoted ancestors leave empty is closed
    (:func:`_close_vacated_levels`), so the kept child moves up into it."""
    strong_body = strong_body or guardrails.strong_body_reason
    body_ratio = _env_float(
        "DOCX_SMART_CB2_BODY_RATIO", DEFAULT_DOCX_SMART_CB2_BODY_RATIO
    )
    outline_ratio = _env_float(
        "DOCX_SMART_CB2_OUTLINE_RATIO", DEFAULT_DOCX_SMART_CB2_OUTLINE_RATIO
    )

    hits: set[int] = set()
    for pos, d in enumerate(decisions):
        if not d.is_heading or d.is_title_block:
            continue
        reason, spared = _strong_body_with_outline_context(
            d.text, d.outline_level, strong_body
        )
        if spared:
            _note_once(d, _OUTLINE_MULTISENTENCE_SPARED)
        if reason is not None:
            hits.add(pos)
            d.note(reason)

    demote: set[int] = set(hits)
    handled_groups: set[int] = set()
    for pos in sorted(hits):
        d = decisions[pos]
        if d.numbering is None:
            continue
        group = _collect_series_group_containing(decisions, pos)
        gid = min(group)
        if gid in handled_groups:
            continue
        handled_groups.add(gid)
        group_hits = [g for g in group if g in hits]
        hit_share = len(group_hits) / len(group)
        outlined_share = sum(
            1 for g in group if decisions[g].outline_level is not None
        ) / len(group)
        if hit_share < body_ratio or outlined_share >= outline_ratio:
            if warnings is not None:
                warnings["smart_cb2_propagation_stopped"] = (
                    warnings.get("smart_cb2_propagation_stopped", 0) + 1
                )
            logger.warning(
                "[smart_heading] CB2: demotion NOT propagated to a numbering "
                "series (hit share %.0f%%, outlined share %.0f%%)",
                hit_share * 100,
                outlined_share * 100,
            )
            continue
        demote.update(group)
        if warnings is not None:  # successful propagation events
            warnings["smart_cb2_propagations"] = (
                warnings.get("smart_cb2_propagations", 0) + 1
            )

    # an ancestor demotion takes its NUMBERED subtree down with it — an
    # orphaned deeper NUMBERED child would re-anchor to the wrong parent and
    # swallow the following content (for example, if 一、 is demoted while
    # （一）/（二） remain as orphan L2 headings). Scan forward from each
    # already-demoted heading (CB2
    # snapshot; newly folded-in descendants need not be roots — their span is
    # already covered by the ancestor). Boundaries that stop the scan:
    #   - a title block / level-0 member (sub-document boundary);
    #   - a sibling or shallower heading (level <= parent);
    #   - a member with physical-outline evidence — its own outlineLvl OR a
    #     same-series member anchored to the outline in anchor_outline_levels round 1
    #     (outline_anchored, so a no-outline 1) is not split off while its
    #     outlined 2)/3) survive) — kept, never demoted by ancestor propagation
    #     (keeps only its own evidence, never discard());
    #   - an UNNUMBERED heading: its deeper level is only a size/style heuristic
    #     (assign_levels_by_size sinks unnumbered non-centered below same-size
    #     numbered), NOT a reliable subtree link: when EnNum claims are
    #     demoted, independent "技术领域"/"背景技术" sections must survive and rise to L2 via
    #     close_unnumbered_level_gaps, not cascade with the claims).
    #   - a bold child whose demoted ancestors are all non-bold clause
    #     paragraphs (_is_independent_series_child) and that continues a
    #     series whose last surviving heading precedes the scan root
    #     (_continues_surviving_series; a list opened or restarted under the
    #     clause is the clause's own): kept, together with the deeper
    #     headings it parents except those of a demoted ancestor's numbering
    #     class (第二款 under a kept 二、 under a demoted 第三条); the levels its
    #     demoted ancestors leave empty are closed afterwards
    #     (_close_vacated_levels). Under a demoted heading of any other
    #     class every numbered child cascades.
    # kept child position -> levels of the demoted headings above it
    spared: dict[int, set[int]] = {}
    # Series key -> the last surviving heading of that series before the
    # current scan root. A heading there can only be cascaded by an earlier
    # root, so its status is final once the roots have passed it.
    last_surviving: dict[tuple, _SeriesTail] = {}
    seen_upto = 0
    for pos in sorted(demote):
        # Up to and including the root: a heading at a scope's depth or
        # shallower closes it. A demoted one does so only as a peer of the
        # opener (same numbering class, like a demoted 三、 after 二、): the
        # level of a demoted heading of another class is an artifact of its
        # class ranking (a 第N条 body paragraph above 二、管理), not structure.
        for q in range(seen_upto, pos + 1):
            d = decisions[q]
            if not d.is_heading or d.level is None:
                continue
            demoted = q in demote
            for tail in last_surviving.values():
                if (
                    tail.opener is not None
                    and d.level <= tail.opener.level
                    and (not demoted or _same_numbering_class(d, tail.opener))
                ):
                    tail.opener = None
            if demoted:
                _mark_series_broken(d, last_surviving)
                continue
            for tail in last_surviving.values():
                if tail.level > d.level:
                    tail.opener = d
                    tail.broken = False  # a new scope starts a new run
            if d.numbering is not None:
                last_surviving[d.numbering.series_key()] = _SeriesTail(
                    _ordinal_key(d), d.level
                )
        seen_upto = max(seen_upto, pos + 1)
        parent = decisions[pos]
        if parent.level is None:
            continue
        # The headings on the path from the root down to the child, each with
        # whether it is demoted, kept as a stack while scanning (linear in the
        # scan). A parent cascaded earlier in this same pass is not in the
        # sorted(demote) snapshot and never runs its own iteration, so it must
        # still withhold the exemption from its children here.
        path: list[tuple[HeadingDecision, bool]] = [(parent, True)]
        for cpos in range(pos + 1, len(decisions)):
            child = decisions[cpos]
            if child.is_title_block or child.level == 0:
                break  # sub-document / title-block hard boundary
            if not child.is_heading:
                continue  # body between headings never breaks a subtree
            if child.level is None or child.level <= parent.level:
                break  # subtree ends (sibling or shallower)
            # Hard boundaries hold inside a kept child's subtree too, so a
            # later continuation is not demoted.
            if child.outline_level is not None or child.outline_anchored:
                break  # outline evidence (own, or same-series anchor_outline_levels round-1
                # propagation) = hard boundary, kept — never split a series
            if child.numbering is None:
                break  # unnumbered: heuristic depth, leave it to gap-close
            while path[-1][0].level >= child.level:
                path.pop()
            demoted_above = [h for h, is_demoted in path if is_demoted]
            if cpos in demote:
                _mark_series_broken(child, last_surviving)
                path.append((child, True))
                continue
            if cpos in spared:
                # Kept by an enclosing root's scan, which saw every demoted
                # heading this one sees. Its verdict stands: the series
                # state has since moved past this child.
                path.append((child, False))
                continue
            # A heading of a demoted ancestor's numbering family is that
            # ancestor's own structure, even below a kept heading.
            if not any(_same_numbering_class(child, a) for a in demoted_above):
                if not path[-1][1]:
                    path.append((child, False))  # inside a kept child's subtree
                    continue
                if _continues_surviving_series(child, last_surviving) and (
                    _is_independent_series_child(child, demoted_above)
                ):
                    spared.setdefault(cpos, set()).update(
                        a.level for a in demoted_above
                    )
                    path.append((child, False))
                    continue
            demote.add(cpos)
            _mark_series_broken(child, last_surviving)
            child.note("subtree_demoted")
            if warnings is not None:
                warnings["smart_subtree_demotions"] = (
                    warnings.get("smart_subtree_demotions", 0) + 1
                )
            path.append((child, True))

    # A kept child is never cascaded by a later root: the scan skips it.
    vacated: set[int] = set()
    for cpos, ancestor_levels in spared.items():
        decisions[cpos].note("subtree_spared_independent_series")
        vacated.update(ancestor_levels)
        if warnings is not None:
            warnings["smart_subtree_spared"] = (
                warnings.get("smart_subtree_spared", 0) + 1
            )

    for pos in demote:
        d = decisions[pos]
        d.is_heading = False
        d.use_raw_text = True
        d.note("strong_body_demoted")
        if warnings is not None:
            warnings["smart_strong_body_demotions"] = (
                warnings.get("smart_strong_body_demotions", 0) + 1
            )

    _close_vacated_levels(decisions, vacated, warnings=warnings)


@dataclass
class _SeriesTail:
    """The last surviving heading of a numbering series before a scan root."""

    ordinal: tuple[int, ...] | None
    level: int
    # A shallower surviving heading that followed it and whose scope is still
    # open: a restarted list there is a new list rather than the demoted
    # parent's own.
    opener: HeadingDecision | None = None
    # A member of the series was demoted after it: what
    # follows is that demoted list's remainder (（三） after a demoted,
    # restarted （一）/（二）), not a continuation of this heading, even in a
    # reopened scope; only a later opener clears it.
    broken: bool = False


def _same_numbering_class(a: HeadingDecision, b: HeadingDecision) -> bool:
    """Both numbered with the same styleKey. Series keys tell a class's own
    units and levels apart (``第一款`` / ``第三条``), the class links them."""
    return (
        a.numbering is not None
        and b.numbering is not None
        and a.numbering.style_key == b.numbering.style_key
    )


def _ordinal_key(d: HeadingDecision) -> tuple[int, ...] | None:
    """Comparable position of ``d`` in its series: the ordinal, or every
    component of a multilevel number; None when unparseable."""
    n = d.numbering
    if n is None:
        return None
    if n.style_key == MULTI_LEVEL_NUM:
        parts = n.label_text.strip().rstrip(".").split(".")
        if not all(p.isdigit() for p in parts):
            return None
        return tuple(int(p) for p in parts)
    return None if n.ordinal is None else (n.ordinal,)


def _continues_surviving_series(
    child: HeadingDecision, last_surviving: dict[tuple, _SeriesTail]
) -> bool:
    """True when ``child`` continues a series whose last surviving heading
    precedes the scan root: same series key, and a strictly higher ordinal
    or a scope reopened by a shallower surviving heading that still encloses
    the child (每章 restarts its 1./2. after the chapter heading). A restart
    with no such heading in between (a second （一） under a demoted 二、, or
    under a demoted 三、 that closed 二、's scope) is the demoted parent's own
    list; an unparseable ordinal is never a continuation."""
    if child.numbering is None:
        return False
    tail = last_surviving.get(child.numbering.series_key())
    if tail is None:
        return False
    if tail.broken:
        return False
    if tail.opener is not None and tail.opener.level < child.level:
        return True  # the opener encloses the child
    own = _ordinal_key(child)
    return tail.ordinal is not None and own is not None and own > tail.ordinal


def _mark_series_broken(
    d: HeadingDecision, last_surviving: dict[tuple, _SeriesTail]
) -> None:
    """A demoted member, wherever it sits (a scan root, a hit inside a scan
    or a heading cascaded there), ends the run its series' last surviving
    heading began, until a later opener starts a new one."""
    if d.numbering is None:
        return
    tail = last_surviving.get(d.numbering.series_key())
    if tail is not None:
        tail.broken = True


def _is_independent_series_child(
    child: HeadingDecision, ancestors: list[HeadingDecision]
) -> bool:
    """A numbered child the subtree cascade must not take down with its
    demoted ``ancestors`` (the path from the scan root, nearest last).

    Holds only when the child is bold and every demoted ancestor is a
    non-bold clause-class heading (``第N条`` / ``Article N``) with no
    physical-outline evidence and no larger font than the child; the caller has
    already cascaded a child of an ancestor's own class. Body paragraphs that
    open with a clause reference rank above every other class, so a real bold
    heading was nested under them by that ranking alone. Under a demoted
    heading of any other class the nesting is taken at face value and the
    child cascades, as it did before the exemption existed: telling an
    independent series from the parent's own list there needs evidence this
    pass does not have.
    """
    if not child.all_bold or child.numbering is None:
        return False
    for a in ancestors:
        if a.all_bold or a.numbering is None:
            return False
        if a.outline_level is not None or a.outline_anchored:
            return False  # its level is the document's own, not the ranking's
        if (
            a.font_size_pt is not None
            and child.font_size_pt is not None
            and a.font_size_pt > child.font_size_pt
        ):
            return False  # nested by font size as well: a real parent
        if a.numbering.style_key not in (CN_CLAUSE, EN_CLAUSE):
            return False
    return True


def _close_vacated_levels(
    decisions: list[HeadingDecision],
    levels: set[int],
    *,
    warnings: dict | None = None,
) -> None:
    """Close each level in ``levels`` that the demotion sweep left empty.

    ``levels`` are the levels of the demoted headings above a kept
    independent child. When no surviving heading sits at such a level any
    more, every surviving heading deeper than it moves up by one, so the kept
    children take the vacated slot. A uniform shift of all deeper levels keeps
    same-series equality and the relative depth of everything it moves.

    Never moves a pinned heading (:func:`_level_is_pinned`: a physical
    outline or a MultiLevelNum raw level): a level with one below it stays
    open, and the kept children keep their depth. A level still occupied by a survivor is not vacated
    (the parent shared it with headings that remain) and nothing moves.
    """
    for level in sorted(levels, reverse=True):
        survivors = [
            d
            for d in decisions
            if d.is_heading and not d.is_title_block and d.level is not None
        ]
        if any(d.level == level for d in survivors):
            continue
        deeper = [d for d in survivors if d.level > level]
        if not deeper or any(_level_is_pinned(d) for d in deeper):
            continue
        for d in deeper:
            d.level -= 1
            d.note("vacated_level_closed")
        if warnings is not None:
            warnings["smart_vacated_level_closed"] = warnings.get(
                "smart_vacated_level_closed", 0
            ) + len(deeper)


def _level_is_pinned(d: HeadingDecision) -> bool:
    """A level other passes give a meaning a uniform shift would break: a
    physical outline (I3) or a MultiLevelNum raw level, whose gaps are the
    author's (see :func:`close_unnumbered_level_gaps`)."""
    return (
        d.outline_level is not None
        or d.outline_anchored
        or (d.numbering is not None and d.numbering.style_key == MULTI_LEVEL_NUM)
    )


def _collect_series_group_containing(
    decisions: list[HeadingDecision], pos: int
) -> list[int]:
    """The full open-interval group that contains position ``pos``."""
    for group in _all_series_groups(decisions):
        if pos in group:
            return group
    return [pos]


# ---------------------------------------------------------------------------
# numbering skeleton correction, smoothing, clamping
# ---------------------------------------------------------------------------

#: Cross-class unit hierarchy for nesting-evidence edges (legal documents:
#: 章 holds 条 even though 条 numbering runs through chapters). Only the order
#: matters. Korean statutes run 편 > 장 > 절 > 관 > 조, so 관 sits between
#: 节/절 and 条/조; 부 (the part of a report or book) shares the rank of 편.
#: Keep in step with ``style_key._UNIT_RANKS``.
_GLOBAL_UNIT_ORDER = {
    "篇": 0,
    "部": 0,
    "编": 0,
    "卷": 0,
    "章": 1,
    "节": 2,
    "条": 4,
    "款": 5,
    "项": 6,
    "편": 0,
    "부": 0,
    "장": 1,
    "절": 2,
    "관": 3,
    "조": 4,
    "volume": 0,
    "part": 0,
    "chapter": 1,
    "section": 2,
}


@dataclass
class _SkeletonNode:
    key: tuple
    positions: list[int]  # positions into the decisions list
    fixed: bool = False
    snapshot: int = 1

    @property
    def first_pos(self) -> int:
        return self.positions[0]


def _habitual_shallower(a: _SkeletonNode, b: _SkeletonNode, decisions) -> bool:
    """Whether class ``a`` habitually sits shallower than ``b``."""
    from .style_key import STYLE_KEY_PRIORITY

    ca = decisions[a.first_pos].numbering
    cb = decisions[b.first_pos].numbering
    if ca.style_key == MULTI_LEVEL_NUM and cb.style_key == MULTI_LEVEL_NUM:
        return (ca.raw_level or 0) < (cb.raw_level or 0)
    ua = _GLOBAL_UNIT_ORDER.get(ca.unit) if ca.unit else None
    ub = _GLOBAL_UNIT_ORDER.get(cb.unit) if cb.unit else None
    if ua is not None and ub is not None and ua != ub:
        return ua < ub
    return STYLE_KEY_PRIORITY[ca.style_key] < STYLE_KEY_PRIORITY[cb.style_key]


def _nesting_evidence(
    a: _SkeletonNode, b: _SkeletonNode, decisions: list[HeadingDecision]
) -> bool:
    """All-three nesting evidence for edge a→b."""
    a_pos = sorted(a.positions)
    b_pos = sorted(b.positions)
    if len(a_pos) < 2:
        return False
    # (iii) no counter-example: a b member before the first a member is an
    # orphan.
    if b_pos[0] < a_pos[0]:
        return False
    # (i) alternating containment: every a scope holds ≥1 b member.
    scopes: list[tuple[int, float, list[int]]] = []
    for idx, start in enumerate(a_pos):
        end = a_pos[idx + 1] if idx + 1 < len(a_pos) else float("inf")
        inside = [p for p in b_pos if start < p < end]
        if not inside:
            return False
        scopes.append((start, end, inside))
    # (ii) ordinal shape, any one of:
    ca = decisions[a.first_pos].numbering
    cb = decisions[b.first_pos].numbering
    # (ii-a) b ordinals reset/start inside every a scope
    resets = all(
        decisions[inside[0]].numbering.ordinal == 1 for _s, _e, inside in scopes
    )
    if resets:
        return True
    # (ii-b) b is MultiLevelNum whose top value links to a's ordinal
    if cb.style_key == MULTI_LEVEL_NUM:
        links = all(
            decisions[a_start].numbering.ordinal is not None
            and {
                decisions[p].numbering.top_ordinal
                for p in inside
                if decisions[p].numbering.top_ordinal is not None
            }
            == {decisions[a_start].numbering.ordinal}
            for a_start, _e, inside in scopes
        )
        if links:
            return True
    # (ii-c) both carry unit words with a defined strong hierarchy
    ua = _GLOBAL_UNIT_ORDER.get(ca.unit) if ca.unit else None
    ub = _GLOBAL_UNIT_ORDER.get(cb.unit) if cb.unit else None
    return ua is not None and ub is not None and ua < ub


def correct_numbering_skeleton(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> list[dict]:
    """Single-shot skeleton solve over numbering families.

    Nodes: MultiLevelNum gets ONE node per raw level (document-wide); every
    other styleKey gets one node per open-interval series. A node holding an
    anchored member is FIXED. Edges: MultiLevelNum intrinsic raw k → k+1
    plus nesting-evidence edges. A cycle abandons the whole correction.
    Solve once in topological order (ties by first appearance):
    solved(b) = max(snapshot(b), max(solved(a)+1)); fixed nodes never move
    (a conflicting demand only warns — anchors out-rank size/evidence).
    Write-back uses floor semantics (members only ever get DEEPER), and each
    deepened skeleton heading entrains the unlocked non-skeleton headings
    behind it that were deeper than its snapshot.

    Returns audit entries [{rule, position, before, after}].
    """
    audit: list[dict] = []
    numbered_positions = [
        pos
        for pos, d in enumerate(decisions)
        if d.is_heading and d.numbering is not None and not d.is_title_block
    ]
    if not numbered_positions:
        return audit

    pre_levels = {pos: decisions[pos].level for pos in range(len(decisions))}

    # --- nodes -------------------------------------------------------------
    # Grouping is by series_key over the WHOLE sub-document (MultiLevelNum:
    # one node per raw level) — NOT by open interval: the level inversions
    # this pass exists to fix are exactly what would shatter interval
    # grouping into singletons. Mis-grouping safety rests on the all-three
    # evidence rule below, not on interval walls.
    nodes: list[_SkeletonNode] = []
    node_by_key: dict[tuple, _SkeletonNode] = {}
    mln_by_raw: dict[int, _SkeletonNode] = {}
    for pos in numbered_positions:
        cls = decisions[pos].numbering
        key = cls.series_key()
        node = node_by_key.get(key)
        if node is None:
            node = _SkeletonNode(key=key, positions=[])
            node_by_key[key] = node
            nodes.append(node)
            if cls.style_key == MULTI_LEVEL_NUM and cls.raw_level is not None:
                mln_by_raw[cls.raw_level] = node
        node.positions.append(pos)

    for node in nodes:
        levels = [pre_levels[p] for p in node.positions if pre_levels[p] is not None]
        if not levels:
            continue
        # Snapshot = the SHALLOWEST pre-correction member level:
        # window shifts may have pushed part of a series deeper; the
        # shallowest member represents the series' un-displaced position.
        # Fixed nodes were already unified to the anchored mode by
        # anchor_outline_levels, where min == mode.
        node.snapshot = min(levels)
        node.fixed = any(decisions[p].anchored for p in node.positions)

    # --- edges -------------------------------------------------------------
    index_of = {id(n): i for i, n in enumerate(nodes)}
    edges: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    raws = sorted(mln_by_raw)
    for raw in raws:
        if raw + 1 in mln_by_raw:
            edges[index_of[id(mln_by_raw[raw])]].add(index_of[id(mln_by_raw[raw + 1])])
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if i == j or j in edges[i]:
                continue
            if not _habitual_shallower(a, b, decisions):
                continue
            if _nesting_evidence(a, b, decisions):
                edges[i].add(j)
            elif (
                a.snapshot is not None
                and b.snapshot is not None
                and b.snapshot <= a.snapshot
            ):
                # An inversion against the habitual order without enough
                # evidence to correct it — observed, never acted on.
                if warnings is not None:
                    warnings["smart_skeleton_inversion_suspected"] = (
                        warnings.get("smart_skeleton_inversion_suspected", 0) + 1
                    )

    # --- cycle check + topological order ------------------------------------
    indeg = {i: 0 for i in range(len(nodes))}
    for i, outs in edges.items():
        for j in outs:
            indeg[j] += 1
    ready = sorted(
        (i for i in indeg if indeg[i] == 0), key=lambda i: nodes[i].first_pos
    )
    order: list[int] = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in sorted(edges[i], key=lambda j: nodes[j].first_pos):
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
        ready.sort(key=lambda i: nodes[i].first_pos)
    if len(order) != len(nodes):
        if warnings is not None:
            warnings["smart_skeleton_cycle_abandoned"] = (
                warnings.get("smart_skeleton_cycle_abandoned", 0) + 1
            )
        logger.warning(
            "[smart_heading] numbering skeleton has contradictory evidence "
            "(cycle); correction abandoned for this sub-document"
        )
        return audit

    # --- solve --------------------------------------------------------------
    solved: dict[int, int] = {}
    preds: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    for i, outs in edges.items():
        for j in outs:
            preds[j].append(i)
    for i in order:
        node = nodes[i]
        demanded = max((solved[p] + 1 for p in preds[i]), default=None)
        if node.fixed:
            solved[i] = node.snapshot
            if demanded is not None and demanded > node.snapshot:
                if warnings is not None:
                    warnings["smart_skeleton_anchor_conflict"] = (
                        warnings.get("smart_skeleton_anchor_conflict", 0) + 1
                    )
        else:
            solved[i] = max(node.snapshot, demanded or 0)

    # --- write-back with floor semantics + entrainment ----------------------
    skeleton_positions = {p for n in nodes for p in n.positions}
    for i in order:
        node = nodes[i]
        if node.fixed:
            continue
        for p in sorted(node.positions):
            d = decisions[p]
            snap_member = pre_levels[p] if pre_levels[p] is not None else node.snapshot
            final = max(snap_member, solved[i])
            delta = final - snap_member
            if final != d.level:
                audit.append(
                    {
                        "rule": "skeleton_correct",
                        "position": p,
                        "before": d.level,
                        "after": final,
                    }
                )
                d.level = final
                d.note("skeleton_correct")
            # Entrainment: unlocked, non-skeleton headings behind this member
            # that were deeper than its SNAPSHOT follow the push down.
            if delta > 0:
                for k in range(p + 1, len(decisions)):
                    e = decisions[k]
                    if not e.is_heading:
                        continue
                    if k in skeleton_positions or e.anchored or e.is_title_block:
                        break
                    if pre_levels[k] is not None and pre_levels[k] > (
                        pre_levels[p] or 0
                    ):
                        audit.append(
                            {
                                "rule": "skeleton_entrain",
                                "position": k,
                                "before": e.level,
                                "after": pre_levels[k] + delta,
                            }
                        )
                        e.level = pre_levels[k] + delta
                        e.note("skeleton_entrain")
                    else:
                        break
    return audit


def _shift_subtree_unlocked(
    decisions: list[HeadingDecision], pos: int, old_level: int, delta: int
) -> None:
    """Like :func:`_shift_subtree`, but never moves a PHYSICAL-OUTLINE descendant.

    The subtree walk additionally stops at the first descendant carrying an
    ``outline_level`` — those are pinned to the Word outline (I3: level ==
    outlineLvl + 1) by :func:`anchor_outline_levels` and must not be
    dragged along by a numbered-list re-nest.

    It deliberately does NOT stop on ``anchored``: anchoring round 2 flags every
    processed heading ``anchored=True`` as bookkeeping (not an outline lock), so
    a genuine non-outline child would otherwise be stranded shallower than its
    re-nested parent. Ordinary (non-outline) descendants move with the subtree.
    """
    if delta == 0:
        return
    decisions[pos].level = decisions[pos].level + delta
    for k in range(pos + 1, len(decisions)):
        d = decisions[k]
        if d.level is None or d.level <= old_level or d.is_title_block:
            break
        if d.outline_level is not None:
            break
        d.level += delta


_DOTTED_PARENT_KEYS = (CN_CLAUSE, EN_CLAUSE)


def _counts_from_one(decisions: list[HeadingDecision], family: list[int]) -> bool:
    """Whether the outermost headings of a dotted ``family`` (positions)
    are a list of their own: at least two of them, sharing one prefix and
    counting 1, 2, ... without a gap (1.1, 1.2; not a lone 1.1, nor 1.3
    and 1.4)."""
    outer = min(decisions[k].numbering.raw_level or 0 for k in family)
    keys = [
        _ordinal_key(decisions[k])
        for k in family
        if (decisions[k].numbering.raw_level or 0) == outer
    ]
    if len(keys) < 2 or None in keys or len({key[:-1] for key in keys}) != 1:
        return False
    return [key[-1] for key in keys] == list(range(1, len(keys) + 1))


def nest_dotted_under_clauses(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Push dotted-decimal headings below the heading that numbers them
    (1.1 / 1.2 under 第1条, Article 1 or an absorbed ``1.``), in place.

    Clause classes take no part in top-level backfill, so the size bands can
    leave a same-size 1.1 above or beside its clause; and a parent class
    that backfill did absorb is flattened onto its children when the outline
    anchor pins it at level 1. The numbering heading is the parent only on
    ordinal evidence: at least two headings of one series whose scope holds
    dotted headings, every such heading repeating its parent's number. A
    single such scope (a document with one ``1.`` or one Article 1) counts
    only when its outermost dotted headings are a list of their own, at
    least two counting from 1 (1.1, 1.2). One foreign leading number
    refutes the whole series; so does a dotted heading outside every scope
    (in front of the first parent, or after a heading that closed one), and
    a series whose numbers do not rise.

    The parent stays where the earlier passes put it, so its place under a
    chapter or an unnumbered outlined heading is untouched; only the dotted
    family in its scope moves, with whatever it holds. A series is repaired
    whole or not at all: one scope holding a heading pinned by a physical
    outline, its own or one its series was anchored to, leaves every scope
    of the series alone, wherever in the scope that heading sits; and so
    does a repair that would make ``nest_numbered_under_parent``, which runs
    next, place any heading outside the dotted families differently.

    Accepted residues: the level the size bands gave the clause is kept, so
    Chapter / Article / 1.1 of one size come out as 1 / 3 / 4 with level 2
    unused; and under a second numbering tier between the clause and the
    dotted family (第1条 > Article 1 > 1.1.1) the family lands below the
    clause, beside that tier, not below it.
    """
    series: dict[tuple, list[int]] = {}
    for pos, d in enumerate(decisions):
        if (
            not d.is_heading
            or d.is_title_block
            or d.level is None
            or d.numbering is None
        ):
            continue
        if d.numbering.style_key in _DOTTED_PARENT_KEYS:
            series.setdefault(d.numbering.series_key(), []).append(pos)
        elif "backfill_top_level" in d.rule_trail:
            # an absorbed parent class the outline anchor then flattened
            series.setdefault(("backfilled",), []).append(pos)

    def is_dotted(d: HeadingDecision) -> bool:
        return (
            d.is_heading
            and d.level is not None
            and d.numbering is not None
            and d.numbering.style_key == MULTI_LEVEL_NUM
            and d.numbering.top_ordinal is not None
            # a parent class absorbed by backfill is no dotted heading
            and "backfill_top_level" not in d.rule_trail
        )

    def is_pinned(d: HeadingDecision) -> bool:
        """Placed by a physical outline: its own, or its series'."""
        return d.outline_level is not None or d.outline_anchored

    dotted = {pos for pos, d in enumerate(decisions) if is_dotted(d)}
    for positions in series.values():
        # A repeated or falling number is a restart: the later pass nests a
        # restarted heading under what precedes it, which this pass would
        # have moved.
        ordinals = [decisions[pos].numbering.ordinal for pos in positions]
        if None in ordinals or any(a >= b for a, b in zip(ordinals, ordinals[1:])):
            continue
        scopes: list[tuple[int, list[int], int]] = []
        for idx, start in enumerate(positions):
            end = positions[idx + 1] if idx + 1 < len(positions) else len(decisions)
            # The scope also ends where the parent itself is closed: at a
            # non-dotted heading shallower than it (a title block is level
            # 0), or level with it when an outline put it there. A heading
            # below a dotted one (``held``: the shallowest dotted level
            # since the last heading that closed it) belongs to that
            # heading and closes nothing.
            parent_level = decisions[start].level
            held: int | None = None
            for k in range(start + 1, end):
                d = decisions[k]
                if not d.is_heading or d.level is None:
                    continue
                if k in dotted:
                    held = d.level if held is None else min(held, d.level)
                    continue
                if held is not None and d.level > held:
                    continue
                held = None
                if d.level < parent_level or (d.level == parent_level and is_pinned(d)):
                    end = k
                    break
            # A scope claims its dotted headings only when every one of
            # them repeats the parent's number.
            family = [k for k in range(start + 1, end) if k in dotted]
            if family and {decisions[k].numbering.top_ordinal for k in family} == {
                decisions[start].numbering.ordinal
            }:
                scopes.append((start, family, end))
        # A dotted heading no scope claims refutes the series: one with a
        # foreign number, one in front of the first parent, or one after a
        # heading that closed its parent. The dotted family is then the
        # outer structure, or another one altogether.
        claimed = {k for _start, family, _end in scopes for k in family}
        if not scopes or dotted - claimed:
            continue
        # One scope is one match of a parent's number, which a coincidence
        # also produces: it counts only when its family is a list in its
        # own right.
        if len(scopes) == 1 and not _counts_from_one(decisions, scopes[0][1]):
            continue
        # A pinned heading cannot move, and moving the dotted family past
        # it, in front of it or around it, would re-parent one of the two.
        # Skipping only that scope would leave the series half repaired,
        # for the later pass to align its parents around what did move: a
        # series with a pinned heading in any scope is left as it is.
        if any(
            d.is_heading and is_pinned(d)
            for start, _family, end in scopes
            for d in decisions[start + 1 : end]
        ):
            continue
        # position -> (level delta, position of the parent it moves below)
        moves: dict[int, tuple[int, int]] = {}
        repaired = 0
        for start, family, end in scopes:
            top = min(decisions[k].level for k in family)
            delta = decisions[start].level + 1 - top
            if delta <= 0:
                continue
            repaired += 1
            family_set = set(family)
            # ``holder``: the level of the shallowest family member whose
            # subtree the walk is in; None once a heading closed it.
            holder: int | None = None
            for k in range(family[0], end):
                d = decisions[k]
                if not d.is_heading or d.level is None:
                    continue
                if k in family_set:
                    holder = d.level if holder is None else min(holder, d.level)
                elif holder is None or d.level <= holder:
                    holder = None
                    continue
                moves[k] = (delta, start)
        # The pass that follows nests and aligns numbered headings by the
        # levels around them. The repair may only place the dotted
        # families: when moving them would make that pass put any other
        # heading somewhere else, or pull a moved heading away from its
        # parent again, the series is left as it is.
        if not moves or not _later_nesting_unaffected(decisions, moves):
            continue
        for k, (delta, _start) in moves.items():
            decisions[k].level += delta
            decisions[k].note("nest_under_clause")
        if warnings is not None:
            warnings["smart_nest_under_clause"] = (
                warnings.get("smart_nest_under_clause", 0) + repaired
            )


def _later_nesting_unaffected(
    decisions: list[HeadingDecision], moves: dict[int, tuple[int, int]]
) -> bool:
    """Whether ``nest_numbered_under_parent`` leaves the repair in ``moves``
    (position -> (level delta, parent position)) as it was made: every
    heading outside ``moves`` gets the same level with and without the
    moves, and every moved heading stays as far below its parent as the
    move put it. Works on copies."""
    plain = copy.deepcopy(decisions)
    moved = copy.deepcopy(decisions)
    for k, (delta, _start) in moves.items():
        moved[k].level += delta
    nest_numbered_under_parent(plain)
    nest_numbered_under_parent(moved)
    for k, (a, b) in enumerate(zip(plain, moved)):
        if k not in moves:
            if a.level != b.level:
                return False
            continue
        delta, start = moves[k]
        placed = decisions[k].level + delta - decisions[start].level
        if b.level - moved[start].level != placed:
            return False
    return True


def nest_numbered_under_parent(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Nest a non-MultiLevelNum numbered heading under its structural
    parent, in place. Runs AFTER outline anchoring + smoothing so parent levels
    are final.

    ``assign_levels_by_size`` gives each non-MLN numbering class a single flat
    "class slot" near the MLN base level, while MLN raw levels advance on an
    independent (deeper) track — so a same-font-size EnNum can land ABOVE the
    deep MLN heading it should nest under. The size-band model is positional-
    blind; this pass repairs it positionally.

    Per heading ``d`` (heading, not title block, numbered, non-MLN, and NOT
    outline-carrying — outlined paragraphs are anchoring/I3's job):

    1. Same-list peer alignment: scan back (transparent non-heading rows are
       skipped; a title block stops the scan), tracking the minimum level
       ``running_min`` strictly between. The first same-``series_key`` heading
       ``q`` is a same-list peer — align ``d`` to ``q.level`` — only when BOTH
       ``q.level < running_min`` (only DEEPER children intervened; an
       equal/shallower heading would have closed the scope) AND ``d.ordinal >
       q.ordinal`` (the ordinal CONTINUES). A reset (``d.ordinal <= q.ordinal``)
       is a new nested sublist, handled by step 2 (``1. A → a. child →
       1. subitem`` nests under ``a. child``, not aligned to ``1. A``).
    2. Else (first member of its list): the parent ``p`` is the first
       non-transparent heading scanning back (a title block stops it; an
       unnumbered heading is a valid parent too). Skip when there is no ``p`` or
       ``d`` already sits deeper than ``p`` (``d.level > p.level``); otherwise
       nest to ``p.level + 1``.

    Level changes move ``d`` with its UNLOCKED subtree (see
    :func:`_shift_subtree_unlocked`).
    """
    for i, d in enumerate(decisions):
        if not d.is_heading or d.is_title_block or d.level is None:
            continue
        cls = d.numbering
        if cls is None or cls.style_key == MULTI_LEVEL_NUM:
            continue
        if d.outline_level is not None:
            continue

        # 1) same-list peer alignment
        key = cls.series_key()
        peer: HeadingDecision | None = None
        running_min = float("inf")
        for j in range(i - 1, -1, -1):
            p = decisions[j]
            if not p.is_heading or p.level is None:
                continue
            if p.is_title_block:
                break
            if p.numbering is not None and p.numbering.series_key() == key:
                # Peer only when (a) only DEEPER children intervened
                # (``p.level < running_min``) AND (b) the ordinal CONTINUES
                # (``cls.ordinal > p.ordinal``). A reset — the same or a smaller
                # ordinal — starts a NEW nested sublist that must nest under the
                # intervening deeper heading, not align to the outer item
                # (``1. A → a. child → 1. subitem`` must NOT align to ``1. A``).
                if (
                    p.level < running_min
                    and cls.ordinal is not None
                    and p.numbering.ordinal is not None
                    and cls.ordinal > p.numbering.ordinal
                ):
                    peer = p
                break
            running_min = min(running_min, p.level)
        if peer is not None:
            _shift_subtree_unlocked(decisions, i, d.level, peer.level - d.level)
            d.note("nest_peer_align")
            continue

        # 2) first member of its list: nest under nearest preceding heading
        parent: HeadingDecision | None = None
        for j in range(i - 1, -1, -1):
            p = decisions[j]
            if not p.is_heading or p.level is None:
                continue
            if p.is_title_block:
                break
            parent = p
            break
        if parent is None or d.level > parent.level:
            continue
        _shift_subtree_unlocked(decisions, i, d.level, parent.level + 1 - d.level)
        d.note("nest_under_parent")


def nest_family_under_outlined_parent(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Move a numbered family below the unnumbered outlined heading that
    encloses it, in place.

    An unnumbered heading never enters the numbering skeleton, so the size
    bands can put a same-size numbered family beside it. The heading's scope
    ends at the next heading whose PHYSICAL outline is as shallow or shallower
    (a deeper outline is nested inside it), and the family is the contiguous
    run of numbered headings directly after it. The run must reach the scope
    end: an unnumbered heading in between makes the enclosure ambiguous and
    leaves the family where it is.

    The whole run moves by one delta so its shallowest member lands at
    ``parent.level + 1``, preserving the run's internal relative levels. The
    move is declined outright when any member is set in a larger font than
    the heading (size evidence against the enclosure), when any member is
    outline-pinned (its own physical outline or its series' anchor, which
    cannot follow the shift), and when it would push a heading past level 9
    into the clamp demotion.

    Runs after the clause/numbered nesting passes so the family they shaped
    moves as one; no later hierarchy pass reacts to the change (only the
    level-9 clamp follows, guarded above).
    """
    for p, parent in enumerate(decisions):
        if (
            not parent.is_heading
            or parent.is_title_block
            or parent.level is None
            or parent.numbering is not None
            or parent.outline_level is None
        ):
            continue

        end = len(decisions)
        for k in range(p + 1, len(decisions)):
            d = decisions[k]
            if not d.is_heading or d.is_title_block:
                continue
            if d.outline_level is not None and d.outline_level <= parent.outline_level:
                end = k
                break

        family: list[int] = []
        stop = end
        for k in range(p + 1, end):
            d = decisions[k]
            if not d.is_heading or d.is_title_block:
                continue
            if d.numbering is None:
                stop = k
                break
            family.append(k)
        # An unnumbered heading before the scope closes interrupts the run:
        # whether the family belongs to it is not decidable here.
        if not family or stop != end:
            continue

        levels = [decisions[k].level for k in family]
        if any(level is None for level in levels):
            continue
        delta = parent.level + 1 - min(levels)
        if delta <= 0:
            continue
        parent_size = parent.font_size_pt
        if any(
            decisions[k].outline_level is not None
            or decisions[k].outline_anchored
            or (decisions[k].level or 0) + delta > 9
            or (
                parent_size is not None
                and decisions[k].font_size_pt is not None
                and decisions[k].font_size_pt > parent_size
            )
            for k in family
        ):
            continue

        for k in family:
            decisions[k].level += delta
            decisions[k].note("nest_under_outlined_parent")
        if warnings is not None:
            warnings["smart_nest_under_outlined_parent"] = warnings.get(
                "smart_nest_under_outlined_parent", 0
            ) + len(family)


def close_unnumbered_level_gaps(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Lift unnumbered headings over levels vacated by demotion.

    ``assign_levels_by_size`` hands each numbering class a slot BETWEEN the
    centered-plain and uncentered-plain tracks; when the post-merge sweep
    later demotes such a class wholesale (e.g. patent claims
    ``1、…`` matched as an EnNum series), its slot empties and the unnumbered
    headings below it are stranded one-or-more levels too deep (title L1 /
    sections L3 with nothing at L2).

    Unnumbered headings carry no same-series equality constraint, so they —
    and ONLY they — may move: ascending over the surviving occupied levels,
    a level whose headings are all movable (unnumbered, no physical outline,
    not a title block) snaps to one below the nearest surviving level above;
    every other level is pinned at its value, which keeps same-series
    equality, MultiLevelNum's deliberate raw-level gaps, and outline levels
    (I3) intact. A mixed level (movable and pinned members) is conservatively
    pinned. ``remap[L] <= L`` always holds (lift-only), and a movable level
    lands at ``running + 1`` — strictly below every pinned level processed so
    far — so it never collides with or crosses a surviving numbered heading.

    Scope: this pass repairs unnumbered headings THEMSELVES, not the numeric
    contiguity of their numbered descendants. A
    pinned child already deeper than a lifted parent keeps its level (the
    downstream nest pass is one-directional and never pulls a deeper child
    up), leaving a documented numeric gap; heading ORDER (child strictly
    deeper than parent) is preserved, which is all the chunker's parent-path
    resolution needs.

    ``anchored`` is deliberately NOT consulted: anchoring round 2 flags every
    processed heading ``anchored=True`` as bookkeeping (not an outline lock —
    see :func:`_shift_subtree_unlocked`); genuine outline pinning is the
    ``outline_level`` check.
    """
    survivors = [d for d in decisions if d.is_heading and d.level is not None]
    if not survivors:
        return

    def _movable(d: HeadingDecision) -> bool:
        return d.numbering is None and d.outline_level is None and not d.is_title_block

    by_level: dict[int, list[HeadingDecision]] = {}
    for d in survivors:
        by_level.setdefault(d.level, []).append(d)

    remap: dict[int, int] = {}
    running = 0  # deepest new level assigned so far
    for level in sorted(by_level):
        if all(_movable(d) for d in by_level[level]):
            remap[level] = running + 1  # snap below the nearest level above
        else:
            remap[level] = level  # pinned: series / MLN gaps / outline stay
        running = max(running, remap[level])

    for level, members in by_level.items():
        if remap[level] == level:  # pinned levels always map to themselves
            continue
        for d in members:
            d.level = remap[level]
            d.note("unnumbered_gap_closed")
        if warnings is not None:
            warnings["smart_unnumbered_gap_closed"] = warnings.get(
                "smart_unnumbered_gap_closed", 0
            ) + len(members)


def clamp_deep_levels(
    decisions: list[HeadingDecision], *, warnings: dict | None = None
) -> None:
    """Headings deeper than level 9 demote to body (no
    clamping-to-9 — that would break same-series level equality)."""
    for d in decisions:
        if d.is_heading and not d.is_title_block and (d.level or 0) > 9:
            d.is_heading = False
            d.use_raw_text = True
            d.note("clamp_gt9_demoted")
            if warnings is not None:
                warnings["smart_clamp_demotions"] = (
                    warnings.get("smart_clamp_demotions", 0) + 1
                )


# ---------------------------------------------------------------------------
# whole-document orchestration
# ---------------------------------------------------------------------------


@dataclass
class SmartHeadingResult:
    """Per-record decisions plus document-level artifacts for assembly.

    ``toc_indices`` is the set excluded from the heading pipeline; some of those
    lines are still re-emitted as body per ``toc_kept_text`` /
    ``toc_ellipsis_anchor`` (TOC retention), so the set is NOT the same as
    "dropped from final output".
    """

    decisions: dict[int, HeadingDecision]
    toc_indices: set[int]
    doc_title: str | None
    audit: dict
    fallback_sub_docs: int = 0
    toc_kept_text: dict[int, str] = field(default_factory=dict)
    toc_ellipsis_anchor: int | None = None
    toc_kept_lines: int = 0
    toc_removed_lines: int = 0
    toc_fully_removed_paragraphs: int = 0


def _estimate_record_tokens(records: Sequence[Any], indices: Sequence[int]) -> int:
    from .title_block import _estimate_tokens

    return sum(
        _estimate_tokens(records[i].text)
        for i in indices
        if records[i].kind == "para" and records[i].text
    )


def _merge_ledger_only(
    decisions: dict[int, HeadingDecision], gate: GateResult, warnings: dict
) -> None:
    """Merge the gate's ledger-only audit rows into the decision map.

    ``veto_suppressed`` and ``grant_rejected`` are output-neutral and only
    ever cover non-outline paragraphs; ``setdefault`` so a real decision for
    the same record (should not happen) always wins. Runs on BOTH the normal
    path and the CB1 density fallback — a fallback must not lose the audit
    trail of vetoes/rejections that did happen.

    The ``smart_llm_grant_rejected`` warning is counted HERE, once per FINAL
    gate result — never inside ``gate_candidates``, whose first pass may be
    discarded by a CB1 re-estimation (the count must not drift or double
    with internal passes).
    """
    for supp in gate.veto_suppressed:
        decisions.setdefault(supp.record_index, supp)
    if gate.grant_rejected:
        warnings["smart_llm_grant_rejected"] = warnings.get(
            "smart_llm_grant_rejected", 0
        ) + len(gate.grant_rejected)
        for rej in gate.grant_rejected:
            decisions.setdefault(rej.record_index, rej)


def _outline_only_decisions(
    records: Sequence[Any],
    indices: Sequence[int],
    *,
    imprint_marker: Callable[[str], str | None] | None = None,
    warnings: dict | None = None,
) -> list[HeadingDecision]:
    """Sub-document fallback: internal levels revert to outlineLvl-only
    (the baseline rule); global actions (title blocks, TOC removal,
    doc_title) are NOT undone.

    公文版记 (imprint) lines and zero-visible-char placeholder paragraphs are
    the two exceptions to the baseline revert: an outline paragraph opening
    with an imprint marker, or one with no visible source text (a pure
    ``<drawing>``/``<object>``/``<equation>`` line), is demoted to body with
    an explicit rule-tagged decision — skipping it silently would read as an
    I2 violation (a baseline heading with no decision). Only the pure-regex
    imprint rule applies here; the fallback must not grow the full NLP
    strong-body demotion surface. This is a terminal path (called once per
    fallback sub-document), so placeholder demotions count and log here.
    """
    imprint_marker = imprint_marker or guardrails.imprint_marker_reason
    out = []
    for i in indices:
        rec = records[i]
        if rec.kind != "para" or rec.outline_level is None:
            continue
        if _record_weight(rec) <= 0:
            if warnings is not None:
                warnings["smart_placeholder_demotions"] = (
                    warnings.get("smart_placeholder_demotions", 0) + 1
                )
            dem = HeadingDecision(
                record_index=i,
                text=rec.text,
                is_heading=False,
                outline_level=rec.outline_level,
                use_raw_text=True,
            )
            dem.note("zero_visible_chars")
            dem.note("placeholder_demoted")
            logger.warning(
                "[smart_heading] I2: zero-visible-char outline paragraph "
                "(placeholder) demoted to body in sub-document fallback"
            )
            out.append(dem)
            continue
        reason = imprint_marker(rec.text)
        if reason is not None:
            if warnings is not None:
                warnings["smart_strong_body_demotions"] = (
                    warnings.get("smart_strong_body_demotions", 0) + 1
                )
            dem = HeadingDecision(
                record_index=i,
                text=rec.text,
                is_heading=False,
                outline_level=rec.outline_level,
                use_raw_text=True,
            )
            dem.note(reason)
            dem.note("strong_body_demoted")
            logger.warning(
                "[smart_heading] imprint marker demoted outline paragraph to "
                "body in sub-document fallback (%s)",
                reason,
            )
            out.append(dem)
            continue
        d = HeadingDecision(
            record_index=i,
            text=rec.text,
            is_heading=True,
            level=rec.outline_level + 1,
            outline_level=rec.outline_level,
        )
        d.note("subdoc_fallback_outline_only")
        out.append(d)
    return out


def _demote_confirmed_imprint_regions(
    records: Sequence[Any],
    decisions: dict[int, HeadingDecision],
    regions: Sequence[Any],
    title_indices: Sequence[int],
    warnings: dict | None,
    skip_indices: set[int] = frozenset(),
) -> None:
    """Force a confirmed 公文版记 region's lines to body (conditional).

    A region is CONFIRMED — 100% 版记, not a false imprint hit — only when its
    closer is IMMEDIATELY followed by a valid title block: the first CONTENT
    record after the region tail (blanks / section breaks / TOC lines / pure
    ``<drawing/>`` logo paragraphs skipped — ``title_block.is_content_record``,
    the SAME eyes the ``imprint_single`` walk and the position gate use; a
    cover those walks admit must also confirm its region, or the 版记 lines
    silently stay headings) BELONGS to a title block. ``title_indices`` is the
    full member-index set: a multi window that opens on an image paragraph
    keys its decision on that image, so the first CONTENT record the scan
    lands on is the block's title line, a member — matching starts only
    would silently fail to confirm. Then every region member that is STILL a
    heading is demoted to body with a rule-tagged decision
    (``strong_body_demoted`` keeps invariant I2 green); members already body
    are output-neutral and left untouched. The preceding signature/date
    lines (``reg.preceding``) are NEVER demoted — they are the previous
    document's own content, only vetoed from title-block absorption.
    """
    from . import title_block as tb

    valid_indices = set(title_indices)
    n = len(records)
    for reg in regions:
        if reg.closer is None:
            continue
        # Scan from the region's LAST member (a trailing 成文日期 absorbed after
        # the closer extends the region past reg.closer), not the closer itself.
        j = max(reg.members) + 1
        while j < n and not tb.is_content_record(j, records[j], skip_indices):
            j += 1
        if j >= n or j not in valid_indices:
            continue  # no title block right after → veto-only, not confirmed
        for idx in sorted(reg.members):
            existing = decisions.get(idx)
            if existing is None or not existing.is_heading:
                continue  # already body — output-neutral, don't re-tag/re-count
            rec = records[idx]
            dem = HeadingDecision(
                record_index=idx,
                text=rec.text,
                is_heading=False,
                outline_level=rec.outline_level,
                use_raw_text=True,
            )
            dem.note("imprint_region")
            dem.note("strong_body_demoted")
            decisions[idx] = dem
            if warnings is not None:
                warnings["smart_imprint_region_demotions"] = (
                    warnings.get("smart_imprint_region_demotions", 0) + 1
                )
            logger.warning(
                "[smart_heading] imprint region line demoted to body — a title "
                "block follows the 版记 (record %d)",
                idx,
            )


def _memoized_strong_body(
    fn: Callable[[str], str | None],
) -> Callable[[str], str | None]:
    """Per-parse memo for the strong-body verdict. The verdict is a pure
    function of the paragraph text within one parse (the length env is
    constant), so the gate, the CB1 look-ahead, and the post-merge demotion
    sweep can share ONE spaCy pass per unique paragraph rather than each
    re-running ``sentence_count`` on the same text. The cache is scoped to this
    wrapper instance (one per ``run_smart_heading`` call), so it never leaks
    across documents or survives an env change between parses."""
    cache: dict[str, str | None] = {}

    def _cached(text: str) -> str | None:
        if text not in cache:
            cache[text] = fn(text)
        return cache[text]

    return _cached


def run_smart_heading(
    records: Sequence[Any],
    *,
    llm_judge: Any,
    warnings: dict,
    strong_body: Callable[[str], str | None] | None = None,
    numbering_veto: Callable[[Any, str], str | None] | None = None,
    caption_veto: Callable[[str], str | None] | None = None,
) -> SmartHeadingResult | None:
    """Run the full smart-heading pipeline over one document's records.

    Returns ``None`` when the CB4 whole-document gate rejects (too short:
    smart is skipped BEFORE any title-block work, zero LLM calls, output is
    the untouched baseline — TOC removal included in the skip). Otherwise a
    :class:`SmartHeadingResult`; per-sub-document breaker trips fall back to
    outlineLvl-only levels for that sub-document only.
    """
    from lightrag.constants import (
        DEFAULT_DOCX_SMART_MIN_TOKENS,
        DEFAULT_DOCX_SMART_SUBDOC_MIN_TOKENS,
        DEFAULT_DOCX_SMART_TOC_KEEP_LINES,
    )

    from . import guardrails as g
    from . import title_block as tb

    # Parse-time entry check for DOCX_SMART_HEADING_MAX_CHARS: the shared single
    # source with the API startup check, so a structurally invalid cap hard-fails
    # this document's parse even on entry points that bypass startup validation
    # (library calls, per-file filename hints) instead of silently defaulting.
    g.validate_heading_max_chars_env()

    # Two CB4 gates: the whole-document gate (below) decides whether smart runs
    # at all; the per-sub-document gate (in the sub-document loop) decides
    # whether an individual sub-document gets size-based leveling or falls back
    # to outline-only. The sub-document gate DEFAULTS to
    # ``min(DEFAULT_DOCX_SMART_SUBDOC_MIN_TOKENS, min_tokens)`` so that lowering
    # DOCX_SMART_MIN_TOKENS alone (the "run smart on short documents" knob) also
    # pulls the sub-document floor down — otherwise a short document would clear
    # the whole-document gate only to have its sub-documents silently fall back
    # to outline-only. An explicit DOCX_SMART_SUBDOC_MIN_TOKENS is honored as-is
    # (a large document may legitimately want to level only its big sections).
    min_tokens = _env_int("DOCX_SMART_MIN_TOKENS", DEFAULT_DOCX_SMART_MIN_TOKENS)
    subdoc_min_tokens = _env_int(
        "DOCX_SMART_SUBDOC_MIN_TOKENS",
        min(DEFAULT_DOCX_SMART_SUBDOC_MIN_TOKENS, min_tokens),
    )

    # One spaCy pass per unique paragraph across the whole document: the gate,
    # the CB1 look-ahead, and the post-merge sweep all share this memo.
    strong_body = _memoized_strong_body(strong_body or g.strong_body_reason)

    audit: dict[str, Any] = {"sub_documents": [], "rule_events": []}

    # Whole-document TOC judgment feeds BOTH the CB4 counting scope and the
    # smart output removal set (the token count excludes TOC lines
    # so a long-TOC + short-body doc takes the same short path).
    toc_indices, toc_events = g.detect_toc_records(records)
    audit["toc_removed"] = g.toc_audit_entries(records, toc_indices)
    if toc_events:
        audit["rule_events"].extend(toc_events)

    # TOC retention: keep the first DOCX_SMART_TOC_KEEP_LINES visible TOC
    # lines as body (the rest collapse to one "……") so a 目录 heading is not
    # orphaned from its entries. This is output-only — toc_indices stays the
    # full heading-pipeline exclusion set below.
    keep_lines = _env_int(
        "DOCX_SMART_TOC_KEEP_LINES", DEFAULT_DOCX_SMART_TOC_KEEP_LINES
    )
    toc_plan = g.plan_toc_output(records, toc_indices, keep_lines=keep_lines)
    audit["toc_kept"] = sorted(toc_plan.kept_text)
    audit["toc_ellipsis_anchor"] = toc_plan.ellipsis_anchor
    audit["toc_kept_lines"] = toc_plan.kept_lines
    audit["toc_removed_lines"] = toc_plan.removed_lines

    body_indices = [
        i
        for i in range(len(records))
        if records[i].kind == "para" and i not in toc_indices
    ]

    # Physical features are all extracted by now: log a document-level
    # summary before the CB4 gate can short-circuit (so even skipped short
    # docs surface the diagnostic). ``doc_fs`` is reused as the title-block
    # baseline below to avoid recomputing the global FS_base.
    doc_fs = document_fs_base(records, body_indices)
    _log_physical_feature_summary(records, body_indices, doc_fs)

    body_tokens = _estimate_record_tokens(records, body_indices)
    if body_tokens < min_tokens:
        # CB4 whole-document gate — smart never ran. Said in the log because
        # the only other trace is the smart_audit.json sidecar, and the output
        # is otherwise indistinguishable from smart_heading being off.
        logger.info(
            "[smart_heading] skipped: document body is ~%d tokens, below "
            "DOCX_SMART_MIN_TOKENS=%d; headings come from the Word outline only",
            body_tokens,
            min_tokens,
        )
        return None

    # Counted AFTER the CB4 gate: a skipped short document ran no smart rules,
    # so it must not report smart warnings.
    center_pad_events = _center_pad_events(records, body_indices)
    if center_pad_events:
        audit["rule_events"].extend(center_pad_events)
        warnings["smart_center_pad_offset"] = warnings.get(
            "smart_center_pad_offset", 0
        ) + len(center_pad_events)
        logger.info(
            "[smart_heading] %d centered paragraph(s) lost the centered channel "
            "to a leading space pad (>= %.1f em): %s",
            len(center_pad_events),
            g.CENTER_MAX_LEADING_PAD_EM,
            [(e["index"], e["pad_em"]) for e in center_pad_events],
        )

    # --- title blocks -------------------------------------------------------
    # The title-block gate baseline is the GLOBAL FS_base initial
    # value — the char-weighted dominant size, not a weighted mean.
    fs_initial = doc_fs.size_pt
    # map imprint regions ONCE (抄送 anchor → 印发 closer, + preceding
    # signature/date lines). The union is the title-block veto set; the regions
    # themselves are reused after title judgment for the conditional demotion
    # (a region followed by a valid title block is a 公文汇编 boundary).
    imprint_regions = tb.detect_imprint_regions(
        records,
        imprint_marker=g.imprint_marker_reason,
        imprint_closer=g.imprint_closer_reason,
        skip_indices=toc_indices,
    )
    imprint_excluded: set[int] = set()
    for reg in imprint_regions:
        imprint_excluded |= reg.members
        imprint_excluded |= reg.preceding
    # Each region's LAST member (closer or its absorbed 成文日期): the
    # document-boundary evidence the mid-document window gate accepts.
    imprint_boundary_indices = {
        max(reg.members) for reg in imprint_regions if reg.closer is not None
    }
    suppressed_windows: list[dict] = []
    candidates = tb.find_title_block_candidates(
        records,
        fs_base_pt=fs_initial,
        strong_body=strong_body,
        numbering_veto=numbering_veto,
        imprint_excluded=imprint_excluded,
        imprint_boundary_indices=imprint_boundary_indices,
        # A bibliography record is never cover material and, like a TOC
        # line, ends any window it would sit in: a title block straddling
        # the bibliography's edge would be dropped with it (drop_references).
        skip_indices=toc_indices
        | {i for i, r in enumerate(records) if getattr(r, "in_references", False)},
        suppressed_events=suppressed_windows,
    )
    if suppressed_windows:
        # Keep audit events deterministic and replayable: only ints/strs in
        # scan order are recorded.
        audit["rule_events"].extend(suppressed_windows)
        warnings["smart_mid_document_window_suppressed"] = warnings.get(
            "smart_mid_document_window_suppressed", 0
        ) + len(suppressed_windows)
        logger.info(
            "[smart_heading] %d mid-document title window(s) suppressed "
            "(no document-boundary evidence): %s",
            len(suppressed_windows),
            [(e["trigger"], e["start"]) for e in suppressed_windows],
        )
    decisions: dict[int, HeadingDecision] = {}
    llm_grants: set[int] = set()
    llm_body_vetoes: set[int] = set()
    title_starts: list[int] = []
    doc_title: str | None = None

    # LLM call count + per-candidate verdicts are structured metrics.
    llm_calls = {"n": 0}
    judge = llm_judge
    if judge is not None:

        def _counted_judge(prompt: str, **kw: Any) -> str:
            llm_calls["n"] += 1
            return llm_judge(prompt, **kw)

        judge = _counted_judge
    audit["title_block_candidates"] = []

    for cand in candidates:
        verdict = tb.judge_title_block(
            cand, records, judge, warnings=warnings, fs_base_pt=fs_initial
        )
        audit["title_block_candidates"].append(
            {
                "trigger": cand.trigger,
                "start": cand.start,
                "end": cand.end,
                "single": cand.single,
                "is_title_block": verdict.is_title_block,
                # LLM verdict content (replayability): the accepted
                # main title, and the partition strength of a false verdict.
                # All deterministic; the raw response is NOT stored.
                "main_title": verdict.main_title,
                "heading_grants": len(verdict.heading_indices),
                "body_vetoes": len(verdict.body_indices),
            }
        )
        if verdict.is_title_block:
            heading = tb.compose_title_heading(verdict)
            # main + sub, double-space joined and length-bounded — the value that
            # actually lands as the H1 and the doc_title (compose_title_heading
            # above stays the full audit compound with doc_number/meta).
            doc_heading = tb.compose_doc_title(verdict.main_title, verdict.sub_title)
            main_pos = verdict.member_indices[0]
            d = HeadingDecision(
                record_index=main_pos,
                text=records[main_pos].text,
                is_heading=True,
                is_title_block=True,
                level=0,
                composed_heading=heading,
                doc_title_heading=doc_heading,
                title_parts=tuple(
                    p
                    for p in (
                        verdict.main_title,
                        verdict.sub_title,
                        verdict.doc_number,
                        verdict.classification,
                        verdict.publisher,
                        verdict.date,
                    )
                    if p
                ),
                member_indices=verdict.member_indices,
            )
            d.note(f"title_block:{cand.trigger}")
            decisions[main_pos] = d
            title_starts.append(main_pos)
            if doc_title is None:
                doc_title = doc_heading
        else:
            # only the VETO side of the partition carries force —
            # body votes revoke candidate identity (outline paragraphs never
            # land here — title_block reroutes them to heading_indices per
            # I2). Heading votes are collected for auditing only: a granted
            # paragraph must still pass the normal gate rules, and a grant
            # that matches none is recorded as ``llm_grant_rejected``.
            llm_grants.update(verdict.heading_indices)
            llm_body_vetoes.update(verdict.body_indices)

    title_members: set[int] = set()
    for pos in title_starts:
        title_members.update(decisions[pos].member_indices)

    # --- sub-documents ------------------------------------------------------
    bounds = [0] + sorted(title_starts) + [len(records)]
    seen_start: set[int] = set()
    spans: list[tuple[int, int]] = []
    for k in range(len(bounds) - 1):
        start, end = bounds[k], bounds[k + 1]
        if start in seen_start or start >= end:
            continue
        seen_start.add(start)
        spans.append((start, end))

    fallback_subs = 0
    #: record_index -> the FS_base (body size) of the sub-document it lives
    #: in, so the per-paragraph audit ledger can report each paragraph's
    #: sub-document baseline. Populated for EVERY sub-document below,
    #: including the CB4 short-doc fallback.
    sub_fs_by_index: dict[int, float | None] = {}
    for start, end in spans:
        sub_indices = [
            i
            for i in range(start, end)
            if records[i].kind == "para"
            and i not in toc_indices
            and i not in title_members
        ]
        if not sub_indices:
            continue
        sub_audit: dict[str, Any] = {"range": [start, end]}
        audit["sub_documents"].append(sub_audit)

        # Per-sub-document FS_base is computed and recorded up front (before
        # the CB4 gate can short-circuit) so its value is available for the
        # audit ledger of every sub-document, fallbacks included.
        fs = document_fs_base(records, sub_indices)
        sub_audit["fs_base"] = fs.size_pt
        sub_audit["fs_confidence_high"] = fs.confidence_high
        sub_audit["fs_dominant_ratio"] = round(fs.dominant_ratio, 4)
        for i in sub_indices:
            sub_fs_by_index[i] = fs.size_pt

        baseline_density = _compute_baseline_density(records, sub_indices)

        if _estimate_record_tokens(records, sub_indices) < subdoc_min_tokens:
            sub_audit["fallback"] = "cb4_short_subdoc"
            fallback_subs += 1
            for d in _outline_only_decisions(records, sub_indices, warnings=warnings):
                decisions[d.record_index] = d
            continue

        if not fs.confidence_high:  # CB5 trips per sub-document
            warnings["smart_cb5_low_confidence"] = (
                warnings.get("smart_cb5_low_confidence", 0) + 1
            )

        gate = gate_with_cb1(
            records,
            sub_indices,
            fs_base=fs,
            baseline_density=baseline_density,
            warnings=warnings,
            strong_body=strong_body,
            numbering_veto=numbering_veto,
            caption_veto=caption_veto,
            llm_heading_grants=llm_grants,
            llm_body_vetoes=llm_body_vetoes,
        )
        if gate.cb1_reestimated:  # FS_base + density after re-estimation
            sub_audit["cb1_reestimated_fs"] = gate.cb1_new_fs
            sub_audit["cb1_reestimated_density"] = round(gate.density, 4)
            sub_audit["cb1_reestimated_inter_chars"] = (
                round(gate.cb1_new_inter_chars, 1)
                if gate.cb1_new_inter_chars is not None
                else None
            )
        if gate.cb1_strong_body_recovered:  # CB1 look-ahead spared the trip
            sub_audit["cb1_strong_body_recovered"] = True
        if gate.cb1_graduated_stages:  # CB1 graduated demotion (per-tier)
            sub_audit["cb1_graduated"] = {
                "stages_applied": list(gate.cb1_graduated_stages),
                "demoted_count": gate.cb1_graduated_demoted,
                "ennum_root": gate.cb1_graduated_ennum_root,
                "projected_density": (
                    round(gate.cb1_graduated_density, 4)
                    if gate.cb1_graduated_density is not None
                    else None
                ),
                "projected_inter_chars": (
                    round(gate.cb1_graduated_inter_chars, 1)
                    if gate.cb1_graduated_inter_chars is not None
                    else None
                ),
            }
        if gate.cb1_tripped:
            sub_audit["fallback"] = "cb1_density"
            fallback_subs += 1
            for d in _outline_only_decisions(records, sub_indices, warnings=warnings):
                decisions[d.record_index] = d
            # The fallback must not lose the gate's ledger-only audit rows:
            # veto suppressions and rejected LLM grants are output-neutral
            # and only ever cover non-outline paragraphs, so merging them
            # after the outline-only decisions can never collide with one.
            # ``gate.demoted`` is deliberately NOT merged — it carries
            # ``use_raw_text`` output semantics from the abandoned pass, and
            # merging it would fake a demotion sweep that never shipped.
            _merge_ledger_only(decisions, gate, warnings)
            continue

        ds = gate.decisions
        assign_levels_by_size(ds)
        backfill_top_level(ds, warnings=warnings)
        align_numbering_series(ds)
        anchor_outline_levels(ds, warnings=warnings)
        ds = merge_split_headings(
            ds, records, strong_body=strong_body, warnings=warnings
        )
        demote_strong_body_headings(ds, strong_body=strong_body, warnings=warnings)
        skeleton_audit = correct_numbering_skeleton(ds, warnings=warnings)
        if skeleton_audit:
            # audit rows key on the paragraph HASH, not a transient
            # position into this sub-document's decision list.
            for event in skeleton_audit:
                pos = event.pop("position", None)
                if pos is not None:
                    event["hash"] = _para_hash(ds[pos].text)
            audit["rule_events"].extend(skeleton_audit)
        align_numbering_series(ds, skip_anchored=True)  # smoothing
        # lift unnumbered headings over levels the post-merge sweep
        # vacated — BEFORE nest, so re-nested children land on the corrected
        # parent levels (nest never pulls an already-deeper child up).
        close_unnumbered_level_gaps(ds, warnings=warnings)
        # nest same-size non-MLN numbered lists under their structural
        # parent — AFTER smoothing (else series-align would overwrite it),
        # before clamp.
        nest_dotted_under_clauses(ds, warnings=warnings)
        nest_numbered_under_parent(ds, warnings=warnings)
        nest_family_under_outlined_parent(ds, warnings=warnings)
        clamp_deep_levels(ds, warnings=warnings)

        sub_audit["headings"] = sum(1 for d in ds if d.is_heading)
        for d in ds:
            decisions[d.record_index] = d
            if d.member_indices and not d.is_title_block:
                _register_merge_members(decisions, d, records, warnings)
        # I2 audit trail for recognition-time outline demotions:
        # merged in AFTER the candidate loop so they never reach leveling /
        # anchoring, yet appear in the final decision map + audit ledger.
        # Placeholder demotions count HERE — the single final-adoption point —
        # not inside gate_candidates, which CB1 may run twice per sub-document
        # with the same warnings dict (the abandoned first pass must not
        # count). Only an actually-inserted decision counts.
        for dem in gate.demoted:
            if (
                "placeholder_demoted" in dem.rule_trail
                and dem.record_index not in decisions
            ):
                warnings["smart_placeholder_demotions"] = (
                    warnings.get("smart_placeholder_demotions", 0) + 1
                )
                logger.warning(
                    "[smart_heading] I2: zero-visible-char outline paragraph "
                    "(placeholder) demoted to body"
                )
            decisions.setdefault(dem.record_index, dem)
        # Numbering-veto suppressions and rejected LLM grants: ledger-only
        # treatment — record WHY a would-be candidate became body (and count
        # the grant rejections against the final gate result).
        _merge_ledger_only(decisions, gate, warnings)

    # Sentinel decisions so the I2 retention check can tell a rule-tagged
    # absence from a silent drop: TOC and title-block-member paragraphs are
    # legitimate non-headings. The "toc_removed" tag means "excluded from the
    # heading pipeline" — NOT "dropped from output": some TOC lines are still
    # re-emitted as body (TOC retention), but none is ever a heading.
    for i in toc_indices:
        if i not in decisions:
            sentinel = HeadingDecision(record_index=i, text="")
            sentinel.note("toc_removed")
            decisions[i] = sentinel
    for pos in title_starts:
        for m in decisions[pos].member_indices:
            if m not in decisions:
                sentinel = HeadingDecision(record_index=m, text="")
                sentinel.note("title_block_member")
                decisions[m] = sentinel

    # a 抄送…印发 region whose closer is immediately followed by a valid
    # title block is a confirmed 公文汇编 boundary — force its lines to body.
    # Match against the FULL member set (title_members includes each block's
    # main position): see the member-vs-start note in the demotion helper.
    _demote_confirmed_imprint_regions(
        records,
        decisions,
        imprint_regions,
        title_members,
        warnings,
        skip_indices=toc_indices,
    )

    # Aggregate the FINAL per-record ledger, not provisional CB1 gate passes or
    # scratch look-aheads, so one paragraph contributes exactly once.
    outline_multisentence_spared = sum(
        1 for d in decisions.values() if _OUTLINE_MULTISENTENCE_SPARED in d.rule_trail
    )
    if outline_multisentence_spared:
        warnings["smart_outline_multisentence_spared"] = (
            warnings.get("smart_outline_multisentence_spared", 0)
            + outline_multisentence_spared
        )

    # the full re-judgment ledger — one row per paragraph that any
    # rule touched (hash + rule trail + final level), replayable offline.
    audit["llm_calls"] = llm_calls["n"]
    audit["decisions"] = [
        {
            "hash": _para_hash(d.text),
            # Include a bounded plaintext preview alongside the hash for
            # human-readable auditing (see _AUDIT_SUMMARY_CHARS).
            "summary": get_content_summary(d.text, max_length=_AUDIT_SUMMARY_CHARS),
            # Paragraph font size = the char-weighted MODE off the record
            # (NOT the effective size on the decision), plus the body
            # baseline of the sub-document this paragraph belongs to.
            "font_size_pt": records[d.record_index].font_size_pt,
            "sub_fs_base": sub_fs_by_index.get(d.record_index),
            "rules": list(d.rule_trail),
            "level": d.level,
            "is_heading": d.is_heading,
        }
        for _, d in sorted(decisions.items())
        if d.rule_trail
    ]

    return SmartHeadingResult(
        decisions=decisions,
        toc_indices=toc_indices,
        doc_title=doc_title,
        audit=audit,
        fallback_sub_docs=fallback_subs,
        toc_kept_text=toc_plan.kept_text,
        toc_ellipsis_anchor=toc_plan.ellipsis_anchor,
        toc_kept_lines=toc_plan.kept_lines,
        toc_removed_lines=toc_plan.removed_lines,
        toc_fully_removed_paragraphs=toc_plan.fully_removed_records,
    )
