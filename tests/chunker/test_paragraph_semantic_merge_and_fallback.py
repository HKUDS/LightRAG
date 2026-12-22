"""Regression tests for paragraph-semantic LevelMerge merging and the top-level R fallback."""

import json
from collections.abc import Sequence

import pytest

from lightrag.chunker.paragraph_semantic import (
    _IDEAL_RATIO,
    _glue_heading_only_blocks,
    _is_heading_only,
    _merge_small_blocks,
    chunking_by_paragraph_semantic,
)
from lightrag.exceptions import BlocksSidecarCorruptError
from lightrag.utils import Tokenizer, TokenizerInterface


class _CharTokenizer(TokenizerInterface):
    """1:1 character-to-token mapping — keeps math obvious in assertions."""

    def encode(self, content: str):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _make_tokenizer() -> Tokenizer:
    return Tokenizer(model_name="char", tokenizer=_CharTokenizer())


def _make_block(
    text: str, *, tokenizer: Tokenizer, level: int = 1, blockids: Sequence[str] = ()
) -> dict:
    return {
        "heading": "H",
        "parent_headings": [],
        "level": level,
        "paragraphs": [{"text": text, "is_table": False}],
        "content": text,
        "tokens": len(tokenizer.encode(text)),
        "table_chunk_role": "none",
        "is_title_block": False,
        "blockids": list(blockids),
    }


def _pblock(
    text: str,
    *,
    heading: str,
    parent_headings: list[str],
    level: int,
    tokenizer: Tokenizer,
    role: str = "none",
) -> dict:
    """Block carrying an explicit heading path — for parent-path gate tests."""
    return {
        "heading": heading,
        "parent_headings": list(parent_headings),
        "level": level,
        "paragraphs": [{"text": text, "is_table": False}],
        "content": text,
        "tokens": len(tokenizer.encode(text)),
        "table_chunk_role": role,
    }


@pytest.mark.offline
def test_tail_absorption_rejects_when_separator_pushes_over_cap():
    # Tail absorption joins blocks with ``"\n\n"`` but the original
    # predicate only summed per-block tokens. With cur=99 and tail=1
    # the raw sum equals target_max=100, but the actual joined
    # ``"x"*99 + "\n\n" + "y"*1`` measures 102 tokens — the absorbed
    # block silently overflowed before the fix re-measured the joined
    # content.
    tokenizer = _make_tokenizer()
    blocks = [
        _make_block("x" * 99, tokenizer=tokenizer),
        _make_block("y" * 1, tokenizer=tokenizer),
    ]

    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=100,
        target_ideal=80,
        small_tail_threshold=12,
    )

    assert all(b["tokens"] <= 100 for b in merged), [b["tokens"] for b in merged]


@pytest.mark.offline
def test_tail_absorption_still_fires_when_joined_size_fits():
    # Sanity check: when the joined content (including separators)
    # genuinely fits target_max, absorption still happens. cur=80 +
    # "\n\n" (2 tokens) + tail=1 = 83 ≤ 100.
    tokenizer = _make_tokenizer()
    blocks = [
        _make_block("x" * 80, tokenizer=tokenizer),
        _make_block("y" * 1, tokenizer=tokenizer),
    ]

    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=100,
        target_ideal=80,
        small_tail_threshold=12,
    )

    assert len(merged) == 1
    assert merged[0]["tokens"] == 83
    assert merged[0]["content"] == "x" * 80 + "\n\n" + "y" * 1


@pytest.mark.offline
def test_tail_absorption_preserves_blockids():
    """Tail absorption built its result as a raw dict literal, omitting
    ``blockids`` -- unlike _new_block and _merged_pair, the other two block
    constructors, which both carry it. The absorbed block then reached chunk
    assembly with no provenance at all, so the chunk was emitted without its
    ``sidecar`` (see the end-to-end test below).

    ``is_title_block`` is asserted for schema consistency only: every reader
    goes through _is_pinned -> ``.get``, so its absence was already falsy and
    changed no behaviour. Tail absorption is gated on ``not _is_pinned(cur)``,
    which is why False is the right value.
    """
    tokenizer = _make_tokenizer()
    blocks = [
        _make_block("x" * 80, tokenizer=tokenizer, blockids=["blk-1"]),
        _make_block("y" * 1, tokenizer=tokenizer, blockids=["blk-2"]),
    ]

    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=100,
        target_ideal=80,
        small_tail_threshold=12,
    )

    assert len(merged) == 1
    assert merged[0]["blockids"] == ["blk-1", "blk-2"]
    assert merged[0]["is_title_block"] is False


@pytest.mark.offline
@pytest.mark.parametrize(
    ("stopper_kwargs", "expect_count"),
    [
        pytest.param(None, 1, id="run-to-end"),
        pytest.param({"level": 2}, 2, id="deeper-level-ends-run"),
    ],
)
def test_tail_absorption_unions_multi_block_run_and_dedups(
    stopper_kwargs, expect_count
):
    # A run of more than one absorbed block, where the absorber and the first
    # tail block share a blockid -- exactly what AnchorSplit produces when it
    # slices one blocks.jsonl row into fragments and the last sliver is then
    # tail-absorbed. Exercises the absorption loop across >1 iteration, the
    # _dedup_preserving_order call, and suffix-run boundaries.
    tokenizer = _make_tokenizer()
    blocks = [
        _make_block("x" * 80, tokenizer=tokenizer, blockids=["blk-1"]),
        _make_block("y" * 1, tokenizer=tokenizer, blockids=["blk-1"]),
        _make_block("z" * 1, tokenizer=tokenizer, blockids=["blk-2"]),
    ]
    if stopper_kwargs is not None:
        stopper = _make_block("s" * 80, tokenizer=tokenizer, blockids=["blk-3"])
        stopper.update(stopper_kwargs)
        blocks.append(stopper)

    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=100,
        target_ideal=80,
        small_tail_threshold=12,
    )

    assert len(merged) == expect_count
    assert merged[0]["content"] == "x" * 80 + "\n\n" + "y" + "\n\n" + "z"
    assert merged[0]["blockids"] == ["blk-1", "blk-2"]


@pytest.mark.offline
def test_tail_absorbed_chunk_still_emits_sidecar(tmp_path):
    # The user-visible half of the same defect, through the public entry point:
    # a chunk built by tail absorption carried no "sidecar" key at all -- the
    # ABSORBER's own blockid was lost too, not just the absorbed tail's. P is
    # the only strategy that emits its own sidecars (the pipeline never sets
    # sidecar_backfill_eligible for it, because P chunks carry no _source_span),
    # so nothing downstream repairs this.
    #
    # Sizes are derived from _IDEAL_RATIO so a future ratio change cannot
    # silently move this onto the _merged_pair path, which unions blockids
    # correctly and would let the test pass while covering nothing: the
    # absorber must stay at-or-above IDEAL to reach tail absorption at all.
    target_max = 1000
    ideal = int(target_max * _IDEAL_RATIO)
    rows = [
        {
            "blockid": "blk-1",
            "type": "content",
            "level": 1,
            "heading": "A",
            "parent_headings": [],
            "content": "# A\n\n" + "x" * (ideal + 100),
        },
        {
            "blockid": "blk-2",
            "type": "content",
            "level": 1,
            "heading": "A",
            "parent_headings": [],
            "content": "# A\n\n" + "y" * 5,
        },
    ]
    blocks_path = tmp_path / "doc.blocks.jsonl"
    blocks_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    chunks = chunking_by_paragraph_semantic(
        _make_tokenizer(),
        "",
        target_max,
        blocks_path=str(blocks_path),
    )

    assert len(chunks) == 1
    assert chunks[0]["sidecar"] == {
        "type": "block",
        "id": "blk-1",
        "refs": [{"type": "block", "id": "blk-1"}, {"type": "block", "id": "blk-2"}],
    }


@pytest.mark.offline
def test_phase_a_merges_same_parent_path_siblings():
    # True siblings under one parent (identical parent_headings) merge.
    tokenizer = _make_tokenizer()
    blocks = [
        _pblock(
            "a" * 40,
            heading="2.4.1",
            parent_headings=["2", "2.4"],
            level=3,
            tokenizer=tokenizer,
        ),
        _pblock(
            "b" * 40,
            heading="2.4.2",
            parent_headings=["2", "2.4"],
            level=3,
            tokenizer=tokenizer,
        ),
    ]
    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=200,
        target_ideal=150,
        small_tail_threshold=12,
    )
    assert len(merged) == 1


@pytest.mark.offline
def test_phase_a_keeps_different_parent_path_siblings_separate():
    # Same level but different parents (2.4.x vs 2.5.x) must NOT merge —
    # the anti-cross-topic-pollution guarantee (§9.1 #4).
    tokenizer = _make_tokenizer()
    blocks = [
        _pblock(
            "a" * 40,
            heading="2.4.1",
            parent_headings=["2", "2.4"],
            level=3,
            tokenizer=tokenizer,
        ),
        _pblock(
            "b" * 40,
            heading="2.5.1",
            parent_headings=["2", "2.5"],
            level=3,
            tokenizer=tokenizer,
        ),
    ]
    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=200,
        target_ideal=150,
        small_tail_threshold=12,
    )
    assert len(merged) == 2


@pytest.mark.offline
@pytest.mark.parametrize("heading", ["2.4", "2.4 [part 2]"])
def test_phase_b_shallow_absorbs_descendant_deeper(heading):
    # Cross-level absorption is allowed when the deep block is nested under the
    # shallow one, even if its original heading ends in a literal part label.
    tokenizer = _make_tokenizer()
    blocks = [
        _pblock(
            "a" * 40,
            heading=heading,
            parent_headings=["2"],
            level=2,
            tokenizer=tokenizer,
        ),
        _pblock(
            "b" * 40,
            heading="2.4.1",
            parent_headings=["2", heading],
            level=3,
            tokenizer=tokenizer,
        ),
    ]
    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=200,
        target_ideal=150,
        small_tail_threshold=12,
    )
    assert len(merged) == 1


@pytest.mark.offline
@pytest.mark.parametrize("heading", ["2.4", "[Part 2]"])
def test_phase_b_refuses_nondescendant_deeper(heading):
    # Stripping a literal "[Part 2]" would leave only the common ancestor
    # "2", allowing a different branch's child to be absorbed.
    tokenizer = _make_tokenizer()
    blocks = [
        _pblock(
            "a" * 40,
            heading=heading,
            parent_headings=["2"],
            level=2,
            tokenizer=tokenizer,
        ),
        _pblock(
            "b" * 40,
            heading="2.5.1",
            parent_headings=["2", "2.5"],
            level=3,
            tokenizer=tokenizer,
        ),
    ]
    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=200,
        target_ideal=150,
        small_tail_threshold=12,
    )
    assert len(merged) == 2


@pytest.mark.offline
def test_tail_absorption_stops_at_divergent_parent_path():
    # A saturated block absorbs the same-parent sliver that follows but stops
    # the run at the first block whose parent path diverges.
    tokenizer = _make_tokenizer()
    blocks = [
        _pblock(
            "a" * 160,
            heading="2.4.1",
            parent_headings=["2", "2.4"],
            level=3,
            tokenizer=tokenizer,
        ),
        _pblock(
            "b" * 5,
            heading="2.4.2",
            parent_headings=["2", "2.4"],
            level=3,
            tokenizer=tokenizer,
        ),
        _pblock(
            "c" * 5,
            heading="2.5.1",
            parent_headings=["2", "2.5"],
            level=3,
            tokenizer=tokenizer,
        ),
    ]
    merged = _merge_small_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=200,
        target_ideal=150,
        small_tail_threshold=50,
    )
    assert len(merged) == 2
    assert "b" * 5 in merged[0]["content"]  # same-parent sliver absorbed
    assert merged[1]["content"] == "c" * 5  # divergent-parent block untouched


@pytest.mark.offline
def test_paragraph_semantic_fallback_passes_configured_recursive_overlap(monkeypatch):
    # When ``blocks_path`` is missing, paragraph-semantic chunking
    # delegates to ``chunking_by_recursive_character``. P now permits
    # overlap for long text under one JSONL row, so the fallback must
    # pass through the configured overlap rather than forcing zero.
    captured: dict[str, object] = {}

    def fake_chunker(
        tokenizer,
        content,
        chunk_token_size: int = 1200,
        *,
        chunk_overlap_token_size: int = 100,
        separators=None,
    ):
        captured["chunk_overlap_token_size"] = chunk_overlap_token_size
        captured["chunk_token_size"] = chunk_token_size
        return [
            {
                "tokens": len(tokenizer.encode(content)),
                "content": content,
                "chunk_order_index": 0,
            }
        ]

    import lightrag.chunker.recursive_character as rc_mod

    monkeypatch.setattr(rc_mod, "chunking_by_recursive_character", fake_chunker)

    tokenizer = _make_tokenizer()
    chunking_by_paragraph_semantic(
        tokenizer,
        "fallback corpus",
        chunk_token_size=500,
        blocks_path=None,
        chunk_overlap_token_size=37,
    )

    assert captured.get("chunk_overlap_token_size") == 37, (
        "P→R fallback must pass the configured chunk_overlap_token_size"
    )
    assert captured.get("chunk_token_size") == 500


@pytest.mark.offline
def test_paragraph_semantic_fails_when_blocks_jsonl_is_not_utf8(tmp_path):
    # A sidecar that exists but does not decode is damaged, not absent. It
    # must fail the document rather than take the missing-sidecar P→R
    # fallback: that fallback is recorded nowhere, so the document would be
    # indexed without its structure and nobody would know.
    corrupt = tmp_path / "doc.blocks.jsonl"
    # A valid first row proves the failure is caught mid-file as well.
    corrupt.write_bytes(
        json.dumps({"type": "content", "content": "ok"}).encode() + b"\n\xff\xfe\n"
    )

    with pytest.raises(BlocksSidecarCorruptError) as excinfo:
        chunking_by_paragraph_semantic(
            _make_tokenizer(),
            "First paragraph.\n\nSecond paragraph.",
            40,
            blocks_path=str(corrupt),
        )

    assert excinfo.value.blocks_path == str(corrupt)
    assert "invalid UTF-8" in str(excinfo.value)
    assert "upload it again" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, UnicodeDecodeError)


_INVALID_CONTENT_FIELDS = {
    "missing": {},
    **{
        name: {"content": value}
        for name, value in (
            ("null", None),
            ("false", False),
            ("empty-list", []),
            ("list", ["text"]),
        )
    },
}


# Every invalid value goes through one ``isinstance(content, str)`` check:
# all of them as the only content row, and one between valid rows.
@pytest.mark.offline
@pytest.mark.parametrize(
    ("content_fields", "partial"),
    [
        pytest.param(fields, False, id=f"{name}-False")
        for name, fields in _INVALID_CONTENT_FIELDS.items()
    ]
    + [pytest.param({"content": None}, True, id="null-True")],
)
def test_paragraph_semantic_rejects_invalid_content_row(
    tmp_path, content_fields, partial, lightrag_log_records
):
    rows = [{"type": "meta"}]
    if partial:
        rows.append({"type": "content", "content": "Alpha section."})
    rows.append({"type": "content", **content_fields})
    if partial:
        rows.append({"type": "content", "content": "Gamma section."})
    blocks_path = tmp_path / "doc.blocks.jsonl"
    blocks_path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    with pytest.raises(BlocksSidecarCorruptError, match="content.*string") as excinfo:
        chunking_by_paragraph_semantic(
            _make_tokenizer(),
            "Alpha section.\n\nBeta section.\n\nGamma section.",
            100,
            blocks_path=str(blocks_path),
        )

    assert excinfo.value.blocks_path == str(blocks_path)
    assert excinfo.value.line_number == (3 if partial else 2)
    assert "upload it again" in str(excinfo.value)
    assert not [r for r in lightrag_log_records if "falling back" in r.getMessage()]


@pytest.mark.offline
@pytest.mark.parametrize("corrupt_row", [0, 2])
def test_paragraph_semantic_fails_for_partially_malformed_jsonl(
    tmp_path, corrupt_row, lightrag_log_records
):
    paragraphs = ["Alpha section.", "Beta section.", "Gamma section."]
    rows = [
        json.dumps({"type": "content", "blockid": f"blk-{i}", "content": text})
        for i, text in enumerate(paragraphs)
    ]
    # A truncated row must invalidate the whole sidecar, even when other
    # content rows can be read. Keeping only those rows loses source text.
    rows[corrupt_row] = rows[corrupt_row][:-1]
    blocks_path = tmp_path / "doc.blocks.jsonl"
    # A leading meta row and a blank line: the reported line number is the
    # file's own, not an index into the content rows.
    blocks_path.write_text(
        json.dumps({"type": "meta"}) + "\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(BlocksSidecarCorruptError) as excinfo:
        chunking_by_paragraph_semantic(
            _make_tokenizer(),
            "\n\n".join(paragraphs),
            30,
            blocks_path=str(blocks_path),
        )

    assert excinfo.value.line_number == corrupt_row + 3
    assert f"at line {corrupt_row + 3}" in str(excinfo.value)
    assert "upload it again" in str(excinfo.value)
    # No fallback ran: the P→R path always logs a warning.
    assert not [r for r in lightrag_log_records if "falling back" in r.getMessage()]


@pytest.mark.offline
def test_paragraph_semantic_still_falls_back_when_blocks_jsonl_is_missing(tmp_path):
    # The fail-fast above is for a damaged sidecar only. A document that never
    # had one keeps the documented P→R degradation.
    tokenizer = _make_tokenizer()
    content = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

    chunks = chunking_by_paragraph_semantic(
        tokenizer, content, 40, blocks_path=str(tmp_path / "missing.blocks.jsonl")
    )

    assert chunks
    assert chunks == chunking_by_paragraph_semantic(tokenizer, content, 40)


@pytest.mark.offline
def test_valid_jsonl_keeps_structured_chunks_with_blank_and_metadata_rows(tmp_path):
    content = "# Topic\nStructured paragraph."
    row = {
        "type": "content",
        "blockid": "blk-topic",
        "heading": "Topic",
        "level": 2,
        "parent_headings": ["Parent"],
        "content": content,
    }
    blocks_path = tmp_path / "doc.blocks.jsonl"
    blocks_path.write_text(
        json.dumps({"type": "meta", "doc_title": "Document"})
        + "\n\n"
        + json.dumps({"type": "content", "content": ""})
        + "\n"
        + json.dumps(row)
        + "\n \t\n",
        encoding="utf-8",
    )

    chunks = chunking_by_paragraph_semantic(
        _make_tokenizer(), content, 100, blocks_path=str(blocks_path)
    )

    assert len(chunks) == 1
    assert chunks[0]["content"] == content
    assert chunks[0]["heading"] == {
        "heading": "Topic",
        "level": 2,
        "parent_headings": ["Parent"],
    }
    assert chunks[0]["sidecar"] == {
        "type": "block",
        "id": "blk-topic",
        "refs": [{"type": "block", "id": "blk-topic"}],
    }


# ---------------------------------------------------------------------------
# HeadingGlue — body-less heading glue (forward into child / backward into prev).
# ---------------------------------------------------------------------------


def _hblock(
    content: str,
    *,
    heading: str,
    level: int,
    tokenizer: Tokenizer,
    table_chunk_role: str = "none",
) -> dict:
    """Build a block whose ``content`` keeps the markdown heading line(s).

    Unlike ``_make_block`` (heading-less ``content``), heading-only detection
    needs the ``#``-prefixed heading line preserved verbatim in ``content``.
    """
    return {
        "heading": heading,
        "parent_headings": [],
        "level": level,
        "paragraphs": [
            {"text": line, "is_table": False}
            for line in content.split("\n")
            if line.strip()
        ],
        "content": content,
        "tokens": len(tokenizer.encode(content)),
        "table_chunk_role": table_chunk_role,
        "blockids": [],
    }


@pytest.mark.offline
def test_is_heading_only_detection():
    tokenizer = _make_tokenizer()
    assert _is_heading_only(
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer)
    )
    # A glued accumulation of bare headings is still heading-only.
    assert _is_heading_only(
        _hblock("## 2.4\n\n### 2.4.1", heading="2.4", level=2, tokenizer=tokenizer)
    )
    # Heading + body is NOT heading-only.
    assert not _is_heading_only(
        _hblock("## 2.3\nbody text", heading="2.3", level=2, tokenizer=tokenizer)
    )
    # Preamble (no heading) is excluded by the heading guard.
    assert not _is_heading_only(
        _hblock("preamble text", heading="", level=1, tokenizer=tokenizer)
    )


@pytest.mark.offline
@pytest.mark.parametrize(
    ("heading", "parents"),
    # A recorded path is compared verbatim: a heading that literally ends in
    # "[part 2]" is not stripped like a generated split suffix.
    [("2.4", []), ("2.4 [part 2]", ["2.4 [part 2]"])],
)
def test_heading_only_glues_forward_into_deeper_child(heading, parents):
    # `## 2.4` (heading-only) must bond with its deeper child `### 2.4.1`,
    # NOT get appended to the previous same-level block `## 2.3`.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.3\n" + "a" * 40, heading="2.3", level=2, tokenizer=tokenizer),
        _hblock(f"## {heading}", heading=heading, level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + "b" * 40, heading="2.4.1", level=3, tokenizer=tokenizer
        ),
    ]

    blocks[2]["parent_headings"] = parents
    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )

    assert len(out) == 2
    # 2.3 stays untouched — the lone heading was NOT glued onto its tail.
    assert out[0]["heading"] == "2.3"
    assert "## 2.4" not in out[0]["content"]
    # The bonded group keeps the shallower parent identity (2.4 / level 2)
    # but carries the child content.
    assert out[1]["heading"] == heading
    assert out[1]["level"] == 2
    assert f"## {heading}" in out[1]["content"]
    assert "### 2.4.1" in out[1]["content"]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("child_parents", "should_glue"), [([], True), (["Other"], False)]
)
def test_heading_only_glue_through_chunker_with_anchor_split_child(
    tmp_path, child_parents, should_glue
):
    # A sidecar without parent_headings: AnchorSplit gives the child's later
    # fragments the partial path ["Child"], which must not stop the glued
    # `## Parent` + `### Child` headings from bonding with the child's body.
    # A recorded path naming another section still vetoes the glue.
    rows = [
        ("Peer", 2, "## Peer\nshort", []),
        ("Parent", 2, "## Parent", []),
        ("Child", 3, "### Child\n" + "x" * 75 + "\n\n" + "y" * 75, child_parents),
    ]
    blocks_path = tmp_path / "doc.blocks.jsonl"
    blocks_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "type": "content",
                    "blockid": heading,
                    "heading": heading,
                    "level": level,
                    "parent_headings": parents,
                    "content": content,
                }
            )
            for heading, level, content, parents in rows
        ),
        encoding="utf-8",
    )

    chunks = chunking_by_paragraph_semantic(
        _make_tokenizer(),
        "",
        100,
        blocks_path=str(blocks_path),
        chunk_overlap_token_size=0,
    )

    glued = "## Parent\n\n### Child\n\n" + "x" * 75
    if should_glue:
        assert [c["content"] for c in chunks][:2] == ["## Peer\nshort", glued]
    else:
        assert all(glued not in c["content"] for c in chunks)


@pytest.mark.offline
def test_heading_only_glue_respects_target_max_when_child_near_cap():
    # The child fits target_max on its own, but prepending the heading-only
    # parent line would tip the bonded block over the hard cap. The pre-pass
    # must re-split so every emitted piece stays within target_max, while the
    # parent heading still rides with the first piece (never detached).
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + "b" * 86, heading="2.4.1", level=3, tokenizer=tokenizer
        ),
    ]
    # child alone = 10 + 86 = 96 ≤ 100; bonded = 6 + 2 + 96 = 104 > 100.
    assert blocks[1]["tokens"] <= 100

    out = _glue_heading_only_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=100,
        target_ideal=75,
        chunk_overlap_token_size=0,
    )

    assert len(out) >= 2
    assert all(b["tokens"] <= 100 for b in out), [b["tokens"] for b in out]
    # Parent heading is not detached — it leads the first emitted piece.
    assert "## 2.4" in out[0]["content"]


@pytest.mark.offline
def test_heading_only_cap_split_does_not_orphan_when_body_has_no_anchor():
    # Regression: child is near the cap and its body is ONE long paragraph
    # (> _MAX_ANCHOR_CANDIDATE_LENGTH chars), so the only anchor candidate in
    # the glued block is the child heading at index 1. The naive
    # split-the-whole-block path sliced off `[## 2.4]` alone — a heading-only
    # orphan that LevelMerge then re-absorbs backward, recreating the separation.
    # The prefix-aware re-split must keep the heading with real body content.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + "b" * 110, heading="2.4.1", level=3, tokenizer=tokenizer
        ),
    ]
    # child alone = 10 + 110 = 120 (near cap); bonded = 6 + 2 + 120 = 128 > 120.
    assert blocks[1]["tokens"] <= 120

    out = _glue_heading_only_blocks(
        blocks,
        tokenizer=tokenizer,
        target_max=120,
        target_ideal=90,
        chunk_overlap_token_size=0,
    )

    assert all(b["tokens"] <= 120 for b in out), [b["tokens"] for b in out]
    # No piece is a heading-only orphan.
    assert not any(_is_heading_only(b) for b in out)
    # The heading lines ride with real body content in the first piece.
    assert "## 2.4" in out[0]["content"]
    assert "### 2.4.1" in out[0]["content"]
    assert "b" in out[0]["content"]


@pytest.mark.offline
def test_heading_only_cap_split_does_not_shrink_later_body_chunks():
    # When a glued block must be re-split, only the FIRST piece carries the
    # heading prefix. The body must split at the FULL target_max so later
    # body-only chunks keep the full budget; only the first piece reserves room
    # for the prefix. (Earlier code split the whole body at the reduced budget,
    # over-fragmenting every later chunk to the leftover first-chunk budget.)
    tokenizer = _make_tokenizer()
    # Large heading prefix -> a small leftover budget if wrongly applied to all.
    parent = "## " + "P" * 47  # 50 tokens
    body = "\n".join("y" * 28 for _ in range(6))
    blocks = [
        _hblock(parent, heading="P", level=2, tokenizer=tokenizer),
        _hblock("### c\n" + body, heading="c", level=3, tokenizer=tokenizer),
    ]
    target_max = 100
    # prefix = "## P*47" + "### c" = 50 + 1 + 5 = 56 tokens; sep = 1.
    reduced_max = target_max - 56 - 1  # = 43, the over-shrunk budget to beat.

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=target_max, target_ideal=75
    )

    # Cap still honoured everywhere.
    assert all(b["tokens"] <= target_max for b in out), [b["tokens"] for b in out]
    # The prefix rides with the first piece.
    assert out[0]["content"].startswith(parent)
    # Body-only pieces (everything after the first) keep the FULL budget — at
    # least one exceeds the reduced prefix budget, proving they were not shrunk.
    assert max(b["tokens"] for b in out[1:]) > reduced_max, [
        b["tokens"] for b in out[1:]
    ]


@pytest.mark.offline
def test_heading_only_cap_split_handles_prefix_larger_than_cap():
    # Degenerate: the heading prefix alone exceeds target_max (a very long
    # title, or a tiny chunk_token_size). There is no room to keep it whole, so
    # the fused heading+body paragraph is itself character-split — every emitted
    # piece must still honour the hard cap (no over-cap chunk escapes).
    tokenizer = _make_tokenizer()
    parent = "## " + "P" * 40  # 43 tokens, alone already > target_max below
    blocks = [
        _hblock(parent, heading="P", level=2, tokenizer=tokenizer),
        _hblock("### c\n" + "y" * 20, heading="c", level=3, tokenizer=tokenizer),
    ]
    target_max = 30

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=target_max, target_ideal=22
    )

    # The hard cap is enforced on every piece (the buggy path emitted a ~51-token
    # chunk because reduced_max clamped to 1 and the prefix was prepended whole).
    assert all(b["tokens"] <= target_max for b in out), [b["tokens"] for b in out]
    # Content is not dropped: heading text and body both survive across pieces.
    joined = "".join(b["content"] for b in out)
    assert "P" in joined and "y" in joined


@pytest.mark.offline
def test_heading_only_chain_collapses_to_shallowest_identity():
    # `# 2` -> `## 2.4` -> `### 2.4.1` (body) collapses into one block whose
    # identity is the shallowest heading (level 1).
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("# 2", heading="2", level=1, tokenizer=tokenizer),
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + "c" * 30, heading="2.4.1", level=3, tokenizer=tokenizer
        ),
    ]

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )

    assert len(out) == 1
    assert out[0]["heading"] == "2"
    assert out[0]["level"] == 1
    content = out[0]["content"]
    assert "# 2" in content and "## 2.4" in content and "### 2.4.1" in content


@pytest.mark.offline
def test_heading_only_no_glue_when_next_not_deeper():
    # Next block is same level -> no forced forward glue; left for LevelMerge.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock("## 2.5\nbody", heading="2.5", level=2, tokenizer=tokenizer),
    ]

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )

    assert len(out) == 2


@pytest.mark.offline
def test_heading_only_no_glue_into_middle_or_last_table_slice():
    # A deeper next block that is a `middle`/`last` table slice must not absorb
    # the heading-only block (only `none` and `first` are glue targets — see
    # test_heading_only_glues_into_first_table_slice for the `first` case).
    tokenizer = _make_tokenizer()
    for role in ("middle", "last"):
        blocks = [
            _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
            _hblock(
                '<table id="t" format="json">[[1]]</table>',
                heading="2.4.1",
                level=3,
                tokenizer=tokenizer,
                table_chunk_role=role,
            ),
        ]

        out = _glue_heading_only_blocks(
            blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
        )

        assert len(out) == 2, role


@pytest.mark.offline
def test_heading_only_group_stays_separate_when_prev_is_saturated():
    # Rule 1 end-to-end: `## 2.3` already reached target_ideal AND the bonded
    # `2.4 + 2.4.1` group exceeds small_tail_threshold, so neither peer merging
    # nor tail absorption pulls it backward — it stays its own chunk, with 2.4
    # bonded to 2.4.1 (not to 2.3). (A group below small_tail_threshold could
    # still be tail-absorbed into a saturated 2.3, which is acceptable since it
    # would carry 2.4.1 along.)
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.3\n" + "a" * 200, heading="2.3", level=2, tokenizer=tokenizer),
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + "b" * 40, heading="2.4.1", level=3, tokenizer=tokenizer
        ),
    ]

    glued = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )
    final = _merge_small_blocks(
        glued,
        tokenizer=tokenizer,
        target_max=2000,
        target_ideal=150,
        small_tail_threshold=12,
    )

    assert len(final) == 2
    assert "## 2.4" not in final[0]["content"]
    assert "## 2.4" in final[1]["content"] and "### 2.4.1" in final[1]["content"]


@pytest.mark.offline
def test_heading_only_group_backfills_into_unsaturated_prev():
    # Rule 2 end-to-end: when `## 2.3` is still below target_ideal and the
    # join fits target_max, LevelMerge packs 2.3 + 2.4 + 2.4.1 into one chunk.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.3\n" + "a" * 40, heading="2.3", level=2, tokenizer=tokenizer),
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + "b" * 40, heading="2.4.1", level=3, tokenizer=tokenizer
        ),
    ]

    glued = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )
    final = _merge_small_blocks(
        glued,
        tokenizer=tokenizer,
        target_max=200,
        target_ideal=150,
        small_tail_threshold=12,
    )

    assert len(final) == 1
    content = final[0]["content"]
    assert "## 2.3" in content
    assert "## 2.4" in content
    assert "### 2.4.1" in content


@pytest.mark.offline
def test_heading_only_not_glued_into_deeper_prev():
    # `## 2.4` (L2) has no deeper child after it; its previous block is the
    # DEEPER `### 2.3.9` (L3). It must NOT be pulled backward into that deeper
    # block — absorbing a shallower heading into a deeper chunk would invert the
    # hierarchy. It stays separate, left for LevelMerge.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock(
            "### 2.3.9\n" + "a" * 40, heading="2.3.9", level=3, tokenizer=tokenizer
        ),
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
    ]

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )

    assert len(out) == 2
    assert out[0]["heading"] == "2.3.9"
    assert "## 2.4" not in out[0]["content"]
    assert out[1]["heading"] == "2.4"


@pytest.mark.offline
def test_heading_only_not_glued_into_same_level_prev():
    # The previous block `## 2.3` is the SAME level (a sibling), not deeper, so
    # the body-less `## 2.4` is not glued backward into it — that is the original
    # mis-merge. It stays standalone for LevelMerge to handle.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.3\n" + "a" * 40, heading="2.3", level=2, tokenizer=tokenizer),
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
    ]

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )

    assert len(out) == 2
    assert "## 2.4" not in out[0]["content"]
    assert out[1]["heading"] == "2.4"


_TABLE_FIRST = '<table id="t" format="json">[["a","b"],["c","d"]]</table>'


@pytest.mark.offline
def test_heading_only_glues_into_first_table_slice():
    # The deeper child's first emitted block is the "first" slice of a split
    # table (its body is an oversized table). The pre-pass must glue the
    # body-less `## 2.4` into it AND keep the "first" role so LevelMerge still
    # cannot absorb it backward.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + _TABLE_FIRST,
            heading="2.4.1",
            level=3,
            tokenizer=tokenizer,
            table_chunk_role="first",
        ),
    ]

    out = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )

    assert len(out) == 1
    assert "## 2.4" in out[0]["content"]
    assert "### 2.4.1" in out[0]["content"]
    assert _TABLE_FIRST in out[0]["content"]
    # "first" role preserved so LevelMerge keeps the table boundary protected.
    assert out[0]["table_chunk_role"] == "first"


@pytest.mark.offline
def test_heading_only_with_first_table_child_not_separated_by_stage_d():
    # End-to-end: `## 2.4` whose child starts with a "first" table slice must
    # NOT be left on `## 2.3`. After the glue keeps the merged block "first",
    # LevelMerge cannot pull it backward into the previous sibling.
    tokenizer = _make_tokenizer()
    blocks = [
        _hblock("## 2.3\n" + "a" * 40, heading="2.3", level=2, tokenizer=tokenizer),
        _hblock("## 2.4", heading="2.4", level=2, tokenizer=tokenizer),
        _hblock(
            "### 2.4.1\n" + _TABLE_FIRST,
            heading="2.4.1",
            level=3,
            tokenizer=tokenizer,
            table_chunk_role="first",
        ),
    ]

    glued = _glue_heading_only_blocks(
        blocks, tokenizer=tokenizer, target_max=10000, target_ideal=7500
    )
    final = _merge_small_blocks(
        glued,
        tokenizer=tokenizer,
        target_max=10000,
        target_ideal=150,
        small_tail_threshold=12,
    )

    # `## 2.4` rides with its table child, never glued onto `## 2.3`.
    chunk_23 = next(b for b in final if b["content"].startswith("## 2.3"))
    assert "## 2.4" not in chunk_23["content"]
    chunk_with_table = next(b for b in final if _TABLE_FIRST in b["content"])
    assert "## 2.4" in chunk_with_table["content"]
    assert "### 2.4.1" in chunk_with_table["content"]
