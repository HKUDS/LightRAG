"""Offline revision-recompute benchmark tool (F/R measured, P paper-derived).

New-module red: the tool module did not exist before this change, so the
first run of this file fails at import (ModuleNotFoundError) -- the
legitimate red for a new module. The ratio assertions themselves are
CHARACTERIZATION of the unchanged chunkers: they mirror the boundary
stability fixture and metric (eight 150-token paragraphs, a 30-token head
insertion, byte-identical reuse, token-weighted recompute fraction) and are
green once the tool exists. Their ability to fail is proven by
break-then-restore (swap the R measurement to F in the ratio setup), never
by "missing on main".

The tool is pure chunking + hashing: no LLM, no network, no storage. The
CLI test drives ``main(argv)`` with the production tiktoken tokenizer, whose
encoding loads from the offline cache.
"""

from __future__ import annotations

import json

import pytest

from lightrag.tools.revision_recompute import main, measure_revision_recompute
from lightrag.utils import Tokenizer, TokenizerInterface, compute_mdhash_id

pytestmark = pytest.mark.offline

# Explicit non-default targets, overlap 0: the chunkers default to 1200
# tokens with 100 overlap, which would produce different chunk counts here.
_R_TARGET = 200
_F_TARGET = 300
_PARAGRAPH_TOKENS = 150
_INSERTED_TOKENS = 30
_PARAGRAPH_COUNT = 8

# The unit/mapping label the JSON report must carry verbatim: the fraction
# counts chunk TEXT, which maps to extraction-cache misses in LightRAG
# today (the extraction cache key hashes the chunk text); embedding reuse
# is not implemented, so no embedding saving is claimed.
_METRIC_LABEL = (
    "chunk-text recompute fraction (-> extraction-cache miss fraction in "
    "LightRAG today); embedding reuse not implemented"
)


class _CharTokenizer(TokenizerInterface):
    """One character is one token, so the fixture sizes below are exact."""

    def encode(self, content: str) -> list[int]:
        return [ord(char) for char in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def _tokenizer() -> Tokenizer:
    return Tokenizer("char-tokenizer", _CharTokenizer())


def _paragraph(index: int) -> str:
    """A distinct, exactly ``_PARAGRAPH_TOKENS``-token paragraph."""
    body = f"Paragraph {index:02d} " + "x" * _PARAGRAPH_TOKENS
    return body[:_PARAGRAPH_TOKENS]


def _revision_pair() -> tuple[str, str]:
    """Old/new texts: a 30-token sentence prepended to paragraph 1."""
    paragraphs = [_paragraph(index) for index in range(1, _PARAGRAPH_COUNT + 1)]
    old = "\n\n".join(paragraphs)
    insertion = "Revision note: " + "z" * 15
    assert len(insertion) == _INSERTED_TOKENS
    new = "\n\n".join([insertion + paragraphs[0], *paragraphs[1:]])
    return old, new


@pytest.mark.parametrize(("chunker", "size"), [("F", _F_TARGET), ("R", _R_TARGET)])
def test_no_edit_control_recomputes_nothing(chunker: str, size: int) -> None:
    old, _ = _revision_pair()
    report = measure_revision_recompute(
        _tokenizer(), old, old, size, chunker=chunker, chunk_overlap_token_size=0
    )
    # A control that chunked nothing would also report 0.0; prove the
    # document really was chunked and every chunk matched itself.
    assert report["new_chunk_count"] > 0
    assert report["recompute_fraction"] == 0.0
    assert report["recomputed_tokens"] == 0
    assert report["reused_chunk_count"] == report["new_chunk_count"]


def test_synthetic_revision_drifts_fully_under_f_and_locally_under_r() -> None:
    tokenizer = _tokenizer()
    old, new = _revision_pair()

    r_report = measure_revision_recompute(
        tokenizer, old, new, _R_TARGET, chunker="R", chunk_overlap_token_size=0
    )
    f_report = measure_revision_recompute(
        tokenizer, old, new, _F_TARGET, chunker="F", chunk_overlap_token_size=0
    )

    # R@200: one chunk per paragraph; the seven unchanged paragraphs keep
    # byte-identical chunks, only the edited paragraph recomputes.
    assert r_report["old_chunk_tokens"] == [_PARAGRAPH_TOKENS] * _PARAGRAPH_COUNT
    assert r_report["new_chunk_tokens"] == [_PARAGRAPH_TOKENS + _INSERTED_TOKENS] + [
        _PARAGRAPH_TOKENS
    ] * (_PARAGRAPH_COUNT - 1)
    assert r_report["reused_chunk_count"] == 7
    assert r_report["reused_tokens"] == 1050
    assert r_report["new_total_tokens"] == 1230
    assert r_report["recompute_fraction"] == pytest.approx(180 / 1230)
    # Chunk ids are the pipeline's content hashes: a join key into storage.
    assert r_report["recomputed_chunk_ids_sample"] == [
        compute_mdhash_id(new.split("\n\n")[0], prefix="chunk-")
    ]

    # F@300: absolute-position windows all shift; nothing survives verbatim.
    # The 157/172 tails are the chunker's small-tail rebalance, not a defect.
    assert f_report["old_chunk_tokens"] == [300, 300, 300, 157, 157]
    assert f_report["new_chunk_tokens"] == [300, 300, 300, 172, 172]
    assert f_report["reused_chunk_count"] == 0
    assert f_report["reused_tokens"] == 0
    assert f_report["new_total_tokens"] == 1244
    assert f_report["recompute_fraction"] == pytest.approx(1.0)
    assert f_report["recompute_fraction"] > r_report["recompute_fraction"]

    # The report carries the unit/mapping label and the configuration used.
    assert r_report["metric"] == _METRIC_LABEL
    assert r_report["chunker"] == "R"
    assert r_report["chunk_token_size"] == _R_TARGET
    assert r_report["chunk_overlap_token_size"] == 0
    assert r_report["tokenizer_model"] == "char-tokenizer"
    assert any("paper-derived" in note for note in r_report["notes"])


def test_empty_new_version_reports_zero_fraction() -> None:
    old, _ = _revision_pair()
    report = measure_revision_recompute(
        _tokenizer(), old, "", _R_TARGET, chunker="R", chunk_overlap_token_size=0
    )
    assert report["new_chunk_count"] == 0
    assert report["new_total_tokens"] == 0
    assert report["recompute_fraction"] == 0.0


@pytest.mark.parametrize("chunker", ["P", "V"])
def test_unmeasurable_chunkers_are_rejected(chunker: str, tmp_path, capsys) -> None:
    old, new = _revision_pair()
    old_path = tmp_path / "old.txt"
    new_path = tmp_path / "new.txt"
    old_path.write_text(old, encoding="utf-8")
    new_path.write_text(new, encoding="utf-8")

    # CLI: exit 2 with an explanation, never a silent fallback reported as P.
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "--old",
                str(old_path),
                "--new",
                str(new_path),
                "--chunker",
                chunker,
            ]
        )
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "sidecar" in stderr
    assert "paper-derived" in stderr

    # Core: the same refusal for direct SDK callers.
    with pytest.raises(ValueError, match="paper-derived"):
        measure_revision_recompute(
            _tokenizer(),
            old,
            new,
            _R_TARGET,
            chunker=chunker,
            chunk_overlap_token_size=0,
        )


def test_cli_prints_json_report_with_metric_label(
    tmp_path, capsys, monkeypatch
) -> None:
    monkeypatch.delenv("TIKTOKEN_MODEL_NAME", raising=False)
    old, _ = _revision_pair()
    old_path = tmp_path / "old.txt"
    new_path = tmp_path / "new.txt"
    old_path.write_text(old, encoding="utf-8")
    # No-edit control: fraction exactly 0 under ANY tokenizer, so the CLI
    # assertion does not depend on tiktoken's counts for the fixture.
    new_path.write_text(old, encoding="utf-8")

    code = main(
        [
            "--old",
            str(old_path),
            "--new",
            str(new_path),
            "--chunker",
            "R",
            "--chunk-token-size",
            "200",
            "--chunk-overlap-token-size",
            "0",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["metric"] == _METRIC_LABEL
    assert report["chunker"] == "R"
    assert report["chunk_token_size"] == 200
    assert report["chunk_overlap_token_size"] == 0
    assert report["tokenizer_model"] == "gpt-4o-mini"
    assert report["new_chunk_count"] > 0
    assert report["recompute_fraction"] == 0.0
    assert report["reused_chunk_count"] == report["new_chunk_count"]
