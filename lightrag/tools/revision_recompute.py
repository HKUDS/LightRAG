"""Offline benchmark: what fraction of a revision's chunk text must recompute.

Given an old and a new version of one document, chunk both with the SAME
strategy and measure how much of the new chunk text is byte-identical to
old chunk text. A new-version chunk is reusable iff its exact text appears
among the old-version chunks (strict byte-identical rule); the recompute
fraction is (tokens of new chunks with no byte-identical old chunk) /
(total tokens of all new chunks), using each chunk's tokenizer-counted
``tokens`` field. An empty new version has nothing to recompute: 0.0.

Why this maps to cost in LightRAG today: the extraction cache key hashes
the prompt text, which carries the chunk content and no document identity,
so a byte-identical chunk hits the cache across versions and a changed
chunk misses it. The fraction therefore estimates the extraction-cache
miss fraction of re-ingesting the revision. Embedding reuse is not
implemented, so no embedding saving is claimed; the report label states
both facts.

Only F (fixed token) and R (recursive character) are measurable here:
both run offline on plain text. P (paragraph semantic) requires parser
sidecars -- without one it falls back to R, and its default size 2000
merges short documents into one chunk -- so P evidence is paper-derived,
not measured by this tool; V (semantic vector) needs an embedding model.
Asking for P or V is refused with that explanation, never silently
substituted.

Provenance: the synthetic example pinned by the tests (eight 150-token
paragraphs, a 30-token head insertion, F@300 / R@200, overlap 0) is our own
controlled example. The paper (arXiv 2610.31019, Fig. 3) uses 1% insertions
at 304/400-token targets: direction consistent, not the same pair.

Usage (no server, no LLM, no network; the tokenizer loads from the offline
tiktoken cache, ``TIKTOKEN_MODEL_NAME`` honored like the other tools)::

    python -m lightrag.tools.revision_recompute --old old.txt --new new.txt \
        --chunker R --chunk-token-size 200 --chunk-overlap-token-size 0

Prints one JSON report to stdout: counts, per-chunk token lists,
reused/recomputed tokens, the fraction, the metric label, and a bounded
sample (20) of recomputed chunk ids (``compute_mdhash_id(content,
prefix="chunk-")``, the pipeline's content-hash join key). Defaults mirror
production chunking (1200 tokens, 100 overlap); pass explicit values for
controlled comparisons.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from lightrag.chunker import (
    chunking_by_fixed_token,
    chunking_by_recursive_character,
)
from lightrag.utils import TiktokenTokenizer, Tokenizer, compute_mdhash_id

# The unit/mapping label every report carries: the fraction counts chunk
# TEXT (extraction-cache misses in LightRAG today), not embedding savings.
METRIC_LABEL = (
    "chunk-text recompute fraction (-> extraction-cache miss fraction in "
    "LightRAG today); embedding reuse not implemented"
)

_CHUNKERS = {
    "F": chunking_by_fixed_token,
    "R": chunking_by_recursive_character,
}

# Bounded id sample so a large document pair cannot turn the report into an
# unbounded print. The counts and token lists are exact either way.
_SAMPLE_LIMIT = 20


def _unsupported_chunker_message(chunker: str) -> str:
    return (
        f"chunker {chunker!r} is not measurable by this tool: only F (fixed "
        "token) and R (recursive character) run offline on plain text. P "
        "(paragraph semantic) requires parser sidecars -- without one it "
        "falls back to R, and its default size 2000 merges short documents "
        "into one chunk -- so P evidence is paper-derived, not measured "
        "here. V (semantic vector) requires an embedding model."
    )


def measure_revision_recompute(
    tokenizer: Tokenizer,
    old_text: str,
    new_text: str,
    chunk_token_size: int = 1200,
    *,
    chunker: str,
    chunk_overlap_token_size: int = 100,
) -> dict[str, Any]:
    """Measure the token-weighted recompute fraction of one revision pair.

    Args:
        tokenizer: LightRAG tokenizer; injected so a controlled fixture can
            make every count exact (the chunkers take the same parameter).
        old_text: Old-version document text.
        new_text: New-version document text.
        chunk_token_size: Chunk target size in tokens (both versions).
        chunker: ``"F"`` or ``"R"``. Any other selector is refused.
        chunk_overlap_token_size: Token overlap between adjacent chunks.

    Returns:
        JSON-ready report: configuration echo, old/new chunk counts and
        per-chunk token lists, reused/recomputed chunk counts and tokens,
        ``recompute_fraction`` (0.0 when the new version has no chunks),
        a bounded ``recomputed_chunk_ids_sample``, the ``metric`` label,
        the byte-identical ``reuse_rule``, and ``notes`` recording that P
        is paper-derived and embedding reuse is not implemented.

    Raises:
        ValueError: ``chunker`` is not F or R (P needs sidecars, V needs an
            embedding model; neither is measured on plain text). Size and
            overlap validation belongs to the chunkers themselves.
    """
    split = _CHUNKERS.get(chunker)
    if split is None:
        raise ValueError(_unsupported_chunker_message(chunker))

    old_chunks = split(
        tokenizer,
        old_text,
        chunk_token_size,
        chunk_overlap_token_size=chunk_overlap_token_size,
    )
    new_chunks = split(
        tokenizer,
        new_text,
        chunk_token_size,
        chunk_overlap_token_size=chunk_overlap_token_size,
    )

    # Strict byte-identical reuse: the exact chunk text must appear among
    # the old-version chunks. Hashing is for the report's join keys only,
    # never for the reuse decision itself.
    old_bodies = {chunk["content"] for chunk in old_chunks}
    new_total_tokens = 0
    reused_count = 0
    reused_tokens = 0
    recomputed_ids: list[str] = []
    for chunk in new_chunks:
        new_total_tokens += chunk["tokens"]
        if chunk["content"] in old_bodies:
            reused_count += 1
            reused_tokens += chunk["tokens"]
        elif len(recomputed_ids) < _SAMPLE_LIMIT:
            recomputed_ids.append(compute_mdhash_id(chunk["content"], prefix="chunk-"))
    recomputed_tokens = new_total_tokens - reused_tokens

    return {
        "chunker": chunker,
        "chunk_token_size": chunk_token_size,
        "chunk_overlap_token_size": chunk_overlap_token_size,
        "tokenizer_model": tokenizer.model_name,
        "old_chunk_count": len(old_chunks),
        "new_chunk_count": len(new_chunks),
        "old_chunk_tokens": [chunk["tokens"] for chunk in old_chunks],
        "new_chunk_tokens": [chunk["tokens"] for chunk in new_chunks],
        "old_total_tokens": sum(chunk["tokens"] for chunk in old_chunks),
        "new_total_tokens": new_total_tokens,
        "reused_chunk_count": reused_count,
        "reused_tokens": reused_tokens,
        "recomputed_chunk_count": len(new_chunks) - reused_count,
        "recomputed_tokens": recomputed_tokens,
        "recomputed_chunk_ids_sample": recomputed_ids,
        "recompute_fraction": (
            recomputed_tokens / new_total_tokens if new_total_tokens else 0.0
        ),
        "metric": METRIC_LABEL,
        "reuse_rule": (
            "a new-version chunk is reusable iff its exact text is "
            "byte-identical to an old-version chunk"
        ),
        "notes": [
            "P (paragraph semantic) is paper-derived, not measured here: it "
            "requires parser sidecars; without one it falls back to R, and "
            "its default size 2000 merges the 8-paragraph synthetic example "
            "into one chunk.",
            "embedding reuse not implemented: the fraction maps to "
            "extraction-cache misses only; chunk embeddings are recomputed "
            "regardless.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lightrag.tools.revision_recompute",
        description=(
            "Measure the chunk-text recompute fraction of a document "
            "revision under the F or R chunker (offline; P is paper-derived)."
        ),
    )
    parser.add_argument(
        "--old", required=True, help="Path to the old-version text file (UTF-8)."
    )
    parser.add_argument(
        "--new", required=True, help="Path to the new-version text file (UTF-8)."
    )
    parser.add_argument(
        "--chunker",
        required=True,
        help=(
            "Chunking strategy to measure: F (fixed token) or R (recursive "
            "character). P/V are refused: P needs parser sidecars "
            "(paper-derived), V needs an embedding model."
        ),
    )
    parser.add_argument(
        "--chunk-token-size",
        type=int,
        default=1200,
        help="Chunk target size in tokens (default: 1200, the production default).",
    )
    parser.add_argument(
        "--chunk-overlap-token-size",
        type=int,
        default=100,
        help=(
            "Chunk overlap in tokens (default: 100, the production default; "
            "use 0 for a controlled comparison)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Refuse before any file read or tokenizer construction, with the same
    # message the core function raises for direct callers.
    if args.chunker not in _CHUNKERS:
        parser.error(_unsupported_chunker_message(args.chunker))
    try:
        old_text = Path(args.old).read_text(encoding="utf-8")
        new_text = Path(args.new).read_text(encoding="utf-8")
    except OSError as exc:
        parser.error(str(exc))

    # The production default tokenizer, constructed like the pipeline and
    # rebuild_vdb do; the encoding loads from the offline tiktoken cache.
    tokenizer = TiktokenTokenizer(os.getenv("TIKTOKEN_MODEL_NAME", "gpt-4o-mini"))
    report = measure_revision_recompute(
        tokenizer,
        old_text,
        new_text,
        args.chunk_token_size,
        chunker=args.chunker,
        chunk_overlap_token_size=args.chunk_overlap_token_size,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
