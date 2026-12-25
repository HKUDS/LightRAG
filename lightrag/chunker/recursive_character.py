"""Recursive character chunking — the ``"R"`` strategy.

Wraps LangChain's :class:`RecursiveCharacterTextSplitter` and delivers
output rows in the LightRAG file-chunker schema. The splitter walks the
``separators`` list from longest semantic boundary (``\\n\\n`` by default)
to weakest (the empty string), recursively re-splitting any segment that
still exceeds the token cap.

Token accounting goes through the LightRAG :class:`Tokenizer` via the
``length_function`` plug-in — without that, ``chunk_size`` would be
measured in characters and ``chunk_token_size`` would lose its meaning.

Output cap is *not* enforced internally: oversized segments are produced
when no separator can break them, and
:func:`lightrag.utils.enforce_chunk_token_limit_before_embedding` does the
final hard split before embedding.

Optional accelerated split loop: when the MIT-licensed ``fast-text-splitter``
package is installed, its C++ ``RecursiveSplitter.split_spans`` runs the same
recursive algorithm and reports the same chunks with the same source offsets,
so it replaces the inner loop without changing the output. The pure-Python
mirror (:func:`_split_text_with_spans`) stays the reference implementation and
the fallback; ``chunking_by_recursive_character(backend="langchain")`` forces
it. LangChain remains required either way: its splitter still resolves the
separator cascade, ``keep_separator`` and ``strip_whitespace`` defaults this
function mirrors.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Any

from lightrag.constants import MAX_R_SEPARATOR_CHARS, MAX_R_SEPARATORS
from lightrag.utils import Tokenizer, logger

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    _LANGCHAIN_TEXT_SPLITTERS_AVAILABLE = True
except ImportError:
    _LANGCHAIN_TEXT_SPLITTERS_AVAILABLE = False
    RecursiveCharacterTextSplitter = None  # type: ignore[assignment]

# Optional accelerator, imported only when the operator installed it. It is a
# C++ implementation of the algorithm mirrored below and its ``split_spans``
# returns ``(chunk, start, end)`` with ``text[start:end] == chunk``, which is
# exactly the span contract this module's own mirror produces.
try:
    from fast_text_splitter import RecursiveSplitter as _FastRecursiveSplitter
except ImportError:
    _FastRecursiveSplitter = None  # type: ignore[assignment]

# ``chunking_by_recursive_character(backend=...)`` values.
R_BACKEND_AUTO = "auto"
R_BACKEND_LANGCHAIN = "langchain"

# Set for the rest of the process the first time the optional backend raises.
# One pathological text must not cost a failed attempt plus a warning per
# document afterwards; the fallback is the reference implementation anyway.
_fast_backend_disabled = False


_SpanPiece = tuple[str, int, int]
_SizedSpanPiece = tuple[_SpanPiece, int]


def is_fast_backend_available() -> bool:
    """Whether the optional accelerated split loop is in use for this process.

    ``True`` only when ``fast-text-splitter`` imported and has not failed yet;
    the chunker silently uses the built-in mirror otherwise, so this is for
    diagnostics (startup logging, support questions), never for branching
    behavior a caller depends on.
    """
    return _FastRecursiveSplitter is not None and not _fast_backend_disabled


@dataclass(frozen=True)
class RSeparatorNormalization:
    """The bounded R-separator cascade plus any correction that was needed.

    The normalizer is deliberately silent: it is also the final safety boundary
    for direct SDK calls and old persisted document snapshots, where a warning
    per document would turn one historic bad configuration into a log storm.
    Configuration ingress points inspect this result and emit a single warning
    when they cache a corrected value.
    """

    separators: list[str] | None
    dropped: int = 0
    truncated_from: int | None = None

    @property
    def changed(self) -> bool:
        return self.dropped > 0 or self.truncated_from is not None


def _split_text_with_regex_spans(
    text: str,
    separator_pattern: str,
    *,
    keep_separator: bool | str,
    base_offset: int,
) -> list[_SpanPiece]:
    """Mirror LangChain's regex split while retaining source offsets."""
    if not separator_pattern:
        return [
            (char, base_offset + index, base_offset + index + 1)
            for index, char in enumerate(text)
            if char
        ]

    matches = list(re.finditer(separator_pattern, text))
    if not matches:
        return [(text, base_offset, base_offset + len(text))] if text else []

    pieces: list[_SpanPiece] = []
    if keep_separator:
        if keep_separator == "end":
            cursor = 0
            for match in matches:
                if match.end() > cursor:
                    pieces.append(
                        (
                            text[cursor : match.end()],
                            base_offset + cursor,
                            base_offset + match.end(),
                        )
                    )
                cursor = match.end()
            if cursor < len(text):
                pieces.append(
                    (text[cursor:], base_offset + cursor, base_offset + len(text))
                )
        else:
            first = matches[0]
            if first.start() > 0:
                pieces.append(
                    (text[: first.start()], base_offset, base_offset + first.start())
                )
            for index, match in enumerate(matches):
                end = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(text)
                )
                if end > match.start():
                    pieces.append(
                        (
                            text[match.start() : end],
                            base_offset + match.start(),
                            base_offset + end,
                        )
                    )
    else:
        cursor = 0
        for match in matches:
            if match.start() > cursor:
                pieces.append(
                    (
                        text[cursor : match.start()],
                        base_offset + cursor,
                        base_offset + match.start(),
                    )
                )
            cursor = match.end()
        if cursor < len(text):
            pieces.append(
                (text[cursor:], base_offset + cursor, base_offset + len(text))
            )

    return [piece for piece in pieces if piece[0]]


def _join_span_pieces(
    pieces: Iterable[_SizedSpanPiece],
    separator: str,
    *,
    strip_whitespace: bool,
) -> _SpanPiece | None:
    """Join split pieces exactly as LangChain does and compute the trimmed span."""
    chars: list[str] = []
    char_offsets: list[int] = []
    previous_end = None
    for (fragment, start, end), _ in pieces:
        if previous_end is not None and separator:
            for sep_index, sep_char in enumerate(separator):
                chars.append(sep_char)
                char_offsets.append(previous_end + sep_index)
        chars.extend(fragment)
        char_offsets.extend(range(start, end))
        previous_end = end

    text = "".join(chars)
    if strip_whitespace:
        left = 0
        right = len(text)
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
    else:
        left, right = 0, len(text)

    if left >= right:
        return None
    return text[left:right], char_offsets[left], char_offsets[right - 1] + 1


def _merge_splits_with_spans(
    splits: Iterable[_SizedSpanPiece],
    separator: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    length_function: Callable[[str], int],
    strip_whitespace: bool,
) -> list[_SpanPiece]:
    """Mirror ``TextSplitter._merge_splits`` while preserving source spans.

    Each split carries its length, which must equal
    ``length_function(split[0][0])``: the window budget and overlap eviction
    use the stored value and never re-measure a piece.
    """
    separator_len = length_function(separator)
    docs: list[_SpanPiece] = []
    current_doc: deque[_SizedSpanPiece] = deque()
    total = 0

    for sized_split in splits:
        split_len = sized_split[1]
        if total + split_len + (separator_len if current_doc else 0) > chunk_size:
            if total > chunk_size:
                logger.warning(
                    "Created a chunk of size %d, which is longer than the specified %d",
                    total,
                    chunk_size,
                )
            if current_doc:
                doc = _join_span_pieces(
                    current_doc,
                    separator,
                    strip_whitespace=strip_whitespace,
                )
                if doc is not None:
                    docs.append(doc)
                while total > chunk_overlap or (
                    total + split_len + (separator_len if current_doc else 0)
                    > chunk_size
                    and total > 0
                ):
                    _, removed_len = current_doc.popleft()
                    total -= removed_len + (separator_len if current_doc else 0)
        total += split_len + (separator_len if current_doc else 0)
        current_doc.append(sized_split)

    doc = _join_span_pieces(
        current_doc,
        separator,
        strip_whitespace=strip_whitespace,
    )
    if doc is not None:
        docs.append(doc)
    return docs


def inspect_r_separators(
    separators: Sequence[str] | None,
) -> RSeparatorNormalization:
    """Bound a separator cascade and report whether it was corrected.

    ``None`` passes straight through: it is the documented way to ask
    :func:`chunking_by_recursive_character` for LangChain's own default cascade
    (``["\\n\\n", "\\n", " ", ""]``), which is NOT
    :data:`~lightrag.constants.DEFAULT_R_SEPARATORS` — turning one into the other
    here would change how a direct SDK caller's CJK text splits.

    Only bounding happens here. What to do about an empty result differs per
    caller and is therefore the caller's decision. This function does not log:
    it runs in document-processing hot paths as well as at configuration ingress.

    Args:
        separators: cascade to bound, or ``None``.

    Returns:
        The bounded cascade, possibly empty, and correction diagnostics.
    """
    if separators is None:
        return RSeparatorNormalization(None)

    bounded: list[str] = []
    dropped = 0
    for candidate in separators:
        if len(candidate) > MAX_R_SEPARATOR_CHARS:
            dropped += 1
            continue
        bounded.append(candidate)
    truncated_from: int | None = None
    if len(bounded) > MAX_R_SEPARATORS:
        # Truncation must preserve a terminating sentinel. The empty string is
        # the char-level fallback: ``_split_text_with_spans`` takes the
        # ``if not candidate`` branch on it and splits anything. Dropping it
        # exhausts ``new_separators`` early, so a segment that has no ordinary
        # separator in it is emitted whole instead of being split — a data-quality
        # regression introduced by a security fix. Only re-append a sentinel the
        # caller actually had: ``load_chunk_separators`` strips it on purpose.
        sentinel = "" if any(not candidate for candidate in bounded) else None
        keep = MAX_R_SEPARATORS - (1 if sentinel is not None else 0)
        truncated = [candidate for candidate in bounded[:keep] if candidate]
        if sentinel is not None:
            truncated.append(sentinel)
        truncated_from = len(bounded)
        bounded = truncated

    return RSeparatorNormalization(
        bounded, dropped=dropped, truncated_from=truncated_from
    )


def log_r_separator_normalization(
    result: RSeparatorNormalization,
    *,
    context: str,
) -> None:
    """Log corrections made while caching a separator configuration.

    Callers must invoke this only at a configuration ingress boundary. The
    runtime normalizer intentionally remains silent so already-persisted bad
    snapshots and direct SDK calls cannot emit one warning per document.
    """
    prefix = f"[{context}] " if context else ""
    if result.dropped:
        logger.warning(
            f"{prefix}dropped {result.dropped} separator(s) longer than "
            f"{MAX_R_SEPARATOR_CHARS} characters"
        )
    if result.truncated_from is not None:
        logger.warning(
            f"{prefix}separator cascade of {result.truncated_from} entries "
            f"truncated to {len(result.separators or [])} "
            f"(limit {MAX_R_SEPARATORS})"
        )


def normalize_r_separators(separators: Sequence[str] | None) -> list[str] | None:
    """Return a bounded separator cascade without logging.

    This is the runtime backstop shared by direct SDK calls and per-document
    snapshots. Warnings belong to the configuration ingress points, which use
    :func:`inspect_r_separators` plus :func:`log_r_separator_normalization`
    instead — see :class:`RSeparatorNormalization`.
    """
    return inspect_r_separators(separators).separators


def _split_text_with_fast_spans(
    text: str,
    *,
    separators: Sequence[str],
    chunk_size: int,
    chunk_overlap: int,
    length_function: Callable[[str], int],
    keep_separator: bool | str,
    strip_whitespace: bool,
) -> list[_SpanPiece] | None:
    """Run the optional C++ split loop, or return ``None`` for the mirror.

    ``None`` means "use :func:`_split_text_with_spans`" and covers four cases:
    the package is not installed, it already failed once in this process, it
    failed just now, or it returned nothing for text the caller already
    confirmed is not blank. A failure is logged once and then disables the
    backend process-wide: chunking must never fail because an optional
    accelerator misbehaves, but it must not be silent either.

    An empty result is treated as a failure rather than passed on: the caller
    would otherwise emit its degraded single-chunk fallback and lose the
    split, which is exactly the kind of silent difference this backend is not
    allowed to introduce.

    The separators are passed explicitly rather than left to the backend's own
    defaults, so the cascade LangChain resolved is the cascade that runs.
    """
    global _fast_backend_disabled
    splitter_class = _FastRecursiveSplitter
    if splitter_class is None or _fast_backend_disabled:
        return None
    try:
        splitter = splitter_class(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=list(separators),
            keep_separator=keep_separator,
            strip_whitespace=strip_whitespace,
            length_function=length_function,
        )
        pieces = [
            (body, int(start), int(end))
            for body, start, end in splitter.split_spans(text)
        ]
    except Exception as exc:
        _fast_backend_disabled = True
        logger.warning(
            "[recursive_character] optional fast-text-splitter backend failed "
            "(%s: %s); using the built-in splitter for the rest of this "
            "process.",
            type(exc).__name__,
            exc,
        )
        return None
    return pieces or None


def _split_text_with_spans(
    text: str,
    *,
    base_offset: int,
    separators: Sequence[str],
    chunk_size: int,
    chunk_overlap: int,
    length_function: Callable[[str], int],
    keep_separator: bool | str,
    is_separator_regex: bool,
    strip_whitespace: bool,
    known_length: int | None = None,
) -> list[_SpanPiece]:
    """Mirror ``RecursiveCharacterTextSplitter._split_text`` with offsets.

    One departure from a literal mirror, for cost only: a separator that matches
    but does not actually divide the text is skipped in place instead of via a
    recursive call. With ``keep_separator`` truthy, a separator occurring exactly
    once at offset 0 yields a single piece byte-identical to the input, so the
    parent would call ``length_function`` on it — a whole-text token encode — and
    recurse with the same text. A cascade of such separators therefore costs one
    full encode per level while splitting nothing, which is what made
    ``O(len(separators) x len(text))`` reachable from a single request
    (GHSA-26pm-px5v-8c4w).

    The loop below reaches the same state the recursion would, minus the wasted
    encodes, so the output is unchanged. That holds only because the skip first
    checks the piece's length: LangChain sends a piece below ``chunk_size`` to the
    merge step instead of recursing, so a short text whose first separator is a
    no-op must stop here rather than fall through to a weaker separator (down to
    ``""``), which would fragment it. The length is computed at most once per
    call, and not at all when the caller passes ``known_length`` (the parent has
    already measured the piece it recurses into).
    """
    remaining: Sequence[str] = separators
    unsplit_length: int | None = known_length
    while True:
        separator = remaining[-1]
        new_separators: Sequence[str] = []
        for index, candidate in enumerate(remaining):
            separator_pattern = (
                candidate if is_separator_regex else re.escape(candidate)
            )
            if not candidate:
                separator = candidate
                break
            if re.search(separator_pattern, text):
                separator = candidate
                new_separators = remaining[index + 1 :]
                break

        separator_pattern = separator if is_separator_regex else re.escape(separator)
        splits = _split_text_with_regex_spans(
            text,
            separator_pattern,
            keep_separator=keep_separator,
            base_offset=base_offset,
        )

        # A no-op split: one piece, identical to the input. If it is oversized,
        # recursing on it would land exactly here with the next separator, so
        # advance in place instead. If it fits, LangChain keeps it for the merge
        # step instead, so stop here. When no separators remain the loop exits and
        # the piece is emitted whole, as the recursion would have.
        if (
            new_separators
            and len(splits) == 1
            and splits[0][0] == text
            and splits[0][1] == base_offset
        ):
            if unsplit_length is None:
                unsplit_length = length_function(text)
            if unsplit_length < chunk_size:
                break
            remaining = new_separators
            continue
        break

    final_chunks: list[_SpanPiece] = []
    merge_separator = "" if keep_separator else separator
    # Keep each length with its span through merging and overlap eviction.
    # An oversized piece ends the current run before recursion starts.
    sized_splits = ((split, length_function(split[0])) for split in splits)
    for fits, run in groupby(sized_splits, key=lambda item: item[1] < chunk_size):
        if fits:
            final_chunks.extend(
                _merge_splits_with_spans(
                    run,
                    merge_separator,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    length_function=length_function,
                    strip_whitespace=strip_whitespace,
                )
            )
        elif not new_separators:
            final_chunks.extend(split for split, _ in run)
        else:
            for split, split_length in run:
                final_chunks.extend(
                    _split_text_with_spans(
                        split[0],
                        base_offset=split[1],
                        separators=new_separators,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        length_function=length_function,
                        keep_separator=keep_separator,
                        is_separator_regex=is_separator_regex,
                        strip_whitespace=strip_whitespace,
                        known_length=split_length,
                    )
                )
    return final_chunks


def chunking_by_recursive_character(
    tokenizer: Tokenizer,
    content: str,
    chunk_token_size: int = 1200,
    *,
    chunk_overlap_token_size: int = 100,
    separators: list[str] | None = None,
    backend: str = R_BACKEND_AUTO,
) -> list[dict[str, Any]]:
    """Recursive character splitter — the ``"R"`` chunking strategy.

    Args:
        tokenizer: LightRAG tokenizer; used as the length function so
            ``chunk_token_size`` and ``chunk_overlap_token_size`` are
            interpreted in tokens, not characters.
        content: Text to split.
        chunk_token_size: Hard target size for each chunk (tokens).
        chunk_overlap_token_size: Token overlap between adjacent chunks.
        separators: Cascade of split candidates. ``None`` defers to
            LangChain's defaults: ``["\\n\\n", "\\n", " ", ""]``. Entries over
            :data:`~lightrag.constants.MAX_R_SEPARATOR_CHARS` are dropped and a
            cascade over :data:`~lightrag.constants.MAX_R_SEPARATORS` is
            truncated; if nothing survives, the call behaves as ``None``.
            Bounding is silent — see :func:`inspect_r_separators` to obtain the
            correction detail yourself.
        backend: Which implementation of the split loop to use. ``"auto"``
            (default) uses the optional ``fast-text-splitter`` package when it
            is installed and this process has not seen it fail, because it
            produces the same chunks and spans faster. ``"langchain"`` forces
            the built-in mirror. Both share the same LangChain-resolved
            defaults, so the choice never changes the output — see
            :func:`is_fast_backend_available` for the current state.

    Raises:
        ValueError: If ``chunk_token_size < 1``. This function does not apply
            :data:`~lightrag.constants.MIN_CHUNK_TOKEN_SIZE`; configuration
            ingress does, so direct callers may still use small sizes.
        ValueError: If ``chunk_overlap_token_size >= chunk_token_size`` once
            a negative overlap is floored to 0. This
            mirrors the same invariant ``token_size.py`` enforces and the REST
            layer's ``_OverlapChunkParams`` validator checks — but addon_params,
            direct SDK calls, and persisted per-doc snapshots all reach this
            function without passing through that validator, so it is
            re-checked here rather than left to surface as LangChain's own
            uncontrolled ``ValueError`` from deep inside the splitter
            constructor.
        ValueError: If ``backend`` is neither ``"auto"`` nor ``"langchain"``.

    Returns:
        Ordered list of ``{"tokens", "content", "chunk_order_index"}``
        dicts.
    """
    if backend not in (R_BACKEND_AUTO, R_BACKEND_LANGCHAIN):
        raise ValueError(
            f"backend must be {R_BACKEND_AUTO!r} or {R_BACKEND_LANGCHAIN!r}, "
            f"got {backend!r}"
        )

    if not _LANGCHAIN_TEXT_SPLITTERS_AVAILABLE:
        raise ImportError(
            "langchain-text-splitters is required for the 'R' chunking "
            "strategy; install with `pip install langchain-text-splitters>=0.3`."
        )

    if not content or not content.strip():
        return []

    def length_function(text: str) -> int:
        return len(tokenizer.encode(text))

    # Final silent boundary for direct SDK calls and persisted snapshots that
    # predate configuration-time normalization.
    separators = normalize_r_separators(separators)
    if separators is not None and not separators:
        # Everything was dropped as over-long. Falling back to this function's own
        # default (LangChain's cascade) rather than to DEFAULT_R_SEPARATORS keeps
        # the behaviour identical to ``separators=None``; substituting the
        # repo-wide cascade here would silently change how CJK text splits for a
        # caller who never asked for it. An empty list would be worse still —
        # ``_split_text_with_spans`` reads ``separators[-1]`` on its first line.
        #
        # No warning: this branch is reachable only from a direct SDK call. Every
        # configured path resolves the same emptiness earlier — the env and
        # addon_params ingress points report it once when they cache the value,
        # and the pipeline drops the ``separators`` key from a stale snapshot
        # before calling here, so this function receives ``None``. Warning here
        # would therefore only fire per call, for one unchanging argument, which
        # is exactly the amplification the ingress cache exists to remove. A
        # caller that wants the diagnostic can ask for it: ``inspect_r_separators``
        # returns the same correction detail without splitting anything.
        separators = None

    resolved_chunk_size = int(chunk_token_size)
    if resolved_chunk_size < 1:
        # Never floor a non-positive size to 1: that turns a misconfiguration
        # into one chunk per token and multiplies the extraction LLM calls.
        raise ValueError(f"chunk_token_size must be >= 1, got {chunk_token_size!r}")
    resolved_chunk_overlap = max(int(chunk_overlap_token_size), 0)
    # Fail closed with the same invariant the API-boundary validator
    # (``_OverlapChunkParams``) enforces. addon_params, direct SDK calls, and
    # persisted per-doc snapshots all bypass that validator and reach this
    # function directly, so without this check an out-of-range overlap would
    # instead surface as LangChain's own uncontrolled ``ValueError`` from the
    # splitter constructor below (or, for overlap == size exactly, would not
    # be rejected at all).
    if resolved_chunk_overlap >= resolved_chunk_size:
        raise ValueError(
            f"chunk_overlap_token_size ({resolved_chunk_overlap}) must be < "
            f"chunk_token_size ({resolved_chunk_size})"
        )

    splitter_kwargs: dict[str, Any] = {
        "chunk_size": resolved_chunk_size,
        "chunk_overlap": resolved_chunk_overlap,
        "length_function": length_function,
        "strip_whitespace": True,
    }
    if separators is not None:
        splitter_kwargs["separators"] = list(separators)

    splitter = RecursiveCharacterTextSplitter(**splitter_kwargs)

    # We deliberately do *not* request LangChain's ``add_start_index``. That
    # offset is computed with a character-vs-token unit mismatch when a
    # token-based ``length_function`` is in play, and text-search recovery is
    # ambiguous for repeated blocks. Instead we mirror LangChain's split/merge
    # control flow while carrying each split unit's source offsets through it.
    # The optional C++ backend implements that same loop and span contract; it
    # is skipped when the cascade carries regex separators (the mirror's own
    # regex handling must stay authoritative then).
    pieces: list[_SpanPiece] | None = None
    if backend == R_BACKEND_AUTO and not splitter._is_separator_regex:
        pieces = _split_text_with_fast_spans(
            content,
            separators=list(splitter._separators),
            chunk_size=int(splitter._chunk_size),
            chunk_overlap=int(splitter._chunk_overlap),
            length_function=length_function,
            keep_separator=splitter._keep_separator,
            strip_whitespace=bool(splitter._strip_whitespace),
        )
    if pieces is None:
        pieces = _split_text_with_spans(
            content,
            base_offset=0,
            separators=list(splitter._separators),
            chunk_size=int(splitter._chunk_size),
            chunk_overlap=int(splitter._chunk_overlap),
            length_function=length_function,
            keep_separator=splitter._keep_separator,
            is_separator_regex=bool(splitter._is_separator_regex),
            strip_whitespace=bool(splitter._strip_whitespace),
        )
    results: list[dict[str, Any]] = []
    for raw_body, start_index, end_index in pieces:
        left = 0
        right = len(raw_body)
        while left < right and raw_body[left].isspace():
            left += 1
        while right > left and raw_body[right - 1].isspace():
            right -= 1
        body = raw_body[left:right]
        if not body:
            continue
        start_index += left
        end_index -= len(raw_body) - right
        results.append(
            {
                "tokens": len(tokenizer.encode(body)),
                "content": body,
                "chunk_order_index": len(results),
                "_source_span": {"start": start_index, "end": end_index},
            }
        )

    if not results:
        # Defensive: splitter returned only whitespace fragments. Fall
        # through with a single chunk of stripped content so downstream
        # callers always receive at least one row when input is non-empty.
        logger.warning(
            "[recursive_character] splitter produced no non-empty chunks "
            "for %d-char input; emitting single fallback chunk.",
            len(content),
        )
        body = content.strip()
        if body:
            start = content.find(body)
            results.append(
                {
                    "tokens": len(tokenizer.encode(body)),
                    "content": body,
                    "chunk_order_index": 0,
                    **(
                        {"_source_span": {"start": start, "end": start + len(body)}}
                        if start >= 0
                        else {}
                    ),
                }
            )

    return results
