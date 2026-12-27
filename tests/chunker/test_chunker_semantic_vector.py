"""Unit tests for ``chunking_by_semantic_vector`` (process_options=V)."""

import asyncio
import contextlib
import hashlib
import logging
import re
import threading
from unittest.mock import AsyncMock

import numpy as np
import pytest

from lightrag.chunker import chunking_by_semantic_vector
from lightrag.constants import (
    DEFAULT_EMBEDDING_BATCH_NUM,
    DEFAULT_SENTENCE_SPLIT_REGEX,
)
from lightrag.utils import EmbeddingFunc, Tokenizer, TokenizerInterface


class _CharTokenizer(TokenizerInterface):
    """1 char ≈ 1 token."""

    def encode(self, content: str):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _tok() -> Tokenizer:
    return Tokenizer("char-tokenizer", _CharTokenizer())


def _make_deterministic_embedding(dim: int = 8) -> EmbeddingFunc:
    """A toy async embedding func that hashes each input text into a
    stable unit vector — enough to drive the V chunker without needing
    a real model."""

    async def _embed(texts, **kwargs):
        rng = np.random.default_rng(seed=0)
        # Use a simple hash → seeded rng to get reproducible vectors per text.
        rows = []
        for text in texts:
            seed = abs(hash(text)) % (2**32)
            rng = np.random.default_rng(seed=seed)
            vec = rng.normal(size=dim).astype(np.float32)
            vec /= np.linalg.norm(vec) or 1.0
            rows.append(vec)
        return np.vstack(rows)

    return EmbeddingFunc(embedding_dim=dim, max_token_size=4096, func=_embed)


class _StableEmbeddings:
    """Sync embeddings with the same vector in every process (``hash()`` is
    salted per process), so spans recorded once stay valid. A short text
    containing ``Zero`` embeds as the zero vector."""

    def embed_documents(self, texts):
        rows = []
        for text in texts:
            if "Zero" in text and len(text) < 30:
                rows.append([0.0] * 8)
                continue
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
            vec = np.random.default_rng(seed).normal(size=8)
            rows.append((vec / np.linalg.norm(vec)).tolist())
        return rows


@pytest.mark.offline
def test_v_chunker_runs_with_stub_embedding():
    """Async chunker should split a multi-sentence body into ≥1 chunk
    when given a working embedding func."""
    body = (
        "Quantum mechanics describes nature at small scales. "
        "It contradicts classical intuition. "
        "Bread is baked from flour. "
        "Sourdough requires a long fermentation. "
    )

    async def _run():
        chunks = await chunking_by_semantic_vector(
            _tok(),
            body,
            chunk_token_size=200,
            embedding_func=_make_deterministic_embedding(),
        )
        return chunks

    chunks = asyncio.run(_run())

    assert len(chunks) >= 1
    # Each chunk dict has the canonical schema.
    assert all({"tokens", "content", "chunk_order_index"} <= set(c) for c in chunks)
    # chunk_order_index is contiguous starting at 0.
    assert [c["chunk_order_index"] for c in chunks] == list(range(len(chunks)))
    # No empty content rows.
    assert all(c["content"].strip() for c in chunks)
    for chunk in chunks:
        span = chunk["_source_span"]
        assert body[span["start"] : span["end"]] == chunk["content"]


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.offline
def test_v_chunker_falls_back_to_recursive_when_no_embedding():
    """When ``embedding_func`` is None, V must log a warning and route
    to chunking_by_recursive_character (R) — V's only differentiator
    is embeddings, so without them R is the closest neighbour."""
    body = "Para A.\n\nPara B for fallback test.\n\nPara C."

    lightrag_logger = logging.getLogger("lightrag")
    handler = _ListHandler()
    handler.setLevel(logging.WARNING)
    lightrag_logger.addHandler(handler)
    try:

        async def _run():
            return await chunking_by_semantic_vector(
                _tok(),
                body,
                chunk_token_size=20,
                embedding_func=None,
            )

        chunks = asyncio.run(_run())
    finally:
        lightrag_logger.removeHandler(handler)

    assert len(chunks) >= 1
    assert any(
        "embedding_func is None" in rec.getMessage()
        for rec in handler.records
        if rec.levelno == logging.WARNING
    )


@pytest.mark.offline
def test_v_chunker_empty_input_returns_empty_list():
    async def _run():
        return await chunking_by_semantic_vector(_tok(), "")

    assert asyncio.run(_run()) == []


@pytest.mark.offline
@pytest.mark.parametrize("count", [0, 1, 2])
def test_v_chunker_spans_repeated_sentences_and_number_of_chunks(count):
    body = (
        "Repeat sentence.\n"
        "Repeat sentence. "
        "A distant topic appears. "
        "Another distant topic appears."
    )

    embedding = _make_deterministic_embedding()
    embed = AsyncMock(wraps=embedding.func)
    embedding.func = embed

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(),
            body,
            chunk_token_size=400,
            embedding_func=embedding,
            number_of_chunks=count,
        )

    chunks = asyncio.run(_run())

    if count <= 1:
        embed.assert_not_called()
        assert [chunk["content"] for chunk in chunks] == [body]
    else:
        embed.assert_awaited()
    assert chunks
    for chunk in chunks:
        span = chunk["_source_span"]
        assert body[span["start"] : span["end"]] == chunk["content"]


@pytest.mark.offline
def test_v_oversized_group_resplit_preserves_child_source_spans():
    body = " ".join(f"word{i:02d}" for i in range(30)) + "。"
    rec = _RecordingEmbedding()

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(),
            body,
            chunk_token_size=35,
            embedding_func=rec.as_func(),
            buffer_size=0,
        )

    chunks = asyncio.run(_run())

    assert rec.calls == []  # Only one window has text to compare.
    assert len(chunks) > 1
    assert chunks[-1]["_source_span"]["end"] == len(body)
    for chunk in chunks:
        span = chunk["_source_span"]
        assert body[span["start"] : span["end"]] == chunk["content"]
        assert chunk["tokens"] <= 35


_SHORT_SENTENCES = (
    "Alpha sentence one. "
    "Beta sentence two. "
    "Gamma sentence three. "
    "Delta sentence four. "
    "Epsilon sentence five. "
    "Zeta sentence six."
)

_GREEK = (
    "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu "
    "Nu Xi Omicron Pi Rho Sigma Tau Upsilon Phi Chi Psi Omega"
).split()


def _greek_sentences(count: int) -> str:
    return " ".join(f"{w} sentence number {i}." for i, w in enumerate(_GREEK[:count]))


_TWELVE_SENTENCES = _greek_sentences(12)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("text", "splitter_kwargs", "expected_spans"),
    [
        # 23 sentences: the default amount (95) groups differently from 90 and 99.
        pytest.param(
            _greek_sentences(23),
            {},
            [(0, 48), (49, 98), (99, 567)],
            id="percentile_default_amount",
        ),
        pytest.param(
            _TWELVE_SENTENCES,
            {"breakpoint_threshold_amount": 0.0, "min_chunk_size": 60},
            [(0, 98), (99, 172), (173, 246), (247, 296)],
            id="min_chunk_size",
        ),
        pytest.param(
            _TWELVE_SENTENCES,
            {
                "breakpoint_threshold_type": "standard_deviation",
                "breakpoint_threshold_amount": 1.0,
            },
            [(0, 48), (49, 98), (99, 172), (173, 296)],
            id="standard_deviation",
        ),
        pytest.param(
            _TWELVE_SENTENCES,
            {
                "breakpoint_threshold_type": "interquartile",
                "breakpoint_threshold_amount": 0.5,
            },
            [(0, 48), (49, 98), (99, 172), (173, 296)],
            id="interquartile",
        ),
        pytest.param(
            _TWELVE_SENTENCES,
            {
                "breakpoint_threshold_type": "gradient",
                "breakpoint_threshold_amount": 50.0,
            },
            [(0, 24), (25, 73), (74, 98), (99, 149), (150, 172), (173, 296)],
            id="gradient",
        ),
        pytest.param(
            "First one here.  Second one here.",
            {"breakpoint_threshold_type": "gradient"},
            [(0, 15), (17, 33)],
            id="gradient_two_sentences",
        ),
        pytest.param(
            _TWELVE_SENTENCES,
            {"number_of_chunks": 4},
            [(0, 48), (49, 98), (99, 172), (173, 296)],
            id="number_of_chunks",
        ),
        pytest.param(
            _TWELVE_SENTENCES,
            {"buffer_size": 2, "breakpoint_threshold_amount": 60.0},
            [(0, 48), (49, 149), (150, 172), (173, 197), (198, 296)],
            id="buffer_size",
        ),
        pytest.param(
            "Zero. Alpha sentence one. Zero. Beta sentence two. Gamma sentence three.",
            {"breakpoint_threshold_amount": 50.0},
            [(0, 5), (6, 25), (26, 72)],
            id="zero_vector",
        ),
        # 98 distances: the interpolation for one target group gives
        # 99.99999999999999, not 100, so the threshold sits just under the
        # dominant last distance and the no-embedding shortcut must not apply.
        pytest.param(
            " ".join(["Alpha sentence one."] * 98 + ["Zero."]),
            {"buffer_size": 0, "number_of_chunks": 1},
            [(0, 1959), (1960, 1965)],
            id="number_of_chunks_one_percentile_below_100",
        ),
        # The default regex leaves an empty last sentence after a final "。";
        # the group it would end up in is dropped, not emitted as "".
        pytest.param(
            "量子力学描述微观世界。它违反经典直觉！面包由面粉烤制。酸面包需要长时间发酵？天气很好。",
            {"breakpoint_threshold_amount": 40.0},
            [(0, 27), (27, 38), (38, 43)],
            id="cjk_trailing_empty_sentence",
        ),
    ],
)
def test_semantic_groups_match_langchain_semantic_chunker(
    text, splitter_kwargs, expected_spans
):
    """``_SemanticSplitter`` is adapted from langchain-experimental's
    ``SemanticChunker``, and V must keep producing the chunks it produced.
    ``expected_spans`` were recorded from ``SemanticChunker.split_text``
    0.4.2 with these embeddings (whitespace-insensitive match against each
    reflowed group), one case per threshold branch and grouping rule."""
    from lightrag.chunker.semantic_vector import (
        _semantic_groups_with_spans,
        _SemanticSplitter,
    )

    splitter = _SemanticSplitter(
        _StableEmbeddings(),
        sentence_split_regex=DEFAULT_SENTENCE_SPLIT_REGEX,
        **splitter_kwargs,
    )
    groups = _semantic_groups_with_spans(splitter, text)

    assert [(start, end) for _, start, end in groups] == expected_spans
    for grp_text, start, end in groups:
        assert grp_text == text[start:end]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("percentile", 95),
        ("standard_deviation", 3),
        ("interquartile", 1.5),
        ("gradient", 95),
        ("median", None),
    ],
)
def test_semantic_splitter_threshold_amount_defaults(kind, expected):
    """LangChain's per-type defaults apply when no amount is given; an unknown
    type is refused up front even with an explicit amount."""
    from lightrag.chunker.semantic_vector import _SemanticSplitter

    if expected is None:
        with pytest.raises(ValueError, match="breakpoint_threshold_type"):
            _SemanticSplitter(
                _StableEmbeddings(),
                breakpoint_threshold_type=kind,
                breakpoint_threshold_amount=1.0,
            )
        return
    splitter = _SemanticSplitter(_StableEmbeddings(), breakpoint_threshold_type=kind)
    assert splitter.breakpoint_threshold_amount == expected


@pytest.mark.offline
def test_v_min_chunk_size_merges_small_groups_forward_without_dropping_content():
    """``min_chunk_size`` must merge undersized semantic groups forward, never
    drop them.

    The filter in ``_semantic_groups_with_spans`` reads::

        if combined_text too small:
            continue   # <-- skips `start_index = index + 1` too

    so an undersized group is folded into the NEXT one by leaving
    ``start_index`` where it was, rather than being dropped — the same
    behavior as LangChain's ``SemanticChunker.split_text``. Nothing in
    ``tests/chunker`` drove ``chunking_by_semantic_vector`` with
    ``min_chunk_size`` before this test, so a change that moved the
    ``start_index`` update ahead of the ``continue`` (turning the merge into
    silent data loss) would have passed every existing test in this file.
    """
    body = _SHORT_SENTENCES

    async def _run(min_chunk_size):
        return await chunking_by_semantic_vector(
            _tok(),
            body,
            4000,
            embedding_func=_make_deterministic_embedding(),
            breakpoint_threshold_type="percentile",
            # Forces a split at nearly every sentence boundary, so the run
            # without min_chunk_size yields one group per sentence or so.
            breakpoint_threshold_amount=0.0,
            min_chunk_size=min_chunk_size,
        )

    unfiltered = asyncio.run(_run(None))
    merged = asyncio.run(_run(60))

    # The merge actually happened: fewer, larger groups than the unfiltered run.
    assert len(unfiltered) > 1
    assert 1 <= len(merged) < len(unfiltered)

    # No content lost or duplicated: the merged chunks' source spans tile the
    # body in order, with only whitespace in the gaps between them.
    spans = [c["_source_span"] for c in merged]
    assert spans == sorted(spans, key=lambda s: s["start"])
    assert spans[0]["start"] == 0
    assert spans[-1]["end"] == len(body)
    for prev, nxt in zip(spans, spans[1:]):
        assert prev["end"] <= nxt["start"]
        assert body[prev["end"] : nxt["start"]].strip() == ""
    for chunk in merged:
        span = chunk["_source_span"]
        assert body[span["start"] : span["end"]] == chunk["content"]


# ---------------------------------------------------------------------------
# Sentence-embedding request bounding
# ---------------------------------------------------------------------------
#
# The semantic grouping embeds the WHOLE document in one
# ``embed_documents`` call, and no provider binding slices that list, so the
# request grew with the document instead of with the chunk size. The adapter
# now batches by item count and truncates each window; these tests pin both,
# plus the failure/cancellation behavior the batching introduces.
#
# A note that shapes every test below: a single-sentence input never reaches
# the adapter at all. ``_semantic_groups_with_spans`` returns the lone group
# before ``_calculate_sentence_distances`` is called, so a truncation test
# built on one long sentence would observe zero embedding calls. Everything
# here uses >= 3 sentences.


def _vec_for(text: str, dim: int = 8) -> np.ndarray:
    """Same deterministic per-text vector as ``_make_deterministic_embedding``.

    Determinism is what makes the batched/unbatched equivalence test
    meaningful: identical inputs must yield identical grouping regardless of
    how the calls were split up.
    """
    seed = abs(hash(text)) % (2**32)
    rng = np.random.default_rng(seed=seed)
    vec = rng.normal(size=dim).astype(np.float32)
    vec /= np.linalg.norm(vec) or 1.0
    return vec


class _RecordingEmbedding:
    """Deterministic embedding func that records how it was called."""

    def __init__(self, *, dim: int = 8, max_token_size: int | None = 4096) -> None:
        self.dim = dim
        self.max_token_size = max_token_size
        self.calls: list[list[str]] = []
        self.inflight = 0
        self.peak_inflight = 0

    async def __call__(self, texts, **kwargs):
        self.calls.append(list(texts))
        self.inflight += 1
        self.peak_inflight = max(self.peak_inflight, self.inflight)
        try:
            # Yield so concurrent batches actually overlap; without it the
            # in-flight peak would always read 1.
            await asyncio.sleep(0)
            rows = [_vec_for(text, self.dim) for text in texts]
        finally:
            self.inflight -= 1
        return np.vstack(rows)

    def as_func(self) -> EmbeddingFunc:
        return EmbeddingFunc(
            embedding_dim=self.dim,
            max_token_size=self.max_token_size,
            func=self,
        )

    @property
    def sizes(self) -> list[int]:
        return [len(call) for call in self.calls]

    @property
    def all_texts(self) -> list[str]:
        return [text for call in self.calls for text in call]


def _multi_sentence_body(count: int) -> str:
    return " ".join(
        f"Sentence number {i:02d} carries some filler words." for i in range(count)
    )


def _body_with_long_sentence(pad: int = 200) -> str:
    """Three sentences, the middle one far over any small token budget."""
    return "Alpha beta gamma. " + "X" * pad + ". Delta epsilon zeta."


def _sentence_count(body: str) -> int:
    return len(re.split(DEFAULT_SENTENCE_SPLIT_REGEX, body))


@contextlib.contextmanager
def _lightrag_warnings():
    """Collect WARNING records from the ``lightrag`` logger.

    A handler attached directly to that logger, not ``caplog``: the logger
    sets ``propagate=False``, so records never reach the root handler caplog
    installs.
    """
    lightrag_logger = logging.getLogger("lightrag")
    handler = _ListHandler()
    handler.setLevel(logging.WARNING)
    lightrag_logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        lightrag_logger.removeHandler(handler)


def _warning_messages(records) -> list[str]:
    return [rec.getMessage() for rec in records if rec.levelno == logging.WARNING]


@pytest.mark.offline
def test_v_batches_sentence_embedding_by_default():
    """Without any new kwarg, V must still split the request.

    The default has to bound the request too — a direct SDK caller gets no
    say in ``EMBEDDING_BATCH_NUM``. Before the fix this was one call carrying
    every sentence window in the document.
    """
    rec = _RecordingEmbedding()
    body = _multi_sentence_body(25)

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(), body, 4000, embedding_func=rec.as_func()
        )

    chunks = asyncio.run(_run())

    assert chunks
    assert rec.calls, "the adapter was never reached"
    assert max(rec.sizes) <= DEFAULT_EMBEDDING_BATCH_NUM
    assert len(rec.calls) >= 2
    # Nothing dropped or duplicated by the split: one window per sentence.
    assert sum(rec.sizes) == _sentence_count(body) == 25


@pytest.mark.offline
def test_v_honors_explicit_embedding_batch_num():
    rec = _RecordingEmbedding()
    # A final CJK stop leaves an empty split. With no neighbours it would
    # be sent as an empty embedding input in the last batch.
    body = _multi_sentence_body(24) + " 最后一句。"

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(),
            body,
            4000,
            embedding_func=rec.as_func(),
            embedding_batch_num=4,
            buffer_size=0,
        )

    asyncio.run(_run())

    assert max(rec.sizes) <= 4
    assert len(rec.calls) == 7  # ceil(25 / 4)
    assert sum(rec.sizes) == 25
    assert all(text.strip() for text in rec.all_texts)


@pytest.mark.offline
def test_v_batching_does_not_change_the_chunking():
    """Batched and unbatched runs must agree exactly.

    Deterministic per-text vectors mean any divergence is the batching
    layer reordering or mismatching results, not embedding noise. This is
    the only guard that catches a future reordering of batch results.
    """
    body = _multi_sentence_body(25)

    async def _run(batch_num):
        rec = _RecordingEmbedding()
        chunks = await chunking_by_semantic_vector(
            _tok(),
            body,
            4000,
            embedding_func=rec.as_func(),
            embedding_batch_num=batch_num,
        )
        return chunks, rec

    batched, batched_rec = asyncio.run(_run(4))
    single, single_rec = asyncio.run(_run(0))

    assert len(batched_rec.calls) == 7
    assert len(single_rec.calls) == 1  # batching explicitly disabled
    assert [c["content"] for c in batched] == [c["content"] for c in single]
    assert [c["_source_span"] for c in batched] == [c["_source_span"] for c in single]


@pytest.mark.offline
@pytest.mark.parametrize(
    ("budget", "prefix"),
    [
        pytest.param(32, "", id="content-tokenizer"),
        pytest.param(225, "passage: ", id="embedding-counter-with-prefix"),
    ],
)
def test_v_truncates_oversized_sentence_windows_and_warns_once(budget, prefix):
    """An over-budget window is truncated, loudly but harmlessly.

    ``_CharTokenizer`` makes 1 char == 1 token, so the budget is directly
    observable in the texts handed to the provider. The point of the last
    assertion: truncation must not cost chunk content — the emitted chunks
    are original source spans, so the 200-character sentence survives whole.

    The body's sentence windows are 219, 239 and 221 characters. In the prefix
    case the first one fits the 225 budget on its own and only overflows once
    the 9-character document prefix is counted, so a count that ignored the
    prefix would send it whole.
    """
    body = _body_with_long_sentence(200)
    rec = _RecordingEmbedding(max_token_size=budget)
    embedding = rec.as_func()
    if prefix:
        embedding.tokenizer = _tok()
        embedding.document_prefix = prefix

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(), body, 4000, embedding_func=embedding
        )

    with _lightrag_warnings() as records:
        chunks = asyncio.run(_run())

    assert rec.calls, "the adapter was never reached"
    assert {len(prefix + text) for text in rec.all_texts} == {budget}

    truncation_warnings = [m for m in _warning_messages(records) if "truncated" in m]
    assert len(truncation_warnings) == 1
    message = truncation_warnings[0]
    assert "truncated 3/3 sentence windows" in message
    assert f"budget={budget}" in message
    assert "source=embedding_func.max_token_size" in message
    assert "longest_original=" in message
    assert "NOT affected" in message

    # Content integrity: full text preserved, spans still verbatim.
    assert any("X" * 200 in chunk["content"] for chunk in chunks)
    for chunk in chunks:
        span = chunk["_source_span"]
        assert body[span["start"] : span["end"]] == chunk["content"]


@pytest.mark.offline
async def test_v_skipped_windows_have_independent_embedding_rows():
    from lightrag.chunker.semantic_vector import _AsyncEmbeddingFuncAdapter

    rec = _RecordingEmbedding(dim=2)
    adapter = _AsyncEmbeddingFuncAdapter(rec.as_func(), asyncio.get_running_loop())
    rows = await asyncio.to_thread(adapter.embed_documents, ["A", "", "B", " "])

    assert rec.all_texts == ["A", "B"]
    rows[1][0] = 1.0
    assert rows[3] == [0.0, 0.0]


@pytest.mark.offline
def test_v_blank_after_truncation_keeps_both_sentence_boundaries():
    # The second window truncates to a space. Its boundaries both have
    # distance one, while the two copies of C have distance zero.
    body = "A\n  B\nC\nC"
    rec = _RecordingEmbedding(max_token_size=1)
    chunks = asyncio.run(
        chunking_by_semantic_vector(
            _tok(),
            body,
            embedding_func=rec.as_func(),
            sentence_split_regex=r"\n",
            buffer_size=0,
            breakpoint_threshold_amount=0,
        )
    )

    assert rec.all_texts == ["A", "C", "C"]
    assert [chunk["content"] for chunk in chunks] == ["A", "B", "C\nC"]
    assert chunks[1]["_source_span"] == {"start": 4, "end": 5}


@pytest.mark.offline
def test_v_does_not_warn_when_every_window_fits():
    """The aggregated warning is gated on there being something to report."""
    rec = _RecordingEmbedding(max_token_size=4096)
    body = _multi_sentence_body(8)

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(), body, 4000, embedding_func=rec.as_func()
        )

    with _lightrag_warnings() as records:
        asyncio.run(_run())

    assert rec.calls
    assert [m for m in _warning_messages(records) if "truncated" in m] == []


@pytest.mark.offline
@pytest.mark.parametrize("declared", [None, 0])
def test_v_falls_back_to_chunk_token_size_when_no_budget_declared(declared):
    """``None`` and ``0`` both fall back to ``chunk_token_size``.

    Treating ``0`` as "unset" diverges from ``openai_embed``, where it means
    "disable truncation"; V needs a budget of its own, and only a direct
    ``EmbeddingFunc(max_token_size=0)`` caller can reach this branch.
    """
    body = _body_with_long_sentence(200)
    rec = _RecordingEmbedding(max_token_size=declared)

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(), body, 40, embedding_func=rec.as_func()
        )

    with _lightrag_warnings() as records:
        chunks = asyncio.run(_run())

    assert chunks
    assert rec.calls, "the adapter was never reached"
    assert all(len(text) <= 40 for text in rec.all_texts)
    message = next(m for m in _warning_messages(records) if "truncated" in m)
    assert "source=chunk_token_size fallback" in message
    assert "budget=40" in message


@pytest.mark.offline
@pytest.mark.parametrize(
    "bad",
    [
        0,
    ],
)
def test_v_rejects_non_positive_embedding_max_async(bad):
    """A non-positive worker count must fail fast, not hang.

    Zero workers would leave every batch waiting forever; the short
    ``wait_for`` is what distinguishes "raised" from "hung".
    """
    rec = _RecordingEmbedding()

    async def _run():
        return await asyncio.wait_for(
            chunking_by_semantic_vector(
                _tok(),
                _multi_sentence_body(6),
                4000,
                embedding_func=rec.as_func(),
                embedding_max_async=bad,
            ),
            timeout=5,
        )

    with pytest.raises(ValueError, match="embedding_max_async"):
        asyncio.run(_run())
    assert rec.calls == []


@pytest.mark.offline
def test_v_stops_dispatching_after_a_batch_failure():
    """Once one batch's failure is observed, no new batch may start.

    The window this guards is narrow and was open in the first design: with
    ``asyncio.gather``, the failing batch's exception only cancels siblings
    once it reaches the awaiter, and in the meantime the other workers pull
    fresh batches from the cursor. So the assertion is not "few calls" — it
    is "zero calls after the failure instant", which is why the failing
    batch is gated open until several siblings have succeeded.
    """
    body = _multi_sentence_body(30)
    state: dict[str, object] = {"log": [], "at_failure": None}

    class _FailingSecondBatch:
        def __init__(self) -> None:
            self.release = asyncio.Event()

        async def __call__(self, texts, **kwargs):
            log = state["log"]
            index = len(log)
            log.append(index)
            if index == 1:
                await self.release.wait()
                state["at_failure"] = len(log)
                raise RuntimeError("boom")
            if len(log) >= 8:
                self.release.set()
            await asyncio.sleep(0)
            return np.vstack([_vec_for(text) for text in texts])

    async def _run():
        func = EmbeddingFunc(
            embedding_dim=8, max_token_size=4096, func=_FailingSecondBatch()
        )
        with pytest.raises(RuntimeError, match="boom"):
            await chunking_by_semantic_vector(
                _tok(),
                body,
                4000,
                embedding_func=func,
                embedding_batch_num=1,
                embedding_max_async=3,
            )
        calls_when_raised = len(state["log"])
        # Give any straggler worker a chance to dispatch one more batch.
        await asyncio.sleep(0.05)
        return calls_when_raised, len(state["log"])

    calls_when_raised, calls_later = asyncio.run(_run())

    assert state["at_failure"] is not None, "the designated batch never failed"
    assert calls_when_raised == state["at_failure"]
    assert calls_later == calls_when_raised
    assert calls_when_raised < 30, "the whole document was embedded despite failing"


@pytest.mark.offline
def test_v_cancellation_reaches_the_in_flight_provider_call():
    """Cancelling the chunker must tear down the bounced work.

    ``asyncio.to_thread`` returns on cancellation but the worker thread
    keeps running — blocked on the bridging future. Without cancelling that
    future, the pool would run the whole document to completion and discard
    the result.
    """
    body = _multi_sentence_body(12)
    seen = {"cancelled": 0}

    async def _run():
        started = asyncio.Event()

        async def _blocking(texts, **kwargs):
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                seen["cancelled"] += 1
                raise
            return np.vstack([_vec_for(text) for text in texts])

        func = EmbeddingFunc(embedding_dim=8, max_token_size=4096, func=_blocking)
        task = asyncio.create_task(
            chunking_by_semantic_vector(
                _tok(), body, 4000, embedding_func=func, embedding_batch_num=4
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Let the cancellation reach the loop-side worker pool.
        await asyncio.sleep(0.1)
        return len(asyncio.all_tasks()) - 1  # minus the task running _run

    leftover = asyncio.run(_run())

    assert seen["cancelled"] >= 1, "the provider coroutine never saw the cancellation"
    assert leftover == 0, "adapter worker tasks outlived the cancellation"


@pytest.mark.offline
@pytest.mark.parametrize("resolved", [False, True], ids=["content", "embedding"])
def test_v_degrades_instead_of_failing_when_no_code_point_fits(resolved):
    """The one case where the adapter's own budget cannot be met.

    A budget smaller than a single code point makes
    ``truncate_by_token_limit`` raise ``TokenBudgetError``. Failing the whole
    document over a boundary-quality nicety is the wrong trade, so the
    window degrades to its first code point and the aggregated warning says
    so. That holds whichever counter measured the window: the content
    tokenizer, or the embedding counter ``LightRAG`` resolves onto the
    function whenever a limit is set.
    """

    class _TwoTokensPerCharImpl(TokenizerInterface):
        """Every character costs 2 tokens, so nothing fits a budget of 1."""

        def encode(self, content: str):
            tokens: list[int] = []
            for ch in content:
                tokens.extend((ord(ch), ord(ch)))
            return tokens

        def decode(self, tokens):
            return "".join(chr(t) for t in tokens[::2])

    body = _body_with_long_sentence(60)
    rec = _RecordingEmbedding(max_token_size=1)
    tokenizer = Tokenizer("two-tokens-per-char", _TwoTokensPerCharImpl())
    embedding = rec.as_func()
    if resolved:
        embedding.tokenizer = tokenizer

    async def _run():
        return await chunking_by_semantic_vector(
            tokenizer, body, 4000, embedding_func=embedding
        )

    with _lightrag_warnings() as records:
        chunks = asyncio.run(_run())

    assert chunks, "the document must not fail over an unmeetable budget"
    assert rec.calls, "the adapter was never reached"
    assert all(len(text) == 1 for text in rec.all_texts)
    message = next(m for m in _warning_messages(records) if "truncated" in m)
    assert "did not fit even one code point" in message
    for chunk in chunks:
        span = chunk["_source_span"]
        assert body[span["start"] : span["end"]] == chunk["content"]
    assert any("X" * 60 in chunk["content"] for chunk in chunks)


@pytest.mark.offline
def test_v_concurrency_peak_is_bounded():
    rec = _RecordingEmbedding()
    body = _multi_sentence_body(30)

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(),
            body,
            4000,
            embedding_func=rec.as_func(),
            embedding_batch_num=2,
            embedding_max_async=3,
        )

    asyncio.run(_run())

    assert len(rec.calls) == 15
    assert rec.peak_inflight <= 3


@pytest.mark.offline
def test_v_token_budget_is_adapter_side_only():
    """Pin the budget as BEST EFFORT, not a service-side guarantee.

    Two things outside the adapter's reach make the per-item token count
    unknowable here: the truncation uses LightRAG's general-purpose
    tokenizer, which need not be the embedding model's, and providers may
    rewrite the input afterwards (``openai_embed`` prepends
    ``document_prefix`` before running its own truncation). This test asserts
    the adapter-side bound holds and that the provider-side count can still
    exceed it — so nobody later restates this as a strong guarantee.
    """
    body = _body_with_long_sentence(200)
    budget = 32
    rec = _RecordingEmbedding(max_token_size=budget)

    async def _run():
        return await chunking_by_semantic_vector(
            _tok(), body, 4000, embedding_func=rec.as_func()
        )

    asyncio.run(_run())

    assert rec.calls
    # Adapter side, under the tokenizer the adapter was given.
    assert all(len(_tok().encode(text)) <= budget for text in rec.all_texts)

    # A provider whose tokenizer is denser than the adapter's sees more.
    denser = [2 * len(text) for text in rec.all_texts]
    assert max(denser) > budget

    # A provider that prepends a document prefix sees more, too.
    prefixed = [len("search_document: " + text) for text in rec.all_texts]
    assert max(prefixed) > budget


@pytest.mark.offline
def test_v_cancellation_before_the_bridge_future_exists_blocks_every_batch():
    """Cancelling before a future is published must still stick.

    Cancelling only "whatever is in flight" leaves a window open: the worker
    thread can be running the grouping, or the truncation pass, with no
    future published yet — so the cancellation is dropped, and the thread
    then publishes a fresh one and dispatches every batch of a document
    whose task is already gone.

    The gated tokenizer parks the thread inside ``_truncate``, which is
    reached before publication, making that window deterministic. (The
    narrower case of a still-QUEUED ``to_thread`` needs no handling of its
    own: ``ThreadPoolExecutor.cancel`` succeeds while a work item is queued,
    so the callable never runs.)
    """
    body = _multi_sentence_body(12)
    rec = _RecordingEmbedding()

    class _GatedTokenizerImpl(TokenizerInterface):
        """1 char == 1 token, but the first encode parks the caller."""

        def __init__(self, entered: threading.Event, hold: threading.Event) -> None:
            self.entered = entered
            self.hold = hold
            self.first = True

        def encode(self, content: str):
            if self.first:
                self.first = False
                self.entered.set()
                self.hold.wait(10)
            return [ord(ch) for ch in content]

        def decode(self, tokens):
            return "".join(chr(t) for t in tokens)

    async def _run():
        entered = threading.Event()
        hold = threading.Event()
        tokenizer = Tokenizer("gated", _GatedTokenizerImpl(entered, hold))

        task = asyncio.create_task(
            chunking_by_semantic_vector(
                tokenizer,
                body,
                4000,
                embedding_func=rec.as_func(),
                embedding_batch_num=4,
            )
        )
        while not entered.is_set():
            await asyncio.sleep(0.01)
        # Inside _truncate: the grouping is running, nothing published yet.
        assert rec.calls == [], "no batch should have been dispatched yet"

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        hold.set()
        # Loop stays alive on purpose: this is where the batches would
        # complete if the thread were still allowed to schedule work.
        await asyncio.sleep(0.3)

    asyncio.run(_run())

    assert rec.calls == [], "batches were dispatched after the task was cancelled"


@pytest.mark.offline
@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ("他说：“好。”然后走了。", ["他说：“好。”", "然后走了。"]),
        ("「行こう。」と彼は言った。", ["「行こう。」", "と彼は言った。"]),
        ("（見よ。）次の文。", ["（見よ。）", "次の文。"]),
        ("她问：“真的吗？”我说：‘是的！’", ["她问：“真的吗？”", "我说：‘是的！’"]),
        ("第一句。第二句！第三句？", ["第一句。", "第二句！", "第三句？"]),
        # Two closing marks stay with the sentence; three keep it joined to
        # the next one (a lookbehind is fixed-width).
        ("（他说：“好。”）然后走了。", ["（他说：“好。”）", "然后走了。"]),
        ("（“「好。」”）然后。", ["（“「好。」”）然后。"]),
        # A straight quote also opens quotes, so it is not a closing mark.
        ('他说："好。"然后走了。', ['他说："好。', '"然后走了。']),
        (
            "One sentence. Two 0.95 three! Four",
            ["One sentence.", "Two 0.95 three!", "Four"],
        ),
        # English: the whitespace split moves past one or two closing marks,
        # straight quotes included, instead of not splitting at all.
        ('He said, "Stop." Then he left.', ['He said, "Stop."', "Then he left."]),
        ("“Is it?” she asked. Yes.", ["“Is it?”", "she asked.", "Yes."]),
        ("(See above.) Next one.", ["(See above.)", "Next one."]),
        ("He wrote: ‘(sic.)’ Then stopped.", ["He wrote: ‘(sic.)’", "Then stopped."]),
        ("'Done.' [Ok.] Next.", ["'Done.'", "[Ok.]", "Next."]),
        # Arabic and Urdu end a sentence with their own question mark and full
        # stop, which are not ASCII ``?`` and ``.``; a closing mark after them
        # moves the split as it does after ``?``.
        (
            "ما اسمك؟ اسمي علي. (أين تسكن؟) في بغداد!",
            ["ما اسمك؟", "اسمي علي.", "(أين تسكن؟)", "في بغداد!"],
        ),
        (
            "یہ پہلا جملہ ہے۔ یہ دوسرا ہے۔ تیسرا؟",
            ["یہ پہلا جملہ ہے۔", "یہ دوسرا ہے۔", "تیسرا؟"],
        ),
    ],
)
def test_default_sentence_split_keeps_a_closing_mark_with_its_sentence(text, sentences):
    """One or two closing quotes or brackets after ``。？！`` or ``.?!`` end the
    sentence, they do not start the next one.

    Arabic ``؟`` and Urdu ``۔`` end a sentence like ``?`` and ``.``.

    The default split matched right after the terminator, so ``好。”然后``
    became ``好。`` and ``”然后``: when a semantic breakpoint fell there, a V
    chunk started with the stray ``”``. The English branch never split
    ``"Stop." Then``, since the whitespace follows the quote, not the period,
    so the two sentences were embedded as one. Considered extending
    ``test_v_chunker_spans_repeated_sentences_and_number_of_chunks``, but it
    checks span bookkeeping on English text, and no existing test pins what
    the default regex splits, so this is a new one.
    """
    pieces = [p for p in re.split(DEFAULT_SENTENCE_SPLIT_REGEX, text) if p]
    assert pieces == sentences
