"""Tests for the optional ``fast-text-splitter`` backend of the R chunker.

``tests/chunker/test_chunker_recursive_character.py`` covers the built-in
LangChain mirror; this file covers the swap to the optional C++ split loop:
which implementation runs, the exact keyword arguments it receives, how its
spans are mapped, and that a failing accelerator degrades to the mirror
loudly and once.

The stub tests run everywhere because they inject a fake ``RecursiveSplitter``;
only the last test needs the real package and is skipped without it.
"""

import pytest

pytest.importorskip("langchain_text_splitters")

from lightrag.chunker import recursive_character as rc  # noqa: E402
from lightrag.chunker.recursive_character import (  # noqa: E402
    chunking_by_recursive_character,
    is_fast_backend_available,
)
from lightrag.utils import Tokenizer, TokenizerInterface  # noqa: E402


class _CharTokenizer(TokenizerInterface):
    """1 char ≈ 1 token; lets assertions reason in terms of input length."""

    def encode(self, content: str):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


def _tok() -> Tokenizer:
    return Tokenizer("char-tokenizer", _CharTokenizer())


class _StubSplitter:
    """Records construction kwargs; returns spans chosen by the test."""

    calls: list[dict] = []
    spans: list[tuple[str, int, int]] = []
    error: Exception | None = None

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)
        if type(self).error is not None:
            raise type(self).error

    def split_spans(self, text):
        return list(type(self).spans)


@pytest.fixture
def stub_fast_backend(monkeypatch):
    """Install :class:`_StubSplitter` as the optional backend.

    Also resets the process-wide failure latch so one test cannot disable the
    backend for the rest of the session; ``monkeypatch`` restores both.
    """
    _StubSplitter.calls = []
    _StubSplitter.spans = []
    _StubSplitter.error = None
    monkeypatch.setattr(rc, "_FastRecursiveSplitter", _StubSplitter)
    monkeypatch.setattr(rc, "_fast_backend_disabled", False)
    return _StubSplitter


@pytest.mark.offline
def test_fast_backend_spans_become_chunks_verbatim(stub_fast_backend):
    """The backend's ``(chunk, start, end)`` triples are the chunk rows.

    The stub deliberately returns spans the mirror would never produce from
    this text, so a silent fallback to the mirror cannot pass this test.
    """
    body = "AAAAA\n\nBBBBB\n\nCCCCC"
    stub_fast_backend.spans = [(body[7:12], 7, 12), (body[14:19], 14, 19)]

    chunks = chunking_by_recursive_character(
        _tok(), body, chunk_token_size=100, chunk_overlap_token_size=0
    )

    assert [c["content"] for c in chunks] == ["BBBBB", "CCCCC"]
    assert [c["_source_span"] for c in chunks] == [
        {"start": 7, "end": 12},
        {"start": 14, "end": 19},
    ]
    assert [c["chunk_order_index"] for c in chunks] == [0, 1]
    assert [c["tokens"] for c in chunks] == [5, 5]
    assert len(stub_fast_backend.calls) == 1


@pytest.mark.offline
def test_fast_backend_receives_the_langchain_resolved_settings(stub_fast_backend):
    """The cascade, sizes and flags handed over are LangChain's, not defaults.

    ``separators=None`` must resolve to LangChain's four-entry cascade and a
    custom cascade must survive bounding; the length function must still be the
    token-counting closure, not a character count.
    """
    tokenizer = _tok()

    chunking_by_recursive_character(
        tokenizer, "alpha beta", chunk_token_size=30, chunk_overlap_token_size=7
    )
    kwargs = stub_fast_backend.calls[-1]
    assert kwargs["separators"] == ["\n\n", "\n", " ", ""]
    assert kwargs["chunk_size"] == 30
    assert kwargs["chunk_overlap"] == 7
    assert kwargs["keep_separator"] is True
    assert kwargs["strip_whitespace"] is True
    assert kwargs["length_function"]("abcd") == 4

    chunking_by_recursive_character(
        tokenizer,
        "alpha|beta",
        chunk_token_size=30,
        chunk_overlap_token_size=7,
        separators=["|", ""],
    )
    assert stub_fast_backend.calls[-1]["separators"] == ["|", ""]


@pytest.mark.offline
def test_langchain_backend_never_touches_the_fast_backend(stub_fast_backend):
    """``backend="langchain"`` is the documented escape hatch."""
    body = "Alpha section.\n\nBeta section."

    forced = chunking_by_recursive_character(
        _tok(),
        body,
        chunk_token_size=100,
        chunk_overlap_token_size=0,
        backend="langchain",
    )
    assert stub_fast_backend.calls == []

    # The stub now answers, and its single whole-text span is what the mirror
    # also produces for a body that fits a single chunk.
    stub_fast_backend.spans = [(body, 0, len(body))]
    stubbed = chunking_by_recursive_character(
        _tok(), body, chunk_token_size=100, chunk_overlap_token_size=0
    )
    assert len(stub_fast_backend.calls) == 1
    assert forced == stubbed


@pytest.mark.offline
def test_fast_backend_failure_falls_back_once_with_a_warning(
    stub_fast_backend, lightrag_log_records
):
    """A raising accelerator must not fail ingestion, and must not retry per text.

    The output must equal the mirror's exactly, the failure must be reported
    once with the exception type, and the backend must stay off afterwards so a
    systematic failure cannot log (or pay for) an attempt per document.
    """
    body = "Alpha section.\n\nBeta section.\n\nGamma section."
    expected = chunking_by_recursive_character(
        _tok(),
        body,
        chunk_token_size=22,
        chunk_overlap_token_size=6,
        backend="langchain",
    )
    stub_fast_backend.error = RuntimeError("boom")

    got = chunking_by_recursive_character(
        _tok(), body, chunk_token_size=22, chunk_overlap_token_size=6
    )
    assert got == expected
    assert len(stub_fast_backend.calls) == 1
    assert is_fast_backend_available() is False

    warnings = [
        record
        for record in lightrag_log_records
        if record.levelname == "WARNING" and "fast-text-splitter" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "RuntimeError: boom" in warnings[0].getMessage()

    # The latch holds: the next document never constructs the backend again.
    again = chunking_by_recursive_character(
        _tok(), body, chunk_token_size=22, chunk_overlap_token_size=6
    )
    assert again == expected
    assert len(stub_fast_backend.calls) == 1


@pytest.mark.offline
def test_fast_backend_empty_result_falls_back_to_the_mirror(stub_fast_backend):
    """An empty split must not become the degraded single-chunk fallback.

    The backend answering ``[]`` for non-blank text means it lost the text; the
    mirror's real chunks must be emitted instead of the all-or-nothing row the
    chunker would otherwise produce (and warn about) when a splitter returns
    nothing.
    """
    body = "Alpha section.\n\nBeta section.\n\nGamma section."
    expected = chunking_by_recursive_character(
        _tok(),
        body,
        chunk_token_size=14,
        chunk_overlap_token_size=0,
        backend="langchain",
    )
    stub_fast_backend.spans = []

    got = chunking_by_recursive_character(
        _tok(), body, chunk_token_size=14, chunk_overlap_token_size=0
    )

    assert len(expected) > 1
    assert got == expected
    assert len(stub_fast_backend.calls) == 1


@pytest.mark.offline
def test_unknown_backend_name_is_rejected():
    body = "Alpha section.\n\nBeta section."

    with pytest.raises(ValueError, match=r"backend must be 'auto' or 'langchain'"):
        chunking_by_recursive_character(
            _tok(),
            body,
            chunk_token_size=100,
            chunk_overlap_token_size=0,
            backend="fastest",
        )


@pytest.mark.offline
def test_installed_fast_backend_matches_the_mirror():
    """Parity pin for the real package, in environments that install it.

    Skipped where ``fast-text-splitter`` is absent (it is optional and not a
    test dependency), but this is the only test that can catch a drift between
    the C++ loop and this repository's mirror, so anyone who installs the
    accelerator to measure it gets the check for free.
    """
    pytest.importorskip("fast_text_splitter")

    body = (
        "Alpha section.\n\nBeta section keeps going.\n\n"
        + " ".join(f"word{i}" for i in range(600))
        + "\n\n節見出し。テキスト、テスト。\n\n"
        + "Tail repeats. Tail repeats. Tail repeats."
    )
    for chunk_size, overlap in ((21, 5), (64, 13), (300, 40)):
        fast = chunking_by_recursive_character(
            _tok(), body, chunk_token_size=chunk_size, chunk_overlap_token_size=overlap
        )
        mirror = chunking_by_recursive_character(
            _tok(),
            body,
            chunk_token_size=chunk_size,
            chunk_overlap_token_size=overlap,
            backend="langchain",
        )
        assert fast == mirror, f"size={chunk_size} overlap={overlap}"
        for chunk in fast:
            span = chunk["_source_span"]
            assert body[span["start"] : span["end"]] == chunk["content"]
