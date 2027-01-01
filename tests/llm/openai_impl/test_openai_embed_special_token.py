"""``openai_embed`` must not fail a batch over a literal special-token string.

``tiktoken``'s ``Encoding.encode`` defaults to ``disallowed_special=ALL``, so it
raises ``ValueError`` as soon as the text merely *contains* a marker such as
``"<|endoftext|>"``. ``openai_embed``'s truncation block ran that encode for
every non-empty text, so a single chunk of user content quoting the marker --
documentation, notes, captured model output -- failed the whole embedding batch
regardless of length. Fixed by encoding the markers as ordinary text, which is
what every other tokenizing path in the codebase already does via
``lightrag.utils.Tokenizer.encode``.

A cut inside a code point can leave a trailing U+FFFD. The decoded input
must still fit the budget when the embedding service tokenizes it again.
"""

from types import SimpleNamespace

import pytest

from lightrag.llm.openai import _get_tiktoken_encoding_for_model, openai_embed

pytestmark = pytest.mark.offline

MODEL = "text-embedding-3-small"
MARKER = "<|endoftext|>"
REPLACEMENT = "�"


class _FakeEmbeddingClient:
    """Captures the ``input`` list that actually reaches the embeddings API."""

    def __init__(self, captured):
        self._captured = captured
        self.embeddings = SimpleNamespace(create=self._create)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def _create(self, **params):
        self._captured.append(params)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.0, 1.0]) for _ in params["input"]]
        )


async def _embed(monkeypatch, texts, *, max_token_size, **kwargs):
    """Drive the real ``openai_embed`` body; return the texts sent to the API.

    ``.func`` unwraps ``@wrap_embedding_func_with_attrs`` so the fake client's
    2-element vectors do not trip the wrapper's dimension check.
    """
    captured = []
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        lambda **_: _FakeEmbeddingClient(captured),
    )
    await openai_embed.func(
        texts, model=MODEL, api_key="test-key", max_token_size=max_token_size, **kwargs
    )
    assert len(captured) == 1
    return captured[0]["input"]


def _token_count(text):
    encoding = _get_tiktoken_encoding_for_model(MODEL)
    # disallowed_special=() so this measurement is of the budget, never of
    # tiktoken's special-token guard.
    return len(encoding.encode(text, disallowed_special=()))


# ---------------------------------------------------------------------------
# Fix proof: each of these raises ValueError before the fix.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_offending_text_does_not_fail_its_batch_siblings(monkeypatch):
    """The old failure took down the whole batch, not just the offending item."""
    texts = ["a perfectly ordinary chunk", f"another chunk mentioning {MARKER}"]

    assert await _embed(monkeypatch, texts, max_token_size=8192) == texts


@pytest.mark.asyncio
async def test_oversized_text_containing_a_special_token(monkeypatch):
    """Truncation and the marker in one input: encode, then cut to budget."""
    text = f"filler words here {MARKER} more filler " * 40
    budget = 24

    (sent,) = await _embed(monkeypatch, [text], max_token_size=budget)

    assert sent != text
    assert _token_count(sent) <= budget


# ---------------------------------------------------------------------------
# The budget applies to the text sent to the API.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_truncation_still_fills_the_budget(monkeypatch):
    """No under-fill: the cut is at a token boundary, so the budget is used up.

    This is why the token-slice truncation is kept rather than replaced by a
    character-prefix scheme, which can only ever land at or below the budget.
    """
    text = "hello world " * 100
    budget = 24

    (sent,) = await _embed(monkeypatch, [text], max_token_size=budget)

    assert _token_count(sent) == budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "budget", "prefix"),
    [
        pytest.param(
            "hello world " * 10 + "\U0001f44d" * 5,
            24,
            "hello world " * 10 + "\U0001f44d",
            id="split-emoji",
        ),
        # In cl100k_base the eighth token holds " ра" and the first
        # byte of "д". Even without the replacement, " ра" takes two tokens.
        pytest.param(f"{MARKER} радиус", 8, f"{MARKER} р", id="split-cyrillic"),
        # The first token contains the Khmer coeng and part of the next
        # letter. The coeng alone would need two tokens.
        pytest.param("\u17d2\u1780", 1, "", id="no-whole-character-fits"),
    ],
)
async def test_a_cut_inside_a_code_point_stays_within_budget(
    monkeypatch, text, budget, prefix
):
    (sent,) = await _embed(monkeypatch, [text], max_token_size=budget)

    assert sent
    assert sent.count(REPLACEMENT) <= 1
    assert REPLACEMENT not in sent[:-1]
    assert _token_count(sent) <= budget
    assert sent.removesuffix(REPLACEMENT) == prefix


@pytest.mark.asyncio
async def test_text_within_budget_and_empty_text_are_passed_through(monkeypatch):
    sent = await _embed(monkeypatch, ["", "a short sentence"], max_token_size=8192)

    assert sent == ["", "a short sentence"]


@pytest.mark.asyncio
async def test_prefix_is_applied_before_truncation(monkeypatch):
    """The budget covers the prefix, so the prefix cannot push the input over."""
    prefix = "search_document: "
    budget = 12

    (sent,) = await _embed(
        monkeypatch,
        ["hello world " * 10],
        max_token_size=budget,
        context="document",
        document_prefix=prefix,
    )

    assert sent.startswith(prefix)
    assert _token_count(sent) <= budget
