"""A usage object without ``total_tokens`` must not be recorded as 0 total.

``TokenTracker.add_usage`` estimates a missing total from the components, but
the OpenAI-family producers used to coerce the omission to a literal 0, so a
compatible gateway that omits the total got its call recorded as 0 total
tokens while prompt and completion were non-zero.

Why new tests instead of extending the existing ones:
``test_openai_cached_prompt_tokens.py`` drives the binding through the real
OpenAI SDK, whose ``CompletionUsage`` requires ``total_tokens``, so a missing
total can never reach the code under test there; and
``test_openai_embed_special_token.py``'s fake client returns no usage at all.
Both paths need a fake client returning a duck-typed usage object, which no
existing test builds.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import lightrag.llm.openai as openai_module
from lightrag.utils import TokenTracker

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

MODEL = "missing-total-chat"
EMBED_MODEL = "text-embedding-3-small"


def _chat_completion(usage):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="answer"),
                finish_reason="stop",
            )
        ],
        usage=usage,
    )


class _FakeChatClient:
    """Returns duck-typed completions; the usage object may omit the total."""

    def __init__(self, completion=None, chunks=None):
        self._completion = completion
        self._chunks = chunks
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.closed = False

    async def close(self):
        self.closed = True

    async def create(self, **kwargs):
        if kwargs.get("stream"):
            return _FakeStream(self._chunks)
        return self._completion


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    async def aclose(self):
        return None


def _content_chunk(content, finish_reason=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content, reasoning_content=""),
                finish_reason=finish_reason,
            )
        ],
    )


def _usage_chunk(usage):
    return SimpleNamespace(choices=[], usage=usage)


@pytest.mark.parametrize(
    ("usage", "expected_total"),
    [
        pytest.param(
            SimpleNamespace(prompt_tokens=120, completion_tokens=45),
            165,
            id="missing-total-is-summed",
        ),
        pytest.param(
            SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=0),
            0,
            id="reported-zero-is-kept",
        ),
        pytest.param(
            SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=200),
            200,
            id="reported-total-is-kept",
        ),
    ],
)
async def test_chat_non_streaming_missing_total_is_summed(
    monkeypatch, usage, expected_total
):
    tracker = TokenTracker()
    client = _FakeChatClient(completion=_chat_completion(usage))
    monkeypatch.setattr(openai_module, "create_openai_async_client", lambda **_: client)

    result = await openai_module.openai_complete_if_cache(
        model=MODEL, prompt="hello", token_tracker=tracker
    )

    assert result == "answer"
    assert tracker.get_usage()["total_tokens"] == expected_total
    assert tracker.get_usage()["prompt_tokens"] == 120
    assert tracker.get_usage()["completion_tokens"] == 45
    assert client.closed is True


@pytest.mark.parametrize(
    ("usage", "expected_total"),
    [
        pytest.param(
            SimpleNamespace(prompt_tokens=120, completion_tokens=45),
            165,
            id="missing-total-is-summed",
        ),
        pytest.param(
            SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=0),
            0,
            id="reported-zero-is-kept",
        ),
    ],
)
async def test_chat_streaming_missing_total_is_summed(
    monkeypatch, usage, expected_total
):
    tracker = TokenTracker()
    chunks = [
        _content_chunk("answer", finish_reason="stop"),
        _usage_chunk(usage),
    ]
    client = _FakeChatClient(chunks=chunks)
    monkeypatch.setattr(openai_module, "create_openai_async_client", lambda **_: client)

    result = await openai_module.openai_complete_if_cache(
        model=MODEL, prompt="hello", stream=True, token_tracker=tracker
    )
    text = "".join([part async for part in result])

    assert text == "answer"
    assert tracker.get_usage()["total_tokens"] == expected_total
    assert client.closed is True


class _FakeEmbeddingClient:
    """Returns one embedding row plus a duck-typed usage object."""

    def __init__(self, usage):
        self._usage = usage
        self.embeddings = SimpleNamespace(create=self._create)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def _create(self, **params):
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.0, 1.0]) for _ in params["input"]],
            usage=self._usage,
        )


@pytest.mark.parametrize(
    ("usage", "expected_total"),
    [
        pytest.param(
            SimpleNamespace(prompt_tokens=120),
            120,
            id="missing-total-is-summed",
        ),
        pytest.param(
            SimpleNamespace(prompt_tokens=120, total_tokens=0),
            0,
            id="reported-zero-is-kept",
        ),
    ],
)
async def test_embed_missing_total_is_summed(monkeypatch, usage, expected_total):
    tracker = TokenTracker()
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        lambda **_: _FakeEmbeddingClient(usage),
    )

    vectors = await openai_module.openai_embed.func(
        ["hello world"],
        model=EMBED_MODEL,
        api_key="test-key",
        token_tracker=tracker,
    )

    assert np.asarray(vectors).shape == (1, 2)
    assert tracker.get_usage()["total_tokens"] == expected_total
    assert tracker.get_usage()["prompt_tokens"] == 120
