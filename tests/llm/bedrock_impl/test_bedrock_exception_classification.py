"""Regression test for Bedrock connection-closed exception classification.

aiobotocore's HTTP session translates a dropped-mid-request server
connection (``ServerDisconnectedError`` / ``aiohttp.ClientPayloadError`` /
a malformed status line) into ``botocore.exceptions.ConnectionClosedError``.
That exception does not subclass ``botocore.exceptions.ConnectionError``, so
``_handle_bedrock_exception`` must check for it explicitly or it falls
through to the generic, non-retryable ``BedrockError`` branch and the
``@retry`` decorator on ``bedrock_complete_if_cache`` never retries it.

Once the retries are exhausted, both retrying entry points must raise the
classified ``Bedrock*`` error itself, never a ``tenacity.RetryError``. A
throughput 429 is waited out within the call's timeout on the shared schedule
(pinned in tests/llm/openai_impl/test_openai_permanent_rate_limit.py).
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from botocore.exceptions import ClientError, ConnectionClosedError

from lightrag.llm.bedrock import (
    BedrockConnectionError,
    BedrockRateLimitError,
    bedrock_complete_if_cache,
    bedrock_embed,
)

pytestmark = pytest.mark.offline

_ENDPOINT = "https://bedrock-runtime.example.com"


@pytest.fixture(autouse=True)
def recorded_sleeps(monkeypatch):
    """Record the waits tenacity schedules instead of sleeping through them.

    The Titan path copies ``bedrock_embed``'s retrying per request, and a copy
    keeps this sleep.
    """
    sleeps: list[float] = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(bedrock_complete_if_cache.retry, "sleep", sleep)
    monkeypatch.setattr(bedrock_embed.func.retry, "sleep", sleep)
    return sleeps


def _throttled(message="Too many requests, please wait before trying again."):
    return ClientError(
        {
            "Error": {"Code": "ThrottlingException", "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": 429},
        },
        "Converse",
    )


class _FlakyConnectionClient:
    """Fake Bedrock client whose converse() raises ``exc`` N times."""

    def __init__(self, calls: list[int], failures: int, exc: Exception):
        self._calls = calls
        self._failures = failures
        self._exc = exc

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def converse(self, **kwargs):
        self._calls.append(1)
        if len(self._calls) <= self._failures:
            raise self._exc
        return {
            "output": {"message": {"content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {},
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected", "timeout", "expected_sleeps"),
    [
        pytest.param(
            ConnectionClosedError(endpoint_url=_ENDPOINT),
            BedrockConnectionError,
            None,
            [4, 4, 4, 8],
            id="dropped-connection",
        ),
        # A throttle backs off until the next wait would overrun the timeout
        # the LLM queue was sized from. It used to stop at 4, 4, 4, 8.
        pytest.param(
            _throttled(), BedrockRateLimitError, 60, [4, 8, 16, 32], id="throttling"
        ),
        # botocore retries every 429, but it is told not to inside @retry,
        # so a 429 with no specific code (ModelNotReadyException) must be
        # retried here. Past the budget a 429 still gets the five attempts
        # every transient error gets.
        pytest.param(
            ClientError(
                {
                    "Error": {"Code": "ModelNotReadyException", "Message": "loading"},
                    "ResponseMetadata": {"HTTPStatusCode": 429},
                },
                "Converse",
            ),
            BedrockRateLimitError,
            10,
            [4, 4, 4, 8],
            id="any-429-short-timeout",
        ),
        # A per-day quota does not refill within the timeout: it keeps the
        # transient schedule.
        pytest.param(
            _throttled("Too many tokens per day, please wait before trying again."),
            BedrockRateLimitError,
            None,
            [4, 4, 4, 8],
            id="tokens-per-day",
        ),
    ],
)
async def test_bedrock_complete_if_cache_reraises_after_retry_exhaustion(
    monkeypatch, recorded_sleeps, exc, expected, timeout, expected_sleeps
):
    """A retryable failure is retried, and exhaustion surfaces it unwrapped.

    The attempts prove the retry; the raised type proves both the
    classification and ``reraise=True``.
    """
    monkeypatch.delenv("AWS_REGION", raising=False)

    calls: list[int] = []
    fake_session = SimpleNamespace(
        client=lambda *_args, **_kwargs: _FlakyConnectionClient(
            calls, failures=10, exc=exc
        )
    )
    # ``timeout`` plays LightRAG's LLM queue: ``default_llm_timeout`` is what
    # the queue was sized from.
    hashing_kv = SimpleNamespace(global_config={"default_llm_timeout": timeout})
    with (
        patch("lightrag.llm.bedrock.aioboto3.Session", return_value=fake_session),
        pytest.raises(expected),
    ):
        await bedrock_complete_if_cache(
            model="bedrock-model", prompt="hello", hashing_kv=hashing_kv
        )

    assert recorded_sleeps == expected_sleeps
    assert len(calls) == len(expected_sleeps) + 1


class _FlakyEmbeddingClient:
    """Fake Titan client recording each request's text.

    invoke_model() raises ``exc`` (a dropped connection by default) on the
    call indices in ``failures`` (every call when None) and otherwise answers
    a one-value embedding.
    """

    def __init__(
        self,
        sent: list[str],
        failures: set[int] | None = None,
        exc: Exception | None = None,
    ):
        self._sent = sent
        self._failures = failures
        self._exc = exc or ConnectionClosedError(endpoint_url=_ENDPOINT)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def invoke_model(self, **kwargs):
        index = len(self._sent)
        self._sent.append(json.loads(kwargs["body"])["inputText"])
        if self._failures is None or index in self._failures:
            raise self._exc
        body = SimpleNamespace(json=AsyncMock(return_value={"embedding": [index]}))
        return {"body": body}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected", "failures", "sent_texts", "expected_sleeps"),
    [
        # Five requests for the first text, none for the second, prove that
        # the batch is not retried on top of the request.
        pytest.param(
            None,
            BedrockConnectionError,
            None,
            ["first"] * 5,
            [4, 4, 4, 8],
            id="dropped-connection",
        ),
        # A throttle backs off 4, 8, 16 s within the 30 s default embedding
        # timeout, then gets the floor's fifth attempt.
        pytest.param(
            _throttled(),
            BedrockRateLimitError,
            None,
            ["first"] * 5,
            [4, 8, 16, 8],
            id="throttling",
        ),
        # The budget is the batch's: after the first text waited 4 + 8 s, the
        # second has 18 s left instead of a fresh 30 s.
        pytest.param(
            _throttled(),
            BedrockRateLimitError,
            {0, 1} | set(range(3, 20)),
            ["first"] * 3 + ["second"] * 5,
            [4, 8, 4, 8, 4, 8],
            id="throttling-batch-budget",
        ),
    ],
)
async def test_bedrock_embed_retries_then_reraises_dropped_connection(
    monkeypatch, recorded_sleeps, exc, expected, failures, sent_texts, expected_sleeps
):
    """A failing Titan request is retried on its own, then raised unwrapped."""
    monkeypatch.delenv("AWS_REGION", raising=False)

    sent: list[str] = []
    fake_session = SimpleNamespace(
        client=lambda *_args, **_kwargs: _FlakyEmbeddingClient(sent, failures, exc)
    )
    with (
        patch("lightrag.llm.bedrock.aioboto3.Session", return_value=fake_session),
        pytest.raises(expected),
    ):
        await bedrock_embed(texts=["first", "second"])

    assert sent == sent_texts
    assert recorded_sleeps == expected_sleeps


@pytest.mark.asyncio
async def test_bedrock_embed_retries_titan_request_without_resending_batch(
    monkeypatch,
):
    """A transient failure on a later text resends only that text."""
    monkeypatch.delenv("AWS_REGION", raising=False)

    sent: list[str] = []
    fake_session = SimpleNamespace(
        client=lambda *_args, **_kwargs: _FlakyEmbeddingClient(sent, failures={1})
    )
    with patch("lightrag.llm.bedrock.aioboto3.Session", return_value=fake_session):
        # .func: the one-value fake vectors would fail EmbeddingFunc's
        # dimension check.
        result = await bedrock_embed.func(texts=["a", "b", "c"])

    assert sent == ["a", "b", "b", "c"]
    assert result.tolist() == [[0], [2], [3]]
