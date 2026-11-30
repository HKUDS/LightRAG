"""Regression test for Bedrock connection-closed exception classification.

aiobotocore's HTTP session translates a dropped-mid-request server
connection (``ServerDisconnectedError`` / ``aiohttp.ClientPayloadError`` /
a malformed status line) into ``botocore.exceptions.ConnectionClosedError``.
That exception does not subclass ``botocore.exceptions.ConnectionError``, so
``_handle_bedrock_exception`` must check for it explicitly or it falls
through to the generic, non-retryable ``BedrockError`` branch and the
``@retry`` decorator on ``bedrock_complete_if_cache`` never retries it.

Once the retries are exhausted, both retrying entry points must raise the
classified ``Bedrock*`` error itself, never a ``tenacity.RetryError``.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from botocore.exceptions import ClientError, ConnectionClosedError
from tenacity import wait_none

from lightrag.llm.bedrock import (
    BedrockConnectionError,
    BedrockRateLimitError,
    bedrock_complete_if_cache,
    bedrock_embed,
)

pytestmark = pytest.mark.offline

_ENDPOINT = "https://bedrock-runtime.example.com"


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
    ("exc", "expected"),
    [
        pytest.param(
            ConnectionClosedError(endpoint_url=_ENDPOINT),
            BedrockConnectionError,
            id="dropped-connection",
        ),
        # botocore retries every 429, but it is told not to inside @retry,
        # so a 429 with no specific code (ModelNotReadyException) must be
        # retried here.
        pytest.param(
            ClientError(
                {
                    "Error": {"Code": "ModelNotReadyException", "Message": "loading"},
                    "ResponseMetadata": {"HTTPStatusCode": 429},
                },
                "Converse",
            ),
            BedrockRateLimitError,
            id="any-429",
        ),
    ],
)
async def test_bedrock_complete_if_cache_reraises_after_retry_exhaustion(
    monkeypatch, exc, expected
):
    """A retryable failure is retried, and exhaustion surfaces it unwrapped.

    Five attempts prove the retry; the raised type proves both the
    classification and ``reraise=True``.
    """
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setattr(bedrock_complete_if_cache.retry, "wait", wait_none())

    calls: list[int] = []
    fake_session = SimpleNamespace(
        client=lambda *_args, **_kwargs: _FlakyConnectionClient(
            calls, failures=5, exc=exc
        )
    )
    with (
        patch("lightrag.llm.bedrock.aioboto3.Session", return_value=fake_session),
        pytest.raises(expected),
    ):
        await bedrock_complete_if_cache(model="bedrock-model", prompt="hello")

    assert len(calls) == 5


class _FlakyEmbeddingClient:
    """Fake Titan client recording each request's text.

    invoke_model() drops the connection on the call indices in ``failures``
    (every call when None) and otherwise answers a one-value embedding.
    """

    def __init__(self, sent: list[str], failures: set[int] | None = None):
        self._sent = sent
        self._failures = failures

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def invoke_model(self, **kwargs):
        index = len(self._sent)
        self._sent.append(json.loads(kwargs["body"])["inputText"])
        if self._failures is None or index in self._failures:
            raise ConnectionClosedError(endpoint_url=_ENDPOINT)
        body = SimpleNamespace(json=AsyncMock(return_value={"embedding": [index]}))
        return {"body": body}


@pytest.mark.asyncio
async def test_bedrock_embed_retries_then_reraises_dropped_connection(monkeypatch):
    """A failing Titan request is retried on its own, then raised unwrapped.

    Five requests for the first text, none for the second, prove that the
    batch is not retried on top of the request.
    """
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setattr(bedrock_embed.func.retry, "wait", wait_none())

    sent: list[str] = []
    fake_session = SimpleNamespace(
        client=lambda *_args, **_kwargs: _FlakyEmbeddingClient(sent)
    )
    with (
        patch("lightrag.llm.bedrock.aioboto3.Session", return_value=fake_session),
        pytest.raises(BedrockConnectionError),
    ):
        await bedrock_embed(texts=["first", "second"])

    assert sent == ["first"] * 5


@pytest.mark.asyncio
async def test_bedrock_embed_retries_titan_request_without_resending_batch(
    monkeypatch,
):
    """A transient failure on a later text resends only that text."""
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setattr(bedrock_embed.func.retry, "wait", wait_none())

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
