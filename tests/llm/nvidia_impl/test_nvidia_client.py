"""nvidia_openai_embed's per-call AsyncOpenAI client and its @retry wrapper.

The client is held in an ``async with`` so its httpx pool is released on
every exit path. The success path is pinned by
``test_nvidia_embedding.py`` (``client.is_closed()`` on a real SDK
client); the error path is pinned here, on every retry attempt.
"""

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai._base_client as openai_base_client
import pytest
from openai import (
    APIStatusError,
    AsyncOpenAI,
    ConflictError,
    InternalServerError,
    RateLimitError,
)
from tenacity import wait_none

from lightrag.llm import nvidia_openai
from lightrag.llm.nvidia_openai import nvidia_openai_embed

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class _FakeAsyncOpenAI:
    """Mimics ``AsyncOpenAI`` as an async context manager that closes on exit."""

    def __init__(self, *, create):
        self.embeddings = SimpleNamespace(create=create)
        self.close = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()


_BUDGET_EXCEEDED_BODY = {
    "message": "Budget has been exceeded! Team=abc Max budget: 180.0",
    "type": "budget_exceeded",
    "param": None,
    "code": "429",
}


@pytest.mark.parametrize(
    "body, attempts",
    [(None, 4), (_BUDGET_EXCEEDED_BODY, 1)],
    ids=["throttle", "spend-stop"],
)
async def test_rate_limit_reraises_the_sdk_error(monkeypatch, body, attempts):
    """The caller gets the SDK's own RateLimitError, not tenacity.RetryError,
    and every attempt has closed its client. An ordinary 429 is retried on
    openai_embed's 429 schedule (4 + 8 + 16 s fit the default 30 s embedding
    timeout); a permanent spend stop (LiteLLM ``budget_exceeded``) fails on
    the first, as ``_is_retryable_rate_limit_error`` does for openai.py."""
    monkeypatch.setattr(nvidia_openai_embed.func.retry, "wait", wait_none())
    request = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/embeddings")
    error = RateLimitError(
        "rate limited", response=httpx.Response(429, request=request), body=body
    )
    fake = _FakeAsyncOpenAI(create=AsyncMock(side_effect=error))

    with patch("lightrag.llm.nvidia_openai.AsyncOpenAI", return_value=fake):
        with pytest.raises(RateLimitError) as caught:
            await nvidia_openai_embed(texts=["hello"], api_key="k")

    assert caught.value is error
    assert fake.embeddings.create.await_count == attempts
    assert fake.close.await_count == attempts


@pytest.mark.parametrize(
    "status, error_type, attempts",
    [
        (429, RateLimitError, 4),
        (503, InternalServerError, 3),
        (408, APIStatusError, 3),
        (409, ConflictError, 3),
    ],
)
async def test_each_retry_attempt_sends_one_request(
    monkeypatch, status, error_type, attempts
):
    """@retry owns retries: the SDK must not retry inside an attempt, and the
    predicate must still retry every status the SDK's own loop retried."""
    monkeypatch.setattr(nvidia_openai_embed.func.retry, "wait", wait_none())
    monkeypatch.setattr(openai_base_client, "INITIAL_RETRY_DELAY", 0.001)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status, json={"error": {"message": "unavailable"}})

    def create_client(**kwargs):
        transport = httpx.MockTransport(respond)
        return AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **kwargs)

    monkeypatch.setattr(nvidia_openai, "AsyncOpenAI", create_client)

    with pytest.raises(error_type):
        await nvidia_openai_embed(texts=["hello"], api_key="k")

    assert len(requests) == attempts


async def test_explicit_api_key_is_request_local(monkeypatch):
    """An explicit NVIDIA key must not replace the process-wide OpenAI key."""
    monkeypatch.setenv("OPENAI_API_KEY", "shared-openai-key")
    fake = _FakeAsyncOpenAI(
        create=AsyncMock(
            return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.1])])
        )
    )

    with patch(
        "lightrag.llm.nvidia_openai.AsyncOpenAI", return_value=fake
    ) as client_cls:
        await nvidia_openai_embed.func.__wrapped__(
            texts=["hello"], api_key="request-nvidia-key"
        )

    client_cls.assert_called_once_with(
        max_retries=0,
        base_url="https://integrate.api.nvidia.com/v1",
        api_key="request-nvidia-key",
    )
    assert os.environ["OPENAI_API_KEY"] == "shared-openai-key"
