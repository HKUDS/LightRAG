"""Caller-supplied httpx clients must outlive an OpenAI Responses call.

``openai_responses_complete_if_cache`` closed the Responses client on every
success and failure path through an unconditional ``_close_quietly(client)``.
``AsyncOpenAI.close()`` is ``await self._client.aclose()`` regardless of who
built that client, so a client passed through
``openai_client_configs["http_client"]`` -- meant to be reused across calls,
e.g. for connection pooling under ``max_parallel_insert`` concurrency -- was
closed after the very first call. Every later call reusing that client then
raised ``RuntimeError: Cannot send a request, as the client has been closed.``

This mirrors the fix already applied to the Chat Completions driver (see
``tests/llm/openai_impl/test_openai_http_client_ownership.py``), which the
Responses driver never received.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from openai import APIConnectionError
from tenacity import wait_none

from lightrag.llm.openai_responses import openai_responses_complete_if_cache

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

_URL = "https://api.openai.com/v1/responses"


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(openai_responses_complete_if_cache.retry, "wait", wait_none())


def _response_body(text: str = "OK") -> dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "gpt-4o-mini",
        "status": "completed",
        "incomplete_details": None,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 0},
            "input_tokens_details": {"cached_tokens": 0},
        },
    }


@pytest.mark.asyncio
async def test_success_does_not_close_an_injected_http_client():
    """A caller-shared client must still work for a second call after a
    successful first one."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_response_body())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        first = await openai_responses_complete_if_cache(
            "gpt-4o-mini",
            "hi",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            openai_client_configs={"http_client": client, "max_retries": 0},
        )
        assert first == "OK"
        assert client.is_closed is False

        second = await openai_responses_complete_if_cache(
            "gpt-4o-mini",
            "hi again",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            openai_client_configs={"http_client": client, "max_retries": 0},
        )
        assert second == "OK"
        assert len(requests) == 2
        assert client.is_closed is False
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_error_does_not_close_an_injected_http_client():
    """A failed first attempt must not poison the client a retry, or a later
    caller, reuses."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("transient blip", request=request)
        return httpx.Response(200, json=_response_body())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await openai_responses_complete_if_cache(
            "gpt-4o-mini",
            "hi",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            openai_client_configs={"http_client": client, "max_retries": 0},
        )
        assert result == "OK"
        assert calls["n"] == 2
        assert client.is_closed is False
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_http_client_none_still_closes_the_sdk_owned_client(monkeypatch):
    """``http_client=None`` is not caller ownership: the SDK-built client must
    still be closed, matching the Chat Completions driver."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    request = httpx.Request("POST", _URL)
    error = APIConnectionError(request=request, message="boom")
    fake = SimpleNamespace(
        responses=SimpleNamespace(create=AsyncMock(side_effect=error)),
        close=AsyncMock(),
    )
    monkeypatch.setattr(
        "lightrag.llm.openai_responses.create_openai_async_client",
        lambda **_kwargs: fake,
    )

    with pytest.raises(APIConnectionError):
        await openai_responses_complete_if_cache.__wrapped__(
            model="gpt-4o-mini",
            prompt="hi",
            api_key="sk-test",
            openai_client_configs={"http_client": None},
        )

    fake.close.assert_awaited()
