"""A caller-supplied httpx client must outlive an OpenAI Responses call.

``AsyncOpenAI.close()`` closes the underlying httpx client whoever built it,
so the driver must not close one passed in through
``openai_client_configs["http_client"]``: the next call, or a tenacity retry,
reusing it would fail with "Cannot send a request, as the client has been
closed". The stub-client tests pin the other paths (cancellation, streaming);
this one runs the real SDK over a shared transport. Chat Completions parity:
``tests/llm/openai_impl/test_openai_http_client_ownership.py``.
"""

from __future__ import annotations

import httpx
import pytest
from tenacity import wait_none

from lightrag.llm.openai_responses import openai_responses_complete_if_cache

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(openai_responses_complete_if_cache.retry, "wait", wait_none())


_RESPONSE_BODY = {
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
            "content": [{"type": "output_text", "text": "OK", "annotations": []}],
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


async def test_retry_and_success_keep_an_injected_http_client_open():
    """A failed attempt must not poison the client its retry reuses, and the
    successful attempt must leave it open for the caller's next call."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("transient blip", request=request)
        return httpx.Response(200, json=_RESPONSE_BODY)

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
