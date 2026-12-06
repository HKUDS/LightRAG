"""OpenAI usage reports reach the token tracker: prompt-cache counts are
forwarded, and a response without usage records no call."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from lightrag.llm import openai
from lightrag.utils import TokenTracker

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


# Both call sites share one helper, so the absent / reported-zero branches are
# pinned on the non-streaming path; the streaming case proves its call site uses
# that helper. The SDK defaults ``usage`` to None, so ``hasattr(response,
# "usage")`` is always true; "no-usage" pins that a usage-less response is
# not counted as a zero-token call.
@pytest.mark.parametrize(
    ("stream", "cached_tokens", "reports_usage"),
    [
        pytest.param(False, None, True, id="absent"),
        pytest.param(False, 0, True, id="reported-zero"),
        pytest.param(False, 2, True, id="reported"),
        pytest.param(True, 2, True, id="stream-reported"),
        pytest.param(False, None, False, id="no-usage"),
    ],
)
async def test_openai_chat_reports_cached_prompt_tokens(
    monkeypatch, stream, cached_tokens, reports_usage
):
    usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
    if not reports_usage:
        usage = None
    elif cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    response = {"id": "completion", "model": "test-model", "created": 0}

    def respond(request):
        if not stream:
            return httpx.Response(
                200,
                json={
                    **response,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "answer"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                },
            )
        chunk = {**response, "object": "chat.completion.chunk"}
        events = [
            {
                **chunk,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "answer"},
                        "finish_reason": "stop",
                    }
                ],
            },
            {**chunk, "choices": [], "usage": usage},
        ]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events)
            + "data: [DONE]\n\n",
        )

    tracker = TokenTracker()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        sdk = AsyncOpenAI(
            api_key="placeholder",
            base_url="https://example.invalid/v1",
            http_client=http_client,
        )
        monkeypatch.setattr(openai, "create_openai_async_client", lambda **_: sdk)
        result = await openai.openai_complete_if_cache(
            "test-model",
            "extract entities",
            stream=stream,
            token_tracker=tracker,
        )
        if stream:
            result = "".join([part async for part in result])

    assert result == "answer"
    counts = tracker.get_usage()
    if not reports_usage:
        assert counts["call_count"] == 0
        return
    assert counts["call_count"] == 1
    assert counts["prompt_tokens"] == 4
    assert counts["total_tokens"] == 5
    if cached_tokens is None:
        assert "cached_prompt_tokens" not in counts
    else:
        assert counts["cached_prompt_tokens"] == cached_tokens


async def test_openai_embed_skips_token_tracker_when_usage_is_none(monkeypatch):
    body = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}],
        "model": "test-embedding",
        "usage": None,
    }
    tracker = TokenTracker()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    ) as http_client:
        sdk = AsyncOpenAI(
            api_key="placeholder",
            base_url="https://example.invalid/v1",
            http_client=http_client,
        )
        monkeypatch.setattr(openai, "create_openai_async_client", lambda **_: sdk)
        result = await openai.openai_embed.func(
            ["hello"], model="test-embedding", token_tracker=tracker
        )

    assert result.tolist() == [[1.0, 2.0]]
    assert tracker.get_usage()["call_count"] == 0
