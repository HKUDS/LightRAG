"""Provider prompt-cache counts reach the chat usage tracker."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from lightrag.llm import openai
from lightrag.utils import TokenTracker

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


# Both call sites share one helper, so the absent / reported-zero branches are
# pinned on the non-streaming path; the streaming case proves its call site uses
# that helper.
@pytest.mark.parametrize(
    ("stream", "cached_tokens"),
    [
        pytest.param(False, None, id="absent"),
        pytest.param(False, 0, id="reported-zero"),
        pytest.param(False, 2, id="reported"),
        pytest.param(True, 2, id="stream-reported"),
    ],
)
async def test_openai_chat_reports_cached_prompt_tokens(
    monkeypatch, stream, cached_tokens
):
    usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
    if cached_tokens is not None:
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
    assert counts["prompt_tokens"] == 4
    assert counts["total_tokens"] == 5
    if cached_tokens is None:
        assert "cached_prompt_tokens" not in counts
    else:
        assert counts["cached_prompt_tokens"] == cached_tokens


async def test_openai_skips_token_tracker_when_usage_is_none(monkeypatch):
    """SDK response objects declare a usage attribute that defaults to None;
    hasattr(response, 'usage') used to record a bogus 0-token call."""
    import base64

    import numpy as np

    encoded = base64.b64encode(np.array([1.0, 2.0], dtype=np.float32).tobytes()).decode(
        "ascii"
    )

    def respond(request):
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": encoded}],
                    "model": "text-embedding-3-small",
                    "usage": None,
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "model": "test-model",
                "created": 0,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": None,
            },
        )

    tracker = TokenTracker()
    monkeypatch.setattr(
        openai,
        "create_openai_async_client",
        lambda **_: AsyncOpenAI(
            api_key="placeholder",
            base_url="https://example.invalid/v1",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ),
    )

    chat_result = await openai.openai_complete_if_cache(
        "test-model",
        "hello",
        token_tracker=tracker,
    )
    embed_result = await openai.openai_embed.func(
        ["hello"],
        model="text-embedding-3-small",
        token_tracker=tracker,
    )

    assert chat_result == "ok"
    assert embed_result.shape == (1, 2)
    assert tracker.get_usage()["call_count"] == 0
