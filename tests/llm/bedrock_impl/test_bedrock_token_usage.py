"""Offline tests for Bedrock token usage tracking."""

from unittest.mock import MagicMock, patch

import pytest

from lightrag.llm.bedrock import bedrock_complete_if_cache
from lightrag.utils import TokenTracker, is_truncated_response

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

# What an OpenAI-style chat client (the Ollama-compatible /api/chat) forwards
# as history: its own system prompt first, then the earlier turns. Converse
# rejects a system role in ``messages``, so it must reach ``system``; the blank
# one must be dropped, not sent as an empty text block.
_HISTORY = [
    {"role": "system", "content": "client persona"},
    {"role": "system", "content": "  "},
    {"role": "user", "content": "earlier question"},
    {"role": "assistant", "content": "earlier answer"},
]


class _EventStream:
    def __init__(self, events):
        self._events = iter(events)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    def close(self):
        self.closed = True


class _Client:
    def __init__(self, response):
        self.response = response
        self.request = None
        # Every request, in order: attempt counts for the moderation tests.
        self.requests: list[dict] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def converse(self, **kwargs):
        self.request = kwargs
        self.requests.append(kwargs)
        return self.response

    async def converse_stream(self, **kwargs):
        self.request = kwargs
        self.requests.append(kwargs)
        return self.response


class _Session:
    def __init__(self, client):
        self.client_instance = client

    def client(self, *_args, **_kwargs):
        return self.client_instance


@pytest.mark.parametrize(
    ("cache_fields", "cache_system_prompt", "history", "expected", "system"),
    [
        pytest.param(
            {},
            False,
            [],
            {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            [{"text": "rules"}],
            id="no-cache-fields",
        ),
        pytest.param(
            {},
            False,
            _HISTORY,
            {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            [{"text": "rules"}, {"text": "client persona"}],
            id="history-system-turn-joins-system",
        ),
        # With a cachePoint Converse reports inputTokens for the uncached tokens
        # only: the tracker's prompt_tokens must be the whole prompt.
        pytest.param(
            {"cacheReadInputTokens": 1500, "cacheWriteInputTokens": 0},
            True,
            [],
            {
                "prompt_tokens": 1510,
                "completion_tokens": 4,
                "total_tokens": 1514,
                "cached_prompt_tokens": 1500,
                "cache_creation_tokens": 0,
            },
            [{"text": "rules"}, {"cachePoint": {"type": "default"}}],
            id="cache-read",
        ),
        pytest.param(
            {"cacheWriteInputTokens": 1500},
            True,
            _HISTORY,
            {
                "prompt_tokens": 1510,
                "completion_tokens": 4,
                "total_tokens": 1514,
                "cache_creation_tokens": 1500,
            },
            # The cache point stays on the binding's own system prompt.
            [
                {"text": "rules"},
                {"cachePoint": {"type": "default"}},
                {"text": "client persona"},
            ],
            id="cache-write-only-history-system-turn-after-cache-point",
        ),
    ],
)
async def test_non_streaming_usage_is_tracked_without_reaching_sdk(
    cache_fields, cache_system_prompt, history, expected, system
):
    tracker = TokenTracker()
    # Spy on the raw payload: TokenTracker drops a None cache count, so only
    # the payload shows whether an unreported count was left out.
    add_usage = MagicMock(wraps=tracker.add_usage)
    tracker.add_usage = add_usage
    client = _Client(
        {
            "output": {"message": {"content": [{"text": "answer"}]}},
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 10,
                "outputTokens": 4,
                "totalTokens": 14,
                **cache_fields,
            },
        }
    )

    with patch(
        "lightrag.llm.bedrock.aioboto3.Session",
        return_value=_Session(client),
    ):
        result = await bedrock_complete_if_cache.__wrapped__(
            model="bedrock-model",
            prompt="hello",
            system_prompt="rules",
            cache_system_prompt=cache_system_prompt,
            history_messages=history,
            token_tracker=tracker,
        )

    assert result == "answer"
    assert add_usage.call_args.args[0] == expected
    assert tracker.get_usage() == {**expected, "call_count": 1}
    assert client.request["system"] == system
    assert client.request["messages"] == [
        *(
            {"role": turn["role"], "content": [{"text": turn["content"]}]}
            for turn in history
            if turn["role"] != "system"
        ),
        {"role": "user", "content": [{"text": "hello"}]},
    ]
    assert "token_tracker" not in client.request
    assert "cache_system_prompt" not in client.request


@pytest.mark.parametrize(
    ("stop_reason", "truncated"),
    [
        ("end_turn", False),
        ("max_tokens", True),
        ("model_context_window_exceeded", True),
    ],
)
async def test_streaming_usage_is_tracked_after_message_stop(stop_reason, truncated):
    tracker = TokenTracker()
    event_stream = _EventStream(
        [
            {"contentBlockDelta": {"delta": {"text": "answer"}}},
            {"messageStop": {"stopReason": stop_reason}},
            {
                "metadata": {
                    "usage": {
                        "inputTokens": 8,
                        "outputTokens": 3,
                        "totalTokens": 11,
                        "cacheReadInputTokens": 20,
                    }
                }
            },
        ]
    )
    client = _Client({"stream": event_stream})

    with patch(
        "lightrag.llm.bedrock.aioboto3.Session",
        return_value=_Session(client),
    ):
        result = await bedrock_complete_if_cache.__wrapped__(
            model="bedrock-model",
            prompt="hello",
            stream=True,
            token_tracker=tracker,
        )
        chunks = [chunk async for chunk in result]

    assert is_truncated_response(chunks[-1]) is truncated
    assert chunks == (["answer", ""] if truncated else ["answer"])
    assert tracker.get_usage() == {
        "prompt_tokens": 28,
        "completion_tokens": 3,
        "total_tokens": 31,
        "cached_prompt_tokens": 20,
        "call_count": 1,
    }
    assert "token_tracker" not in client.request
    assert event_stream.closed is True
