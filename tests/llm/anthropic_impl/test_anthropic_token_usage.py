"""Offline tests for Anthropic token usage tracking."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from lightrag.llm.anthropic import InvalidResponseError, anthropic_complete_if_cache
from lightrag.utils import TokenTracker, is_truncated_response

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


def _usage(*, input_tokens, output_tokens, cache_creation=None, cache_read=None):
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_creation,
        cache_read_input_tokens=cache_read,
    )


class _Stream:
    def __init__(self, events):
        self._events = iter(events)
        self.close = AsyncMock()

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


# What an OpenAI-style chat client (the Ollama-compatible /api/chat) forwards
# as history: its own system prompt first, then the earlier turns. The blank
# system turn must be dropped, not sent as an empty text block.
_HISTORY = [
    {"role": "system", "content": "client persona"},
    {"role": "system", "content": "  "},
    {"role": "user", "content": "earlier question"},
    {"role": "assistant", "content": "earlier answer"},
]

_CACHED_SYSTEM = [
    {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}
]


@pytest.mark.parametrize(
    (
        "cache_creation",
        "cache_read",
        "prompt_tokens",
        "cache_counts",
        "cache_system_prompt",
        "system_prompt",
        "history",
        "expected_system",
    ),
    [
        pytest.param(
            3,
            2,
            15,
            {"cached_prompt_tokens": 2, "cache_creation_tokens": 3},
            True,
            "rules",
            [],
            _CACHED_SYSTEM,
            id="cache-counts-reported-breakpoint-on-system",
        ),
        pytest.param(
            0,
            0,
            10,
            {"cached_prompt_tokens": 0, "cache_creation_tokens": 0},
            False,
            "rules",
            [],
            "rules",
            id="reported-zero-is-kept-plain-system",
        ),
        pytest.param(
            None,
            None,
            10,
            {},
            True,
            None,
            [],
            None,
            id="not-reported-is-left-out-no-system",
        ),
        pytest.param(
            0,
            0,
            10,
            {"cached_prompt_tokens": 0, "cache_creation_tokens": 0},
            True,
            "rules",
            _HISTORY,
            _CACHED_SYSTEM + [{"type": "text", "text": "client persona"}],
            id="history-system-turn-moves-to-system-after-breakpoint",
        ),
        pytest.param(
            0,
            0,
            10,
            {"cached_prompt_tokens": 0, "cache_creation_tokens": 0},
            False,
            "rules",
            _HISTORY,
            [
                {"type": "text", "text": "rules"},
                {"type": "text", "text": "client persona"},
            ],
            id="history-system-turn-joins-plain-system",
        ),
    ],
)
async def test_non_streaming_usage_is_tracked_without_reaching_sdk(
    cache_creation,
    cache_read,
    prompt_tokens,
    cache_counts,
    cache_system_prompt,
    system_prompt,
    history,
    expected_system,
):
    tracker = TokenTracker()
    # Spy on the raw payload: TokenTracker drops a None cache count, so only
    # the payload shows whether an unreported count was left out.
    add_usage = MagicMock(wraps=tracker.add_usage)
    tracker.add_usage = add_usage
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="answer")],
        stop_reason="end_turn",
        usage=_usage(
            input_tokens=10,
            output_tokens=4,
            cache_creation=cache_creation,
            cache_read=cache_read,
        ),
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(
        messages=SimpleNamespace(create=create),
        close=AsyncMock(),
    )

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test",
            prompt="hello",
            system_prompt=system_prompt,
            history_messages=history,
            api_key="test-key",
            token_tracker=tracker,
            cache_system_prompt=cache_system_prompt,
        )

    assert result == "answer"
    assert add_usage.call_args.args[0] == {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 4,
        "total_tokens": prompt_tokens + 4,
        **cache_counts,
    }
    assert tracker.get_usage() == {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 4,
        "total_tokens": prompt_tokens + 4,
        "call_count": 1,
        **cache_counts,
    }
    sent = create.await_args.kwargs
    assert sent.get("system") == expected_system
    # The breakpoint goes on the system prompt only: the per-chunk user
    # message is sent unmarked. The Messages API rejects a system turn in
    # ``messages``, so only the user and assistant history turns stay there.
    assert sent["messages"] == [
        *(turn for turn in history if turn["role"] != "system"),
        {"role": "user", "content": "hello"},
    ]
    assert "token_tracker" not in sent
    assert "cache_system_prompt" not in sent


async def test_image_inputs_keeps_its_position_ahead_of_token_tracker():
    """Codex finding: token_tracker must not shift image_inputs out of the
    position an existing positional caller relies on. Confirms the current
    parameter order rather than a specific one, so a future reordering that
    reintroduces the hazard fails this test."""
    import inspect

    params = list(inspect.signature(anthropic_complete_if_cache).parameters)
    assert params.index("image_inputs") < params.index("token_tracker")


async def test_usage_recorded_even_when_content_extraction_fails():
    """Codex finding: response.usage is already populated once the API call
    returns, so a real, billed call's usage must be recorded even if no
    content block carries a text payload (e.g. an empty content list)."""
    tracker = TokenTracker()
    response = SimpleNamespace(
        content=[],  # empty -- no text-bearing block to extract
        stop_reason="end_turn",
        usage=_usage(input_tokens=10, output_tokens=4),
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(
        messages=SimpleNamespace(create=create),
        close=AsyncMock(),
    )

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        with pytest.raises(InvalidResponseError):
            await anthropic_complete_if_cache(
                model="claude-test",
                prompt="hello",
                api_key="test-key",
                token_tracker=tracker,
            )

    assert tracker.get_usage() == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
        "call_count": 1,
    }


@pytest.mark.parametrize(
    ("stop_reason", "truncated"),
    [
        pytest.param("end_turn", False, id="end-turn"),
        pytest.param("max_tokens", True, id="max-tokens"),
        pytest.param("model_context_window_exceeded", True, id="context-window"),
    ],
)
async def test_streaming_usage_is_tracked_after_full_consumption(
    stop_reason, truncated
):
    tracker = TokenTracker()
    stream = _Stream(
        [
            SimpleNamespace(
                message=SimpleNamespace(
                    usage=_usage(
                        input_tokens=8,
                        output_tokens=1,
                        cache_creation=2,
                        cache_read=3,
                    )
                )
            ),
            SimpleNamespace(delta=SimpleNamespace(text="answer")),
            SimpleNamespace(
                delta=SimpleNamespace(stop_reason=stop_reason),
                usage=_usage(input_tokens=None, output_tokens=5),
            ),
        ]
    )
    create = AsyncMock(return_value=stream)
    client = SimpleNamespace(
        messages=SimpleNamespace(create=create),
        close=AsyncMock(),
    )

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test",
            prompt="hello",
            api_key="test-key",
            stream=True,
            token_tracker=tracker,
        )
        chunks = [chunk async for chunk in result]

    assert chunks == (["answer", ""] if truncated else ["answer"])
    assert is_truncated_response(chunks[-1]) is truncated
    assert tracker.get_usage() == {
        "prompt_tokens": 13,
        "completion_tokens": 5,
        "total_tokens": 18,
        "call_count": 1,
        "cached_prompt_tokens": 3,
        "cache_creation_tokens": 2,
    }
    assert "token_tracker" not in create.await_args.kwargs
    stream.close.assert_awaited_once()
    client.close.assert_awaited_once()
