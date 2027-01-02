"""Offline tests for Anthropic token-limit truncation handling."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from lightrag.exceptions import EmptyTruncatedResponseError
from lightrag.llm.anthropic import anthropic_complete_if_cache
from lightrag.utils import TokenTracker, is_truncated_response
from tests.llm.anthropic_impl.test_anthropic_client_cleanup import _make_stream_client
from tests.llm.anthropic_impl.test_anthropic_token_usage import _Stream, _usage

pytestmark = pytest.mark.offline


def _make_client(
    *, stop_reason: str, text: str | None = None, content: list | None = None
) -> SimpleNamespace:
    if content is None:
        content = [SimpleNamespace(type="text", text=text)]
    response = SimpleNamespace(content=content, stop_reason=stop_reason)
    return SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=response)),
        close=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
async def test_anthropic_truncation_stop_reason_marks_result_truncated(stop_reason):
    partial = '{"entities":[{"name":"Ali'
    client = _make_client(text=partial, stop_reason=stop_reason)

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test", prompt="Extract", api_key="test-key"
        )

    assert result == partial
    assert is_truncated_response(result) is True
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_anthropic_end_turn_stop_reason_remains_plain_string():
    complete = '{"entities":[]}'
    client = _make_client(text=complete, stop_reason="end_turn")

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test", prompt="Extract", api_key="test-key"
        )

    assert result == complete
    assert type(result) is str
    assert is_truncated_response(result) is False
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_anthropic_joins_text_blocks_and_skips_thinking_blocks():
    """Extended thinking puts thinking blocks (no ``.text``) before and
    between the text blocks; every text block is joined, in order."""
    client = _make_client(
        content=[
            SimpleNamespace(type="thinking", thinking="step one"),
            SimpleNamespace(type="text", text="Part one. "),
            SimpleNamespace(type="redacted_thinking", data="opaque"),
            SimpleNamespace(type="text", text="Part two."),
        ],
        stop_reason="end_turn",
    )

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test", prompt="hi", api_key="test-key"
        )

    assert result == "Part one. Part two."
    assert type(result) is str
    client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thinking_block",
    [
        SimpleNamespace(type="thinking", thinking="x" * 50),
        SimpleNamespace(type="redacted_thinking", data="opaque"),
    ],
    ids=["thinking", "redacted_thinking"],
)
async def test_anthropic_thinking_only_max_tokens_raises_empty_truncated(
    thinking_block,
):
    """The whole output budget went into reasoning: the shared
    EmptyTruncatedResponseError names the budget knobs, unlike the
    InvalidResponseError raised for a non-length empty response."""
    client = _make_client(content=[thinking_block], stop_reason="max_tokens")

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        with pytest.raises(EmptyTruncatedResponseError) as excinfo:
            await anthropic_complete_if_cache(
                model="claude-test", prompt="hi", api_key="test-key"
            )

    message = str(excinfo.value)
    assert "budget consumed by reasoning" in message
    assert "max_tokens" in message and "thinking.budget_tokens" in message
    client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_reason", "content", "expected_hint", "absent_hint"),
    [
        (
            "model_context_window_exceeded",
            [],
            "shorten the input",
            "raising max_tokens",
        ),
        (
            "model_context_window_exceeded",
            [SimpleNamespace(type="text", text=" ")],
            "shorten the input",
            "raising max_tokens",
        ),
        (
            "max_tokens",
            [SimpleNamespace(type="text", text=" \n")],
            "raising max_tokens",
            "shorten the input",
        ),
    ],
    ids=["context-no-text-block", "context-blank-text", "max-tokens-blank-text"],
)
async def test_anthropic_blank_truncated_response_raises_with_remedy(
    stop_reason, content, expected_hint, absent_hint
):
    """A truncated response with no visible text is never returned as a
    blank ``TruncatedResponse``; the hint names the remedy for its limit."""
    client = _make_client(content=content, stop_reason=stop_reason)

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        with pytest.raises(EmptyTruncatedResponseError) as excinfo:
            await anthropic_complete_if_cache(
                model="claude-test", prompt="Extract", api_key="test-key"
            )

    message = str(excinfo.value)
    assert f"stop_reason={stop_reason}" in message
    assert expected_hint in message
    assert absent_hint not in message
    client.close.assert_awaited_once()


def _stream_with_events(content_events: list, *, stop_reason: str, output_tokens: int):
    return _Stream(
        [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(usage=_usage(input_tokens=11, output_tokens=1)),
            ),
            *content_events,
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason=stop_reason),
                usage=_usage(input_tokens=None, output_tokens=output_tokens),
            ),
            SimpleNamespace(type="message_stop"),
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_events",
    [
        pytest.param(
            [
                SimpleNamespace(
                    type="content_block_start",
                    content_block=SimpleNamespace(type="thinking", thinking=""),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(type="thinking_delta", thinking="x" * 50),
                ),
            ],
            id="thinking",
        ),
        pytest.param(
            [
                SimpleNamespace(
                    type="content_block_start",
                    content_block=SimpleNamespace(
                        type="redacted_thinking", data="opaque"
                    ),
                ),
            ],
            id="redacted_thinking",
        ),
    ],
)
async def test_streaming_thinking_only_max_tokens_raises_empty_truncated(
    content_events,
):
    """A stream that spends all max_tokens on thinking raises the shared
    EmptyTruncatedResponseError without yielding chunks, after recording usage."""
    tracker = TokenTracker()
    stream = _stream_with_events(
        content_events, stop_reason="max_tokens", output_tokens=20
    )
    client = _make_stream_client(stream)

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test",
            prompt="hi",
            api_key="test-key",
            stream=True,
            token_tracker=tracker,
        )
        chunks = []
        with pytest.raises(EmptyTruncatedResponseError) as excinfo:
            async for chunk in result:
                chunks.append(chunk)

    message = str(excinfo.value)
    assert chunks == []
    assert "budget consumed by reasoning" in message
    assert "max_tokens" in message and "thinking.budget_tokens" in message
    assert "output_tokens=20" in message
    assert tracker.get_usage() == {
        "prompt_tokens": 11,
        "completion_tokens": 20,
        "total_tokens": 31,
        "call_count": 1,
    }
    stream.close.assert_awaited_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_reason", "content_events", "expected_hint", "absent_hint"),
    [
        pytest.param(
            "model_context_window_exceeded",
            [],
            "shorten the input",
            "raising max_tokens",
            id="context-no-text-block",
        ),
        pytest.param(
            "model_context_window_exceeded",
            [
                SimpleNamespace(
                    type="content_block_start",
                    content_block=SimpleNamespace(type="text", text=""),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(type="text_delta", text=" "),
                ),
            ],
            "shorten the input",
            "raising max_tokens",
            id="context-blank-text",
        ),
        pytest.param(
            "max_tokens",
            [
                SimpleNamespace(
                    type="content_block_start",
                    content_block=SimpleNamespace(type="text", text=""),
                ),
                SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(type="text_delta", text=" \n"),
                ),
            ],
            "raising max_tokens",
            "shorten the input",
            id="max-tokens-blank-text",
        ),
    ],
)
async def test_streaming_blank_truncated_response_raises_with_remedy(
    stop_reason, content_events, expected_hint, absent_hint
):
    """A truncated stream with no visible text raises EmptyTruncatedResponseError
    with the remedy for its stop_reason, records usage, and closes resources."""
    tracker = TokenTracker()
    stream = _stream_with_events(
        content_events, stop_reason=stop_reason, output_tokens=7
    )
    client = _make_stream_client(stream)

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test",
            prompt="Extract",
            api_key="test-key",
            stream=True,
            token_tracker=tracker,
        )
        with pytest.raises(EmptyTruncatedResponseError) as excinfo:
            async for _ in result:
                pass

    message = str(excinfo.value)
    assert f"stop_reason={stop_reason}" in message
    assert expected_hint in message
    assert absent_hint not in message
    assert "budget consumed by reasoning" not in message
    assert tracker.get_usage() == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "call_count": 1,
    }
    stream.close.assert_awaited_once()
    client.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
async def test_streaming_partial_text_after_thinking_still_emits_truncation_marker(
    stop_reason,
):
    """Once visible text has streamed, truncation keeps yielding the empty
    TruncatedResponse marker instead of raising."""
    tracker = TokenTracker()
    stream = _stream_with_events(
        [
            SimpleNamespace(
                type="content_block_start",
                content_block=SimpleNamespace(type="thinking", thinking=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="thinking_delta", thinking="step one"),
            ),
            SimpleNamespace(
                type="content_block_start",
                content_block=SimpleNamespace(type="text", text=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="partial"),
            ),
        ],
        stop_reason=stop_reason,
        output_tokens=15,
    )
    client = _make_stream_client(stream)

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test",
            prompt="hi",
            api_key="test-key",
            stream=True,
            token_tracker=tracker,
        )
        chunks = [chunk async for chunk in result]

    assert chunks == ["partial", ""]
    assert is_truncated_response(chunks[-1]) is True
    assert tracker.get_usage() == {
        "prompt_tokens": 11,
        "completion_tokens": 15,
        "total_tokens": 26,
        "call_count": 1,
    }
    stream.close.assert_awaited_once()
    client.close.assert_awaited_once()
