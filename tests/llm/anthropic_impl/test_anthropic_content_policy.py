"""Offline tests for Anthropic refusal verdicts.

``stop_reason="refusal"`` is Anthropic's safety classifiers declining, not an
empty-response sampling artifact. It raises the non-retryable
ContentPolicyViolationError on both the non-streaming and streaming paths;
the SDK never retries a successful response, so each path fails after one
request, and any partial text is never returned as a complete answer.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from lightrag.exceptions import ContentPolicyViolationError
from lightrag.llm.anthropic import anthropic_complete_if_cache

pytestmark = pytest.mark.offline


def _make_client(payload) -> SimpleNamespace:
    return SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=payload)),
        close=AsyncMock(),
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content, stop_details, detail",
    [
        # Older API versions send no stop_details: no category is invented.
        pytest.param([], None, "(stop_reason=refusal)", id="no-text-no-details"),
        pytest.param(
            [SimpleNamespace(type="text", text="flagged partial answer")],
            SimpleNamespace(type="refusal", category="cyber", explanation=None),
            "(stop_reason=refusal, category=cyber)",
            id="partial-text-with-category",
        ),
    ],
)
async def test_refusal_stop_raises_content_policy_error(content, stop_details, detail):
    response = SimpleNamespace(
        content=content, stop_reason="refusal", stop_details=stop_details
    )
    client = _make_client(response)

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        with pytest.raises(ContentPolicyViolationError) as excinfo:
            await anthropic_complete_if_cache(
                model="claude-test", prompt="hello", api_key="test-key"
            )

    message = str(excinfo.value)
    assert detail in message
    assert "flagged partial answer" not in message
    assert client.messages.create.await_count == 1
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_streaming_refusal_raises_after_partial_text():
    """``message_delta`` carries the terminal stop_reason; a refusal must
    reach the consumer as an error, not as a completed stream, after the
    billed usage is recorded."""
    stream = _Stream(
        [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(usage=SimpleNamespace(input_tokens=9)),
            ),
            SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="partial"),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(
                    stop_reason="refusal", stop_details={"category": "bio"}
                ),
                usage=SimpleNamespace(output_tokens=1),
            ),
            SimpleNamespace(type="message_stop"),
        ]
    )
    client = _make_client(stream)
    recorded: list[dict] = []

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await anthropic_complete_if_cache(
            model="claude-test",
            prompt="hello",
            api_key="test-key",
            stream=True,
            token_tracker=SimpleNamespace(add_usage=recorded.append),
        )
        chunks = []
        with pytest.raises(ContentPolicyViolationError) as excinfo:
            async for chunk in result:
                chunks.append(chunk)

    assert chunks == ["partial"]
    assert "(stop_reason=refusal, category=bio)" in str(excinfo.value)
    assert recorded == [
        {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10}
    ]
    assert client.messages.create.await_count == 1
    stream.close.assert_awaited_once()
    client.close.assert_awaited_once()
