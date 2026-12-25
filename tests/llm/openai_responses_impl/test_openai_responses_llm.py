"""Offline tests for the OpenAI Responses (``/v1/responses``) LLM binding.

The driver is exercised against a fake client so the whole file runs in the
offline CI job with no network and no API key.
"""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIError, BadRequestError, PermissionDeniedError
from tenacity import wait_none

from lightrag.exceptions import ContentPolicyViolationError, EmptyTruncatedResponseError
from lightrag.llm.openai_responses import (
    InvalidResponseError,
    ResponseRefusedError,
    openai_responses_complete_if_cache,
)
from tests.llm.openai_impl.test_openai_stream_generatorexit_cot_cleanup import (
    _FailingOpenAIStream,
    _StallingOpenAIStream,
)
from lightrag.utils import TruncatedResponse, is_truncated_response

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    """Strip the exponential backoff so the retrying cases stay fast.

    ``wraps`` stores the ``AsyncRetrying`` instance on ``.retry`` and each call
    copies it, so patching the attribute here reaches the per-call copy.
    """
    monkeypatch.setattr(openai_responses_complete_if_cache.retry, "wait", wait_none())


class _FakeResponses:
    """Captures the create() call and returns a canned payload."""

    def __init__(self, payload: Any):
        self._payload = payload
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeClient:
    def __init__(self, payload: Any):
        self.responses = _FakeResponses(payload)
        self.closed = False
        self.close_count = 0

    async def close(self) -> None:
        self.close_count += 1
        self.closed = True


def _message(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="message",
        content=[SimpleNamespace(type="output_text", text=text)],
    )


def _refusal(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="message",
        content=[SimpleNamespace(type="refusal", refusal=text)],
    )


def _reasoning(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text=text)])


def _response(
    *,
    output: list[Any] | None = None,
    status: str = "completed",
    incomplete_reason: str | None = None,
    usage: Any = None,
    output_text: str | None = None,
) -> SimpleNamespace:
    payload = SimpleNamespace(
        output=output or [],
        status=status,
        incomplete_details=(
            SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None
        ),
        usage=usage,
    )
    # `output_text` is an SDK convenience property; omitting it exercises the
    # fallback walk over output[].
    if output_text is not None:
        payload.output_text = output_text
    return payload


def _usage(
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int = 0,
    input_details: Any = None,
):
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )
    if input_details is not None:
        usage.input_tokens_details = input_details
    return usage


def _patch_client(monkeypatch, payload: Any) -> _FakeClient:
    client = _FakeClient(payload)
    monkeypatch.setattr(
        "lightrag.llm.openai_responses.create_openai_async_client",
        lambda **kwargs: client,
    )
    return client


async def test_returns_output_text_and_closes_client(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message("hello")]))

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi")

    assert result == "hello"
    assert client.closed, "client must be closed on the non-streaming path"


async def test_system_prompt_is_sent_as_instructions(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message("ok")]))

    await openai_responses_complete_if_cache("gpt-5.6", "hi", system_prompt="be terse")

    call = client.responses.calls[0]
    assert call["instructions"] == "be terse"
    # Responses has no system role; a leaked system message would be a bug.
    assert all(item["role"] != "system" for item in call["input"])


async def test_history_assistant_turn_uses_output_text_part(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message("ok")]))

    await openai_responses_complete_if_cache(
        "gpt-5.6",
        "next",
        history_messages=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
        ],
    )

    api_input = client.responses.calls[0]["input"]
    assert api_input[0]["content"][0]["type"] == "input_text"
    # The API rejects an assistant turn tagged as input_text.
    assert api_input[1]["content"][0]["type"] == "output_text"
    assert api_input[-1]["content"][0]["type"] == "input_text"


@pytest.mark.parametrize(
    "alias", ["max_output_tokens", "max_completion_tokens", "max_tokens"]
)
async def test_output_budget_aliases_map_to_max_output_tokens(monkeypatch, alias):
    client = _patch_client(monkeypatch, _response(output=[_message("ok")]))

    await openai_responses_complete_if_cache("gpt-5.6", "hi", **{alias: 321})

    call = client.responses.calls[0]
    assert call["max_output_tokens"] == 321
    # The Chat Completions spellings must not reach the Responses API.
    assert "max_completion_tokens" not in call
    assert "max_tokens" not in call


async def test_reasoning_effort_becomes_nested_reasoning(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message("ok")]))

    await openai_responses_complete_if_cache("gpt-5.6", "hi", reasoning_effort="low")

    call = client.responses.calls[0]
    assert call["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in call


async def test_explicit_reasoning_dict_wins_over_flat_alias(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message("ok")]))

    await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", reasoning={"effort": "high"}, reasoning_effort="low"
    )

    assert client.responses.calls[0]["reasoning"] == {"effort": "high"}


async def test_response_format_becomes_text_format(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message('{"a":1}')]))

    await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", response_format={"type": "json_object"}
    )

    call = client.responses.calls[0]
    assert call["text"] == {"format": {"type": "json_object"}}
    assert "response_format" not in call


async def test_json_schema_response_format_is_flattened_for_text_format(monkeypatch):
    """Chat Completions nests the schema under `json_schema`; Responses wants
    its keys directly on the format object and 400s on the nested form."""
    client = _patch_client(monkeypatch, _response(output=[_message('{"a":1}')]))
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}

    await openai_responses_complete_if_cache(
        "gpt-5.6",
        "hi",
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema, "strict": True},
        },
    )

    assert client.responses.calls[0]["text"] == {
        "format": {
            "type": "json_schema",
            "name": "answer",
            "schema": schema,
            "strict": True,
        }
    }


async def test_flat_json_schema_response_format_is_forwarded_untouched(monkeypatch):
    """A caller who already wrote the Responses spelling must not be reshaped."""
    client = _patch_client(monkeypatch, _response(output=[_message('{"a":1}')]))
    text_format = {
        "type": "json_schema",
        "name": "answer",
        "schema": {"type": "object"},
    }

    await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", response_format=dict(text_format)
    )

    assert client.responses.calls[0]["text"] == {"format": text_format}


async def test_unsupported_chat_completions_params_are_dropped(monkeypatch):
    client = _patch_client(monkeypatch, _response(output=[_message("ok")]))

    await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", frequency_penalty=0.5, presence_penalty=0.2, n=2
    )

    call = client.responses.calls[0]
    for dropped in ("frequency_penalty", "presence_penalty", "n"):
        assert dropped not in call, f"{dropped} would be rejected by the API"


async def test_reasoning_only_body_raises_retryable_even_with_cot(monkeypatch):
    """A response with reasoning and no body text is empty whatever
    enable_cot says: a <think> trace returned in its place used to skip the
    retry that the same response gets with enable_cot=False, and the query
    path then returned (and cached) the trace as the answer."""
    client = _patch_client(
        monkeypatch,
        _response(output=[_reasoning("thinking hard"), _message("")]),
    )

    with pytest.raises(InvalidResponseError) as excinfo:
        await openai_responses_complete_if_cache("gpt-5.6", "hi", enable_cot=True)

    assert not isinstance(excinfo.value, EmptyTruncatedResponseError)
    assert "reasoning-only output" in str(excinfo.value)
    assert "thinking hard" not in str(excinfo.value)
    assert len(client.responses.calls) == 3, "a sampling artifact is retried"


async def test_cot_is_ignored_when_body_text_present(monkeypatch):
    _patch_client(
        monkeypatch,
        _response(output=[_reasoning("trace"), _message("answer")]),
    )

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", enable_cot=True)

    assert result == "answer", "reasoning is dropped once body text exists"


async def test_structured_output_disables_cot(monkeypatch):
    _patch_client(
        monkeypatch,
        _response(output=[_reasoning("trace"), _message('{"a": 1}')]),
    )

    result = await openai_responses_complete_if_cache(
        "gpt-5.6",
        "hi",
        enable_cot=True,
        response_format={"type": "json_object"},
    )

    # <think> tags would corrupt JSON the caller is about to parse.
    assert result == '{"a": 1}'


@pytest.mark.parametrize(
    ("input_details", "expected_cached", "reported_total"),
    [
        pytest.param(None, None, 20, id="details-absent"),
        pytest.param(SimpleNamespace(cached_tokens=None), None, 18, id="cached-null"),
        pytest.param(SimpleNamespace(cached_tokens=0), 0, 18, id="cached-zero"),
        pytest.param(SimpleNamespace(cached_tokens=5), 5, 18, id="cached-reported"),
        pytest.param(None, None, None, id="total-missing"),
        pytest.param(None, None, 0, id="total-zero"),
    ],
)
async def test_token_tracker_maps_responses_usage_keys(
    monkeypatch, input_details, expected_cached, reported_total
):
    usage = _usage(11, 7, input_details=input_details)
    usage.total_tokens = reported_total
    _patch_client(
        monkeypatch,
        _response(
            output=[_message("ok")],
            usage=usage,
        ),
    )
    recorded: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    await openai_responses_complete_if_cache("gpt-5.6", "hi", token_tracker=tracker)

    expected = {"prompt_tokens": 11, "completion_tokens": 7}
    if reported_total is not None:
        expected["total_tokens"] = reported_total
    if expected_cached is not None:
        expected["cached_prompt_tokens"] = expected_cached
    assert recorded == [expected]


async def test_truncated_output_is_wrapped_for_the_cache_layer(monkeypatch):
    _patch_client(
        monkeypatch,
        _response(
            output=[_message('{"partial": ')],
            status="incomplete",
            incomplete_reason="max_output_tokens",
        ),
    )

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi")

    assert isinstance(result, TruncatedResponse)
    assert is_truncated_response(result), "cache layer must skip persisting this"
    assert str(result) == '{"partial": '


async def test_empty_truncated_output_raises_non_retryable(monkeypatch):
    _patch_client(
        monkeypatch,
        _response(
            output=[],
            status="incomplete",
            incomplete_reason="max_output_tokens",
            usage=_usage(10, 500, reasoning_tokens=500),
        ),
    )

    # Budget exhaustion is deterministic, so it must not buy two more retries.
    with pytest.raises(EmptyTruncatedResponseError) as excinfo:
        await openai_responses_complete_if_cache("gpt-5.6", "hi")

    assert "max_output_tokens" in str(excinfo.value)


async def test_empty_output_without_truncation_raises_retryable(monkeypatch):
    _patch_client(monkeypatch, _response(output=[_message("")]))

    with pytest.raises((InvalidResponseError, Exception)) as excinfo:
        await openai_responses_complete_if_cache("gpt-5.6", "hi")

    assert not isinstance(excinfo.value, EmptyTruncatedResponseError)


async def test_usage_is_counted_even_when_output_is_unusable(monkeypatch):
    _patch_client(
        monkeypatch,
        _response(
            output=[],
            status="incomplete",
            incomplete_reason="max_output_tokens",
            usage=_usage(9, 400, reasoning_tokens=400),
        ),
    )
    recorded: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    with pytest.raises(EmptyTruncatedResponseError):
        await openai_responses_complete_if_cache("gpt-5.6", "hi", token_tracker=tracker)

    # The request burned its budget whether or not the output was usable.
    assert recorded == [
        {"prompt_tokens": 9, "completion_tokens": 400, "total_tokens": 409}
    ]


async def test_output_text_property_is_preferred(monkeypatch):
    _patch_client(
        monkeypatch,
        _response(output=[_message("from-walk")], output_text="from-property"),
    )

    assert await openai_responses_complete_if_cache("gpt-5.6", "hi") == (
        "from-property"
    )


# --------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------


class _FakeStream:
    def __init__(self, events: list[Any]):
        self._events = events
        self.aclosed = False
        self.close_count = 0

    def __aiter__(self):
        async def gen():
            for event in self._events:
                yield event

        return gen()

    async def aclose(self) -> None:
        self.close_count += 1
        self.aclosed = True


class _CloseOnlyStream(_FakeStream):
    """openai 2.x ``AsyncStream`` shape: async ``close()`` and no ``aclose``."""

    aclose = None

    async def close(self) -> None:
        self.close_count += 1
        self.aclosed = True


def _delta(event_type: str, delta: str) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, delta=delta)


def _completed() -> SimpleNamespace:
    """A clean terminal; a stream without one is treated as cut off."""
    return SimpleNamespace(
        type="response.completed",
        response=SimpleNamespace(status="completed", usage=None),
    )


async def _collect(agen) -> str:
    return "".join([chunk async for chunk in agen])


def _text_event(event_type: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, output_index=0, content_index=0, **fields)


def _terminal(
    event_type: str = "response.completed", text: str = "hello", **kwargs: Any
) -> SimpleNamespace:
    return SimpleNamespace(
        type=event_type,
        response=_response(output=[_message(text)], usage=_usage(3, 2), **kwargs),
    )


_DELTAS = [
    _delta("response.output_text.delta", "hel"),
    _delta("response.output_text.delta", "lo"),
    _completed(),
]


@pytest.mark.parametrize(
    ("events", "client_configs", "enable_cot", "expected", "truncated"),
    [
        pytest.param(_DELTAS, {}, False, ["hel", "lo"], False, id="sdk-owned"),
        # A caller-shared httpx client outlives the call, so the stream itself
        # must be released even when it has close() only (openai 2.x).
        pytest.param(
            _DELTAS,
            {"http_client": object()},
            False,
            ["hel", "lo"],
            False,
            id="caller-http-client-close-only-stream",
        ),
        # The rows below are servers that omit the deltas: the body arrives
        # only in `response.output_text.done` or only in the terminal payload.
        pytest.param(
            [_terminal(text=r"hello\u0021")],
            {},
            False,
            ["hello!"],
            False,
            id="terminal-only-unicode-escape",
        ),
        pytest.param(
            [
                _text_event("response.output_text.done", text=r"hello\u0021"),
                SimpleNamespace(
                    type="response.completed", response=_response(usage=_usage(3, 2))
                ),
            ],
            {},
            False,
            ["hello!"],
            False,
            id="done-only-unicode-escape",
        ),
        # Unindexed `.done` parts with no deltas at all are each a part of
        # their own; an earlier fallback must not suppress the next one.
        pytest.param(
            [
                SimpleNamespace(type="response.output_text.done", text="first "),
                SimpleNamespace(type="response.output_text.done", text="second"),
                _terminal(text="first second"),
            ],
            {},
            False,
            ["first ", "second"],
            False,
            id="unindexed-done-parts-without-deltas",
        ),
        # The normal OpenAI stream carries the text three times; it must be
        # emitted once.
        pytest.param(
            [
                _text_event("response.output_text.delta", delta="hel"),
                _text_event("response.output_text.delta", delta="lo"),
                _text_event("response.output_text.done", text="hello"),
                _terminal(),
            ],
            {},
            False,
            ["hel", "lo"],
            False,
            id="deltas-plus-done-plus-terminal-no-dup",
        ),
        pytest.param(
            [
                _delta("response.output_text.delta", "hel"),
                _delta("response.output_text.delta", "lo"),
                _text_event("response.output_text.done", text="hello"),
                _terminal(),
            ],
            {},
            False,
            ["hel", "lo"],
            False,
            id="unindexed-deltas-plus-indexed-done-no-dup",
        ),
        pytest.param(
            [
                _text_event("response.output_text.delta", delta="hel"),
                _text_event("response.output_text.delta", delta="lo"),
                SimpleNamespace(type="response.output_text.done", text="hello"),
                _terminal(),
            ],
            {},
            False,
            ["hel", "lo"],
            False,
            id="indexed-deltas-plus-unindexed-done-no-dup",
        ),
        pytest.param(
            [
                _delta("response.reasoning_summary_text.delta", "trace"),
                _text_event("response.output_text.done", text="hello"),
                _terminal(),
            ],
            {},
            True,
            ["<think>", "trace", "</think>", "hello"],
            False,
            id="reasoning-deltas-then-done",
        ),
        pytest.param(
            [_delta("response.reasoning_summary_text.delta", "trace"), _terminal()],
            {},
            True,
            ["<think>", "trace", "</think>", "hello"],
            False,
            id="reasoning-deltas-then-terminal",
        ),
        pytest.param(
            [
                _terminal(
                    "response.incomplete",
                    "partial",
                    status="incomplete",
                    incomplete_reason="max_output_tokens",
                )
            ],
            {},
            False,
            ["partial", ""],
            True,
            id="incomplete-max-tokens-terminal-only",
        ),
    ],
)
async def test_streaming_yields_body_text(
    monkeypatch, events, client_configs, enable_cot, expected, truncated
):
    """Body text is yielded once, from the deltas or, for a server that omits
    them, from `response.output_text.done` or the terminal payload (mirroring
    `_extract_text`); the stream is released either way."""
    stream_cls = _CloseOnlyStream if "http_client" in client_configs else _FakeStream
    stream = stream_cls(events)
    client = _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6",
        "hi",
        stream=True,
        enable_cot=enable_cot,
        openai_client_configs=client_configs,
    )
    chunks = [chunk async for chunk in result]
    await result.aclose()

    assert chunks == expected
    assert [i for i, c in enumerate(chunks) if is_truncated_response(c)] == (
        [len(chunks) - 1] if truncated else []
    )
    assert stream.aclosed
    assert stream.close_count == 1
    assert client.closed is ("http_client" not in client_configs)
    assert client.close_count == (0 if "http_client" in client_configs else 1)


async def test_streaming_wraps_reasoning_in_think_tags(monkeypatch):
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", "step one"),
            _delta("response.output_text.delta", "answer"),
            _completed(),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, enable_cot=True
    )

    # The reasoning block must be closed as soon as body text starts.
    assert await _collect(result) == "<think>step one</think>answer"


async def test_streaming_decodes_escapes_split_across_deltas(monkeypatch):
    # Reasoning and body are two texts; the reasoning's open escape is flushed
    # before </think>, the body's at the end of the stream.
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", r"think \ud83d"),
            _delta("response.reasoning_summary_text.delta", r"\ude00 \u4f"),
            _delta("response.output_text.delta", r"ans\u00"),
            _delta("response.output_text.delta", r"41 \u4f"),
            _completed(),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, enable_cot=True
    )

    assert await _collect(result) == (
        "<think>think 😀 " + r"\u4f" + "</think>ansA " + r"\u4f"
    )


async def test_streaming_closes_think_tag_when_no_body_text_follows(monkeypatch):
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", "only thinking"),
            _completed(),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, enable_cot=True
    )

    assert await _collect(result) == "<think>only thinking</think>"


async def test_streaming_drops_reasoning_when_cot_disabled(monkeypatch):
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", "trace"),
            _delta("response.output_text.delta", "answer"),
            _completed(),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    assert await _collect(result) == "answer"


async def test_streaming_records_usage_from_completed_event(monkeypatch):
    stream = _FakeStream(
        [
            _delta("response.output_text.delta", "ok"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    usage=_usage(3, 4, input_details=SimpleNamespace(cached_tokens=2))
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)
    recorded: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, token_tracker=tracker
    )
    await _collect(result)

    assert recorded == [
        {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
            "cached_prompt_tokens": 2,
        }
    ]


async def test_streaming_records_usage_from_incomplete_event(monkeypatch):
    stream = _FakeStream(
        [
            _delta("response.output_text.delta", "partial"),
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    usage=_usage(3, 4),
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)
    recorded: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, token_tracker=tracker
    )
    chunks = [chunk async for chunk in result]

    assert chunks == ["partial", ""], "partial output is kept with truncation marker"
    assert is_truncated_response(chunks[-1])
    assert not is_truncated_response(chunks[0])
    assert recorded == [{"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}]


async def test_streaming_empty_truncation_raises_non_retryable(monkeypatch):
    stream = _FakeStream(
        [
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    usage=_usage(3, 120, reasoning_tokens=120),
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(EmptyTruncatedResponseError):
        await _collect(result)


def _incomplete(
    reason: str, usage: Any = None, output: list[Any] | None = None
) -> SimpleNamespace:
    return SimpleNamespace(
        type="response.incomplete",
        response=SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason=reason),
            usage=usage,
            output=output or [],
        ),
    )


async def test_streaming_non_budget_incomplete_terminal_raises(monkeypatch):
    """`response.incomplete` also covers stops that are not token-limit
    truncation. Without a branch of its own, a content-filtered stream with no
    text ends successfully and empty. A content_filter stop is a provider
    moderation verdict, so it raises the non-retryable typed error. The text
    the terminal carries must not be yielded through the terminal fallback
    before the raise."""
    _patch_client(
        monkeypatch,
        _FakeStream(
            [_incomplete("content_filter", _usage(3, 0), [_message("blocked")])]
        ),
    )

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    chunks: list[str] = []
    with pytest.raises(ContentPolicyViolationError) as excinfo:
        async for chunk in result:
            chunks.append(chunk)
    assert "content_filter" in str(excinfo.value)
    assert chunks == []


async def test_streaming_non_budget_incomplete_is_not_masked_by_partial_text(
    monkeypatch,
):
    """Text yielded before a stopped terminal is the tail of a generation that
    did not finish, so it must not be presented as a complete answer."""
    stream = _FakeStream(
        [
            _delta("response.output_text.delta", "par"),
            _incomplete("content_filter"),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    chunks: list[str] = []
    with pytest.raises(ContentPolicyViolationError):
        async for chunk in result:
            chunks.append(chunk)
    assert "".join(chunks) == "par"


async def test_streaming_non_budget_incomplete_still_counts_usage(monkeypatch):
    """A stopped generation spent its budget like any other attempt."""
    _patch_client(
        monkeypatch, _FakeStream([_incomplete("content_filter", _usage(4, 1))])
    )
    recorded: list[dict[str, int]] = []

    result = await openai_responses_complete_if_cache(
        "gpt-5.6",
        "hi",
        stream=True,
        token_tracker=SimpleNamespace(add_usage=recorded.append),
    )

    with pytest.raises(ContentPolicyViolationError):
        await _collect(result)
    # The attempt spent its budget whether or not the output was usable.
    assert recorded == [{"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}]


async def test_streaming_refusal_deltas_raise_with_the_refusal_text(monkeypatch):
    """A refusal streams on its own event type and can still end with
    `response.completed`, so an unhandled one ends the iterator empty. Text in
    the terminal payload must not be yielded through the terminal fallback
    before the raise."""
    stream = _FakeStream(
        [
            _delta("response.refusal.delta", "I cannot "),
            _delta("response.refusal.delta", "help with that"),
            SimpleNamespace(
                type="response.completed",
                response=_response(output=[_message("leaked")], usage=_usage(6, 4)),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    chunks: list[str] = []
    with pytest.raises(ResponseRefusedError) as excinfo:
        async for chunk in result:
            chunks.append(chunk)
    assert "I cannot help with that" in str(excinfo.value)
    assert chunks == []


async def test_streaming_refusal_done_event_is_used_when_no_deltas_arrived(
    monkeypatch,
):
    """`response.refusal.done` carries the whole refusal, so it is the fallback
    rather than an addition - using both would duplicate the text."""
    stream = _FakeStream(
        [
            SimpleNamespace(type="response.refusal.done", refusal="policy: no"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", usage=None),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(ResponseRefusedError) as excinfo:
        await _collect(result)
    assert str(excinfo.value).count("policy: no") == 1


async def test_streaming_empty_refusal_delta_does_not_disarm_the_done_fallback(
    monkeypatch,
):
    """An empty delta is still a refusal, but it is not the refusal *text*.
    Letting it stand in for the text would suppress the raise and skip the
    `.done` event that carries the actual reason."""
    stream = _FakeStream(
        [
            _delta("response.refusal.delta", ""),
            SimpleNamespace(type="response.refusal.done", refusal="policy: no"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", usage=None),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(ResponseRefusedError) as excinfo:
        await _collect(result)
    assert "policy: no" in str(excinfo.value)


async def test_streaming_textless_refusal_still_raises(monkeypatch):
    """A refusal event with no text anywhere is still a refusal; ending the
    iterator on it would report the refused turn as an empty answer."""
    stream = _FakeStream(
        [
            _delta("response.refusal.delta", ""),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", usage=None),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(ResponseRefusedError):
        await _collect(result)


async def test_streaming_refusal_falls_back_to_the_terminal_content_parts(monkeypatch):
    """Sibling of the `_extract_text` fallback: a server that populates the
    terminal payload without emitting the refusal events must not end the
    iterator empty and successful."""
    stream = _FakeStream(
        [
            SimpleNamespace(
                type="response.completed",
                response=_response(output=[_refusal("I will not answer that")]),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(ResponseRefusedError) as excinfo:
        await _collect(result)
    assert "I will not answer that" in str(excinfo.value)


async def test_streaming_unreadable_incomplete_terminal_raises(monkeypatch):
    """A terminal this driver cannot read reports "unknown" and takes the
    stopped-generation path: incomplete is not complete, and guessing which
    reason it was would be worse."""
    stream = _FakeStream([SimpleNamespace(type="response.incomplete", response=None)])
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(InvalidResponseError) as excinfo:
        await _collect(result)
    assert "unknown" in str(excinfo.value)


async def test_streaming_refusal_done_does_not_duplicate_the_deltas(monkeypatch):
    stream = _FakeStream(
        [
            _delta("response.refusal.delta", "no can do"),
            SimpleNamespace(type="response.refusal.done", refusal="no can do"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="completed", usage=None),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(ResponseRefusedError) as excinfo:
        await _collect(result)
    assert str(excinfo.value).count("no can do") == 1


async def test_streaming_reasoning_only_truncation_is_not_treated_as_empty(monkeypatch):
    """Reasoning text already reached the consumer inside <think>, so the
    stream ends normally rather than raising."""
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", "thinking"),
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    usage=_usage(3, 9, reasoning_tokens=9),
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, enable_cot=True
    )
    chunks = [chunk async for chunk in result]

    assert chunks == ["<think>", "thinking", "</think>", ""]
    assert is_truncated_response(chunks[-1])
    assert not any(is_truncated_response(chunk) for chunk in chunks[:-1])


async def test_streaming_failed_terminal_raises_with_the_provider_reason(monkeypatch):
    """`response.failed` is neither a completed/incomplete terminal nor the
    separate `error` event, so an unhandled one would end the iterator
    successfully on the partial text it had already yielded."""
    stream = _FakeStream(
        [
            _delta("response.output_text.delta", "partial"),
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(
                    status="failed",
                    error=SimpleNamespace(
                        code="server_error", message="upstream exploded"
                    ),
                    usage=_usage(3, 4),
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    with pytest.raises(InvalidResponseError) as excinfo:
        await _collect(result)
    assert "server_error" in str(excinfo.value)
    assert "upstream exploded" in str(excinfo.value)


async def test_streaming_failed_terminal_still_counts_usage(monkeypatch):
    """The attempt was billed whether or not it produced a usable answer,
    matching how the truncated terminal accounts before raising."""
    stream = _FakeStream(
        [
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(
                    status="failed",
                    error=SimpleNamespace(code="server_error", message="boom"),
                    usage=_usage(3, 4),
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)
    recorded: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, token_tracker=tracker
    )

    with pytest.raises(InvalidResponseError):
        await _collect(result)
    assert recorded == [{"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}]


async def test_streaming_failed_terminal_closes_an_open_think_tag(monkeypatch):
    """Reasoning already opened `<think>`; the error path must still close it
    so the consumer is not left holding an unterminated tag."""
    chunks: list[str] = []
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", "thinking"),
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(
                    status="failed",
                    error=SimpleNamespace(code="server_error", message="boom"),
                    usage=None,
                ),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, enable_cot=True
    )

    with pytest.raises(InvalidResponseError):
        async for chunk in result:
            chunks.append(chunk)
    assert "".join(chunks) == "<think>thinking</think>"


async def _non_streaming_failure(monkeypatch, payload, **kwargs) -> BaseException:
    """Return the exception a non-streaming call ends on.

    The decorator re-raises the last attempt's own exception (``reraise=True``),
    so the driver's error type reaches the caller directly, not wrapped in a
    ``tenacity.RetryError``.
    """
    _patch_client(monkeypatch, payload)

    with pytest.raises(Exception) as excinfo:
        await openai_responses_complete_if_cache("gpt-5.6", "hi", **kwargs)
    return excinfo.value


async def test_failed_status_raises_rather_than_reporting_empty_output(monkeypatch):
    """The non-streaming sibling of `response.failed`: a request accepted at
    the transport layer that failed during generation comes back as a payload
    with status "failed", not as an exception from responses.create()."""
    payload = _response(status="failed")
    payload.error = SimpleNamespace(code="server_error", message="upstream exploded")

    error = await _non_streaming_failure(monkeypatch, payload)

    assert isinstance(error, InvalidResponseError)
    assert "server_error" in str(error)
    assert "upstream exploded" in str(error)


async def test_failed_status_is_not_masked_by_partial_output(monkeypatch):
    """Content on a failed payload is the tail of a generation that did not
    finish, so returning it would present a failure as a short answer."""
    payload = _response(output=[_message("partial")], status="failed")
    payload.error = SimpleNamespace(code="server_error", message="boom")

    error = await _non_streaming_failure(monkeypatch, payload)

    assert isinstance(error, InvalidResponseError)


async def test_failed_status_counts_usage_before_raising(monkeypatch):
    payload = _response(status="failed", usage=_usage(5, 2))
    payload.error = SimpleNamespace(code="server_error", message="boom")
    recorded: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    await _non_streaming_failure(monkeypatch, payload, token_tracker=tracker)

    # One entry per attempt: each retry is a separately billed request.
    assert recorded
    assert all(
        counts == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        for counts in recorded
    )


async def test_refusal_content_part_raises_rather_than_reporting_empty_output(
    monkeypatch,
):
    """The non-streaming sibling of the refusal events: a refused turn carries
    `refusal` content parts, which the body walk skips, so the payload would
    otherwise be diagnosed as "model produced no output"."""
    payload = _response(output=[_refusal("I will not answer that")])

    error = await _non_streaming_failure(monkeypatch, payload)

    assert isinstance(error, ResponseRefusedError)
    assert "I will not answer that" in str(error)


@pytest.mark.parametrize(
    "reason, error_cls, attempts",
    [
        # A provider moderation verdict: the non-retryable typed error.
        pytest.param("content_filter", ContentPolicyViolationError, 1, id="policy"),
        # Any other non-budget stop keeps the retryable InvalidResponseError.
        pytest.param("upstream_stop", InvalidResponseError, 3, id="other-stop"),
    ],
)
async def test_non_budget_incomplete_status_raises(
    monkeypatch, reason, error_cls, attempts
):
    """The non-streaming sibling of the stopped terminal: content on a payload
    stopped for a non-budget reason is the tail of a generation that did not
    finish, so returning it would present it as a complete answer."""
    client = _patch_client(
        monkeypatch,
        _response(
            output=[_message("partial")],
            status="incomplete",
            incomplete_reason=reason,
        ),
    )

    with pytest.raises(error_cls) as excinfo:
        await openai_responses_complete_if_cache("gpt-5.6", "hi")

    assert type(excinfo.value) is error_cls
    assert reason in str(excinfo.value)
    assert len(client.responses.calls) == attempts
    assert client.closed


async def test_budget_truncation_still_returns_its_partial_content(monkeypatch):
    """The one incomplete reason that keeps its output: the model chose where
    to stop within a limit the caller set."""
    _patch_client(
        monkeypatch,
        _response(
            output=[_message("partial")],
            status="incomplete",
            incomplete_reason="max_output_tokens",
        ),
    )

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi")

    assert result == "partial"
    assert is_truncated_response(result)


async def test_streaming_completed_with_no_text_raises_like_non_streaming(
    monkeypatch,
):
    """A clean `response.completed` with no output_text delta and no
    reasoning delta at all (a forwarded `tools` request that only produced a
    function call, or a compatible gateway supplying an empty terminal) must
    not end the iterator successfully on nothing -- `_handle_non_streaming`
    already raises InvalidResponseError for the equivalent empty,
    non-truncated payload (see test_empty_output_without_truncation_raises_retryable)."""
    stream = _FakeStream(
        [
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(usage=_usage(3, 0)),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)
    with pytest.raises(InvalidResponseError) as excinfo:
        await _collect(result)

    assert not isinstance(excinfo.value, EmptyTruncatedResponseError)


async def test_streaming_completed_with_reasoning_only_does_not_raise(monkeypatch):
    """The empty-output check must key on body OR reasoning text, not body
    text alone -- a reasoning-only completed turn is still usable output."""
    stream = _FakeStream(
        [
            _delta("response.reasoning_summary_text.delta", "trace"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(usage=_usage(3, 4)),
            ),
        ]
    )
    _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6", "hi", stream=True, enable_cot=True
    )

    assert await _collect(result) == "<think>trace</think>"


# --------------------------------------------------------------------------
# Content-moderation verdicts (ContentPolicyViolationError)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status, error_cls, body",
    [
        # DashScope: the BadRequestError branch.
        pytest.param(
            400,
            BadRequestError,
            {
                "code": "data_inspection_failed",
                "type": "invalid_request_error",
                "message": "Input data may contain inappropriate content.",
            },
            id="dashscope-400",
        ),
        # Baidu Qianfan: a 403 verdict reaches the generic except branch.
        pytest.param(
            403,
            PermissionDeniedError,
            {
                "code": "system_unsafe",
                "type": "unsafe_request",
                "message": "system message contains inappropriate content",
            },
            id="qianfan-403",
        ),
    ],
)
@pytest.mark.parametrize(
    ("client_configs", "client_closed"),
    [
        pytest.param({}, True, id="sdk-owned"),
        pytest.param({"http_client": object()}, False, id="caller-http-client"),
    ],
)
async def test_policy_status_error_fails_after_one_attempt(
    monkeypatch, status, error_cls, body, client_configs, client_closed
):
    """Each except branch classifies a moderation verdict once, keeping the
    provider's reason, and closes only a client the driver owns."""
    request = httpx.Request("POST", "https://proxy.example/v1/responses")
    response = httpx.Response(status_code=status, request=request)
    error = error_cls(f"Error code: {status} - {body}", response=response, body=body)
    client = _patch_client(monkeypatch, error)

    with pytest.raises(ContentPolicyViolationError) as excinfo:
        await openai_responses_complete_if_cache(
            "gpt-5.6", "hi", openai_client_configs=client_configs
        )

    assert len(client.responses.calls) == 1
    assert "inappropriate content" in str(excinfo.value)
    assert client.closed is client_closed


async def test_streaming_mid_stream_policy_apierror_raises(monkeypatch):
    """The streaming except branch must classify a mid-stream moderation
    APIError too; partial text already yielded is preserved, cleanup runs."""
    body = {
        "code": "data_inspection_failed",
        "message": "Output data may contain inappropriate content.",
    }
    request = httpx.Request("POST", "https://proxy.example/v1/responses")
    error = APIError(f"Error code: 400 - {body}", request=request, body=body)
    stream = _FailingOpenAIStream([_delta("response.output_text.delta", "par")], error)
    client = _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)

    chunks: list[str] = []
    with pytest.raises(ContentPolicyViolationError) as excinfo:
        async for chunk in result:
            chunks.append(chunk)

    assert "".join(chunks) == "par"
    assert "inappropriate content" in str(excinfo.value)
    await result.aclose()
    stream.aclose.assert_awaited_once()
    assert client.closed


@pytest.mark.parametrize(
    ("client_configs", "client_closed"),
    [
        pytest.param({}, True, id="sdk-owned"),
        pytest.param({"http_client": object()}, False, id="caller-http-client"),
    ],
)
async def test_streaming_unstarted_aclose_closes_resources_once(
    monkeypatch, client_configs, client_closed
):
    """Closing before iteration releases the stream and owned client once."""
    stream_cls = _CloseOnlyStream if "http_client" in client_configs else _FakeStream
    stream = stream_cls(_DELTAS)
    client = _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache(
        "gpt-5.6",
        "hi",
        stream=True,
        openai_client_configs=client_configs,
    )
    assert stream.close_count == 0
    assert not client.closed

    await result.aclose()
    await result.aclose()
    with pytest.raises(StopAsyncIteration):
        await result.__anext__()

    assert stream.close_count == 1
    assert client.closed is client_closed
    assert client.close_count == (1 if client_closed else 0)


async def test_streaming_early_aclose_closes_stream_and_client(monkeypatch):
    """GeneratorExit from an early aclose still releases stream and client."""
    stream = _FakeStream(
        [
            _delta("response.output_text.delta", "par"),
            _delta("response.output_text.delta", "tial"),
        ]
    )
    client = _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)
    assert await result.__anext__() == "par"
    await result.aclose()

    assert stream.close_count == 1
    assert client.closed


async def test_streaming_cancelled_read_closes_stream_and_client(monkeypatch):
    """CancelledError during a read closes resources and propagates."""
    stream = _StallingOpenAIStream([_delta("response.output_text.delta", "par")])
    client = _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)
    assert await result.__anext__() == "par"

    pending = asyncio.ensure_future(result.__anext__())
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    stream.aclose.assert_awaited_once()
    assert client.closed


async def test_streaming_client_closed_when_response_close_cancelled(monkeypatch):
    """CancelledError while closing the response still closes the client."""
    stream = _FakeStream(_DELTAS)
    stream.aclose = AsyncMock(side_effect=asyncio.CancelledError())
    client = _patch_client(monkeypatch, stream)

    result = await openai_responses_complete_if_cache("gpt-5.6", "hi", stream=True)
    with pytest.raises(asyncio.CancelledError):
        [chunk async for chunk in result]

    stream.aclose.assert_awaited_once()
    assert client.closed
