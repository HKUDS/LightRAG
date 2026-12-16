"""Offline tests for the composable LLM fallback wrapper."""

from __future__ import annotations

import asyncio

import pytest

from lightrag.exceptions import PipelineCancelledException
from lightrag.llm.fallback import with_llm_fallback

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_fallback_passes_same_arguments_and_returns_first_result():
    calls = []

    async def primary(*args, **kwargs):
        calls.append(("primary", args, kwargs))
        raise ConnectionError("primary down")

    async def backup(*args, **kwargs):
        calls.append(("backup", args, kwargs))
        return "backup-answer"

    wrapped = with_llm_fallback(primary, backup)

    result = await wrapped("prompt", system_prompt="sys", max_tokens=12)

    assert result == "backup-answer"
    assert calls == [
        ("primary", ("prompt",), {"system_prompt": "sys", "max_tokens": 12}),
        ("backup", ("prompt",), {"system_prompt": "sys", "max_tokens": 12}),
    ]


@pytest.mark.asyncio
async def test_last_error_is_raised_unchanged_with_earlier_failures_as_notes(
    lightrag_log_records,
):
    primary_error = ConnectionError("primary down")
    middle_error = TimeoutError("middle slow")
    last_error = RuntimeError("last failed")

    async def primary(*args, **kwargs):
        raise primary_error

    async def middle(*args, **kwargs):
        raise middle_error

    async def last(*args, **kwargs):
        raise last_error

    wrapped = with_llm_fallback(primary, middle, last)

    with pytest.raises(RuntimeError) as exc_info:
        await wrapped("prompt")

    assert exc_info.value is last_error
    notes = getattr(exc_info.value, "__notes__", [])
    assert any("primary" in note and "primary down" in note for note in notes)
    assert any("middle" in note and "middle slow" in note for note in notes)
    warnings = [
        record.getMessage()
        for record in lightrag_log_records
        if record.levelname == "WARNING"
    ]
    assert any(
        "primary" in message and "primary down" in message for message in warnings
    )
    assert any("middle" in message and "middle slow" in message for message in warnings)


@pytest.mark.asyncio
async def test_should_fallback_limits_triggers_and_cancellation_never_retries():
    called = []

    async def primary(*args, **kwargs):
        called.append("primary")
        raise ValueError("bad request")

    async def backup(*args, **kwargs):
        called.append("backup")
        return "ok"

    wrapped = with_llm_fallback(
        primary,
        backup,
        should_fallback=lambda exc: isinstance(exc, ConnectionError),
    )

    with pytest.raises(ValueError, match="bad request"):
        await wrapped("prompt")
    assert called == ["primary"]

    cancelled_called = []

    async def cancelled(*args, **kwargs):
        cancelled_called.append("primary")
        raise PipelineCancelledException("stop")

    async def fallback(*args, **kwargs):
        cancelled_called.append("backup")
        return "should-not-run"

    wrapped_cancelled = with_llm_fallback(
        cancelled, fallback, should_fallback=lambda exc: True
    )
    with pytest.raises(PipelineCancelledException):
        await wrapped_cancelled("prompt")
    assert cancelled_called == ["primary"]


@pytest.mark.asyncio
async def test_stream_falls_back_only_before_first_chunk():
    async def failing_before_first_chunk(*args, **kwargs):
        if False:
            yield ""
        raise ConnectionError("stream failed before first chunk")

    async def healthy_stream(*args, **kwargs):
        yield "a"
        yield "b"

    wrapped = with_llm_fallback(failing_before_first_chunk, healthy_stream)
    stream = await wrapped("prompt")
    assert [chunk async for chunk in stream] == ["a", "b"]

    async def failing_after_first_chunk(*args, **kwargs):
        yield "first"
        raise ConnectionError("stream failed mid-answer")

    wrapped_midstream = with_llm_fallback(failing_after_first_chunk, healthy_stream)
    stream = await wrapped_midstream("prompt")
    iterator = stream.__aiter__()
    assert await anext(iterator) == "first"
    with pytest.raises(ConnectionError, match="stream failed mid-answer"):
        await anext(iterator)


@pytest.mark.asyncio
async def test_stream_all_candidates_fail_preserves_last_error_and_notes():
    first_error = ConnectionError("first stream down")
    second_error = TimeoutError("second stream timed out")

    async def first(*args, **kwargs):
        if False:
            yield ""
        raise first_error

    async def second(*args, **kwargs):
        if False:
            yield ""
        raise second_error

    wrapped = with_llm_fallback(first, second)
    stream = await wrapped("prompt")

    with pytest.raises(TimeoutError) as exc_info:
        await anext(stream.__aiter__())

    assert exc_info.value is second_error
    assert any(
        "first" in note and "first stream down" in note
        for note in getattr(exc_info.value, "__notes__", [])
    )


@pytest.mark.asyncio
async def test_cancelled_error_is_not_retried():
    called = []

    async def primary(*args, **kwargs):
        called.append("primary")
        raise asyncio.CancelledError()

    async def backup(*args, **kwargs):
        called.append("backup")
        return "should-not-run"

    wrapped = with_llm_fallback(primary, backup)
    with pytest.raises(asyncio.CancelledError):
        await wrapped("prompt")
    assert called == ["primary"]
