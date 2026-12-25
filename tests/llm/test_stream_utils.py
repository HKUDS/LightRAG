"""Offline tests for the LLM streaming teardown helpers."""

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest

from lightrag.llm._stream_utils import ManagedAsyncStream, make_once_async_closer

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class _FakeAsyncStream:
    """Minimal async iterator recording its ``aclose`` calls."""

    def __init__(self, items=(), error=None, aclose_error=None):
        self._items = list(items)
        self._error = error
        self.aclose = AsyncMock(side_effect=aclose_error)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._items:
            return self._items.pop(0)
        if self._error is not None:
            raise self._error
        raise StopAsyncIteration


async def test_once_closer_runs_cleanup_once_and_waiters_follow():
    gate = asyncio.Event()
    events = []

    async def cleanup():
        events.append("start")
        await gate.wait()
        events.append("end")

    closer = make_once_async_closer(cleanup)
    first = asyncio.create_task(closer())
    await asyncio.sleep(0)
    second = asyncio.create_task(closer())
    await asyncio.sleep(0)

    assert events == ["start"]
    assert not second.done()

    gate.set()
    await asyncio.gather(first, second)
    await closer()
    assert events == ["start", "end"]


async def test_once_closer_marks_done_when_cleanup_raises():
    calls = []

    async def cleanup():
        calls.append("call")
        raise RuntimeError("cleanup failed")

    closer = make_once_async_closer(cleanup)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await closer()
    await closer()

    assert calls == ["call"]


async def test_managed_stream_unstarted_aclose_closes_resources_once():
    raw = _FakeAsyncStream(["chunk"])
    on_close = AsyncMock()
    stream = ManagedAsyncStream(raw, on_close)

    await stream.aclose()
    raw.aclose.assert_awaited_once()
    on_close.assert_awaited_once()

    await stream.aclose()
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    on_close.assert_awaited_once()


async def test_managed_stream_exhaustion_runs_on_close_once():
    raw = _FakeAsyncStream(["a"])
    on_close = AsyncMock()
    stream = ManagedAsyncStream(raw, on_close)

    assert isinstance(stream, AsyncIterator)
    assert [item async for item in stream] == ["a"]
    on_close.assert_awaited_once()

    await stream.aclose()
    on_close.assert_awaited_once()


async def test_managed_stream_read_error_closes_once_and_marks_closed():
    raw = _FakeAsyncStream([], error=RuntimeError("boom"))
    on_close = AsyncMock()
    stream = ManagedAsyncStream(raw, on_close)

    with pytest.raises(RuntimeError, match="boom"):
        await stream.__anext__()
    on_close.assert_awaited_once()

    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()
    await stream.aclose()
    on_close.assert_awaited_once()


async def test_managed_stream_close_without_underlying_aclose_still_closes():
    class _BareIterator:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    on_close = AsyncMock()
    stream = ManagedAsyncStream(_BareIterator(), on_close)

    await stream.aclose()
    on_close.assert_awaited_once()


async def test_managed_stream_cancelled_aclose_propagates_after_on_close():
    raw = _FakeAsyncStream(["a"], aclose_error=asyncio.CancelledError())
    on_close = AsyncMock()
    stream = ManagedAsyncStream(raw, on_close)

    with pytest.raises(asyncio.CancelledError):
        await stream.aclose()

    raw.aclose.assert_awaited_once()
    on_close.assert_awaited_once()
