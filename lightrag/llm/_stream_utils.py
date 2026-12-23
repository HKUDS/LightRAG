"""Idempotent async-stream teardown helpers for LLM bindings.

See ``docs/design/StreamingTeardown.md`` for why bindings that acquire SDK
clients or responses before returning an iterator wrap it in
``ManagedAsyncStream``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

T = TypeVar("T")


def make_once_async_closer(
    cleanup: Callable[[], Awaitable[None]],
) -> Callable[[], Awaitable[None]]:
    """Return an async closer that runs ``cleanup`` at most once.

    A concurrent caller waits for the first call's cleanup to finish; a caller
    arriving after it finished returns without awaiting anything.
    """
    started = False
    done: asyncio.Event | None = None

    async def _close() -> None:
        nonlocal started, done
        if started:
            if done is not None and not done.is_set():
                await done.wait()
            return
        started = True
        done = asyncio.Event()
        try:
            await cleanup()
        finally:
            done.set()

    return _close


class ManagedAsyncStream(AsyncIterator[T]):
    """Async iterator that runs ``on_close`` once on exhaustion, error or close.

    Callers must ``await aclose()`` when they stop consuming early. Closing
    before the first ``__anext__()`` still runs ``on_close`` without relying on
    the wrapped async generator ever starting. Later ``__anext__()`` calls
    raise ``StopAsyncIteration``.
    """

    def __init__(
        self,
        stream: AsyncGenerator[T, Any] | AsyncIterator[T],
        on_close: Callable[[], Awaitable[None]],
    ) -> None:
        self._stream = stream
        self._on_close = make_once_async_closer(on_close)
        self._closed = False

    def __aiter__(self) -> ManagedAsyncStream[T]:
        return self

    async def __anext__(self) -> T:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await self._stream.__anext__()
        except StopAsyncIteration:
            self._closed = True
            await self._on_close()
            raise
        except BaseException:
            self._closed = True
            await self._on_close()
            raise

    async def aclose(self) -> None:
        self._closed = True
        try:
            aclose = getattr(self._stream, "aclose", None)
            if callable(aclose):
                await aclose()
        finally:
            await self._on_close()
