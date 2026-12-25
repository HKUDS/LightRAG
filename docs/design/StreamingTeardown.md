# Streaming response teardown

Applies to the NDJSON streaming routes: `/query/stream` (with and without
`include_progress`) and the Ollama-compatible `/api/generate` and `/api/chat`.
The helpers live in `lightrag/api/utils_api.py`: `ManagedStreamingResponse`,
`iter_async_stream`, `make_once_stream_closer` and `close_async_stream`.

## What Starlette does not do

A streaming route hands Starlette a body generator that wraps an upstream LLM
stream (usually an async generator from `lightrag/llm/`, which closes its HTTP
response and SDK client in its own `finally`). When the client goes away,
Starlette does not clean up behind it:

- **ASGI spec < 2.4** (uvicorn's HTTP protocols advertise 2.3): the response
  runs in a task group next to a `listen_for_disconnect` task. A disconnect
  cancels the group's AnyIO cancel scope. If the body is blocked in `send()`
  (back-pressure), it is left suspended at its `yield` and never closed; the
  upstream is closed only when the cyclic garbage collector finds it. If the
  body is waiting on the upstream's `__anext__()`, the cancellation enters the
  upstream generator, and AnyIO cancellation is *level-triggered*: every
  `await` in the upstream's `finally` raises `CancelledError` again, so its
  stream and client close are aborted.
- **ASGI spec >= 2.4**: an `OSError` from `send()` becomes `ClientDisconnect`;
  the body iterator is not closed, and `background` does not run.
- On either version, if `send()` fails on `http.response.start` the body
  generator never starts, so its `finally` never runs.

## How the routes close everything

- `ManagedStreamingResponse.__call__` runs `on_close` once in a `finally`, under
  a shielded cancel scope, after both ASGI paths. `on_close` closes the body
  generator and then every resource the route already holds: the upstream
  iterator, and for `include_progress` the background `query_task` (cancelled
  and awaited) and a `response_iterator` it returned that nobody consumed.
- `iter_async_stream` pulls the upstream in a producer task of its own. A
  disconnect then reaches the upstream as one ordinary task cancellation, so
  the upstream's async cleanup runs to completion. The consumer waits for the
  producer under a shield; a native `Task.cancel()` of the consumer that lands
  during that wait is held until the producer finishes, then re-raised, so a
  cancellation or an `asyncio.timeout()` is never turned into a normal end. A `CancelledError` the upstream raises by itself is
  told apart from one aimed at the consumer; the Ollama routes turn the former
  into their `"Stream was cancelled by server"` + `done: true` frames and
  re-raise the latter.
- Every close goes through `make_once_stream_closer`, so the layers above may
  overlap without closing a stream twice; a second caller waits for the first
  close to finish.

## LLM bindings: closing an unstarted stream

The OpenAI, OpenAI Responses, Anthropic and Ollama bindings create an
SDK/HTTP client before returning an async iterator, and OpenAI, OpenAI
Responses, Anthropic and Gemini also acquire (or start reading) the streaming
response before returning (Gemini reuses a cached client, so only its opened
`stream_iter` needs per-call closing, while Ollama sends its HTTP request on
the first read). In Python, calling `await agen.aclose()` on an async
generator that has never been started closes it without entering its body or
running its `finally`. A streaming route whose body generator never starts, or
closes the iterator before its first `__anext__()`, therefore used to leak the
pre-created client and response: the cleanup lived only in the iterator's
`finally`.

`lightrag/llm/_stream_utils.py` closes that gap:

- `make_once_async_closer(cleanup)` runs `cleanup` at most once. A concurrent
  caller waits for the first run to finish; a caller arriving after it finished
  returns without another await point, so overlapping close paths do not close
  an SDK client twice.
- `ManagedAsyncStream(stream, on_close)` wraps the binding's iterator. It runs
  `on_close` (the same once-only closer) when the stream ends, raises, or is
  closed early. An unstarted `aclose()` closes the wrapped iterator when it
  has an `aclose` method and then runs `on_close` directly, so resources
  acquired before the generator body runs are still released. Once closed,
  later `__anext__()` calls raise `StopAsyncIteration` and extra `aclose()`
  calls are no-ops. Because `ManagedAsyncStream` subclasses
  `collections.abc.AsyncIterator` rather than Python's non-subclassable
  `AsyncGeneratorType` (matching `LightRAG.aquery`'s `str | AsyncIterator[str]`
  return contract), callers branching on streaming responses should check
  `isinstance(resp, AsyncIterator)` (or `isinstance(resp, str)`) rather than
  `inspect.isasyncgen(resp)`.

Each affected binding builds `_cleanup` and
`close_resources = make_once_async_closer(_cleanup)` before returning
`ManagedAsyncStream(...)`, calls `await close_resources()` in the iterator's
`finally`, and runs the same cleanup when the wrapper is closed before
iteration. OpenAI and OpenAI Responses keep a caller-supplied `http_client`
open because `_close_openai_client_if_unowned` is the client step of
`_cleanup`. Ollama and Gemini also close the iterator whose first read failed
before re-raising, so a retry opens a fresh stream instead of reusing a failed
one.

### Nested try/finally invariant

`_cleanup` must nest the two closes:

```python
async def _cleanup() -> None:
    try:
        await close_stream_response()
    finally:
        await close_client_if_unowned()
```

`asyncio.CancelledError` is a `BaseException`, so a cancellation delivered
while closing the stream response would otherwise skip the client close and
leak the outer client. For the same reason, a generator's `finally` puts its
COT-tag close in a `try` whose `finally` awaits `close_resources()`, keeping
resource cleanup alive if that close raises a `BaseException`.

Bedrock and Lollms are intentionally not wrapped: they open their
client/session lazily inside an `async with` inside the stream generator
itself, so an unstarted iterator holds no pre-acquired client or response to
leak.

## Rules for a new streaming route

- Return `ManagedStreamingResponse` with an `on_close` that closes the body
  generator and every upstream resource, even if the body never started.
- Consume an upstream through `iter_async_stream` and close that generator
  explicitly (`aclose()` in a `finally`): `async for` does not close it when
  the body is closed at a `yield`.
- Never catch `asyncio.CancelledError` to emit frames: it is the client or the
  server going away. React to `UpstreamStreamCancelled` instead.

## Residues

- AnyIO shields hold off AnyIO cancellation only. A raw `Task.cancel()` on the
  request task (for example at server shutdown) can still cut a close short;
  the upstream is then closed by the garbage collector.
- The `include_progress` cleanup waits for `query_task` to finish cancelling. A
  query that suppressed cancellation would hold the response open; the query
  path must let `CancelledError` propagate.
