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
