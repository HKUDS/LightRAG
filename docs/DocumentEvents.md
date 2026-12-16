# Document Status Events and Webhooks

Ingestion is asynchronous: `POST /documents/upload`, `/documents/text` and
`/documents/texts` return a `track_id`, and the pipeline parses, chunks and
extracts the document later. Instead of polling
`GET /documents/track_status/{track_id}`, a program can be told when each
document reaches a final status:

- **SDK:** register a document status listener on `LightRAG`.
- **Server:** set `WEBHOOK_URLS` and LightRAG Server POSTs a signed JSON event to
  each URL.

Both are off by default.

## When an event is emitted

One event per document that reaches a final status, after that status is
written to `doc_status`:

| Event | Status | Emitted when |
| --- | --- | --- |
| `document.processed` | `processed` | The pipeline finished the document. |
| `document.failed` | `failed` | Parsing, analysis, chunking or extraction failed; the run was cancelled; the document is a duplicate (detected at enqueue or after parsing); the server could not extract a file it received. |

Not covered:

- `ainsert_custom_kg` and `ainsert_custom_chunks`. They run synchronously and
  their caller already holds the result.
- Deletions and status resets (`/documents/reprocess_failed` moves a document
  back to `pending`; its next final status is emitted again).
- A status write discarded because the run no longer owns the pipeline (see
  [PipelineConcurrencyContract.md](design/PipelineConcurrencyContract.md)).
  The new owner writes, and announces, the real final status.

### Delivery guarantees

Events are **best-effort notifications**. `doc_status` stays the source of truth:

- They are held in memory only. A restart, or a full webhook queue, loses
  them. Use `GET /documents/track_status/{track_id}` to recover.
- A webhook retry after a lost response can deliver the same event twice.
  De-duplicate by the `id` field (also sent as `X-LightRAG-Delivery`).
- Webhook deliveries run concurrently and are not ordered. Compare `updated_at`
  when the order matters.
- There is no per-track "all done" event: a `/documents/scan` keeps adding files
  to one `track_id`, so "every document of the track is final" can be true too
  early. Group the per-document events by `track_id` instead.

## SDK: document status listeners

```python
from lightrag import LightRAG
from lightrag.document_events import DocumentStatusEvent

async def on_status(event: DocumentStatusEvent) -> None:
    print(event.type, event.doc_id, event.file_path, event.error_msg)

rag = LightRAG(...)
await rag.initialize_storages()
rag.add_document_status_listener(on_status)

await rag.ainsert(["text one", "text two"], file_paths=["one.txt", "two.txt"])
# on_status is called twice, once per document

rag.remove_document_status_listener(on_status)
```

Rules:

- A listener is a plain function or a coroutine function and receives one
  `DocumentStatusEvent`.
- It runs inside the pipeline worker, so it must return quickly. Put slow work
  (network calls, database writes) on a queue, as the server's webhook
  dispatcher does.
- An exception it raises is logged as a warning and never fails the document.
- Registering the same listener twice is a no-op, and so is removing a listener
  that is not registered.

`DocumentStatusEvent` fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `doc_id` | `str` | Document id (a duplicate found at enqueue gets its own `dup-…` record) |
| `status` | `str` | `processed` or `failed` |
| `workspace` | `str` | Workspace of the `LightRAG` instance |
| `track_id` | `str \| None` | Tracking id returned by the insert call |
| `file_path` | `str \| None` | Stored file name |
| `chunks_count` | `int \| None` | Number of chunks |
| `content_length` | `int \| None` | Content length |
| `error_msg` | `str \| None` | Failure reason (`failed` only) |
| `updated_at` | `str \| None` | ISO 8601 time of the status write |

`event.type` gives `document.processed` or `document.failed`.

## Server: webhooks

| Variable | Default | Meaning |
| --- | --- | --- |
| `WEBHOOK_URLS` | empty (off) | Comma-separated `http(s)` endpoint URLs |
| `WEBHOOK_SECRET` | empty | HMAC-SHA256 signing secret; without it requests are unsigned |
| `WEBHOOK_EVENTS` | `document.processed,document.failed` | Events to send |
| `WEBHOOK_TIMEOUT` | `10` | Seconds per HTTP attempt |
| `WEBHOOK_MAX_RETRIES` | `3` | Retries after the first attempt |
| `WEBHOOK_QUEUE_SIZE` | `1000` | Pending deliveries kept in memory |

An invalid value (a non-http URL, an unknown event, a timeout of 0) stops the
server at startup.

The pipeline only queues the event; four background workers deliver it. When
the queue is full, new events are dropped with a warning. At shutdown the queue
is drained for up to 5 seconds. With Gunicorn each worker process has its own
dispatcher, and the worker that runs the pipeline sends the events.

### Request

```http
POST /hooks/lightrag HTTP/1.1
Content-Type: application/json
User-Agent: LightRAG-Webhook/<version>
X-LightRAG-Event: document.processed
X-LightRAG-Delivery: 5f0c3a6e9b8e4c1f8d4e2f7a1b3c5d7e
X-LightRAG-Timestamp: 1765792800
X-LightRAG-Signature: sha256=8c1f…

{"id":"5f0c3a6e9b8e4c1f8d4e2f7a1b3c5d7e","type":"document.processed",
 "created_at":"2026-12-15T10:00:00.123456+00:00","workspace":"",
 "data":{"doc_id":"doc-…","status":"processed","track_id":"upload_…",
         "file_path":"report.pdf","chunks_count":12,"content_length":48211,
         "error_msg":null,"updated_at":"2026-12-15T10:00:00.120000+00:00"}}
```

`data` has the `DocumentStatusEvent` fields except `workspace`, which is at the
top level. Every URL receives the same body and `id`.

### Retries

| Response | Action |
| --- | --- |
| `2xx` | Delivered |
| Connection error, timeout, `429`, `5xx` | Retried, up to `WEBHOOK_MAX_RETRIES` times |
| Any other status (`3xx`, `4xx`) | Final, not retried; redirects are not followed |

The wait before retry *n* (from 0) is `min(2^n, 30)` seconds. A numeric
`Retry-After` header on `429` or `503` replaces it, also capped at 30 seconds.
Each attempt gets a fresh `X-LightRAG-Timestamp` and signature.

### Verifying the signature

The signature is the hex HMAC-SHA256, keyed with `WEBHOOK_SECRET`, of
`"{X-LightRAG-Timestamp}." + raw request body`. Verify it on the raw bytes,
before parsing the JSON, and reject old timestamps to stop replays:

```python
import hashlib
import hmac
import time

def verify(secret: str, headers, body: bytes, tolerance: int = 300) -> bool:
    timestamp = headers["X-LightRAG-Timestamp"]
    if abs(time.time() - int(timestamp)) > tolerance:
        return False
    expected = hmac.new(
        secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", headers["X-LightRAG-Signature"])
```

Logs show endpoint URLs without credentials or query string, so a token in the
URL is not written to the log.
