# Provider Rate Limits (RPM / TPM)

LightRAG limits how many provider calls run **at once** (`MAX_ASYNC_LLM`,
`EMBEDDING_FUNC_MAX_ASYNC`, `MAX_ASYNC_RERANK`). Hosted providers meter
something else: **requests and tokens per minute**. A fast model on a small
quota tier therefore gets 429 responses on every ingestion burst. The bindings
retry those 429s and honor `Retry-After`, but every rejected request is wasted
time, and with a long backlog the retries can still run out of budget and fail
the document.

The rate limits below pace the calls on the client side, so the provider
rarely has to reject anything.

## Settings

| Environment variable | `LightRAG` field | Limits |
| --- | --- | --- |
| `LLM_RPM` | `llm_requests_per_minute` | LLM calls started per minute, all roles together |
| `LLM_TPM` | `llm_tokens_per_minute` | LLM tokens per minute (estimated input + `max_tokens`) |
| `EMBEDDING_RPM` | `embedding_requests_per_minute` | Embedding calls (batches) per minute |
| `EMBEDDING_TPM` | `embedding_tokens_per_minute` | Embedded tokens per minute |
| `RERANK_RPM` | `rerank_requests_per_minute` | Rerank calls per minute |

Each limit is off when it is unset or `0`; that is the default, so nothing
changes unless you set one. A negative value is refused at startup.

Set them a little below your provider tier, for example 90 %, so traffic
from other clients on the same key still fits.

```env
# OpenAI tier with 500 RPM / 200k TPM for the chat model
LLM_RPM=450
LLM_TPM=180000
EMBEDDING_TPM=900000
```

When the core library is used without the server:

```python
rag = LightRAG(
    ...,
    llm_requests_per_minute=450,
    llm_tokens_per_minute=180_000,
    embedding_tokens_per_minute=900_000,
)
```

## How it works

- **Sliding window.** Each limit counts the calls (or tokens) admitted in the
  last 60 seconds, the window most providers use. A call that does not fit
  waits until enough old calls leave the window.
- **Inside the worker queue.** The wait happens in the
  `priority_limit_async_func_call` worker, after queue priority has picked
  the call and right before the provider request starts. Queries therefore
  still go ahead of ingestion. Waiting calls are then served first come,
  first served.
- **Timeouts.** The wait is not counted against the call's execution timeout
  (`LLM_TIMEOUT` and the others) or the stuck-task health check, so pacing
  never turns into a worker timeout. An explicit caller timeout (`_timeout`)
  still covers it, and a call whose caller gives up while it waits is never
  sent.
- **One LLM budget.** The LLM limits are shared by every LLM role (extract,
  keyword, query, vlm), including role queues rebuilt by a runtime role
  update. If a role uses a different provider through `role_llm_configs`, it
  still draws from this shared budget.
- **Token estimate.** LLM tokens are counted before the call with the content
  tokenizer (`TIKTOKEN_MODEL_NAME`, or the tokenizer passed to `LightRAG`):
  prompt, system prompt and history text. Image parts count nothing. The
  output cap is added too (`max_tokens`, `max_completion_tokens` or
  `max_output_tokens`, from the call or the role's model kwargs), because
  providers such as OpenAI reserve it against the quota when the request
  arrives. Embedding tokens are the tokens of the texts in the batch. If the
  estimate fails (an unusual prompt type), that call counts as 0 tokens and
  a warning is logged once.
- **Oversized calls.** A single call that needs more tokens than the
  per-minute budget is sent alone, once the window holds no other tokens,
  instead of waiting forever. It is logged as a warning.

## Multiple workers

The limits are kept per process. `lightrag-gunicorn` divides each configured
limit by `WORKERS` and rounds down, but never below 1. With `WORKERS=4` and
`LLM_RPM=400`, each worker paces itself to 100 calls per minute. A worker
with nothing to do does not lend its share to the others, so total
throughput can stay below the limit when the load is uneven. This is the
cost of having no cross-process coordination on every call.

Several LightRAG servers (or other applications) that share one API key do
not know about each other. Give each one its share of the quota.

## Monitoring

`GET /health` reports this worker's counters under `rate_limit_status`, one
entry per queue (`null` when its limits are off):

```json
"rate_limit_status": {
  "llm": {
    "requests_per_minute": 450,
    "tokens_per_minute": 180000,
    "requests_in_window": 212,
    "tokens_in_window": 171904,
    "waiting": 3,
    "admitted_total": 5120,
    "throttled_total": 381,
    "wait_seconds_total": 902.4,
    "oversized_total": 0
  },
  "embedding": null,
  "rerank": null
}
```

`throttled_total` counts the calls that had to wait, and
`wait_seconds_total` is the total time they waited. The core library exposes
the same data through `LightRAG.get_rate_limit_status()`. When calls start
to wait, an INFO line is logged at most every 30 seconds per queue. Every
wait is logged at DEBUG.

## Relation to 429 retries

Pacing does not replace the bindings' 429 handling. The token count is an
estimate, and other clients may share the quota, so an occasional 429 can
still happen. It is retried as before. Pacing makes those retries rare
instead of routine.
