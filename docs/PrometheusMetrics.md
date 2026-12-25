# Prometheus Metrics

LightRAG Server can expose its operational state at `GET /metrics` in the
Prometheus text exposition format (version 0.0.4). Prometheus, Grafana Agent /
Alloy, VictoriaMetrics and other scrapers that read this format can collect it
directly.

## Enabling the endpoint

The endpoint is off by default. Turn it on in `.env`:

```bash
ENABLE_METRICS=true
```

When `ENABLE_METRICS` is not `true`, the route is not registered and
`/metrics` returns 404.

The endpoint adds no dependency. It does not use `prometheus_client`.

## Authentication

`/metrics` uses the same authentication as the other API routes:

| Server configuration | What the scraper must send |
|---|---|
| No `AUTH_ACCOUNTS` and no `LIGHTRAG_API_KEY` | Nothing |
| `LIGHTRAG_API_KEY` set | `X-API-Key: <key>` |
| Only `AUTH_ACCOUNTS` set | A JWT. Tokens expire, so this is not practical for a scraper. Set `LIGHTRAG_API_KEY` too, or use the whitelist below. |

If the scraper reaches the server only over a private network, you can add
`/metrics` to `WHITELIST_PATHS` (for example
`WHITELIST_PATHS=/health,/api/*,/metrics`). The endpoint then needs no
credential. The metrics hold counts and flags only, but you should still not
whitelist the path on a port that the public can reach.

With `LIGHTRAG_API_PREFIX`, the path is `<prefix>/metrics`.

## Scrape configuration

Prometheus releases that support `http_headers` in `scrape_configs` (3.x does)
can send the API key as a header:

```yaml
scrape_configs:
  - job_name: lightrag
    metrics_path: /metrics
    scrape_interval: 30s  # 15s or more; see "Scrape cost" below
    static_configs:
      - targets: ["lightrag:9621"]
    http_headers:
      X-API-Key:
        files: ["/etc/prometheus/lightrag_api_key"]
```

Leave out `http_headers` when the server has no API key or when `/metrics` is
whitelisted.

### Scrape cost

Each scrape runs one per-status count query against the doc-status storage
(`get_all_status_counts`). This is the only metric that reads storage; the
others come from memory. Use a scrape interval of 15 seconds or more. The
read is bounded to 5 seconds (see [Failures](#failures)).

## Metrics

All metrics are read when the scrape arrives, from the same sources as the
authenticated part of `/health`. Labels are limited to the workspace, the
document status, the queue name, the webhook URL and outcome, and, on the
queue counters only, the worker process ID, so the number of series stays
small. A worker restart starts new `worker` series for the queue counters.
That is normal churn for a
multi-process target.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `lightrag_info` | gauge | `core_version`, `api_version` | Always 1. Use it to see which version runs. |
| `lightrag_documents` | gauge | `workspace`, `status` | Documents in the doc-status storage per status (`pending`, `processing`, `processed`, `failed`, ...). Every status is exported, with 0 when no document has it, on every backend. The backends' `all` total is not exported; use `sum(lightrag_documents)`. |
| `lightrag_pipeline_busy` | gauge | `workspace` | 1 while the pipeline is processing documents. |
| `lightrag_pipeline_scanning` | gauge | `workspace` | 1 while an input-directory scan runs. |
| `lightrag_pipeline_destructive_busy` | gauge | `workspace` | 1 while a clear or delete operation holds the pipeline. |
| `lightrag_pipeline_pending_enqueues` | gauge | `workspace` | Enqueue requests that were accepted but are not yet in doc status. |
| `lightrag_queue_queued` | gauge | `queue` | Calls waiting in the queue. |
| `lightrag_queue_running` | gauge | `queue` | Calls that are executing. |
| `lightrag_queue_in_flight` | gauge | `queue` | Calls accepted and not finished. |
| `lightrag_queue_max_async` | gauge | `queue` | The configured concurrency limit of one worker process. It is not summed across workers. |
| `lightrag_queue_workers` | gauge | `queue` | Active worker tasks. |
| `lightrag_queue_reporting_workers` | gauge | `queue` | Worker processes whose stats this scrape includes. Lower than the number of gunicorn workers means a partial view. |
| `lightrag_queue_submitted_total` | counter | `queue`, `worker` | Calls submitted. |
| `lightrag_queue_completed_total` | counter | `queue`, `worker` | Calls completed. |
| `lightrag_queue_failed_total` | counter | `queue`, `worker` | Calls that raised an error. |
| `lightrag_queue_cancelled_total` | counter | `queue`, `worker` | Calls cancelled. |
| `lightrag_queue_rejected_total` | counter | `queue`, `worker` | Calls refused because the queue was full. |
| `lightrag_webhook_events_total` | counter | `url`, `outcome` | Webhook delivery attempts per endpoint, with `outcome` one of `delivered`, `failed` or `dropped`. Only when `WEBHOOK_URLS` is set. `url` is redacted (no credentials, no query string). Dropped is a webhook queue that was full; see [DocumentEvents.md](DocumentEvents.md). |
| `lightrag_scrape_error` | gauge | `source` | 1 when a source (`documents`, `pipeline`, `queues`, `webhooks`) failed during this scrape. |

The `queue` label is `llm_<role>` for each role LLM (`llm_extract`,
`llm_keyword`, `llm_query`, `llm_vlm`), plus `embedding` and `rerank`. A queue
that is not configured (for example, `rerank` without a rerank binding) has no
series.

## Multiple workers

Under `lightrag-gunicorn`, each scrape is answered by one worker, but the
numbers are server-wide:

- Queue gauges (`queued`, `running`, `in_flight`, `workers`) come from the
  cross-worker aggregated view, which sums the snapshot that every worker
  publishes. `max_async` is the limit of one worker.
- Queue counters are exported once per worker, with a `worker` label (the
  process ID).
- Document counts come from the doc-status storage.
- Pipeline flags come from the shared `pipeline_status` dict.

The endpoint keeps no per-process counters, so it needs no multiprocess mode.
The queue counters are not summed on the server. A sum would drop a worker's
share when the worker exits or its snapshot goes stale, and Prometheus would
count that drop as a reset and add the whole new value as increase. Each
per-worker series only goes up, so sum it in the query instead:

```promql
sum by (queue) (rate(lightrag_queue_completed_total[5m]))
```

When aggregation fails, the scrape falls back to the answering worker's own
stats: the counters then hold only that worker's series, and
`lightrag_queue_reporting_workers` is 1.

## Failures

Each source is read on its own. If one fails (for example, the doc-status
database is down), the scrape still returns the other metrics, sets
`lightrag_scrape_error{source="documents"}` to 1 and logs a warning. The
endpoint does not return an error status for a source failure, so the metrics
that still work stay visible.

The document count read is given at most 5 seconds. A doc-status backend that
retries through an outage can take minutes to give up; past 5 seconds the
scrape stops waiting for it and reports it as a `documents` failure, so a
scraper with the default 10-second `scrape_timeout` still gets the rest. Keep
`scrape_timeout` above 5 seconds.

## Example alerts

```yaml
groups:
  - name: lightrag
    rules:
      - alert: LightRAGFailedDocuments
        expr: lightrag_documents{status="failed"} > 0
        for: 15m
      - alert: LightRAGQueueRejecting
        expr: sum by (queue) (increase(lightrag_queue_rejected_total[10m])) > 0
      # queued is summed over workers and max_async is per worker, so scale
      # the limit by the reporting workers. With a global concurrency limit
      # the limit is shared: leave out the reporting_workers factor.
      - alert: LightRAGExtractBacklog
        expr: >-
          lightrag_queue_queued{queue="llm_extract"}
          > 4 * lightrag_queue_max_async{queue="llm_extract"}
          * lightrag_queue_reporting_workers{queue="llm_extract"}
        for: 30m
      - alert: LightRAGMetricsSourceDown
        expr: lightrag_scrape_error == 1
        for: 5m
```

## Not included

HTTP request rates and latency histograms are not exported. A reverse proxy or
an ingress controller usually reports them already, and they would need
per-process counters.
