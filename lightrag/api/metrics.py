"""Prometheus text exposition for the opt-in ``GET /metrics`` route.

Rules for callers and maintainers:

* Every value is read at scrape time from a source ``/health`` already uses
  (doc-status counts, the shared ``pipeline_status`` dict, the aggregated queue
  stats). Nothing here counts on a hot path, and no per-process state is kept,
  so a scrape answered by any gunicorn worker reports the same server-wide
  numbers.
* Labels must stay bounded: workspace, document status, queue name and, on
  the queue counters only, the worker PID. Never label by document id, file
  name, query text or user. A worker restart starts new ``worker`` series;
  that churn is normal for multi-process Prometheus targets.
* Queue counters are exported per worker, never summed: a sum drops a
  worker's share when it exits or its snapshot goes stale, and Prometheus
  would count that drop as a counter reset. Query them with
  ``sum by (queue) (rate(...))``.
* One failing source must not blank the scrape. Each source is collected on
  its own and reports ``lightrag_scrape_error{source=...}`` (0 or 1); the
  failure is logged, never raised to the client.

Design notes and the metric catalogue: docs/PrometheusMetrics.md.
"""

from __future__ import annotations

import asyncio
import math
import os
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Literal, Mapping

from lightrag.base import DocStatus
from lightrag.utils import logger

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# The document counts are the only storage read in a scrape. A backend that
# retries through an outage can block for minutes, longer than any scraper
# waits, and the whole scrape would then be lost instead of returning the
# other sources. Past this budget the read is abandoned and reported as a
# ``documents`` source failure; the backend's retry policy is not changed.
# Kept below Prometheus' default 10 s scrape_timeout.
_DOCUMENT_COUNT_TIMEOUT = 5.0

MetricType = Literal["gauge", "counter"]

# Queue stat keys exported as gauges / counters. Anything else in the stats
# dict (queue_name, initialized, available, ...) is not a number to graph.
_QUEUE_GAUGES: tuple[tuple[str, str, str], ...] = (
    ("queued", "lightrag_queue_queued", "Calls waiting in the queue."),
    ("running", "lightrag_queue_running", "Calls currently executing."),
    (
        "in_flight",
        "lightrag_queue_in_flight",
        "Calls accepted and not finished (queued plus running).",
    ),
    (
        "max_async",
        "lightrag_queue_max_async",
        "Configured concurrency limit of one worker process (not summed).",
    ),
    ("worker_count", "lightrag_queue_workers", "Active queue worker tasks."),
    (
        "reporting_workers",
        "lightrag_queue_reporting_workers",
        "Worker processes whose stats this scrape includes.",
    ),
)
_QUEUE_COUNTERS: tuple[tuple[str, str, str], ...] = (
    ("submitted_total", "lightrag_queue_submitted_total", "Calls submitted."),
    ("completed_total", "lightrag_queue_completed_total", "Calls completed."),
    ("failed_total", "lightrag_queue_failed_total", "Calls that raised."),
    ("cancelled_total", "lightrag_queue_cancelled_total", "Calls cancelled."),
    (
        "rejected_total",
        "lightrag_queue_rejected_total",
        "Calls refused because the queue was full.",
    ),
)


@dataclass
class MetricFamily:
    """One metric name with its HELP, TYPE and samples."""

    name: str
    type: MetricType
    help: str
    samples: list[tuple[dict[str, str], float]] = field(default_factory=list)

    def add(self, value: float, **labels: str) -> None:
        self.samples.append((labels, value))


def _escape_label_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _format_value(value: float) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if value.is_integer():
        return str(int(value))
    return repr(value)


def render(families: Iterable[MetricFamily]) -> str:
    """Render families in the Prometheus text format, version 0.0.4.

    A family with no samples is skipped, so its HELP/TYPE lines never appear
    without a value.
    """
    lines: list[str] = []
    for family in families:
        if not family.samples:
            continue
        lines.append(f"# HELP {family.name} {_escape_help(family.help)}")
        lines.append(f"# TYPE {family.name} {family.type}")
        for labels, value in family.samples:
            if labels:
                rendered = ",".join(
                    f'{key}="{_escape_label_value(str(val))}"'
                    for key, val in labels.items()
                )
                lines.append(f"{family.name}{{{rendered}}} {_format_value(value)}")
            else:
                lines.append(f"{family.name} {_format_value(value)}")
    return "\n".join(lines) + "\n" if lines else ""


def _as_number(value: Any) -> float | None:
    """Return ``value`` as a number, or None when it is not one."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    return None


def _document_families(workspace: str, counts: Mapping[str, Any]) -> MetricFamily:
    family = MetricFamily(
        "lightrag_documents",
        "gauge",
        "Documents in the doc-status storage, by processing status.",
    )
    # Some backends return only non-zero statuses (GROUP BY). Seed every
    # status with 0 so the set of series is the same on every backend.
    merged: dict[str, float] = {status.value: 0 for status in DocStatus}
    for status, count in counts.items():
        # ``all`` is the sum the backends add for the WebUI; PromQL sums
        # the per-status series itself, and keeping it would double-count.
        if status == "all":
            continue
        number = _as_number(count)
        if number is not None:
            merged[str(status).lower()] = number
    for status, number in sorted(merged.items()):
        family.add(number, workspace=workspace, status=status)
    return family


def _pipeline_families(
    workspace: str, snapshot: Mapping[str, Any]
) -> list[MetricFamily]:
    flags = (
        ("busy", "lightrag_pipeline_busy", "1 while the pipeline is processing."),
        (
            "scanning",
            "lightrag_pipeline_scanning",
            "1 while an input-directory scan is running.",
        ),
        (
            "destructive_busy",
            "lightrag_pipeline_destructive_busy",
            "1 while a clear or delete operation holds the pipeline.",
        ),
    )
    families = []
    for key, name, help_text in flags:
        family = MetricFamily(name, "gauge", help_text)
        family.add(1 if snapshot.get(key) else 0, workspace=workspace)
        families.append(family)
    pending = MetricFamily(
        "lightrag_pipeline_pending_enqueues",
        "gauge",
        "Enqueue requests accepted and not yet written to doc status.",
    )
    pending.add(int(snapshot.get("pending_enqueues", 0) or 0), workspace=workspace)
    families.append(pending)
    return families


def _worker_snapshots(stats: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Return ``(worker pid, snapshot)`` pairs for the queue counters.

    Aggregated stats carry every live worker's snapshot in ``per_worker``.
    Without it (single process, or the local fallback after a failed
    aggregation) the stats are this process's own.
    """
    per_worker = stats.get("per_worker")
    if isinstance(per_worker, Mapping) and per_worker:
        return [
            (str(pid), snapshot)
            for pid, snapshot in sorted(per_worker.items())
            if isinstance(snapshot, Mapping)
        ]
    return [(str(os.getpid()), stats)]


def _queue_families(queues: Mapping[str, Mapping[str, Any]]) -> list[MetricFamily]:
    gauges = [
        (key, MetricFamily(name, "gauge", help_text))
        for key, name, help_text in _QUEUE_GAUGES
    ]
    counters = [
        (key, MetricFamily(name, "counter", help_text))
        for key, name, help_text in _QUEUE_COUNTERS
    ]
    for queue, stats in queues.items():
        if not isinstance(stats, Mapping) or not stats.get("available", False):
            continue
        for key, family in gauges:
            # Stats that were never aggregated come from this process alone.
            value = stats.get(key, 1) if key == "reporting_workers" else stats.get(key)
            number = _as_number(value)
            if number is not None:
                family.add(number, queue=queue)
        for worker, snapshot in _worker_snapshots(stats):
            for key, family in counters:
                number = _as_number(snapshot.get(key))
                if number is not None:
                    family.add(number, queue=queue, worker=worker)
    return [family for _, family in gauges + counters]


def _webhook_families(stats: Iterable[Mapping[str, Any]]) -> list[MetricFamily]:
    """One counter family with ``url`` and ``outcome`` labels for webhooks.

    ``url`` is the redacted endpoint (no credentials, no query string), so a
    token in the URL never becomes a label value.
    """
    family = MetricFamily(
        "lightrag_webhook_events_total",
        "counter",
        "Webhook delivery attempts by endpoint and outcome "
        "(delivered, failed, dropped).",
    )
    for stat in stats:
        url = str(stat.get("url", ""))
        for outcome in ("delivered", "failed", "dropped"):
            number = _as_number(stat.get(outcome))
            if number is not None:
                family.add(number, url=url, outcome=outcome)
    return [family]


async def collect_server_metrics(
    *,
    rag: Any,
    workspace: str,
    read_pipeline_status: Callable[[], Awaitable[Mapping[str, Any]]],
    core_version: str,
    api_version: str,
    webhook_stats: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
) -> list[MetricFamily]:
    """Collect every metric family for one scrape.

    ``read_pipeline_status`` returns a plain snapshot of the workspace's
    ``pipeline_status`` dict (one copy, not a live proxy). ``webhook_stats``
    returns one mapping per configured webhook URL with ``url``, ``delivered``,
    ``failed`` and ``dropped``; it is omitted when webhooks are off.
    """
    info = MetricFamily(
        "lightrag_info", "gauge", "LightRAG Server build information (always 1)."
    )
    info.add(1, core_version=core_version, api_version=api_version)
    families: list[MetricFamily] = [info]
    scrape_error = MetricFamily(
        "lightrag_scrape_error",
        "gauge",
        "1 when a metrics source failed during this scrape.",
    )

    try:
        counts = await asyncio.wait_for(
            rag.doc_status.get_all_status_counts(), _DOCUMENT_COUNT_TIMEOUT
        )
        families.append(_document_families(workspace, counts or {}))
        scrape_error.add(0, source="documents")
    except TimeoutError:
        logger.warning(
            "/metrics: document status counts unavailable: no answer within "
            f"{_DOCUMENT_COUNT_TIMEOUT:g}s"
        )
        scrape_error.add(1, source="documents")
    except Exception as exc:
        logger.warning(f"/metrics: document status counts unavailable: {exc}")
        scrape_error.add(1, source="documents")

    try:
        families.extend(_pipeline_families(workspace, await read_pipeline_status()))
        scrape_error.add(0, source="pipeline")
    except Exception as exc:
        logger.warning(f"/metrics: pipeline status unavailable: {exc}")
        scrape_error.add(1, source="pipeline")

    try:
        queues: dict[str, Mapping[str, Any]] = {}
        for role, stats in (await rag.get_llm_queue_status()).items():
            queues[f"llm_{role}"] = stats
        queues["embedding"] = await rag.get_embedding_queue_status()
        queues["rerank"] = await rag.get_rerank_queue_status()
        families.extend(_queue_families(queues))
        scrape_error.add(0, source="queues")
    except Exception as exc:
        logger.warning(f"/metrics: queue status unavailable: {exc}")
        scrape_error.add(1, source="queues")

    if webhook_stats is not None:
        try:
            families.extend(_webhook_families(webhook_stats()))
            scrape_error.add(0, source="webhooks")
        except Exception as exc:
            logger.warning(f"/metrics: webhook stats unavailable: {exc}")
            scrape_error.add(1, source="webhooks")

    families.append(scrape_error)
    return families
