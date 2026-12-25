"""Tests for the opt-in Prometheus ``GET /metrics`` route (issue #5250).

The renderer and the collector are tested directly with a stub ``rag``; one
route test drives ``create_app`` to pin the ENABLE_METRICS switch and that the
route uses the same auth as every other API route.
"""

import asyncio
import os
import sys
from unittest.mock import AsyncMock

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from lightrag.api import metrics

pytestmark = pytest.mark.offline


# --------------------------------------------------------------------------- #
# Text format
# --------------------------------------------------------------------------- #
def test_render_escapes_and_formats_values():
    family = metrics.MetricFamily("demo_value", "gauge", "help with \\ and\nnewline")
    family.add(3, label='quote " back \\ nl \n end')
    family.add(2.5, label="b")
    family.add(4.0, label="c")
    family.add(float("nan"), label="d")
    family.add(float("inf"), label="e")
    family.add(True, label="f")
    empty = metrics.MetricFamily("demo_empty", "counter", "never rendered")

    text = metrics.render([family, empty])

    assert text.splitlines() == [
        "# HELP demo_value help with \\\\ and\\nnewline",
        "# TYPE demo_value gauge",
        'demo_value{label="quote \\" back \\\\ nl \\n end"} 3',
        'demo_value{label="b"} 2.5',
        'demo_value{label="c"} 4',
        'demo_value{label="d"} NaN',
        'demo_value{label="e"} +Inf',
        'demo_value{label="f"} 1',
    ]
    assert text.endswith("\n")
    assert metrics.render([empty]) == ""


# --------------------------------------------------------------------------- #
# Collector
# --------------------------------------------------------------------------- #
class _StubDocStatus:
    def __init__(self, fail=False):
        self.fail = fail

    async def get_all_status_counts(self):
        if self.fail == "hang":
            # A backend retrying through an outage: never answers in time.
            await asyncio.Event().wait()
        if self.fail:
            raise RuntimeError("doc status down")
        # Like the PG and Mongo backends: only non-zero statuses (GROUP BY).
        return {"processed": 7, "failed": 2, "all": 9}


class _StubRag:
    def __init__(self, fail_docs=False, fail_queues=False, extract_extra=None):
        self.doc_status = _StubDocStatus(fail_docs)
        self.fail_queues = fail_queues
        self.extract_extra = extract_extra or {}

    async def get_llm_queue_status(self, include_base=True):
        if self.fail_queues:
            raise RuntimeError("queue stats down")
        return {
            "extract": {
                **self.extract_extra,
                "available": True,
                "queue_name": "extract LLM func",
                "queued": 5,
                "running": 3,
                "in_flight": 8,
                "max_async": 4,
                "worker_count": 6,
                "initialized": True,
                "submitted_total": 120,
                "completed_total": 110,
                "failed_total": 2,
                "cancelled_total": 1,
                "rejected_total": 0,
            },
            "vlm": {"available": False},
        }

    async def get_embedding_queue_status(self):
        return {"available": True, "queued": 1, "submitted_total": 40}

    async def get_rerank_queue_status(self):
        return {"available": False}


async def _collect(rag, pipeline_status=None, fail_pipeline=False):
    async def read_pipeline_status():
        if fail_pipeline:
            raise RuntimeError("pipeline status down")
        return pipeline_status or {}

    families = await metrics.collect_server_metrics(
        rag=rag,
        workspace="ws1",
        read_pipeline_status=read_pipeline_status,
        core_version="1.2.3",
        api_version="0456",
    )
    return metrics.render(families).splitlines()


_LOCAL_PID = str(os.getpid())


def _counters(worker, submitted, completed, failed, cancelled, rejected):
    return {
        f'lightrag_queue_{name}_total{{queue="llm_extract",worker="{worker}"}} {value}'
        for name, value in (
            ("submitted", submitted),
            ("completed", completed),
            ("failed", failed),
            ("cancelled", cancelled),
            ("rejected", rejected),
        )
    }


def _snapshot(pid, submitted, completed, failed, cancelled, rejected):
    return {
        "pid": pid,
        "submitted_total": submitted,
        "completed_total": completed,
        "failed_total": failed,
        "cancelled_total": cancelled,
        "rejected_total": rejected,
    }


@pytest.mark.parametrize(
    ("extract_extra", "reporting", "counter_lines", "flags"),
    [
        # One process, or the local fallback: the counters are this process's.
        # ``flags`` is (busy, scanning, destructive_busy); each flag is 1 in
        # one case and the three differ pairwise across the two cases.
        pytest.param(
            {},
            1,
            _counters(_LOCAL_PID, 120, 110, 2, 1, 0),
            (1, 0, 1),
            id="local-snapshot",
        ),
        # Gunicorn: each worker's counters are their own monotonic series, so
        # a worker that exits does not make a summed counter go down.
        pytest.param(
            {
                "reporting_workers": 2,
                "per_worker": {
                    "4101": _snapshot(4101, 70, 66, 1, 0, 5),
                    "4102": _snapshot(4102, 50, 44, 1, 1, 3),
                },
            },
            2,
            _counters("4101", 70, 66, 1, 0, 5) | _counters("4102", 50, 44, 1, 1, 3),
            (0, 1, 1),
            id="per-worker",
        ),
    ],
)
async def test_collect_exports_every_source(
    extract_extra, reporting, counter_lines, flags
):
    busy, scanning, destructive_busy = flags
    lines = await _collect(
        _StubRag(extract_extra=extract_extra),
        pipeline_status={
            "busy": bool(busy),
            "scanning": bool(scanning),
            "destructive_busy": bool(destructive_busy),
            "pending_enqueues": 6,
        },
    )

    expected = counter_lines | {
        'lightrag_info{core_version="1.2.3",api_version="0456"} 1',
        'lightrag_documents{workspace="ws1",status="failed"} 2',
        'lightrag_documents{workspace="ws1",status="pending"} 0',
        'lightrag_documents{workspace="ws1",status="parsing"} 0',
        'lightrag_documents{workspace="ws1",status="processed"} 7',
        f'lightrag_pipeline_busy{{workspace="ws1"}} {busy}',
        f'lightrag_pipeline_scanning{{workspace="ws1"}} {scanning}',
        f'lightrag_pipeline_destructive_busy{{workspace="ws1"}} {destructive_busy}',
        'lightrag_pipeline_pending_enqueues{workspace="ws1"} 6',
        'lightrag_queue_queued{queue="llm_extract"} 5',
        'lightrag_queue_running{queue="llm_extract"} 3',
        'lightrag_queue_in_flight{queue="llm_extract"} 8',
        'lightrag_queue_max_async{queue="llm_extract"} 4',
        'lightrag_queue_workers{queue="llm_extract"} 6',
        f'lightrag_queue_reporting_workers{{queue="llm_extract"}} {reporting}',
        'lightrag_queue_queued{queue="embedding"} 1',
        f'lightrag_queue_submitted_total{{queue="embedding",worker="{_LOCAL_PID}"}} 40',
        "# TYPE lightrag_queue_submitted_total counter",
        "# TYPE lightrag_queue_queued gauge",
        'lightrag_scrape_error{source="documents"} 0',
        'lightrag_scrape_error{source="pipeline"} 0',
        'lightrag_scrape_error{source="queues"} 0',
    }
    assert expected - set(lines) == set()
    # The backends' "all" total would double-count under sum(); unavailable
    # queues and non-numeric stats produce no series.
    assert not any('status="all"' in line for line in lines)
    assert not any("llm_vlm" in line or "rerank" in line for line in lines)
    assert not any("initialized" in line or "queue_name" in line for line in lines)
    # Counters are never exported without the worker label (no summed series).
    assert not any(
        line.startswith("lightrag_queue_")
        and "_total{" in line
        and "worker=" not in line
        for line in lines
    )
    extract_counters = {
        line for line in lines if "_total{" in line and "llm_extract" in line
    }
    assert extract_counters == counter_lines


@pytest.mark.parametrize(
    ("source", "kwargs", "missing_prefix", "kept_prefix"),
    [
        ("documents", {"fail_docs": True}, "lightrag_documents", "lightrag_queue_"),
        pytest.param(
            "documents",
            {"fail_docs": "hang"},
            "lightrag_documents",
            "lightrag_queue_",
            id="documents-timeout",
        ),
        (
            "pipeline",
            {"fail_pipeline": True},
            "lightrag_pipeline_",
            "lightrag_documents",
        ),
        ("queues", {"fail_queues": True}, "lightrag_queue_", "lightrag_pipeline_"),
    ],
)
async def test_collect_isolates_a_failing_source(
    source, kwargs, missing_prefix, kept_prefix, monkeypatch
):
    monkeypatch.setattr(metrics, "_DOCUMENT_COUNT_TIMEOUT", 0.05)
    fail_pipeline = kwargs.pop("fail_pipeline", False)
    lines = await _collect(
        _StubRag(**kwargs), pipeline_status={"busy": False}, fail_pipeline=fail_pipeline
    )

    assert f'lightrag_scrape_error{{source="{source}"}} 1' in lines
    others = {"documents", "pipeline", "queues"} - {source}
    for other in others:
        assert f'lightrag_scrape_error{{source="{other}"}} 0' in lines
    assert not any(line.startswith(missing_prefix) for line in lines)
    assert any(line.startswith(kept_prefix) for line in lines)


# --------------------------------------------------------------------------- #
# Route: ENABLE_METRICS switch and auth
# --------------------------------------------------------------------------- #
_ENV_VARS_TO_ISOLATE = (
    "LLM_BINDING",
    "EMBEDDING_BINDING",
    "AUTH_ACCOUNTS",
    "TOKEN_SECRET",
    "LIGHTRAG_API_KEY",
    "WHITELIST_PATHS",
    "LIGHTRAG_API_PREFIX",
    "ENABLE_METRICS",
)


@pytest.fixture
def _isolated_env(monkeypatch):
    import lightrag.api.config as config

    for var in _ENV_VARS_TO_ISOLATE:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AUTH_ACCOUNTS", "")
    monkeypatch.setenv("LIGHTRAG_API_KEY", "")
    monkeypatch.setenv("TOKEN_SECRET", "")
    monkeypatch.setenv("LLM_BINDING", "ollama")
    monkeypatch.setenv("EMBEDDING_BINDING", "ollama")
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3:latest")
    config._global_args = None
    config._initialized = False
    yield
    config._global_args = None
    config._initialized = False


class _FakeLightRAG(_StubRag):
    def __init__(self, *_args, **_kwargs):
        super().__init__()

    def register_role_llm_builder(self, _builder):
        return None

    def set_role_llm_metadata(self, _role, **_metadata):
        return None

    def get_llm_role_config(self):
        return {}


class _FakeOllamaAPI:
    def __init__(self, *_args, **_kwargs):
        self.router = APIRouter()


def _build_client(monkeypatch, *, enable_metrics, api_key=None):
    if enable_metrics is not None:
        monkeypatch.setenv("ENABLE_METRICS", enable_metrics)

    from lightrag.api.config import initialize_config, parse_args

    original_argv = sys.argv.copy()
    try:
        sys.argv = ["lightrag-server"]
        args = parse_args()
    finally:
        sys.argv = original_argv
    if api_key is not None:
        args.key = api_key
    initialize_config(args, force=True)

    import lightrag.api.lightrag_server as lightrag_server

    monkeypatch.setattr(lightrag_server, "LightRAG", _FakeLightRAG)
    monkeypatch.setattr(lightrag_server, "check_frontend_build", lambda: (True, False))
    for factory in (
        "create_document_routes",
        "create_query_routes",
        "create_graph_routes",
    ):
        monkeypatch.setattr(lightrag_server, factory, lambda *_a, **_k: APIRouter())
    monkeypatch.setattr(lightrag_server, "OllamaAPI", _FakeOllamaAPI)
    monkeypatch.setattr(
        lightrag_server,
        "get_namespace_data",
        AsyncMock(return_value={"busy": True, "pending_enqueues": 3}),
    )
    monkeypatch.setattr(lightrag_server, "get_default_workspace", lambda: "default")
    return TestClient(lightrag_server.create_app(args))


@pytest.mark.parametrize(
    ("enable_metrics", "api_key", "headers", "expected_status"),
    [
        pytest.param(None, None, {}, 404, id="off-by-default"),
        pytest.param("true", None, {}, 200, id="on-no-auth"),
        pytest.param("true", "secret-key", {}, 403, id="on-api-key-missing"),
        pytest.param(
            "true", "secret-key", {"X-API-Key": "secret-key"}, 200, id="on-api-key-ok"
        ),
    ],
)
def test_metrics_route_switch_and_auth(
    _isolated_env, monkeypatch, enable_metrics, api_key, headers, expected_status
):
    client = _build_client(monkeypatch, enable_metrics=enable_metrics, api_key=api_key)

    resp = client.get("/metrics", headers=headers)

    assert resp.status_code == expected_status
    if expected_status == 200:
        assert resp.headers["content-type"] == metrics.CONTENT_TYPE
        lines = resp.text.splitlines()
        assert 'lightrag_pipeline_busy{workspace="default"} 1' in lines
        assert 'lightrag_pipeline_pending_enqueues{workspace="default"} 3' in lines
        assert 'lightrag_documents{workspace="default",status="processed"} 7' in lines
        assert 'lightrag_queue_queued{queue="llm_extract"} 5' in lines


async def test_collect_exports_webhook_counters_per_url():
    async def read_pipeline_status():
        return {}

    families = await metrics.collect_server_metrics(
        rag=_StubRag(),
        workspace="ws1",
        read_pipeline_status=read_pipeline_status,
        core_version="1.2.3",
        api_version="0456",
        webhook_stats=lambda: [
            {
                "url": "https://hooks.example.com/in",
                "delivered": 5,
                "failed": 2,
                "dropped": 1,
            }
        ],
    )
    lines = metrics.render(families).splitlines()

    assert (
        'lightrag_webhook_events_total{url="https://hooks.example.com/in",'
        'outcome="delivered"} 5' in lines
    )
    assert (
        'lightrag_webhook_events_total{url="https://hooks.example.com/in",'
        'outcome="failed"} 2' in lines
    )
    assert (
        'lightrag_webhook_events_total{url="https://hooks.example.com/in",'
        'outcome="dropped"} 1' in lines
    )
    assert 'lightrag_scrape_error{source="webhooks"} 0' in lines


async def test_collect_isolates_a_failing_webhook_source():
    async def read_pipeline_status():
        return {}

    def boom():
        raise RuntimeError("webhook stats down")

    families = await metrics.collect_server_metrics(
        rag=_StubRag(),
        workspace="ws1",
        read_pipeline_status=read_pipeline_status,
        core_version="1.2.3",
        api_version="0456",
        webhook_stats=boom,
    )
    lines = metrics.render(families).splitlines()

    assert 'lightrag_scrape_error{source="webhooks"} 1' in lines
    assert not any(line.startswith("lightrag_webhook_events_total") for line in lines)
    # The other sources still reported.
    assert 'lightrag_scrape_error{source="documents"} 0' in lines
