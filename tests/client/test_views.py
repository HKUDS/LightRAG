"""Offline tests for ``lightrag_cli.views`` (compact status views)."""

from __future__ import annotations

import pytest

from lightrag_cli import views

pytestmark = pytest.mark.offline

_PIPELINE_RAW = {
    "busy": True,
    "job_name": "Indexing 3 documents",
    "job_start": "2026-12-06T12:00:00+00:00",
    "docs": 3,
    "batchs": 4,
    "cur_batch": 2,
    "latest_message": "extracting chunk 7/9",
    "history_messages": ["m1", "m2", "m3", "m4"],
    "update_status": {"entities": [True]},
    "scanning": False,
    "scanning_exclusive": False,
    "destructive_busy": True,
    "pending_enqueues": 2,
    "cancellation_requested": False,
    "recovery_required": True,
    "recovery_kind": "delete",
    "recovery_message": "worker died mid delete",
}


def test_pipeline_view_keeps_gates_and_fence_and_trims_history():
    view = views.pipeline_view(_PIPELINE_RAW, history=2)
    assert view == {
        "busy": True,
        "job_name": "Indexing 3 documents",
        "job_start": "2026-12-06T12:00:00+00:00",
        "progress": {"cur_batch": 2, "batchs": 4, "docs": 3},
        "latest_message": "extracting chunk 7/9",
        "scanning": False,
        "scanning_exclusive": False,
        "destructive_busy": True,
        "pending_enqueues": 2,
        "cancellation_requested": False,
        "recovery": {
            "required": True,
            "kind": "delete",
            "message": "worker died mid delete",
        },
        "history_messages": ["m3", "m4"],
    }
    # Without --history the (possibly 1000-line) history stays out.
    assert "history_messages" not in views.pipeline_view(_PIPELINE_RAW)


@pytest.mark.parametrize(
    "overrides,idle",
    [
        ({}, True),
        ({"busy": True}, False),
        ({"scanning": True}, False),
        ({"destructive_busy": True}, False),
        ({"pending_enqueues": 1}, False),
        # Fields an idle pipeline does not gate on.
        ({"scanning_exclusive": True, "cancellation_requested": True}, True),
    ],
)
def test_pipeline_is_idle(overrides, idle):
    raw = {"busy": False, "scanning": False, "destructive_busy": False}
    raw.update(overrides)
    assert views.pipeline_is_idle(raw) is idle


def test_status_view_summarizes_authenticated_and_liveness_only_health():
    health = {
        "status": "healthy",
        "core_version": "1.5.9",
        "api_version": "0357",
        "auth_mode": "enabled",
        "pipeline_busy": True,
        "configuration": {
            "workspace": "team-a",
            "llm_binding": "openai",
            "llm_model": "gpt-4o-mini",
            "embedding_binding": "ollama",
            "embedding_model": "bge-m3",
            "enable_rerank": True,
            "rerank_binding": "cohere",
            "rerank_model": "rerank-v3",
            "kv_storage": "PGKVStorage",
            "doc_status_storage": "PGDocStatusStorage",
            "graph_storage": "Neo4JStorage",
            "vector_storage": "MilvusVectorDBStorage",
            "max_async": 4,
        },
    }
    counts = {"status_counts": {"processed": 9, "failed": 1}}
    view = views.status_view(health, counts, _PIPELINE_RAW, client_version="9.9.9")
    assert view["server"] == {
        "status": "healthy",
        "core_version": "1.5.9",
        "api_version": "0357",
        "client_version": "9.9.9",
        "auth_mode": "enabled",
        "authenticated": True,
        "workspace": "team-a",
    }
    assert view["models"] == {
        "llm": "openai/gpt-4o-mini",
        "embedding": "ollama/bge-m3",
        "rerank": "cohere/rerank-v3",
    }
    assert view["storage"] == {
        "kv": "PGKVStorage",
        "doc_status": "PGDocStatusStorage",
        "graph": "Neo4JStorage",
        "vector": "MilvusVectorDBStorage",
    }
    assert view["documents"] == {"processed": 9, "failed": 1}
    assert view["pipeline"] == views.pipeline_view(_PIPELINE_RAW)

    # /health answers an unauthenticated caller with liveness only: the view
    # says so instead of raising on the missing configuration.
    liveness = {k: v for k, v in health.items() if k != "configuration"}
    bare = views.status_view(liveness, {}, {}, client_version="9.9.9")
    assert bare["server"]["authenticated"] is False
    assert bare["server"]["core_version"] == "1.5.9"
    assert bare["models"] == {"llm": None, "embedding": None, "rerank": None}
    assert bare["documents"] == {}


def _doc(doc_id, status, error=None):
    return {
        "id": doc_id,
        "status": status,
        "file_path": f"{doc_id}.pdf",
        "error_msg": error,
        "updated_at": f"2026-12-0{len(doc_id)}",
        "content_summary": "long text not shown in the view",
    }


@pytest.mark.parametrize(
    "summary,finished,failed",
    [
        # Right after an upload the track can still be empty: not finished.
        ({}, False, False),
        ({"processed": 2, "processing": 1}, False, False),
        ({"processed": 2, "pending": 1}, False, False),
        ({"processed": 3}, True, False),
        ({"processed": 2, "failed": 1}, True, True),
    ],
)
def test_track_finished_and_failures(summary, finished, failed):
    raw = {"track_id": "t", "status_summary": summary}
    assert views.track_is_finished(raw) is finished
    assert views.track_has_failures(raw) is failed


def test_track_and_failed_views_list_only_failures_without_content():
    raw = {
        "track_id": "upload_1",
        "total_count": 3,
        "status_summary": {"processed": 2, "failed": 1},
        "documents": [
            _doc("doc-a", "processed"),
            _doc("doc-bb", "failed", "parser crashed"),
            _doc("doc-ccc", "processed"),
        ],
    }
    assert views.track_view(raw) == {
        "track_id": "upload_1",
        "total": 3,
        "status_summary": {"processed": 2, "failed": 1},
        "finished": True,
        "failed": [
            {
                "id": "doc-bb",
                "file_path": "doc-bb.pdf",
                "error_msg": "parser crashed",
                "updated_at": "2026-12-06",
            }
        ],
    }

    page = {
        "documents": [_doc("doc-x", "failed", "timeout"), _doc("doc-yy", "failed")],
        "pagination": {"total_count": 41, "page": 1, "page_size": 2},
    }
    assert views.failed_view(page) == {
        "total": 41,
        "shown": 2,
        "documents": [
            {
                "id": "doc-x",
                "file_path": "doc-x.pdf",
                "error_msg": "timeout",
                "updated_at": "2026-12-05",
            },
            {
                "id": "doc-yy",
                "file_path": "doc-yy.pdf",
                "error_msg": None,
                "updated_at": "2026-12-06",
            },
        ],
    }
