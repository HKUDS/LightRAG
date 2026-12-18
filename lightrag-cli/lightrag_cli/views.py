"""Compact views of ``lightrag-server`` status responses.

Pure functions over the server's JSON: no I/O, no defaults the server does not
send. A field the server omits (an older server, or ``/health`` answering an
unauthenticated caller with liveness signals only) comes out as ``None``
rather than raising, so a view never hides the rest of the answer.
"""

from __future__ import annotations

from typing import Any, Mapping

# Document statuses that are still moving. A track whose documents are all
# outside this set is finished (``processed`` / ``failed``, or ``deleting``,
# which no ingestion wait can outlast).
ACTIVE_DOC_STATUSES: tuple[str, ...] = ("pending", "parsing", "analyzing", "processing")

# Pipeline fields that refuse or delay an enqueue, besides ``busy``.
_PIPELINE_GATE_FIELDS: tuple[str, ...] = (
    "scanning",
    "scanning_exclusive",
    "destructive_busy",
    "pending_enqueues",
    "cancellation_requested",
)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def pipeline_view(raw: Mapping[str, Any], *, history: int | None = None) -> dict:
    """Compact ``/documents/pipeline_status``; ``history`` keeps the last N messages."""
    view: dict[str, Any] = {
        "busy": raw.get("busy"),
        "job_name": raw.get("job_name"),
        "job_start": raw.get("job_start"),
        "progress": {
            "cur_batch": raw.get("cur_batch"),
            "batchs": raw.get("batchs"),
            "docs": raw.get("docs"),
        },
        "latest_message": raw.get("latest_message"),
    }
    for key in _PIPELINE_GATE_FIELDS:
        view[key] = raw.get(key)
    view["recovery"] = {
        "required": raw.get("recovery_required"),
        "kind": raw.get("recovery_kind"),
        "message": raw.get("recovery_message"),
    }
    if history:
        messages = raw.get("history_messages") or []
        view["history_messages"] = list(messages)[-history:]
    return view


def pipeline_is_idle(raw: Mapping[str, Any]) -> bool:
    """True when nothing runs and nothing waits to be enqueued."""
    return not (
        raw.get("busy")
        or raw.get("scanning")
        or raw.get("destructive_busy")
        or (raw.get("pending_enqueues") or 0) > 0
    )


def pipeline_is_fenced(raw: Mapping[str, Any]) -> bool:
    return bool(raw.get("recovery_required"))


def status_view(
    health: Mapping[str, Any],
    status_counts: Mapping[str, Any],
    pipeline: Mapping[str, Any],
    *,
    client_version: str,
) -> dict:
    """Compact server summary from ``/health``, status counts and the pipeline."""
    config = _mapping(health.get("configuration"))
    return {
        "server": {
            "status": health.get("status"),
            "core_version": health.get("core_version"),
            "api_version": health.get("api_version"),
            "client_version": client_version,
            "auth_mode": health.get("auth_mode"),
            # /health returns its configuration to authenticated callers only.
            "authenticated": "configuration" in health,
            "workspace": config.get("workspace"),
        },
        "models": {
            "llm": _binding_model(config, "llm"),
            "embedding": _binding_model(config, "embedding"),
            "rerank": (
                _binding_model(config, "rerank")
                if config.get("enable_rerank")
                else None
            ),
        },
        "storage": {
            "kv": config.get("kv_storage"),
            "doc_status": config.get("doc_status_storage"),
            "graph": config.get("graph_storage"),
            "vector": config.get("vector_storage"),
        },
        "documents": dict(_mapping(status_counts.get("status_counts", status_counts))),
        "pipeline": pipeline_view(pipeline),
    }


def _binding_model(config: Mapping[str, Any], prefix: str) -> str | None:
    binding = config.get(f"{prefix}_binding")
    model = config.get(f"{prefix}_model")
    if binding is None and model is None:
        return None
    return f"{binding}/{model}" if binding else str(model)


def _failed_row(doc: Mapping[str, Any]) -> dict:
    return {
        "id": doc.get("id"),
        "file_path": doc.get("file_path"),
        "error_msg": doc.get("error_msg"),
        "updated_at": doc.get("updated_at"),
    }


def track_view(raw: Mapping[str, Any]) -> dict:
    """Compact ``/documents/track_status/{track_id}``."""
    documents = [d for d in raw.get("documents") or [] if isinstance(d, Mapping)]
    return {
        "track_id": raw.get("track_id"),
        "total": raw.get("total_count", len(documents)),
        "status_summary": dict(_mapping(raw.get("status_summary"))),
        "finished": track_is_finished(raw),
        "failed": [_failed_row(d) for d in documents if d.get("status") == "failed"],
    }


def track_is_finished(raw: Mapping[str, Any]) -> bool:
    """True once the track has documents and none of them is still moving.

    A track with no documents is not finished: an upload is enqueued in the
    background, so right after it returns its track can still be empty.
    """
    summary = _mapping(raw.get("status_summary"))
    if not any((count or 0) > 0 for count in summary.values()):
        return False
    return not any((summary.get(s) or 0) > 0 for s in ACTIVE_DOC_STATUSES)


def track_has_failures(raw: Mapping[str, Any]) -> bool:
    return (_mapping(raw.get("status_summary")).get("failed") or 0) > 0


def failed_view(raw: Mapping[str, Any]) -> dict:
    """Compact ``/documents/paginated`` filtered to ``failed``."""
    documents = [d for d in raw.get("documents") or [] if isinstance(d, Mapping)]
    pagination = _mapping(raw.get("pagination"))
    return {
        "total": pagination.get("total_count", len(documents)),
        "shown": len(documents),
        "documents": [_failed_row(d) for d in documents],
    }
