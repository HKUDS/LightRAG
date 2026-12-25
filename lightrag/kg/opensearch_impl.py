"""
OpenSearch Storage Implementation for LightRAG

This module provides OpenSearch-based storage backends for LightRAG,
including KV storage, document status storage, graph storage, and vector storage.

Requirements:
    - opensearch-py >= 3.0.0
    - OpenSearch 3.x or higher with k-NN plugin enabled
"""

import hashlib
import json
import math
import os
import re
import sys
import time
import asyncio
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, ClassVar, Collection, Sequence, Union, final
import numpy as np
import configparser

from ..base import (
    CURSOR_END,
    CURSOR_START,
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    CursorAfter,
    CursorPosition,
    DocProcessingStatus,
    DocSchedulingRecord,
    DocStatus,
    DocStatusPage,
    DocStatusStorage,
    SourceAbsent,
    SourceConflict,
    SourceConflictPage,
    SourceConflictRepairResult,
    SourceConflictSummary,
    SourceResolution,
    SourceUnique,
)
from ..exceptions import (
    QueryDocFilterError,
    ReferencesIntactFlushError,
    SourceConflictRepairCASError,
    StorageCapabilityError,
    StorageControlPlaneError,
    StorageNotInitializedError,
    StorageRecordNotFoundError,
)
from ..utils import (
    logger,
    parse_bool_setting,
    compute_mdhash_id,
    _cooperative_yield,
    get_env_value,
    merge_source_ids,
    cache_key_has_type,
    validate_workspace,
    validate_workspace_override,
)
from ..namespace import CONFIG_CONTAINER_TAG, NameSpace
from ..utils_graph import relation_evidence_count
from ..types import KnowledgeGraph, KnowledgeGraphNode, KnowledgeGraphEdge
from ..constants import (
    CUSTOM_CHUNK_PATCH_METADATA_KEY,
    GRAPH_FIELD_SEP,
    DEFAULT_QUERY_PRIORITY,
)
from ..kg.shared_storage import get_data_init_lock, get_namespace_lock
from ..kg.vector_space import (
    assert_vector_space_matches,
    declared_model_name,
    read_vector_space_marker,
    vector_space_marker,
)

import pipmaster as pm

if not pm.is_installed("opensearch-py"):
    pm.install("opensearch-py")

from opensearchpy import AsyncOpenSearch, helpers  # type: ignore
from opensearchpy.exceptions import (  # type: ignore
    OpenSearchException,
    NotFoundError,
    RequestError,
    ConflictError,
)

config = configparser.ConfigParser()
config.read("config.ini", "utf-8")


def _get_opensearch_env(key, fallback):
    cfg_key = key.replace("OPENSEARCH_", "").lower()
    return os.environ.get(key, config.get("opensearch", cfg_key, fallback=fallback))


def _get_opensearch_bool(key, fallback):
    return parse_bool_setting(
        key,
        _get_opensearch_env(key, str(fallback).lower()),
        fallback,
        source="OpenSearch setting",
    )


def _get_index_number_of_shards() -> int:
    return int(_get_opensearch_env("OPENSEARCH_NUMBER_OF_SHARDS", "1"))


def _get_index_number_of_replicas() -> int:
    return int(_get_opensearch_env("OPENSEARCH_NUMBER_OF_REPLICAS", "0"))


def _sanitize_index_name(name: str) -> str:
    """Sanitize a string to be a valid OpenSearch index name."""
    sanitized = re.sub(r"[^a-z0-9_-]", "_", name.lower())
    if sanitized and sanitized[0] in "-_+":
        sanitized = "x" + sanitized
    return sanitized


# HTTP statuses that indicate a transient failure where retrying makes sense:
# request timeout, rate limit, and the standard 5xx server-error range.
# A missing status (None) typically means a network or parse error before the
# server responded, which is also retriable.
_RETRYABLE_BULK_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

# Cap the length of error summaries dumped to logs so a multi-MB mapping
# explanation can't flood the log file.
_BULK_ERROR_SUMMARY_MAX_LEN = 200


class OpenSearchReferencesIntactError(ReferencesIntactFlushError, OpenSearchException):
    """A commit failure on this backend that discarded nothing.

    Raised on the two failure paths this backend can prove safe, and on
    neither of the two it cannot:

    * the bulk call itself raising -- the pending buffers are untouched, so
      every operation replays on the next flush. ``async_bulk`` streams, so
      some rows may already be written; that costs a redundant re-index, not
      a reference;
    * ``indices.refresh`` raising -- the flush before it already popped every
      successful operation, so every reference it published is durable.

    NOT the permanent-4xx ``RuntimeError``, which has removed the operation
    from the buffer before raising, and not a flush that mixed permanent with
    retryable per-item failures: both lost something, so both keep the
    fail-safe default. Nor the ``_ensure_index_ready`` failure ahead of the
    buffers, whose own raise is left unclassified deliberately -- it can
    surface a permanent mapping rejection that no later flush will clear.

    It subclasses ``OpenSearchException`` as well as the typed contract so a
    caller that catches the driver's own exception -- inside this module and
    out of it -- keeps catching these.
    """


@dataclass(frozen=True)
class _FailedBulkOp:
    """Structured representation of a non-retryable per-action bulk failure."""

    op: str
    doc_id: str
    status: int | None
    error: str


@dataclass
class _PendingVectorDoc:
    """Buffered vector upsert waiting for embedding and/or bulk flush."""

    source: dict[str, Any]
    content: str
    vector: list[float] | None = None


def _summarize_bulk_error(error: Any) -> str:
    """Turn an opensearch-py per-action ``error`` payload into a short string.

    The field may be a string, dict (``{"type": ..., "reason": ...}``) or
    something else entirely. We prefer ``reason`` / ``type`` from dicts to
    keep the log readable.
    """
    if error is None:
        return ""
    if isinstance(error, str):
        summary = error
    elif isinstance(error, dict):
        reason = error.get("reason") or error.get("type")
        summary = reason if isinstance(reason, str) else repr(error)
    else:
        summary = repr(error)
    if len(summary) > _BULK_ERROR_SUMMARY_MAX_LEN:
        summary = summary[: _BULK_ERROR_SUMMARY_MAX_LEN - 3] + "..."
    return summary


def _extract_bulk_failed_ids(
    failed: list[Any] | None,
) -> tuple[set[str], list[_FailedBulkOp]]:
    """Split an opensearch-py bulk ``failed`` list into retryable / dead ops.

    ``async_bulk(raise_on_error=False)`` returns ``(success, failed)`` where
    ``failed`` is a list of per-action error dicts shaped like::

        {"index":  {"_id": "...", "status": 500, "error": {...}}}
        {"delete": {"_id": "...", "status": 404, ...}}
        {"create": {"_id": "...", "status": 409, ...}}

    Returns ``(retryable, non_retryable)``:
      * ``retryable``     — ``set[str]`` of ids that should be retried on
        the next flush (408 / 429 / 5xx, plus a missing status which
        usually means a network-level failure before the server responded).
      * ``non_retryable`` — ``list[_FailedBulkOp]`` of permanent failures
        (most 4xx, mapping errors, etc.) carrying op-name, id, status and
        a short ``error`` summary so callers can log meaningful context.
        ``404`` on a delete is treated as success-equivalent and dropped
        from both sets.

    Unrecognised or malformed entries are skipped so a stray dict shape
    never crashes the flush path.
    """
    retryable: set[str] = set()
    non_retryable: list[_FailedBulkOp] = []
    if not failed:
        return retryable, non_retryable
    for entry in failed:
        if not isinstance(entry, dict):
            continue
        for op_name, op_payload in entry.items():
            if not isinstance(op_payload, dict):
                continue
            doc_id = op_payload.get("_id")
            if not isinstance(doc_id, str):
                continue
            status = op_payload.get("status")
            # Deleting a missing doc is not a real failure -- the row is
            # already gone, so we don't carry it forward on every flush.
            if op_name == "delete" and status == 404:
                continue
            if status is None or status in _RETRYABLE_BULK_STATUSES:
                retryable.add(doc_id)
            else:
                non_retryable.append(
                    _FailedBulkOp(
                        op=op_name,
                        doc_id=doc_id,
                        status=status if isinstance(status, int) else None,
                        error=_summarize_bulk_error(op_payload.get("error")),
                    )
                )
    return retryable, non_retryable


def _raise_bulk_delete_failures(failed: list[Any], *, context: str) -> None:
    """Reject incomplete deletes while treating already-absent rows as success."""
    errors = [
        payload
        for entry in failed
        for op, payload in entry.items()
        if not 200 <= payload["status"] < 300
        and not (op == "delete" and payload["status"] == 404)
    ]
    if errors:
        sample = ", ".join(
            f"{item['_id']}/status={item['status']}/"
            f"{_summarize_bulk_error(item.get('error'))}"
            for item in errors[:5]
        )
        raise OpenSearchException(f"{context}: bulk deletion failed: {sample}")


# Flush-time bulk batching limits. opensearch-py's helpers.async_bulk already
# splits a request by payload-byte budget (primary) and record count
# (secondary) via _ActionChunker -- semantically identical to MongoDB's
# _chunk_by_budget. We only expose those two limiter dimensions as env vars and
# pass them through as `max_chunk_bytes` / `chunk_size`, mirroring the MONGO_*
# knobs (lightrag/kg/mongo_impl.py) so behaviour stays consistent across
# backends. Defaults are tuned for OpenSearch: 100 MiB sits at the typical
# `http.max_content_length` ceiling, while the record caps match Mongo's.
DEFAULT_OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES = 100 * 1024 * 1024  # 100 MiB
DEFAULT_OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH = 128
DEFAULT_OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH = 1000

# Sentinel "effectively unbounded" byte budget when payload splitting is
# disabled (env value <= 0). async_bulk needs a positive int here, so we use a
# large finite value in place of Mongo's float("inf").
_OPENSEARCH_UNBOUNDED_PAYLOAD_BYTES = 1 << 62


def _resolve_bulk_batch_limits() -> tuple[int, int, int]:
    """Resolve flush-time bulk batching limits from env, with module defaults.

    Shared by every OpenSearch write path so the byte/record caps that bound a
    single ``async_bulk`` request are consistent across all of them. A
    non-positive value disables that splitting dimension (see
    ``_run_chunked_async_bulk``). Returns
    ``(upsert_payload_bytes, upsert_records, delete_records)``.
    """
    upsert_payload_bytes = int(
        _get_opensearch_env(
            "OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES",
            str(DEFAULT_OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES),
        )
    )
    upsert_records = int(
        _get_opensearch_env(
            "OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH",
            str(DEFAULT_OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH),
        )
    )
    delete_records = int(
        _get_opensearch_env(
            "OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH",
            str(DEFAULT_OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH),
        )
    )
    if upsert_payload_bytes <= 0:
        logger.warning(
            f"OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES={upsert_payload_bytes} is non-positive, disable payload-size splitting"
        )
    if upsert_records <= 0:
        logger.warning(
            f"OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH={upsert_records} is non-positive, disable upsert record-count splitting"
        )
    if delete_records <= 0:
        logger.warning(
            f"OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH={delete_records} is non-positive, disable delete record-count splitting"
        )
    return upsert_payload_bytes, upsert_records, delete_records


async def _run_chunked_async_bulk(
    client: Any,
    actions: list[dict[str, Any]],
    *,
    max_payload_bytes: int,
    max_records_per_batch: int,
    log_prefix: str,
    what: str,
    raise_on_error: bool = False,
    **bulk_kwargs: Any,
) -> tuple[int, list[Any]]:
    """Run ``helpers.async_bulk`` with payload-size/record-count bounded chunks.

    A thin wrapper that mirrors ``mongo_impl._run_batched_bulk_write`` in shape,
    but delegates the actual splitting to opensearch-py's ``_ActionChunker``
    (byte budget primary, record count secondary, oversized single action
    emitted as its own chunk -- the same semantics as Mongo's
    ``_chunk_by_budget``). A non-positive limit disables that dimension. Extra
    keyword arguments (e.g. ``refresh``) are forwarded to ``async_bulk``.
    Returns ``async_bulk``'s ``(success, failed)`` tuple (``failed`` is empty
    when ``raise_on_error=True``).
    """
    if not actions:
        return 0, []
    chunk_size = max_records_per_batch if max_records_per_batch > 0 else len(actions)
    max_chunk_bytes = (
        max_payload_bytes
        if max_payload_bytes > 0
        else _OPENSEARCH_UNBOUNDED_PAYLOAD_BYTES
    )
    if len(actions) > chunk_size:
        # Log format aligned with mongo_impl's flush split log
        # (max_payload=/batch= field names, raw configured values). Unlike
        # Mongo we cannot report the final batch count up front: async_bulk's
        # _ActionChunker decides it at stream time by byte budget, so this
        # record-count condition only catches count-driven splits.
        logger.info(
            f"{log_prefix} {what} split for {len(actions)} records "
            f"(max_payload={max_payload_bytes} batch={max_records_per_batch})"
        )
    return await helpers.async_bulk(
        client,
        actions,
        chunk_size=chunk_size,
        max_chunk_bytes=max_chunk_bytes,
        raise_on_error=raise_on_error,
        **bulk_kwargs,
    )


# Painless script behind every KV upsert. It reproduces MongoDB's
# ``$setOnInsert`` semantics for ``create_time`` ON THE SERVER, so a
# replacement upsert never has to read the stored row back first (a
# client-side read-modify-write cost one extra HTTP round trip per
# ``upsert()`` call, and this backend is deliberately called with many small
# batches):
#   * document missing -> ``_KV_UPSERT_ACTION_UPSERT`` becomes the starting
#     ``_source``, the sentinel is therefore present, and the ``create_time``
#     carried in ``params.doc`` (the moment the write was buffered) stands;
#   * document present  -> the business value is replaced wholesale and the
#     STORED ``create_time`` is put back, or ``0`` when the row predates the
#     field. A caller-supplied value can never win.
# The sentinel decides "new", not ``ctx.op``, so the branch does not depend on
# how the server happens to label a scripted upsert.
# The restored value is also NORMALIZED to a long, mirroring
# ``normalize_kv_create_time``: a row stored by an older release can carry a
# float or a numeric string, and preserving that shape verbatim would leave
# ``create_time`` mixed-typed across rows -- enough to make the LLM-cache
# ordering in ``operate.py`` raise ``TypeError: '<' not supported between
# instances of 'str' and 'int'``. Repairing it on the row's next write is the
# same "fix the shape while you are here" rule the other backends follow.
# ``tests/kg/opensearch_impl/test_opensearch_kv_create_time_integration.py``
# pins the two normalizations to the same answers.
_KV_CREATE_TIME_SENTINEL = "__lightrag_kv_new"

# OpenSearch refuses a document ``_id`` longer than 512 bytes. A KV key that
# long -- a relation tracking key ``<src><SEP><tgt>`` of two names near the
# entity-name cap -- is stored under a hash of itself, and the key stays in
# ``__mirrored_id``, which every row carries anyway. Shorter keys keep their
# own value as ``_id``, so rows written before this mapping read back
# unchanged; a longer key could never be written before, so nothing needs
# migrating. Accepted residues: a key that itself spells the prefix plus the
# SHA-256 of a longer key would share that key's row (no key LightRAG writes
# has that shape); and after a downgrade an older release lists a hashed row
# under its ``_id`` instead of its key -- only rows that release could never
# have written itself.
_KV_MAX_ID_BYTES = 512
_KV_HASHED_ID_PREFIX = "__lightrag_sha256_key:"


def _kv_doc_id(key: str) -> str:
    """The OpenSearch ``_id`` a KV key is stored under."""
    encoded = key.encode("utf-8")
    if len(encoded) <= _KV_MAX_ID_BYTES:
        return key
    return _KV_HASHED_ID_PREFIX + hashlib.sha256(encoded).hexdigest()


def _kv_key_of_hit(hit: dict[str, Any]) -> Any:
    """The KV key of a search hit: ``__mirrored_id`` when the hit carries it."""
    source = hit.get("_source") or {}
    key = source.get("__mirrored_id")
    return key if isinstance(key, str) else hit.get("_id")


_KV_UPSERT_SCRIPT_SOURCE = (
    "def prev = ctx._source.create_time;"
    f" boolean isNew = ctx._source.{_KV_CREATE_TIME_SENTINEL} == true;"
    " ctx._source.clear();"
    " ctx._source.putAll(params.doc);"
    " if (!isNew) {"
    "   long ct = 0;"
    "   if (prev instanceof Number) { ct = ((Number) prev).longValue(); }"
    "   else if (prev instanceof String) {"
    "     try { ct = Long.parseLong(((String) prev).trim()); }"
    "     catch (Exception e) { ct = 0; }"
    "   }"
    "   ctx._source.create_time = ct;"
    " }"
)
_KV_UPSERT_ACTION_UPSERT = {_KV_CREATE_TIME_SENTINEL: True}
# Concurrent updates of the same id are resolved by the server instead of
# failing the bulk item with a 409 (which _extract_bulk_failed_ids would
# classify as permanent).
_KV_UPSERT_RETRY_ON_CONFLICT = 3


# Index _meta flag marking that an edges index has been migrated to canonical
# (sorted-pair) document ids. Guards the one-time reindex in
# PGGraphStorage-style startup so it runs at most once per index.
_EDGE_ID_CANONICAL_META_FLAG = "edge_id_canonical_v1"

# Keys recorded in every index mapping's ``_meta`` naming the LightRAG
# workspace and namespace the index belongs to, in their ORIGINAL form --
# before the lowercase + character folding applied by
# ``_sanitize_index_name``.
#
# That folding is not injective: ``TeamA`` and ``teama`` (both legal under the
# workspace charset documented in env.example, and both preserved verbatim by
# ``lightrag/api/config.py``) resolve to the same physical index, as do
# ``v1.0`` and ``v1_0`` for direct library users. Two deployments that collide
# this way share every index -- reading each other's documents, overwriting
# each other's rows, and, because ``drop()`` deletes the whole physical index
# on this backend, destroying each other's data on ``/documents/clear``.
#
# The marker turns that silent commingling into a startup failure. It is
# deliberately a detection mechanism and not a renaming scheme: renaming the
# index (e.g. by appending a hash of the workspace) would force a migration on
# every existing deployment, including the overwhelming majority that never
# collide.
_WORKSPACE_META_KEY = "lightrag_workspace"
_FINAL_NAMESPACE_META_KEY = "lightrag_final_namespace"
# Both keys identify the owner: the joined ``{workspace}_{namespace}`` is
# itself ambiguous (workspace ``foo`` + namespace ``text_chunks`` joins to the
# same string as workspace ``foo_text`` + namespace ``chunks``, and both are
# real LightRAG namespaces), so the workspace must be compared alongside it.
_WORKSPACE_IDENTITY_KEYS = (_WORKSPACE_META_KEY, _FINAL_NAMESPACE_META_KEY)


class WorkspaceIndexCollisionError(ValueError):
    """An index is already claimed by a different LightRAG workspace.

    Raised from index initialization, so a colliding deployment fails to start
    (or fails its next write, when the index is being recreated after a drop)
    instead of silently attaching to another workspace's data.
    """


def _workspace_index_meta(workspace: str, final_namespace: str) -> dict[str, str]:
    """Build the ``_meta`` payload identifying an index's owning workspace."""
    return {
        _WORKSPACE_META_KEY: workspace,
        _FINAL_NAMESPACE_META_KEY: final_namespace,
    }


def _index_meta(mapping: dict, index_name: str) -> dict:
    """The ``_meta`` block of an index mapping, or ``{}``.

    One reader because the ownership check, its confirmation re-read, the
    read-path readiness probe and the embedding-space check all want the same
    block, and an empty dict is the right answer to every way it can be missing
    -- an index absent from the response, a mapping without ``_meta``, an
    explicit ``null``.
    """
    return (mapping.get(index_name) or {}).get("mappings", {}).get("_meta") or {}


def _stored_index_identity(meta: dict) -> dict[str, str | None]:
    """Extract the owning-workspace identity recorded in an index ``_meta``."""
    return {key: meta.get(key) for key in _WORKSPACE_IDENTITY_KEYS}


def _describe_index_identity(identity: dict[str, str | None]) -> str:
    """Render an index identity for an operator-facing message."""
    return (
        f"workspace '{identity.get(_WORKSPACE_META_KEY)}' / namespace "
        f"'{identity.get(_FINAL_NAMESPACE_META_KEY)}'"
    )


def _read_vector_dimension(mapping: dict, index_name: str) -> int | None:
    """The knn_vector dimension recorded in an index mapping, or None.

    None means "could not be read" as well as "not recorded", and both are
    treated the same by every caller: the dimension check is skipped rather
    than turned into a refusal. A mapping this code cannot parse is not
    evidence of a mismatch.
    """
    try:
        return (
            mapping[index_name]["mappings"]["properties"]
            .get("vector", {})
            .get("dimension")
        )
    except (KeyError, TypeError):
        return None


# OpenSearch's default index.max_terms_count: the most ids one ``terms`` query
# accepts when the index does not set its own.
_DEFAULT_MAX_TERMS_COUNT = 65536


def _doc_filter_path(spec: Any) -> tuple[str | None, int | None]:
    """Where a ``terms`` filter on ``full_doc_id`` matches exactly, given the
    field's mapping, and that path's ``ignore_above`` (``None``: no limit).

    ``(None, None)`` when no path can filter: the field is unmapped, or
    mapped as neither ``keyword`` nor ``text`` with a ``keyword`` sub-field.
    The wrong path fails silently -- ``terms`` on a ``text`` field, or on
    ``.keyword`` of a field mapped ``keyword``, matches nothing and raises
    nothing -- so the path must come from the index's own mapping.
    """
    if not isinstance(spec, dict):
        return None, None
    if spec.get("type") == "keyword":
        path, keyword = "full_doc_id", spec
    else:
        keyword = (spec.get("fields") or {}).get("keyword")
        if not (
            spec.get("type") == "text"
            and isinstance(keyword, dict)
            and keyword.get("type") == "keyword"
        ):
            return None, None
        path = "full_doc_id.keyword"
    limit = keyword.get("ignore_above")
    try:
        return path, int(limit) if limit is not None else None
    except (TypeError, ValueError):
        return path, None


def _utf16_length(value: str) -> int:
    """Length as ``ignore_above`` counts it: Java chars (UTF-16 code units)."""
    return len(value.encode("utf-16-le")) // 2


def _workspace_collision_error(
    index_name: str,
    stored: dict[str, str | None],
    expected: dict[str, str | None],
) -> WorkspaceIndexCollisionError:
    """Build the collision error, naming both sides and the way out."""
    return WorkspaceIndexCollisionError(
        f"OpenSearch index '{index_name}' belongs to "
        f"{_describe_index_identity(stored)}, but this instance resolves to "
        f"{_describe_index_identity(expected)}. Index names are lowercased, "
        f"non-alphanumeric characters are folded to '_', and the workspace is "
        f"joined to the namespace with '_', so these two configurations map to "
        f"the same index and would share, overwrite and delete each other's "
        f"data. Rename one of the workspaces (WORKSPACE / "
        f"OPENSEARCH_WORKSPACE) so the two no longer fold together, or point "
        f"this instance at a different OpenSearch cluster. Do NOT drop the "
        f"index -- it holds the other workspace's data."
    )


async def _claim_index_for_workspace(
    client,
    index_name: str,
    workspace: str,
    final_namespace: str,
) -> None:
    """Verify (or record) that ``index_name`` belongs to this workspace.

    Three outcomes:

    * The stored marker matches -- the common path, nothing to do.
    * The stored marker names a *different* owner -- raise
      ``WorkspaceIndexCollisionError``. Never rewrite the marker: the index
      holds another deployment's data. Both identity fields are compared,
      because the joined ``{workspace}_{namespace}`` alone is ambiguous.
    * No marker at all (an index created before this check existed) -- adopt
      the index by writing the marker. ``_meta`` is replaced wholesale by
      ``put_mapping``, so the existing ``_meta`` is merged rather than
      overwritten, keeping flags such as ``_EDGE_ID_CANONICAL_META_FLAG``.

    **Adopting a legacy index is not atomic across deployments.** Creating an
    index is: only one caller wins ``indices.create``, and the loser reads the
    winner's marker. But an already-existing unmarked index offers no
    cluster-side compare-and-set, so two colliding deployments upgrading at the
    same moment can both read "no marker" and both claim it. The confirmation
    read below narrows that window -- it catches the other deployment writing
    before we re-read -- but does not close it: a write landing after our
    re-read leaves both deployments running for that session, which is exactly
    where an unmarked index already was, and the mismatch surfaces on the next
    attach. Two processes of the *same* workspace racing here write the same
    value, which is idempotent and must never be reported as a collision; the
    confirmation therefore compares the identity itself and never a
    per-process token.
    """
    expected = _workspace_index_meta(workspace, final_namespace)
    mapping = await client.indices.get_mapping(index=index_name)
    meta = _index_meta(mapping, index_name)
    stored = _stored_index_identity(meta)
    if stored == expected:
        return
    if any(value is not None for value in stored.values()):
        # A partially written marker counts as claimed: an identity we cannot
        # fully match is not ours to overwrite.
        raise _workspace_collision_error(index_name, stored, expected)

    try:
        await client.indices.put_mapping(
            index=index_name,
            body={"_meta": {**meta, **expected}},
        )
    except OpenSearchException as e:
        # Adopting a legacy index is the only part of this check that needs
        # write access to the mapping. A read-only account, a restored
        # snapshot or ``index.blocks.write`` must not turn a zero-migration
        # safeguard into a startup failure: the index simply stays unmarked
        # and unprotected, which is exactly where it was before this check
        # existed. Detecting a marker that names a *different* workspace needs
        # no write and still fails fast.
        logger.warning(
            f"[{workspace}] Could not record the workspace marker on index "
            f"'{index_name}' ({e}); it stays unmarked, so a workspace whose "
            f"name folds onto the same index cannot be detected"
        )
        return
    logger.info(
        f"[{workspace}] Claimed pre-existing index '{index_name}' for workspace "
        f"namespace '{final_namespace}'"
    )

    confirmation = await client.indices.get_mapping(index=index_name)
    confirmed = _stored_index_identity(_index_meta(confirmation, index_name))
    # An entirely absent marker on re-read means the write has not become
    # visible yet, not that another workspace owns the index -- only a
    # *differing* identity is evidence of a collision.
    if confirmed == expected or all(value is None for value in confirmed.values()):
        return
    raise _workspace_collision_error(index_name, confirmed, expected)


# Emit a migration progress line every this many scanned edges, so operators
# watching a large-index reindex see liveness and an X/total denominator.
_EDGE_MIGRATION_PROGRESS_INTERVAL = 50_000

# Multi-valued keyword field on the edge document holding BOTH endpoint ids, so
# one terms aggregation yields true undirected degree in a single bucket per
# entity. See _edge_endpoints and docs/design/OpenSearchDegreeRanking.md.
_EDGE_ENDPOINTS_FIELD = "endpoints"

# Index _meta flag marking that every edge doc carries _EDGE_ENDPOINTS_FIELD.
# Until it is set, degree ranking falls back to the legacy endpoint-pair
# aggregations, whose candidate set is approximate.
_EDGE_ENDPOINTS_META_FLAG = "edge_endpoints_v1"

# Painless backfill for legacy edge docs written before `endpoints` existed.
# Mirrors _edge_endpoints: both ids, deduplicated for a self-loop. A doc with
# no endpoint ids is left untouched -- there is nothing to derive the value
# from, and it is unreachable from the ranking either way.
_EDGE_ENDPOINTS_BACKFILL_SCRIPT = (
    "def s = ctx._source.source_node_id; "
    "def t = ctx._source.target_node_id; "
    "if (s == null || t == null) { ctx.op = 'noop'; return; } "
    "ctx._source.endpoints = s.equals(t) ? [s] : [s, t];"
)

# Multiplier applied to a terms aggregation's `size` to derive `shard_size`.
# A terms agg asks each shard for its own top `shard_size` buckets and merges
# them, so a bucket outside a shard's local top-N contributes nothing and the
# merged doc_count can be short. Over-fetching per shard shrinks that error;
# the response's doc_count_error_upper_bound reports what is left. Irrelevant
# at the single-shard default (OPENSEARCH_NUMBER_OF_SHARDS=1), where a terms
# agg is exact.
_DEGREE_AGG_SHARD_SIZE_FACTOR = 4

# Ceiling on how many same-depth candidates get a degree lookup before the
# max_nodes cap. node_degrees_batch puts the whole list in four `terms` clauses
# (two in the query, two in the aggregation filters) and asks for one bucket per
# id in each of its two aggregations, so an unbounded level (one hub with 100k
# neighbours reaches that at depth 1) breaches OpenSearch's default
# index.max_terms_count / search.max_buckets of 65536 and turns a truncated
# subgraph into a failed request. 8192 keeps both well inside the defaults while
# still ranking far more candidates than max_nodes admits.
_GRAPH_DEGREE_RANK_MAX_CANDIDATES = 8192


def _canonical_edge_id(source_node_id: str, target_node_id: str) -> str:
    """Direction-independent edge document ``_id``.

    ``hash(sorted(src, tgt))`` collapses an edge and its reverse onto the same
    ``_id``, so concurrent ``(A,B)``/``(B,A)`` writes overwrite one document
    (last-write-wins) instead of racing into two separate docs. This makes
    ``upsert_edge`` idempotent by construction — no ``exists(reverse)``
    read-then-write and no lock needed. The canonical id is always one of the
    two directed ids ``hash("src-tgt")``/``hash("tgt-src")``, so the
    bidirectional ``mget`` in ``has_edge``/``get_edge`` keeps finding it.

    Known limitation: the endpoints are joined with an unescaped ``-``, so two
    different edges whose names join to the same string, such as
    ``("A", "B-C")`` and ``("A-B", "C")``, share one document. The later write
    replaces the earlier edge, reading either pair returns the surviving
    document, and removing either pair removes it. The lost edge cannot be
    recovered from this index: rename one of the entities, then create the edge
    again. Fixing the id means rewriting every stored edge document, which this
    rare case does not justify.
    """
    lo, hi = sorted((source_node_id, target_node_id))
    return compute_mdhash_id(f"{lo}-{hi}", prefix="edge-")


def _edge_endpoints(source_node_id: str, target_node_id: str) -> list[str]:
    """Both endpoint ids of an edge, deduplicated, for ``endpoints``.

    A terms aggregation over this field buckets by VALUE and counts DOCUMENTS,
    so each edge contributes exactly one to each distinct endpoint's bucket:
    one aggregation, one bucket per entity, holding true undirected degree.
    That is what makes the wildcard ranking's candidate set complete — the
    legacy pair of per-field aggregations each returned only its own top-N, so
    an entity outside both never reached the sort.

    The ids are deduplicated only so the field never holds a repeated value;
    the graph is not allowed to hold a self-loop
    (``BaseGraphStorage.node_degree``), so no ranking depends on how one counts.
    """
    return list(dict.fromkeys((source_node_id, target_node_id)))


def _edge_source_id_list(doc: dict[str, Any]) -> list[str]:
    """Return an edge doc's source ids, from the ``source_ids`` array or by
    splitting the ``GRAPH_FIELD_SEP``-joined ``source_id`` string."""
    sids = doc.get("source_ids")
    if not sids and doc.get("source_id"):
        sids = doc["source_id"].split(GRAPH_FIELD_SEP)
    return list(sids or [])


def _coerce_weight(weight: Any) -> float | None:
    """Coerce a (possibly string) edge weight to float, or None if the value
    is missing, non-numeric, or not finite.

    NaN/+-inf pass ``float()`` (including via strings like "nan"), but none of
    them is a storable graph attribute (see ``graph_attribute_value_rejection``
    -- the rule is the portability intersection across the backends, not a
    per-backend impossibility) and a NaN poisons every ``sum``/``max`` it later
    reaches. A non-finite legacy weight is therefore unusable in exactly the
    way a non-numeric one is, and is skipped the same way.
    """
    if weight is None:
        return None
    try:
        coerced = float(weight)
    except (TypeError, ValueError):
        return None
    return coerced if math.isfinite(coerced) else None


def _merge_edge_payloads(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge edge-doc relation payloads when consolidating legacy duplicates.

    ``docs[0]`` is the survivor/base; the rest are duplicates folded into it.
    Mirrors ``mongo_impl``'s dedupe merge and ``operate.py``'s
    ``_merge_edges_then_upsert`` field semantics (minus LLM description
    summarisation): ``source_id``/``source_ids``/``file_path``/``description``
    union their ``GRAPH_FIELD_SEP`` components, ``keywords`` are comma-set-
    unioned, and ``weight`` is **summed across every fragment** (base + each
    duplicate) then floored to the merged evidence count, so a fragment that
    contributes new source_ids while carrying a missing/non-numeric legacy
    weight cannot leave the result under its own evidence count. Returns only
    the merged fields (to be layered onto the surviving doc).

    Weight summing deliberately does NOT dedup by ``source_id``: just like
    ``_merge_edges_then_upsert``, every edge fragment contributes its weight even
    when fragments share a source/chunk id — reciprocal duplicates that came from
    the same chunk still carry separate accumulated weight, so skipping them would
    undercount the relation. This function is therefore not idempotent on its own;
    idempotency across fail-fast retries is a property of the migration flow, not
    this math: each folded reverse doc is deleted right after the canonical write
    (see ``_merge_into_canonical_edge``), so a re-scan never re-presents an
    already-folded reverse for summing. Legacy string weights are coerced;
    non-numeric values are skipped so a bad value cannot crash the migration.
    """
    source_ids: list[str] = []
    file_paths: list[str] = []
    descriptions: list[str] = []
    keywords: set[str] = set()
    weights: list[float] = []
    for d in docs:
        source_ids = merge_source_ids(source_ids, _edge_source_id_list(d))
        fp = d.get("file_path")
        file_paths = merge_source_ids(
            file_paths, fp.split(GRAPH_FIELD_SEP) if fp else []
        )
        desc = d.get("description")
        descriptions = merge_source_ids(
            descriptions, desc.split(GRAPH_FIELD_SEP) if desc else []
        )
        kw = d.get("keywords")
        if kw:
            keywords.update(k.strip() for k in kw.split(",") if k.strip())
        dw = _coerce_weight(d.get("weight"))
        if dw is not None:
            weights.append(dw)

    merged: dict[str, Any] = {}
    if source_ids:
        merged["source_ids"] = source_ids
        merged["source_id"] = GRAPH_FIELD_SEP.join(source_ids)
    if file_paths:
        merged["file_path"] = GRAPH_FIELD_SEP.join(file_paths)
    if descriptions:
        merged["description"] = GRAPH_FIELD_SEP.join(descriptions)
    if keywords:
        merged["keywords"] = ",".join(sorted(keywords))
    # Floor the sum to the merged evidence count, per the relation weight
    # contract: a fragment can contribute new source_ids while carrying a
    # missing/non-numeric weight (skipped above), which would otherwise leave
    # the merged weight below its own evidence count -- or, if no fragment had
    # a coercible weight, omit "weight" even though source_ids just grew.
    #
    # The floor is computed from `relation_evidence_count` rather than through
    # `apply_relation_weight_floor`, which validates the whole relation the way
    # a caller ingress does: a legacy `source_id` no backend can store (an
    # XML-incompatible character, say) would abort this one-time migration over
    # a row it is supposed to carry through. Counting evidence needs no such
    # validation.
    evidence_count = relation_evidence_count(merged.get("source_id", ""))
    if weights or evidence_count:
        summed_weight = sum(weights) if weights else 0.0
        if summed_weight == math.inf:
            # Each weight was individually finite (_coerce_weight rejects
            # nan/inf inputs), but their sum can still overflow past what a
            # graph attribute may hold. Keep the largest representable weight
            # instead of collapsing an absurd but real magnitude down to the
            # evidence count. Only +inf is clamped: a sum of finite floats is
            # never NaN, and -inf is absorbed by the evidence floor below.
            summed_weight = sys.float_info.max
        merged["weight"] = max(summed_weight, float(evidence_count))
    return merged


# Detected at first connection; True when OpenSearch >= 3.3.0.
_shard_doc_supported: bool | None = None


def _pit_sort_with_field(field: str) -> list[dict]:
    """Return PIT sort clause with a unique field as primary sort.

    Used purely as a pagination tiebreaker — order is fixed to asc since the
    business sort (when present) is applied separately by the caller.

    >= 3.3.0: _shard_doc only (most efficient, already unique within PIT).
    < 3.3.0:  field + _doc (field is unique, _doc for efficiency).
    """
    if _shard_doc_supported:
        return [{"_shard_doc": "asc"}]
    return [{field: {"order": "asc"}}, {"_doc": "asc"}]


def _pit_sort_with_composite_key(*fields: str) -> list[dict]:
    """Return PIT sort clause with multiple fields forming a composite unique key.

    >= 3.3.0: _shard_doc (most efficient, ignores the fields).
    < 3.3.0:  field1 + field2 + ... + _doc (composite is unique, _doc for efficiency).
    """
    if _shard_doc_supported:
        return [{"_shard_doc": "asc"}]
    return [{f: {"order": "asc"}} for f in fields] + [{"_doc": "asc"}]


async def _detect_shard_doc_support(client: AsyncOpenSearch) -> bool:
    """Check if the cluster supports _shard_doc (OpenSearch >= 3.3.0)."""
    try:
        info = await client.info()
        version_str = info.get("version", {}).get("number", "0.0.0")
        # Strip pre-release suffixes (e.g. "3.3.0-SNAPSHOT" → "3", "3", "0")
        parts = [p.split("-")[0] for p in version_str.split(".")]
        major = int(parts[0]) if parts[0].isdigit() else 0
        minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        supported = (major > 3) or (major == 3 and minor >= 3)
        logger.info(
            f"OpenSearch version {version_str}: "
            f"_shard_doc {'supported' if supported else 'not supported, using field+_doc fallback'}"
        )
        return supported
    except Exception as e:
        logger.warning(
            f"Failed to detect OpenSearch version, assuming _shard_doc not supported: {e}"
        )
        return False


class ClientManager:
    """Singleton manager for OpenSearch client connections."""

    _instances = {"client": None, "ref_count": 0}
    _lock = asyncio.Lock()

    @classmethod
    async def get_client(cls) -> AsyncOpenSearch:
        """Get or create a shared AsyncOpenSearch client with reference counting."""
        global _shard_doc_supported
        async with cls._lock:
            if cls._instances["client"] is None:
                hosts_str = _get_opensearch_env("OPENSEARCH_HOSTS", "localhost:9200")
                hosts = [h.strip() for h in hosts_str.split(",") if h.strip()]
                username = _get_opensearch_env("OPENSEARCH_USER", "admin")
                password = _get_opensearch_env("OPENSEARCH_PASSWORD", "admin")
                use_ssl = _get_opensearch_bool("OPENSEARCH_USE_SSL", True)
                verify_certs = _get_opensearch_bool("OPENSEARCH_VERIFY_CERTS", False)
                timeout = int(_get_opensearch_env("OPENSEARCH_TIMEOUT", "30"))
                max_retries = int(_get_opensearch_env("OPENSEARCH_MAX_RETRIES", "3"))

                # No explicit ssl_context here: opensearch-py already builds the
                # exact same insecure context internally from verify_certs=False
                # (check_hostname=False, CERT_NONE — see AsyncHttpConnection) when
                # none is supplied. Passing our own duplicate makes it emit
                # "When using `ssl_context`, all other SSL related kwargs are
                # ignored" at every startup for no behavioral difference.
                client = AsyncOpenSearch(
                    hosts=hosts,
                    http_auth=(username, password) if username else None,
                    use_ssl=use_ssl,
                    verify_certs=verify_certs,
                    ssl_show_warn=False,
                    timeout=timeout,
                    max_retries=max_retries,
                    retry_on_timeout=True,
                )
                cls._instances["client"] = client
                cls._instances["ref_count"] = 0
                _shard_doc_supported = await _detect_shard_doc_support(client)
                logger.info(f"OpenSearch client connected to {hosts}")

            cls._instances["ref_count"] += 1
            return cls._instances["client"]

    @classmethod
    async def release_client(cls, client: AsyncOpenSearch):
        """Release a client reference. Closes the connection when ref count reaches 0."""
        global _shard_doc_supported
        async with cls._lock:
            if client is not None and client is cls._instances["client"]:
                cls._instances["ref_count"] -= 1
                if cls._instances["ref_count"] <= 0:
                    try:
                        await cls._instances["client"].close()
                    except Exception:
                        pass
                    cls._instances["client"] = None
                    cls._instances["ref_count"] = 0
                    _shard_doc_supported = None
                    logger.info("OpenSearch client connection closed")


def _resolve_workspace(workspace: str, namespace: str):
    """Resolve effective workspace from env or parameter.

    The configuration container is named in CODE, not by a workspace: its
    index is ``CONFIG_CONTAINER_TAG`` + the ``config`` namespace, and
    ``OPENSEARCH_WORKSPACE`` is not consulted for it. Nothing else is ever
    opened on that namespace, which is what makes it a safe marker. See
    docs/design/ConfigurationStorageContract.md.
    """
    if namespace == NameSpace.KV_STORE_CONFIG:
        return CONFIG_CONTAINER_TAG
    opensearch_workspace = os.environ.get("OPENSEARCH_WORKSPACE")
    if opensearch_workspace and opensearch_workspace.strip():
        effective = validate_workspace_override(
            "OPENSEARCH_WORKSPACE", opensearch_workspace
        )
        logger.info(
            f"Using OPENSEARCH_WORKSPACE: '{effective}' (overriding '{workspace}/{namespace}')"
        )
        return effective
    return workspace


def _build_index_name(workspace: str, namespace: str) -> tuple[str, str, str]:
    """Build index name and return (effective_workspace, final_namespace, index_name)."""
    effective = _resolve_workspace(workspace, namespace)
    if effective:
        final_ns = f"{effective}_{namespace}"
    else:
        final_ns = namespace
        effective = ""
    index_name = _sanitize_index_name(final_ns)
    # Sanitization is LOSSY -- `.`, `+` and any other character outside
    # [a-z0-9_-] all become `_` -- so two different names can normalize to one
    # index. The configuration container is out of reach of a workspace name
    # (the `config` namespace never consults one), but that is an argument
    # about today's namespaces, not a property of this function: a namespace
    # added later could normalize a tenant's index onto the container's.
    # Refuse that here, before a client is opened, rather than discovering it
    # as two stores writing one index. The ownership markers stay the general
    # collision check; this is the one case they could not repair.
    if namespace != NameSpace.KV_STORE_CONFIG and index_name == _sanitize_index_name(
        f"{CONFIG_CONTAINER_TAG}_{NameSpace.KV_STORE_CONFIG}"
    ):
        raise ValueError(
            f"Workspace {effective!r} and namespace {namespace!r} normalize to "
            f"the LightRAG configuration container's index {index_name!r}; "
            f"choose another workspace"
        )
    return effective, final_ns, index_name


def _interpret_mget_item(
    item: Any, doc_id: str, *, require_source: bool = True
) -> dict[str, Any] | None:
    """Interpret one OpenSearch ``mget`` ``docs`` entry for ``doc_id``.

    OpenSearch answers an ``mget`` with HTTP 200 even when *individual* items
    failed: such an item carries an ``error`` object (a shard was unavailable,
    for instance) and no ``found`` flag.  Reading a missing/false ``found`` as
    "document absent" therefore turns a transient per-item failure into a
    CONFIRMED miss — which the pipeline's consistency validator translates into
    deleting a live ``doc_status`` row (and, for the dedup callers, into
    re-ingesting a document that already exists).

    Scheduling-safe contract:

    * ``found is True`` (with ``_source`` present unless ``require_source`` is
      cleared) → return the item;
    * ``found is False`` → return ``None`` (CONFIRMED absent);
    * an item-level ``error``, an id mismatch, or any other malformed shape →
      raise, because none of those mean "confirmed absent". An item error
      saying the INDEX is missing raises ``NotFoundError`` instead of
      ``RuntimeError``, so the caller's missing-index branch handles it
      exactly as the whole-request answer: OpenSearch reports a missing index
      per item when the index was dropped by another process, whose drop
      this process never saw.

    ``require_source=False`` is for existence-only callers (``filter_keys``
    issues ``_source=False`` mget, so a found item legitimately has no
    ``_source``); they use the truthy/``None`` distinction, not the payload.
    """
    if not isinstance(item, dict):
        raise RuntimeError(
            f"OpenSearch mget returned a non-object entry for id '{doc_id}': {item!r}"
        )
    item_error = item.get("error")
    if item_error is not None:
        # The structured type, never the serialized text: a reason or an index
        # name can mention the string while the failure is a shard error.
        if (
            isinstance(item_error, dict)
            and item_error.get("type") == "index_not_found_exception"
        ):
            raise NotFoundError(404, "index_not_found_exception", item_error)
        raise RuntimeError(
            f"OpenSearch mget item error for id '{doc_id}': {item['error']}"
        )
    returned_id = item.get("_id")
    if returned_id != doc_id:
        raise RuntimeError(
            f"OpenSearch mget returned id '{returned_id}' for requested '{doc_id}'"
        )
    found = item.get("found")
    if found is False:
        return None
    if found is True:
        if require_source and "_source" not in item:
            raise RuntimeError(
                f"OpenSearch mget item for id '{doc_id}' is found but carries no _source"
            )
        return item
    raise RuntimeError(
        f"OpenSearch mget item for id '{doc_id}' has no boolean 'found' flag: {item!r}"
    )


async def _mget_optional_doc(
    client: AsyncOpenSearch,
    index_name: str,
    doc_id: str,
    source_excludes: list[str] | None = None,
) -> dict[str, Any] | None:
    """Fetch a single document via mget and return None when it is absent.

    ``source_excludes`` is forwarded to OpenSearch's ``_source_excludes`` so
    callers can ask the server to omit specific fields (e.g. ``["vector"]``)
    and save network bandwidth.

    ``None`` means CONFIRMED absent; a per-item error, a missing/duplicated
    item, or a malformed response raises (see ``_interpret_mget_item``) so a
    transient failure is never mistaken for a miss.
    """
    kwargs: dict[str, Any] = {"index": index_name, "body": {"ids": [doc_id]}}
    if source_excludes:
        kwargs["_source_excludes"] = source_excludes
    response = await client.mget(**kwargs)
    docs = response.get("docs")
    if not isinstance(docs, list) or len(docs) != 1:
        raise RuntimeError(
            f"OpenSearch mget for id '{doc_id}' returned "
            f"{len(docs) if isinstance(docs, list) else 'no'} items, expected exactly 1"
        )
    return _interpret_mget_item(docs[0], doc_id)


def _is_missing_index_error(exc: Exception) -> bool:
    """Return True when an OpenSearch exception means the target index is missing."""
    return "index_not_found_exception" in str(exc)


async def _verify_mirrored_id_mapping(client: AsyncOpenSearch, index_name: str) -> None:
    """Fail-fast when an existing index lacks the __mirrored_id keyword mapping.

    Only enforced on OpenSearch < 3.3.0, where __mirrored_id serves as the
    cross-shard pagination tiebreaker. Indices created by older LightRAG
    releases will be missing this mapping; sorting by a missing field on a
    multi-shard index can drop or duplicate documents during PIT pagination.
    """
    if _shard_doc_supported:
        return
    try:
        mapping = await client.indices.get_mapping(index=index_name)
    except OpenSearchException:
        return
    props = mapping.get(index_name, {}).get("mappings", {}).get("properties", {})
    if "__mirrored_id" not in props:
        raise RuntimeError(
            f"Index '{index_name}' lacks the '__mirrored_id' keyword mapping "
            f"required for stable PIT pagination on OpenSearch < 3.3.0. "
            f"This index was likely created by an older LightRAG release. "
            f"Please reindex the data, or upgrade the cluster to OpenSearch >= 3.3.0."
        )


@final
@dataclass
class OpenSearchKVStorage(BaseKVStorage):
    """Key-Value storage using OpenSearch. Uses dynamic mapping to support varied schemas."""

    supports_strict_point_reads: ClassVar[bool] = True
    # Upserts wait in ``_pending_upserts``, visible to this process only, until
    # ``index_done_callback``: admin graph writes must not overlap the pipeline.
    buffers_writes_per_process: ClassVar[bool] = True

    client: AsyncOpenSearch = field(default=None)
    _index_name: str = field(default="", init=False)
    _index_ready: bool = field(default=False, init=False)
    # Refresh bookkeeping: a flush that issues writes bumps the write
    # generation, a successful refresh records the generation it covered, and
    # a refresh is owed exactly while the two differ. ``index_done_callback``
    # states why this is a pair of counters and not one dirty bool.
    _write_generation: int = field(default=0, init=False)
    _refreshed_generation: int = field(default=0, init=False)

    def __init__(self, namespace, global_config, embedding_func, workspace=None):
        super().__init__(
            namespace=namespace,
            workspace=workspace or "",
            global_config=global_config,
            embedding_func=embedding_func,
        )
        self.__post_init__()

    def __post_init__(self):
        validate_workspace(self.workspace)
        self.workspace, self.final_namespace, self._index_name = _build_index_name(
            self.workspace, self.namespace
        )
        # Pending writes are flushed via _flush_pending_kv_ops() during
        # index_done_callback() / finalize(). Buffering many small upsert()
        # invocations into a single async_bulk roundtrip avoids the per-call
        # HTTP overhead profiled for the deferred-embedding work; the lock-everywhere model
        # mirrors what was introduced for OpenSearchVectorDBStorage.
        self._pending_upserts: dict[str, dict[str, Any]] = {}
        self._pending_kv_deletes: set[str] = set()
        # Ids the latest flush ATTEMPTED and kept after a retryable per-item
        # failure. Distinguishes those from operations buffered after that
        # flush, which no commit has tried yet; see ``has_retained_writes``.
        self._retained_ids: set[str] = set()
        # Namespace-keyed lock (multi-process aware) is assigned in
        # initialize(). All buffer reads / writes and the flush itself
        # acquire this lock so an in-flight flush cannot interleave with
        # concurrent get_by_id / upsert / delete on the same workspace.
        self._flush_lock = None
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_bulk_batch_limits()

    async def initialize(self):
        """Initialize client connection and create index if needed."""
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            await self._create_index_if_not_exists()
            self._index_ready = True
            logger.debug(
                f"[{self.workspace}] OpenSearch KV storage initialized: {self._index_name}"
            )
        if self._flush_lock is None:
            self._flush_lock = get_namespace_lock(
                self.namespace, workspace=self.workspace
            )

    async def _ensure_index_ready(self):
        """Recreate the KV index after drop before the next write."""
        if self._index_ready:
            return
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            if not self._index_ready:
                await self._create_index_if_not_exists()
                self._index_ready = True

    def _mark_index_missing(self):
        """Mark the KV index as unavailable for subsequent read short-circuiting.

        Deliberately does NOT touch the refresh counters. Most callers are
        read paths that know nothing about what this process's commits owe:
        one can observe ``index_not_found`` while a streaming bulk is still in
        flight, and that bulk auto-creates the index and goes on writing rows.
        Settling the debt here would leave those rows outside every
        search-based reader with nothing in this process to retry it. A debt
        that outlives its index costs one redundant refresh once the index is
        recreated -- the same over-count ``_flush_pending_kv_ops`` already
        accepts when it bumps the generation before the bulk.
        """
        self._index_ready = False

    async def _create_index_if_not_exists(self):
        try:
            if not await self.client.indices.exists(index=self._index_name):
                # Use dynamic mapping so any namespace schema works, but
                # without date detection: with it, an entity named
                # "2024-01-15" in the first row to set `entity_names`
                # (full_entities, chunk_kg_refs) typed the field as a date, so
                # that row, or every later row with an ordinary name, failed
                # with a permanent 400. No KV reader queries a field as a date.
                body = {
                    "mappings": {
                        "dynamic": True,
                        "date_detection": False,
                        "_meta": _workspace_index_meta(
                            self.workspace, self.final_namespace
                        ),
                        "properties": {
                            "__mirrored_id": {"type": "keyword"},
                        },
                    },
                    "settings": {
                        "index": {
                            "number_of_shards": _get_index_number_of_shards(),
                            "number_of_replicas": _get_index_number_of_replicas(),
                        },
                    },
                }
                await self.client.indices.create(index=self._index_name, body=body)
                logger.info(f"[{self.workspace}] Created index: {self._index_name}")
            else:
                # Ownership before any mapping mutation: never touch an index
                # that turns out to belong to a different workspace. The
                # trailing claim below still covers the freshly-created and
                # lost-the-create-race paths.
                await _claim_index_for_workspace(
                    self.client,
                    self._index_name,
                    self.workspace,
                    self.final_namespace,
                )
                await _verify_mirrored_id_mapping(self.client, self._index_name)
                await self._disable_date_detection()
        except RequestError as e:
            if "resource_already_exists_exception" not in str(e):
                raise
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error creating index: {e}")
            raise

        # Verify the index we just created (or attached to) is ours. The
        # workspace-to-index-name mapping is lossy, so a differently-named
        # workspace can resolve to this same index -- fail fast instead of
        # silently sharing its data.
        await _claim_index_for_workspace(
            self.client, self._index_name, self.workspace, self.final_namespace
        )

    async def _disable_date_detection(self) -> None:
        """Turn date detection off on a KV index created by an older release.

        ``date_detection`` is updatable in place and the update keeps
        ``_meta``, so this protects every field the index has not mapped yet.
        A field already typed ``date`` keeps its type: recover it by
        reindexing the rows through an index created by this release, never by
        clearing the namespace (in ``full_entities`` / ``full_relations`` that
        drops the purge anchors). A failed update only logs a warning.
        """
        try:
            mapping = await self.client.indices.get_mapping(index=self._index_name)
        except OpenSearchException:
            return
        mappings = mapping.get(self._index_name, {}).get("mappings", {})
        if mappings.get("date_detection") is False:
            return
        try:
            await self.client.indices.put_mapping(
                index=self._index_name, body={"date_detection": False}
            )
            logger.info(
                f"[{self.workspace}] Disabled date detection on {self._index_name}"
            )
        except OpenSearchException as e:
            logger.warning(
                f"[{self.workspace}] Failed to disable date detection on "
                f"{self._index_name}: {e}"
            )

    async def finalize(self):
        """Flush pending writes and release the OpenSearch client connection.

        Regular flush failures (any ``Exception``) are captured so they
        can be re-surfaced as a ``RuntimeError`` that names the unflushed
        buffer counts -- otherwise ``LightRAG.finalize_storages()`` would
        log the storage as successfully finalized while writes silently
        failed to reach OpenSearch.

        ``BaseException`` subclasses other than ``Exception`` (notably
        ``asyncio.CancelledError`` / ``KeyboardInterrupt`` / ``SystemExit``)
        are NOT caught: they propagate through the ``finally`` block so
        shutdown cancellation is honoured and not silently swallowed.
        The client is released in ``finally`` so it does not leak whether
        the flush succeeded, failed, or was cancelled.
        """
        flush_error: Exception | None = None
        try:
            try:
                await self._flush_pending_kv_ops()
            except Exception as e:
                # _flush_pending_kv_ops leaves the buffers intact on raise.
                flush_error = e
        finally:
            if self.client is not None:
                await ClientManager.release_client(self.client)
                self.client = None

        # Reached only when no BaseException propagated through the
        # finally above. Snapshot remaining buffer state to report
        # concrete counts.
        pending_upserts = len(self._pending_upserts)
        pending_deletes = len(self._pending_kv_deletes)

        if flush_error is not None:
            raise RuntimeError(
                f"[{self.workspace}] OpenSearchKVStorage.finalize() flush "
                f"raised; {pending_upserts} pending upserts and "
                f"{pending_deletes} pending deletes were left buffered "
                f"(client released, data lost)"
            ) from flush_error
        if pending_upserts or pending_deletes:
            raise RuntimeError(
                f"[{self.workspace}] OpenSearchKVStorage.finalize() left "
                f"{pending_upserts} pending upserts and {pending_deletes} "
                f"pending deletes buffered after final flush attempt "
                f"(transient bulk failure); these writes have been lost"
            )

    async def _iter_raw_docs(
        self, batch_size: int = 1000, *, with_source: bool = True
    ) -> AsyncIterator[list[dict[str, Any]]]:
        """Yield raw OpenSearch hits using PIT + search_after pagination.

        ``with_source=False`` asks for the ids only: a caller that selects by
        ``_id`` must not pull every stored document to do it.

        Refreshes before opening the PIT: the point-in-time freezes the view
        for the whole scan, so a row that is written but not yet in a
        searchable segment when it opens is missed by every page.

        A missing index RAISES here rather than ending the scan, for the same
        reason ``get_by_id_strict`` refuses to answer in that state: after
        ``initialize()`` the index always exists, so a scan that finds it gone
        cannot tell an empty namespace from a dropped one, and the base
        ``iter_rows`` contract forbids presenting a partial listing as a
        complete one.

        A FAILED REFRESH raises for that same reason, which is why this one
        asks for the strict variant: the refresh above is not a courtesy here,
        it is what makes the frozen view complete, so swallowing its failure
        would hand back a clean empty scan over rows that are already durable.
        The startup source verdict reads a clean end as confirmed absence and
        writes a baseline from it.
        """
        await self._refresh_for_search(strict=True)
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] {self.namespace} index "
                f"'{self._index_name}' is not ready; a scan cannot tell an "
                f"empty namespace from a dropped one"
            )

        try:
            pit = await self.client.create_pit(
                index=self._index_name, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "size": batch_size,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_field("__mirrored_id"),
                    }
                    if not with_source:
                        body["_source"] = False
                    if search_after:
                        body["search_after"] = search_after

                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break

                    yield hits

                    search_after = hits[-1]["sort"]
                    if len(hits) < batch_size:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] {self.namespace} index "
                    f"'{self._index_name}' unexpectedly missing mid-scan; the "
                    f"rows yielded so far are not a complete listing"
                ) from e
            logger.error(f"[{self.workspace}] Error scanning documents: {e}")
            raise

    def _materialize_pending_kv_doc(
        self, doc_id: str, source: dict[str, Any]
    ) -> dict[str, Any]:
        """Return a get_by_id-shaped view of a buffered upsert.

        Mirrors the post-processing applied to mget hits: drops the
        ``__mirrored_id`` PIT sort key, attaches the ``_id`` field and
        ensures ``create_time`` / ``update_time`` defaults are populated.
        The buffer entry itself is not mutated.
        """
        doc = {k: v for k, v in source.items() if k != "__mirrored_id"}
        doc["_id"] = doc_id
        doc.setdefault("create_time", 0)
        doc.setdefault("update_time", 0)
        return doc

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get a document by its ID, with read-your-writes against the buffer.

        Priority: pending delete (tombstone) → pending upsert (buffered
        write) → OpenSearch via mget. The buffered path strips
        ``__mirrored_id`` so the returned dict has the same shape as the
        mget path.
        """
        async with self._flush_lock:
            if id in self._pending_kv_deletes:
                return None
            pending = self._pending_upserts.get(id)
            if pending is not None:
                return self._materialize_pending_kv_doc(id, pending)
            if not self._index_ready:
                return None
        try:
            response = await _mget_optional_doc(
                self.client, self._index_name, _kv_doc_id(id)
            )
            if response is None:
                return None
            doc = response["_source"]
            doc.pop("__mirrored_id", None)
            doc["_id"] = id
            doc.setdefault("create_time", 0)
            doc.setdefault("update_time", 0)
            return doc
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return None
            # Scheduling-safe read contract: ``None`` means CONFIRMED absent
            # (tombstone / not found / index not created). A transport or
            # server error must raise — callers like the pipeline's
            # consistency validator interpret None as "content missing" and
            # would delete a live doc_status row on a transient failure.
            logger.error(f"[{self.workspace}] Error getting document {id}: {e}")
            raise

    async def get_by_id_strict(self, id: str) -> dict[str, Any] | None:
        """Point read with complete-or-raise semantics (base contract).

        Three-state contract on top of the pending buffer:

        * pending delete (tombstone) → ``None`` — the delete is already
          decided, so absence after flush is a certainty;
        * pending upsert → the buffered doc (present);
        * ``_index_ready=False`` → raise ``StorageControlPlaneError``: the
          index was dropped or previously observed missing, so this class
          CANNOT positively confirm absence (unlike ``get_by_id``, which
          reads that state as a best-effort miss);
        * a live ``index_not_found`` error → raise as well — after
          ``initialize()`` the index always exists, so it vanishing mid-read
          (restore/concurrent drop) is indistinguishable from data loss and
          must not be presented as "confirmed absent";
        * healthy mget with ``found=False`` → ``None`` (confirmed absent);
        * any other transport/server or item-level error → raise.
        """
        async with self._flush_lock:
            if id in self._pending_kv_deletes:
                return None
            pending = self._pending_upserts.get(id)
            if pending is not None:
                return self._materialize_pending_kv_doc(id, pending)
            if not self._index_ready:
                raise StorageControlPlaneError(
                    f"[{self.workspace}] {self.namespace} index "
                    f"'{self._index_name}' is not ready; cannot confirm "
                    f"absence of '{id}' (strict point read)"
                )
        try:
            response = await _mget_optional_doc(
                self.client, self._index_name, _kv_doc_id(id)
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] {self.namespace} index "
                    f"'{self._index_name}' unexpectedly missing; cannot "
                    f"confirm absence of '{id}' (strict point read)"
                ) from e
            logger.error(
                f"[{self.workspace}] Error strictly getting document {id}: {e}"
            )
            raise
        if response is None:
            return None
        doc = response["_source"]
        doc.pop("__mirrored_id", None)
        doc["_id"] = id
        doc.setdefault("create_time", 0)
        doc.setdefault("update_time", 0)
        return doc

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple documents by IDs (read-your-writes), preserving order.

        Buffer is consulted under the lock with the same three-tier
        priority as ``get_by_id``; remaining ids fall through to mget
        outside the lock so the network call does not stall the flush.
        """
        if not ids:
            return []
        buffered: dict[str, dict[str, Any] | None] = {}
        remaining: list[str] = []
        async with self._flush_lock:
            for doc_id in ids:
                if doc_id in self._pending_kv_deletes:
                    buffered[doc_id] = None
                    continue
                pending = self._pending_upserts.get(doc_id)
                if pending is not None:
                    buffered[doc_id] = self._materialize_pending_kv_doc(doc_id, pending)
                    continue
                remaining.append(doc_id)
            index_ready = self._index_ready

        doc_map: dict[str, dict[str, Any] | None] = {}
        if remaining and index_ready:
            try:
                response = await self.client.mget(
                    index=self._index_name,
                    body={"ids": [_kv_doc_id(doc_id) for doc_id in remaining]},
                )
                docs = response.get("docs")
                if not isinstance(docs, list) or len(docs) != len(remaining):
                    # One item per requested id, or the response is malformed
                    # and cannot be read as "every remaining id is absent".
                    raise RuntimeError(
                        f"[{self.workspace}] OpenSearch mget returned "
                        f"{len(docs) if isinstance(docs, list) else 'no'} items "
                        f"for {len(remaining)} requested ids"
                    )
                # OpenSearch preserves request order; _interpret_mget_item also
                # verifies each _id so a reordered/duplicated response raises
                # rather than silently mislabelling an id as absent.
                for requested_id, item in zip(remaining, docs):
                    interpreted = _interpret_mget_item(item, _kv_doc_id(requested_id))
                    if interpreted is None:
                        continue
                    data = interpreted["_source"]
                    data.pop("__mirrored_id", None)
                    data["_id"] = requested_id
                    data.setdefault("create_time", 0)
                    data.setdefault("update_time", 0)
                    doc_map[requested_id] = data
            except OpenSearchException as e:
                if _is_missing_index_error(e):
                    self._mark_index_missing()
                else:
                    # Same scheduling-safe contract as get_by_id: a swallowed
                    # transport error would report every remaining id as
                    # absent, which callers cannot distinguish from a
                    # confirmed miss.
                    logger.error(f"[{self.workspace}] Error getting documents: {e}")
                    raise

        return [
            buffered[doc_id] if doc_id in buffered else doc_map.get(doc_id)
            for doc_id in ids
        ]

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Return the subset of keys that do not exist in storage.

        Buffer-aware: buffered upserts count as "exists" (and so are
        removed from the missing set), buffered deletes count as
        "missing" and are NOT queried via mget (a persisted-but-pending-
        delete row would otherwise be misclassified as existing).
        """
        async with self._flush_lock:
            pending_upserts = set(self._pending_upserts)
            pending_deletes = set(self._pending_kv_deletes)
            index_ready = self._index_ready

        # Buffered upserts shadow OpenSearch -- they will exist after flush.
        to_check = list(keys - pending_upserts - pending_deletes)
        if not to_check:
            # All keys are accounted for by the buffer alone.
            return keys - pending_upserts
        if not index_ready:
            return keys - pending_upserts
        try:
            response = await self.client.mget(
                index=self._index_name,
                body={"ids": [_kv_doc_id(key) for key in to_check]},
                _source=False,
            )
            docs = response.get("docs")
            if not isinstance(docs, list) or len(docs) != len(to_check):
                raise RuntimeError(
                    f"[{self.workspace}] OpenSearch mget returned "
                    f"{len(docs) if isinstance(docs, list) else 'no'} items "
                    f"for {len(to_check)} requested ids"
                )
            # A per-item shard error is NOT "absent": interpret each item under
            # the scheduling-safe contract (require_source=False — this mget is
            # _source=False) so it raises instead of dropping an existing id
            # into the "missing" set, which the enqueue dedup would re-ingest.
            existing_on_server = {
                requested_id
                for requested_id, item in zip(to_check, docs)
                if _interpret_mget_item(
                    item, _kv_doc_id(requested_id), require_source=False
                )
                is not None
            }
            return (keys - pending_upserts) - existing_on_server
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return keys - pending_upserts
            # Scheduling-safe: a whole-call transport error is NOT "every id is
            # absent". filter_keys is the dedup gate (full_docs custom-chunk
            # create, lightrag.py) — a fail-open here lets an existing document
            # be re-created/overwritten. Raise so the caller aborts before any
            # upsert. (missing-index above is a genuine confirmed-empty index.)
            logger.error(f"[{self.workspace}] Error filtering keys: {e}")
            raise

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Buffer documents for batched flush.

        Time-stamping and ``__mirrored_id`` injection happen eagerly so the
        persisted shape matches what reads expect; the actual ``async_bulk``
        call is deferred to ``_flush_pending_kv_ops()`` invoked from
        ``index_done_callback`` / ``finalize``.

        No IO happens here. ``create_time`` preservation (the
        ``BaseKVStorage.upsert`` contract) is delegated to the flush's
        ``scripted_upsert`` action, so this method never reads the stored row
        back; the ``create_time`` it buffers is an optimistic estimate that
        the server overwrites for an already-existing row.

        Multi-worker note: the buffer is process-local. Other workers will
        not see these writes until ``index_done_callback()`` flushes them.
        """
        if not data:
            return
        await self._ensure_index_ready()
        logger.debug(
            f"[{self.workspace}] Buffering {len(data)} documents for {self.namespace}"
        )
        current_time = int(time.time())

        # Construct sources outside the lock (no IO; just dict shuffling)
        # so we hold the lock only for the buffer-swap step.
        prepared: list[tuple[str, dict[str, Any]]] = []
        for i, (doc_id, doc_data) in enumerate(data.items(), start=1):
            doc_data["update_time"] = current_time
            # An OPTIMISTIC create_time: right for an insert, and overwritten
            # by the flush script with the stored value when the row already
            # exists (see _KV_UPSERT_SCRIPT_SOURCE). Resolving it here would
            # cost a read per upsert() call, so the buffered value is an
            # estimate and the persisted one is authoritative. A caller-
            # supplied create_time is overwritten either way, as the
            # BaseKVStorage.upsert contract requires.
            #
            # Residue: a read served from the buffer (get_by_id / get_by_ids)
            # reports this estimate, so an update of a row that already exists
            # on the server shows the write time until the next flush, when the
            # stored value wins. Same shape as before the read-modify-write fix; it
            # heals at flush and never reaches storage.
            doc_data["create_time"] = current_time
            source = {k: v for k, v in doc_data.items() if k != "_id"}
            source["__mirrored_id"] = doc_id
            prepared.append((doc_id, source))
            await _cooperative_yield(i)

        # Buffer: an upsert cancels any pending delete on the same id.
        async with self._flush_lock:
            for doc_id, source in prepared:
                self._pending_kv_deletes.discard(doc_id)
                self._pending_upserts[doc_id] = source

    async def upsert_unbuffered(self, data: dict[str, dict[str, Any]]) -> None:
        """Write rows straight to the index, past the per-process buffer.

        For a record other processes must see the moment it is written and
        this process must never see earlier: ``upsert`` buffers, and the
        strict point read answers from that buffer. Returns only once every
        row is stored; any failure raises and nothing is left to replay.

        - A buffered upsert or delete of the same id is discarded, so a later
          flush cannot overwrite what this call stored.
        - One request per row: meant for single control records, not bulk
          data. ``create_time`` is preserved as in ``upsert``.
        """
        if not data:
            return
        await self._ensure_index_ready()
        current_time = int(time.time())
        for doc_id, doc_data in data.items():
            source = {k: v for k, v in doc_data.items() if k != "_id"}
            source["update_time"] = current_time
            source["create_time"] = current_time
            source["__mirrored_id"] = doc_id
            async with self._flush_lock:
                self._pending_kv_deletes.discard(doc_id)
                self._pending_upserts.pop(doc_id, None)
                self._retained_ids.discard(doc_id)
                # Search-based readers refresh on a generation change.
                self._write_generation += 1
                await self.client.update(
                    index=self._index_name,
                    id=doc_id,
                    body={
                        "scripted_upsert": True,
                        "upsert": dict(_KV_UPSERT_ACTION_UPSERT),
                        "script": {
                            "lang": "painless",
                            "source": _KV_UPSERT_SCRIPT_SOURCE,
                            "params": {"doc": source},
                        },
                    },
                    retry_on_conflict=_KV_UPSERT_RETRY_ON_CONFLICT,
                )

    async def delete(self, ids: list[str]) -> None:
        """Buffer document deletes for batched flush.

        A delete cancels any pending upsert on the same id; the actual
        bulk delete is performed by ``_flush_pending_kv_ops`` during the
        next ``index_done_callback`` / ``finalize`` call.

        ``_index_ready`` is intentionally NOT checked here: even if the
        index has been marked missing, the buffered upsert (if any) must
        still be invalidated, otherwise a subsequent flush would resurrect
        a logically-deleted key.
        """
        if not ids:
            return
        if isinstance(ids, set):
            ids = list(ids)
        async with self._flush_lock:
            for doc_id in ids:
                self._pending_upserts.pop(doc_id, None)
                self._pending_kv_deletes.add(doc_id)
        logger.debug(
            f"[{self.workspace}] Buffered delete for {len(ids)} documents in {self.namespace}"
        )

    async def _flush_pending_kv_ops(self) -> None:
        """Flush buffered upserts + deletes via a single async_bulk call.

        Upserts are ``scripted_upsert`` update actions, not index actions: the
        script preserves the stored ``create_time`` while replacing the
        business value, which is how this backend meets the
        ``BaseKVStorage.upsert`` contract without reading rows back
        client-side. ``retry_on_conflict`` lets the server
        resolve concurrent updates of one id instead of failing the item.

        Concurrency contract: the entire flush runs under ``_flush_lock``;
        ``upsert`` / ``delete`` / reads / ``drop`` all acquire the same lock
        so an in-flight flush cannot interleave with concurrent buffer
        mutations.

        Failure handling mirrors the Vector-side helper:
          * If ``_ensure_index_ready`` raises, the buffers are left intact
            and the next flush retries.
          * If ``async_bulk`` raises, the buffers are left intact.
          * Per-doc retryable failures (408 / 429 / 5xx) stay in the buffer.
          * Per-doc non-retryable failures (most 4xx) are cleared and a
            sample is logged at WARNING with op / id / status / error.
        """
        async with self._flush_lock:
            if not self._pending_upserts and not self._pending_kv_deletes:
                return
            if self.client is None:
                return

            await self._ensure_index_ready()

            pending_upserts = self._pending_upserts
            pending_deletes = self._pending_kv_deletes

            # Deletes are flushed before upserts so a delete followed (in time)
            # by an upsert on the same id still ends as an index; the two
            # buffers are disjoint anyway (upsert/delete pop each other), so
            # running them as separate async_bulk requests is safe and lets the
            # delete record-count cap differ from the upsert cap (mirrors
            # mongo_impl's separate upsert/delete phases).
            delete_actions: list[dict[str, Any]] = [
                {
                    "_op_type": "delete",
                    "_index": self._index_name,
                    "_id": _kv_doc_id(doc_id),
                }
                for doc_id in pending_deletes
            ]
            # A scripted upsert rather than a plain index: the script keeps the
            # stored create_time while replacing the business value, which is
            # what lets upsert() stay read-free. See _KV_UPSERT_SCRIPT_SOURCE.
            index_actions: list[dict[str, Any]] = [
                {
                    "_op_type": "update",
                    "_index": self._index_name,
                    "_id": _kv_doc_id(doc_id),
                    "retry_on_conflict": _KV_UPSERT_RETRY_ON_CONFLICT,
                    "scripted_upsert": True,
                    "upsert": dict(_KV_UPSERT_ACTION_UPSERT),
                    "script": {
                        "lang": "painless",
                        "source": _KV_UPSERT_SCRIPT_SOURCE,
                        "params": {"doc": source},
                    },
                }
                for doc_id, source in pending_upserts.items()
            ]

            # Bumped BEFORE the bulk and never conditioned on its outcome:
            # async_bulk streams chunks, so a transport error can raise with
            # earlier chunks already written, and the permanent-failure raise
            # at the end of this method follows a partially successful bulk
            # too. Over-counting costs one refresh -- what this storage did
            # unconditionally until now -- while under-counting leaves written
            # rows outside every search-based reader with nothing to retry it.
            self._write_generation += 1
            try:
                log_prefix = f"[{self.workspace}] {self.namespace} flush:"
                del_success, del_failed = await _run_chunked_async_bulk(
                    self.client,
                    delete_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_delete_records_per_batch,
                    log_prefix=log_prefix,
                    what="delete",
                    raise_on_error=False,
                )
                idx_success, idx_failed = await _run_chunked_async_bulk(
                    self.client,
                    index_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_upsert_records_per_batch,
                    log_prefix=log_prefix,
                    what="upsert",
                    raise_on_error=False,
                )
                success = del_success + idx_success
                failed = list(del_failed) + list(idx_failed)
            except OpenSearchException as e:
                logger.error(
                    f"[{self.workspace}] Error flushing KV ops "
                    f"(upserts={len(pending_upserts)}, "
                    f"deletes={len(pending_deletes)}): {e}"
                )
                # Nothing has been popped yet -- the buffer edits below are
                # the only place that happens -- so every operation replays
                # on the next flush and no reference can have been lost. Say
                # so, or a caller holding rows that name one must assume the
                # worst and discard them. See ``OpenSearchReferencesIntactError``.
                raise OpenSearchReferencesIntactError(str(e)) from e

            retryable_ids, non_retryable_ops = _extract_bulk_failed_ids(failed)
            non_retryable_ids = {op.doc_id for op in non_retryable_ops}
            # The bulk reports OpenSearch ``_id``s; the buffers are keyed by
            # KV key, which differs for a key stored under its hash.
            key_of_doc_id = {
                _kv_doc_id(key): key for key in (*pending_upserts, *pending_deletes)
            }
            retryable_ids = {
                key_of_doc_id.get(doc_id, doc_id) for doc_id in retryable_ids
            }

            # Keep ONLY retryable ops buffered for the next flush. Successful
            # ops are popped; non-retryable (permanent 4xx) ops are dropped
            # here, not retained: a permanently-unwritable op can never land,
            # so keeping it would replay-and-refail on every later flush and
            # poison every caller that shares this buffer — including direct
            # flush paths (e.g. _persist_parsed_full_docs) that never run the
            # pipeline's cleanup. The raise below (not retention) is what
            # surfaces the failure and prevents a silent PROCESSED.
            keep_ids = retryable_ids
            for doc_id in list(pending_upserts.keys()):
                if doc_id not in keep_ids:
                    pending_upserts.pop(doc_id, None)
            new_deletes: set[str] = {
                doc_id for doc_id in pending_deletes if doc_id in keep_ids
            }
            pending_deletes.clear()
            pending_deletes.update(new_deletes)
            # Every buffered operation was part of this bulk (the flush holds
            # ``_flush_lock`` throughout), so what is left now is exactly what
            # the server refused for a retryable reason.
            self._retained_ids = set(pending_upserts) | new_deletes

            if retryable_ids:
                logger.warning(
                    f"[{self.workspace}] {len(retryable_ids)} KV ops will "
                    f"retry on the next flush (transient failure)"
                )
            logger.debug(
                f"[{self.workspace}] Flushed KV ops: {success} ok, "
                f"retry={len(retryable_ids)}, permanent_fail={len(non_retryable_ids)}"
            )
            if non_retryable_ops:
                sample = non_retryable_ops[:5]
                sample_text = ", ".join(
                    f"{op.op}/{op.doc_id}/status={op.status}/{op.error}"
                    for op in sample
                )
                # A permanent (non-retryable) bulk failure means the data did
                # not land. Raise so index_done_callback surfaces it and the
                # pipeline aborts instead of marking the document PROCESSED.
                raise RuntimeError(
                    f"[{self.workspace}] {self.namespace} flush: "
                    f"{len(non_retryable_ops)} KV ops failed permanently "
                    f"(non-retryable). Sample: {sample_text}"
                )

    async def drop_pending_index_ops(self) -> None:
        """Discard buffered upserts/deletes (pipeline aborting on error)."""
        # ``_flush_lock`` is assigned in ``initialize()``. Before that the
        # instance is unreachable by any other coroutine, so there is nothing
        # to serialise against and the buffers are cleared directly; taking
        # ``async with None`` would raise AttributeError instead, on a path
        # whose callers swallow it. Mirrors ``NanoVectorDBStorage``.
        if self._flush_lock is None:
            self._pending_upserts.clear()
            self._pending_kv_deletes.clear()
            self._retained_ids.clear()
            return
        async with self._flush_lock:
            self._pending_upserts.clear()
            self._pending_kv_deletes.clear()
            self._retained_ids.clear()

    def discard_buffered_writes(self) -> int:
        """Synchronously drop every buffered upsert and delete; return how many.

        Without the flush lock, on purpose: the admin-write gate calls this
        while a cancellation is propagating and holds the pipeline ``busy``
        reservation and the admin lock, so no flush of this buffer is running.
        Clearing between two awaits is atomic on the event loop, and a flush
        suspended mid-way only ever ``pop``s ids it may no longer find.
        """
        dropped = len(self._pending_upserts) + len(self._pending_kv_deletes)
        self._pending_upserts.clear()
        self._pending_kv_deletes.clear()
        self._retained_ids.clear()
        return dropped

    async def drop_pending_upserts(self, *, cache_types: set[str] | None = None) -> int:
        """Discard buffered upserts, KEEPING the buffered deletes.

        The two sets are disjoint by construction -- ``delete`` pops any
        pending upsert for the same id before recording the tombstone -- so
        clearing one leaves the other exactly as it was.

        With ``cache_types``, only buffered rows whose key parses as
        ``{mode}:{cache_type}:{hash}`` with a named type are discarded; an
        unparseable key is kept, since this namespace's ids are cache keys and
        anything else is not what the caller asked to drop.
        """

        def _discard(pending: dict[str, Any]) -> int:
            if cache_types is None:
                dropped = len(pending)
                pending.clear()
                return dropped
            doomed = [
                doc_id for doc_id in pending if cache_key_has_type(doc_id, cache_types)
            ]
            for doc_id in doomed:
                pending.pop(doc_id, None)
            return len(doomed)

        if self._flush_lock is None:  # see drop_pending_index_ops
            return _discard(self._pending_upserts)
        async with self._flush_lock:
            return _discard(self._pending_upserts)

    async def delete_by_cache_types(self, cache_types: set[str]) -> int:
        """Buffer deletes for the matching cache rows (base contract).

        Matches rows still in this process's upsert buffer and rows on the
        server (an ids-only ``_iter_raw_docs`` scan, which refreshes first), then hands
        both to ``delete``: it drops the buffered upserts and records
        tombstones, and a tombstone for an id that never reached the server is
        a 404 the flush treats as success. Nothing is flushed here, so the
        deletes land with the caller's ordered commit, as the base docstring
        requires.

        The buffer is read BEFORE the scan, and that order is load-bearing: a
        row flushed between the two would otherwise be in neither. Read first,
        a row missing from the buffer was either flushed already, so the
        refreshed scan sees it, or written after this call began.
        """
        if self._flush_lock is None:
            raise StorageNotInitializedError("OpenSearchKVStorage")
        if not cache_types:
            return 0
        async with self._flush_lock:
            doomed = {
                doc_id
                for doc_id in self._pending_upserts
                if cache_key_has_type(doc_id, cache_types)
            }
        async for hits in self._iter_raw_docs(with_source=False):
            doomed.update(
                hit["_id"]
                for hit in hits
                if cache_key_has_type(hit["_id"], cache_types)
            )
        await self.delete(list(doomed))
        return len(doomed)

    async def has_pending_index_ops(self, *, include_deletes: bool = False) -> bool:
        """Whether buffered UPSERTS remain (retryable failures are retained).

        Deletes are excluded by default -- see the base docstring: a retained
        tombstone carries no reference to another namespace's rows. With
        ``include_deletes=True`` a retained tombstone counts too, for the
        caller that needs to know whether a delete reached the server.
        """

        def _answer() -> bool:
            if self._pending_upserts:
                return True
            return include_deletes and bool(self._pending_kv_deletes)

        if self._flush_lock is None:  # see drop_pending_index_ops
            return _answer()
        async with self._flush_lock:
            return _answer()

    async def has_retained_writes(self) -> bool:
        """Whether the latest flush kept an operation after a retryable failure.

        Unlike ``has_pending_index_ops`` this ignores operations buffered after
        that flush: no commit has tried them yet, so they are not evidence that
        a commit failed. Waits for an in-flight flush, so the answer covers
        every operation buffered before the call. Upserts and deletes both
        count -- a retained tombstone lands as late as a retained row.
        """

        def _answer() -> bool:
            return any(
                doc_id in self._pending_upserts or doc_id in self._pending_kv_deletes
                for doc_id in self._retained_ids
            )

        if self._flush_lock is None:  # see drop_pending_index_ops
            return _answer()
        async with self._flush_lock:
            return _answer()

    async def _refresh_for_search(self, *, strict: bool = False) -> None:
        """Publish prior writes to a search-based read of this index.

        Call this from every reader that goes through ``search`` / ``count``
        rather than ``mget`` by ``_id``; a GET by id consults the translog and
        is real time, so the point reads never need it. Refreshing where the
        search happens rather than at every commit is what lets
        ``index_done_callback`` skip an idle namespace, and it makes the
        guarantee STRONGER at the two sites that have it: a refresh publishes
        the index, so these readers now also see writes from processes whose
        own commits this one can know nothing about.

        Best effort by contract. A failure is logged and swallowed, leaving the
        caller the pre-refresh view -- what every one of these readers got
        unconditionally before. It must never turn a read into an error.

        ``strict=True`` is the exception, and only a scan that must not
        mistake staleness for absence may ask for it: the failure is raised
        instead. A reader whose empty result would be read as CONFIRMED empty
        -- ``_iter_raw_docs`` behind the base ``iter_rows`` contract -- cannot
        accept the pre-refresh view, because rows already durable but not yet
        in a searchable segment are indistinguishable from no rows at all, and
        the startup that reads that verdict writes a baseline from it. A
        missing index is NOT raised here even then: it is recorded, and the
        caller refuses on its own readiness check with the better message.

        It must not settle the commit path's refresh debt either: those
        counters record what this storage's own commits owe, and a best-effort
        call must not retire an obligation on their behalf.
        """
        if not self._index_ready:
            return
        try:
            await self.client.indices.refresh(index=self._index_name)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return
            if strict:
                raise StorageControlPlaneError(
                    f"[{self.workspace}] Refresh before a scan of "
                    f"{self._index_name} failed, so a scan cannot tell rows "
                    f"that are durable but not yet searchable from no rows at "
                    f"all: {e}"
                ) from e
            logger.warning(
                f"[{self.workspace}] Refresh before a search read of "
                f"{self._index_name} failed; reading a possibly stale view: {e}"
            )

    async def index_done_callback(self) -> None:
        """Flush pending KV ops, and refresh only when this storage owes one.

        Flush runs first so a previously-missing index gets recreated by
        ``_flush_pending_kv_ops`` (via ``_ensure_index_ready``) before any
        buffered writes are abandoned. The refresh is then owed exactly while
        ``_write_generation`` runs ahead of ``_refreshed_generation``, so a
        commit of an idle namespace is a full no-op rather than a broadcast
        round trip that publishes nothing of this process's.

        Three rules, and a change here must keep all three:

        * **Settle the debt only after a refresh returns.** A raise leaves the
          counters apart so the next commit retries. Clearing on a path that
          did not refresh strands written rows outside every search-based
          reader, with nothing in this process that would ever notice. The
          missing-index short-circuit below is that rule, not an exception to
          it: it returns without refreshing, so the debt stands and is paid
          once the index is back.
        * **Never gate on what THIS call's flush wrote.** The debt belongs to
          the storage, not the call: a commit with an empty buffer must still
          refresh when an earlier refresh failed. That compensation is the one
          thing the old unconditional refresh was really providing.
        * **Sample the generation before the refresh, record it after.** A
          concurrent flush that lands mid-refresh may or may not be covered by
          it, so recording the sampled value leaves the debt standing and the
          next commit refreshes again. Recording the live counter instead
          would retire a write this refresh never saw -- which is why one
          dirty bool is not enough.

        Readers that need to see writes through ``search`` refresh at their own
        call site instead (``is_empty``, ``_iter_raw_docs``); what that moves
        and what it costs is in *What the OpenSearch KV refresh actually
        protects*, ``docs/design/PurgeRecoveryContract.md``.
        """
        await self._flush_pending_kv_ops()
        owed = self._write_generation
        if not self._index_ready or owed == self._refreshed_generation:
            return
        try:
            await self.client.indices.refresh(index=self._index_name)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return
            # The flush returned, so it popped every operation that landed
            # and raised for any it dropped: reaching here proves every
            # reference this commit published is durable, and a caller must
            # not quarantine rows naming them over a visibility round trip.
            raise OpenSearchReferencesIntactError(str(e)) from e
        self._refreshed_generation = owed

    async def iter_rows(self, *, page_size: int = 200) -> AsyncIterator[dict[str, Any]]:
        """Stream every row (base contract) over a PIT scan, read-your-writes.

        The pending buffer is snapshotted under ``_flush_lock`` first, so a
        buffered upsert of this process is yielded in place of (or in
        addition to) its indexed version and a buffered delete hides its
        row, matching what ``get_by_ids`` would answer for the same ids.

        Raises ``StorageControlPlaneError`` when the index is gone -- the
        scan never ends early to signal "empty". The refusal precedes every
        row, the buffered ones included: ``_iter_raw_docs`` does not flush
        (``_refresh_for_search`` is best-effort and returns on a missing
        index), so the indexed side is unknown, and yielding the buffer alone
        would be exactly the partial listing the base contract forbids.
        """
        if self._flush_lock is None:
            raise StorageNotInitializedError("OpenSearchKVStorage")
        async with self._flush_lock:
            pending = dict(self._pending_upserts)
            deleted = set(self._pending_kv_deletes)
        seen_pending: set[str] = set()
        async for hits in self._iter_raw_docs(batch_size=max(1, int(page_size))):
            for hit in hits:
                doc_id = _kv_key_of_hit(hit)
                if doc_id is None or doc_id in deleted:
                    continue
                if doc_id in pending:
                    seen_pending.add(doc_id)
                    yield self._materialize_pending_kv_doc(doc_id, pending[doc_id])
                    continue
                data = dict(hit.get("_source") or {})
                data.pop("__mirrored_id", None)
                data["_id"] = doc_id
                data.setdefault("create_time", 0)
                data.setdefault("update_time", 0)
                yield data
        for doc_id, source in pending.items():
            if doc_id not in seen_pending and doc_id not in deleted:
                yield self._materialize_pending_kv_doc(doc_id, source)

    async def is_empty(self) -> bool:
        """Return True if the index (plus pending buffer) contains no docs.

        Buffer-aware: a pending upsert makes is_empty False immediately,
        avoiding the counterintuitive "I just upserted but is_empty
        returned True" case. Pending deletes alone are not enough to flip
        the answer because we cannot tell whether other persisted rows
        survive without flushing.

        ``count`` is search-based, so it refreshes first. The answer decides
        whether ``_migrate_chunk_tracking_storage`` runs a migration at
        startup, which makes a stale read the expensive direction here.
        """
        async with self._flush_lock:
            if self._pending_upserts:
                return False
            index_ready = self._index_ready
        if not index_ready:
            return True
        await self._refresh_for_search()
        if not self._index_ready:
            return True
        try:
            response = await self.client.count(index=self._index_name)
            return response["count"] == 0
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
            return True

    async def drop(self) -> dict[str, str]:
        """Delete the entire index, discarding pending buffers.

        Runs entirely under ``_flush_lock`` so a concurrent flush / upsert
        cannot land writes against an index that is being deleted.
        """
        async with self._flush_lock:
            # Pending writes are meaningless once the index is dropped.
            self._pending_upserts.clear()
            self._pending_kv_deletes.clear()
            try:
                try:
                    await self.client.indices.delete(index=self._index_name)
                    logger.info(f"[{self.workspace}] Dropped index: {self._index_name}")
                except NotFoundError:
                    logger.info(
                        f"[{self.workspace}] Index already missing during drop: {self._index_name}"
                    )
                self._mark_index_missing()
                return {
                    "status": "success",
                    "message": f"Index {self._index_name} dropped",
                }
            except OpenSearchException as e:
                self._mark_index_missing()
                logger.error(f"[{self.workspace}] Error dropping index: {e}")
                return {"status": "error", "message": str(e)}
            except Exception as e:
                self._mark_index_missing()
                logger.error(f"[{self.workspace}] Unexpected error dropping index: {e}")
                return {"status": "error", "message": str(e)}


@final
@dataclass
class OpenSearchDocStatusStorage(DocStatusStorage):
    """Document status storage using OpenSearch.

    Memory-bounding scheduling API (Phase 1): implements native
    ``search_after`` keyset pages sorted ``(created_at ASC, __mirrored_id
    ASC)`` — ``_id`` is not sortable in OpenSearch, so ``__mirrored_id``
    (a keyword copy of the doc id that every write path mirrors) is the
    page-sort tiebreaker, and startup guarantees every doc carries a VALUE
    for it on every cluster version (no PIT here means no ``_shard_doc``
    fallback — see ``_ensure_scheduling_tiebreaker_ready``). A missing/NULL
    ``created_at`` sorts FIRST (``"missing": "_first"``) so legacy rows stay
    reachable across page boundaries, aligning with the other backends'
    NULLS-FIRST keyset.
    Conflict-aware strict source resolution, strict batch reads and the
    operator source-conflict repair flow round out the contract.
    """

    supports_strict_point_reads: ClassVar[bool] = True

    # Bounded upper limit on the sample of conflicting doc IDs surfaced by the
    # source-conflict listing/repair APIs — never materialize the whole set.
    _CONFLICT_SAMPLE_CAP: ClassVar[int] = 32

    # ``get_doc_by_content_hash`` with an excluded id: how many of the earliest
    # holders the first live search reads, and the page size of the
    # point-in-time scan that follows when all of them are skipped rows.
    _CONTENT_HASH_PROBE_SIZE: ClassVar[int] = 8
    _CONTENT_HASH_PAGE_SIZE: ClassVar[int] = 256

    # Fields the lightweight scheduling projection needs from ``_source`` —
    # never ``chunks_list`` (see ``get_docs_by_ids``).
    _SCHEDULING_SOURCE_FIELDS: ClassVar[list[str]] = [
        "status",
        "created_at",
        "updated_at",
        "file_path",
        "track_id",
        "metadata",
    ]

    # ``__mirrored_id`` is a keyword copy of the doc id mirrored by every
    # write path: ``_id`` is not sortable, so this is the page-sort
    # tiebreaker. Included in the ensured mapping so legacy indexes gain the
    # keyword mapping for new writes; their OLD docs are backfilled from
    # ``_id`` at startup by ``_ensure_scheduling_tiebreaker_ready`` (a missing
    # VALUE means NO tiebreaker, which silently skips docs — see there).
    _SCHEDULING_FIELD_MAPPINGS: ClassVar[dict[str, dict[str, str]]] = {
        "__mirrored_id": {"type": "keyword"},
    }

    client: AsyncOpenSearch = field(default=None)
    _index_name: str = field(default="", init=False)
    _index_ready: bool = field(default=False, init=False)

    def __init__(self, namespace, global_config, embedding_func, workspace=None):
        super().__init__(
            namespace=namespace,
            workspace=workspace or "",
            global_config=global_config,
            embedding_func=embedding_func,
        )
        self.__post_init__()

    def __post_init__(self):
        validate_workspace(self.workspace)
        self.workspace, self.final_namespace, self._index_name = _build_index_name(
            self.workspace, self.namespace
        )
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_bulk_batch_limits()

    def _prepare_doc_status_data(self, doc: dict[str, Any]) -> dict[str, Any]:
        """Normalize a raw OpenSearch document to DocProcessingStatus-compatible dict."""
        data = doc.copy()
        data.pop("_id", None)
        data.pop("__mirrored_id", None)
        if "file_path" not in data:
            data["file_path"] = "no-file-path"
        data.setdefault("metadata", {})
        data.setdefault("error_msg", None)
        if "error" in data:
            if not data.get("error_msg"):
                data["error_msg"] = data.pop("error")
            else:
                data.pop("error", None)
        return data

    def _os_doc_processing_status_from_source(
        self, source: dict[str, Any]
    ) -> DocProcessingStatus:
        """Normalize a raw OpenSearch ``_source`` into a FULL DocProcessingStatus.

        Single source of the ``_source`` -> :class:`DocProcessingStatus`
        construction shared by :meth:`get_docs_by_statuses` (via
        :meth:`_search_all_docs`) and the :meth:`get_full_docs_by_ids`
        hydration path. Raises ``KeyError``/``TypeError`` on a malformed
        source (missing required fields); the caller decides strict (raise)
        vs relaxed (skip). Fields the dataclass does not declare are
        tolerated — see ``DocProcessingStatus.from_stored``.
        """
        data = self._prepare_doc_status_data(source)
        return DocProcessingStatus.from_stored(data)

    async def initialize(self):
        """Initialize client connection and create the doc-status index."""
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            await self._create_index_if_not_exists()
            self._index_ready = True
            logger.debug(
                f"[{self.workspace}] OpenSearch DocStatus storage initialized: {self._index_name}"
            )

    async def _ensure_index_ready(self):
        """Recreate the doc status index after drop before the next write."""
        if self._index_ready:
            return
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            if not self._index_ready:
                await self._create_index_if_not_exists()
                self._index_ready = True

    def _mark_index_missing(self):
        """Mark the doc status index as unavailable for subsequent read short-circuiting."""
        self._index_ready = False

    async def _create_index_if_not_exists(self):
        try:
            if not await self.client.indices.exists(index=self._index_name):
                body = {
                    "mappings": {
                        "dynamic": True,
                        "_meta": _workspace_index_meta(
                            self.workspace, self.final_namespace
                        ),
                        "properties": {
                            "__mirrored_id": {"type": "keyword"},
                            "status": {"type": "keyword"},
                            "file_path": {"type": "keyword"},
                            "track_id": {"type": "keyword"},
                            "content_hash": {"type": "keyword"},
                            "created_at": {"type": "date"},
                            "updated_at": {"type": "date"},
                        },
                    },
                    "settings": {
                        "index": {
                            "number_of_shards": _get_index_number_of_shards(),
                            "number_of_replicas": _get_index_number_of_replicas(),
                        },
                    },
                }
                await self.client.indices.create(index=self._index_name, body=body)
                logger.info(
                    f"[{self.workspace}] Created doc status index: {self._index_name}"
                )
            else:
                # Ownership before any mapping mutation: never touch an index
                # that turns out to belong to a different workspace. The
                # trailing claim below still covers the freshly-created and
                # lost-the-create-race paths.
                await _claim_index_for_workspace(
                    self.client,
                    self._index_name,
                    self.workspace,
                    self.final_namespace,
                )
                await self._ensure_content_hash_mapping()
                await self._ensure_scheduling_fields_mapping()
                # Unconditional for every pre-existing index. Gating this on
                # "we just added the mapping" was wrong: the mapping present
                # does NOT imply the values are present. A snapshot restore, a
                # hand-added mapping, an external writer — and, worst, THIS
                # migration itself: put_mapping lands before the backfill, so a
                # crash or a raise in between leaves the mapping present with
                # values missing, and the next startup would then skip the audit
                # forever. The audit is one `_count` on a healthy index (see
                # _ensure_scheduling_tiebreaker_ready), which is the right price
                # for an invariant whose violation silently drops documents from
                # every sweep.
                await self._ensure_scheduling_tiebreaker_ready()
        except RequestError as e:
            if "resource_already_exists_exception" not in str(e):
                raise
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error creating doc status index: {e}")
            raise

        # Verify the index we just created (or attached to) is ours. The
        # workspace-to-index-name mapping is lossy, so a differently-named
        # workspace can resolve to this same index -- fail fast instead of
        # silently sharing its data.
        await _claim_index_for_workspace(
            self.client, self._index_name, self.workspace, self.final_namespace
        )

    async def _ensure_content_hash_mapping(self) -> None:
        """Add the content_hash keyword mapping to a pre-existing doc status index.

        Indices created by older LightRAG releases lack content_hash entirely.
        put_mapping is idempotent for new fields, so this is safe to call every
        startup; we only fail loudly when the cluster reports a mapping conflict
        (which would indicate dynamic mapping already coerced content_hash to a
        different type).
        """
        try:
            mapping = await self.client.indices.get_mapping(index=self._index_name)
        except OpenSearchException:
            return
        props = (
            mapping.get(self._index_name, {}).get("mappings", {}).get("properties", {})
        )
        if "content_hash" in props:
            return
        try:
            await self.client.indices.put_mapping(
                index=self._index_name,
                body={"properties": {"content_hash": {"type": "keyword"}}},
            )
            logger.info(
                f"[{self.workspace}] Added content_hash keyword mapping to {self._index_name}"
            )
        except OpenSearchException as e:
            logger.warning(
                f"[{self.workspace}] Failed to add content_hash mapping to "
                f"{self._index_name}: {e}"
            )

    async def _ensure_scheduling_fields_mapping(self) -> set[str]:
        """Ensure the ``__mirrored_id`` keyword mapping on a pre-existing index.

        Same idempotent put_mapping pattern as ``_ensure_content_hash_mapping``
        (new fields only — existing indexes need nothing else for new docs).
        The mapping alone is NOT sufficient: legacy docs predating the field
        still lack the VALUE, which
        :meth:`_ensure_scheduling_tiebreaker_ready` repairs — unconditionally,
        because this method landing the mapping is not evidence about the values
        (not even when it just added it: it returns before the backfill runs). A
        put failure is logged rather than raised here — the readiness check that
        follows is the one that fails startup.

        Returns the field names that were absent, for callers that want to log
        the migration; it is NOT a licence to skip the value audit.
        """
        try:
            mapping = await self.client.indices.get_mapping(index=self._index_name)
        except OpenSearchException:
            return set()
        props = (
            mapping.get(self._index_name, {}).get("mappings", {}).get("properties", {})
        )
        missing = {
            name: spec
            for name, spec in self._SCHEDULING_FIELD_MAPPINGS.items()
            if name not in props
        }
        if not missing:
            return set()
        try:
            await self.client.indices.put_mapping(
                index=self._index_name,
                body={"properties": missing},
            )
            logger.info(
                f"[{self.workspace}] Added scheduling field mappings "
                f"{sorted(missing)} to {self._index_name}"
            )
        except OpenSearchException as e:
            logger.warning(
                f"[{self.workspace}] Failed to add scheduling field mappings to "
                f"{self._index_name}: {e}"
            )
        return set(missing)

    async def _count_docs_missing_mirrored_id(self) -> int:
        """Count docs with no ``__mirrored_id`` VALUE (not just no mapping)."""
        response = await self.client.count(
            index=self._index_name,
            body={
                "query": {"bool": {"must_not": {"exists": {"field": "__mirrored_id"}}}}
            },
        )
        count = response.get("count")
        if not isinstance(count, int):
            raise RuntimeError(
                f"OpenSearch _count returned a malformed response while auditing "
                f"'__mirrored_id' coverage on '{self._index_name}': {response!r}"
            )
        return count

    async def _ensure_scheduling_tiebreaker_ready(self) -> None:
        """Guarantee every doc carries a ``__mirrored_id`` VALUE, or fail startup.

        The scheduling page (:meth:`get_docs_by_statuses_page`) is a PLAIN
        ``search_after`` keyset with NO point-in-time, so ``_shard_doc`` — the
        implicit tiebreaker that makes PIT pagination safe on OpenSearch >=
        3.3.0 — is not available to it. ``__mirrored_id`` is therefore the ONLY
        tiebreaker, on every cluster version, and a doc missing its VALUE has no
        tiebreaker at all: ``search_after`` excludes sort values EQUAL to the
        cursor, so once a page boundary lands on such a doc, every other doc
        sharing its ``created_at`` (common for bulk ingest, which stamps the
        same millisecond) is silently SKIPPED and never scheduled.

        Restore-then-serve (never serve a broken invariant): add the mapping,
        backfill the missing values server-side with one bounded
        ``_update_by_query``, then VERIFY coverage and raise if anything
        remains. Verifying the outcome rather than trusting the script also
        means a cluster that refuses ``ctx._id`` fails loudly instead of
        leaving a silently lossy sweep. Idempotent and cheap in steady state:
        indexes written by current code match zero docs, so this costs one
        ``_count``.
        """
        missing = await self._count_docs_missing_mirrored_id()
        if missing == 0:
            return
        logger.warning(
            f"[{self.workspace}] {missing} doc(s) in '{self._index_name}' predate "
            f"the '__mirrored_id' page-sort tiebreaker; backfilling from _id "
            f"before serving scheduling pages"
        )
        await self.client.update_by_query(
            index=self._index_name,
            body={
                "query": {"bool": {"must_not": {"exists": {"field": "__mirrored_id"}}}},
                "script": {
                    "source": "ctx._source.__mirrored_id = ctx._id",
                    "lang": "painless",
                },
                # Concurrent writers may bump versions mid-backfill; those docs
                # already carry the field, so proceeding is correct and the
                # verification below is what actually decides.
                "conflicts": "proceed",
            },
            refresh=True,
        )
        remaining = await self._count_docs_missing_mirrored_id()
        if remaining:
            raise RuntimeError(
                f"Index '{self._index_name}' still has {remaining} doc(s) without a "
                f"'__mirrored_id' value after the backfill. Bounded scheduling "
                f"pages cannot be served safely: documents sharing a 'created_at' "
                f"would be silently skipped by the sweep. Reindex the data, then "
                f"restart."
            )
        logger.info(
            f"[{self.workspace}] Backfilled '__mirrored_id' for {missing} legacy "
            f"doc(s) in '{self._index_name}'"
        )

    async def finalize(self):
        """Release the OpenSearch client connection."""
        if self.client is not None:
            await ClientManager.release_client(self.client)
            self.client = None

    async def get_by_id(self, id: str) -> Union[dict[str, Any], None]:
        """Get a document status record by ID."""
        if not self._index_ready:
            return None
        try:
            response = await _mget_optional_doc(self.client, self._index_name, id)
            if response is None:
                return None
            doc = response["_source"]
            doc["_id"] = response["_id"]
            return doc
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return None
            logger.error(f"[{self.workspace}] Error getting doc status {id}: {e}")
            return None

    async def get_by_id_strict(self, id: str) -> Union[dict[str, Any], None]:
        """Point read with complete-or-raise semantics (base contract).

        Unlike ``get_by_id`` (best-effort: errors and a not-ready index read
        as a miss), ``None`` here is only returned on a healthy mget miss —
        ``_index_ready=False``, a live missing-index error and any transport
        or item-level error RAISE because absence cannot be positively
        confirmed in those states.
        """
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot confirm absence of '{id}' (strict point "
                f"read)"
            )
        try:
            response = await _mget_optional_doc(self.client, self._index_name, id)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing; cannot confirm absence of '{id}' "
                    f"(strict point read)"
                ) from e
            logger.error(
                f"[{self.workspace}] Error strictly getting doc status {id}: {e}"
            )
            raise
        if response is None:
            return None
        doc = response["_source"]
        doc["_id"] = response["_id"]
        return doc

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple document status records by IDs."""
        if not self._index_ready:
            return [None] * len(ids)
        try:
            response = await self.client.mget(index=self._index_name, body={"ids": ids})
            docs = response.get("docs")
            if not isinstance(docs, list) or len(docs) != len(ids):
                raise RuntimeError(
                    f"[{self.workspace}] OpenSearch mget returned "
                    f"{len(docs) if isinstance(docs, list) else 'no'} items "
                    f"for {len(ids)} requested ids"
                )
            # OpenSearch preserves request order; _interpret_mget_item verifies
            # each _id and raises on an item-level error rather than reading it
            # as absent.
            doc_map = {}
            for requested_id, item in zip(ids, docs):
                interpreted = _interpret_mget_item(item, requested_id)
                if interpreted is None:
                    continue
                data = interpreted["_source"]
                data["_id"] = interpreted["_id"]
                doc_map[requested_id] = data
            return [doc_map.get(id) for id in ids]
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return [None] * len(ids)
            # Scheduling-safe: a whole-call transport error is NOT "every id is
            # absent" -- see OpenSearchKVStorage.get_by_ids for the same contract.
            logger.error(f"[{self.workspace}] Error getting doc statuses: {e}")
            raise

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Return the subset of keys that do not exist in storage."""
        if not self._index_ready:
            return keys
        to_check = list(keys)
        try:
            response = await self.client.mget(
                index=self._index_name, body={"ids": to_check}, _source=False
            )
            docs = response.get("docs")
            if not isinstance(docs, list) or len(docs) != len(to_check):
                raise RuntimeError(
                    f"[{self.workspace}] OpenSearch mget returned "
                    f"{len(docs) if isinstance(docs, list) else 'no'} items "
                    f"for {len(to_check)} requested ids"
                )
            # A per-item shard error is NOT "absent": raise instead of letting
            # an existing doc_id fall into the "missing" set, which the enqueue
            # dedup (pipeline filter_keys) would then re-ingest.
            existing_ids = {
                requested_id
                for requested_id, item in zip(to_check, docs)
                if _interpret_mget_item(item, requested_id, require_source=False)
                is not None
            }
            return keys - existing_ids
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return keys
            # Scheduling-safe: a whole-call transport error is NOT "every id is
            # new". This is the FIRST-layer enqueue dedup (pipeline.py:757) — a
            # fail-open reports existing docs as new, overwrites them to PENDING
            # and re-schedules them. Raise so enqueue aborts before any upsert.
            # (missing-index above is a genuine confirmed-empty index.)
            logger.error(f"[{self.workspace}] Error filtering keys: {e}")
            raise

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Insert or update document status records."""
        if not data:
            return
        await self._ensure_index_ready()
        logger.debug(f"[{self.workspace}] Upserting {len(data)} doc statuses")
        actions = []
        for i, (k, v) in enumerate(data.items(), start=1):
            v.setdefault("chunks_list", [])
            source = {fk: fv for fk, fv in v.items() if fk != "_id"}
            source["__mirrored_id"] = k
            actions.append(
                {
                    "_op_type": "index",
                    "_index": self._index_name,
                    "_id": k,
                    "_source": source,
                }
            )
            await _cooperative_yield(i)
        try:
            # DocStatus needs refresh="wait_for" because get_docs_by_statuses
            # (search-based) is called immediately after enqueue upserts.
            _, failed = await _run_chunked_async_bulk(
                self.client,
                actions,
                max_payload_bytes=self._max_upsert_payload_bytes,
                max_records_per_batch=self._max_upsert_records_per_batch,
                log_prefix=f"[{self.workspace}] {self.namespace} upsert:",
                what="doc-status upsert",
                raise_on_error=False,
                refresh="wait_for",
            )
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error upserting doc statuses: {e}")
            # Surface the failure instead of returning as if the status write
            # succeeded — a silently-lost doc-status row corrupts pipeline
            # bookkeeping (a doc could never be recorded FAILED/PROCESSED).
            raise
        retryable_ids, non_retryable_ops = _extract_bulk_failed_ids(failed)
        if retryable_ids or non_retryable_ops:
            retryable_sample = ", ".join(sorted(retryable_ids)[:5])
            permanent_sample = ", ".join(
                f"{op.op}/{op.doc_id}/status={op.status}/{op.error}"
                for op in non_retryable_ops[:5]
            )
            raise RuntimeError(
                f"[{self.workspace}] {self.namespace} upsert: "
                f"{len(retryable_ids)} retryable and "
                f"{len(non_retryable_ops)} non-retryable doc-status ops failed. "
                f"Retryable sample: {retryable_sample}; "
                f"Permanent sample: {permanent_sample}"
            )

    async def get_status_counts(self) -> dict[str, int]:
        """Get document counts grouped by status.

        A missing index is a legitimately empty result (``{}``). Any other
        search failure raises: ``{}`` would read as "no documents" to every
        caller (the status-count routes, ``/metrics``), as it does on the
        other backends, which raise too.
        """
        if not self._index_ready:
            return {}
        try:
            body = {
                "size": 0,
                "aggs": {"status_counts": {"terms": {"field": "status", "size": 100}}},
            }
            response = await self.client.search(index=self._index_name, body=body)
            return {
                bucket["key"]: bucket["doc_count"]
                for bucket in response["aggregations"]["status_counts"]["buckets"]
            }
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return {}
            logger.error(f"[{self.workspace}] Error getting status counts: {e}")
            raise

    async def _search_all_docs(
        self, query: dict, strict: bool = False
    ) -> dict[str, DocProcessingStatus]:
        """Fetch all documents matching a query using PIT + search_after.

        ``strict=True`` is the complete-or-raise scheduling contract: a PIT
        creation failure, ANY page failure and ANY hit that cannot be parsed
        into :class:`DocProcessingStatus` propagate instead of degrading to a
        partial result — the pipeline supervisor has already consumed its
        wake-up signal when it calls this, so a silent partial read would
        strand the missed documents.  A missing index is a legitimately empty
        (complete) result in both modes, and PIT deletion stays best-effort —
        it does not affect the completeness of an already-collected result.
        """
        if not self._index_ready:
            return {}
        result = {}
        batch_size = 10000
        try:
            pit = await self.client.create_pit(
                index=self._index_name, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": query,
                        "size": batch_size,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_field("__mirrored_id"),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    for hit in hits:
                        try:
                            result[hit["_id"]] = (
                                self._os_doc_processing_status_from_source(
                                    hit["_source"]
                                )
                            )
                        except (KeyError, TypeError) as e:
                            logger.error(
                                f"[{self.workspace}] Error parsing doc {hit['_id']}: {e}"
                            )
                            if strict:
                                raise
                    search_after = hits[-1]["sort"]
                    if len(hits) < batch_size:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return {}
            logger.error(f"[{self.workspace}] Error fetching docs: {e}")
            if strict:
                raise
        return result

    async def get_docs_by_statuses(
        self, statuses: list[DocStatus], strict: bool = False
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents matching any of the given statuses in a single query.

        Uses OpenSearch's terms query (multi-value equivalent of term) to fetch
        all matching statuses in one PIT + search_after pass instead of one
        full scan per status.  ``strict=True`` = complete-or-raise (see
        :meth:`_search_all_docs`).
        """
        if not statuses:
            return {}
        status_values = [s.value for s in statuses]
        return await self._search_all_docs(
            {"terms": {"status": status_values}}, strict=strict
        )

    async def get_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents matching a specific track ID."""
        return await self._search_all_docs({"term": {"track_id": track_id}})

    async def get_docs_paginated(
        self,
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
        page: int = 1,
        page_size: int = 50,
        sort_field: str = "updated_at",
        sort_direction: str = "desc",
    ) -> tuple[list[tuple[str, DocProcessingStatus]], int]:
        """Get documents with pagination using PIT + search_after."""
        if not self._index_ready:
            return [], 0
        status_filter_values = self.resolve_status_filter_values(
            status_filter=status_filter,
            status_filters=status_filters,
        )
        page = max(1, page)
        page_size = max(10, min(200, page_size))
        # Sorting on ``_id`` fails once ``indices.id_field_data.enabled`` is off
        # (and the result here would be an empty page); every row carries the
        # id in the ``__mirrored_id`` keyword, which is unique and sortable.
        if sort_field == "id":
            sort_field = "__mirrored_id"
        if sort_field not in ("created_at", "updated_at", "__mirrored_id", "file_path"):
            sort_field = "updated_at"
        sort_order = "asc" if sort_direction.lower() == "asc" else "desc"

        query = {"match_all": {}}
        if status_filter_values is not None:
            if len(status_filter_values) == 1:
                query = {"term": {"status": next(iter(status_filter_values))}}
            else:
                query = {"terms": {"status": sorted(status_filter_values)}}

        skip_count = (page - 1) * page_size

        try:
            count_resp = await self.client.count(
                index=self._index_name, body={"query": query}
            )
            total_count = count_resp.get("count", 0)
            if total_count == 0 or skip_count >= total_count:
                return [], total_count

            sort_clause = [{sort_field: {"order": sort_order}}]
            if sort_field != "__mirrored_id":
                sort_clause += _pit_sort_with_field("__mirrored_id")

            pit = await self.client.create_pit(
                index=self._index_name, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                skipped = 0
                while skipped < skip_count:
                    batch = min(page_size, skip_count - skipped)
                    body = {
                        "query": query,
                        "sort": sort_clause,
                        "size": batch,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                    }
                    if search_after:
                        body["search_after"] = search_after
                    resp = await self.client.search(body=body)
                    hits = resp["hits"]["hits"]
                    if not hits:
                        return [], total_count
                    search_after = hits[-1]["sort"]
                    skipped += len(hits)

                body = {
                    "query": query,
                    "sort": sort_clause,
                    "size": page_size,
                    "pit": {"id": pit_id, "keep_alive": "1m"},
                }
                if search_after:
                    body["search_after"] = search_after
                response = await self.client.search(body=body)
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass

            documents = []
            for hit in response["hits"]["hits"]:
                try:
                    data = self._prepare_doc_status_data(hit["_source"])
                    documents.append(
                        (hit["_id"], DocProcessingStatus.from_stored(data))
                    )
                except (KeyError, TypeError) as e:
                    logger.error(
                        f"[{self.workspace}] Error parsing doc {hit['_id']}: {e}"
                    )
            return documents, total_count
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return [], 0
            logger.error(f"[{self.workspace}] Error in paginated query: {e}")
            return [], 0

    async def get_all_status_counts(self) -> dict[str, int]:
        """Get document counts for all statuses including an 'all' total.

        Same failure contract as :meth:`get_status_counts`: ``{}`` only for a
        missing index, any other search failure raises.
        """
        counts = await self.get_status_counts()
        if not counts and not self._index_ready:
            return {}
        counts["all"] = sum(counts.values())
        return counts

    async def get_doc_by_file_path(self, file_path: str) -> Union[dict[str, Any], None]:
        """Find a document status record by its file_path field."""
        if not self._index_ready:
            return None
        try:
            body = {"query": {"term": {"file_path": file_path}}, "size": 1}
            response = await self.client.search(index=self._index_name, body=body)
            hits = response["hits"]["hits"]
            if hits:
                doc = hits[0]["_source"]
                doc["_id"] = hits[0]["_id"]
                return doc
            return None
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return None
            logger.error(f"[{self.workspace}] Error getting doc by file_path: {e}")
            return None

    @staticmethod
    def _primary_basename_query(basename: str) -> dict[str, Any]:
        """Exact basename match restricted to the PRIMARY row.

        ``file_path`` is one-to-many (duplicate-attempt ``dup-*`` rows keep
        the same canonical basename); ``metadata.is_duplicate == true`` rows
        are excluded so identity checks / dedup always see the document,
        never a duplicate marker. Legacy rows without the field are not
        excluded (``must_not term`` matches nothing on a missing field).
        """
        return {
            "query": {
                "bool": {
                    "filter": [{"term": {"file_path": basename}}],
                    "must_not": [{"term": {"metadata.is_duplicate": True}}],
                }
            },
            "size": 1,
        }

    async def get_doc_by_file_basename(
        self, basename: str
    ) -> Union[tuple[str, dict[str, Any]], None]:
        """Find the PRIMARY record whose canonical basename matches.

        The caller is responsible for passing an already-canonical basename;
        stored ``file_path`` values are canonicalized by the business layer, so
        this lookup performs an exact term query against the file_path keyword
        field, restricted to the primary (``metadata.is_duplicate != true``)
        row. Legacy best-effort semantics: errors are swallowed and read as a
        miss — dedup/identity callers that need fail-closed, conflict-aware
        confirmation use :meth:`resolve_doc_source_strict`.
        """
        if not basename:
            return None
        if basename == "unknown_source":
            return None
        if not self._index_ready:
            return None
        try:
            body = self._primary_basename_query(basename)
            response = await self.client.search(index=self._index_name, body=body)
            hits = response["hits"]["hits"]
            if not hits:
                return None
            hit = hits[0]
            doc = hit["_source"]
            return hit["_id"], doc
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return None
            logger.error(f"[{self.workspace}] Error getting doc by file_basename: {e}")
            return None

    async def resolve_doc_source_strict(
        self, canonical_source_key: str
    ) -> SourceResolution:
        """Typed, conflict-aware source resolution (base contract).

        Queries PRIMARY (``metadata.is_duplicate != true``) rows for the
        canonical basename with ``size: 2`` to distinguish
        Absent/Unique/Conflict without materializing the whole set; a
        ``SourceConflict`` then runs the cheap ``_count`` API for the exact
        candidate count. ``_index_ready=False`` and a live missing-index
        error raise ``StorageControlPlaneError`` (never ``SourceAbsent``) —
        scan/enqueue treat Absent as "confirmed new", so a swallowed failure
        would mint duplicate rows. Other transport errors propagate.
        """
        if not canonical_source_key or canonical_source_key == "unknown_source":
            return SourceAbsent()
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot resolve source '{canonical_source_key}' "
                f"(strict source resolution)"
            )
        query = self._primary_basename_query(canonical_source_key)["query"]
        body = {
            "query": query,
            "sort": [{"__mirrored_id": {"order": "asc"}}],
            "size": 2,
        }
        try:
            response = await self.client.search(index=self._index_name, body=body)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing; cannot resolve source "
                    f"'{canonical_source_key}' (strict source resolution)"
                ) from e
            logger.error(
                f"[{self.workspace}] Error resolving doc source "
                f"'{canonical_source_key}': {e}"
            )
            raise
        hits = response["hits"]["hits"]
        if not hits:
            return SourceAbsent()
        if len(hits) == 1:
            hit = hits[0]
            return SourceUnique(
                doc_id=hit["_id"],
                doc=self._scheduling_record_from_hit(hit, strict=True),
            )
        # >=2 primary candidates: exact count via the cheap _count API.
        try:
            count_resp = await self.client.count(
                index=self._index_name, body={"query": query}
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing while counting source conflict "
                    f"'{canonical_source_key}' (strict source resolution)"
                ) from e
            logger.error(
                f"[{self.workspace}] Error counting source conflict "
                f"'{canonical_source_key}': {e}"
            )
            raise
        count = count_resp.get("count")
        candidate_count = count if isinstance(count, int) else None
        sample_doc_ids = tuple(sorted(hit["_id"] for hit in hits[:2]))
        return SourceConflict(
            candidate_count=candidate_count,
            sample_doc_ids=sample_doc_ids,
        )

    async def get_doc_by_content_hash(
        self, content_hash: str, *, exclude_doc_id: str | None = None
    ) -> Union[tuple[str, dict[str, Any]], None]:
        """Find an existing record whose content_hash field matches.

        Uses the content_hash keyword mapping created by
        ``_create_index_if_not_exists`` / ``_ensure_content_hash_mapping``.
        Empty values short-circuit so legacy rows without the field cannot
        accidentally match via type coercion. Read duplicate metadata from
        ``_source``, never through a term query: its string fields are
        dynamically mapped (``text`` plus ``.keyword``), so a term on the bare
        path can match nothing and fail open. Page through matching hits in a
        single point-in-time view if the initial probe contains only markers
        and cannot establish absence
        (``docs/design/ContentHashHolderSelection.md``).

        Fail-closed, three-state (the distinction the dedup callers need):
        a match → the row; a completed query with no hits → ``None`` (CONFIRMED
        no other holder); an index that is not ready or has vanished, or any
        transport error → raise. ``None`` drives destructive action — the
        callers enqueue the document and ingest its content — so a swallowed
        failure would mint duplicate rows and duplicate graph contributions.

        Sorted ``(created_at ASC, __mirrored_id ASC)`` so "earliest other
        holder" in the base contract is real rather than whatever order the
        shards happen to return; every row carries a ``__mirrored_id`` value
        (guaranteed at startup, see ``_ensure_scheduling_tiebreaker_ready``).
        """
        if not content_hash:
            return None
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot confirm whether content_hash "
                f"'{content_hash}' has another holder"
            )
        pit_id = None
        try:
            if exclude_doc_id is not None:
                query: dict[str, Any] = {
                    "bool": {
                        "must": [{"term": {"content_hash": content_hash}}],
                        "must_not": [{"ids": {"values": [exclude_doc_id]}}],
                    }
                }
            else:
                query = {"term": {"content_hash": content_hash}}
            body = {
                "query": query,
                "sort": [
                    {"created_at": {"order": "asc", "missing": "_first"}},
                    {"__mirrored_id": {"order": "asc"}},
                ],
                "size": self._CONTENT_HASH_PROBE_SIZE
                if exclude_doc_id is not None
                else 1,
            }
            while True:
                response = await self.client.search(
                    index=None if pit_id else self._index_name,
                    body=body,
                    allow_partial_search_results=False,
                )
                if pit_id:
                    pit_id = response.get("pit_id", pit_id)
                if response.get("timed_out"):
                    raise StorageControlPlaneError(
                        f"[{self.workspace}] search for content_hash "
                        f"'{content_hash}' timed out; cannot confirm whether it "
                        f"has another holder"
                    )
                hits = response["hits"]["hits"]
                for hit in hits:
                    if not self._skip_hash_marker(hit["_source"], exclude_doc_id):
                        return hit["_id"], hit["_source"]
                if len(hits) < body["size"]:
                    return None
                if pit_id is None:
                    # Restart at the beginning of the snapshot. A holder may
                    # have acquired this hash before the live probe's cursor.
                    pit = await self.client.create_pit(
                        index=self._index_name,
                        params={
                            "keep_alive": "1m",
                            "allow_partial_pit_creation": "false",
                        },
                    )
                    pit_id = pit["pit_id"]
                    body = {**body, "size": self._CONTENT_HASH_PAGE_SIZE}
                else:
                    body = {**body, "search_after": hits[-1]["sort"]}
                body["pit"] = {"id": pit_id, "keep_alive": "1m"}
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"vanished; cannot confirm whether content_hash "
                    f"'{content_hash}' has another holder"
                ) from e
            logger.error(f"[{self.workspace}] Error getting doc by content_hash: {e}")
            raise
        finally:
            if pit_id:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except OpenSearchException as e:
                    logger.warning(
                        f"[{self.workspace}] Could not close content hash PIT: {e}"
                    )

    # ------------------------------------------------------------------
    # Memory-bounding scheduling API (Phase 1)
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_page_cursor(opaque: str) -> list[Any]:
        """Decode an opaque page cursor back into ``search_after`` values.

        The cursor is ``json.dumps(hits[-1]["sort"])`` — the last hit's sort
        values verbatim, i.e. ``[created_at sort value, __mirrored_id]``.
        Anything that does not decode to that two-element list is a corrupt
        continuation token: raise a control-plane error instead of silently
        restarting (or worse, mis-positioning) the sweep.
        """
        try:
            decoded = json.loads(opaque)
        except (TypeError, ValueError) as e:
            raise StorageControlPlaneError(
                f"Malformed scheduling cursor for OpenSearchDocStatusStorage: {e}"
            ) from e
        if not isinstance(decoded, list) or len(decoded) != 2:
            raise StorageControlPlaneError(
                "Malformed scheduling cursor for OpenSearchDocStatusStorage: "
                f"expected a 2-element sort-values list, got {decoded!r}"
            )
        return decoded

    @staticmethod
    def _build_scheduling_page_query(status_values: list[str]) -> dict[str, Any]:
        """Server-side page query: a status terms filter over the sweep set."""
        return {"terms": {"status": sorted(status_values)}}

    def _scheduling_record_from_hit(
        self, hit: dict[str, Any], *, strict: bool
    ) -> DocSchedulingRecord | None:
        """Project one search hit; strict raises on unusable rows, relaxed
        returns None (the row still counts as consumed — the cursor is the
        last HIT's sort values, so skipped hits never re-appear)."""
        doc_id = hit.get("_id")
        source = hit.get("_source")
        try:
            if not isinstance(doc_id, str) or not isinstance(source, dict):
                raise TypeError("malformed search hit")
            status = DocStatus(str(source["status"]))
            created_at = source["created_at"]
            updated_at = source.get("updated_at", created_at)
            if not isinstance(created_at, str) or not isinstance(updated_at, str):
                raise TypeError("created_at/updated_at must be strings")
            metadata = source.get("metadata")
            return DocSchedulingRecord(
                id=doc_id,
                status=status,
                created_at=created_at,
                updated_at=updated_at,
                file_path=source.get("file_path") or "no-file-path",
                track_id=source.get("track_id"),
                has_custom_chunk_journal=isinstance(metadata, dict)
                and isinstance(metadata.get(CUSTOM_CHUNK_PATCH_METADATA_KEY), dict),
            )
        except (KeyError, TypeError, ValueError) as e:
            logger.error(f"[{self.workspace}] Unusable scheduling row {doc_id}: {e}")
            if strict:
                raise
            return None

    async def get_docs_by_statuses_page(
        self,
        statuses: list[DocStatus],
        *,
        limit: int,
        position: CursorPosition = CURSOR_START,
        strict: bool = False,
    ) -> DocStatusPage:
        """Bounded keyset page via native ``search_after`` (base contract).

        Sort is ``(created_at ASC, __mirrored_id ASC)`` — ``_id`` is not
        sortable in OpenSearch, so the id is tie-broken on the keyword field
        every write path mirrors it into. The ``created_at`` sort carries
        ``"missing": "_first"`` so rows lacking the field sort FIRST (an
        empty bucket) and stay reachable across page boundaries — aligning
        with the other backends' NULLS-FIRST keyset rather than OpenSearch's
        ``_last`` default. Plain ``search_after`` (NO point-in-time): the
        contract is live-view across requests, not a snapshot. Filtering (a
        status terms clause) is fully server-side, so every hit is consumed
        by construction and ``returned < limit`` proves exhaustion
        (CURSOR_END); a full page continues with
        ``CursorAfter(json.dumps(hits[-1]["sort"]))`` — the last hit's sort
        values are the natural consumed frontier (they cover hits skipped as
        unusable in relaxed mode, too).

        Strict/failure semantics: a lost index — whether already known
        (``_index_ready=False``) or discovered live (``index_not_found``) —
        raises under ``strict``; both mean the same thing (the index is gone,
        so the sweep cannot be confirmed complete) and must not differ merely
        by which call noticed first. An empty terminal page would be read as
        "no work left", stranding every document. A legitimate ``drop()``
        already clears ``_index_ready``, so reaching the live branch means the
        index vanished from under us. Relaxed mode keeps the best-effort empty
        terminal page. Transport errors raise WITHOUT returning partial docs or
        a new cursor; ``strict`` additionally turns unusable-row skips into
        raises.
        """
        if limit <= 0:
            raise ValueError(f"page limit must be positive, got {limit}")
        if not statuses or position is CURSOR_END:
            return DocStatusPage(docs={}, next_position=CURSOR_END)
        if not self._index_ready:
            if strict:
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"is not ready; cannot serve a complete scheduling page"
                )
            return DocStatusPage(docs={}, next_position=CURSOR_END)
        search_after: list[Any] | None = None
        if isinstance(position, CursorAfter):
            search_after = self._decode_page_cursor(position.opaque)
        body: dict[str, Any] = {
            "query": self._build_scheduling_page_query([s.value for s in statuses]),
            "sort": [
                {"created_at": {"order": "asc", "missing": "_first"}},
                {"__mirrored_id": {"order": "asc"}},
            ],
            "size": limit,
        }
        if search_after is not None:
            body["search_after"] = search_after
        try:
            response = await self.client.search(index=self._index_name, body=body)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                if strict:
                    raise StorageControlPlaneError(
                        f"[{self.workspace}] doc status index "
                        f"'{self._index_name}' vanished mid-sweep; cannot "
                        f"serve a complete scheduling page"
                    ) from e
                return DocStatusPage(docs={}, next_position=CURSOR_END)
            # Complete-or-raise in BOTH modes: a partial page + advanced
            # cursor would silently strand the missed documents.
            logger.error(f"[{self.workspace}] Scheduling page query failed: {e}")
            raise
        hits = response["hits"]["hits"]
        docs: dict[str, DocSchedulingRecord] = {}
        for hit in hits:
            record = self._scheduling_record_from_hit(hit, strict=strict)
            if record is None:
                continue  # relaxed skip is still consumed (see cursor note)
            docs[record.id] = record
        if len(hits) < limit:
            return DocStatusPage(docs=docs, next_position=CURSOR_END)
        return DocStatusPage(
            docs=docs,
            next_position=CursorAfter(json.dumps(hits[-1]["sort"])),
        )

    async def count_docs_by_statuses(
        self, statuses: list[DocStatus], *, strict: bool = True
    ) -> int:
        """Fail-closed status count via the ``_count`` API (base contract).

        Always accurate-or-raise regardless of ``strict`` — admission control
        must never read an error as "capacity available". A lost index raises
        whether it was already known (``_index_ready=False``) or discovered
        live (``index_not_found``): returning ``0`` for the live case would
        make the FIRST call after an external drop report full capacity and
        only later calls fail closed. A legitimate ``drop()`` already clears
        ``_index_ready``, so the live branch means the index vanished from
        under us.
        """
        if not statuses:
            return 0
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot produce an accurate status count"
            )
        body = {"query": {"terms": {"status": sorted({s.value for s in statuses})}}}
        try:
            response = await self.client.count(index=self._index_name, body=body)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"vanished; cannot produce an accurate status count"
                ) from e
            logger.error(f"[{self.workspace}] Error counting doc statuses: {e}")
            raise
        count = response.get("count")
        if not isinstance(count, int):
            raise StorageControlPlaneError(
                f"[{self.workspace}] OpenSearch _count returned a malformed "
                f"response for {self.namespace}: {response!r}"
            )
        return count

    async def update_doc_status_fields(
        self,
        doc_id: str,
        fields: dict[str, Any],
        *,
        missing_ok: bool = False,
    ) -> None:
        """Targeted partial update via the ``_update`` doc-merge API.

        No read-modify-write: untouched fields (including a huge
        ``chunks_list``) never travel through memory. ``refresh="wait_for"``
        matches the visibility of the bulk upsert path (search-based readers
        may query immediately after). This class keeps no pending buffer for
        doc-status writes, so the update is immediately authoritative.
        """
        if "created_at" in fields:
            raise ValueError(
                "created_at is an immutable scheduling sort key and cannot "
                "be changed via update_doc_status_fields"
            )
        await self._ensure_index_ready()
        try:
            await self.client.update(
                index=self._index_name,
                id=doc_id,
                body={"doc": fields},
                refresh="wait_for",
            )
        except NotFoundError as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing while updating '{doc_id}'"
                ) from e
            if missing_ok:
                return
            raise StorageRecordNotFoundError(doc_id) from e
        except OpenSearchException as e:
            logger.error(
                f"[{self.workspace}] Error updating doc status fields for {doc_id}: {e}"
            )
            raise

    # ------------------------------------------------------------------
    # Strict batch read
    # ------------------------------------------------------------------

    async def get_docs_by_ids(
        self,
        doc_ids: Sequence[str],
        *,
        strict: bool = False,
    ) -> dict[str, DocSchedulingRecord]:
        """Batch strict read via a single mget (base contract).

        Lightweight projection (``_source_includes`` limits the fetch to the
        scheduling fields — never ``chunks_list``). A missing id is a
        CONFIRMED absence (``found=false``) and is omitted; an item-level
        mget error is NEVER read as absent (``_interpret_mget_item`` raises).
        With ``strict=True`` an unusable present row also raises; a not-ready
        index and a live missing-index error raise ``StorageControlPlaneError``
        in both modes (absence cannot be confirmed there), and other transport
        errors propagate — the whole call fails rather than returning a
        partial map the feeder would treat as "the rest went stale".
        """
        result: dict[str, DocSchedulingRecord] = {}
        ids = list(doc_ids)
        if not ids:
            return result
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot confirm absence for a strict batch read"
            )
        try:
            response = await self.client.mget(
                index=self._index_name,
                body={"ids": ids},
                _source_includes=self._SCHEDULING_SOURCE_FIELDS,
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing; cannot confirm absence for a strict "
                    f"batch read"
                ) from e
            logger.error(f"[{self.workspace}] Error batch-reading doc statuses: {e}")
            raise
        docs = response.get("docs")
        if not isinstance(docs, list) or len(docs) != len(ids):
            raise RuntimeError(
                f"[{self.workspace}] OpenSearch mget returned "
                f"{len(docs) if isinstance(docs, list) else 'no'} items "
                f"for {len(ids)} requested ids"
            )
        for requested_id, item in zip(ids, docs):
            interpreted = _interpret_mget_item(item, requested_id)
            if interpreted is None:
                continue  # confirmed absent
            record = self._scheduling_record_from_hit(interpreted, strict=strict)
            if record is not None:
                result[requested_id] = record
        return result

    async def get_full_docs_by_ids(
        self,
        doc_ids: Sequence[str],
        *,
        strict: bool = False,
    ) -> dict[str, DocProcessingStatus]:
        """Batch hydration to FULL DocProcessingStatus via a single mget.

        Mirrors :meth:`get_docs_by_ids` (same ``mget`` by id, same
        ``_interpret_mget_item`` absent-vs-error discipline) but fetches the
        COMPLETE ``_source`` -- no ``_source_includes`` projection -- and
        normalises each hit through
        :meth:`_os_doc_processing_status_from_source`, so callers see every
        field (``content_summary`` / ``content_length`` / ``chunks_list`` /
        ``metadata`` / ...). A confirmed-absent id (``found=false``) is
        omitted; with ``strict=True`` an unusable present row or any
        transport/index error fails the WHOLE call rather than returning a
        partial map (see base contract).
        """
        result: dict[str, DocProcessingStatus] = {}
        ids = list(doc_ids)
        if not ids:
            return result
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot confirm absence for a strict batch read"
            )
        try:
            response = await self.client.mget(
                index=self._index_name,
                body={"ids": ids},
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing; cannot confirm absence for a strict "
                    f"batch read"
                ) from e
            logger.error(f"[{self.workspace}] Error batch-reading doc statuses: {e}")
            raise
        docs = response.get("docs")
        if not isinstance(docs, list) or len(docs) != len(ids):
            raise RuntimeError(
                f"[{self.workspace}] OpenSearch mget returned "
                f"{len(docs) if isinstance(docs, list) else 'no'} items "
                f"for {len(ids)} requested ids"
            )
        for requested_id, item in zip(ids, docs):
            interpreted = _interpret_mget_item(item, requested_id)
            if interpreted is None:
                continue  # confirmed absent
            try:
                result[requested_id] = self._os_doc_processing_status_from_source(
                    interpreted["_source"]
                )
            except (KeyError, TypeError) as e:
                logger.error(
                    f"[{self.workspace}] Unusable doc_status row hydrating "
                    f"{requested_id}: {e}"
                )
                if strict:
                    raise
                continue
        return result

    # ------------------------------------------------------------------
    # Source-conflict listing and explicit CAS repair
    # ------------------------------------------------------------------

    @staticmethod
    def _conflict_fingerprint(sorted_doc_ids: list[str]) -> str:
        """Deterministic digest over candidate doc IDs in stable sort order."""
        digest = hashlib.sha256()
        for doc_id in sorted_doc_ids:
            digest.update(doc_id.encode("utf-8"))
            digest.update(b"\x00")
        return digest.hexdigest()

    @staticmethod
    def _conflict_scan_query() -> dict[str, Any]:
        """Restrict conflict scans to PRIMARY rows with a real canonical basename.

        Excludes duplicate markers (``metadata.is_duplicate == true``), the
        sentinel basenames the business layer never treats as identity, and
        rows without a ``file_path`` at all (mirrors the JSON reference).
        """
        return {
            "bool": {
                "filter": [{"exists": {"field": "file_path"}}],
                "must_not": [
                    {"term": {"metadata.is_duplicate": True}},
                    {"terms": {"file_path": ["", "unknown_source", "no-file-path"]}},
                ],
            }
        }

    @staticmethod
    def _decode_conflict_cursor(opaque: str) -> dict[str, Any]:
        """Decode a source-conflict page cursor into a composite ``after`` key.

        The cursor is ``json.dumps(after_key)`` — the composite aggregation's
        ``after_key`` object verbatim. Anything that does not decode to a JSON
        object is a corrupt continuation token: raise a control-plane error
        instead of silently restarting the sweep.
        """
        try:
            after = json.loads(opaque)
            if not isinstance(after, dict):
                raise ValueError("conflict cursor must be a composite after-key object")
        except (TypeError, ValueError) as e:
            raise StorageControlPlaneError(
                f"Malformed source-conflict cursor for OpenSearchDocStatusStorage: {e}"
            ) from e
        return after

    async def _primary_candidate_ids_sorted(
        self, canonical_source_key: str
    ) -> list[str]:
        """All PRIMARY doc IDs for a canonical basename, sorted (ids only).

        Paginates ``search_after`` (``_source=False``) so the full candidate
        set is collected without materializing any row bodies — historical
        conflicts are small, but the scan is bounded per page regardless. A
        live missing-index error raises a control-plane error (the caller
        already verified ``_index_ready``).
        """
        query = self._primary_basename_query(canonical_source_key)["query"]
        ids: list[str] = []
        search_after: list[Any] | None = None
        batch = 1000
        while True:
            body: dict[str, Any] = {
                "query": query,
                "sort": [{"__mirrored_id": {"order": "asc"}}],
                "size": batch,
                "_source": False,
            }
            if search_after is not None:
                body["search_after"] = search_after
            try:
                response = await self.client.search(index=self._index_name, body=body)
            except OpenSearchException as e:
                if _is_missing_index_error(e):
                    self._mark_index_missing()
                    raise StorageControlPlaneError(
                        f"[{self.workspace}] doc status index "
                        f"'{self._index_name}' unexpectedly missing while "
                        f"scanning primary candidates for "
                        f"'{canonical_source_key}'"
                    ) from e
                logger.error(
                    f"[{self.workspace}] Error scanning primary candidates for "
                    f"'{canonical_source_key}': {e}"
                )
                raise
            hits = response["hits"]["hits"]
            if not hits:
                break
            for hit in hits:
                hit_id = hit.get("_id")
                if isinstance(hit_id, str):
                    ids.append(hit_id)
            if len(hits) < batch:
                break
            search_after = hits[-1]["sort"]
        return sorted(ids)

    async def list_source_conflicts_page(
        self,
        *,
        limit: int,
        position: CursorPosition = CURSOR_START,
    ) -> SourceConflictPage:
        """Page canonical source keys with >1 PRIMARY candidate (base contract).

        A ``composite`` aggregation over ``file_path`` (query restricted to
        primaries and real basenames) pages the key space deterministically
        via its ``after_key``; a ``top_hits`` sub-agg yields a bounded doc-id
        sample per bucket. Single-primary buckets are dropped client-side, so
        a page may carry fewer than ``limit`` conflicts (or none) while more
        composite buckets remain — the sweep terminates only on ``CURSOR_END``
        (the composite returned fewer buckets than requested). ``_index_ready
        =False`` and a live missing-index error raise a control-plane error.
        """
        if limit <= 0:
            raise ValueError(f"page limit must be positive, got {limit}")
        if position is CURSOR_END:
            return SourceConflictPage(conflicts=(), next_position=CURSOR_END)
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot list source conflicts"
            )
        after: dict[str, Any] | None = None
        if isinstance(position, CursorAfter):
            after = self._decode_conflict_cursor(position.opaque)
        composite: dict[str, Any] = {
            "size": limit,
            "sources": [
                {"file_path": {"terms": {"field": "file_path", "order": "asc"}}}
            ],
        }
        if after is not None:
            composite["after"] = after
        body = {
            "size": 0,
            "query": self._conflict_scan_query(),
            "aggs": {
                "conflicts": {
                    "composite": composite,
                    "aggs": {
                        "sample_ids": {
                            "top_hits": {
                                "size": self._CONFLICT_SAMPLE_CAP,
                                "_source": False,
                                "sort": [{"__mirrored_id": {"order": "asc"}}],
                            }
                        }
                    },
                }
            },
        }
        try:
            response = await self.client.search(index=self._index_name, body=body)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] doc status index '{self._index_name}' "
                    f"unexpectedly missing while listing source conflicts"
                ) from e
            logger.error(f"[{self.workspace}] Error listing source conflicts: {e}")
            raise
        agg = response.get("aggregations", {}).get("conflicts", {})
        buckets = agg.get("buckets", [])
        conflicts_list: list[SourceConflictSummary] = []
        for bucket in buckets:
            count = bucket.get("doc_count", 0)
            if not isinstance(count, int) or count < 2:
                continue
            key = bucket.get("key", {}).get("file_path")
            if not isinstance(key, str):
                continue
            sample_hits = bucket.get("sample_ids", {}).get("hits", {}).get("hits", [])
            sample_doc_ids = tuple(
                sorted(h["_id"] for h in sample_hits if isinstance(h.get("_id"), str))[
                    : self._CONFLICT_SAMPLE_CAP
                ]
            )
            conflicts_list.append(
                SourceConflictSummary(
                    canonical_source_key=key,
                    candidate_count=count,
                    sample_doc_ids=sample_doc_ids,
                )
            )
        conflicts = tuple(conflicts_list)
        after_key = agg.get("after_key")
        if len(buckets) < limit or not isinstance(after_key, dict):
            return SourceConflictPage(conflicts=conflicts, next_position=CURSOR_END)
        return SourceConflictPage(
            conflicts=conflicts,
            next_position=CursorAfter(json.dumps(after_key)),
        )

    async def repair_source_conflict(
        self,
        canonical_source_key: str,
        *,
        primary_doc_id: str,
        expected_candidate_count: int,
        expected_candidate_fingerprint: str,
        dry_run: bool = True,
    ) -> SourceConflictRepairResult:
        """Demote all-but-one primary to duplicate, CAS-guarded (base contract).

        OpenSearch has no multi-doc transaction, so the CAS is a
        recompute-and-compare: the current primary candidate set is re-scanned
        (live view) and its count/fingerprint must equal the operator-echoed
        ``expected_*`` before any demotion runs, otherwise a
        ``StorageControlPlaneError`` is raised rather than overwriting a
        concurrent change. Demotions are ``_update`` doc-merges (deep-merging
        ``metadata.is_duplicate=true`` + ``original_doc_id`` so other metadata
        keys survive) with ``refresh="wait_for"``; content is never deleted.
        The residual window between the re-scan and the demote writes is the
        documented non-transactional boundary of this backend.
        """
        if not self._index_ready:
            raise StorageControlPlaneError(
                f"[{self.workspace}] doc status index '{self._index_name}' is "
                f"not ready; cannot repair source conflict "
                f"'{canonical_source_key}'"
            )
        candidates = await self._primary_candidate_ids_sorted(canonical_source_key)
        count = len(candidates)
        fingerprint = self._conflict_fingerprint(candidates)
        if primary_doc_id not in candidates:
            raise ValueError(
                f"primary_doc_id {primary_doc_id!r} is not a current primary "
                f"candidate for {canonical_source_key!r}"
            )
        demoted = [d for d in candidates if d != primary_doc_id]
        if dry_run:
            return SourceConflictRepairResult(
                canonical_source_key=canonical_source_key,
                primary_doc_id=primary_doc_id,
                candidate_count=count,
                fingerprint=fingerprint,
                demoted_sample_doc_ids=tuple(demoted[: self._CONFLICT_SAMPLE_CAP]),
                committed=False,
            )
        if (
            count != expected_candidate_count
            or fingerprint != expected_candidate_fingerprint
        ):
            raise SourceConflictRepairCASError(
                f"[{self.workspace}] source-conflict repair CAS failed for "
                f"{canonical_source_key!r}: candidate set changed "
                f"(count {count} vs {expected_candidate_count})"
            )
        for doc_id in demoted:
            try:
                await self.client.update(
                    index=self._index_name,
                    id=doc_id,
                    body={
                        "doc": {
                            "metadata": {
                                "is_duplicate": True,
                                "original_doc_id": primary_doc_id,
                            }
                        }
                    },
                    refresh="wait_for",
                )
            except NotFoundError as e:
                if _is_missing_index_error(e):
                    self._mark_index_missing()
                raise StorageControlPlaneError(
                    f"[{self.workspace}] source-conflict repair for "
                    f"{canonical_source_key!r}: candidate '{doc_id}' vanished "
                    f"mid-repair"
                ) from e
        return SourceConflictRepairResult(
            canonical_source_key=canonical_source_key,
            primary_doc_id=primary_doc_id,
            candidate_count=count,
            fingerprint=fingerprint,
            demoted_sample_doc_ids=tuple(demoted[: self._CONFLICT_SAMPLE_CAP]),
            committed=True,
        )

    async def index_done_callback(self) -> None:
        """Refresh index to make recently indexed documents searchable."""
        if not self._index_ready:
            return
        try:
            await self.client.indices.refresh(index=self._index_name)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return
            raise

    async def is_empty(self) -> bool:
        """Return True if the index contains no documents."""
        if not self._index_ready:
            return True
        try:
            response = await self.client.count(index=self._index_name)
            return response["count"] == 0
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
            return True

    async def delete(self, ids: list[str]) -> None:
        """Delete document status records by IDs."""
        if not ids:
            return
        if not self._index_ready:
            return
        if isinstance(ids, set):
            ids = list(ids)
        try:
            # DocStatus needs refresh="wait_for" because downstream readers
            # (get_docs_by_statuses, get_docs_paginated, etc.) are search-based
            # and callers like _validate_and_fix_document_consistency() may
            # query immediately after deletion without index_done_callback().
            actions = [
                {"_op_type": "delete", "_index": self._index_name, "_id": doc_id}
                for doc_id in ids
            ]
            _, failed = await _run_chunked_async_bulk(
                self.client,
                actions,
                max_payload_bytes=self._max_upsert_payload_bytes,
                max_records_per_batch=self._max_delete_records_per_batch,
                log_prefix=f"[{self.workspace}] {self.namespace} delete:",
                what="doc-status delete",
                raise_on_error=False,
                refresh="wait_for",
            )
            _raise_bulk_delete_failures(
                failed, context=f"[{self.workspace}] doc-status delete"
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return
            logger.error(f"[{self.workspace}] Error deleting doc statuses: {e}")
            raise

    async def drop(self) -> dict[str, str]:
        """Delete the entire doc status index."""
        try:
            try:
                await self.client.indices.delete(index=self._index_name)
                logger.info(
                    f"[{self.workspace}] Dropped doc status index: {self._index_name}"
                )
            except NotFoundError:
                logger.info(
                    f"[{self.workspace}] Doc status index already missing during drop: {self._index_name}"
                )
            self._mark_index_missing()
            return {"status": "success", "message": f"Index {self._index_name} dropped"}
        except OpenSearchException as e:
            self._mark_index_missing()
            logger.error(f"[{self.workspace}] Error dropping doc status index: {e}")
            return {"status": "error", "message": str(e)}
        except Exception as e:
            self._mark_index_missing()
            logger.error(
                f"[{self.workspace}] Unexpected error dropping doc status index: {e}"
            )
            return {"status": "error", "message": str(e)}


@final
@dataclass
class OpenSearchGraphStorage(BaseGraphStorage):
    """Graph storage using OpenSearch with separate nodes and edges indices.

    Supports two BFS traversal strategies:
    - PPL graphlookup (server-side BFS, requires OpenSearch SQL plugin with Calcite engine)
    - Application-level batched BFS (fallback, works on any OpenSearch 3.x+)

    The strategy is auto-detected during initialize() and can be overridden via
    the OPENSEARCH_USE_PPL_GRAPHLOOKUP environment variable (any boolean spelling
    get_env_value accepts, e.g. true/false or 1/0); an unset, blank or
    unrecognized value keeps auto-detection.

    Known limitation: two edges whose endpoint names join with ``-`` to the same
    string overwrite each other; see ``_canonical_edge_id``.
    """

    client: AsyncOpenSearch = field(default=None)
    _nodes_index: str = field(default="", init=False)
    _edges_index: str = field(default="", init=False)
    _indices_ready: bool = field(default=False, init=False)
    _nodes_dirty: bool = field(default=False, init=False)
    _edges_dirty: bool = field(default=False, init=False)
    _ppl_graphlookup_available: bool = field(default=False, init=False)
    _edge_endpoints_mapped: bool = field(default=False, init=False)
    _edge_endpoints_ready: bool = field(default=False, init=False)
    _degree_error_bound_reported: bool = field(default=False, init=False)

    def __init__(self, namespace, global_config, embedding_func, workspace=None):
        super().__init__(
            namespace=namespace,
            workspace=workspace or "",
            global_config=global_config,
            embedding_func=embedding_func,
        )
        self.__post_init__()

    def __post_init__(self):
        validate_workspace(self.workspace)
        self.workspace, self.final_namespace, base_name = _build_index_name(
            self.workspace, self.namespace
        )
        self._nodes_index = f"{base_name}-nodes"
        self._edges_index = f"{base_name}-edges"
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_bulk_batch_limits()

    async def initialize(self):
        """Initialize client, create indices, and detect PPL graphlookup support."""
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            await self._create_indices_if_not_exist()
            await self._migrate_edges_to_canonical_id_if_needed()
            await self._ensure_edge_endpoints_ready()
            self._indices_ready = True
            self._nodes_dirty = False
            self._edges_dirty = False
            await self._detect_ppl_graphlookup()
            logger.debug(
                f"[{self.workspace}] OpenSearch Graph storage initialized: "
                f"{self._nodes_index}, {self._edges_index} "
                f"(PPL graphlookup: {self._ppl_graphlookup_available})"
            )

    async def _ensure_indices_ready(self):
        """Recreate graph indices after drop before the next write."""
        if self._indices_ready:
            return
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            if not self._indices_ready:
                await self._create_indices_if_not_exist()
                self._indices_ready = True

    def _mark_indices_missing(self):
        """Mark graph indices as unavailable for subsequent read short-circuiting.

        One flag covers BOTH indices: every read then answers "empty" until
        the next write's ``_ensure_indices_ready`` recreates whichever index
        is gone, with its mapping. That heal is why a read that finds only one
        index missing must still set the mark -- an unmarked write would let
        the cluster auto-create the index with dynamic mappings, and the
        ``terms`` aggregations on its keyword fields would stop working.

        The reads that rank entities (``get_popular_labels`` and the ``*``
        subgraph) answer the call that discovered a missing EDGE index from
        the node index before honouring the mark: a missing edge index is an
        empty edge set, not a missing graph. A repeat call answers empty until
        a write heals the mark. Accepted: the state is reachable only by an
        external deletion while the process runs, and ``initialize()``
        recreates both indices before any read.
        """
        self._indices_ready = False
        self._nodes_dirty = False
        self._edges_dirty = False

    async def _refresh_graph_indices_if_dirty(
        self, *, refresh_nodes: bool = False, refresh_edges: bool = False
    ) -> None:
        """Refresh graph indices only when prior writes made search views stale."""
        if not self._indices_ready:
            return
        if not (
            (refresh_nodes and self._nodes_dirty)
            or (refresh_edges and self._edges_dirty)
        ):
            return

        try:
            async with get_data_init_lock():
                if refresh_nodes and self._nodes_dirty:
                    await self.client.indices.refresh(index=self._nodes_index)
                    self._nodes_dirty = False
                if refresh_edges and self._edges_dirty:
                    await self.client.indices.refresh(index=self._edges_index)
                    self._edges_dirty = False
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return
            raise

    async def _detect_ppl_graphlookup(self):
        """Detect whether PPL graphlookup command is available on this cluster."""
        raw_env_override = os.environ.get("OPENSEARCH_USE_PPL_GRAPHLOOKUP")
        if raw_env_override is not None and raw_env_override.strip():
            env_override = get_env_value("OPENSEARCH_USE_PPL_GRAPHLOOKUP", None, bool)
            if env_override is not None:
                self._ppl_graphlookup_available = env_override
                return
        # Auto-detect by sending a minimal PPL query
        try:
            await self.client.transport.perform_request(
                "POST",
                "/_plugins/_ppl",
                body={"query": f"source = {self._edges_index} | head 0"},
            )
            # PPL endpoint works; now test graphlookup syntax with a no-op query
            await self.client.transport.perform_request(
                "POST",
                "/_plugins/_ppl",
                body={
                    "query": (
                        f"source = {self._edges_index} | head 1 "
                        f"| graphLookup {self._edges_index} "
                        f"start=source_node_id edge=target_node_id-->source_node_id "
                        f"maxDepth=0 as _gl_probe"
                    )
                },
            )
            self._ppl_graphlookup_available = True
            logger.info(
                f"[{self.workspace}] PPL graphlookup is available, using server-side BFS"
            )
        except Exception:
            self._ppl_graphlookup_available = False
            logger.info(
                f"[{self.workspace}] PPL graphlookup not available, using client-side BFS"
            )

    async def _create_indices_if_not_exist(self):
        try:
            if not await self.client.indices.exists(index=self._nodes_index):
                body = {
                    "mappings": {
                        "dynamic": True,
                        "_meta": _workspace_index_meta(
                            self.workspace, self.final_namespace
                        ),
                        "properties": {
                            "entity_id": {"type": "keyword"},
                            "entity_type": {"type": "keyword"},
                            "description": {"type": "text"},
                            "source_id": {"type": "text"},
                            "source_ids": {"type": "keyword"},
                            "file_path": {"type": "keyword"},
                            "created_at": {"type": "long"},
                        },
                    },
                    "settings": {
                        "index": {
                            "number_of_shards": _get_index_number_of_shards(),
                            "number_of_replicas": _get_index_number_of_replicas(),
                        }
                    },
                }
                await self.client.indices.create(index=self._nodes_index, body=body)
                logger.info(
                    f"[{self.workspace}] Created nodes index: {self._nodes_index}"
                )
        except RequestError as e:
            if "resource_already_exists_exception" not in str(e):
                raise

        try:
            if not await self.client.indices.exists(index=self._edges_index):
                body = {
                    "mappings": {
                        "dynamic": True,
                        # The readiness flag is stamped at creation: the
                        # index is empty and built from the current mapping,
                        # so every edge it will ever hold carries `endpoints`
                        # from its first write.
                        "_meta": {
                            **_workspace_index_meta(
                                self.workspace, self.final_namespace
                            ),
                            _EDGE_ENDPOINTS_META_FLAG: True,
                        },
                        "properties": {
                            "source_node_id": {"type": "keyword"},
                            "target_node_id": {"type": "keyword"},
                            _EDGE_ENDPOINTS_FIELD: {"type": "keyword"},
                            "relationship": {"type": "keyword"},
                            "description": {"type": "text"},
                            "weight": {"type": "float"},
                            "keywords": {"type": "text"},
                            "source_id": {"type": "text"},
                            "source_ids": {"type": "keyword"},
                            "file_path": {"type": "keyword"},
                            "created_at": {"type": "long"},
                        },
                    },
                    "settings": {
                        "index": {
                            "number_of_shards": _get_index_number_of_shards(),
                            "number_of_replicas": _get_index_number_of_replicas(),
                        }
                    },
                }
                await self.client.indices.create(index=self._edges_index, body=body)
                self._edge_endpoints_mapped = True
                self._edge_endpoints_ready = True
                logger.info(
                    f"[{self.workspace}] Created edges index: {self._edges_index}"
                )
        except RequestError as e:
            if "resource_already_exists_exception" not in str(e):
                raise

        # Runs before _migrate_edges_to_canonical_id_if_needed (see
        # initialize) so a colliding deployment never reindexes another
        # workspace's edges.
        for index_name in (self._nodes_index, self._edges_index):
            await _claim_index_for_workspace(
                self.client, index_name, self.workspace, self.final_namespace
            )

    async def _migrate_edges_to_canonical_id_if_needed(self) -> None:
        """One-time reindex of edge docs onto canonical (sorted-pair) ``_id``s.

        Legacy edges were keyed by ``hash("src-tgt")`` in the *call* direction,
        so an edge could live under either orientation's id. After
        ``upsert_edge`` switched to a canonical sorted-pair id, a fresh write
        lands on a different ``_id`` than a legacy reverse-direction doc,
        leaving two documents for one edge (``node_degree``/``get_node_edges``
        double-count). This re-keys every non-canonical doc onto its canonical
        ``_id`` and deletes the stale id.

        **Fail-fast.** Runs in ``initialize`` inside ``get_data_init_lock``
        (which serialises one deployment's worker pool — only the first worker
        migrates, the rest skip via the ``_meta`` flag). On any non-benign
        per-item error (e.g. 429/503) it raises, so the service does not start
        until the index is fully canonical; the next startup rescans (the flag
        is only set on full success). Because the service is gated on a complete
        migration and every later write is canonical, there is no need for a
        per-write reverse-orientation cleanup.

        The canonical write uses ``op_type=create`` (insert-only): a legacy
        reciprocal duplicate (both directed docs present) collapses onto the
        existing forward/canonical doc (create 409, benign) and the reverse copy
        is deleted. A create that fails fast happens *before* any delete, so a
        source row is never dropped without its canonical counterpart existing.

        Assumes no concurrent *old-version* writer adds non-canonical docs after
        this completes (true for stop-the-world / single-deployment restarts). A
        true rolling deploy with two code versions writing the same index could
        leave a straggler reverse doc; the remedy is to clear the ``_meta`` flag
        and let the next startup re-migrate.
        """
        try:
            if not await self.client.indices.exists(index=self._edges_index):
                logger.debug(
                    f"[{self.workspace}] Edge index {self._edges_index} does not "
                    f"exist yet; skipping canonical edge-id migration"
                )
                return
            mapping = await self.client.indices.get_mapping(index=self._edges_index)
            meta = (
                mapping.get(self._edges_index, {}).get("mappings", {}).get("_meta", {})
            )
            if meta.get(_EDGE_ID_CANONICAL_META_FLAG):
                logger.info(
                    f"[{self.workspace}] Edge index {self._edges_index} already on "
                    f"canonical ids; skipping migration"
                )
                return

            # Count upfront so operators get an X/total denominator; best-effort
            # (migration still works if count is unavailable).
            try:
                total = (await self.client.count(index=self._edges_index)).get("count")
            except OpenSearchException:
                total = None
            logger.info(
                f"[{self.workspace}] Starting canonical edge-id migration for "
                f"{self._edges_index}"
                + (f" (~{total} edges to scan)" if total is not None else "")
            )

            scanned = 0
            migrated = 0
            # Each entry is (canonical_id, old_id, source) for one non-canonical
            # doc to be re-keyed. Flush roughly one bulk chunk at a time so a huge
            # index does not buffer every action in memory before writing.
            pending: list[tuple[str, str, dict[str, Any]]] = []
            flush_at = max(self._max_upsert_records_per_batch, 1)
            next_progress = _EDGE_MIGRATION_PROGRESS_INTERVAL

            async def _flush_pending() -> None:
                nonlocal pending
                if not pending:
                    return
                batch, pending = pending, []

                # Group this batch by canonical id. A node pair can have >1
                # pending non-canonical doc (e.g. several legacy reciprocal
                # duplicates), and they all map to the same canonical id; carry
                # each doc's old _id so it can be deleted after consolidation.
                docs_by_canonical: dict[str, list[tuple[str, dict[str, Any]]]] = {}
                for canonical, old_id, source in batch:
                    docs_by_canonical.setdefault(canonical, []).append((old_id, source))

                # Phase 1 — create exactly ONE canonical doc per canonical id.
                # When a canonical has >1 pending doc we pre-merge their payloads
                # in memory so the single create carries the summed weight/unioned
                # provenance: issuing one create per doc instead would let one win
                # the insert and the rest 409, and folding those 409'd docs back in
                # would re-merge the create winner (its source is now the base),
                # double-counting its weight. op_type=create (insert-only): a 409
                # then means the canonical already existed *independently of this
                # batch* (a forward legacy doc, or a prior batch/run), so every doc
                # this batch mapped to it is a loser to fold in. raise_on_error=
                # False so a 409 does not abort.
                create_actions = []
                for canonical, reverse_docs in docs_by_canonical.items():
                    sources = [source for _old_id, source in reverse_docs]
                    source = (
                        {**sources[0], **_merge_edge_payloads(sources)}
                        if len(sources) > 1
                        else sources[0]
                    )
                    create_actions.append(
                        {
                            "_op_type": "create",
                            "_index": self._edges_index,
                            "_id": canonical,
                            "_source": source,
                        }
                    )
                _success, errors = await _run_chunked_async_bulk(
                    self.client,
                    create_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_upsert_records_per_batch,
                    log_prefix=f"[{self.workspace}] {self.namespace} edges:",
                    what="canonical edge-id migration (create)",
                    raise_on_error=False,
                )
                # A create 409 means the canonical doc already exists: merge the
                # pending doc(s)' relation payload into it (below) so deleting them
                # loses no evidence. Any other create error (e.g. 429/503) fails
                # fast BEFORE any delete, so no edge is dropped without its
                # canonical counterpart in place; the flag stays unset and the
                # next startup rescans.
                conflicted_canonicals: set[str] = set()
                real_create_errors = []
                for e in errors:
                    info = e.get("create") if isinstance(e, dict) else None
                    if info is not None and info.get("status") == 409:
                        if info.get("_id"):
                            conflicted_canonicals.add(info["_id"])
                        continue
                    real_create_errors.append(e)
                if real_create_errors:
                    raise RuntimeError(
                        f"Canonical edge-id migration: {len(real_create_errors)} "
                        f"create error(s) in {self._edges_index}; aborting startup "
                        f"(no source rows deleted)"
                    )

                # The canonical pre-existed (the create did not write it), so fold
                # *every* doc this batch mapped to it — none is the create winner —
                # then delete their old ids (in _merge_into_canonical_edge).
                for canonical in conflicted_canonicals:
                    await self._merge_into_canonical_edge(
                        canonical, docs_by_canonical[canonical]
                    )

                # Phase 2 — every create succeeded, 409'd-then-merged, so the
                # canonical now exists for all; delete the old ids. delete 404 is
                # benign (another run already removed it); any other delete error
                # fails fast.
                delete_actions = [
                    {"_op_type": "delete", "_index": self._edges_index, "_id": old_id}
                    for _canonical, old_id, _source in batch
                ]
                _ds, derrors = await _run_chunked_async_bulk(
                    self.client,
                    delete_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_delete_records_per_batch,
                    log_prefix=f"[{self.workspace}] {self.namespace} edges:",
                    what="canonical edge-id migration (delete)",
                    raise_on_error=False,
                )
                real_delete_errors = [
                    e
                    for e in derrors
                    if not (
                        isinstance(e, dict) and e.get("delete", {}).get("status") == 404
                    )
                ]
                if real_delete_errors:
                    raise RuntimeError(
                        f"Canonical edge-id migration: {len(real_delete_errors)} "
                        f"delete error(s) in {self._edges_index}; aborting startup"
                    )

            scroll_id = None
            try:
                response = await self.client.search(
                    index=self._edges_index,
                    body={"query": {"match_all": {}}, "sort": ["_doc"]},
                    scroll="5m",
                    size=1000,
                )
                while True:
                    scroll_id = response.get("_scroll_id")
                    hits = response.get("hits", {}).get("hits", [])
                    if not hits:
                        break
                    for hit in hits:
                        scanned += 1
                        source = hit.get("_source", {})
                        src = source.get("source_node_id")
                        tgt = source.get("target_node_id")
                        if not src or not tgt:
                            continue
                        canonical = _canonical_edge_id(src, tgt)
                        if hit["_id"] == canonical:
                            continue
                        # Queue (canonical, old_id, source); the create/delete
                        # split happens in _flush_pending so a failed create never
                        # takes its source row with it.
                        pending.append((canonical, hit["_id"], source))
                        migrated += 1
                    if len(pending) >= flush_at:
                        await _flush_pending()
                    if scanned >= next_progress:
                        logger.info(
                            f"[{self.workspace}] Canonical edge-id migration "
                            f"progress: scanned {scanned}"
                            + (f"/{total}" if total is not None else "")
                            + f", migrated {migrated} so far"
                        )
                        next_progress += _EDGE_MIGRATION_PROGRESS_INTERVAL
                    response = await self.client.scroll(
                        scroll_id=scroll_id, scroll="5m"
                    )
                await _flush_pending()
            finally:
                if scroll_id is not None:
                    try:
                        await self.client.clear_scroll(scroll_id=scroll_id)
                    except OpenSearchException:
                        pass

            if migrated:
                # Make migrated docs visible to subsequent searches in one go.
                try:
                    await self.client.indices.refresh(index=self._edges_index)
                except OpenSearchException:
                    pass

            logger.info(
                f"[{self.workspace}] Canonical edge-id migration complete for "
                f"{self._edges_index}: scanned {scanned}, migrated {migrated}"
            )
            # Mark complete (only reached on full success) so subsequent startups
            # skip the full scan. Legacy reciprocal duplicates collapsed onto one
            # canonical doc: the reverse doc's relation payload was merged into
            # the existing canonical (see _merge_into_canonical_edge) and the
            # reverse orientation deleted — no relation evidence lost.
            await self.client.indices.put_mapping(
                index=self._edges_index,
                body={"_meta": {**meta, _EDGE_ID_CANONICAL_META_FLAG: True}},
            )
        except OpenSearchException as e:
            # Fail fast: a transport/cluster error during migration must abort
            # startup (flag stays unset) rather than serve a half-migrated index.
            logger.error(
                f"[{self.workspace}] Canonical edge-id migration failed for "
                f"{self._edges_index}: {e}; aborting startup"
            )
            raise

    @staticmethod
    def _edge_missing_endpoints_query() -> dict[str, Any]:
        """Edge docs the degree aggregation should see but cannot.

        Only docs the ranking could ever use: one missing an endpoint id
        cannot be given an ``endpoints`` value and must not hold the readiness
        flag back forever.
        """
        return {
            "bool": {
                "must": [
                    {"exists": {"field": "source_node_id"}},
                    {"exists": {"field": "target_node_id"}},
                ],
                "must_not": [{"exists": {"field": _EDGE_ENDPOINTS_FIELD}}],
            }
        }

    def _edge_document(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, Any]
    ) -> dict[str, Any]:
        """The edge document both upsert paths write, minus ``source_ids``.

        ``endpoints`` is set from the ids being written, never copied from
        ``edge_data`` (a payload read from another edge carries that edge's
        value), and only once the field's ``keyword`` mapping is confirmed:
        see :meth:`_ensure_edge_endpoints_ready`.
        """
        doc = {
            k: v
            for k, v in edge_data.items()
            if k not in ("_id", _EDGE_ENDPOINTS_FIELD)
        }
        doc["source_node_id"] = source_node_id
        doc["target_node_id"] = target_node_id
        if self._edge_endpoints_mapped:
            doc[_EDGE_ENDPOINTS_FIELD] = _edge_endpoints(source_node_id, target_node_id)
        return doc

    async def _count_edges_missing_endpoints(
        self, *, terminate_after: int | None = None
    ) -> int:
        """How many rankable edge docs still lack ``endpoints``.

        Raises ``OpenSearchException`` unless every shard answered: ``_count``
        returns 200 with the shards that did respond, and a zero over part of
        the index is not evidence that nothing is missing.

        ``terminate_after=1`` turns the count into the startup coverage probe.
        It bounds the documents collected, not the shards consulted: a clean
        index pays one zero-hit query, and an index with a backlog stops at
        the first hit instead of sizing a backlog the backfill counts anyway.
        """
        kwargs: dict[str, Any] = {}
        if terminate_after is not None:
            kwargs["terminate_after"] = terminate_after
        response = await self.client.count(
            index=self._edges_index,
            body={"query": self._edge_missing_endpoints_query()},
            **kwargs,
        )
        shards = response.get("_shards") or {}
        if shards.get("failed") != 0 or shards.get("successful") != shards.get("total"):
            raise OpenSearchException(f"partial_shard_count: {shards}")
        return int(response["count"])

    async def _ensure_edge_endpoints_ready(self) -> None:
        """Land the ``endpoints`` mapping and backfill it on legacy edge docs.

        Sets :attr:`_edge_endpoints_ready` once every rankable edge document
        carries the field; until then the ranking keeps the legacy
        endpoint-pair aggregations. Rules a caller or an editor must keep:

        - **It degrades, it never fails startup.** The legacy aggregations are
          the behaviour that shipped before, so any ``OpenSearchException``
          here leaves the flag unset and logs a warning. A degraded process
          stays degraded until its next ``initialize``.
        - **The ``_meta`` flag means "a backfill completed", not "the field is
          universal"**: nothing fences an old-version writer. Every startup on
          an existing index therefore re-checks coverage before trusting it,
          and a dirty index is backfilled again.
        - **"Cannot verify" is not "verified clean".** A coverage probe that
          fails falls through to the backfill's own count; it never sets the
          flag by itself.
        - **Writes emit the field only once its ``keyword`` mapping is
          confirmed** (:attr:`_edge_endpoints_mapped`). The index is
          ``dynamic: true``: a first write without the mapping would create a
          ``text`` field, which cannot be aggregated or changed in place. An
          existing non-keyword mapping therefore never becomes ready.
        - A count over part of the shards is a failed count, not a zero.
        - The ``_meta`` write must spread the existing ``_meta`` so the
          canonical-edge-id flag on the same index survives.

        Mechanism, the accepted residues (the rolling-deploy window, a
        backfill outliving the client timeout) and the rejected alternatives
        are in docs/design/OpenSearchDegreeRanking.md.
        """
        if self._edge_endpoints_ready:
            return
        try:
            if not await self.client.indices.exists(index=self._edges_index):
                # No index yet: _create_indices_if_not_exist will build it from
                # the current mapping and flag it ready.
                return

            mapping = await self.client.indices.get_mapping(index=self._edges_index)
            index_mapping = mapping.get(self._edges_index, {}).get("mappings", {})
            meta = index_mapping.get("_meta", {})
            field_mapping = index_mapping.get("properties", {}).get(
                _EDGE_ENDPOINTS_FIELD
            )
            if field_mapping is None:
                # Explicit keyword mapping, and BEFORE any write emits the
                # field: the index is `dynamic: true`, and a dynamically mapped
                # string array becomes `text`, which cannot be aggregated and
                # cannot be changed in place.
                await self.client.indices.put_mapping(
                    index=self._edges_index,
                    body={"properties": {_EDGE_ENDPOINTS_FIELD: {"type": "keyword"}}},
                )
                logger.info(
                    f"[{self.workspace}] Added {_EDGE_ENDPOINTS_FIELD} mapping to "
                    f"{self._edges_index}"
                )
            elif field_mapping.get("type") != "keyword":
                logger.warning(
                    f"[{self.workspace}] {_EDGE_ENDPOINTS_FIELD} on "
                    f"{self._edges_index} is mapped as "
                    f"{field_mapping.get('type')!r}, not 'keyword', and cannot "
                    f"be aggregated; degree ranking stays on the legacy "
                    f"approximate aggregations until the index is reindexed"
                )
                return
            self._edge_endpoints_mapped = True

            flagged = bool(meta.get(_EDGE_ENDPOINTS_META_FLAG))
            if flagged:
                try:
                    dirty = bool(
                        await self._count_edges_missing_endpoints(terminate_after=1)
                    )
                except OpenSearchException as e:
                    # "Cannot verify" is not "verified clean": fall through
                    # to the backfill's own count. A clean index is re-stamped
                    # at once, a dirty one is repaired in this startup, and a
                    # store that is still unreachable fails that count too and
                    # degrades through the outer handler.
                    logger.warning(
                        f"[{self.workspace}] Could not revalidate "
                        f"{_EDGE_ENDPOINTS_FIELD} coverage on "
                        f"{self._edges_index}: {e}; re-running the backfill "
                        f"check rather than trusting the flag"
                    )
                else:
                    if not dirty:
                        self._edge_endpoints_ready = True
                        return
                    logger.warning(
                        f"[{self.workspace}] Edge docs without {_EDGE_ENDPOINTS_FIELD} "
                        f"found in {self._edges_index} after the readiness flag was "
                        f"set; an old-version writer during a rolling deploy is the "
                        f"usual cause. Re-running the backfill"
                    )

            remaining = await self._count_edges_missing_endpoints()
            if remaining:
                logger.info(
                    f"[{self.workspace}] Backfilling {_EDGE_ENDPOINTS_FIELD} on "
                    f"{remaining} edge docs in {self._edges_index}"
                )
                # conflicts=proceed: a concurrent writer's version bump is not a
                # failure here, because that writer's own doc already carries
                # `endpoints`. The recount below is what decides completeness.
                await self.client.update_by_query(
                    index=self._edges_index,
                    body={
                        "query": self._edge_missing_endpoints_query(),
                        "script": {
                            "lang": "painless",
                            "source": _EDGE_ENDPOINTS_BACKFILL_SCRIPT,
                        },
                    },
                    conflicts="proceed",
                    refresh=True,
                    wait_for_completion=True,
                )
                remaining = await self._count_edges_missing_endpoints()
                if remaining:
                    logger.warning(
                        f"[{self.workspace}] {remaining} edge docs in "
                        f"{self._edges_index} still lack {_EDGE_ENDPOINTS_FIELD}; "
                        f"degree ranking stays on the legacy approximate "
                        f"aggregations and the backfill retries on next startup"
                    )
                    return

            await self.client.indices.put_mapping(
                index=self._edges_index,
                body={"_meta": {**meta, _EDGE_ENDPOINTS_META_FLAG: True}},
            )
            self._edge_endpoints_ready = True
            logger.info(
                f"[{self.workspace}] {_EDGE_ENDPOINTS_FIELD} ready on "
                f"{self._edges_index}; degree ranking is exact"
            )
        except OpenSearchException as e:
            logger.warning(
                f"[{self.workspace}] Could not prepare {_EDGE_ENDPOINTS_FIELD} on "
                f"{self._edges_index}: {e}; degree ranking stays on the legacy "
                f"approximate aggregations"
            )

    async def _degree_map_from_edge_index(self, size: int) -> dict[str, int]:
        """Undirected degree per entity, for the top ``size`` candidates.

        With ``endpoints`` backfilled this is one terms aggregation returning
        one bucket per entity, so the candidate set is the global top ``size``
        by undirected degree. Without it, it falls back to the legacy union of
        two per-field aggregations, each asked for ``size``: an entity whose
        in- and out-degree both fall outside their respective lists is absent
        from the map however high its total degree is. Callers get the same
        shape either way.

        A missing EDGE index is an empty edge set, not an error: the indices
        are marked missing and the map comes back empty, so the caller ranks
        from the node index alone (see :meth:`_mark_indices_missing`). Any
        other ``OpenSearchException`` propagates.
        """
        if self._edge_endpoints_ready:
            aggs: dict[str, Any] = {
                "degrees": {
                    "terms": {
                        "field": _EDGE_ENDPOINTS_FIELD,
                        "size": size,
                        "shard_size": size * _DEGREE_AGG_SHARD_SIZE_FACTOR,
                    }
                }
            }
        else:
            aggs = {
                "src": {"terms": {"field": "source_node_id", "size": size}},
                "tgt": {"terms": {"field": "target_node_id", "size": size}},
            }
        try:
            response = await self.client.search(
                index=self._edges_index, body={"size": 0, "aggs": aggs}
            )
        except OpenSearchException as e:
            if not _is_missing_index_error(e):
                raise
            logger.warning(
                f"[{self.workspace}] Edge index {self._edges_index} is "
                "missing; ranking entities from the node index alone"
            )
            self._mark_indices_missing()
            return {}
        degree_map: dict[str, int] = {}
        for name in aggs:
            agg = response["aggregations"][name]
            error_bound = agg.get("doc_count_error_upper_bound") or 0
            if error_bound and not self._degree_error_bound_reported:
                # Non-zero on a multi-shard index as soon as one shard holds
                # more distinct ids than `shard_size`, which a large graph
                # always does: reported once per process, not once per call.
                self._degree_error_bound_reported = True
                logger.warning(
                    f"[{self.workspace}] Degree aggregation on "
                    f"{self._edges_index} is approximate "
                    f"(doc_count_error_upper_bound={error_bound}); a "
                    f"single-shard index ranks exactly"
                )
            for bucket in agg["buckets"]:
                degree_map[bucket["key"]] = (
                    degree_map.get(bucket["key"], 0) + bucket["doc_count"]
                )
        return degree_map

    async def _merge_into_canonical_edge(
        self, canonical_id: str, reverse_docs: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """Merge legacy reverse-orientation doc(s)' payload into an existing
        canonical doc (the create-409 reciprocal-duplicate case) so deleting the
        reverse loses no relation evidence (mirrors mongo_impl's dedupe merge).

        ``reverse_docs`` carries every pending reverse doc in this batch that maps
        to ``canonical_id`` as ``(old_id, source)`` pairs (usually one, but >1
        when a node pair has 3+ legacy docs); all are folded into the canonical in
        a single write, then deleted by their old ids.

        Uses optimistic concurrency (``if_seq_no``/``if_primary_term``) so a
        concurrent live write during a rolling deploy is never clobbered: on a
        version conflict we re-read — now including that write — and re-merge.

        Weight summing is per-fragment and not self-idempotent (see
        ``_merge_edge_payloads``), so idempotency across fail-fast retries comes
        from deleting each folded reverse right after the canonical write: a
        re-scan no longer finds it, so it is never folded (and summed) twice. The
        delete is best-effort — the batch's Phase-2 delete re-attempts the same
        ids — so it deliberately does not abort the migration; the only window in
        which a weight could double-count is a crash strictly between the
        canonical write and this delete, a bounded and non-fatal ranking
        perturbation for a one-time migration.
        """
        for _attempt in range(3):
            try:
                current = await self.client.get(
                    index=self._edges_index, id=canonical_id
                )
            except NotFoundError:
                # Canonical vanished between the create-409 and now; recreate it
                # by merging the reverse sources together (nothing else to merge
                # against).
                reverse_sources = [source for _old_id, source in reverse_docs]
                recreated = {
                    **reverse_sources[0],
                    **_merge_edge_payloads(reverse_sources),
                }
                await self.client.index(
                    index=self._edges_index, id=canonical_id, body=recreated
                )
                await self._delete_folded_reverse_edges(reverse_docs)
                return
            base = current.get("_source", {})
            reverse_sources = [source for _old_id, source in reverse_docs]
            merged = {**base, **_merge_edge_payloads([base, *reverse_sources])}
            try:
                await self.client.index(
                    index=self._edges_index,
                    id=canonical_id,
                    body=merged,
                    if_seq_no=current["_seq_no"],
                    if_primary_term=current["_primary_term"],
                )
            except ConflictError:
                # A concurrent write changed the canonical doc; re-read and
                # re-merge so we never overwrite that write with stale data.
                continue
            await self._delete_folded_reverse_edges(reverse_docs)
            return
        raise RuntimeError(
            f"Canonical edge-id migration: could not merge into {canonical_id} "
            f"after retries in {self._edges_index}; aborting startup"
        )

    async def _delete_folded_reverse_edges(
        self, reverse_docs: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """Delete legacy reverse docs whose payload was just folded into the
        canonical, so a fail-fast re-scan never re-folds (and re-sums) them.

        Best-effort: a 404 means another run already removed it, and any other
        error is swallowed (logged) rather than raised — the migration's Phase-2
        bulk delete re-attempts these same ids, so failing here must not abort
        startup nor leave the canonical without its merged evidence.
        """
        for old_id, _source in reverse_docs:
            try:
                await self.client.delete(index=self._edges_index, id=old_id)
            except NotFoundError:
                pass
            except OpenSearchException as e:
                logger.warning(
                    f"[{self.workspace}] Canonical edge-id migration: could not "
                    f"delete folded reverse doc {old_id} in {self._edges_index} "
                    f"(Phase-2 delete will retry): {e}"
                )

    async def finalize(self):
        """Release the OpenSearch client connection."""
        if self.client is not None:
            await ClientManager.release_client(self.client)
            self.client = None

    # --- Basic queries ---

    async def has_node(self, node_id: str) -> bool:
        """Check whether a node exists in the graph."""
        if not self._indices_ready:
            return False
        try:
            return await self.client.exists(index=self._nodes_index, id=node_id)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return False
            # A whole-call transport error is NOT "the node doesn't exist" --
            # callers (e.g. entity merge/dedup) would otherwise treat a
            # confirmed-absent node the same as an unknown-state one.
            logger.error(f"[{self.workspace}] Error checking node existence: {e}")
            raise

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """Check whether an edge exists between two nodes.

        Startup migration is fail-fast, so after initialize() every edge is keyed
        by its canonical (sorted-pair) ``_id``. Point-check that single id with
        exists(), mirroring has_node() — real-time (translog-backed), independent
        of the index refresh cycle, no candidate-id fan-out.
        """
        if not self._indices_ready:
            return False
        try:
            edge_id = _canonical_edge_id(source_node_id, target_node_id)
            return await self.client.exists(index=self._edges_index, id=edge_id)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return False
            logger.error(f"[{self.workspace}] Error checking edge existence: {e}")
            raise

    async def node_degree(self, node_id: str) -> int:
        """Count the edge endpoints a node occupies.

        One count, not two. A self-loop would be counted once here and twice
        by ``node_degrees_batch`` below, but the graph is not allowed to hold
        one (``BaseGraphStorage.node_degree``), so no caller can observe the
        difference on data the contract admits. Excluding it at the query was
        measured and rejected -- see the contract for what it cost.

        The count API rather than a search or a delegation to
        ``node_degrees_batch`` (``test_node_degree_uses_count_api`` pins that
        choice): counting is cheaper than the aggregation search.
        """
        if not self._indices_ready:
            return 0
        try:
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            response = await self.client.count(
                index=self._edges_index,
                body={
                    "query": {
                        "bool": {
                            "should": [
                                {"term": {"source_node_id": node_id}},
                                {"term": {"target_node_id": node_id}},
                            ]
                        }
                    }
                },
            )
            return response.get("count", 0)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return 0
            logger.error(f"[{self.workspace}] Error counting node degree: {e}")
            raise

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """Sum of degrees of both endpoint nodes."""
        src_degree = await self.node_degree(src_id)
        tgt_degree = await self.node_degree(tgt_id)
        return src_degree + tgt_degree

    async def get_node(self, node_id: str) -> dict[str, str] | None:
        """Get a node document by ID, or None if not found."""
        if not self._indices_ready:
            return None
        try:
            response = await _mget_optional_doc(self.client, self._nodes_index, node_id)
            if response is None:
                return None
            doc = response["_source"]
            doc["_id"] = response["_id"]
            return doc
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return None
            logger.error(f"[{self.workspace}] Error getting node {node_id}: {e}")
            raise

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        """Get an edge between two nodes, or None.

        Edges are stored under their canonical (sorted-pair) ``_id`` once the
        fail-fast startup migration completes, so read that single id directly via
        mget — real-time (translog-backed), no candidate-id fan-out.
        """
        if not self._indices_ready:
            return None
        try:
            edge_id = _canonical_edge_id(source_node_id, target_node_id)
            response = await _mget_optional_doc(self.client, self._edges_index, edge_id)
            if response is None:
                return None
            result = response["_source"]
            result["_id"] = response["_id"]
            return result
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return None
            logger.error(
                f"[{self.workspace}] Error getting edge "
                f"{source_node_id}->{target_node_id}: {e}"
            )
            raise

    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        """Get all (source, target) edge tuples connected to a node.

        Returns None if the node does not exist; an existing node with no
        relations returns ``[]``. Answering ``[]`` for both would make a deleted
        entity indistinguishable from an isolated one — the BaseGraphStorage
        contract keeps them apart, even though no in-tree caller reads the
        distinction today. A transport error is neither value: it propagates,
        so "no neighbours" stays a positively confirmed fact (see
        test_opensearch_strict_reads).
        """
        if not self._indices_ready:
            return None
        try:
            # Existence is decided by the node index, before the edge scan —
            # never inferred from the edges. upsert_edge / upsert_edges_batch now
            # materialize both endpoints, so a dangling target should not arise
            # from new writes, but documents written before that change still can
            # carry one, and a read contract must not rest on a write-path
            # invariant anyway. Inferring existence from the edge scan would make
            # this method contradict has_node() on the same id, and delete_entity
            # 404s on has_node(). exists() is a real-time id lookup (no refresh
            # needed), and checking first skips the PIT scan for an absent node.
            if not await self.has_node(source_node_id):
                return None

            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            query = {
                "bool": {
                    "should": [
                        {"term": {"source_node_id": source_node_id}},
                        {"term": {"target_node_id": source_node_id}},
                    ]
                }
            }
            edges = []
            pit = await self.client.create_pit(
                index=self._edges_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": query,
                        "_source": ["source_node_id", "target_node_id"],
                        "size": 10000,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_composite_key(
                            "source_node_id", "target_node_id"
                        ),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    for hit in hits:
                        edges.append(
                            (
                                hit["_source"]["source_node_id"],
                                hit["_source"]["target_node_id"],
                            )
                        )
                    search_after = hits[-1]["sort"]
                    if len(hits) < 10000:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
            return edges
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return None
            logger.error(
                f"[{self.workspace}] Error getting node edges for {source_node_id}: {e}"
            )
            raise

    # --- Batch operations ---

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        """Batch-fetch multiple nodes by ID.

        An id is left out only when its mget item says ``found: false``. An
        item-level error or a short/malformed ``docs`` array raises (see
        ``_interpret_mget_item``), as in :meth:`has_nodes_batch`: callers read
        a missing key as "this node does not exist" and act on it.
        """
        if not node_ids or not self._indices_ready:
            return {}
        requested = list(dict.fromkeys(node_ids))
        try:
            response = await self.client.mget(
                index=self._nodes_index, body={"ids": requested}
            )
            docs = response.get("docs")
            if not isinstance(docs, list) or len(docs) != len(requested):
                raise RuntimeError(
                    f"OpenSearch mget for {len(requested)} node ids returned "
                    f"{len(docs) if isinstance(docs, list) else 'no'} items, "
                    f"expected exactly {len(requested)}"
                )
            result = {}
            for node_id, item in zip(requested, docs):
                interpreted = _interpret_mget_item(item, node_id)
                if interpreted is not None:
                    data = interpreted["_source"]
                    data["_id"] = interpreted["_id"]
                    result[node_id] = data
            return result
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return {}
            logger.error(f"[{self.workspace}] Error batch-getting nodes: {e}")
            raise

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], dict]:
        """Batch-fetch edges with one mget of their canonical ``_id``.

        Same contract as :meth:`get_edge` for every pair: keyed by the pair as
        requested, a direction-independent lookup, and an absent edge left out.
        A per-item error or a short/malformed ``docs`` array raises (see
        ``_interpret_mget_item``) rather than reading as absent.
        """
        if not pairs or not self._indices_ready:
            return {}
        edge_ids = list(
            dict.fromkeys(_canonical_edge_id(p["src"], p["tgt"]) for p in pairs)
        )
        try:
            response = await self.client.mget(
                index=self._edges_index, body={"ids": edge_ids}
            )
            docs = response.get("docs")
            if not isinstance(docs, list) or len(docs) != len(edge_ids):
                raise RuntimeError(
                    f"OpenSearch mget for {len(edge_ids)} edge ids returned "
                    f"{len(docs) if isinstance(docs, list) else 'no'} items, "
                    f"expected exactly {len(edge_ids)}"
                )
            found: dict[str, dict] = {}
            for edge_id, item in zip(edge_ids, docs):
                interpreted = _interpret_mget_item(item, edge_id)
                if interpreted is not None:
                    found[edge_id] = {
                        **interpreted["_source"],
                        "_id": interpreted["_id"],
                    }
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return {}
            logger.error(f"[{self.workspace}] Error batch-getting edges: {e}")
            raise
        result: dict[tuple[str, str], dict] = {}
        for pair in pairs:
            edge = found.get(_canonical_edge_id(pair["src"], pair["tgt"]))
            if edge is not None:
                result[(pair["src"], pair["tgt"])] = dict(edge)
        return result

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        """Batch-fetch edge counts for multiple nodes using aggregations."""
        if not node_ids:
            return {}
        # Seed before every empty-index exit so the batch contract remains the
        # same as node_degree(): each requested id gets an explicit zero.
        result = {nid: 0 for nid in node_ids}
        if not self._indices_ready:
            return result
        try:
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            # Use a single query with aggregations for both source and target
            body = {
                "size": 0,
                "query": {
                    "bool": {
                        "should": [
                            {"terms": {"source_node_id": node_ids}},
                            {"terms": {"target_node_id": node_ids}},
                        ]
                    }
                },
                # Each aggregation is wrapped in a `filter` so its bucket keys
                # are structurally confined to the requested ids. Without it the
                # `should` query admits any edge whose OTHER endpoint matched, so
                # `source_node_id` can take as many distinct values as the level
                # has neighbours -- far past any bucket budget derived from
                # len(node_ids). `terms` returns the top `size` buckets by
                # doc_count, so the overflow silently drops the LOW-degree
                # requested nodes, which then rank as degree 0 and fall back to
                # label order. Confined keys make `size: len(node_ids)` exact.
                "aggs": {
                    "source_degrees": {
                        "filter": {"terms": {"source_node_id": node_ids}},
                        "aggs": {
                            "ids": {
                                "terms": {
                                    "field": "source_node_id",
                                    "size": len(node_ids),
                                }
                            }
                        },
                    },
                    "target_degrees": {
                        "filter": {"terms": {"target_node_id": node_ids}},
                        "aggs": {
                            "ids": {
                                "terms": {
                                    "field": "target_node_id",
                                    "size": len(node_ids),
                                }
                            }
                        },
                    },
                },
            }
            response = await self.client.search(index=self._edges_index, body=body)
            # Membership against a set: callers now pass whole BFS levels here
            # (thousands of ids), and a list scan per bucket makes this loop
            # quadratic and blocks the event loop for seconds.
            requested = set(node_ids)
            # Seeded with zeros so every requested id gets an answer: a node
            # with no edges appears in neither aggregation, and the batch must
            # still report the 0 node_degree reports rather than omitting it.
            for agg_name in ("source_degrees", "target_degrees"):
                buckets = response["aggregations"][agg_name]["ids"]["buckets"]
                for bucket in buckets:
                    # The filter above already confines the keys; this stays as
                    # cheap defense against a stray key reaching the sum.
                    if bucket["key"] in requested:
                        result[bucket["key"]] = (
                            result.get(bucket["key"], 0) + bucket["doc_count"]
                        )
            return result
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return result
            logger.error(f"[{self.workspace}] Error batch-getting node degrees: {e}")
            raise

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        """Sum both endpoint degrees per pair, in ONE aggregation.

        The inherited default calls ``edge_degree`` per pair, which is two
        ``node_degree`` calls, each a separate awaited round trip -- so a query
        whose top entities carry a thousand distinct edges issued thousands of
        SERIAL count requests. Resolving the distinct ids once through
        ``node_degrees_batch`` replaces all of it with a single aggregation
        search, which is why that search being more expensive than a count does
        not decide this: it runs once instead of thousands of times. Same shape
        as ``pgtable_impl.edge_degrees_batch``.
        """
        if not edge_pairs:
            return {}
        all_ids = list({nid for pair in edge_pairs for nid in pair})
        # CHUNKED, not truncated. node_degrees_batch puts the whole list in four
        # `terms` clauses and asks for one bucket per id, so an unbounded call
        # breaches index.max_terms_count / search.max_buckets and FAILS the
        # query -- see _GRAPH_DEGREE_RANK_MAX_CANDIDATES. The BFS and
        # popular-label callers cap by slicing because they only need the top
        # candidates and admit fewer nodes than they rank; this caller needs a
        # degree for EVERY pair it was handed, and a sliced id would come back
        # as rank 0 rather than as its real degree. Sequential on purpose: the
        # point is replacing thousands of serial round trips with a handful,
        # not issuing a fan-out of aggregation searches at once.
        degrees: dict[str, int] = {}
        for start in range(0, len(all_ids), _GRAPH_DEGREE_RANK_MAX_CANDIDATES):
            chunk = all_ids[start : start + _GRAPH_DEGREE_RANK_MAX_CANDIDATES]
            degrees.update(await self.node_degrees_batch(chunk))
        return {(s, t): degrees.get(s, 0) + degrees.get(t, 0) for s, t in edge_pairs}

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        """Batch-fetch edge tuples for multiple nodes.

        A self-loop appears ONCE: one hit satisfies both endpoint branches of
        the ``should`` query, and listing it from each would report one edge as
        two (``BaseGraphStorage.get_node_edges``, and this class's own
        ``get_node_edges``, which returns it once).
        """
        result = {nid: [] for nid in node_ids}
        if not self._indices_ready:
            return result
        try:
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            query = {
                "bool": {
                    "should": [
                        {"terms": {"source_node_id": node_ids}},
                        {"terms": {"target_node_id": node_ids}},
                    ]
                }
            }
            pit = await self.client.create_pit(
                index=self._edges_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": query,
                        "_source": ["source_node_id", "target_node_id"],
                        "size": 10000,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_composite_key(
                            "source_node_id", "target_node_id"
                        ),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    for hit in hits:
                        src = hit["_source"]["source_node_id"]
                        tgt = hit["_source"]["target_node_id"]
                        if src in result:
                            result[src].append((src, tgt))
                        # A self-loop was already listed by the source branch
                        # above, so skip it here -- one edge, one tuple. Same
                        # guard as pgtable_impl.get_nodes_edges_batch.
                        if tgt in result and tgt != src:
                            result[tgt].append((src, tgt))
                    search_after = hits[-1]["sort"]
                    if len(hits) < 10000:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return result
            logger.error(f"[{self.workspace}] Error batch-getting node edges: {e}")
            raise
        return result

    # --- Upsert operations ---

    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        """Insert or update a node. Adds entity_id for PPL compatibility."""
        try:
            await self._ensure_indices_ready()
            doc = {k: v for k, v in node_data.items() if k != "_id"}
            doc["entity_id"] = node_id
            if node_data.get("source_id", ""):
                doc["source_ids"] = node_data["source_id"].split(GRAPH_FIELD_SEP)
            # No per-operation refresh: node reads use ID-based mget/exists
            # (translog, real-time). Search visibility after index_done_callback().
            await self.client.index(index=self._nodes_index, id=node_id, body=doc)
            self._nodes_dirty = True
        except OpenSearchException as e:
            # Swallowing here would let the pipeline believe this node was
            # persisted and mark the document processed -- raise so it is
            # marked failed and retried instead.
            logger.error(f"[{self.workspace}] Error upserting node {node_id}: {e}")
            raise

    async def _create_placeholder_node(self, node_id: str) -> None:
        """Insert an empty node document for an edge endpoint. Never overwrite.

        ``op_type=create`` is insert-only: a 409 means the endpoint already
        exists and we keep whatever it holds. ``upsert_node()`` cannot be used
        for this — it goes through the plain index API, which REPLACES the
        document, so an endpoint carrying a real description / entity_type /
        source_ids would be silently reduced to a bare placeholder.

        That matters twice over. The existence probe can only ever be a
        best-effort hint: a concurrent writer may create the endpoint between
        the probe and this call. Insert-only makes the placeholder write safe
        regardless of what the probe concluded, instead of trusting it.
        """
        try:
            await self.client.index(
                index=self._nodes_index,
                id=node_id,
                body={"entity_id": node_id},
                op_type="create",
            )
            self._nodes_dirty = True
        except ConflictError:
            # 409: the endpoint already exists. Nothing to do -- and nothing
            # lost, which is the whole point of create over index.
            pass

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        """Insert or update an edge keyed by a canonical (sorted-pair) ``_id``.

        The canonical id collapses ``(src, tgt)`` and ``(tgt, src)`` onto one
        document, so this is idempotent by construction: concurrent
        reciprocal writers overwrite the same ``_id`` (last-write-wins) instead
        of racing into two docs. No ``exists(reverse)`` read-then-write needed.

        New writes are always canonical, and the startup migration is fail-fast
        (the service does not start until every legacy doc is on its canonical
        id), so there is no need to delete a reverse-orientation doc on each
        write — the index is canonical before any write happens.
        """
        try:
            await self._ensure_indices_ready()
            # Materialize BOTH endpoints, not just the source. A target-only
            # endpoint would otherwise carry edges with no node document, and
            # that dangling state is externally visible: has_node() says absent
            # while the edge scan says connected, get_popular_labels ranks an id
            # get_node returns nothing for, and delete_entity 404s on an entity
            # whose edges are right there. NetworkXStorage.add_edge and
            # PGOpsGraphStorage both create both ends; this makes the document
            # backends agree. One mget for the pair, and existing nodes are left
            # untouched so real properties are never overwritten by a placeholder.
            endpoints = list(dict.fromkeys((source_node_id, target_node_id)))
            existing_endpoints = await self.has_nodes_batch(endpoints)
            for node_id in endpoints:
                if node_id not in existing_endpoints:
                    await self._create_placeholder_node(node_id)

            doc = self._edge_document(source_node_id, target_node_id, edge_data)
            if edge_data.get("source_id", ""):
                doc["source_ids"] = edge_data["source_id"].split(GRAPH_FIELD_SEP)

            edge_id = _canonical_edge_id(source_node_id, target_node_id)
            await self.client.index(index=self._edges_index, id=edge_id, body=doc)
            self._edges_dirty = True
        except OpenSearchException as e:
            # A transient failure here (including one propagated from the
            # has_node() existence check above) must not be reported as a
            # successful edge write -- raise so the pipeline marks the
            # document failed and retries, instead of silently proceeding
            # with a graph that never got the edge.
            logger.error(
                f"[{self.workspace}] Error upserting edge {source_node_id}->{target_node_id}: {e}"
            )
            raise

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        """Batch insert/update multiple nodes using the OpenSearch bulk API.

        Args:
            nodes: List of (node_id, node_data) tuples.
        """
        if not nodes:
            return
        try:
            await self._ensure_indices_ready()
            actions = []
            for node_id, node_data in nodes:
                doc = {k: v for k, v in node_data.items() if k != "_id"}
                doc["entity_id"] = node_id
                if node_data.get("source_id", ""):
                    doc["source_ids"] = node_data["source_id"].split(GRAPH_FIELD_SEP)
                actions.append(
                    {
                        "_op_type": "index",
                        "_index": self._nodes_index,
                        "_id": node_id,
                        "_source": doc,
                    }
                )
            await _run_chunked_async_bulk(
                self.client,
                actions,
                max_payload_bytes=self._max_upsert_payload_bytes,
                max_records_per_batch=self._max_upsert_records_per_batch,
                log_prefix=f"[{self.workspace}] {self.namespace} nodes:",
                what="node upsert",
                raise_on_error=True,
            )
            self._nodes_dirty = True
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error during batch node upsert: {e}")
            raise

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """Check existence of multiple nodes using a single mget request.

        Args:
            node_ids: List of node IDs to check.

        Returns:
            Set of node_ids CONFIRMED to exist in the graph.

        An id is reported absent only when its mget item says ``found: false``.
        OpenSearch answers an mget with HTTP 200 even when individual items
        failed (an unavailable shard yields an ``error`` object and no ``found``
        flag), and a short or malformed ``docs`` array is not evidence either:
        those raise, via the same ``_interpret_mget_item`` contract every other
        mget read in this file uses. Treating them as "absent" is what turns a
        transient blip into a fact — the edge-endpoint writers act on this set
        by creating placeholder nodes, and entity merge/dedup act on it too.
        """
        if not node_ids:
            return set()
        if not self._indices_ready:
            return set()
        try:
            response = await self.client.mget(
                index=self._nodes_index, body={"ids": node_ids}
            )
            docs = response.get("docs")
            if not isinstance(docs, list) or len(docs) != len(node_ids):
                raise RuntimeError(
                    f"OpenSearch mget for {len(node_ids)} node ids returned "
                    f"{len(docs) if isinstance(docs, list) else 'no'} items, "
                    f"expected exactly {len(node_ids)}"
                )
            return {
                node_id
                for node_id, item in zip(node_ids, docs)
                if _interpret_mget_item(item, node_id, require_source=False) is not None
            }
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return set()
            logger.error(f"[{self.workspace}] Error batch-checking node existence: {e}")
            raise

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """Batch insert/update multiple edges using the OpenSearch bulk API.

        Each edge is keyed by its canonical (sorted-pair) ``_id`` (see
        ``_canonical_edge_id``), so reciprocal directions collapse onto one
        document with no reverse-direction look-up. Edges that map to the same
        canonical id within this batch are deduplicated last-write-wins.

        Args:
            edges: List of (source_node_id, target_node_id, edge_data) tuples.
        """
        if not edges:
            return
        try:
            await self._ensure_indices_ready()

            # Both endpoints, not just the source — see upsert_edge for why a
            # target-only endpoint is externally visible as an inconsistency.
            endpoint_ids = list(
                dict.fromkeys(
                    node_id for src, tgt, _data in edges for node_id in (src, tgt)
                )
            )
            existing_endpoints = await self.has_nodes_batch(endpoint_ids)
            # Insert-only, exactly like _create_placeholder_node on the
            # single-edge path: upsert_nodes_batch would bulk-INDEX these, and a
            # replace would strip a real node back to a bare placeholder if the
            # probe raced a concurrent writer. A 409 here just means the
            # endpoint already exists, so it is filtered out below rather than
            # failing the batch.
            placeholder_actions = [
                {
                    "_op_type": "create",
                    "_index": self._nodes_index,
                    "_id": nid,
                    "_source": {"entity_id": nid},
                }
                for nid in endpoint_ids
                if nid not in existing_endpoints
            ]
            if placeholder_actions:
                _success, errors = await _run_chunked_async_bulk(
                    self.client,
                    placeholder_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_upsert_records_per_batch,
                    log_prefix=f"[{self.workspace}] {self.namespace} edges:",
                    what="edge endpoint placeholder create",
                    raise_on_error=False,
                )
                real_errors = [
                    e
                    for e in errors
                    if not (
                        isinstance(e, dict)
                        and isinstance(e.get("create"), dict)
                        and e["create"].get("status") == 409
                    )
                ]
                if real_errors:
                    raise RuntimeError(
                        f"[{self.workspace}] Failed to create edge endpoint "
                        f"placeholders: {real_errors[:3]}"
                    )
                self._nodes_dirty = True

            # Key every edge by its canonical id and dedupe within the batch
            # (last-write-wins) so a single bulk request carries one action per
            # logical edge regardless of direction.
            actions_by_id: dict[str, dict[str, Any]] = {}
            for src, tgt, edge_data in edges:
                doc = self._edge_document(src, tgt, edge_data)
                if edge_data.get("source_id", ""):
                    doc["source_ids"] = edge_data["source_id"].split(GRAPH_FIELD_SEP)
                edge_id = _canonical_edge_id(src, tgt)
                actions_by_id[edge_id] = {
                    "_op_type": "index",
                    "_index": self._edges_index,
                    "_id": edge_id,
                    "_source": doc,
                }
            actions = list(actions_by_id.values())
            await _run_chunked_async_bulk(
                self.client,
                actions,
                max_payload_bytes=self._max_upsert_payload_bytes,
                max_records_per_batch=self._max_upsert_records_per_batch,
                log_prefix=f"[{self.workspace}] {self.namespace} edges:",
                what="edge upsert",
                raise_on_error=True,
            )
            self._edges_dirty = True
        except OpenSearchException as e:
            # Same reasoning as upsert_edge: has_nodes_batch() above can now
            # raise on a transient error too, and either way a swallowed
            # failure here must not look like a successful batch write.
            logger.error(f"[{self.workspace}] Error during batch edge upsert: {e}")
            raise

    # --- Delete operations ---

    async def delete_node(self, node_id: str) -> None:
        """Delete a node and all its connected edges.

        Marks node and edge search views dirty so refresh happens lazily on the
        next search/count-based graph read. Uses conflicts="proceed" to
        tolerate already-deleted matches.
        """
        try:
            # Refresh edge search view so delete_by_query sees all un-flushed writes.
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            # Delete all edges referencing this node
            body = {
                "query": {
                    "bool": {
                        "should": [
                            {"term": {"source_node_id": node_id}},
                            {"term": {"target_node_id": node_id}},
                        ]
                    }
                }
            }
            try:
                await self.client.delete_by_query(
                    index=self._edges_index,
                    body=body,
                    params={"conflicts": "proceed"},
                )
                # Delete the node
                try:
                    await self.client.delete(index=self._nodes_index, id=node_id)
                except NotFoundError:
                    pass
            finally:
                # Marked once the write attempts are over, whatever their
                # outcome: a failure can follow writes that already landed,
                # and a mark set before them could be cleared by a concurrent
                # read's refresh while they are still in flight.
                self._nodes_dirty = True
                self._edges_dirty = True
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error deleting node {node_id}: {e}")
            raise

    async def remove_nodes(self, nodes: list[str]) -> None:
        """Batch-delete multiple nodes and their connected edges.

        Marks node and edge search views dirty so refresh happens lazily on the
        next search/count-based graph read. Uses conflicts="proceed" to
        tolerate already-deleted matches. Raises when any node delete is
        rejected (a 404 counts as deleted); ``delete_by_query`` needs no item
        check because the server answers non-2xx when it records a failure.
        """
        if not nodes:
            return
        logger.info(f"[{self.workspace}] Deleting {len(nodes)} nodes")
        try:
            # Refresh edge search view so delete_by_query sees all un-flushed writes.
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            # Delete edges
            body = {
                "query": {
                    "bool": {
                        "should": [
                            {"terms": {"source_node_id": nodes}},
                            {"terms": {"target_node_id": nodes}},
                        ]
                    }
                }
            }
            actions = [
                {"_op_type": "delete", "_index": self._nodes_index, "_id": nid}
                for nid in nodes
            ]
            try:
                await self.client.delete_by_query(
                    index=self._edges_index,
                    body=body,
                    params={"conflicts": "proceed"},
                )
                # Delete nodes
                _, failed = await _run_chunked_async_bulk(
                    self.client,
                    actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_delete_records_per_batch,
                    log_prefix=f"[{self.workspace}] {self.namespace} nodes:",
                    what="node delete",
                    raise_on_error=False,
                )
            finally:
                # Marked once the write attempts are over, whatever their
                # outcome: a failure can follow writes that already landed,
                # and a mark set before them could be cleared by a concurrent
                # read's refresh while they are still in flight.
                self._nodes_dirty = True
                self._edges_dirty = True
            _raise_bulk_delete_failures(
                failed, context=f"[{self.workspace}] node delete"
            )
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error removing nodes: {e}")
            raise

    async def remove_edges(self, edges: list[tuple[str, str]]) -> None:
        """Batch-delete multiple edges by canonical ID (real-time).

        Startup migration is fail-fast, so every edge is keyed by its canonical
        (sorted-pair) ``_id``. Delete that single id per edge — dedup via a set so
        reciprocal inputs ``(A,B)`` and ``(B,A)`` collapse to one delete op. The
        raw bulk API answers 200 even when items fail, so every item is checked:
        a 404 counts as deleted, any other failure raises.

        Marks edge search views dirty so refresh happens lazily on the next
        search/count-based graph read.
        """
        if not edges:
            return
        logger.info(f"[{self.workspace}] Deleting {len(edges)} edges")
        try:
            edge_ids = {_canonical_edge_id(src, tgt) for src, tgt in edges}
            operations = [
                {
                    "delete": {
                        "_index": self._edges_index,
                        "_id": edge_id,
                    }
                }
                for edge_id in edge_ids
            ]
            # The raw bulk API does not auto-chunk (unlike helpers.async_bulk),
            # so split the operation list by the delete record-count cap to keep
            # each request bounded (mirrors mongo_impl's chunked delete_many).
            chunk = (
                self._max_delete_records_per_batch
                if self._max_delete_records_per_batch > 0
                else len(operations)
            )
            if len(operations) > chunk:
                logger.info(
                    f"[{self.workspace}] {self.namespace} edges: edge delete "
                    f"{len(operations)} ops split into bulk chunks (chunk={chunk})"
                )
            try:
                for i in range(0, len(operations), chunk):
                    response = await self.client.bulk(body=operations[i : i + chunk])
                    _raise_bulk_delete_failures(
                        response["items"],
                        context=f"[{self.workspace}] edge delete",
                    )
            finally:
                # Marked once the write attempts are over, whatever their
                # outcome: a failure can follow writes that already landed,
                # and a mark set before them could be cleared by a concurrent
                # read's refresh while they are still in flight.
                self._edges_dirty = True
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error removing edges: {e}")
            raise

    # --- Query operations ---

    async def get_all_labels(self) -> list[str]:
        """Get all node IDs (entity names) sorted alphabetically."""
        if not self._indices_ready:
            return []
        try:
            await self._refresh_graph_indices_if_dirty(refresh_nodes=True)
            labels = []
            pit = await self.client.create_pit(
                index=self._nodes_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "_source": False,
                        "size": 10000,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_field("entity_id"),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    for hit in hits:
                        labels.append(hit["_id"])
                    search_after = hits[-1]["sort"]
                    if len(hits) < 10000:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
            labels.sort()
            return labels
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return []
            logger.error(f"[{self.workspace}] Error getting all labels: {e}")
            raise

    async def iter_labels(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self._indices_ready:
            return
        try:
            await self._refresh_graph_indices_if_dirty(refresh_nodes=True)
            pit = await self.client.create_pit(
                index=self._nodes_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "_source": False,
                        "size": min(batch_size, 10000),
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_field("entity_id"),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    yield [hit["_id"] for hit in hits]
                    search_after = hits[-1]["sort"]
                    if len(hits) < min(batch_size, 10000):
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return
            logger.error(f"[{self.workspace}] Error iterating labels: {e}")
            raise

    async def _collect_node_ids(
        self,
        limit: int,
        exclude_ids: set[str] | None = None,
        ordered: bool = False,
    ) -> list[str]:
        """Collect up to `limit` node IDs, optionally skipping known IDs.

        `ordered` scans in ``entity_id`` ascending order. Pass it whenever the
        scan STOPS EARLY on a set whose members tie, because then the visit
        order IS the tie-break: neither default path provides one. The
        unexcluded fast path sends no sort at all, and the PIT path's
        ``_pit_sort_with_field`` is a pagination tiebreaker that collapses to
        ``_shard_doc`` on OpenSearch >= 3.3 — shard order. See
        :meth:`_collect_isolated_labels`, which spells the sort out for exactly
        this reason. ``entity_id`` mirrors ``_id`` and so is a total order,
        which is also what makes it usable as the ``search_after`` key.

        Leave it off when the caller takes every node it can reach, where the
        order cannot change which nodes come back.
        """
        if limit <= 0:
            return []

        excluded = exclude_ids or set()
        if not excluded and limit <= 10000:
            body = {
                "query": {"match_all": {}},
                "_source": False,
                "size": limit,
            }
            if ordered:
                body["sort"] = [{"entity_id": {"order": "asc"}}]
            resp = await self.client.search(index=self._nodes_index, body=body)
            return [hit["_id"] for hit in resp["hits"]["hits"]]

        node_ids: list[str] = []
        pit = await self.client.create_pit(
            index=self._nodes_index, params={"keep_alive": "1m"}
        )
        pit_id = pit["pit_id"]
        try:
            search_after = None
            while len(node_ids) < limit:
                body = {
                    "query": {"match_all": {}},
                    "_source": False,
                    "size": 10000,
                    "pit": {"id": pit_id, "keep_alive": "1m"},
                    "sort": (
                        [{"entity_id": {"order": "asc"}}]
                        if ordered
                        else _pit_sort_with_field("entity_id")
                    ),
                }
                if search_after:
                    body["search_after"] = search_after
                resp = await self.client.search(body=body)
                hits = resp["hits"]["hits"]
                if not hits:
                    break
                for hit in hits:
                    node_id = hit["_id"]
                    if node_id in excluded:
                        continue
                    node_ids.append(node_id)
                    if len(node_ids) >= limit:
                        break
                search_after = hits[-1].get("sort")
                if len(hits) < 10000:
                    break
        finally:
            try:
                await self.client.delete_pit(body={"pit_id": [pit_id]})
            except Exception:
                pass

        return node_ids

    @staticmethod
    def _edge_depth(edge: dict[str, Any]) -> int:
        """Traversal depth of an edge row, defaulting to 0 when unusable."""
        depth = edge.get("_depth", edge.get("depth", 0))
        try:
            return int(depth)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _edge_rank_key(edge: dict[str, Any]) -> tuple[int, float]:
        """Rank traversal edges by shallower depth first, then higher weight."""
        depth_value = OpenSearchGraphStorage._edge_depth(edge)

        weight = edge.get("weight", 0)
        try:
            weight_value = float(weight)
        except (TypeError, ValueError):
            weight_value = 0.0

        return (depth_value, -weight_value)

    async def _extend_with_existing_nodes(
        self,
        candidate_ids: list[str],
        limit: int,
        result: KnowledgeGraph,
        accepted: list[str],
    ) -> None:
        """Append the candidates that really have node documents, up to `limit`.

        `mget` answers in request order, so consuming it in order preserves
        whatever ranking `candidate_ids` arrived in.

        Asks for the current shortfall first and for the remainder only if that
        did not fill it, so at most two round trips. Requesting the whole list
        up front would fetch a document per candidate: filling the handful of
        slots a few dangling ids vacated would pull the entire rest of the
        ranked band, up to `limit` documents, to place a few nodes. On the
        first (cutoff-sized) call the shortfall IS the whole list, so that one
        stays a single mget.
        """
        if not candidate_ids or len(accepted) >= limit:
            return

        head = candidate_ids[: limit - len(accepted)]
        # Two chunks, never more: chunking per shortfall in a loop would degrade
        # to a round trip per remaining slot when most of the band is dangling.
        for chunk in (head, candidate_ids[len(head) :]):
            if not chunk or len(accepted) >= limit:
                break
            resp = await self.client.mget(index=self._nodes_index, body={"ids": chunk})
            for doc in resp["docs"]:
                if len(accepted) >= limit:
                    break
                if doc.get("found"):
                    accepted.append(doc["_id"])
                    result.nodes.append(
                        self._construct_graph_node(doc["_id"], doc["_source"])
                    )

    async def _append_edges_between_nodes(
        self, node_ids: list[str], result: KnowledgeGraph
    ) -> None:
        """Append all edges whose source and target are both in `node_ids`."""
        if not node_ids:
            return

        edge_query = {
            "bool": {
                "must": [
                    {"terms": {"source_node_id": node_ids}},
                    {"terms": {"target_node_id": node_ids}},
                ]
            }
        }
        seen_edges = set()
        pit = await self.client.create_pit(
            index=self._edges_index, params={"keep_alive": "1m"}
        )
        pit_id = pit["pit_id"]
        try:
            search_after = None
            while True:
                edge_body = {
                    "query": edge_query,
                    "size": 10000,
                    "pit": {"id": pit_id, "keep_alive": "1m"},
                    "sort": _pit_sort_with_composite_key(
                        "source_node_id", "target_node_id"
                    ),
                }
                if search_after:
                    edge_body["search_after"] = search_after
                edge_resp = await self.client.search(body=edge_body)
                hits = edge_resp["hits"]["hits"]
                if not hits:
                    break
                for hit in hits:
                    e = hit["_source"]
                    eid = f"{e['source_node_id']}-{e['target_node_id']}"
                    if eid not in seen_edges:
                        seen_edges.add(eid)
                        result.edges.append(self._construct_graph_edge(eid, e))
                search_after = hits[-1].get("sort")
                if len(hits) < 10000:
                    break
        finally:
            try:
                await self.client.delete_pit(body={"pit_id": [pit_id]})
            except Exception:
                pass

    def _construct_graph_node(self, node_id, node_data: dict) -> KnowledgeGraphNode:
        return KnowledgeGraphNode(
            id=node_id,
            labels=[node_id],
            properties={
                k: v
                for k, v in node_data.items()
                if k
                not in (
                    "_id",
                    "source_ids",
                    "connected_edges",
                    "edge_count",
                )
            },
        )

    def _construct_graph_edge(self, edge_id: str, edge: dict) -> KnowledgeGraphEdge:
        return KnowledgeGraphEdge(
            id=edge_id,
            type=edge.get("relationship", ""),
            source=edge["source_node_id"],
            target=edge["target_node_id"],
            properties={
                k: v
                for k, v in edge.items()
                if k
                not in (
                    "_id",
                    "source_node_id",
                    "target_node_id",
                    _EDGE_ENDPOINTS_FIELD,
                    "relationship",
                    "source_ids",
                )
            },
        )

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int = None,
    ) -> KnowledgeGraph:
        """Retrieve a subgraph via PPL graphlookup (if available) or client-side BFS."""
        if not self._indices_ready:
            return KnowledgeGraph()
        if max_nodes is None:
            max_nodes = self.global_config.get("max_graph_nodes", 1000)
        else:
            max_nodes = min(max_nodes, self.global_config.get("max_graph_nodes", 1000))

        result = KnowledgeGraph()
        start = time.perf_counter()

        try:
            await self._refresh_graph_indices_if_dirty(
                refresh_nodes=True, refresh_edges=True
            )
            if node_label == "*":
                result = await self._get_knowledge_graph_all(max_nodes)
            elif self._ppl_graphlookup_available:
                result = await self._bfs_subgraph_ppl(node_label, max_depth, max_nodes)
            else:
                result = await self._bfs_subgraph(node_label, max_depth, max_nodes)

            duration = time.perf_counter() - start
            logger.info(
                f"[{self.workspace}] Subgraph query in {duration:.4f}s | "
                f"Nodes: {len(result.nodes)} | Edges: {len(result.edges)} | Truncated: {result.is_truncated}"
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return KnowledgeGraph()
            logger.error(f"[{self.workspace}] Graph query failed: {e}")
            raise

        return result

    async def _get_knowledge_graph_all(self, max_nodes: int) -> KnowledgeGraph:
        """Get all nodes (up to max_nodes, ranked by degree) and their interconnecting edges."""
        result = KnowledgeGraph()
        if not self._indices_ready:
            return result
        try:
            total = (await self.client.count(index=self._nodes_index))["count"]
            result.is_truncated = total > max_nodes

            if result.is_truncated:
                # Twice max_nodes candidates: the cutoff is applied below only
                # AFTER dangling endpoints are dropped, and the refill pass
                # needs ranked ids past the cutoff to draw from. A missing edge
                # index yields an empty map: every entity ties at degree 0 and
                # the isolated top-up below fills the band from the node index;
                # the edge pass at the end then finds the index missing too and
                # returns the nodes it collected.
                degree_map = await self._degree_map_from_edge_index(max_nodes * 2)
                # Degree descending, then label ascending — the BaseGraphStorage
                # tie-break, and the same ordering get_popular_labels uses.
                # Sorting on the degree alone is stable, so the equal-degree
                # band at the max_nodes cutoff was cut in aggregation bucket
                # order: which entities the caller saw depended on how the
                # buckets happened to come back.
                #
                # Exact once `endpoints` is backfilled: one bucket per entity
                # holding its undirected degree, so the candidate set is the
                # global top by degree. On an index still awaiting the backfill
                # _degree_map_from_edge_index falls back to the union of two
                # separately truncated top-N lists and the ranking stays
                # approximate (docs/design/OpenSearchDegreeRanking.md).
                ranked_ids = sorted(
                    degree_map, key=lambda label: (-degree_map[label], label)
                )
            else:
                # Everything fits, so this takes every node it can reach and the
                # scan order cannot change the answer: no `ordered` needed.
                ranked_ids = await self._collect_node_ids(max_nodes)

            # Resolve existence BEFORE applying the cutoff, the rule _bfs_subgraph
            # already follows: these ids are edge ENDPOINTS, and upsert_edge only
            # guarantees the source node exists, so a candidate can be a dangling
            # id with no node document. Slicing first let such an id consume a
            # real node's slot and shrink the answer -- reachable as soon as ties
            # break on the label, because a dangling label sorts like any other.
            accepted_ids: list[str] = []
            await self._extend_with_existing_nodes(
                ranked_ids[:max_nodes], max_nodes, result, accepted_ids
            )
            if len(accepted_ids) < max_nodes:
                # Refill from the rest of the ranked band first: falling straight
                # through to the node-index top-up below would replace a dropped
                # candidate with an arbitrary node instead of the next-ranked one.
                await self._extend_with_existing_nodes(
                    ranked_ids[max_nodes:], max_nodes, result, accepted_ids
                )
            if result.is_truncated and len(accepted_ids) < max_nodes:
                # The ranked band only names entities that appear in the edge
                # index; isolated ones fill whatever it left over. `ordered`
                # because this scan stops as soon as the slots are full and its
                # candidates all tie at degree 0 -- the visit order IS the
                # tie-break here, and neither default scan path provides one.
                await self._extend_with_existing_nodes(
                    await self._collect_node_ids(
                        max_nodes - len(accepted_ids),
                        exclude_ids=set(accepted_ids),
                        ordered=True,
                    ),
                    max_nodes,
                    result,
                    accepted_ids,
                )

            await self._append_edges_between_nodes(accepted_ids, result)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return result
            logger.error(f"[{self.workspace}] Error in get_knowledge_graph_all: {e}")
            raise
        return result

    async def _bfs_subgraph_ppl(
        self, start_label: str, max_depth: int, max_nodes: int
    ) -> KnowledgeGraph:
        """Server-side BFS using PPL graphlookup command.

        Queries the nodes index for the start node, then uses graphLookup to traverse
        the edges index with bidirectional BFS. Uses `flatten` to unnest results and
        `depthField` for depth-based sorting. Falls back to client-side BFS on failure.
        """
        result = KnowledgeGraph()

        # Verify start node exists
        start_node = await self.get_node(start_label)
        if not start_node:
            return result

        result.nodes.append(self._construct_graph_node(start_label, start_node))

        if max_depth == 0:
            return result

        # PPL maxDepth=0 means 1 hop (direct match), so max_depth-1
        ppl_depth = max(0, max_depth - 1)
        escaped = self._escape_ppl(start_label)
        ppl_query = (
            f"source = {self._nodes_index}"
            f" | where entity_id = '{escaped}'"
            f" | graphLookup {self._edges_index}"
            f" start=entity_id"
            f" edge=target_node_id<->source_node_id"
            f" maxDepth={ppl_depth}"
            f" depthField=_depth"
            f" usePIT=true"
            f" as connected_edges"
        )

        try:
            resp = await self.client.transport.perform_request(
                "POST",
                "/_plugins/_ppl",
                body={"query": ppl_query},
            )
        except Exception as e:
            logger.warning(
                f"[{self.workspace}] PPL graphlookup failed, falling back to client BFS: {e}"
            )
            return await self._bfs_subgraph(start_label, max_depth, max_nodes)

        # Parse PPL response — schema-driven to avoid fragile positional access
        try:
            datarows = resp.get("datarows", [])
            schema = [col["name"] for col in resp.get("schema", [])]
            ce_idx = (
                schema.index("connected_edges") if "connected_edges" in schema else -1
            )

            # Collect all edge rows from connected_edges arrays
            all_edge_rows = []
            for row in datarows:
                edges_arr = row[ce_idx] if ce_idx >= 0 else []
                if isinstance(edges_arr, list):
                    all_edge_rows.extend(edges_arr)

            if not all_edge_rows:
                return result

            if isinstance(all_edge_rows[0], dict):
                sorted_edge_rows = sorted(all_edge_rows, key=self._edge_rank_key)
            else:
                # Positional array — column positions are unknown, fall back to client BFS
                logger.warning(
                    f"[{self.workspace}] PPL returned positional arrays, falling back to client BFS"
                )
                return await self._bfs_subgraph(start_label, max_depth, max_nodes)

        except (KeyError, IndexError, TypeError, ValueError) as e:
            logger.warning(
                f"[{self.workspace}] Error parsing PPL response, falling back: {e}"
            )
            return await self._bfs_subgraph(start_label, max_depth, max_nodes)

        # _edge_rank_key settles depth but leaves same-depth nodes in edge-weight
        # order, so bucket by depth and rank each bucket on the node instead.
        levels: dict[int, list[str]] = {}
        discovered_nodes = {start_label}
        for edge_row in sorted_edge_rows:
            depth = self._edge_depth(edge_row)
            for node_id in (
                edge_row.get("source_node_id"),
                edge_row.get("target_node_id"),
            ):
                if not node_id or node_id in discovered_nodes:
                    continue
                discovered_nodes.add(node_id)
                levels.setdefault(depth, []).append(node_id)

        # Only the level straddling the cap competes for the remaining slots:
        # shallower levels are admitted whole and deeper ones never survive, so
        # ranking either would cost terms/bucket budget for no change in output.
        degrees: dict[str, int] = {}
        if len(discovered_nodes) > max_nodes:
            remaining = max_nodes - 1
            for depth in sorted(levels):
                # No slots left: this level and every deeper one are sliced off
                # whole by `ranked[: max_nodes - 1]` below, so ranking them
                # cannot change the output. Also covers max_nodes <= 1, where
                # nothing but start_label is ever admitted.
                if remaining <= 0:
                    break
                level = levels[depth]
                if len(level) > remaining:
                    degrees = await self.node_degrees_batch(
                        level[:_GRAPH_DEGREE_RANK_MAX_CANDIDATES]
                    )
                    break
                remaining -= len(level)

        ranked = [
            node_id
            for depth in sorted(levels)
            for node_id in sorted(
                levels[depth], key=lambda nid: (-degrees.get(nid, 0), nid)
            )
        ]
        # max(..., 0) keeps a max_nodes of 0 from slicing off the tail instead
        # of admitting nothing.
        ordered_node_ids = [start_label] + ranked[: max(max_nodes - 1, 0)]

        result.is_truncated = len(discovered_nodes) > max_nodes

        # Batch fetch node data (start node already added)
        new_node_ids = [nid for nid in ordered_node_ids if nid != start_label]
        if new_node_ids:
            node_resp = await self.client.mget(
                index=self._nodes_index, body={"ids": new_node_ids}
            )
            for doc in node_resp["docs"]:
                if doc.get("found"):
                    result.nodes.append(
                        self._construct_graph_node(doc["_id"], doc["_source"])
                    )

        await self._append_edges_between_nodes(ordered_node_ids, result)

        return result

    @staticmethod
    def _escape_ppl(value: str) -> str:
        """Escape a string for safe inclusion in a PPL single-quoted literal.

        Escapes backslashes, single quotes, and control characters that could
        interfere with PPL query parsing.
        """
        value = value.replace("\\", "\\\\").replace("'", "\\'")
        # Strip control characters that could break the PPL string literal
        value = value.replace("\n", " ").replace("\r", " ").replace("\t", " ")
        return value

    @staticmethod
    def _escape_wildcard(value: str) -> str:
        """Escape OpenSearch wildcard special characters in user input.

        Escapes \\, *, and ? so they are treated as literal characters
        rather than wildcard operators, preventing DoS via expensive patterns.
        """
        # Escape backslash first, then wildcard metacharacters
        return value.replace("\\", "\\\\").replace("*", "\\*").replace("?", "\\?")

    async def _bfs_subgraph(
        self, start_label: str, max_depth: int, max_nodes: int
    ) -> KnowledgeGraph:
        """BFS traversal from a starting node, batching neighbor lookups per level."""
        result = KnowledgeGraph()
        seen_nodes = set()

        # Verify start node exists
        start_node = await self.get_node(start_label)
        if not start_node:
            return result

        seen_nodes.add(start_label)
        result.nodes.append(self._construct_graph_node(start_label, start_node))

        truncated_by_cap = False
        current_level = [start_label]
        for _ in range(max_depth):
            if not current_level:
                break

            # Batch fetch all edges for current level
            body = {
                "query": {
                    "bool": {
                        "should": [
                            {"terms": {"source_node_id": current_level}},
                            {"terms": {"target_node_id": current_level}},
                        ]
                    }
                },
                "_source": ["source_node_id", "target_node_id"],
                "size": 10000,
            }
            # No try/except here: a transport error must propagate rather than
            # being read as "no more neighbors," which would silently truncate
            # the subgraph while is_truncated stays False (looks complete).
            resp = await self.client.search(index=self._edges_index, body=body)

            # Ordered + deduped (mget needs a JSON-serializable list, and a
            # candidate must be excluded from seen_nodes here at construction
            # time -- not "later" -- or an already-collected node reachable
            # via a reverse edge would resurface next round and re-trip the
            # cap check below on a node that isn't actually new).
            next_level_candidates = []
            next_level_seen = set()
            for hit in resp["hits"]["hits"]:
                src = hit["_source"]["source_node_id"]
                tgt = hit["_source"]["target_node_id"]
                for candidate in (src, tgt):
                    if candidate not in seen_nodes and candidate not in next_level_seen:
                        next_level_seen.add(candidate)
                        next_level_candidates.append(candidate)

            # Resolve which candidates are real nodes before making any
            # capacity decision: an edge only guarantees its source node
            # exists (see upsert_edge), so a candidate may be a dangling
            # target with no node document. Deciding truncation/capacity from
            # raw edge endpoints would let a dangling id steal a real node's
            # slot, or falsely report truncation when nothing real was cut.
            real_docs = []
            if next_level_candidates:
                node_resp = await self.client.mget(
                    index=self._nodes_index, body={"ids": next_level_candidates}
                )
                real_docs = [
                    doc
                    for doc in node_resp["docs"]
                    if doc.get("found") and doc["_id"] not in seen_nodes
                ]

            # mget answers in request order, so an overflowing level needs the
            # contract's ranking before the cap reads it. Only an overflowing
            # level pays: a level that fits is admitted whole, and the contract
            # binds which nodes survive, not their order.
            # The candidate cap matters more here than on the PPL path: the
            # level edge query asks for `size: 10000`, so a level can carry up
            # to ~20k endpoints, past both `index.max_terms_count` and the
            # bucket budget the degree aggregations request.
            # Gate on the slots actually left rather than on level overflow
            # alone: once the cap is full nothing here can be admitted, so the
            # ranking would buy an aggregation over up to
            # _GRAPH_DEGREE_RANK_MAX_CANDIDATES ids and change no output. The
            # mget above stays unconditional -- a full-cap level still has to
            # resolve real nodes to report truncation honestly.
            remaining = max_nodes - len(seen_nodes)
            if 0 < remaining < len(real_docs):
                level_degrees = await self.node_degrees_batch(
                    [
                        doc["_id"]
                        for doc in real_docs[:_GRAPH_DEGREE_RANK_MAX_CANDIDATES]
                    ]
                )
                real_docs.sort(
                    key=lambda doc: (-level_degrees.get(doc["_id"], 0), doc["_id"])
                )

            new_docs = []
            for doc in real_docs:
                if len(seen_nodes) + len(new_docs) >= max_nodes:
                    truncated_by_cap = True
                    break
                new_docs.append(doc)

            for doc in new_docs:
                seen_nodes.add(doc["_id"])
                result.nodes.append(
                    self._construct_graph_node(doc["_id"], doc["_source"])
                )

            # Truncation is already proven, so the next level cannot admit
            # anything and its edge query + mget would buy nothing. Note the
            # condition: breaking on `len(seen_nodes) >= max_nodes` instead
            # would skip the probe that turns an exact fill into a truthful
            # is_truncated, which is exactly the level this loop must still see.
            if truncated_by_cap:
                break

            current_level = [doc["_id"] for doc in new_docs]

        # Fetch all edges between seen nodes using PIT scrolling
        all_ids = list(seen_nodes)
        if all_ids:
            # No try/except here either -- same reasoning as the level-fetch
            # above: a partial edge fetch must not be mistaken for a complete
            # (but small) subgraph.
            await self._append_edges_between_nodes(all_ids, result)

        result.is_truncated = truncated_by_cap
        return result

    async def get_all_nodes(self) -> list[dict]:
        """Get all nodes with their properties."""
        if not self._indices_ready:
            return []
        try:
            await self._refresh_graph_indices_if_dirty(refresh_nodes=True)
            nodes = []
            pit = await self.client.create_pit(
                index=self._nodes_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "size": 10000,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_field("entity_id"),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    for hit in hits:
                        node = hit["_source"]
                        node["id"] = hit["_id"]
                        nodes.append(node)
                    search_after = hits[-1]["sort"]
                    if len(hits) < 10000:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
            return nodes
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return []
            logger.error(f"[{self.workspace}] Error getting all nodes: {e}")
            raise

    async def get_all_edges(self) -> list[dict]:
        """Get all edges with source/target fields added."""
        if not self._indices_ready:
            return []
        try:
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            edges = []
            pit = await self.client.create_pit(
                index=self._edges_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "size": 10000,
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_composite_key(
                            "source_node_id", "target_node_id"
                        ),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    for hit in hits:
                        edge = hit["_source"]
                        edge["source"] = edge.get("source_node_id")
                        edge["target"] = edge.get("target_node_id")
                        edges.append(edge)
                    search_after = hits[-1]["sort"]
                    if len(hits) < 10000:
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
            return edges
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return []
            logger.error(f"[{self.workspace}] Error getting all edges: {e}")
            raise

    async def iter_nodes(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self._indices_ready:
            return
        try:
            await self._refresh_graph_indices_if_dirty(refresh_nodes=True)
            pit = await self.client.create_pit(
                index=self._nodes_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "size": min(batch_size, 10000),
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_field("entity_id"),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    batch: list[dict] = []
                    for hit in hits:
                        node = dict(hit["_source"])
                        node["id"] = hit["_id"]
                        batch.append(node)
                    yield batch
                    search_after = hits[-1]["sort"]
                    if len(hits) < min(batch_size, 10000):
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return
            logger.error(f"[{self.workspace}] Error iterating nodes: {e}")
            raise

    async def iter_edges(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self._indices_ready:
            return
        try:
            await self._refresh_graph_indices_if_dirty(refresh_edges=True)
            pit = await self.client.create_pit(
                index=self._edges_index, params={"keep_alive": "1m"}
            )
            pit_id = pit["pit_id"]
            try:
                search_after = None
                while True:
                    body = {
                        "query": {"match_all": {}},
                        "size": min(batch_size, 10000),
                        "pit": {"id": pit_id, "keep_alive": "1m"},
                        "sort": _pit_sort_with_composite_key(
                            "source_node_id", "target_node_id"
                        ),
                    }
                    if search_after:
                        body["search_after"] = search_after
                    response = await self.client.search(body=body)
                    hits = response["hits"]["hits"]
                    if not hits:
                        break
                    batch: list[dict] = []
                    for hit in hits:
                        edge = dict(hit["_source"])
                        edge["source"] = edge.get("source_node_id")
                        edge["target"] = edge.get("target_node_id")
                        batch.append(edge)
                    yield batch
                    search_after = hits[-1]["sort"]
                    if len(hits) < min(batch_size, 10000):
                        break
            finally:
                try:
                    await self.client.delete_pit(body={"pit_id": [pit_id]})
                except Exception:
                    pass
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return
            logger.error(f"[{self.workspace}] Error iterating edges: {e}")
            raise

    async def _collect_isolated_labels(
        self, needed: int, connected: set[str]
    ) -> list[str]:
        """Scan the node index in label order for entities that have no edges.

        Only reached when the connected entities do not already fill the caller's
        limit, so a large graph never pays for this pass. The scan stops as soon
        as ``needed`` labels are collected, which is what makes the scan order
        load-bearing: these labels all tie at degree 0, so the order they are
        visited in IS the tie-break, and it must be ``entity_id`` ascending like
        every other backend's.

        That is why the sort is spelled out here instead of reusing
        ``_pit_sort_with_field``: that helper is a pagination tiebreaker and
        collapses to ``_shard_doc`` on OpenSearch >= 3.3, i.e. shard order.
        ``get_all_labels`` can use it because it reads every page and re-sorts in
        Python afterwards; an early-exit scan cannot — it would return an
        arbitrary shard-ordered subset and omit alphabetically earlier labels.
        ``entity_id`` is unique (it mirrors ``_id``), so it is a total order and
        needs no extra tiebreaker for ``search_after``.
        """
        if needed <= 0:
            return []
        await self._refresh_graph_indices_if_dirty(refresh_nodes=True)
        isolated: list[str] = []
        pit = await self.client.create_pit(
            index=self._nodes_index, params={"keep_alive": "1m"}
        )
        pit_id = pit["pit_id"]
        try:
            search_after = None
            while len(isolated) < needed:
                body = {
                    "query": {"match_all": {}},
                    "_source": False,
                    "size": 10000,
                    "pit": {"id": pit_id, "keep_alive": "1m"},
                    "sort": [{"entity_id": {"order": "asc"}}],
                }
                if search_after:
                    body["search_after"] = search_after
                response = await self.client.search(body=body)
                hits = response["hits"]["hits"]
                if not hits:
                    break
                for hit in hits:
                    if hit["_id"] not in connected:
                        isolated.append(hit["_id"])
                        if len(isolated) >= needed:
                            break
                search_after = hits[-1]["sort"]
                if len(hits) < 10000:
                    break
        finally:
            try:
                await self.client.delete_pit(body={"pit_id": [pit_id]})
            except Exception:
                pass
        return isolated

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """Get node labels ranked by edge degree (most connected first).

        Isolated (degree-0) entities rank last but are still returned: the
        degree aggregation runs on the edge index, where an entity with no
        relations has no document at all, so ranking from the edge side alone
        silently excluded them. NetworkXStorage ranks the whole node set, and a
        graph whose entities carry no relations must not report an empty list.

        A missing EDGE index is an empty edge set, not a missing graph: the
        ranking then comes from the node scan alone, the way the Mongo backend
        reads a missing edge collection. Only a missing NODE index answers
        ``[]``. The mark is still set -- see ``_mark_indices_missing`` for why,
        and for the repeat-call residue it leaves.
        """
        if not self._indices_ready or limit <= 0:
            return []
        try:
            # Nodes as well as edges: the degree read below may mark the
            # indices missing, and the mark clears ``_nodes_dirty`` -- the node
            # scan would otherwise miss an entity written just before.
            await self._refresh_graph_indices_if_dirty(
                refresh_nodes=True, refresh_edges=True
            )
            # Keyed on edge ENDPOINTS, so an id with edge documents but no node
            # document (a dangling endpoint, only reachable as a data-quality
            # defect — the write path materializes both endpoints) also surfaces
            # here. Left in deliberately: confirming every ranked id against the
            # node index costs a round trip on every call, and the worst case is
            # a picker entry whose entity lookup comes back empty, which the
            # client reports rather than crashes on. The `limit * 2` headroom
            # covers the dangling ids the slice below then spends slots on.
            degree_map = await self._degree_map_from_edge_index(limit * 2)
            # Ties break on the label, ascending — the ordering the SQL and
            # Cypher backends use, rather than aggregation bucket order.
            sorted_labels = sorted(
                degree_map, key=lambda label: (-degree_map[label], label)
            )[:limit]
            if len(sorted_labels) >= limit:
                # Every remaining slot would go to a degree-0 node anyway, and
                # there are none left to fill: skip the node scan entirely.
                return sorted_labels
            sorted_labels.extend(
                await self._collect_isolated_labels(
                    limit - len(sorted_labels), set(degree_map)
                )
            )
            return sorted_labels
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return []
            logger.error(f"[{self.workspace}] Error getting popular labels: {e}")
            raise

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """Search node labels with wildcard and prefix matching."""
        query = query.strip()
        if not query:
            return []
        if not self._indices_ready:
            return []
        try:
            await self._refresh_graph_indices_if_dirty(refresh_nodes=True)
            body = {
                "query": {
                    "bool": {
                        "should": [
                            {"term": {"entity_id": {"value": query, "boost": 10}}},
                            {
                                "prefix": {
                                    "entity_id": {"value": query.lower(), "boost": 5}
                                }
                            },
                            {
                                "wildcard": {
                                    "entity_id": {
                                        "value": f"*{self._escape_wildcard(query.lower())}*",
                                        "case_insensitive": True,
                                        "boost": 2,
                                    }
                                }
                            },
                        ]
                    }
                },
                "_source": False,
                "size": limit,
            }
            response = await self.client.search(index=self._nodes_index, body=body)
            return [hit["_id"] for hit in response["hits"]["hits"]]
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return []
            logger.error(f"[{self.workspace}] Error searching labels: {e}")
            raise

    async def index_done_callback(self) -> None:
        """Refresh both node and edge indices."""
        if not self._indices_ready:
            return
        try:
            await self._refresh_graph_indices_if_dirty(
                refresh_nodes=True, refresh_edges=True
            )
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_indices_missing()
                return
            raise

    async def drop(self) -> dict[str, str]:
        """Delete both node and edge indices."""
        errors = []
        for idx in (self._nodes_index, self._edges_index):
            try:
                await self.client.indices.delete(index=idx)
                logger.info(f"[{self.workspace}] Dropped graph index: {idx}")
            except NotFoundError:
                logger.info(
                    f"[{self.workspace}] Graph index already missing during drop: {idx}"
                )
            except OpenSearchException as e:
                errors.append(f"{idx}: {e}")
                logger.error(
                    f"[{self.workspace}] Error dropping graph index {idx}: {e}"
                )
            except Exception as e:
                errors.append(f"{idx}: {e}")
                logger.error(
                    f"[{self.workspace}] Unexpected error dropping graph index {idx}: {e}"
                )

        self._mark_indices_missing()

        if errors:
            return {
                "status": "error",
                "message": "Failed to drop graph indices: " + "; ".join(errors),
            }

        try:
            logger.info(f"[{self.workspace}] Dropped graph indices")
            return {"status": "success", "message": "Graph indices dropped"}
        except Exception as e:
            logger.error(f"[{self.workspace}] Error finalizing graph drop: {e}")
            return {"status": "error", "message": str(e)}


@final
@dataclass
class OpenSearchVectorDBStorage(BaseVectorStorage):
    """Vector storage using OpenSearch k-NN plugin with corrected cosine score handling."""

    client: AsyncOpenSearch = field(default=None)
    _index_name: str = field(default="", init=False)
    _index_ready: bool = field(default=False, init=False)
    # Bumped by every _mark_index_missing. _recheck_index_presence samples it
    # before its round trip and refuses to act on an answer that a later mark
    # has already outdated -- see there.
    _missing_mark_generation: int = field(default=0, init=False)

    def __init__(
        self, namespace, global_config, embedding_func, workspace=None, meta_fields=None
    ):
        super().__init__(
            namespace=namespace,
            workspace=workspace or "",
            global_config=global_config,
            embedding_func=embedding_func,
            meta_fields=meta_fields or set(),
        )
        self.__post_init__()

    def __post_init__(self):
        validate_workspace(self.workspace)
        self._validate_embedding_func()
        self.workspace, self.final_namespace, self._index_name = _build_index_name(
            self.workspace, self.namespace
        )
        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        cosine_threshold = kwargs.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = cosine_threshold
        self._max_batch_size = self.global_config["embedding_batch_num"]
        # Pending writes are flushed via _flush_pending_vector_ops() during
        # index_done_callback() / finalize(). This batches many small upsert()
        # invocations into a single async_bulk roundtrip.
        self._pending_vector_docs: dict[str, _PendingVectorDoc] = {}
        self._pending_vector_deletes: set[str] = set()
        # (full_doc_id mapping, index.max_terms_count); see _doc_filter_terms.
        self._doc_filter_cache: tuple[dict | None, int] | None = None
        # Namespace-keyed lock (multi-process safe) is initialised in
        # initialize(). All buffer reads / writes and any destructive server
        # mutation (delete_by_query, drop, finalize) are serialised through
        # this lock to keep in-process readers race-free during a flush and
        # to order cross-worker flushes against the same OpenSearch index.
        self._flush_lock = None
        # Whether the index records an embedding model: True / False once
        # ``_assert_index_is_usable`` has read the mapping, None while this is
        # still unknown -- which includes an index THIS instance created, whose
        # marker went in with the create body. Only an explicit False means
        # there is something to adopt.
        self._vector_space_marked: bool | None = None
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_bulk_batch_limits()

    async def initialize(self):
        """Initialize client and create k-NN vector index.

        The flush lock is taken FIRST, before anything that can refuse. A
        storage that raises ``VectorSpaceMismatchError`` from the compatibility
        gate below must stay able to serve ``drop()``, because dropping and
        re-provisioning the index is how ``lightrag-rebuild-vdb`` clears that
        refusal. Assigning the lock after the gate -- as this did -- left
        ``_flush_lock`` at ``None`` on the refusal path, so ``drop()`` then died
        on ``async with None`` and the operator had to delete the index through
        the OpenSearch API by hand. See
        ``docs/design/VectorSpaceProvenance.md``.
        """
        if self._flush_lock is None:
            self._flush_lock = get_namespace_lock(
                self.namespace, workspace=self.workspace
            )
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            await self._create_knn_index_if_not_exists()
            self._index_ready = True
            logger.debug(
                f"[{self.workspace}] OpenSearch Vector storage initialized: {self._index_name}"
            )

    async def _ensure_index_ready(self):
        """Recreate the vector index before the next write if it is missing."""
        if self._index_ready:
            return
        async with get_data_init_lock():
            if self.client is None:
                self.client = await ClientManager.get_client()
            if not self._index_ready:
                await self._create_knn_index_if_not_exists()
                self._index_ready = True

    async def vector_space_adoption_pending(self) -> bool:
        """Whether this index holds vectors whose embedding model is unrecorded.

        ``_assert_index_is_usable`` records the answer from the mapping it
        already read at attach, so this asks the cluster nothing.

        Unlike the file backends, an *empty* unmarked index also reports
        pending: nothing here writes the marker outside ``indices.create``, so
        emptiness cannot mark itself. The probe then finds no sample and lands
        inconclusive, which leaves the index exactly where it was and costs one
        retry per start until rows arrive. Accepted rather than special-cased,
        because an unmarked index that is also empty only exists where a
        pre-marker deployment created one and never wrote to it.
        """
        return (
            self._vector_space_marked is False
            and declared_model_name(self.embedding_func) is not None
        )

    async def adopt_vector_space(self) -> bool:
        """Record this process's embedding model in the index ``_meta``.

        ``put_mapping`` replaces ``_meta`` wholesale, so the existing keys are
        merged rather than overwritten -- dropping them would strip the
        workspace identity that ``_claim_index_for_workspace`` depends on and
        hand the index to any folding-equivalent deployment.

        Never raises, per the base contract, and for the reason
        ``_claim_index_for_workspace`` already gives: a read-only account, a
        restored snapshot or ``index.blocks.write`` must not turn a safeguard
        into a startup failure. The index simply stays unmarked, which is
        where every index was before this feature existed.
        """
        if declared_model_name(self.embedding_func) is None:
            return False
        try:
            mapping = await self.client.indices.get_mapping(index=self._index_name)
            await self.client.indices.put_mapping(
                index=self._index_name,
                body={
                    "_meta": {
                        **_index_meta(mapping, self._index_name),
                        **vector_space_marker(self.embedding_func),
                    }
                },
            )
        except Exception as e:
            logger.warning(
                f"[{self.workspace}] Could not record the embedding-space marker "
                f"on index '{self._index_name}' ({e}); it stays unmarked, so a "
                f"later swap to a different model of the same dimension cannot "
                f"be detected"
            )
            return False
        self._vector_space_marked = True
        logger.info(
            f"[{self.workspace}] Adopted pre-existing index '{self._index_name}' "
            f"for embedding model '{declared_model_name(self.embedding_func)}'"
        )
        return True

    def _mark_index_missing(self):
        """Mark the vector index as unavailable for subsequent read short-circuiting.

        Reads do NOT stay marked forever: each one calls
        ``_recheck_index_presence`` first and lifts the mark once the index is
        back. Only a write (or ``initialize()``) ever re-CREATES it.

        Bumping the generation is what keeps that lift from going backwards: a
        probe already in flight must not restore readiness with what it saw
        before this mark.
        """
        self._index_ready = False
        self._missing_mark_generation += 1

    def _assert_index_is_usable(self, mapping: dict) -> None:
        """Refuse an index this instance cannot read. THE choke point.

        Three places attach to an index this instance did not just create --
        the ``exists()`` branch of ``_create_knn_index_if_not_exists``, the
        loser of its ``indices.create`` race, and ``_recheck_index_presence``.
        They used to check different things (and the race loser checked neither
        dimension nor model), so which facts got verified depended on which way
        the instance happened to arrive. All three call this instead.

        Two facts, both read from the mapping already in hand, so this costs no
        round trip:

        * **Dimension**, from the ``knn_vector`` mapping. That is the physical
          truth the index enforces, so it outranks the recorded marker; the
          marker's dimension is only a fallback for a mapping this code cannot
          parse.
        * **Model**, from the ``_meta`` marker. The index name carries no model
          on this backend, so an index rebuilt under a different embedding model
          keeps this workspace's ownership marker and differs only here.

        Absent evidence never refuses -- an index recording neither predates the
        marker and stays servable. ``assert_vector_space_matches`` owns that
        rule; see ``docs/design/VectorSpaceProvenance.md``.

        The refusal deliberately names ``lightrag-rebuild-vdb`` and NOT a
        copy-pasteable ``PUT .../_mapping``: ``put_mapping`` replaces ``_meta``
        wholesale, so a hand-run command carrying only the new keys would strip
        the workspace identity and hand the index to any folding-equivalent
        deployment.

        Raises:
            VectorSpaceMismatchError: the index holds another embedding space.
        """
        mapping_dim = _read_vector_dimension(mapping, self._index_name)
        stored_model, marker_dim = read_vector_space_marker(
            _index_meta(mapping, self._index_name)
        )
        assert_vector_space_matches(
            backend=type(self).__name__,
            container=self._index_name,
            embedding_func=self.embedding_func,
            stored_model=stored_model,
            stored_dim=mapping_dim if mapping_dim is not None else marker_dim,
        )
        # Remembered from the mapping already in hand so
        # ``vector_space_adoption_pending`` costs no round trip of its own.
        self._vector_space_marked = stored_model is not None

    async def _recheck_index_presence(self) -> None:
        """Lift a stale missing-index mark when OUR index is back. Never creates.

        Call at the top of every read, BEFORE taking ``_flush_lock`` -- the
        probe is a network round trip and must not hold that lock.

        This is what keeps the reads' empty answers honest. ``query()`` returns
        ``[]`` only for a CONFIRMED missing index; a mark this instance set in
        an earlier call is not a confirmation once the index is back, so every
        read re-verifies before honouring it.

        Free on the healthy path: ``_index_ready`` is True, so this returns
        without touching the client. It costs one ``get_mapping`` only while
        this instance believes the index is gone, which is already the
        degraded state.

        Why reads must re-verify: ``_index_ready`` is per-INSTANCE, so a peer
        worker that happened to read inside ``drop()``'s rebuild window marks
        itself and then short-circuits forever -- the vector read paths have no
        write to heal them, and ``/documents/clear``'s post-drop
        ``initialize()`` runs only in the worker that served the request (and
        only for ``doc_status``). Re-verifying is what lets a peer observe the
        recreate that already happened on the server.

        Rules:

        * Still absent -- the mark is re-applied (bumping the generation) and
          this returns normally. That is the confirmation the readers' empty
          answers rest on.
        * Back, and the ``_meta`` marker names THIS workspace (or names nobody
          -- an index predating the marker, unprotected exactly as it was
          before the check existed) -- the mark is lifted.
        * Back, but claimed by a different workspace -- raise
          ``WorkspaceIndexCollisionError``. Existence alone must not restore
          readiness: ``_sanitize_index_name`` is lossy, so the name that came
          back can belong to another deployment, and reads would serve its
          vectors as ours. This is the only ownership check on a read path; an
          instance that was never marked still reads without one.
        * Back and ours, but built for a different embedding dimension or a
          different embedding model -- raise ``VectorSpaceMismatchError``.
          Readiness means "this index is usable by THIS instance", which is
          exactly what ``_assert_index_is_usable`` decides. Evidence that
          cannot be read is not a mismatch and does not refuse.
        * The probe itself fails -- propagate. "It was missing when I last
          looked and I cannot reach the cluster now" is not a confirmation, and
          an unconfirmed failure must never become an empty result set. Each
          caller then applies its own convention: ``query`` lets it out, the
          point reads swallow it the way they swallow their own transport
          errors.

        Creating the index here instead would be wrong, not merely more
        expensive: a read that provisions an empty index manufactures the very
        confirmation it is checking for. Recreating stays with the write paths,
        which hold the buffered rows to put back.

        Readiness is only restored if no ``_mark_index_missing`` landed while
        the answer was in flight. This probe runs OUTSIDE ``_flush_lock``, so
        the state can move under it two ways: a ``drop()`` can delete the index
        and fail to recreate it, and a CONCURRENT PROBE can come back 404 after
        reading the server later than this one did. Restoring readiness on the
        older observation would leave ``_index_ready`` True with no index
        behind it, and the next ``upsert`` would then skip
        ``_ensure_index_ready`` -- the one path that would have rebuilt it --
        and flush against nothing. Ordering is all this needs, which is what
        the generation gives and the lock cannot without being held across the
        round trip.

        The ordering is one-sided on purpose: confirmed absence always writes,
        restored readiness only writes when nothing moved. Absence is the safe
        direction -- reads short-circuit and the next probe lifts the mark if
        the index returned -- while a wrong True disables the rebuild.
        """
        if self._index_ready:
            return
        if self.client is None:
            return
        generation = self._missing_mark_generation
        try:
            mapping = await self.client.indices.get_mapping(index=self._index_name)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                # Record the absence rather than discard it. Two probes can be
                # in flight at once, and the one answered 404 read the server
                # LATER than one that still saw the index; marking here is what
                # lets the newer fact outrank the older, in either resumption
                # order -- it bumps the generation the stale probe is about to
                # test, and if that probe already lifted the flag it puts it
                # back.
                self._mark_index_missing()
                return
            raise
        if generation != self._missing_mark_generation:
            # The index was marked missing again while this was in flight, so
            # what came back describes a world that no longer holds. Act on
            # nothing -- neither lifting nor raising -- and let the next read
            # probe the current one.
            return
        stored = _stored_index_identity(_index_meta(mapping, self._index_name))
        expected = _workspace_index_meta(self.workspace, self.final_namespace)
        if stored != expected and any(v is not None for v in stored.values()):
            # A partially written marker counts as claimed, exactly as in
            # _claim_index_for_workspace: an identity we cannot fully match is
            # not ours to read.
            raise _workspace_collision_error(self._index_name, stored, expected)
        # Ownership is only half of what an attach must establish; see
        # _assert_index_is_usable. Without it the probe would restore readiness
        # against a foreign embedding space, queries would fail on a raw
        # dimension error, and upsert would skip _ensure_index_ready -- the one
        # path that raises something an operator can act on.
        self._assert_index_is_usable(mapping)
        self._index_ready = True

    async def _create_knn_index_if_not_exists(self):
        """Provision the k-NN index, or verify the one that is already there.

        Three ways out, and every one that attaches to an index this call did
        not build runs ``_assert_index_is_usable`` -- including the loser of the
        ``indices.create`` race, which previously validated ownership alone and
        could mark itself ready against vectors of another dimension entirely.
        Both attach paths also add the ``full_doc_id`` keyword mapping
        (:meth:`_ensure_doc_filter_mapping`).
        """
        lost_create_race = False
        try:
            if await self.client.indices.exists(index=self._index_name):
                # Ownership before compatibility: an index belonging to a
                # different workspace must not be judged by our embedding space.
                await _claim_index_for_workspace(
                    self.client,
                    self._index_name,
                    self.workspace,
                    self.final_namespace,
                )
                mapping = await self.client.indices.get_mapping(index=self._index_name)
                self._assert_index_is_usable(mapping)
                await self._ensure_doc_filter_mapping(mapping)
                return

            ef_construction = int(
                _get_opensearch_env("OPENSEARCH_KNN_EF_CONSTRUCTION", "200")
            )
            m = int(_get_opensearch_env("OPENSEARCH_KNN_M", "16"))
            ef_search = int(_get_opensearch_env("OPENSEARCH_KNN_EF_SEARCH", "100"))

            body = {
                "settings": {
                    "index": {
                        "knn": True,
                        "knn.algo_param.ef_search": ef_search,
                        "number_of_shards": _get_index_number_of_shards(),
                        "number_of_replicas": _get_index_number_of_replicas(),
                    }
                },
                "mappings": {
                    "properties": {
                        "vector": {
                            "type": "knn_vector",
                            "dimension": self.embedding_func.embedding_dim,
                            "method": {
                                "name": "hnsw",
                                "space_type": "cosinesimil",
                                "engine": "lucene",
                                "parameters": {
                                    "ef_construction": ef_construction,
                                    "m": m,
                                },
                            },
                        },
                        "content": {"type": "text"},
                        "entity_name": {"type": "keyword"},
                        "src_id": {"type": "keyword"},
                        "tgt_id": {"type": "keyword"},
                        "file_path": {"type": "keyword"},
                        "created_at": {"type": "long"},
                        # Filtered exactly by ``query(doc_ids=...)``; mapped
                        # dynamically it would be ``text``, which ``terms``
                        # never matches.
                        **(
                            {"full_doc_id": {"type": "keyword"}}
                            if "full_doc_id" in self.meta_fields
                            else {}
                        ),
                    },
                    "dynamic": True,
                    # Ownership identity plus the embedding-space provenance.
                    # The index name carries no model on this backend, so the
                    # marker is the ONLY record of which model wrote these
                    # vectors -- a same-dimension model swap is invisible
                    # without it. Written at create time only: backfilling it
                    # onto an existing unmarked index needs evidence that the
                    # vectors really came from this model, which lives one
                    # layer up (see docs/design/VectorSpaceProvenance.md).
                    "_meta": {
                        **_workspace_index_meta(self.workspace, self.final_namespace),
                        **vector_space_marker(self.embedding_func),
                    },
                },
            }
            await self.client.indices.create(index=self._index_name, body=body)
            logger.info(
                f"[{self.workspace}] Created k-NN index: {self._index_name} "
                f"(dim={self.embedding_func.embedding_dim})"
            )
        except RequestError as e:
            if "resource_already_exists_exception" not in str(e):
                logger.error(f"[{self.workspace}] Error creating k-NN index: {e}")
                raise
            # A peer won indices.create between our exists() check and our
            # create. We are now attaching to an index we did not build.
            lost_create_race = True
        except OpenSearchException as e:
            logger.error(f"[{self.workspace}] Error creating k-NN index: {e}")
            raise

        # Verify the index we just created (or attached to) is ours. The
        # workspace-to-index-name mapping is lossy, so a differently-named
        # workspace can resolve to this same index -- fail fast instead of
        # silently sharing its data.
        await _claim_index_for_workspace(
            self.client, self._index_name, self.workspace, self.final_namespace
        )
        if lost_create_race:
            # Ownership is not enough here, and this is where it used to stop.
            # The winner of the race may be a folding-equivalent deployment, or
            # this same workspace started under a different embedding
            # configuration; either way the index we are about to serve was
            # built by someone else's embedding space. A mapping we cannot
            # FETCH propagates -- "I could not look" is not evidence that the
            # index is usable, and this instance is one step from marking
            # itself ready.
            mapping = await self.client.indices.get_mapping(index=self._index_name)
            self._assert_index_is_usable(mapping)
            # As in the pre-existing-index branch: the winner may be an older
            # version whose create body did not map full_doc_id. Without this
            # call the field stays unmapped (doc_ids refused) until the first
            # chunk write maps it dynamically as text, never as keyword.
            await self._ensure_doc_filter_mapping(mapping)

    async def _ensure_doc_filter_mapping(self, mapping: dict) -> None:
        """Map ``full_doc_id`` as ``keyword`` on an existing chunk index that
        has not mapped it yet.

        The ``content_hash`` pattern of the doc status index: ``put_mapping``
        adds a new field and cannot change one, so an index whose rows already
        mapped it dynamically (``text`` plus ``.keyword``) keeps that, and
        :meth:`query` filters on ``.keyword``. A failed put is logged, not
        raised: unfiltered queries do not need the field, and a filtered one
        refuses while it is unmapped.
        """
        if "full_doc_id" not in self.meta_fields:
            return
        props = (
            mapping.get(self._index_name, {}).get("mappings", {}).get("properties", {})
        )
        if "full_doc_id" in props:
            return
        try:
            await self.client.indices.put_mapping(
                index=self._index_name,
                body={"properties": {"full_doc_id": {"type": "keyword"}}},
            )
            logger.info(
                f"[{self.workspace}] Added full_doc_id keyword mapping to {self._index_name}"
            )
        except OpenSearchException as e:
            logger.warning(
                f"[{self.workspace}] Failed to add full_doc_id mapping to "
                f"{self._index_name}: {e}"
            )

    async def _read_doc_filter_spec(self) -> tuple[dict | None, int]:
        """``full_doc_id``'s mapping and ``index.max_terms_count``: one request."""
        name = self._index_name
        response = await self.client.indices.get(
            index=name,
            include_defaults=True,
            filter_path=(
                "*.mappings.properties.full_doc_id,"
                "*.settings.index.max_terms_count,"
                "*.defaults.index.max_terms_count"
            ),
        )
        entry = response.get(name) or next(iter(response.values()), {})
        spec = entry.get("mappings", {}).get("properties", {}).get("full_doc_id")
        max_terms = _DEFAULT_MAX_TERMS_COUNT
        for source in ("settings", "defaults"):
            value = entry.get(source, {}).get("index", {}).get("max_terms_count")
            if value is not None:
                max_terms = int(value)
                break
        return spec, max_terms

    def _doc_filter_or_refusal(
        self, spec: dict | None, max_terms: int, allowed: list[str]
    ) -> tuple[dict | None, str | None]:
        """The ``terms`` filter for ``allowed``, or why this index refuses it."""
        name = self._index_name
        path, max_length = _doc_filter_path(spec)
        if spec is None:
            # Unmapped: adding the field at startup failed (for example, a
            # denied mapping write). The addition is retried at every start.
            return None, (
                f"{type(self).__name__} index '{name}' does not map full_doc_id; "
                f"adding it at startup failed (see the server log). Allow the "
                f"mapping update and restart the server"
            )
        if path is None:
            return None, (
                f"{type(self).__name__} index '{name}' maps full_doc_id as "
                f"{spec}; only a keyword field, or a text field with a keyword "
                f"sub-field, can be filtered exactly. Recreate the index "
                f"(lightrag-rebuild-vdb) to map it as keyword"
            )
        if len(allowed) > max_terms:
            return None, (
                f"doc_ids selects {len(allowed)} documents; index '{name}' accepts "
                f"at most {max_terms} in one filter (index.max_terms_count)"
            )
        if max_length is not None:
            too_long = [d for d in allowed if _utf16_length(d) > max_length]
            if too_long:
                return None, (
                    f"doc_ids holds ids longer than {max_length} characters, which "
                    f"index '{name}' does not index on {path} (ignore_above): "
                    f"{too_long[:3]}"
                )
        return {"terms": {path: allowed}}, None

    async def _doc_filter_terms(
        self, allowed: list[str], *, refresh: bool = False
    ) -> dict:
        """The ``terms`` filter selecting ``allowed`` on this index.

        The field's mapping and ``index.max_terms_count`` are read once and
        cached. A cache can go stale: ``drop()`` -- also from a peer worker --
        recreates the index with a ``keyword`` mapping, and a ``.keyword``
        path cached before that matches nothing, without an error. So the
        cache is re-read before any refusal, and ``query()`` re-reads it
        (``refresh``) after a filtered search that found nothing, which is
        all a stale path can produce from LightRAG's own changes (every index
        it creates maps the field as ``keyword``). Not detected: an index
        recreated outside LightRAG with ``full_doc_id`` as plain text while a
        ``keyword`` path is cached, where an id that is a whole word of
        another id also matches that one.

        Raises ``QueryDocFilterError`` when no path can filter, when
        ``allowed`` exceeds ``index.max_terms_count``, or when an id is longer
        than the path's ``ignore_above`` (that id is not indexed, so its rows
        could never match). Lets a transport error out.
        """
        fresh = refresh or self._doc_filter_cache is None
        if fresh:
            self._doc_filter_cache = await self._read_doc_filter_spec()
        doc_filter, refusal = self._doc_filter_or_refusal(
            *self._doc_filter_cache, allowed
        )
        if refusal is not None and not fresh:
            self._doc_filter_cache = await self._read_doc_filter_spec()
            doc_filter, refusal = self._doc_filter_or_refusal(
                *self._doc_filter_cache, allowed
            )
        if refusal is not None:
            raise QueryDocFilterError(refusal)
        return doc_filter

    async def finalize(self):
        """Flush pending writes and release the OpenSearch client connection.

        Regular flush failures (any ``Exception``) are captured so they
        can be re-surfaced as a ``RuntimeError`` that names the unflushed
        buffer counts -- otherwise ``LightRAG.finalize_storages()`` would
        log the storage as successfully finalized while writes silently
        failed to reach OpenSearch.

        ``BaseException`` subclasses other than ``Exception`` (notably
        ``asyncio.CancelledError`` / ``KeyboardInterrupt`` / ``SystemExit``)
        are NOT caught: they propagate through the ``finally`` block so
        shutdown cancellation is honoured and not silently swallowed.
        The client is released in ``finally`` so it does not leak whether
        the flush succeeded, failed, or was cancelled.
        """
        flush_error: Exception | None = None
        try:
            try:
                await self._flush_pending_vector_ops()
            except Exception as e:
                flush_error = e
        finally:
            if self.client is not None:
                await ClientManager.release_client(self.client)
                self.client = None

        pending_docs = len(self._pending_vector_docs)
        pending_deletes = len(self._pending_vector_deletes)

        if flush_error is not None:
            raise RuntimeError(
                f"[{self.workspace}] OpenSearchVectorDBStorage.finalize() "
                f"flush raised; {pending_docs} pending upserts and "
                f"{pending_deletes} pending deletes were left buffered "
                f"(client released, data lost)"
            ) from flush_error
        if pending_docs or pending_deletes:
            raise RuntimeError(
                f"[{self.workspace}] OpenSearchVectorDBStorage.finalize() "
                f"left {pending_docs} pending upserts and {pending_deletes} "
                f"pending deletes buffered after final flush attempt "
                f"(transient bulk failure); these writes have been lost"
            )

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Buffer vector docs for embedding and batched flush.

        Docs are buffered in ``self._pending_vector_docs`` and flushed in a
        single ``async_bulk`` call during ``index_done_callback()`` /
        ``finalize()``. This is a behavioral change relative to per-call
        ``async_bulk``: writes are not durable in OpenSearch until the next
        flush, which matches the contract used by other LightRAG storage
        backends ("changes will be persisted during the next
        index_done_callback").

        Embedding is deferred to the flush path so repeated upserts of the
        same id and many small upsert calls can be embedded once in a single
        batch. Flush holds the namespace lock while embedding and bulk
        indexing so cross-worker destructive mutations cannot interleave with
        partially-flushed vector writes.
        """
        if not data:
            return
        await self._ensure_index_ready()
        logger.debug(
            f"[{self.workspace}] Buffering {len(data)} vectors for {self.namespace}"
        )
        current_time = int(time.time())

        pending_docs: list[tuple[str, _PendingVectorDoc]] = []
        for i, (k, v) in enumerate(data.items(), start=1):
            content = v["content"]
            source = {
                "created_at": current_time,
                **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
            }
            pending_docs.append(
                (
                    k,
                    _PendingVectorDoc(
                        source=source,
                        content=content,
                    ),
                )
            )
            await _cooperative_yield(i)

        # Buffer: an upsert overrides a pending delete on the same id.
        async with self._flush_lock:
            for doc_id, pending_doc in pending_docs:
                self._pending_vector_deletes.discard(doc_id)
                self._pending_vector_docs[doc_id] = pending_doc

    async def _flush_pending_vector_ops(self) -> None:
        """Flush buffered vector upserts and deletes via a single async_bulk call.

        Concurrency contract: the entire flush, including deferred embedding,
        runs under ``_flush_lock`` (a ``get_namespace_lock`` instance), and so
        do all buffer reads / writes and destructive server mutations on this
        storage. That keeps the operation sequential within the process and
        orders concurrent cross-worker flushes against the same OpenSearch
        index.

        Embedding deliberately runs *inside* this lock (not in ``upsert`` or
        lock-free): it makes deferred embedding and bulk indexing atomic
        against concurrent upserts and destructive mutations (``drop`` /
        ``delete_entity_relation``). This is what lets
        ``index_done_callback`` / ``finalize`` promise that every buffered
        vector is embedded and persisted on return. Moving embedding out of
        the lock to avoid blocking reads would let a destructive op
        interleave between embed and bulk and resurrect or drop vectors out
        of order -- do not do it.

        Failure handling:
          * If ``_ensure_index_ready`` raises, the buffers are left intact
            and the next flush will retry.
          * If embedding raises, the buffers are left intact and the next
            flush will retry. Model providers already retry internally, so
            this is treated like a persistence failure.
          * If ``async_bulk`` itself raises (network / parse error), the
            buffers are left intact and the next flush will retry. Index
            ops are idempotent on ``_id`` and a re-issued delete on a
            missing doc is filtered out as 404 by ``_extract_bulk_failed_ids``.
          * Per-doc retryable failures (408 / 429 / 5xx) stay in the
            buffer for the next flush.
          * Per-doc non-retryable failures (most 4xx, mapping errors) are
            cleared from the buffer and logged with a sample of
            (op, id, status, error) so operators can diagnose them.
        """
        async with self._flush_lock:
            if not self._pending_vector_docs and not self._pending_vector_deletes:
                return
            if self.client is None:
                return

            # If the index disappeared between writes (e.g. read path
            # marked it missing), recreate it now. Failure leaves the
            # buffers untouched and bubbles up to the caller.
            await self._ensure_index_ready()

            pending_docs = self._pending_vector_docs
            pending_deletes = self._pending_vector_deletes

            docs_to_embed = [
                (doc_id, pending_doc)
                for doc_id, pending_doc in pending_docs.items()
                if pending_doc.vector is None
            ]
            if docs_to_embed:

                def _store(batch, vectors) -> None:
                    for (_, pending_doc), embedding in zip(batch, vectors):
                        pending_doc.vector = embedding.tolist()

                await self._embed_pending_batches(
                    docs_to_embed,
                    [pending_doc.content for _, pending_doc in docs_to_embed],
                    _store,
                )

            # Deletes and upserts go as separate async_bulk requests so the
            # delete record-count cap can differ from the upsert cap (mirrors
            # mongo_impl's separate upsert/delete phases). The two buffers are
            # disjoint -- delete() pops from pending_docs and upsert() discards
            # from pending_deletes -- so request ordering is irrelevant.
            delete_actions: list[dict[str, Any]] = [
                {
                    "_op_type": "delete",
                    "_index": self._index_name,
                    "_id": doc_id,
                }
                for doc_id in pending_deletes
            ]
            committed_doc_ids: set[str] = set()
            index_actions: list[dict[str, Any]] = []
            for doc_id, pending_doc in pending_docs.items():
                if pending_doc.vector is None:
                    continue
                committed_doc_ids.add(doc_id)
                index_actions.append(
                    {
                        "_op_type": "index",
                        "_index": self._index_name,
                        "_id": doc_id,
                        "_source": {
                            **pending_doc.source,
                            "vector": pending_doc.vector,
                        },
                    }
                )
            if not delete_actions and not index_actions:
                return

            try:
                # No per-operation refresh: search visibility is established
                # by the refresh in index_done_callback().
                log_prefix = f"[{self.workspace}] {self.namespace} flush:"
                _, del_failed = await _run_chunked_async_bulk(
                    self.client,
                    delete_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_delete_records_per_batch,
                    log_prefix=log_prefix,
                    what="delete",
                    raise_on_error=False,
                )
                _, idx_failed = await _run_chunked_async_bulk(
                    self.client,
                    index_actions,
                    max_payload_bytes=self._max_upsert_payload_bytes,
                    max_records_per_batch=self._max_upsert_records_per_batch,
                    log_prefix=log_prefix,
                    what="upsert",
                    raise_on_error=False,
                )
                failed = list(del_failed) + list(idx_failed)
            except OpenSearchException as e:
                logger.error(
                    f"[{self.workspace}] Error flushing vector ops "
                    f"(upserts={len(pending_docs)}, "
                    f"deletes={len(pending_deletes)}): {e}"
                )
                # Bulk did not return per-doc statuses, so keep everything
                # buffered for the next flush -- which is also what makes this
                # raise provably reference-safe.
                raise OpenSearchReferencesIntactError(str(e)) from e

            retryable_ids, non_retryable_ops = _extract_bulk_failed_ids(failed)

            # Keep ONLY retryable ops buffered for the next flush. Successful
            # ops are popped; non-retryable (permanent 4xx) ops are dropped
            # here, not retained: a permanently-unwritable op can never land,
            # so keeping it would replay-and-refail on every later flush and
            # poison every caller that shares this buffer — including direct
            # flush paths that never run the pipeline's cleanup. The raise
            # below (not retention) is what surfaces the failure and prevents
            # a silent PROCESSED.
            keep_ids = retryable_ids
            for doc_id in committed_doc_ids:
                if doc_id not in keep_ids:
                    pending_docs.pop(doc_id, None)
            new_deletes: set[str] = {
                doc_id for doc_id in pending_deletes if doc_id in keep_ids
            }
            pending_deletes.clear()
            pending_deletes.update(new_deletes)

            if retryable_ids:
                logger.warning(
                    f"[{self.workspace}] {len(retryable_ids)} vector ops will "
                    f"retry on the next flush (transient failure)"
                )
            if non_retryable_ops:
                sample = non_retryable_ops[:5]
                sample_text = ", ".join(
                    f"{op.op}/{op.doc_id}/status={op.status}/{op.error}"
                    for op in sample
                )
                # A permanent (non-retryable) bulk failure means the data did
                # not land. Raise so index_done_callback surfaces it and the
                # pipeline aborts instead of marking the document PROCESSED.
                raise RuntimeError(
                    f"[{self.workspace}] {self.namespace} flush: "
                    f"{len(non_retryable_ops)} vector ops failed permanently "
                    f"(non-retryable). Sample: {sample_text}"
                )

    def doc_filter_unavailable(self) -> str | None:
        # Whether the index can filter this selection is decided in query()
        # from the cached mapping (_doc_filter_terms).
        return self._chunk_doc_filter_unavailable()

    async def query(
        self,
        query: str,
        top_k: int,
        query_embedding: list[float] = None,
        *,
        doc_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """k-NN similarity search with cosine score conversion for lucene engine.

        An empty list here means a CONFIRMED missing index (or no hits), never
        an unconfirmed failure -- see the transport-error branch below. The
        re-check is what keeps "confirmed" true: a mark this instance set in an
        earlier call is not a confirmation once the index is back, and a
        re-check that cannot reach the cluster raises rather than letting the
        stale mark answer for it.
        """
        allowed = self._doc_filter_ids(doc_ids)
        if allowed == []:
            return []
        await self._recheck_index_presence()
        if not self._index_ready:
            return []
        doc_filter = None
        if allowed is not None:
            # Before the embedding: a selection the index cannot filter is
            # refused without paying for one.
            try:
                doc_filter = await self._doc_filter_terms(allowed)
            except OpenSearchException as e:
                if _is_missing_index_error(e):
                    self._mark_index_missing()
                    return []
                logger.error(f"[{self.workspace}] Error reading the index mapping: {e}")
                raise
        if query_embedding is not None:
            query_vector = (
                query_embedding.tolist()
                if hasattr(query_embedding, "tolist")
                else list(query_embedding)
            )
        else:
            embedding = await self.embedding_func(
                [query], context="query", _priority=DEFAULT_QUERY_PRIORITY
            )
            query_vector = embedding[0].tolist()

        knn: dict[str, Any] = {"vector": query_vector, "k": top_k}
        search_body = {
            "size": top_k,
            "query": {"knn": {"vector": knn}},
            "_source": {"excludes": ["vector"]},
        }
        if doc_filter is not None:
            # Efficient k-NN filtering: applied inside the search, not to the
            # global top k afterwards.
            knn["filter"] = doc_filter
        try:
            response = await self.client.search(
                index=self._index_name, body=search_body
            )
            hits = response["hits"]["hits"]
            if not hits and doc_filter is not None:
                # All a cached path made stale by a peer's drop() can return:
                # read the mapping again, and search again if the path moved.
                fresh_filter = await self._doc_filter_terms(allowed, refresh=True)
                if fresh_filter != doc_filter:
                    search_body = {
                        **search_body,
                        "query": {"knn": {"vector": {**knn, "filter": fresh_filter}}},
                    }
                    response = await self.client.search(
                        index=self._index_name, body=search_body
                    )
                    hits = response["hits"]["hits"]
            results = []
            cosine_similarities = []
            for hit in hits:
                # OpenSearch k-NN with the lucene engine and cosinesimil space
                # type scores each hit as (1 + cosine_similarity) / 2, in
                # [0, 1] -- not raw cosine similarity (Lucene's
                # VectorSimilarityFunction.COSINE requires non-negative
                # scores, so the plugin rescales rather than returning the
                # native [-1, 1] range). Convert back before comparing to
                # cosine_better_than_threshold, which every other backend
                # compares against raw cosine similarity.
                cosine_similarity = 2 * hit["_score"] - 1
                cosine_similarities.append(cosine_similarity)

                if cosine_similarity >= self.cosine_better_than_threshold:
                    doc = hit["_source"]
                    doc["id"] = hit["_id"]
                    doc["distance"] = cosine_similarity
                    results.append(doc)
            logger.info(
                f"[{self.workspace}] Vector query on {self._index_name}: "
                f"top_k={top_k}, threshold={self.cosine_better_than_threshold}, "
                f"total_hits={len(hits)}, "
                f"passed_filter={len(results)}, "
                f"cosine_range=[{min(cosine_similarities, default=0):.4f}, "
                f"{max(cosine_similarities, default=0):.4f}]"
            )
            return results
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return []
            if doc_filter is not None and "index.max_terms_count" in str(e):
                # The limit was lowered after it was cached: read it again,
                # which raises the refusal (QueryDocFilterError) it now calls
                # for, rather than letting a transport error stand for it.
                await self._doc_filter_terms(allowed, refresh=True)
            # Matches the raise-on-unexpected-error convention every other
            # vector backend's query() follows (Postgres/Milvus/Qdrant/Mongo):
            # a transport error is not "no results," which the LLM would
            # otherwise report as a confident "nothing found."
            logger.error(f"[{self.workspace}] Error querying vectors: {e}")
            raise

    async def drop_pending_index_ops(self) -> None:
        """Discard buffered upserts/deletes (pipeline aborting on error)."""
        # ``_flush_lock`` is assigned in ``initialize()``. Before that the
        # instance is unreachable by any other coroutine, so there is nothing
        # to serialise against and the buffers are cleared directly; taking
        # ``async with None`` would raise AttributeError instead, on a path
        # whose callers swallow it. Mirrors ``NanoVectorDBStorage``.
        if self._flush_lock is None:
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()
            return
        async with self._flush_lock:
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()

    async def has_pending_index_ops(self, *, include_deletes: bool = False) -> bool:
        """Whether buffered vector UPSERTS remain (retryable ones are retained).

        The vector side needs its own answer for the same reason the KV side
        does: ``_flush_pending_vector_ops`` keeps per-doc 408/429/5xx failures
        buffered and returns normally, so a successful ``index_done_callback``
        is not proof that every staged vector reached the server. The base
        default would answer ``False`` over a non-empty buffer.

        Deletes are excluded by default, as in the base docstring.
        """

        def _answer() -> bool:
            if self._pending_vector_docs:
                return True
            return include_deletes and bool(self._pending_vector_deletes)

        if self._flush_lock is None:  # see drop_pending_index_ops
            return _answer()
        async with self._flush_lock:
            return _answer()

    async def index_done_callback(self) -> None:
        """Flush pending vector ops and refresh the index for k-NN visibility.

        Flush runs first so that a previously-missing index gets recreated
        by ``_flush_pending_vector_ops`` (via ``_ensure_index_ready``)
        before any buffered writes are abandoned. The refresh step is
        skipped only when the index is still not ready after the flush
        attempt -- refreshing a half-built index is pointless.

        Durability contract: each call embeds and bulk-indexes the *entire*
        pending buffer in one shot. Deferred embedding runs inside
        ``_flush_pending_vector_ops``'s ``_flush_lock`` section (not in
        ``upsert``) precisely so this callback can guarantee every buffered
        vector is embedded and flushed together; only transient per-doc
        failures stay buffered for the next flush. Do not move embedding
        out of the lock -- see ``_flush_pending_vector_ops`` for why.
        """
        await self._flush_pending_vector_ops()
        if not self._index_ready:
            return
        try:
            await self.client.indices.refresh(index=self._index_name)
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return
            # Same proof as the KV commit's refresh: the flush returned, so
            # what it published is durable and only its visibility is late.
            # No caller branches on a VECTOR commit's answer today -- the
            # reference carrier is a KV namespace -- but the contract is the
            # storage layer's, not one namespace's, and a backend that
            # answers only where it is asked drifts.
            raise OpenSearchReferencesIntactError(str(e)) from e

    async def is_empty(self) -> bool:
        """Whether this container holds no vectors. See ``BaseVectorStorage``.

        **No ``except`` here, on purpose.** Every other read on this class
        catches its transport errors and answers with a miss, which is why the
        startup gate could not use them: an outage and an empty container
        arrive as the same value. This method is the one that must tell them
        apart, so a failed read propagates and the gate treats it as "no
        evidence" rather than as emptiness.

        A pending upsert counts as non-empty; ``_pending_vector_deletes`` is
        not subtracted, because ``True`` is the only answer here that can
        refuse a deployment.

        An index this instance has never seen ready is reported empty only
        after ``_recheck_index_presence`` has been allowed to fail loudly --
        unlike the reads below it, which swallow that probe.
        """
        await self._recheck_index_presence()
        async with self._flush_lock:
            if self._pending_vector_docs:
                return False
            index_ready = self._index_ready
        if not index_ready:
            return True
        # `count` is search-based, so a flush that has not been refreshed yet
        # would read as empty. `_refresh_for_search` lives on the KV class
        # only, so the refresh is issued directly here.
        await self.client.indices.refresh(index=self._index_name)
        response = await self.client.count(index=self._index_name)
        return response["count"] == 0

    async def get_exact_count(self) -> int:
        """Exact document count of this index. See ``BaseVectorStorage``.

        Refreshes first, as ``is_empty`` does, because ``count`` is
        search-based. An index that does not exist holds no vectors and
        counts ``0``. No ``except``: a failed read propagates.
        """
        await self._recheck_index_presence()
        async with self._flush_lock:
            if self._pending_vector_docs or self._pending_vector_deletes:
                raise StorageCapabilityError("pending_writes_not_flushed")
            index_ready = self._index_ready
        if not index_ready:
            return 0
        refreshed = await self.client.indices.refresh(index=self._index_name)
        # A refresh that failed on a shard leaves durable writes unsearchable
        # there, so the count below would read an older state. Its `total`
        # also counts replica copies, which an unassigned replica (any
        # single-node cluster) leaves short of `successful` without failing:
        # only `failed` is evidence.
        refresh_shards = (refreshed or {}).get("_shards") or {}
        if refresh_shards.get("failed") != 0:
            raise StorageCapabilityError(f"partial_refresh: {refresh_shards}")
        response = await self.client.count(index=self._index_name)
        # `_count` answers 200 with the shards that did respond; a count over
        # part of the index is not exact.
        shards = response.get("_shards") or {}
        if shards.get("failed") != 0 or shards.get("successful") != shards.get("total"):
            raise StorageCapabilityError(f"partial_shard_count: {shards}")
        return int(response["count"])

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get a vector document by ID, with read-your-writes against the buffer.

        The ``vector`` field is stripped from the result to match every other
        LightRAG vector backend (see ``NanoVectorDBStorage.get_by_id``).
        Callers that need the embedding itself must use ``get_vectors_by_ids``.
        """
        # These reads answer a transport failure with a miss rather than an
        # error (see the except blocks below), so the readiness probe follows
        # the same convention. A WorkspaceIndexCollisionError is NOT swallowed
        # -- it is a ValueError, and a misconfigured index must stay loud.
        try:
            await self._recheck_index_presence()
        except OpenSearchException:
            pass
        # Buffer lookups happen under the namespace lock so an in-flight
        # flush is observed as either "completely before" or "completely
        # after" -- never as a snapshot-swapped intermediate state.
        async with self._flush_lock:
            if id in self._pending_vector_deletes:
                return None
            pending = self._pending_vector_docs.get(id)
            if pending is not None:
                # pending.source is built in upsert from created_at + meta_fields
                # and never carries the embedding, so no "vector" strip is needed
                # here (unlike the mget path below, which excludes it server-side).
                doc = dict(pending.source)
                doc["id"] = id
                return doc
            if not self._index_ready:
                return None
        # Network IO outside the lock so mget RTT doesn't block flush.
        try:
            response = await _mget_optional_doc(
                self.client,
                self._index_name,
                id,
                source_excludes=["vector"],
            )
            if response is None:
                return None
            doc = response["_source"]
            doc.pop("vector", None)  # defensive in case _source_excludes is ignored
            doc["id"] = response["_id"]
            return doc
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return None
            logger.error(f"[{self.workspace}] Error getting vector {id}: {e}")
            return None

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple vector documents by IDs (read-your-writes), preserving order.

        The ``vector`` field is stripped from each result; see ``get_by_id``.
        """
        return await self._read_by_ids(ids, strict=False)

    async def get_by_ids_strict(self, ids: list[str]) -> list[dict[str, Any] | None]:
        """``get_by_ids`` that raises instead of reporting a failed read as a
        miss. See ``BaseVectorStorage.get_by_ids_strict``."""
        return await self._read_by_ids(ids, strict=True)

    async def _read_by_ids(
        self, ids: list[str], *, strict: bool
    ) -> list[dict[str, Any] | None]:
        if not ids:
            return []
        # Non-strict reads answer a transport failure with a miss rather than
        # an error (see the except blocks below), so the readiness probe
        # follows the same convention; strict reads raise at every one of
        # them. A WorkspaceIndexCollisionError is never swallowed -- it is a
        # ValueError, and a misconfigured index must stay loud. An index that
        # is still absent after a probe that did not fail holds nothing, so a
        # strict read answers None for every id, as get_exact_count answers 0.
        try:
            await self._recheck_index_presence()
        except OpenSearchException:
            if strict:
                raise
        buffered: dict[str, dict[str, Any] | None] = {}
        remaining: list[str] = []
        async with self._flush_lock:
            for doc_id in ids:
                if doc_id in self._pending_vector_deletes:
                    buffered[doc_id] = None
                    continue
                pending = self._pending_vector_docs.get(doc_id)
                if pending is not None:
                    # pending.source never carries the embedding; see get_by_id.
                    doc = dict(pending.source)
                    doc["id"] = doc_id
                    buffered[doc_id] = doc
                    continue
                remaining.append(doc_id)
            index_ready = self._index_ready

        doc_map: dict[str, dict[str, Any] | None] = {}
        if remaining and index_ready:
            try:
                response = await self.client.mget(
                    index=self._index_name,
                    body={"ids": remaining},
                    _source_excludes=["vector"],
                )
                docs = response["docs"]
                if strict:
                    # An item can fail on its own (a shard down) and come back
                    # as {"error": ...} without "found": not an absence.
                    # _interpret_mget_item raises on that and on any id or
                    # shape mismatch; positional, so a short answer raises too.
                    if len(docs) != len(remaining):
                        raise RuntimeError(
                            f"OpenSearch mget answered {len(docs)} of "
                            f"{len(remaining)} requested ids"
                        )
                    for item, requested_id in zip(docs, remaining):
                        _interpret_mget_item(item, requested_id)
                for doc in docs:
                    if doc.get("found"):
                        data = doc["_source"]
                        data.pop("vector", None)
                        data["id"] = doc["_id"]
                        doc_map[doc["_id"]] = data
            except OpenSearchException as e:
                if _is_missing_index_error(e):
                    self._mark_index_missing()
                    if strict:
                        raise
                else:
                    if strict:
                        raise
                    logger.error(
                        f"[{self.workspace}] Error getting vectors by ids: {e}"
                    )

        return [
            buffered[doc_id] if doc_id in buffered else doc_map.get(doc_id)
            for doc_id in ids
        ]

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Get vector embeddings for given IDs, with read-your-writes."""
        if not ids:
            return {}
        # These reads answer a transport failure with a miss rather than an
        # error (see the except blocks below), so the readiness probe follows
        # the same convention. A WorkspaceIndexCollisionError is NOT swallowed
        # -- it is a ValueError, and a misconfigured index must stay loud.
        try:
            await self._recheck_index_presence()
        except OpenSearchException:
            pass
        result: dict[str, list[float]] = {}
        remaining: list[str] = []
        async with self._flush_lock:
            docs_to_embed: list[tuple[str, _PendingVectorDoc]] = []
            for doc_id in ids:
                if doc_id in self._pending_vector_deletes:
                    continue
                pending = self._pending_vector_docs.get(doc_id)
                if pending is not None:
                    if pending.vector is None:
                        docs_to_embed.append((doc_id, pending))
                    else:
                        result[doc_id] = pending.vector.copy()
                    continue
                remaining.append(doc_id)
            index_ready = self._index_ready

            if docs_to_embed:
                contents = [pending_doc.content for _, pending_doc in docs_to_embed]
                batches = [
                    contents[i : i + self._max_batch_size]
                    for i in range(0, len(contents), self._max_batch_size)
                ]
                try:
                    embeddings_list = await asyncio.gather(
                        *[
                            self.embedding_func(batch, context="document")
                            for batch in batches
                        ]
                    )
                except Exception as e:
                    logger.error(
                        f"[{self.workspace}] Error lazily embedding pending vectors "
                        f"(upserts={len(docs_to_embed)}): {e}"
                    )
                    raise
                embeddings = np.concatenate(embeddings_list)
                # Explicit check (not assert): see _flush_pending_vector_ops.
                if len(embeddings) != len(docs_to_embed):
                    raise RuntimeError(
                        f"[{self.workspace}] Embedding count mismatch: expected "
                        f"{len(docs_to_embed)}, got {len(embeddings)}"
                    )
                for i, ((doc_id, pending_doc), embedding) in enumerate(
                    zip(docs_to_embed, embeddings), start=1
                ):
                    pending_doc.vector = embedding.tolist()
                    result[doc_id] = pending_doc.vector.copy()
                    await _cooperative_yield(i)

        if not remaining:
            return result
        if not index_ready:
            return result
        try:
            response = await self.client.mget(
                index=self._index_name,
                body={"ids": remaining},
                _source_includes=["vector"],
            )
            for doc in response["docs"]:
                if doc.get("found") and "vector" in doc.get("_source", {}):
                    result[doc["_id"]] = doc["_source"]["vector"]
            return result
        except OpenSearchException as e:
            if _is_missing_index_error(e):
                self._mark_index_missing()
                return result
            logger.error(f"[{self.workspace}] Error getting vectors: {e}")
            return result

    async def delete(self, ids: list[str]) -> None:
        """Buffer vector deletes for batched flush.

        A delete cancels any pending upsert for the same id; the actual bulk
        delete is performed by ``_flush_pending_vector_ops`` during the next
        ``index_done_callback`` / ``finalize`` call.
        """
        if not ids:
            return
        if isinstance(ids, set):
            ids = list(ids)
        async with self._flush_lock:
            for doc_id in ids:
                self._pending_vector_docs.pop(doc_id, None)
                self._pending_vector_deletes.add(doc_id)
        logger.debug(
            f"[{self.workspace}] Buffered delete for {len(ids)} vectors in {self.namespace}"
        )

    async def delete_entity(self, entity_name: str) -> None:
        """Buffer an entity vector delete by computing its hash ID."""
        entity_id = compute_mdhash_id(entity_name, prefix="ent-")
        async with self._flush_lock:
            self._pending_vector_docs.pop(entity_id, None)
            self._pending_vector_deletes.add(entity_id)
        logger.debug(f"[{self.workspace}] Buffered delete for entity {entity_name}")

    async def delete_entity_relation(self, entity_name: str) -> None:
        """Delete all relation vectors where entity appears as src or tgt.

        The whole method runs under ``_flush_lock`` so the ``delete_by_query``
        cannot interleave with an in-flight bulk indexing of a related doc.
        Buffered upserts that match are pruned in-memory; persisted rows are
        removed via the server-side ``delete_by_query``.

        Buffer semantics — post-prune with caller short-circuit contract:
            Matching pending upserts are pruned **only after** the
            server-side ``delete_by_query`` succeeds (or returns the
            equivalent of "index already missing"). On any other server
            failure the exception is re-raised and the pending buffer
            stays intact so a higher-level retry can still observe the
            buffered relation vectors. Correctness relies on the caller
            short-circuiting before ``index_done_callback`` can run;
            ``adelete_by_entity`` in ``utils_graph.py`` honors this.

            Previously this method pre-pruned the buffer and swallowed
            ``OpenSearchException`` into a ``logger.error`` — that
            combination silently dropped both the buffered relation
            vectors and the server-side failure signal, leaving the
            caller's graph + vector store permanently inconsistent.
        """

        def _prune_pending() -> None:
            for doc_id in [
                k
                for k, v in self._pending_vector_docs.items()
                if v.source.get("src_id") == entity_name
                or v.source.get("tgt_id") == entity_name
            ]:
                self._pending_vector_docs.pop(doc_id, None)

        async with self._flush_lock:
            if not self._index_ready:
                # No server state to mutate; buffer prune is the only
                # delete intent we can record.
                _prune_pending()
                return

            body = {
                "query": {
                    "bool": {
                        "should": [
                            {"term": {"src_id": entity_name}},
                            {"term": {"tgt_id": entity_name}},
                        ]
                    }
                }
            }
            try:
                # conflicts="proceed" tolerates stale search view after refresh removal.
                await self.client.delete_by_query(
                    index=self._index_name, body=body, params={"conflicts": "proceed"}
                )
            except OpenSearchException as e:
                if _is_missing_index_error(e):
                    # Index gone is equivalent to "all rows already
                    # deleted" — safe to prune pending and treat as
                    # success.
                    self._mark_index_missing()
                    _prune_pending()
                    return
                logger.error(
                    f"[{self.workspace}] Error deleting relations for {entity_name}: {e}"
                )
                raise

            # Server-side delete succeeded — safe to prune the pending
            # buffer so subsequent flushes don't re-upsert the deleted
            # relations.
            _prune_pending()
            logger.debug(
                f"[{self.workspace}] Deleted relations for entity {entity_name}"
            )

    async def drop(self) -> dict[str, str]:
        """Delete and recreate the vector index, discarding pending buffers.

        Runs entirely under ``_flush_lock`` so a concurrent flush / upsert
        cannot land writes against an index that is being deleted and
        rebuilt.
        """
        async with self._flush_lock:
            # Pending writes are meaningless once the index is dropped.
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()
            try:
                try:
                    await self.client.indices.delete(index=self._index_name)
                    logger.info(
                        f"[{self.workspace}] Dropped vector index: {self._index_name}"
                    )
                except NotFoundError:
                    logger.info(
                        f"[{self.workspace}] Vector index already missing during drop: {self._index_name}"
                    )
                # Recreate the index
                await self._create_knn_index_if_not_exists()
                self._index_ready = True
                logger.info(
                    f"[{self.workspace}] Dropped and recreated vector index: {self._index_name}"
                )
                return {
                    "status": "success",
                    "message": f"Vector index {self._index_name} dropped and recreated",
                }
            except OpenSearchException as e:
                self._mark_index_missing()
                logger.error(f"[{self.workspace}] Error dropping vector index: {e}")
                return {"status": "error", "message": str(e)}
            except Exception as e:
                self._mark_index_missing()
                logger.error(
                    f"[{self.workspace}] Unexpected error dropping vector index: {e}"
                )
                return {"status": "error", "message": str(e)}
