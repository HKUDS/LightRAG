import asyncio
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Awaitable, Callable, Collection, Iterable, final, Optional, Dict
from dataclasses import dataclass, fields
import numpy as np
from lightrag.utils import (
    logger,
    bounded_submit,
    compute_mdhash_id,
    get_loop_semaphore,
    _cooperative_yield,
    _bounded_submit_impl,
    _consume_future_exception,
    _wait_deferring_cancellation,
    validate_workspace,
    validate_workspace_override,
)
from ..base import BaseVectorStorage
from ..constants import (
    DEFAULT_MAX_FILE_PATH_LENGTH,
    DEFAULT_QUERY_PRIORITY,
    GRAPH_FIELD_SEP,
    MILVUS_SUBMIT_LIMIT,
)
from ..exceptions import (
    StorageCapabilityError,
    StorageControlPlaneError,
    VectorSpaceMismatchError,
)
from ..kg.shared_storage import get_data_init_lock, get_namespace_lock
import pipmaster as pm

if not pm.is_installed("pymilvus"):
    pm.install("pymilvus>=2.6.2")

import configparser
import grpc  # type: ignore
from pymilvus import (  # type: ignore
    MilvusClient,
    MilvusException,
    DataType,
    CollectionSchema,
    FieldSchema,
)
from packaging import version

config = configparser.ConfigParser()
config.read("config.ini", "utf-8")


# ---------------------------------------------------------------------------
# Blocking gRPC off the event loop
# ---------------------------------------------------------------------------
#
# MilvusClient is a synchronous SDK: `search`, `upsert`, `delete` and
# `load_collection` all block until the server answers. Awaited inline from an
# `async def`, they hold the only thread serving HTTP for the whole round trip,
# and these round trips are not uniformly short -- a 64MB upsert batch, or a
# cold `load_collection` (pymilvus polls until the collection is loaded), is
# seconds rather than milliseconds.
#
# Not the default executor (`asyncio.to_thread`): that pool is
# `min(32, cpu + 4)` workers with an unbounded wait queue, and it is shared with
# `UnifiedLock._acquire_mp_lock_in_executor`, login password hashing and the
# document routes' `stat()` calls. Parking Milvus round trips there makes every
# `pipeline_status` / namespace lock acquisition under gunicorn -- and every
# login -- queue behind them, which is why `get_storage_io_executor` and
# `get_chunking_executor` carry the same warning.
#
# Not `run_in_storage_io` either: that pool has a single worker, which would
# serialize every search in the process behind one flush.
#
# Invariants for anything submitted here:
#   * no nested submission -- a submitted callable must not submit again;
#   * synchronous SDK calls only: awaiting a coroutine from the worker would
#     park it on the loop while the loop waits for the worker;
#   * no re-entry into the storage layer, which takes `NamespaceLock` -- the
#     caller already holds it and it is not reentrant. The pool therefore holds
#     no locks and cannot take part in a cycle.

_MILVUS_EXECUTOR: Optional[ThreadPoolExecutor] = None
_MILVUS_EXECUTOR_GUARD = threading.Lock()


def get_milvus_executor() -> ThreadPoolExecutor:
    """The process-wide pool used for blocking MilvusClient calls."""
    global _MILVUS_EXECUTOR
    if _MILVUS_EXECUTOR is None:
        with _MILVUS_EXECUTOR_GUARD:
            if _MILVUS_EXECUTOR is None:
                _MILVUS_EXECUTOR = ThreadPoolExecutor(
                    max_workers=MILVUS_SUBMIT_LIMIT,
                    thread_name_prefix="lightrag-milvus",
                )
    return _MILVUS_EXECUTOR


async def run_in_milvus_executor(
    fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """Run one blocking MilvusClient call off the event loop thread.

    Cancellation behaves exactly as `asyncio.to_thread` does: cancelling the
    caller releases the awaiter while the call itself runs to completion in the
    pool. Callers that must not return before the call has landed keep their own
    deferral (see `_flush_pending_vector_ops`).

    Accepted residue: the semaphore is per event loop (it has to be --
    `asyncio.Semaphore` binds to the first loop that waits on it, see
    `get_loop_semaphore`) while the executor is per process, so N concurrently
    active loops in one process could have N * MILVUS_SUBMIT_LIMIT submissions
    outstanding. That bounds nothing worse than queue depth: concurrent Milvus
    round trips stay capped at the pool width process-wide, because a blocking
    SDK call in flight IS an occupied worker and `ThreadPoolExecutor` never
    starts more than `max_workers` of them; and a queued submission holds only
    arguments its awaiting caller already keeps alive, so the queue duplicates
    no memory. The deployment shape has one active loop per process anyway
    (gunicorn forks a worker per loop, each with its own gRPC channel), and the
    three sibling pools carry the identical per-loop/per-process split.
    """
    semaphore = get_loop_semaphore("milvus", MILVUS_SUBMIT_LIMIT)
    return await bounded_submit(get_milvus_executor(), semaphore, fn, *args, **kwargs)


async def run_in_milvus_executor_uninterruptible(
    fn: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: Optional[dict[str, Any]] = None,
    *,
    on_committed: Optional[Callable[[], Awaitable[Any]]] = None,
) -> Any:
    """Run one blocking MilvusClient call that the CALLER must not outlive.

    `run_in_milvus_executor` lets a cancelled caller return while the thread
    runs on. That is right for a read, and wrong wherever the caller holds
    something the thread's work depends on -- `_flush_lock`, a closed reader
    gate, the `destructive_busy` reservation its own caller took. Releasing
    those while the SDK call is still in flight lets a writer land a row that
    the still-running call then erases.

    Deferring the caller's cancellation is not enough by itself, because a
    cancellation can arrive at the awaiting task DIRECTLY -- a shutdown that
    cancels every pending task does exactly that. `_bounded_submit_impl`'s
    loop-and-shield holds through repeated cancellation and returns only once
    the executor future is done, which is what makes the hold real rather than
    nominal. The withheld cancellation is re-raised afterwards, stamped, so a
    caller that rewrites it is never told the write did not happen.

    `on_committed` is bookkeeping that must not be separated from a call that
    landed (pruning a buffer the delete just made stale). It runs inside the
    same uncancellable region, and only if the call actually succeeded.

    Takes `args` / `kwargs` as containers rather than `*args, **kwargs`, for
    the reason `_bounded_submit_impl` states: a control keyword on the
    signature would otherwise collide with an argument meant for `fn`.
    """
    semaphore = get_loop_semaphore("milvus", MILVUS_SUBMIT_LIMIT)
    return await _bounded_submit_impl(
        get_milvus_executor(),
        semaphore,
        fn,
        args,
        kwargs or {},
        wait_for_completion=True,
        on_committed=on_committed,
    )


# "The collection exists" flag, keyed by (running loop, collection).
#
# By COLLECTION rather than by instance, like the writer lock
# (`get_namespace_lock(namespace=final_namespace)`): several
# MilvusVectorDBStorage objects can resolve to the SAME collection -- two
# LightRAG instances, or distinct workspaces collapsed by the MILVUS_WORKSPACE
# override -- and a drop through one of them must gate the readers of all of
# them.
#
# By LOOP because `asyncio.Event` is loop-bound in fact if not in signature:
# `wait()` on a SET event returns without touching the loop, but one that
# actually blocks binds the event, `set()` from elsewhere is not thread-safe,
# and a later loop blocking on it raises "bound to a different event loop".
# Sharing one event across loops would therefore trade a read that fails during
# a clear for a hang or a spurious error -- the mirror of the residue, not an
# improvement on it. `get_loop_semaphore` keys the submit semaphore the same
# way and for the same reason.
#
# So a drop on one loop does not gate readers on another loop in the same
# process, exactly as it does not gate other processes. What those readers get
# is on `_run_gated`. The deployment shape is one active loop per process
# anyway (gunicorn forks a worker per loop), which is what
# `run_in_milvus_executor` says about its own per-loop/per-process split.


class _CollectionGate:
    """Reader lease and drop barrier for one collection on one event loop.

    Two halves, and the pair is what makes the guarantee: readers hold a LEASE
    across each blocking SDK call, and a rebuild first CLOSES the gate (no new
    lease is granted) and then waits for the outstanding leases to drain. A
    flag alone cannot do it -- between a reader checking the flag and its call
    reaching a pool thread, a rebuild can remove the collection underneath it.

    The lease spans one submission, never a whole method: it covers the wait
    for a pool permit and the SDK round trip, and nothing else. That bound is
    the whole reason this is affordable -- a rebuild never waits for an
    embedding round trip a reader happens to be sitting in between two of its
    calls, which is what makes a drain viable on a destructive path at all.

    It is NOT only the calls executing against the server, though: a read that
    has a lease but is still queued for one of the ``MILVUS_SUBMIT_LIMIT``
    permits holds it too, so a rebuild also waits out the backlog standing at
    the moment the gate closed. Bounded and non-growing -- the closed gate
    admits no new reader, and the backlog drains at full pool width -- but on a
    saturated pool that is several round trips, not one. Counting only
    submitted work would mean learning from ``bounded_submit`` when it hands a
    call to a thread, and it deliberately declares no keyword arguments of its
    own; that seam would have to be cut in ``lightrag/utils.py``, for every
    pool that shares it.

    ``acquire_read`` takes the lease and then RE-CHECKS the gate, handing it
    back if a rebuild closed it in between. Both steps run without an await
    between them, so a rebuild sees either the lease (and waits for it) or a
    reader that has backed off -- never a lease it missed.
    """

    def __init__(self) -> None:
        self._open = asyncio.Event()
        self._open.set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._leases = 0

    def is_open(self) -> bool:
        return self._open.is_set()

    async def acquire_read(self) -> None:
        while True:
            await self._open.wait()
            self._leases += 1
            self._idle.clear()
            if self._open.is_set():
                return
            self.release_read()

    def release_read(self) -> None:
        self._leases -= 1
        if self._leases <= 0:
            self._idle.set()

    def close(self) -> None:
        """Refuse new leases. Call ``reopen`` from a ``finally``."""
        self._open.clear()

    async def wait_idle(self) -> None:
        """Wait for the in-flight reads to finish. Bounded by their round trips."""
        await self._idle.wait()

    def reopen(self) -> None:
        self._open.set()


_COLLECTION_GATES: dict[int, tuple[Any, dict[str, _CollectionGate]]] = {}
# Ownership marker written into a collection's schema description, and the
# shape of a model collection's name with its in-place-migration backups. See
# ``MilvusVectorDBStorage.drop_sibling_models``.
_OWNERSHIP_MARKER_PREFIX = "[lightrag:"
_SIBLING_COLLECTION_RE = re.compile(r"_\d+d(_temp|_old)?$")

_COLLECTION_GATES_GUARD = threading.Lock()


def get_collection_gate(final_namespace: str) -> _CollectionGate:
    """The running loop's reader gate for one Milvus collection, open when idle.

    Must be called from inside the loop that will await it -- never cached on
    an instance, which outlives any one loop (successive ``asyncio.run()``
    calls on the same ``LightRAG`` object are the ordinary way that happens).

    The entry holds a strong reference to the loop on purpose: an event that
    never had to block never learns which loop it belongs to, so there would be
    nothing to test ``is_closed()`` on and no way to detect ``id()`` reuse.
    Closed loops are swept on the next call, same as ``_fallback_semaphore``.
    """
    loop = asyncio.get_running_loop()
    with _COLLECTION_GATES_GUARD:
        for stale_key, (stale_loop, _) in list(_COLLECTION_GATES.items()):
            if stale_loop.is_closed():
                _COLLECTION_GATES.pop(stale_key, None)
        key = id(loop)
        entry = _COLLECTION_GATES.get(key)
        if entry is None or entry[0] is not loop:
            entry = (loop, {})
            _COLLECTION_GATES[key] = entry
        gate = entry[1].get(final_namespace)
        if gate is None:
            gate = _CollectionGate()
            entry[1][final_namespace] = gate
        return gate


@dataclass
class _PendingVectorDoc:
    """Buffered vector upsert waiting for embedding and/or bulk flush."""

    source: dict[str, Any]
    content: str
    vector: list[float] | None = None


# Flush-time batching limits. Milvus' server-side proxy rejects any single
# gRPC message larger than ~64MB (grpc.serverMaxRecvSize); the client library
# cannot raise that ceiling, so large flushes must be split client-side.
# The payload-byte budget is the primary limiter; the record-count caps are a
# secondary guard that only binds when individual records are small.
# Upsert and delete have separate count caps on purpose: upsert records each
# carry a full embedding vector and are far heavier than delete pks, so the
# upsert batch count is kept much smaller than the delete one.
DEFAULT_MILVUS_UPSERT_MAX_PAYLOAD_BYTES = (
    32 * 1024 * 1024
)  # 32MB, well below the 64MB gRPC ceiling
DEFAULT_MILVUS_UPSERT_MAX_RECORDS_PER_BATCH = 128
DEFAULT_MILVUS_DELETE_MAX_RECORDS_PER_BATCH = 1000


# Default MILVUS_LOAD_TIMEOUT. pymilvus' load_collection() without a timeout
# returns only when the load reaches 100%, and the server does not always end
# a load that cannot complete, so an unbounded wait can block queries, flushes
# and startup for good. 600s matches Milvus' own queryCoord.loadTimeoutSeconds
# default; a deployment whose largest collection needs longer to cold-load
# raises it, and 0 restores the unbounded wait.
DEFAULT_MILVUS_LOAD_TIMEOUT_SECONDS = 600.0


class MilvusCollectionLoadError(StorageControlPlaneError):
    """An existing collection could not be loaded (refused, or still loading
    when MILVUS_LOAD_TIMEOUT expired).
    """


# Read-path response-size ceiling. Unlike the write path above,
# a query() response that crosses the gRPC message ceiling isn't rejected by
# self-hosted Milvus's much larger ~64MB limit — it's rejected by the ~4MB
# gRPC default that managed gateways (e.g. Zilliz Cloud) enforce and don't
# expose a way to raise. 2MB keeps a 2x margin under that 4MB ceiling.
MILVUS_QUERY_MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2MB
MILVUS_QUERY_MAX_RECORDS_PER_BATCH = 256
MILVUS_QUERY_ROW_OVERHEAD_BYTES = 256

# Substrings that mark a query() failure as "the response was too large"
# rather than a connection or parameter error. Metadata rows carry no
# estimable size (`content` and `source_id` are each capped only by
# MILVUS_MAX_VARCHAR_BYTES), so the record cap above cannot be a byte-level
# guarantee for them; a page that still overflows is bisected and retried
# instead of failing the whole read. Deriving the metadata page size from
# those schema limits statically would instead assume ~200KB per row and
# shrink every page to ~10 ids, inflating the common case (multi-KB
# `content`) by roughly an order of magnitude for an overflow that is rare.
#
# Matched on the message text only, never on the gRPC RESOURCE_EXHAUSTED
# status: that status also covers per-user quota (grpc's own docs say so), and
# a rate-limited call bisected into ~log2(page_size) immediate no-backoff
# retries would amplify the throttling it misread. The status buys no recall
# either — grpc-core always attaches this text to a genuine oversize response
# — so quota errors fail fast instead.
MILVUS_QUERY_RESPONSE_TOO_LARGE_MARKERS = ("received message larger than max",)

# Consistency level for every point read (`query()` by id or by filter).
# Collections are created without a level, so the server default -- Bounded --
# applies to any request that does not name one. Bounded serves a snapshot up to
# `common.gracefulTime` (5 s by default) old, so a row upserted or deleted by
# the flush that just emptied `_pending_vector_docs` / `_pending_vector_deletes`
# can be missing from, or still present in, the next read. The write buffer
# gives read-your-writes only until that flush. Reads whose answer drives a
# decision or is shown back to the caller -- `delete_entity_relation`'s
# victim lookup, `is_empty`, `get_by_id(s)`, `get_vectors_by_ids` -- therefore
# ask for Strong, which waits for the server's time tick (`timeTickInterval`,
# 200 ms by default) instead of reading a stale snapshot. Passed per request
# rather than set at creation, so collections created before this change get it
# too.
#
# Accepted residue: vector search (`MilvusVectorDBStorage.query()`, which calls
# `client.search`) stays on the collection default. A search that misses
# vectors written moments ago is ordinary retrieval lag, healed by the next
# search, and Strong would add a time-tick wait to every query. The schema
# migration's `query_iterator` is also left on its default: it runs inside
# `initialize()`, before this instance has written anything, so it copies rows
# an earlier run flushed.
MILVUS_POINT_READ_CONSISTENCY_LEVEL = "Strong"

# Schema-migration resilience. A transient Milvus outage during the long
# iterator-based migration must not kill worker startup: when pymilvus'
# internal reconnect fails it closes the gRPC channel for good, so every later
# call on the same client raises "Cannot invoke RPC on closed channel!". On a
# connection-class failure the whole migration attempt is therefore retried
# from scratch with a rebuilt MilvusClient (the source collection is untouched
# until the final rename and each attempt drops the leftover _temp collection
# first, so a full re-run is always safe). The max backoff is kept above
# pymilvus' connection-pool idle health-check threshold (IDLE_THRESHOLD_SECONDS
# = 30s in pymilvus 3.x) so a rebuilt client is guaranteed to get a
# health-checked/recovered channel rather than the same dead pooled handler.
DEFAULT_MILVUS_MIGRATION_MAX_RETRIES = 5
DEFAULT_MILVUS_MIGRATION_RETRY_BACKOFF_SECONDS = 5.0
DEFAULT_MILVUS_MIGRATION_RETRY_MAX_BACKOFF_SECONDS = 60.0
MILVUS_MIGRATION_RETRY_BACKOFF_MULTIPLIER = 3.0
DEFAULT_MILVUS_MIGRATION_ITERATOR_BATCH_SIZE = 2000

# Schema-migration memory back-pressure. The bulk copy inserts the whole source
# collection into the temp collection with no client-side throttle, so the
# Milvus data node accumulates growing insert-buffer segments until its own
# auto-flush catches up; under a large migration this can exhaust server memory
# (the temp collection is not loaded, so query-node memory is already bounded —
# this is the data-node write buffer). Flushing every N migrated rows seals
# those segments to object storage and blocks until the flush returns, giving
# the server natural back-pressure. 0 disables periodic flush (rely on Milvus
# auto-flush). The interval is kept coarse so it does not spawn many tiny
# segments (which would burden later compaction). An optional per-batch sleep
# lets a small server breathe between batches; 0 disables it.
DEFAULT_MILVUS_MIGRATION_FLUSH_INTERVAL_ROWS = 50000
DEFAULT_MILVUS_MIGRATION_BATCH_SLEEP_SECONDS = 0.0

# Substrings that mark an exception as a transient connection failure (worth a
# retry with a rebuilt client) rather than a schema/parameter error.
MILVUS_RETRYABLE_CONNECTION_ERROR_MARKERS = (
    "unavailable",  # grpc UNAVAILABLE / "server unavailable"
    "ping timeout",
    "deadline exceeded",
    "connection refused",
    "connection reset",
    "broken pipe",
    "closed channel",  # ValueError: Cannot invoke RPC on closed channel!
    "fail connecting to server",  # pymilvus _wait_for_channel_ready
    "failed to connect",
)

MILVUS_MAX_VARCHAR_BYTES = 65535
# The Milvus primary key. Truncating it would let two distinct ids collapse to
# the same key (silent overwrite) and make the row unreachable by its real id
# via get_by_id/delete, so it must never be truncated under any circumstance.
MILVUS_PRIMARY_KEY_FIELDS = frozenset({"id"})
# Non-primary identity fields. They are not the Milvus primary key, so the row
# stays uniquely keyed by `id` even if these collide after truncation (no
# storage-level overwrite). On the live upsert path we still reject oversize
# values so callers fix their input; during migration of pre-existing data we
# truncate-and-warn instead, so a single pathological legacy value cannot abort
# the whole collection migration.
MILVUS_IDENTITY_VARCHAR_FIELDS = frozenset(
    {"id", "entity_name", "full_doc_id", "src_id", "tgt_id"}
)
# Fields whose value is a GRAPH_FIELD_SEP-joined list of ids (chunk ids / file
# paths). When such a value overflows we truncate on the last separator that
# fits rather than mid-id, so we drop whole ids instead of leaving a dangling
# partial id that resolves to nothing.
MILVUS_SEPARATOR_JOINED_FIELDS = frozenset({"source_id", "file_path"})

# Supported index types
SUPPORTED_INDEX_TYPES = {
    "AUTOINDEX",
    "HNSW",
    "HNSW_SQ",
    "HNSW_PQ",
    "HNSW_PRQ",
    "IVF_FLAT",
    "IVF_SQ8",
    "IVF_PQ",
    "DISKANN",
    "SCANN",
}

# The only vector metric LightRAG builds or searches with. Every query passes
# cosine_better_than_threshold as Milvus's range-search radius, which is a
# similarity lower bound only under COSINE (under L2 it is a distance upper
# bound). See docs/MilvusConfigurationGuide.md#distance-metric.
VECTOR_METRIC_TYPE = "COSINE"

# Ignored MILVUS_METRIC_TYPE / metric_type values already warned about, so the
# deprecation warning appears once per value per process, not per namespace.
_IGNORED_METRIC_TYPES_WARNED: set[str] = set()

# HNSW_SQ quantization types
SUPPORTED_SQ_TYPES = {"SQ4U", "SQ6", "SQ8", "BF16", "FP16"}
SUPPORTED_REFINE_TYPES = {"SQ6", "SQ8", "BF16", "FP16", "FP32"}

# Index type version requirements
# Important: HNSW_SQ was first introduced in Milvus 2.6.8 (not 2.5)
INDEX_VERSION_REQUIREMENTS = {
    "HNSW_SQ": "2.6.8",  # HNSW_SQ requires Milvus 2.6.8+ (supports sq_types such as SQ4U, SQ6, SQ8, BF16, FP16)
}


def _get_env_bool(key: str, default: bool = False) -> bool:
    """Parse environment variable as boolean"""
    val = os.environ.get(key, "").lower()
    if val in ("true", "1", "yes", "on"):
        return True
    elif val in ("false", "0", "no", "off"):
        return False
    return default


def _get_env_int(key: str, default: int) -> int:
    """Parse environment variable as integer"""
    val = os.environ.get(key, "")
    if val:
        try:
            return int(val)
        except ValueError:
            logger.warning(
                f"Invalid integer value for {key}: {val}, using default {default}"
            )
    return default


def _escape_milvus_str(val: str) -> str:
    """Escape a value embedded in a double-quoted Milvus filter literal."""
    return (
        val.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _warn_ignored_metric_type(requested: Optional[str]) -> None:
    """Warn, once per value, that a non-COSINE metric request is ignored."""
    if not requested:
        return
    normalized = str(requested).strip().upper()
    if not normalized or normalized == VECTOR_METRIC_TYPE:
        return
    if normalized in _IGNORED_METRIC_TYPES_WARNED:
        return
    _IGNORED_METRIC_TYPES_WARNED.add(normalized)
    logger.warning(
        f"Milvus metric type '{requested}' is no longer supported and is ignored: "
        f"LightRAG always uses {VECTOR_METRIC_TYPE}. Remove MILVUS_METRIC_TYPE / "
        "metric_type from your configuration. An existing collection indexed "
        f"with another metric is re-indexed with {VECTOR_METRIC_TYPE} at startup "
        "(see docs/MilvusConfigurationGuide.md#distance-metric)."
    )


@dataclass
class MilvusIndexConfig:
    """
    Milvus vector index configuration class

    Supports configuration via environment variables or initialization parameters.
    Initialization parameters take precedence over environment variables.

    ``metric_type`` / ``MILVUS_METRIC_TYPE`` are deprecated and ignored: the
    metric is always ``VECTOR_METRIC_TYPE`` (COSINE), and a non-COSINE value
    only logs a warning. The field stays so callers passing it keep working.
    """

    # Base configuration
    index_type: Optional[str] = None
    metric_type: Optional[str] = None  # Deprecated: always resolved to COSINE

    # HNSW series parameters
    hnsw_m: Optional[int] = None
    hnsw_ef_construction: Optional[int] = None
    hnsw_ef: Optional[int] = None

    # HNSW_SQ specific parameters
    sq_type: Optional[str] = None
    sq_refine: Optional[bool] = None
    sq_refine_type: Optional[str] = None
    sq_refine_k: Optional[int] = None

    # IVF series parameters
    ivf_nlist: Optional[int] = None
    ivf_nprobe: Optional[int] = None

    def __post_init__(self):
        """Load configuration from environment variables (init parameters take precedence)"""
        # Index type
        self.index_type = (
            self.index_type or os.environ.get("MILVUS_INDEX_TYPE", "AUTOINDEX")
        ).upper()

        # Metric type: fixed to COSINE; a requested other metric is ignored
        requested_metric = self.metric_type or os.environ.get("MILVUS_METRIC_TYPE")
        _warn_ignored_metric_type(requested_metric)
        self.metric_type = VECTOR_METRIC_TYPE

        # HNSW parameters
        # Defaults aligned with Milvus 2.4+ official documentation
        if self.hnsw_m is None:
            self.hnsw_m = _get_env_int("MILVUS_HNSW_M", 16)
        if self.hnsw_ef_construction is None:
            self.hnsw_ef_construction = _get_env_int("MILVUS_HNSW_EF_CONSTRUCTION", 360)
        if self.hnsw_ef is None:
            self.hnsw_ef = _get_env_int("MILVUS_HNSW_EF", 200)

        # HNSW_SQ parameters
        if self.sq_type is None:
            self.sq_type = os.environ.get("MILVUS_HNSW_SQ_TYPE", "SQ8").upper()
        if self.sq_refine is None:
            self.sq_refine = _get_env_bool("MILVUS_HNSW_SQ_REFINE", False)
        if self.sq_refine_type is None:
            self.sq_refine_type = os.environ.get(
                "MILVUS_HNSW_SQ_REFINE_TYPE", "FP32"
            ).upper()
        if self.sq_refine_k is None:
            self.sq_refine_k = _get_env_int("MILVUS_HNSW_SQ_REFINE_K", 10)

        # IVF parameters
        if self.ivf_nlist is None:
            self.ivf_nlist = _get_env_int("MILVUS_IVF_NLIST", 1024)
        if self.ivf_nprobe is None:
            self.ivf_nprobe = _get_env_int("MILVUS_IVF_NPROBE", 16)

        # Validate configuration
        self._validate()

    def _validate(self):
        """Validate configuration validity"""
        if self.index_type not in SUPPORTED_INDEX_TYPES:
            raise ValueError(
                f"Unsupported index type: {self.index_type}. "
                f"Supported: {SUPPORTED_INDEX_TYPES}"
            )

        if self.index_type == "HNSW_SQ":
            if self.sq_type not in SUPPORTED_SQ_TYPES:
                raise ValueError(
                    f"Unsupported sq_type: {self.sq_type}. "
                    f"Supported: {SUPPORTED_SQ_TYPES}"
                )
            if self.sq_refine and self.sq_refine_type not in SUPPORTED_REFINE_TYPES:
                raise ValueError(
                    f"Unsupported refine_type: {self.sq_refine_type}. "
                    f"Supported: {SUPPORTED_REFINE_TYPES}"
                )

        # Parameter range validation
        if not (2 <= self.hnsw_m <= 2048):
            raise ValueError(f"hnsw_m must be in [2, 2048], got {self.hnsw_m}")
        if self.hnsw_ef_construction < 1:
            raise ValueError(
                f"hnsw_ef_construction must be >= 1, got {self.hnsw_ef_construction}"
            )
        if self.ivf_nlist < 1 or self.ivf_nlist > 65536:
            raise ValueError(f"ivf_nlist must be in [1, 65536], got {self.ivf_nlist}")

    def validate_milvus_version(self, server_version: str) -> None:
        """
        Validate Milvus server version supports the configured index type

        Args:
            server_version: Milvus server version string (e.g., "2.6.9")

        Raises:
            ValueError: Version does not meet index type requirements
        """
        current_ver = version.parse(
            server_version.split("-")[0]
        )  # Handle "2.6.9-dev" format

        # Check HNSW_SQ index type version requirements (requires 2.6.8+)
        if self.index_type == "HNSW_SQ":
            required = INDEX_VERSION_REQUIREMENTS["HNSW_SQ"]
            if current_ver < version.parse(required):
                raise ValueError(
                    f"HNSW_SQ requires Milvus {required}+, "
                    f"current version: {server_version}"
                )

        logger.info(
            f"Milvus version {server_version} validated for index type "
            f"{self.index_type}"
            + (f" with sq_type {self.sq_type}" if self.index_type == "HNSW_SQ" else "")
        )

    def build_index_params(self, index_params, field_name: str = "vector"):
        """
        Build pymilvus index parameters

        Args:
            index_params: IndexParams instance (from compatibility helper or client.prepare_index_params())
            field_name: Vector field name

        Returns:
            IndexParams object, or a dict fallback when direct API creation is needed.
        """
        if index_params is None:
            if self.index_type == "AUTOINDEX":
                logger.info(
                    "Using AUTOINDEX with direct API fallback because IndexParams is unavailable"
                )
                return {
                    "field_name": field_name,
                    "index_type": self.index_type,
                    "metric_type": self.metric_type,
                    "params": {},
                }
            raise RuntimeError(
                f"IndexParams not available but required for index type "
                f"'{self.index_type}'. Ensure pymilvus is installed correctly."
            )

        params: Dict[str, Any] = {}

        # HNSW series indexes
        if self.index_type in ("HNSW", "HNSW_SQ", "HNSW_PQ", "HNSW_PRQ"):
            params["M"] = self.hnsw_m
            params["efConstruction"] = self.hnsw_ef_construction

            # HNSW_SQ specific parameters
            if self.index_type == "HNSW_SQ":
                params["sq_type"] = self.sq_type
                if self.sq_refine:
                    params["refine"] = True
                    params["refine_type"] = self.sq_refine_type

        # IVF series indexes
        elif self.index_type in ("IVF_FLAT", "IVF_SQ8", "IVF_PQ"):
            params["nlist"] = self.ivf_nlist

        # DISKANN / SCANN have no additional params

        index_params.add_index(
            field_name=field_name,
            index_type=self.index_type,
            metric_type=self.metric_type,
            params=params,
        )

        logger.info(
            f"Milvus index configured: type={self.index_type}, "
            f"metric={self.metric_type}, params={params}"
        )

        return index_params

    def build_search_params(self) -> Dict[str, Any]:
        """
        Build search parameters

        Returns:
            Search parameters dictionary
        """
        search_params: Dict[str, Any] = {}

        if self.index_type in ("HNSW", "HNSW_SQ", "HNSW_PQ", "HNSW_PRQ"):
            search_params["ef"] = self.hnsw_ef
            if self.index_type == "HNSW_SQ" and self.sq_refine:
                search_params["refine_k"] = self.sq_refine_k

        elif self.index_type in ("IVF_FLAT", "IVF_SQ8", "IVF_PQ"):
            search_params["nprobe"] = self.ivf_nprobe

        return {"params": search_params} if search_params else {}

    @classmethod
    def get_config_field_names(cls) -> set:
        """Get all configuration field names from the dataclass.

        This method provides a single source of truth for configuration parameter names,
        eliminating the need to maintain duplicate hardcoded lists elsewhere.

        Returns:
            Set of field names that can be used to extract configuration from kwargs
        """
        return {f.name for f in fields(cls)}

    def to_dict(self) -> Dict[str, Any]:
        """Export configuration as dictionary (for logging/debugging)"""
        return {
            "index_type": self.index_type,
            "metric_type": self.metric_type,
            "hnsw_m": self.hnsw_m,
            "hnsw_ef_construction": self.hnsw_ef_construction,
            "hnsw_ef": self.hnsw_ef,
            "sq_type": self.sq_type if self.index_type == "HNSW_SQ" else None,
            "sq_refine": self.sq_refine if self.index_type == "HNSW_SQ" else None,
            "sq_refine_type": (
                self.sq_refine_type
                if self.index_type == "HNSW_SQ" and self.sq_refine
                else None
            ),
            "sq_refine_k": (
                self.sq_refine_k
                if self.index_type == "HNSW_SQ" and self.sq_refine
                else None
            ),
            "ivf_nlist": (
                self.ivf_nlist if self.index_type.startswith("IVF") else None
            ),
            "ivf_nprobe": (
                self.ivf_nprobe if self.index_type.startswith("IVF") else None
            ),
        }


@final
@dataclass
class MilvusVectorDBStorage(BaseVectorStorage):
    def _get_milvus_connection_kwargs(self, include_db_name: bool = True) -> dict:
        """Build Milvus connection kwargs from env/config."""
        connection_kwargs = {
            "uri": os.environ.get(
                "MILVUS_URI",
                config.get(
                    "milvus",
                    "uri",
                    fallback=os.path.join(
                        self.global_config["working_dir"], "milvus_lite.db"
                    ),
                ),
            ),
            "user": os.environ.get(
                "MILVUS_USER", config.get("milvus", "user", fallback=None)
            ),
            "password": os.environ.get(
                "MILVUS_PASSWORD",
                config.get("milvus", "password", fallback=None),
            ),
            "token": os.environ.get(
                "MILVUS_TOKEN", config.get("milvus", "token", fallback=None)
            ),
        }

        db_name = os.environ.get(
            "MILVUS_DB_NAME",
            config.get("milvus", "db_name", fallback=None),
        )
        if include_db_name and db_name:
            connection_kwargs["db_name"] = db_name

        return connection_kwargs

    def _get_milvus_db_name(self) -> Optional[str]:
        """Return the configured Milvus database name, if any."""
        db_name = self._get_milvus_connection_kwargs(include_db_name=True).get(
            "db_name"
        )
        if db_name is None:
            return None

        normalized_name = str(db_name).strip()
        return normalized_name or None

    def _create_milvus_client(self) -> MilvusClient:
        """Create a Milvus client and ensure the configured database exists."""
        client = MilvusClient(
            **self._get_milvus_connection_kwargs(include_db_name=False)
        )
        db_name = self._get_milvus_db_name()

        if not db_name:
            return client

        existing_databases = set(client.list_databases())
        if db_name not in existing_databases:
            logger.warning(
                f"[{self.workspace}] Milvus database '{db_name}' not found, creating it"
            )
            try:
                client.create_database(db_name)
            except MilvusException as e:
                # Two or more workers can both see the database missing and race to
                # create it; the loser must treat "already exists" as
                # success rather than failing startup. Matching on the
                # message (not the error code, which isn't consistently
                # assigned across server versions) avoids a second
                # list_databases() call, which could itself observe stale
                # cluster metadata and re-raise despite the create having
                # actually succeeded.
                if "already exist" not in str(e).lower():
                    raise
                logger.debug(
                    f"[{self.workspace}] Milvus database '{db_name}' already exists — continuing"
                )

        use_database = getattr(client, "use_database", None) or getattr(
            client, "using_database", None
        )
        if callable(use_database):
            use_database(db_name)
            logger.debug(
                f"[{self.workspace}] Using Milvus database '{db_name}' for namespace '{self.namespace}'"
            )
            return client

        return MilvusClient(**self._get_milvus_connection_kwargs(include_db_name=True))

    def _rebuild_milvus_client(self) -> None:
        """Replace the (possibly dead) client with a freshly created one.

        Once pymilvus' internal reconnect has failed, the gRPC channel is
        closed permanently and every later RPC on the same client raises
        "Cannot invoke RPC on closed channel!" — the client cannot heal
        itself, so migration retries must rebuild it. Safe during migration:
        it runs inside get_data_init_lock(), so this instance owns
        self._client exclusively. close() is best-effort — on a dead channel
        it is a no-op release. In pymilvus 3.x the pooled handler is
        health-checked and recovered in place, which also heals other clients
        sharing the same address.
        """
        old_client, self._client = self._client, None
        if old_client is not None:
            try:
                old_client.close()
            except Exception as close_error:
                logger.warning(
                    f"[{self.workspace}] Failed to close stale Milvus client: {close_error}"
                )
        self._client = self._create_milvus_client()

    @staticmethod
    def _is_retryable_connection_error(error: BaseException) -> bool:
        """Return True when the error chain indicates a transient connection failure.

        Walks __cause__/__context__ because the migration wraps low-level
        errors in RuntimeError and pymilvus wraps grpc errors in
        MilvusException. Schema, dimension and parameter errors fall through
        to False so they keep failing fast.
        """
        seen: set[int] = set()
        current: BaseException | None = error
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, grpc.RpcError):
                code_getter = getattr(current, "code", None)
                code = code_getter() if callable(code_getter) else None
                if code in (
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.StatusCode.DEADLINE_EXCEEDED,
                ):
                    return True
            elif isinstance(current, MilvusException):
                # Status.CONNECT_FAILED == 2 (client-side connect failure)
                message = str(current).lower()
                if current.code == 2 or any(
                    marker in message
                    for marker in MILVUS_RETRYABLE_CONNECTION_ERROR_MARKERS
                ):
                    return True
            elif isinstance(current, ValueError):
                # grpc raises ValueError("Cannot invoke RPC on closed channel!")
                if "closed channel" in str(current).lower():
                    return True
            current = current.__cause__ or current.__context__
        return False

    def _create_schema_for_namespace(self) -> CollectionSchema:
        """Create schema based on the current instance's namespace"""

        # Get vector dimension from embedding_func
        dimension = self.embedding_func.embedding_dim
        varchar_limits = self._get_varchar_field_limits_for_namespace()

        # Base fields (common to all collections)
        base_fields = [
            FieldSchema(
                name="id", dtype=DataType.VARCHAR, max_length=64, is_primary=True
            ),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dimension),
            FieldSchema(name="created_at", dtype=DataType.INT64),
        ]

        # Determine specific fields based on namespace
        if self.namespace.endswith("entities"):
            specific_fields = [
                FieldSchema(
                    name="entity_name",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["entity_name"],
                    nullable=True,
                ),
                FieldSchema(
                    name="content",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["content"],
                    nullable=True,
                ),
                FieldSchema(
                    name="source_id",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["source_id"],
                    nullable=True,
                ),
                FieldSchema(
                    name="file_path",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["file_path"],
                    nullable=True,
                ),
            ]
            description = "LightRAG entities vector storage"

        elif self.namespace.endswith("relationships"):
            specific_fields = [
                FieldSchema(
                    name="src_id",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["src_id"],
                    nullable=True,
                ),
                FieldSchema(
                    name="tgt_id",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["tgt_id"],
                    nullable=True,
                ),
                FieldSchema(
                    name="content",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["content"],
                    nullable=True,
                ),
                FieldSchema(
                    name="source_id",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["source_id"],
                    nullable=True,
                ),
                FieldSchema(
                    name="file_path",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["file_path"],
                    nullable=True,
                ),
            ]
            description = "LightRAG relationships vector storage"

        elif self.namespace.endswith("chunks"):
            specific_fields = [
                FieldSchema(
                    name="full_doc_id",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["full_doc_id"],
                    nullable=True,
                ),
                FieldSchema(
                    name="content",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["content"],
                    nullable=True,
                ),
                FieldSchema(
                    name="file_path",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["file_path"],
                    nullable=True,
                ),
            ]
            description = "LightRAG chunks vector storage"

        else:
            # Default generic schema (backward compatibility)
            specific_fields = [
                FieldSchema(
                    name="file_path",
                    dtype=DataType.VARCHAR,
                    max_length=varchar_limits["file_path"],
                    nullable=True,
                ),
            ]
            description = "LightRAG generic vector storage"

        # Merge all fields
        all_fields = base_fields + specific_fields

        return CollectionSchema(
            fields=all_fields,
            description=f"{description} {self._ownership_marker()}",
            enable_dynamic_field=True,  # Support dynamic fields
        )

    def _ownership_marker(self) -> str:
        """Schema-description tag naming the workspace and namespace that own a
        collection; ``drop_sibling_models`` trusts it, never the name alone."""
        return (
            f"{_OWNERSHIP_MARKER_PREFIX}workspace={self.workspace};"
            f"namespace={self.namespace}]"
        )

    def _get_varchar_field_limits_for_namespace(self) -> dict[str, int]:
        base_fields = {
            "id": 64,
            "content": MILVUS_MAX_VARCHAR_BYTES,
            "file_path": DEFAULT_MAX_FILE_PATH_LENGTH,
        }
        if self.namespace.endswith("entities"):
            return {
                **base_fields,
                "entity_name": 512,
                "source_id": MILVUS_MAX_VARCHAR_BYTES,
            }
        if self.namespace.endswith("relationships"):
            return {
                **base_fields,
                "src_id": 512,
                "tgt_id": 512,
                "source_id": MILVUS_MAX_VARCHAR_BYTES,
            }
        if self.namespace.endswith("chunks"):
            return {**base_fields, "full_doc_id": 64}
        return base_fields

    def _get_migrated_metadata_field_limits(self) -> dict[str, int]:
        if self.namespace.endswith("entities"):
            return {
                "content": MILVUS_MAX_VARCHAR_BYTES,
                "source_id": MILVUS_MAX_VARCHAR_BYTES,
            }
        if self.namespace.endswith("relationships"):
            return {
                "content": MILVUS_MAX_VARCHAR_BYTES,
                "source_id": MILVUS_MAX_VARCHAR_BYTES,
            }
        if self.namespace.endswith("chunks"):
            return {"content": MILVUS_MAX_VARCHAR_BYTES}
        return {}

    @staticmethod
    def _field_max_length(field: dict) -> int | None:
        max_length = field.get("params", {}).get("max_length")
        if max_length is None:
            return None
        try:
            return int(max_length)
        except (TypeError, ValueError):
            return None

    def _truncate_varchar_value(
        self,
        field_name: str,
        value: Any,
        record_id: str | None = None,
        allow_identity_truncation: bool = False,
    ) -> Any:
        limit = self._varchar_field_limits.get(field_name)
        if limit is None or not isinstance(value, str):
            return value

        encoded = value.encode("utf-8")
        if len(encoded) <= limit:
            return value

        # The primary key is never truncated: collapsing two ids into one would
        # silently overwrite a row and orphan it from get_by_id/delete.
        if field_name in MILVUS_PRIMARY_KEY_FIELDS:
            raise ValueError(
                f"[{self.workspace}] Milvus primary key '{field_name}' for record "
                f"'{record_id or '<unknown>'}' exceeds {limit} bytes "
                f"({len(encoded)} bytes); primary keys cannot be truncated"
            )

        # Other identity fields: reject on the live upsert path, but allow
        # truncate-and-warn during migration so legacy data can be carried over
        # without aborting the whole collection.
        if (
            field_name in MILVUS_IDENTITY_VARCHAR_FIELDS
            and not allow_identity_truncation
        ):
            raise ValueError(
                f"[{self.workspace}] Milvus field '{field_name}' for record "
                f"'{record_id or '<unknown>'}' exceeds {limit} bytes "
                f"({len(encoded)} bytes); identity fields cannot be truncated"
            )

        # Cut to the byte budget on a valid UTF-8 boundary first.
        truncated = encoded[:limit].decode("utf-8", errors="ignore")
        # For separator-joined id lists, back off to the last separator that
        # fits so we never persist a half id. Fall back to the raw byte cut when
        # no separator fits (e.g. a single id longer than the limit).
        if field_name in MILVUS_SEPARATOR_JOINED_FIELDS:
            boundary = truncated.rfind(GRAPH_FIELD_SEP)
            if boundary > 0:
                truncated = truncated[:boundary]
        logger.warning(
            "[%s] Milvus field '%s' for record '%s' truncated from %d to %d bytes",
            self.workspace,
            field_name,
            record_id or "<unknown>",
            len(encoded),
            len(truncated.encode("utf-8")),
        )
        return truncated

    def _sanitize_varchar_fields(
        self, row: dict[str, Any], allow_identity_truncation: bool = False
    ) -> dict[str, Any]:
        record_id = str(row.get("id", "")) or None
        return {
            field_name: self._truncate_varchar_value(
                field_name,
                value,
                record_id,
                allow_identity_truncation=allow_identity_truncation,
            )
            for field_name, value in row.items()
        }

    def _normalize_migration_row(self, row: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(row)
        metadata = normalized.pop("$meta", None)
        if isinstance(metadata, dict):
            for field_name, value in metadata.items():
                # Explicit nullable fields can hold None while the real value
                # still lives in $meta (schema-drift rows), so backfill on None
                # rather than mere key presence.
                if normalized.get(field_name) is None:
                    normalized[field_name] = value
        # Migration carries pre-existing rows: non-primary identity fields are
        # truncated-and-warned rather than rejected (see _truncate_varchar_value).
        return self._sanitize_varchar_fields(normalized, allow_identity_truncation=True)

    def _get_index_params(self):
        """Get IndexParams in a version-compatible way"""
        try:
            # Try to use client's prepare_index_params method (most common)
            if hasattr(self._client, "prepare_index_params"):
                return self._client.prepare_index_params()
        except Exception:
            pass

        try:
            # Try to import IndexParams from different possible locations
            from pymilvus.client.prepare import IndexParams  # type: ignore

            return IndexParams()
        except ImportError:
            pass

        try:
            from pymilvus.client.types import IndexParams  # type: ignore

            return IndexParams()
        except ImportError:
            pass

        try:
            from pymilvus import IndexParams  # type: ignore

            return IndexParams()
        except ImportError:
            pass

        # If all else fails, return None to use fallback method
        return None

    def _create_scalar_index_fallback(self, field_name: str, index_type: str):
        """Fallback method to create scalar index using direct API"""
        # Skip unsupported index types
        if index_type == "SORTED":
            logger.info(
                f"[{self.workspace}] Skipping SORTED index for {field_name} (not supported in this Milvus version)"
            )
            return

        try:
            self._client.create_index(
                collection_name=self.final_namespace,
                field_name=field_name,
                index_params={"index_type": index_type},
            )
            logger.debug(
                f"[{self.workspace}] Created {field_name} index using fallback method"
            )
        except Exception as e:
            logger.info(
                f"[{self.workspace}] Could not create {field_name} index using fallback method: {e}"
            )

    def _create_indexes_after_collection(self):
        """Create indexes after collection is created"""
        self._create_vector_index()

        # Create scalar indexes based on namespace
        self._create_scalar_indexes()

    def _create_vector_index(self):
        """Create the vector index from the index configuration (raises on failure)."""
        # Use compatibility helper to get IndexParams
        index_params_for_vector = self._get_index_params()

        vector_index_params = self.index_config.build_index_params(
            index_params_for_vector, field_name="vector"
        )

        # Re-raise exceptions to surface vector index creation failures
        if isinstance(vector_index_params, dict):
            self._client.create_index(
                collection_name=self.final_namespace,
                field_name=vector_index_params["field_name"],
                index_params={
                    "index_type": vector_index_params["index_type"],
                    "metric_type": vector_index_params["metric_type"],
                    "params": vector_index_params["params"],
                },
            )
        else:
            self._client.create_index(
                collection_name=self.final_namespace,
                index_params=vector_index_params,
            )

        logger.debug(
            f"[{self.workspace}] Created vector index with config: {self.index_config.to_dict()}"
        )

    def _create_scalar_indexes(self):
        """Create the namespace's scalar indexes; failures only degrade performance."""
        # Wrap scalar index creation in try-except to allow graceful degradation
        try:
            # Try to get IndexParams in a version-compatible way
            scalar_index_params = self._get_index_params()

            if scalar_index_params is not None:
                # Create scalar indexes based on namespace
                if self.namespace.endswith("entities"):
                    # Create indexes for entity fields
                    try:
                        entity_name_index = self._get_index_params()
                        entity_name_index.add_index(
                            field_name="entity_name", index_type="INVERTED"
                        )
                        self._client.create_index(
                            collection_name=self.final_namespace,
                            index_params=entity_name_index,
                        )
                    except Exception as e:
                        logger.debug(
                            f"[{self.workspace}] IndexParams method failed for entity_name: {e}"
                        )
                        self._create_scalar_index_fallback("entity_name", "INVERTED")

                elif self.namespace.endswith("relationships"):
                    # Create indexes for relationship fields
                    try:
                        src_id_index = self._get_index_params()
                        src_id_index.add_index(
                            field_name="src_id", index_type="INVERTED"
                        )
                        self._client.create_index(
                            collection_name=self.final_namespace,
                            index_params=src_id_index,
                        )
                    except Exception as e:
                        logger.debug(
                            f"[{self.workspace}] IndexParams method failed for src_id: {e}"
                        )
                        self._create_scalar_index_fallback("src_id", "INVERTED")

                    try:
                        tgt_id_index = self._get_index_params()
                        tgt_id_index.add_index(
                            field_name="tgt_id", index_type="INVERTED"
                        )
                        self._client.create_index(
                            collection_name=self.final_namespace,
                            index_params=tgt_id_index,
                        )
                    except Exception as e:
                        logger.debug(
                            f"[{self.workspace}] IndexParams method failed for tgt_id: {e}"
                        )
                        self._create_scalar_index_fallback("tgt_id", "INVERTED")

                elif self.namespace.endswith("chunks"):
                    # Create indexes for chunk fields
                    try:
                        doc_id_index = self._get_index_params()
                        doc_id_index.add_index(
                            field_name="full_doc_id", index_type="INVERTED"
                        )
                        self._client.create_index(
                            collection_name=self.final_namespace,
                            index_params=doc_id_index,
                        )
                    except Exception as e:
                        logger.debug(
                            f"[{self.workspace}] IndexParams method failed for full_doc_id: {e}"
                        )
                        self._create_scalar_index_fallback("full_doc_id", "INVERTED")

            else:
                # Fallback to direct API calls if IndexParams is not available
                logger.info(
                    f"[{self.workspace}] IndexParams not available, using fallback methods for {self.namespace}"
                )

                # Create scalar indexes using fallback
                if self.namespace.endswith("entities"):
                    self._create_scalar_index_fallback("entity_name", "INVERTED")
                elif self.namespace.endswith("relationships"):
                    self._create_scalar_index_fallback("src_id", "INVERTED")
                    self._create_scalar_index_fallback("tgt_id", "INVERTED")
                elif self.namespace.endswith("chunks"):
                    self._create_scalar_index_fallback("full_doc_id", "INVERTED")

            logger.info(
                f"[{self.workspace}] Created indexes for collection: {self.namespace}"
            )

        except Exception as e:
            # Scalar index failures are logged as warnings (not critical)
            logger.warning(
                f"[{self.workspace}] Failed to create some scalar indexes for {self.namespace}: {e}"
            )

    def _get_required_fields_for_namespace(self) -> dict:
        """Get required core field definitions for current namespace"""

        # Base fields (common to all types)
        base_fields = {
            "id": {"type": "VarChar", "is_primary": True},
            "vector": {"type": "FloatVector"},
            "created_at": {"type": "Int64"},
        }

        # Add specific fields based on namespace
        if self.namespace.endswith("entities"):
            specific_fields = {
                "entity_name": {"type": "VarChar"},
                "content": {"type": "VarChar"},
                "source_id": {"type": "VarChar"},
                "file_path": {"type": "VarChar"},
            }
        elif self.namespace.endswith("relationships"):
            specific_fields = {
                "src_id": {"type": "VarChar"},
                "tgt_id": {"type": "VarChar"},
                "content": {"type": "VarChar"},
                "source_id": {"type": "VarChar"},
                "file_path": {"type": "VarChar"},
            }
        elif self.namespace.endswith("chunks"):
            specific_fields = {
                "full_doc_id": {"type": "VarChar"},
                "content": {"type": "VarChar"},
                "file_path": {"type": "VarChar"},
            }
        else:
            specific_fields = {
                "file_path": {"type": "VarChar"},
            }

        return {**base_fields, **specific_fields}

    def _is_field_compatible(self, existing_field: dict, expected_config: dict) -> bool:
        """Check compatibility of a single field"""
        field_name = existing_field.get("name", "unknown")
        existing_type = existing_field.get("type")
        expected_type = expected_config.get("type")

        logger.debug(
            f"[{self.workspace}] Checking field '{field_name}': existing_type={existing_type} (type={type(existing_type)}), expected_type={expected_type}"
        )

        # Convert DataType enum values to string names if needed
        original_existing_type = existing_type
        if hasattr(existing_type, "name"):
            existing_type = existing_type.name
            logger.debug(
                f"[{self.workspace}] Converted enum to name: {original_existing_type} -> {existing_type}"
            )
        elif isinstance(existing_type, int):
            # Map common Milvus internal type codes to type names for backward compatibility
            type_mapping = {
                21: "VarChar",
                101: "FloatVector",
                5: "Int64",
                9: "Double",
            }
            mapped_type = type_mapping.get(existing_type, str(existing_type))
            logger.debug(
                f"[{self.workspace}] Mapped numeric type: {existing_type} -> {mapped_type}"
            )
            existing_type = mapped_type

        # Normalize type names for comparison
        type_aliases = {
            "VARCHAR": "VarChar",
            "String": "VarChar",
            "FLOAT_VECTOR": "FloatVector",
            "INT64": "Int64",
            "BigInt": "Int64",
            "DOUBLE": "Double",
            "Float": "Double",
        }

        original_existing = existing_type
        original_expected = expected_type
        existing_type = type_aliases.get(existing_type, existing_type)
        expected_type = type_aliases.get(expected_type, expected_type)

        if original_existing != existing_type or original_expected != expected_type:
            logger.debug(
                f"[{self.workspace}] Applied aliases: {original_existing} -> {existing_type}, {original_expected} -> {expected_type}"
            )

        # Basic type compatibility check
        type_compatible = existing_type == expected_type
        logger.debug(
            f"[{self.workspace}] Type compatibility for '{field_name}': {existing_type} == {expected_type} -> {type_compatible}"
        )

        if not type_compatible:
            logger.warning(
                f"[{self.workspace}] Type mismatch for field '{field_name}': expected {expected_type}, got {existing_type}"
            )
            return False

        # Primary key check - be more flexible about primary key detection
        if expected_config.get("is_primary"):
            # Check multiple possible field names for primary key status
            is_primary = (
                existing_field.get("is_primary_key", False)
                or existing_field.get("is_primary", False)
                or existing_field.get("primary_key", False)
            )
            logger.debug(
                f"[{self.workspace}] Primary key check for '{field_name}': expected=True, actual={is_primary}"
            )
            logger.debug(
                f"[{self.workspace}] Raw field data for '{field_name}': {existing_field}"
            )

            # For ID field, be more lenient - if it's the ID field, assume it should be primary
            if field_name == "id" and not is_primary:
                logger.info(
                    f"[{self.workspace}] ID field '{field_name}' not marked as primary in existing collection, but treating as compatible"
                )
                # Don't fail for ID field primary key mismatch
            elif not is_primary:
                logger.warning(
                    f"[{self.workspace}] Primary key mismatch for field '{field_name}': expected primary key, but field is not primary"
                )
                return False

        logger.debug(f"[{self.workspace}] Field '{field_name}' is compatible")
        return True

    def _check_vector_dimension(
        self, collection_info: dict, container: str | None = None
    ):
        """Check vector dimension compatibility.

        Args:
            collection_info: ``describe_collection`` output for ``container``.
            container: the collection the info describes. Defaults to
                ``final_namespace``; the legacy-migration caller passes its own
                source collection so the refusal names what it actually read.

        Raises:
            VectorSpaceMismatchError: the collection holds vectors of another
                dimension. Callers that are merely *sourcing* a migration
                (the legacy collection) must catch it -- a legacy collection in
                another embedding space is not a refusal, because the suffixed
                collection is a different container and is created fresh.
            ValueError: the dimensions could not be parsed at all, which is a
                broken schema rather than an embedding-space change and must
                never reach ``lightrag-rebuild-vdb`` as a droppable condition.
        """
        container = container or self.final_namespace
        current_dimension = self.embedding_func.embedding_dim

        # Find vector field dimension
        for field in collection_info.get("fields", []):
            if field.get("name") == "vector":
                field_type = field.get("type")

                # Extract type name from DataType enum or string
                type_name = None
                if hasattr(field_type, "name"):
                    type_name = field_type.name
                elif isinstance(field_type, str):
                    type_name = field_type
                else:
                    type_name = str(field_type)

                # Check if it's a vector type (supports multiple formats)
                if type_name in ["FloatVector", "FLOAT_VECTOR"]:
                    existing_dimension = field.get("params", {}).get("dim")

                    # Convert both to int for comparison to handle type mismatches
                    # (Milvus API may return string "1024" vs int 1024)
                    try:
                        existing_dim_int = (
                            int(existing_dimension)
                            if existing_dimension is not None
                            else None
                        )
                        current_dim_int = (
                            int(current_dimension)
                            if current_dimension is not None
                            else None
                        )
                    except (TypeError, ValueError) as e:
                        logger.error(
                            f"[{self.workspace}] Failed to parse dimensions: existing={existing_dimension} (type={type(existing_dimension)}), "
                            f"current={current_dimension} (type={type(current_dimension)}), error={e}"
                        )
                        raise ValueError(
                            f"Invalid dimension values for collection '{container}': "
                            f"existing={existing_dimension}, current={current_dimension}"
                        ) from e

                    # A dimension that is MISSING is not an embedding-space
                    # change. `None != 768` would otherwise raise the typed
                    # refusal, and `lightrag-rebuild-vdb` answers that by
                    # DROPPING the collection -- so a malformed describe_collection
                    # response, or an embedding_func that never declared a
                    # dimension, would authorise destroying live vectors. A fact
                    # nobody reported can never be evidence of a mismatch; see
                    # "Absent evidence never refuses" in
                    # docs/design/VectorSpaceProvenance.md.
                    if existing_dim_int is None or current_dim_int is None:
                        logger.error(
                            f"[{self.workspace}] Missing dimension: existing={existing_dimension}, "
                            f"current={current_dimension}"
                        )
                        raise ValueError(
                            f"Missing dimension values for collection '{container}': "
                            f"existing={existing_dimension}, current={current_dimension}"
                        )

                    if existing_dim_int != current_dim_int:
                        raise VectorSpaceMismatchError(
                            backend=type(self).__name__,
                            container=container,
                            expected_dim=current_dim_int,
                            stored_dim=existing_dim_int,
                        )

                    logger.debug(
                        f"[{self.workspace}] Vector dimension check passed: {current_dim_int}"
                    )
                    return

        # If no vector field found, this might be an old collection created with simple schema
        logger.warning(
            f"[{self.workspace}] Vector field not found in collection '{self.namespace}'. This might be an old collection created with simple schema."
        )
        logger.warning(
            f"[{self.workspace}] Consider recreating the collection for optimal performance."
        )
        return

    @staticmethod
    def _has_vector_field(collection_info: dict) -> bool:
        """Return True when the collection exposes a 'vector' field.

        Old simple-schema collections may lack a vector field entirely. Their
        rows therefore carry no vector data, and copying them into the new
        schema (whose vector field is required) would fail at insert time, so
        callers use this to skip migration for such collections.
        """
        return any(
            field.get("name") == "vector" for field in collection_info.get("fields", [])
        )

    def _check_file_path_length_restriction(self, collection_info: dict) -> bool:
        """Check if collection has file_path length restrictions that need migration

        Returns:
            bool: True if migration is needed, False otherwise
        """
        existing_fields = {
            field["name"]: field for field in collection_info.get("fields", [])
        }

        # Check if file_path field exists and has length restrictions
        if "file_path" in existing_fields:
            file_path_field = existing_fields["file_path"]
            # Get max_length from field params
            max_length = file_path_field.get("params", {}).get("max_length")

            if max_length and max_length < DEFAULT_MAX_FILE_PATH_LENGTH:
                logger.info(
                    f"[{self.workspace}] Collection {self.namespace} has file_path max_length={max_length}, "
                    f"needs migration to {DEFAULT_MAX_FILE_PATH_LENGTH}"
                )
                return True

        return False

    def _check_metadata_schema_migration_needed(self, collection_info: dict) -> bool:
        existing_fields = {
            field["name"]: field for field in collection_info.get("fields", [])
        }

        for (
            field_name,
            expected_max_length,
        ) in self._get_migrated_metadata_field_limits().items():
            existing_field = existing_fields.get(field_name)
            if existing_field is None:
                logger.info(
                    f"[{self.workspace}] Collection {self.namespace} missing explicit Milvus field '{field_name}', needs migration"
                )
                return True

            if not self._is_field_compatible(existing_field, {"type": "VarChar"}):
                logger.info(
                    f"[{self.workspace}] Collection {self.namespace} has incompatible Milvus field '{field_name}', needs migration"
                )
                return True

            max_length = self._field_max_length(existing_field)
            if max_length is not None and max_length < expected_max_length:
                logger.info(
                    f"[{self.workspace}] Collection {self.namespace} has {field_name} max_length={max_length}, "
                    f"needs migration to {expected_max_length}"
                )
                return True

        return False

    def _check_schema_compatibility(self, collection_info: dict):
        """Check schema field compatibility and detect migration needs"""
        existing_fields = {
            field["name"]: field for field in collection_info.get("fields", [])
        }

        # Check if this is an old collection created with simple schema
        has_vector_field = self._has_vector_field(collection_info)

        if not has_vector_field:
            logger.warning(
                f"[{self.workspace}] Collection {self.namespace} appears to be created with old simple schema (no vector field)"
            )
            logger.warning(
                f"[{self.workspace}] This collection will work but may have suboptimal performance"
            )
            logger.warning(
                f"[{self.workspace}] Consider recreating the collection for optimal performance"
            )
            return

        if self._check_file_path_length_restriction(
            collection_info
        ) or self._check_metadata_schema_migration_needed(collection_info):
            logger.info(
                f"[{self.workspace}] Starting automatic migration for collection {self.namespace}"
            )
            self._migrate_collection_schema()
            return

        # For collections with vector field, check basic compatibility
        # Only check for critical incompatibilities, not missing optional fields
        critical_fields = {"id": {"type": "VarChar", "is_primary": True}}

        incompatible_fields = []

        for field_name, expected_config in critical_fields.items():
            if field_name in existing_fields:
                existing_field = existing_fields[field_name]
                if not self._is_field_compatible(existing_field, expected_config):
                    incompatible_fields.append(
                        f"{field_name}: expected {expected_config['type']}, "
                        f"got {existing_field.get('type')}"
                    )

        if incompatible_fields:
            raise ValueError(
                f"Critical schema incompatibility in collection '{self.final_namespace}': {incompatible_fields}"
            )

        # Get all expected fields for informational purposes
        expected_fields = self._get_required_fields_for_namespace()
        missing_fields = [
            field for field in expected_fields if field not in existing_fields
        ]

        if missing_fields:
            logger.info(
                f"[{self.workspace}] Collection {self.namespace} missing optional fields: {missing_fields}"
            )
            logger.info(
                "These fields would be available in a newly created collection for better performance"
            )

        logger.debug(
            f"[{self.workspace}] Schema compatibility check passed for {self.namespace}"
        )

    def _create_collection_with_schema(
        self, collection_name: str, ignore_index_errors: bool = False
    ) -> None:
        original_final_namespace = self.final_namespace
        try:
            self.final_namespace = collection_name
            schema = self._create_schema_for_namespace()
            self._client.create_collection(
                collection_name=collection_name, schema=schema
            )
            try:
                self._create_indexes_after_collection()
            except Exception as index_error:
                if not ignore_index_errors:
                    raise
                logger.warning(
                    f"[{self.workspace}] Failed to create indexes for new collection: {index_error}"
                )
        finally:
            self.final_namespace = original_final_namespace

    def _recover_interrupted_inplace_migration(
        self, target_collection_name: str
    ) -> str:
        """Recover from a crash/disconnect inside the in-place migration commit window.

        An in-place migration vacates the source collection (rename to _old,
        or the drop-source fallback) in Step 3 *before* promoting the temp
        collection to the target name in Step 4. A failure between those steps
        leaves the target name free but the migrated rows stranded in the temp
        collection (and the pre-migration rows, if any, in _old). Both are
        recoverable state, never scratch: dropping the temp collection here —
        as the normal Step 1 reset and the failed-attempt cleanup would —
        could destroy the only surviving copy.

        Only call this for the in-place case (source == target); a suffix
        migration never vacates its source. It is a no-op unless the target
        name is actually missing.

        Returns:
            "promoted" - temp was renamed to the target; the migration is
                         complete and the caller should stop.
            "restored" - the _old backup was renamed back to the target; the
                         source is restored and a fresh migration can re-run.
            "none"     - no interrupted commit detected; proceed normally.
        """
        if self._client.has_collection(target_collection_name):
            return "none"

        temp_collection_name = f"{target_collection_name}_temp"
        old_backup_name = f"{target_collection_name}_old"

        if self._client.has_collection(temp_collection_name):
            logger.warning(
                f"[{self.workspace}] Resuming interrupted migration: promoting "
                f"{temp_collection_name} -> {target_collection_name}"
            )
            self._client.rename_collection(temp_collection_name, target_collection_name)
            # The migrated data is now safe under the target name; the _old
            # backup (if any) is no longer the active copy, so release it.
            if self._client.has_collection(old_backup_name):
                try:
                    self._client.release_collection(old_backup_name)
                except Exception as release_error:
                    logger.warning(
                        f"[{self.workspace}] Failed to release backup collection "
                        f"{old_backup_name}: {release_error}"
                    )
            return "promoted"

        if self._client.has_collection(old_backup_name):
            logger.warning(
                f"[{self.workspace}] Resuming interrupted migration: restoring "
                f"{old_backup_name} -> {target_collection_name} (no migrated copy survived)"
            )
            self._client.rename_collection(old_backup_name, target_collection_name)
            return "restored"

        return "none"

    def _migrate_collection_schema(
        self,
        source_collection_name: str | None = None,
        target_collection_name: str | None = None,
    ):
        """Run the iterator-based migration, retrying transient connection failures.

        Each attempt is idempotent: it starts by dropping the leftover _temp
        collection and the source collection is never touched until the final
        rename, so a failed attempt can always be re-run from scratch. A
        connection-class failure leaves the current MilvusClient permanently
        dead (see _rebuild_milvus_client), so every retry rebuilds the client
        before re-running the attempt.
        """
        attempt = 0
        backoff = self._migration_retry_backoff
        needs_client_rebuild = False

        while True:
            try:
                if needs_client_rebuild:
                    self._rebuild_milvus_client()
                    needs_client_rebuild = False
                return self._migrate_collection_schema_attempt(
                    source_collection_name=source_collection_name,
                    target_collection_name=target_collection_name,
                )
            except Exception as e:
                if not self._is_retryable_connection_error(e):
                    raise
                attempt += 1
                if attempt > self._migration_max_retries:
                    logger.error(
                        f"[{self.workspace}] Migration of {self.namespace} failed after "
                        f"{attempt} attempt(s) due to connection errors"
                    )
                    raise
                needs_client_rebuild = True
                logger.warning(
                    f"[{self.workspace}] Migration attempt "
                    f"{attempt}/{self._migration_max_retries + 1} for {self.namespace} "
                    f"failed with a connection error: {e}. "
                    f"Rebuilding Milvus client and retrying in {backoff:.0f}s"
                )
                time.sleep(backoff)
                backoff = min(
                    backoff * MILVUS_MIGRATION_RETRY_BACKOFF_MULTIPLIER,
                    self._migration_retry_max_backoff,
                )

    def _migrate_collection_schema_attempt(
        self,
        source_collection_name: str | None = None,
        target_collection_name: str | None = None,
    ):
        source_collection_name = source_collection_name or self.final_namespace
        target_collection_name = target_collection_name or self.final_namespace
        temp_collection_name = f"{target_collection_name}_temp"
        original_final_namespace = self.final_namespace
        is_inplace = source_collection_name == target_collection_name
        iterator = None
        # Once an in-place migration has vacated its source (Step 3), the temp
        # collection holds the only migrated copy and must not be dropped by
        # the failure cleanup below — a later attempt or startup recovers it.
        commit_phase = False
        # True once we explicitly loaded a suffix migration's legacy source, so
        # the failure cleanup can release it again (in-place sources are the
        # active collection and are left as-is).
        source_loaded = False

        try:
            logger.info(
                f"[{self.workspace}] Starting iterator-based schema migration for {self.namespace}: "
                f"{source_collection_name} -> {target_collection_name}"
            )

            # A previous attempt may have failed inside the in-place commit
            # window (after the source was vacated). Finish that commit instead
            # of restarting the copy, which would drop the recovery copy.
            if is_inplace:
                recovery = self._recover_interrupted_inplace_migration(
                    target_collection_name
                )
                if recovery == "promoted":
                    self.final_namespace = target_collection_name
                    return
                # "restored": the source is back, fall through to a clean copy.
                # "none": nothing to recover, proceed normally.

            logger.info(
                f"[{self.workspace}] Step 1: Creating temporary collection: {temp_collection_name}"
            )
            if self._client.has_collection(temp_collection_name):
                self._client.drop_collection(temp_collection_name)
            self._create_collection_with_schema(
                temp_collection_name, ignore_index_errors=True
            )

            # The temp collection is deliberately NOT loaded here: insert does
            # not require a loaded collection, and loading it would keep every
            # migrated row's growing segments in query-node memory for the
            # whole bulk copy (nearly doubling the collection's footprint on
            # the server). The final collection is loaded after the rename via
            # _ensure_collection_loaded.

            logger.info(
                f"[{self.workspace}] Step 2: Copying data using query_iterator from: {source_collection_name}"
            )

            # query_iterator issues a server-side query, which requires the
            # source collection to be loaded. An in-place source is the active
            # collection and is already loaded, but a legacy/suffix source is
            # typically NOT loaded (it is an old backup), so the iterator setup
            # fails with "collection not loaded" (code 101). Load it explicitly
            # (idempotent); on a successful migration the source becomes the
            # backup and is released again from memory at the end.
            self._client.load_collection(source_collection_name)
            # Only track suffix loads: an in-place source is the active
            # collection and must not be released on failure.
            source_loaded = not is_inplace

            try:
                iterator = self._client.query_iterator(
                    collection_name=source_collection_name,
                    batch_size=self._migration_iterator_batch_size,
                    output_fields=["*"],
                )
                logger.debug(f"[{self.workspace}] Query iterator created successfully")
            except Exception as iterator_error:
                logger.error(
                    f"[{self.workspace}] Failed to create query iterator: {iterator_error}"
                )
                raise

            total_migrated = 0
            batch_number = 1
            rows_since_flush = 0

            while True:
                try:
                    batch_data = iterator.next()
                    if not batch_data:
                        # No more data available
                        break

                    sanitized_batch_data = [
                        self._normalize_migration_row(row) for row in batch_data
                    ]
                    insert_batches = self._build_upsert_batches(
                        sanitized_batch_data,
                        max_payload_bytes=self._max_upsert_payload_bytes,
                        max_records_per_batch=self._max_upsert_records_per_batch,
                    )
                    try:
                        for insert_batch_number, (
                            records_batch,
                            estimated_bytes,
                        ) in enumerate(insert_batches, 1):
                            logger.debug(
                                f"[{self.workspace}] Milvus migration insert batch "
                                f"{batch_number}.{insert_batch_number}/{len(insert_batches)}: "
                                f"records={len(records_batch)}, estimated_payload_bytes={estimated_bytes}"
                            )
                            self._client.insert(
                                collection_name=temp_collection_name,
                                data=records_batch,
                            )
                        total_migrated += len(batch_data)
                        rows_since_flush += len(batch_data)

                        logger.info(
                            f"[{self.workspace}] Iterator batch {batch_number}: "
                            f"processed {len(batch_data)} records, total migrated: {total_migrated}"
                        )
                        batch_number += 1

                        # Seal the accumulated insert buffer to bound the
                        # data-node memory and block until the flush returns,
                        # giving the server back-pressure during a large copy.
                        if (
                            self._migration_flush_interval_rows > 0
                            and rows_since_flush >= self._migration_flush_interval_rows
                        ):
                            logger.info(
                                f"[{self.workspace}] Flushing temp collection after "
                                f"{rows_since_flush} rows (total migrated: {total_migrated})"
                            )
                            self._client.flush(temp_collection_name)
                            rows_since_flush = 0

                        # Optional throttle to let a small server breathe.
                        if self._migration_batch_sleep > 0:
                            time.sleep(self._migration_batch_sleep)

                    except Exception as batch_error:
                        logger.error(
                            f"[{self.workspace}] Failed to insert iterator batch {batch_number}: {batch_error}"
                        )
                        raise

                except Exception as next_error:
                    logger.error(
                        f"[{self.workspace}] Iterator next() failed at batch {batch_number}: {next_error}"
                    )
                    raise

            # Final flush so the last unsealed insert buffer is persisted and
            # released before the collection is promoted and loaded.
            if self._migration_flush_interval_rows > 0 and total_migrated > 0:
                logger.info(
                    f"[{self.workspace}] Final flush of temp collection ({total_migrated} rows migrated)"
                )
                self._client.flush(temp_collection_name)

            if total_migrated > 0:
                logger.info(
                    f"[{self.workspace}] Successfully migrated {total_migrated} records using iterator"
                )
            else:
                logger.info(
                    f"[{self.workspace}] No data found in original collection, migration completed"
                )

            backup_collection_name: str | None = None
            if is_inplace:
                logger.info(
                    f"[{self.workspace}] Step 3: Rename origin collection to {source_collection_name}_old"
                )
                # Entering the commit window: from here the source is vacated,
                # so the temp collection becomes the recovery copy and must
                # survive a failure rather than being cleaned up as scratch.
                commit_phase = True
                old_backup_name = f"{source_collection_name}_old"
                try:
                    # Drop a stale backup from a previous migration first:
                    # rename_collection cannot overwrite an existing name, and
                    # a failed rename here falls back to dropping the source
                    # collection outright (losing the backup entirely).
                    if self._client.has_collection(old_backup_name):
                        logger.info(
                            f"[{self.workspace}] Dropping stale backup collection {old_backup_name}"
                        )
                        self._client.drop_collection(old_backup_name)
                    self._client.rename_collection(
                        source_collection_name, old_backup_name
                    )
                    backup_collection_name = old_backup_name
                except Exception as rename_error:
                    try:
                        logger.warning(
                            f"[{self.workspace}] Try to drop origin collection instead"
                        )
                        self._client.drop_collection(source_collection_name)
                    except Exception as e:
                        logger.error(
                            f"[{self.workspace}] Rename operation failed: {rename_error}"
                        )
                        raise e
            elif self._client.has_collection(target_collection_name):
                raise RuntimeError(
                    f"Target collection already exists: {target_collection_name}"
                )
            else:
                # Suffix migration: the legacy source collection stays in
                # place as the backup.
                backup_collection_name = source_collection_name

            logger.info(
                f"[{self.workspace}] Step 4: Renaming collection {temp_collection_name} -> {target_collection_name}"
            )
            try:
                self._client.rename_collection(
                    temp_collection_name, target_collection_name
                )
                logger.info(f"[{self.workspace}] Rename operation completed")
            except Exception as rename_error:
                if source_collection_name == target_collection_name:
                    logger.error(
                        f"[{self.workspace}] Rename operation failed: {rename_error}"
                    )
                else:
                    logger.error(
                        f"[{self.workspace}] Target rename operation failed: {rename_error}"
                    )
                raise RuntimeError(
                    f"Failed to rename collection: {rename_error}"
                ) from rename_error

            self.final_namespace = target_collection_name

            # The backup collection (legacy source or renamed _old) inherits
            # the loaded state of the pre-migration active collection, which
            # would keep a full second copy of the data in query-node memory
            # forever. Release it so the backup only occupies disk.
            if backup_collection_name is not None:
                try:
                    self._client.release_collection(backup_collection_name)
                    logger.info(
                        f"[{self.workspace}] Released backup collection {backup_collection_name} from memory"
                    )
                except Exception as release_error:
                    logger.warning(
                        f"[{self.workspace}] Failed to release backup collection "
                        f"{backup_collection_name}: {release_error}"
                    )

        except Exception as e:
            self.final_namespace = original_final_namespace
            logger.error(
                f"[{self.workspace}] Iterator-based migration failed for {self.namespace}: {e}"
            )

            if commit_phase:
                # The source has already been vacated, so the temp collection
                # is the only migrated copy: keep it as recovery state. The
                # next attempt (or startup) finishes the interrupted commit via
                # _recover_interrupted_inplace_migration.
                logger.warning(
                    f"[{self.workspace}] Migration failed after the source was vacated; "
                    f"keeping {temp_collection_name} as recovery state for the next attempt or startup"
                )
            else:
                try:
                    if self._client and self._client.has_collection(
                        temp_collection_name
                    ):
                        logger.info(
                            f"[{self.workspace}] Cleaning up failed migration temporary collection"
                        )
                        self._client.drop_collection(temp_collection_name)
                except Exception as cleanup_error:
                    logger.warning(
                        f"[{self.workspace}] Failed to cleanup temporary collection: {cleanup_error}. "
                        f"The leftover temp collection will be dropped on the next migration attempt or startup"
                    )

            # Release the suffix source we loaded above so a failed startup or
            # retry does not leave a full backup resident in query-node memory.
            # In-place sources are the active collection and are left as-is.
            if source_loaded:
                try:
                    self._client.release_collection(source_collection_name)
                    logger.info(
                        f"[{self.workspace}] Released source collection "
                        f"{source_collection_name} from memory after failed migration"
                    )
                except Exception as release_error:
                    logger.warning(
                        f"[{self.workspace}] Failed to release source collection "
                        f"{source_collection_name}: {release_error}"
                    )

            raise RuntimeError(
                f"Iterator-based migration failed for collection {self.namespace}: {e}"
            ) from e

        finally:
            if iterator:
                try:
                    iterator.close()
                    logger.debug(
                        f"[{self.workspace}] Query iterator closed successfully"
                    )
                except Exception as close_error:
                    logger.warning(
                        f"[{self.workspace}] Failed to close query iterator: {close_error}"
                    )

    def _validate_collection_compatibility(self):
        """Validate existing collection's dimension and schema compatibility"""
        try:
            collection_info = self._client.describe_collection(self.final_namespace)

            # 1. Check vector dimension
            self._check_vector_dimension(collection_info)

            # 2. Check schema compatibility
            self._check_schema_compatibility(collection_info)

            logger.info(
                f"[{self.workspace}] VectorDB Collection '{self.namespace}' compatibility validation passed"
            )

        except Exception as e:
            logger.error(
                f"[{self.workspace}] Collection compatibility validation failed for {self.namespace}: {e}"
            )
            raise

    def _validate_collection_and_load(self) -> None:
        try:
            self._client.describe_collection(self.final_namespace)
            self._validate_collection_compatibility()
        except VectorSpaceMismatchError:
            # Never reframed as a migration failure. The typed refusal is what
            # `lightrag-rebuild-vdb` matches on to drop and re-provision this
            # collection; wrapping it in a generic RuntimeError would leave the
            # operator with no automated way out, which is the defect this
            # replaces. See docs/design/VectorSpaceProvenance.md.
            raise
        except Exception as validation_error:
            logger.error(
                f"[{self.workspace}] CRITICAL ERROR: Collection '{self.namespace}' exists but validation failed!"
            )
            logger.error(
                f"[{self.workspace}] This indicates potential data migration failure or schema incompatibility."
            )
            logger.error(f"[{self.workspace}] Validation error: {validation_error}")
            logger.error(f"[{self.workspace}] MANUAL INTERVENTION REQUIRED:")
            logger.error(
                f"[{self.workspace}] 1. Check the existing collection schema and data integrity"
            )
            logger.error(f"[{self.workspace}] 2. Backup existing data if needed")
            logger.error(
                f"[{self.workspace}] 3. Manually resolve schema compatibility issues"
            )
            logger.error(
                f"[{self.workspace}] 4. Consider recreating the collection using: lightrag-rebuild-vdb "
            )
            logger.error(
                f"[{self.workspace}] Program execution stopped to prevent potential data loss."
            )
            raise RuntimeError(
                f"Collection validation failed for '{self.final_namespace}'. "
                f"Data migration failure detected. Manual intervention required to prevent data loss. "
                f"Original error: {validation_error}"
            )

        try:
            self._ensure_collection_loaded()
        except Exception as load_error:
            if not self._is_missing_vector_index_error(load_error):
                raise

            try:
                self._repair_missing_vector_index()
                self._ensure_collection_loaded()
                logger.info(
                    f"[{self.workspace}] Repaired missing vector index for existing collection '{self.namespace}'"
                )
            except Exception as repair_error:
                raise RuntimeError(
                    f"Index repair failed for collection '{self.final_namespace}'. "
                    f"Original error: {repair_error}"
                ) from repair_error

    @staticmethod
    def _is_missing_vector_index_error(error: Exception) -> bool:
        """Return True when the error indicates the collection lacks a vector index."""
        error_message = str(error).lower()
        return (
            "no vector index" in error_message
            or "please create index firstly" in error_message
        )

    def _repair_missing_vector_index(self):
        """Create indexes for an existing collection that is missing its vector index."""
        logger.warning(
            f"[{self.workspace}] Collection '{self.namespace}' is missing a vector index, attempting repair"
        )
        self._create_indexes_after_collection()

    def _ensure_cosine_vector_index(self) -> None:
        """Re-index the collection's vector field with COSINE if built otherwise.

        Collections created while ``MILVUS_METRIC_TYPE`` was configurable may
        carry an L2 or IP index, which every COSINE search now refuses. The
        rebuild keeps the rows (a metric belongs to the index, not the data):
        release, drop the vector index, create it with COSINE, load. Must run
        under the data-init lock with the collection existing. A failure is
        raised; a crash after the drop leaves no vector index, which the
        missing-index repair in ``_validate_collection_and_load`` rebuilds on
        the next start. See docs/MilvusConfigurationGuide.md#distance-metric.
        """
        index_names = self._client.list_indexes(
            self.final_namespace, field_name="vector"
        )
        stale: dict[str, str] = {}
        for index_name in index_names or []:
            info = self._client.describe_index(self.final_namespace, index_name)
            metric = str((info or {}).get("metric_type") or "").upper()
            if metric and metric != VECTOR_METRIC_TYPE:
                stale[index_name] = metric
        if not stale:
            return

        logger.warning(
            f"[{self.workspace}] Collection '{self.final_namespace}' vector index uses "
            f"{sorted(set(stale.values()))}, not {VECTOR_METRIC_TYPE}; rebuilding it in "
            "place (rows are kept, the collection is unavailable until it finishes)"
        )
        try:
            self._client.release_collection(self.final_namespace)
            for index_name in stale:
                self._client.drop_index(self.final_namespace, index_name)
            self._create_vector_index()
            self._ensure_collection_loaded()
        except Exception as rebuild_error:
            raise RuntimeError(
                f"Rebuilding the vector index of '{self.final_namespace}' with "
                f"{VECTOR_METRIC_TYPE} failed; restart to retry. Original error: "
                f"{rebuild_error}"
            ) from rebuild_error
        logger.info(
            f"[{self.workspace}] Rebuilt vector index of '{self.final_namespace}' "
            f"with {VECTOR_METRIC_TYPE}"
        )

    def _ensure_collection_loaded(self):
        """Ensure the collection is loaded into memory for search operations"""
        try:
            # Check if collection exists first
            if not self._client.has_collection(self.final_namespace):
                logger.error(
                    f"[{self.workspace}] Collection {self.namespace} does not exist"
                )
                raise ValueError(f"Collection {self.final_namespace} does not exist")

            # Load the collection if it's not already loaded
            # In Milvus, collections need to be loaded before they can be searched.
            # Without a timeout pymilvus waits until the load reaches 100%, so a
            # load stuck server-side blocks forever; MILVUS_LOAD_TIMEOUT bounds it.
            load_kwargs = (
                {} if self._load_timeout is None else {"timeout": self._load_timeout}
            )
            load_started = time.monotonic()
            try:
                self._client.load_collection(self.final_namespace, **load_kwargs)
            except Exception as load_error:
                # Typed (a RuntimeError) so _create_collection_if_not_exist
                # re-raises it as-is instead of routing it to the force-create
                # fallback, whose generic refusal would hide the cause.
                # Name the knob only when the limit is what ended the wait,
                # judged by the clock rather than by pymilvus' error text.
                timeout_hint = ""
                if (
                    self._load_timeout is not None
                    and time.monotonic() - load_started >= self._load_timeout
                ):
                    timeout_hint = (
                        f" (gave up after MILVUS_LOAD_TIMEOUT={self._load_timeout:g}s;"
                        " raise it if this collection needs longer to load,"
                        " 0 disables the limit)"
                    )
                raise MilvusCollectionLoadError(
                    f"Failed to load Milvus collection '{self.final_namespace}': "
                    f"{load_error}{timeout_hint}"
                ) from load_error

        except Exception as e:
            logger.error(
                f"[{self.workspace}] Failed to load collection {self.namespace}: {e}"
            )
            raise

    def _create_collection_if_not_exist(self):
        """Create collection if not exists and check existing collection compatibility"""

        try:
            collection_exists = self._client.has_collection(self.final_namespace)
            logger.info(
                f"[{self.workspace}] VectorDB collection '{self.namespace}' exists check: {collection_exists}"
            )

            if collection_exists:
                self._validate_collection_and_load()
                return

            legacy_collection_exists = (
                self.legacy_namespace != self.final_namespace
                and self._client.has_collection(self.legacy_namespace)
            )

            # Interrupted in-place commit recovery — MUST run before the legacy
            # migration below. An in-place migration vacates its source (Step 3)
            # before promoting the temp collection to the target name (Step 4);
            # a crash in that window leaves the target name free with the
            # completed copy stranded in {final}_temp and the pre-migration data
            # in {final}_old. If a legacy migration ran first it would migrate
            # the stale legacy collection over the target and drop {final}_temp
            # as scratch (Step 1), silently losing every write made to the
            # suffixed collection since the legacy split.
            #
            # {final}_old is the reliable marker that an in-place copy COMPLETED
            # (it only ever exists once Step 3 renamed the source): when it is
            # present, recover unconditionally. A lone {final}_temp next to a
            # live legacy source is instead an aborted *partial* suffix copy and
            # must be treated as scratch by the legacy migration — so only
            # recover a lone temp when there is no legacy source to fall back to.
            temp_collection_name = f"{self.final_namespace}_temp"
            old_backup_name = f"{self.final_namespace}_old"
            has_old_backup = self._client.has_collection(old_backup_name)
            has_temp = self._client.has_collection(temp_collection_name)
            if has_old_backup or (has_temp and not legacy_collection_exists):
                recovery = self._recover_interrupted_inplace_migration(
                    self.final_namespace
                )
                if recovery in ("promoted", "restored"):
                    self._ensure_collection_loaded()
                    return

            if legacy_collection_exists:
                legacy_collection_info = self._client.describe_collection(
                    self.legacy_namespace
                )
                if not self._has_vector_field(legacy_collection_info):
                    # Old simple-schema collection with no vector field: its rows
                    # carry no vectors, so migrating them into the required-vector
                    # schema would fail at insert and block startup. Skip the
                    # migration and create a fresh suffixed collection instead.
                    logger.warning(
                        f"[{self.workspace}] Legacy collection '{self.legacy_namespace}' "
                        f"has no vector field (old simple schema); cannot migrate its rows "
                        f"into '{self.final_namespace}'. Creating a new collection instead."
                    )
                else:
                    try:
                        self._check_vector_dimension(
                            legacy_collection_info, container=self.legacy_namespace
                        )
                    # VectorSpaceMismatchError is caught here, not propagated:
                    # the suffixed collection does not exist yet, so nothing is
                    # being served out of the wrong embedding space. The legacy
                    # collection is only a migration SOURCE, and an incompatible
                    # source simply is not migrated.
                    except (ValueError, VectorSpaceMismatchError) as legacy_error:
                        logger.warning(
                            f"[{self.workspace}] Legacy collection '{self.legacy_namespace}' "
                            f"is not compatible with '{self.final_namespace}': {legacy_error}. "
                            f"Creating a new collection without migrating legacy vectors."
                        )
                    else:
                        self._migrate_collection_schema(
                            source_collection_name=self.legacy_namespace,
                            target_collection_name=self.final_namespace,
                        )
                        self._ensure_collection_loaded()
                        return

            # Collection doesn't exist, create new collection
            logger.info(f"[{self.workspace}] Creating new collection: {self.namespace}")
            self._create_collection_with_schema(self.final_namespace)
            self._ensure_collection_loaded()

            logger.info(
                f"[{self.workspace}] Successfully created Milvus collection: {self.namespace}"
            )

        except RuntimeError:
            # Re-raise RuntimeError (validation failures) without modification
            # These are critical errors that should stop execution
            raise

        except Exception as e:
            # A transient connection failure must never trigger the
            # force-create fallback below: dropping and recreating the
            # collection on a flaky connection would destroy healthy data
            # (or create an empty suffixed collection that permanently
            # shadows an unmigrated legacy collection). Let it propagate so
            # initialize() fails and can be retried.
            if self._is_retryable_connection_error(e):
                logger.error(
                    f"[{self.workspace}] Connection error in _create_collection_if_not_exist "
                    f"for {self.namespace}: {e}"
                )
                raise

            logger.error(
                f"[{self.workspace}] Error in _create_collection_if_not_exist for {self.namespace}: {e}"
            )

            # If there's any error (other than validation failure), create the
            # collection only if it is missing and would hide nothing.
            # Never drop an existing collection here: an unclassified error
            # (a load the cluster refuses, a transient "server is busy") says
            # nothing about corruption, and dropping would destroy its
            # vectors. Nor create one that would hide data: an empty target
            # permanently shadows an unmigrated legacy collection or an
            # interrupted migration's _old/_temp. Only create when none of
            # them exists; if existence cannot be established, fail closed.
            if self._client.has_collection(self.final_namespace):
                raise RuntimeError(
                    f"Collection '{self.final_namespace}' exists but could not be "
                    f"initialized; refusing to drop and recreate it. Original error: {e}"
                ) from e
            shadowed = [
                name
                for name in (
                    self.legacy_namespace
                    if self.legacy_namespace != self.final_namespace
                    else None,
                    f"{self.final_namespace}_old",
                    f"{self.final_namespace}_temp",
                )
                if name and self._client.has_collection(name)
            ]
            if shadowed:
                raise RuntimeError(
                    f"Collection '{self.final_namespace}' could not be initialized; "
                    f"refusing to create it over existing data in {shadowed}. "
                    f"Original error: {e}"
                ) from e

            logger.info(
                f"[{self.workspace}] Attempting to force create collection {self.namespace}..."
            )
            try:
                # Create fresh collection
                self._create_collection_with_schema(self.final_namespace)

                # Load the newly created collection
                self._ensure_collection_loaded()

                logger.info(
                    f"[{self.workspace}] Successfully force-created collection {self.namespace}"
                )

            except Exception as create_error:
                logger.error(
                    f"[{self.workspace}] Failed to force-create collection {self.namespace}: {create_error}"
                )
                raise

    def __post_init__(self):
        validate_workspace(self.workspace)
        self._validate_embedding_func()

        # Extract MilvusIndexConfig parameters from vector_db_storage_cls_kwargs
        #
        # IMPORTANT: This approach allows Milvus index configuration via vector_db_storage_cls_kwargs,
        # which is the RECOMMENDED method for framework integration (e.g., RAGAnything).
        #
        # All 11 index configuration parameters can be passed through vector_db_storage_cls_kwargs:
        #   - index_type, metric_type (deprecated and ignored: always COSINE)
        #   - hnsw_m, hnsw_ef_construction, hnsw_ef
        #   - sq_type, sq_refine, sq_refine_type, sq_refine_k
        #   - ivf_nlist, ivf_nprobe
        #
        # Example:
        #   LightRAG(
        #       vector_storage="MilvusVectorDBStorage",
        #       vector_db_storage_cls_kwargs={
        #           "cosine_better_than_threshold": 0.2,
        #           "index_type": "HNSW",
        #           "hnsw_m": 32,
        #           "hnsw_ef_construction": 256,
        #       }
        #   )
        #
        # Use MilvusIndexConfig.get_config_field_names() to dynamically extract valid parameters.
        # This ensures we always stay in sync with the MilvusIndexConfig dataclass definition.
        kwargs = self.global_config.get("vector_db_storage_cls_kwargs", {})
        index_config_keys = MilvusIndexConfig.get_config_field_names()
        index_config_params = {
            k: v for k, v in kwargs.items() if k in index_config_keys
        }

        # Initialize index configuration (if not already set)
        # Configuration priority: init params from kwargs > environment variables > defaults
        if not hasattr(self, "index_config") or self.index_config is None:
            self.index_config = MilvusIndexConfig(**index_config_params)

        # Check for MILVUS_WORKSPACE environment variable first (higher priority)
        # This allows administrators to force a specific workspace for all Milvus storage instances
        milvus_workspace = os.environ.get("MILVUS_WORKSPACE")
        if milvus_workspace and milvus_workspace.strip():
            # Use environment variable value, overriding the passed workspace parameter
            effective_workspace = validate_workspace_override(
                "MILVUS_WORKSPACE", milvus_workspace
            )
            logger.info(
                f"Using MILVUS_WORKSPACE environment variable: '{effective_workspace}' (overriding '{self.workspace}/{self.namespace}')"
            )
        else:
            # Use the workspace parameter passed during initialization
            effective_workspace = self.workspace
            if effective_workspace:
                logger.debug(
                    f"Using passed workspace parameter: '{effective_workspace}'"
                )

        self.workspace = effective_workspace or ""
        self.model_suffix = self._generate_collection_suffix()
        if self.workspace:
            self.legacy_namespace = f"{self.workspace}_{self.namespace}"
            logger.debug(
                f"Legacy namespace with workspace prefix: '{self.legacy_namespace}'"
            )
        else:
            self.legacy_namespace = self.namespace
            logger.debug(f"Legacy namespace (no workspace): '{self.legacy_namespace}'")
        if self.model_suffix:
            self.final_namespace = f"{self.legacy_namespace}_{self.model_suffix}"
            logger.info(f"Milvus collection: {self.final_namespace}")
        else:
            self.final_namespace = self.legacy_namespace
            logger.warning(
                f"Milvus collection: {self.final_namespace} missing suffix. Please add model_name to embedding_func for proper model-based data isolation."
            )
        cosine_threshold = kwargs.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = cosine_threshold

        # Ensure created_at is in meta_fields
        if "created_at" not in self.meta_fields:
            self.meta_fields.add("created_at")
        self._varchar_field_limits = self._get_varchar_field_limits_for_namespace()

        # Initialize client as None - will be created in initialize() method
        self._client = None
        self._max_batch_size = self.global_config["embedding_batch_num"]

        # Flush-time batching limits (see module-level DEFAULT_MILVUS_* constants).
        # A non-positive value disables that splitting dimension.
        self._max_upsert_payload_bytes = int(
            os.getenv(
                "MILVUS_UPSERT_MAX_PAYLOAD_BYTES",
                str(DEFAULT_MILVUS_UPSERT_MAX_PAYLOAD_BYTES),
            )
        )
        self._max_upsert_records_per_batch = int(
            os.getenv(
                "MILVUS_UPSERT_MAX_RECORDS_PER_BATCH",
                str(DEFAULT_MILVUS_UPSERT_MAX_RECORDS_PER_BATCH),
            )
        )
        self._max_delete_records_per_batch = int(
            os.getenv(
                "MILVUS_DELETE_MAX_RECORDS_PER_BATCH",
                str(DEFAULT_MILVUS_DELETE_MAX_RECORDS_PER_BATCH),
            )
        )
        if self._max_upsert_payload_bytes <= 0:
            logger.warning(
                f"MILVUS_UPSERT_MAX_PAYLOAD_BYTES={self._max_upsert_payload_bytes} is non-positive, disable payload-size splitting"
            )
        if self._max_upsert_records_per_batch <= 0:
            logger.warning(
                f"MILVUS_UPSERT_MAX_RECORDS_PER_BATCH={self._max_upsert_records_per_batch} is non-positive, disable upsert record-count splitting"
            )
        if self._max_delete_records_per_batch <= 0:
            logger.warning(
                f"MILVUS_DELETE_MAX_RECORDS_PER_BATCH={self._max_delete_records_per_batch} is non-positive, disable delete record-count splitting"
            )

        # Collection-load wait limit in seconds. Unset or blank takes the
        # default; <= 0 (or inf) means no limit, i.e. load_collection() without
        # a timeout. A malformed value fails fast rather than silently running
        # with a limit the operator did not choose.
        raw_load_timeout = os.getenv("MILVUS_LOAD_TIMEOUT", "").strip()
        load_timeout = (
            float(raw_load_timeout)
            if raw_load_timeout
            else DEFAULT_MILVUS_LOAD_TIMEOUT_SECONDS
        )
        if math.isnan(load_timeout):
            raise ValueError("MILVUS_LOAD_TIMEOUT must be a number of seconds, got nan")
        self._load_timeout: float | None = (
            load_timeout if 0 < load_timeout < math.inf else None
        )

        # Schema-migration retry knobs (see DEFAULT_MILVUS_MIGRATION_*
        # constants). MILVUS_MIGRATION_MAX_RETRIES=0 restores fail-fast.
        self._migration_max_retries = max(
            0,
            _get_env_int(
                "MILVUS_MIGRATION_MAX_RETRIES", DEFAULT_MILVUS_MIGRATION_MAX_RETRIES
            ),
        )
        self._migration_retry_backoff = float(
            os.getenv(
                "MILVUS_MIGRATION_RETRY_BACKOFF",
                str(DEFAULT_MILVUS_MIGRATION_RETRY_BACKOFF_SECONDS),
            )
        )
        self._migration_retry_max_backoff = float(
            os.getenv(
                "MILVUS_MIGRATION_RETRY_MAX_BACKOFF",
                str(DEFAULT_MILVUS_MIGRATION_RETRY_MAX_BACKOFF_SECONDS),
            )
        )
        self._migration_iterator_batch_size = _get_env_int(
            "MILVUS_MIGRATION_ITERATOR_BATCH_SIZE",
            DEFAULT_MILVUS_MIGRATION_ITERATOR_BATCH_SIZE,
        )

        # Schema-migration memory back-pressure knobs (see the
        # DEFAULT_MILVUS_MIGRATION_FLUSH_*/_BATCH_SLEEP_* constants).
        self._migration_flush_interval_rows = max(
            0,
            _get_env_int(
                "MILVUS_MIGRATION_FLUSH_INTERVAL_ROWS",
                DEFAULT_MILVUS_MIGRATION_FLUSH_INTERVAL_ROWS,
            ),
        )
        self._migration_batch_sleep = max(
            0.0,
            float(
                os.getenv(
                    "MILVUS_MIGRATION_BATCH_SLEEP",
                    str(DEFAULT_MILVUS_MIGRATION_BATCH_SLEEP_SECONDS),
                )
            ),
        )
        self._initialized = False

        # Deferred-embedding buffers and the per-namespace flush lock.
        # The lock keys on final_namespace so two instances pointing at the
        # same Milvus collection (e.g. when MILVUS_WORKSPACE env override is
        # used) share a single writer lock. We construct it here in
        # __post_init__ — not in initialize() — so any code path that
        # touches the buffer before initialize() still has a valid lock.
        self._pending_vector_docs: dict[str, _PendingVectorDoc] = {}
        self._pending_vector_deletes: set[str] = set()
        self._flush_lock = get_namespace_lock(
            namespace=self.final_namespace, workspace=""
        )

    async def initialize(self):
        """Initialize Milvus collection"""
        async with get_data_init_lock():
            if self._initialized:
                return

            try:
                # Create MilvusClient if not already created
                if self._client is None:
                    self._client = self._create_milvus_client()
                    logger.debug(
                        f"[{self.workspace}] MilvusClient created successfully"
                    )

                # Validate Milvus version compatibility with configured index
                if self.index_config.index_type in INDEX_VERSION_REQUIREMENTS:
                    try:
                        server_version = self._client.get_server_version()
                        self.index_config.validate_milvus_version(server_version)
                    except Exception as version_error:
                        logger.error(
                            f"[{self.workspace}] Milvus version validation failed: {version_error}"
                        )
                        raise

                # Create collection and check compatibility
                self._create_collection_if_not_exist()
                # After every path above (existing, migrated, recovered, new):
                # an index left over from a configurable metric is re-indexed.
                self._ensure_cosine_vector_index()
                self._initialized = True
                logger.info(
                    f"[{self.workspace}] Milvus collection '{self.namespace}' initialized successfully"
                )
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Failed to initialize Milvus collection '{self.namespace}': {e}"
                )
                raise

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Buffer vector docs for embedding and batched flush.

        Embedding deliberately does NOT happen here: repeated upserts of the
        same id, or many small batches, collapse into a single flush-time
        embedding pass. Reads (`get_by_id`/`get_by_ids`/`get_vectors_by_ids`)
        observe pending docs via the same lock for read-your-writes.
        """
        if not data:
            return

        current_time = int(time.time())

        pending_docs: list[tuple[str, _PendingVectorDoc]] = []
        for i, (k, v) in enumerate(data.items(), start=1):
            # _sanitize_varchar_fields already byte-truncates the stored
            # `content` when it is a meta field; the pending doc keeps the full
            # untruncated text so the embedding sees the complete chunk.
            source = self._sanitize_varchar_fields(
                {
                    "id": k,
                    "created_at": current_time,
                    **{k1: v1 for k1, v1 in v.items() if k1 in self.meta_fields},
                }
            )
            pending_docs.append(
                (
                    k,
                    _PendingVectorDoc(source=source, content=v["content"]),
                )
            )
            await _cooperative_yield(i)

        # An upsert overrides any pending delete on the same id; installing
        # a fresh _PendingVectorDoc instance invalidates any vector cached
        # by a prior get_vectors_by_ids() call on a stale revision.
        async with self._flush_lock:
            for doc_id, pdoc in pending_docs:
                self._pending_vector_deletes.discard(doc_id)
                self._pending_vector_docs[doc_id] = pdoc

    async def _run_gated(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        """Submit one blocking read to the pool, waiting out a drop() first.

        Every reader-side submission goes through this, never bare
        ``run_in_milvus_executor``: ``query`` / ``_query_rows_by_ids`` /
        ``get_by_id`` hold no lock over their server legs, so without it a read
        issued while ``drop()`` has the collection removed fails the request --
        and ``get_by_id``, whose ``except Exception`` returns ``None``, would
        report a missing COLLECTION as a missing ROW, the silent failure
        ``AGENTS.md`` *Consistency without transactions* forbids.

        Gating each submission rather than each method is the point: a reader
        that passed one check at entry can then sit in an embedding round trip
        for seconds, and a drop starting in that gap would leave the check
        behind it worthless.

        The lease, not just the check, is what closes the window. Waiting on a
        flag and then submitting leaves room for a rebuild to start between the
        two; holding a lease across the submission makes ``drop()`` wait for
        this read instead. The wait it costs is bounded by the SDK round trip
        (plus the pool permit it queues for), never by a reader's embedding
        work -- see :class:`_CollectionGate`.

        Writers must NOT use this. They run under ``_flush_lock``, which
        ``drop()`` holds for the whole rebuild, so they are already excluded --
        and ``drop()`` itself, which closes this gate, would wait on itself.

        Free when no drop is running: the gate is open, so taking the lease
        costs an ``Event.wait()`` on a set event, which does not suspend.

        What stays open is readers this loop's gate does not reach -- another
        loop in this process, or another process, where a rebuild really does
        remove the collection under them. Their reads fail, and each entry
        point then reports it the way it always has: ``query`` propagates,
        ``get_by_id`` returns ``None``, ``get_by_ids`` returns ``[]``, and
        ``get_vectors_by_ids`` returns what it had buffered. Two of those
        report a missing COLLECTION as missing ROWS, which is why this gate
        exists; changing that reporting is a separate contract change, not
        something to slip in here.

        And one more, accepted rather than closed: a reader CANCELLED after
        submitting (an HTTP timeout, a shutdown) returns from
        ``run_in_milvus_executor`` at once while its call runs on, so the
        ``finally`` below hands the lease back and a rebuild can remove the
        collection under a call still executing. Harmless in the direction
        that matters -- nothing durable is touched by a read, and the call's
        result and its error both go nowhere, because the caller that would
        have received them is already gone. Holding the lease to the thread's
        actual exit would mean either releasing it from the executor future's
        completion (the ``bounded_submit`` seam this file does not cut -- see
        :class:`_CollectionGate`) or submitting reads uninterruptibly, which
        would make an HTTP timeout wait out a full Milvus round trip before
        the request could be abandoned. Both cost more than the overlap does.
        """
        gate = get_collection_gate(self.final_namespace)
        await gate.acquire_read()
        try:
            return await run_in_milvus_executor(fn, *args, **kwargs)
        finally:
            gate.release_read()

    def doc_filter_unavailable(self) -> str | None:
        return self._chunk_doc_filter_unavailable()

    async def query(
        self,
        query: str,
        top_k: int,
        query_embedding: list[float] = None,
        *,
        doc_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Similarity search against the persisted Milvus collection.

        Note: buffered-but-unflushed upserts are NOT visible to this method —
        they exist only in `_pending_vector_docs` until `index_done_callback()`
        embeds and writes them. Callers that need read-after-write visibility
        for similarity search must run an explicit flush first, and even then
        a search issued right after the flush can still miss those rows: it
        reads at the collection's default Bounded consistency (see
        ``MILVUS_POINT_READ_CONSISTENCY_LEVEL`` for why it stays there).

        ``doc_ids`` becomes a ``full_doc_id in [...]`` filter, served by the
        chunk collection's INVERTED index.
        """
        allowed = self._doc_filter_ids(doc_ids)
        if allowed is not None and not allowed:
            return []
        # Ensure collection is loaded before querying. MilvusClient is a
        # synchronous SDK (blocking gRPC calls) -- run it off the event loop
        # thread so a search doesn't stall every other concurrent task, and off
        # the SHARED default pool (see get_milvus_executor).
        await self._run_gated(self._ensure_collection_loaded)

        # Use provided embedding or compute it
        if query_embedding is not None:
            embedding = [query_embedding]  # Milvus expects a list of embeddings
        else:
            embedding = await self.embedding_func(
                [query], context="query", _priority=DEFAULT_QUERY_PRIORITY
            )  # higher priority for query

        # Include all meta_fields (created_at is now always included)
        output_fields = list(self.meta_fields)

        # Build search params from index config
        search_params_base = self.index_config.build_search_params()

        # Merge with metric type and radius threshold
        search_params = {
            "metric_type": self.index_config.metric_type,
            "params": {
                **search_params_base.get("params", {}),
                "radius": self.cosine_better_than_threshold,
            },
        }

        filter_kwargs = {}
        if allowed is not None:
            quoted = ", ".join(f'"{_escape_milvus_str(d)}"' for d in allowed)
            filter_kwargs["filter"] = f"full_doc_id in [{quoted}]"

        # Re-gated: the embedding round trip above can have taken seconds.
        results = await self._run_gated(
            self._client.search,
            collection_name=self.final_namespace,
            data=embedding,
            limit=top_k,
            output_fields=output_fields,
            search_params=search_params,
            **filter_kwargs,
        )
        return [
            {
                **dp["entity"],
                "id": dp["id"],
                "distance": dp["distance"],
                "created_at": dp.get("created_at"),
            }
            for dp in results[0]
        ]

    @staticmethod
    def _build_upsert_batches(
        records: list[dict[str, Any]],
        max_payload_bytes: int,
        max_records_per_batch: int,
    ) -> list[tuple[list[dict[str, Any]], int]]:
        """Split upsert records into batches by estimated payload size and count.

        The byte budget is the primary limiter: records accumulate until adding
        the next one would exceed ``max_payload_bytes``, then a new batch starts.
        Size is estimated by JSON-serializing each record; this overestimates the
        actual gRPC protobuf size (a JSON float string is far longer than the 4
        protobuf bytes it encodes), so the split stays conservatively below the
        server limit and never underestimates.

        A single record larger than the byte budget is emitted as its own batch
        rather than raising: JSON overestimation means such a record's real
        protobuf size is often still under Milvus' 64MB ceiling, so we let the
        server be the final arbiter instead of failing client-side. Returns a
        list of ``(batch, estimated_bytes)`` tuples (estimate used for logging).
        """
        if not records:
            return []

        payload_limit = max_payload_bytes if max_payload_bytes > 0 else float("inf")
        records_limit = (
            max_records_per_batch if max_records_per_batch > 0 else float("inf")
        )

        batches: list[tuple[list[dict[str, Any]], int]] = []
        current_batch: list[dict[str, Any]] = []
        # JSON array overhead ("[]")
        current_estimated_bytes = 2

        for record in records:
            record_size = len(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                ).encode("utf-8")
            )

            # If current batch not empty, a comma is needed before next element.
            separator_overhead = 1 if current_batch else 0
            next_batch_size = current_estimated_bytes + separator_overhead + record_size

            if current_batch and (
                len(current_batch) >= records_limit or next_batch_size > payload_limit
            ):
                batches.append((current_batch, current_estimated_bytes))
                current_batch = []
                current_estimated_bytes = 2
                next_batch_size = current_estimated_bytes + record_size

            current_batch.append(record)
            current_estimated_bytes = next_batch_size

        if current_batch:
            batches.append((current_batch, current_estimated_bytes))

        return batches

    async def index_done_callback(self) -> None:
        """Flush all buffered vector ops to Milvus before returning.

        Contract: on a successful return, every previously buffered upsert
        has been embedded and committed to the collection, and every buffered
        delete has been issued — i.e. all pending vectors are durable in
        Milvus (which persists automatically once written). On any embed-
        or server-side failure this method raises and leaves both buffers
        intact for the next callback to retry; the caller MUST NOT assume
        clean persistence in that case.
        """
        await self._flush_pending_vector_ops()

    def discard_buffered_writes(self, *, ids: Iterable[str] | None = None) -> int:
        """Synchronous drop of buffered vector upserts/deletes.

        Counterpart of ``drop_pending_index_ops`` for
        ``LightRAG._admin_write_gate`` and operation-scoped cleanup: no await,
        so cancellation cannot interrupt it. ``ids=None`` drops every buffered
        operation; ``ids`` drops only those record IDs, leaving unrelated
        concurrent writers untouched.
        """
        if ids is None:
            dropped = len(self._pending_vector_docs) + len(self._pending_vector_deletes)
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()
            return dropped
        dropped = 0
        for doc_id in set(ids):
            if self._pending_vector_docs.pop(doc_id, None) is not None:
                dropped += 1
            if doc_id in self._pending_vector_deletes:
                self._pending_vector_deletes.discard(doc_id)
                dropped += 1
        return dropped

    async def drop_pending_index_ops(self) -> None:
        """Discard buffered upserts/deletes (pipeline aborting on error)."""
        async with self._flush_lock:
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()

    async def _flush_pending_vector_ops(self) -> None:
        """Flush buffered vector upserts and deletes to Milvus.

        Embedding runs *inside* this lock (not in `upsert` or lock-free):
        it makes deferred embedding and bulk indexing atomic against
        concurrent upserts and destructive mutations. Any failure (embed
        or server write) raises and leaves both buffers intact; the next
        `index_done_callback` retries automatically.
        """
        async with self._flush_lock:
            if not self._pending_vector_docs and not self._pending_vector_deletes:
                return
            if self._client is None:
                return

            # Milvus requires the collection to be loaded before upsert/delete.
            # MilvusClient is synchronous (blocking gRPC) -- run it in the Milvus
            # pool, same reasoning as query()'s search() call.
            await run_in_milvus_executor(self._ensure_collection_loaded)

            pending_docs = self._pending_vector_docs
            pending_deletes = self._pending_vector_deletes

            docs_to_embed: list[tuple[str, _PendingVectorDoc]] = [
                (doc_id, pdoc)
                for doc_id, pdoc in pending_docs.items()
                if pdoc.vector is None
            ]

            if docs_to_embed:

                def _store(batch, vectors) -> None:
                    for (_, pdoc), embedding in zip(batch, vectors):
                        # Cache as float32 so a second flush after a server-side
                        # error doesn't re-embed, and so the upsert JSON payload
                        # stays compact (float32 serializes to a shorter string
                        # than float64, and Milvus stores FLOAT_VECTOR as float32
                        # anyway, so the cast is lossless).
                        pdoc.vector = np.array(embedding, dtype=np.float32).tolist()

                await self._embed_pending_batches(
                    docs_to_embed,
                    [pdoc.content for _, pdoc in docs_to_embed],
                    _store,
                )

            # Assemble final upsert payload. After the embed loop above every
            # pending doc has a non-None vector (count-mismatch was checked),
            # so we can iterate without re-guarding.
            committed_ids: list[str] = list(pending_docs.keys())
            # source was already byte-truncated in upsert(); no need to
            # re-sanitize here (vector is not a VarChar field).
            list_data: list[dict[str, Any]] = [
                {
                    **pending_docs[doc_id].source,
                    "vector": pending_docs[doc_id].vector,
                }
                for doc_id in committed_ids
            ]

            async def _write_and_clear_buffers() -> None:
                try:
                    if list_data:
                        # Split the upsert into batches that stay under the server-side
                        # 64MB gRPC message limit. Fail-fast: any batch failure raises
                        # immediately and the full buffer is retained for the next flush.
                        upsert_batches = self._build_upsert_batches(
                            list_data,
                            max_payload_bytes=self._max_upsert_payload_bytes,
                            max_records_per_batch=self._max_upsert_records_per_batch,
                        )
                        if len(upsert_batches) > 1:
                            logger.info(
                                f"[{self.workspace}] {self.namespace} flush: upsert split into "
                                f"{len(upsert_batches)} batches for {len(list_data)} records "
                                f"(max_payload={self._max_upsert_payload_bytes} batch={self._max_upsert_records_per_batch})"
                            )
                        for batch_index, (records_batch, estimated_bytes) in enumerate(
                            upsert_batches, 1
                        ):
                            if (
                                len(records_batch) == 1
                                and self._max_upsert_payload_bytes > 0
                                and estimated_bytes > self._max_upsert_payload_bytes
                            ):
                                logger.warning(
                                    f"[{self.workspace}] {self.namespace} flush: single record "
                                    f"id={records_batch[0].get('id')} estimated {estimated_bytes} bytes "
                                    f"exceeds {self._max_upsert_payload_bytes}"
                                )
                            logger.debug(
                                f"[{self.workspace}] Milvus upsert batch {batch_index}/{len(upsert_batches)}: "
                                f"records={len(records_batch)}, estimated_payload_bytes={estimated_bytes}"
                            )
                            await run_in_milvus_executor(
                                self._client.upsert,
                                collection_name=self.final_namespace,
                                data=records_batch,
                            )
                    if pending_deletes:
                        # Chunk deletes by record count; pks are short strings so a
                        # count cap is enough to stay under the gRPC message limit.
                        delete_ids = list(pending_deletes)
                        delete_chunk = (
                            self._max_delete_records_per_batch
                            if self._max_delete_records_per_batch > 0
                            else len(delete_ids)
                        )
                        for i in range(0, len(delete_ids), delete_chunk):
                            await run_in_milvus_executor(
                                self._client.delete,
                                collection_name=self.final_namespace,
                                pks=delete_ids[i : i + delete_chunk],
                            )
                except Exception as e:
                    logger.error(
                        f"[{self.workspace}] Error flushing vector ops "
                        f"(upserts={len(pending_docs)}, "
                        f"deletes={len(pending_deletes)}): {e}"
                    )
                    raise

                # On success, clear the buffers in-place so external references
                # (e.g. drop()) see the cleared state.
                for doc_id in committed_ids:
                    pending_docs.pop(doc_id, None)
                pending_deletes.clear()

            # run_in_milvus_executor only cancels the awaiting future, not the
            # in-flight Milvus call: a bare cancellation here would release
            # _flush_lock and return to the caller while the write (and the
            # buffer pop that must follow it) is still running in the
            # background, letting a concurrent flush interleave with it and
            # possibly land a stale write. Defer the cancellation until the
            # write -- and its buffer bookkeeping -- has actually finished,
            # same idiom as commit_in_storage_io / _finish_deferring_cancellation.
            write_future = asyncio.ensure_future(_write_and_clear_buffers())
            write_future.add_done_callback(_consume_future_exception)
            pending_cancel = await _wait_deferring_cancellation(write_future, None)
            if pending_cancel is not None:
                if not write_future.cancelled():
                    write_exc = write_future.exception()
                    if write_exc is not None:
                        logger.error(
                            f"[{self.workspace}] {self.namespace} flush write "
                            f"completed while its caller was cancelled: {write_exc}"
                        )
                raise pending_cancel
            write_future.result()

    async def delete_entity(self, entity_name: str) -> None:
        """Buffer an entity vector delete by computing its hash ID."""
        entity_id = compute_mdhash_id(entity_name, prefix="ent-")
        async with self._flush_lock:
            self._pending_vector_docs.pop(entity_id, None)
            self._pending_vector_deletes.add(entity_id)
        logger.debug(
            f"[{self.workspace}] Buffered delete for entity {entity_name} (id={entity_id})"
        )

    async def delete_entity_relation(self, entity_name: str) -> None:
        """Delete all relation vectors where entity appears as src or tgt.

        The whole method runs under ``_flush_lock`` so the server-side query
        + delete cannot interleave with an in-flight bulk upsert.
        Server-side failures are re-raised (no log-and-swallow): the caller
        decides whether to retry.

        Buffer semantics — post-prune with caller short-circuit contract:
            Matching pending upserts in ``_pending_vector_docs`` are
            pruned **only after** the server-side query + delete
            succeeds. On failure the pending buffer stays intact and
            the exception propagates so the caller (``adelete_by_entity``
            in ``utils_graph.py``) can short-circuit before
            ``_persist_graph_updates`` flushes a half-cleaned buffer.
            Cancellation arriving after the delete is submitted is
            deferred until the delete and the prune both finish, same
            idiom as ``_flush_pending_vector_ops`` -- otherwise a bare
            cancel would release ``_flush_lock`` with the buffer unpruned
            while the delete keeps running in the background, letting a
            concurrent flush reinsert a relation the server already
            deleted.

        Semantic note (deferred-buffer ↔ persisted divergence): pruning only
        consults the *current* buffered ``src_id`` / ``tgt_id`` view; we do
        not re-read the persisted row a buffered upsert is about to
        overwrite. So if a pending upsert is rewriting an already-persisted
        ``rel-X-Y`` so that its new ``src_id`` / ``tgt_id`` matches
        ``entity_name`` while the persisted row's do not (or vice versa),
        the persisted row will not be deleted by the server-side filter and
        the pending overwrite is dropped — i.e. the final state can diverge
        from the eager-flush ordering (upsert → flush → delete). Callers
        that require eager-equivalent semantics should call
        ``index_done_callback()`` before ``delete_entity_relation``. That
        flush is enough only because the victim lookup reads with
        ``MILVUS_POINT_READ_CONSISTENCY_LEVEL`` (Strong): under the
        collection's default Bounded level it could miss the rows the flush
        just wrote.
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
            if self._client is None:
                # No server state to mutate; buffer prune is the only
                # delete intent we can record.
                _prune_pending()
                return

            await run_in_milvus_executor(self._ensure_collection_loaded)

            safe_name = _escape_milvus_str(entity_name)
            expr = f'src_id == "{safe_name}" or tgt_id == "{safe_name}"'
            results = await run_in_milvus_executor(
                self._client.query,
                collection_name=self.final_namespace,
                filter=expr,
                output_fields=["id"],
                consistency_level=MILVUS_POINT_READ_CONSISTENCY_LEVEL,
            )

            if not results:
                # No server rows to delete — still safe to prune any
                # pending upserts so they can't re-create the relation.
                _prune_pending()
                logger.debug(
                    f"[{self.workspace}] No relations found for entity {entity_name}"
                )
                return

            relation_ids = [item["id"] for item in results]

            def _delete_then_prune() -> None:
                """Delete the rows and prune the buffer they made stale, in ONE
                worker operation.

                Not the delete with the prune as ``on_committed``: that hook is
                an ``ensure_future`` task of its own, which an all-tasks
                shutdown sweep can cancel directly in the window between the
                delete landing and the hook's first step -- the same shape of
                hole as an inner task, one layer down. Inside the callable the
                thread carries both to the end, so nothing can land between
                them; a delete that raises skips the prune by falling out of
                this function, which is the ordering the buffer contract wants.

                Mutating the buffer from a pool thread is safe here and only
                here: every reader and writer of ``_pending_vector_docs`` takes
                ``_flush_lock``, the caller holds it across this submission,
                and the submission is uninterruptible, so no one else can
                touch the dict while this runs.
                """
                self._client.delete(
                    collection_name=self.final_namespace, pks=relation_ids
                )
                # Server-side delete succeeded — safe to prune the pending
                # buffer so subsequent flushes don't re-upsert the deleted
                # relations.
                _prune_pending()

            await run_in_milvus_executor_uninterruptible(_delete_then_prune)
            logger.debug(
                f"[{self.workspace}] Deleted {len(relation_ids)} relations for {entity_name}"
            )

    async def delete(self, ids: list[str]) -> None:
        """Buffer vector deletes for batched flush."""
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

    @staticmethod
    def _is_response_too_large_error(error: BaseException) -> bool:
        """Return True when the error chain says a query() response overflowed.

        Walks __cause__/__context__ like _is_retryable_connection_error,
        because pymilvus wraps the grpc error in MilvusException and the
        size text can sit a level down. Connection, schema, parameter and
        quota errors fall through to False — bisecting those would only
        re-issue a failure that a smaller page cannot fix, and for a
        rate-limited call it would re-issue it several times over.
        """
        seen: set[int] = set()
        current: BaseException | None = error
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if any(
                marker in str(current).lower()
                for marker in MILVUS_QUERY_RESPONSE_TOO_LARGE_MARKERS
            ):
                return True
            current = current.__cause__ or current.__context__
        return False

    def _resolve_query_page_size(self, *, includes_vector: bool) -> int:
        """Derive how many ids a single query() page may safely carry.

        Rows carrying a vector dominate response size, so their page is
        sized from the byte budget at the embedding dimension, capped by the
        record count. Rows without a vector (``get_by_ids``) have no
        estimable size here — ``content`` and ``source_id`` are each capped
        only by MILVUS_MAX_VARCHAR_BYTES — so the record cap is used alone.
        That cap is a heuristic rather than a byte-level guarantee; a page
        that still overflows is caught and bisected by
        ``_query_rows_by_ids``.
        """
        if not includes_vector:
            return MILVUS_QUERY_MAX_RECORDS_PER_BATCH

        embedding_dim = self.embedding_func.embedding_dim
        if embedding_dim <= 0:
            return MILVUS_QUERY_MAX_RECORDS_PER_BATCH

        row_bytes = embedding_dim * 4 + MILVUS_QUERY_ROW_OVERHEAD_BYTES
        page_size = MILVUS_QUERY_MAX_RESPONSE_BYTES // row_bytes
        return max(1, min(page_size, MILVUS_QUERY_MAX_RECORDS_PER_BATCH))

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
        """
        async with self._flush_lock:
            if self._pending_vector_docs:
                return False
            if self._client is None:
                raise StorageCapabilityError(
                    f"[{self.workspace}] Milvus client is not connected, so "
                    f"{self.final_namespace} cannot be read for emptiness"
                )

        await self._run_gated(self._ensure_collection_loaded)
        # `id != ""` rather than an empty filter: every row carries a non-empty
        # varchar primary key, so this matches all of them on every pymilvus
        # version, while an empty `filter` needs a `limit` the older clients
        # reject.
        rows = await self._run_gated(
            self._client.query,
            collection_name=self.final_namespace,
            filter='id != ""',
            output_fields=["id"],
            limit=1,
            consistency_level=MILVUS_POINT_READ_CONSISTENCY_LEVEL,
        )
        return not rows

    async def get_exact_count(self) -> int:
        """Exact row count of this collection. See ``BaseVectorStorage``.

        Read with ``count(*)`` at the point-read consistency level, so a row
        flushed just before is counted. No ``except``: a failed read
        propagates.
        """
        async with self._flush_lock:
            if self._pending_vector_docs or self._pending_vector_deletes:
                raise StorageCapabilityError("pending_writes_not_flushed")
            if self._client is None:
                raise StorageCapabilityError(
                    f"[{self.workspace}] Milvus client is not connected, so "
                    f"{self.final_namespace} cannot be counted"
                )

        await self._run_gated(self._ensure_collection_loaded)
        rows = await self._run_gated(
            self._client.query,
            collection_name=self.final_namespace,
            filter='id != ""',
            output_fields=["count(*)"],
            consistency_level=MILVUS_POINT_READ_CONSISTENCY_LEVEL,
        )
        if not rows or rows[0].get("count(*)") is None:
            raise RuntimeError(
                f"[{self.workspace}] count(*) on {self.final_namespace} returned no row"
            )
        return int(rows[0]["count(*)"])

    async def _query_rows_by_ids(
        self,
        ids: list[str],
        output_fields: list[str],
        *,
        includes_vector: bool,
    ) -> list[dict[str, Any]]:
        """Fetch rows for `ids`, paging so no single query() response can
        cross the gRPC message ceiling some gateways enforce.

        A page that overflows anyway (the record cap bounds metadata rows by
        count, not by bytes) is halved and retried, and the reduced size is
        kept for the remaining pages so each of them does not have to fail
        once first. Bisection stops at a single id: at that point a smaller
        page is not available and the error is the caller's to see.

        Every other error, and an overflow that survives down to one id,
        propagates uncaught: a page failing partway through must not return
        the pages that already succeeded, since callers treat an incomplete
        result as a storage-consistency signal, not a partial one.
        """
        await self._run_gated(self._ensure_collection_loaded)

        page_size = self._resolve_query_page_size(includes_vector=includes_vector)
        rows: list[dict[str, Any]] = []
        page_num = 0
        start = 0
        while start < len(ids):
            page = ids[start : start + page_size]
            id_list = '", "'.join(_escape_milvus_str(doc_id) for doc_id in page)
            filter_expr = f'id in ["{id_list}"]'

            try:
                # Re-gated per page: a drop can start between two pages.
                page_rows = await self._run_gated(
                    self._client.query,
                    collection_name=self.final_namespace,
                    filter=filter_expr,
                    output_fields=output_fields,
                    consistency_level=MILVUS_POINT_READ_CONSISTENCY_LEVEL,
                )
            except Exception as e:
                if len(page) == 1 or not self._is_response_too_large_error(e):
                    raise
                page_size = max(1, len(page) // 2)
                logger.warning(
                    f"[{self.workspace}] Milvus query response too large for "
                    f"{len(page)} ids in {self.namespace}; retrying the page at "
                    f"size {page_size}"
                )
                continue

            rows.extend(page_rows or [])
            start += len(page)
            page_num += 1
            # Each page is a blocking gRPC round-trip, so yield between pages
            # rather than at the default 64-iteration cadence — that would
            # need >16k ids before releasing the event loop once.
            if start < len(ids):
                await _cooperative_yield(page_num, every=1)

        return rows

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get vector data by its ID, with read-your-writes against the buffer."""
        async with self._flush_lock:
            if id in self._pending_vector_deletes:
                return None
            pending = self._pending_vector_docs.get(id)
            if pending is not None:
                doc = dict(pending.source)
                doc["id"] = id
                return doc

        try:
            # Past the buffer phase the _flush_lock is released, so a drop can
            # start before this reaches the client.
            # Ensure collection is loaded before querying
            await self._run_gated(self._ensure_collection_loaded)

            # Include all meta_fields (created_at is now always included) plus id
            output_fields = list(self.meta_fields) + ["id"]

            result = await self._run_gated(
                self._client.query,
                collection_name=self.final_namespace,
                filter=f'id == "{_escape_milvus_str(id)}"',
                output_fields=output_fields,
                consistency_level=MILVUS_POINT_READ_CONSISTENCY_LEVEL,
            )

            if not result or len(result) == 0:
                return None

            return result[0]
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error retrieving vector data for ID {id}: {e}"
            )
            return None

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple vector data by their IDs (read-your-writes), preserving order."""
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

        buffered: dict[str, dict[str, Any] | None] = {}
        remaining: list[str] = []
        async with self._flush_lock:
            for doc_id in ids:
                if doc_id in self._pending_vector_deletes:
                    buffered[doc_id] = None
                    continue
                pending = self._pending_vector_docs.get(doc_id)
                if pending is not None:
                    doc = dict(pending.source)
                    doc["id"] = doc_id
                    buffered[doc_id] = doc
                    continue
                remaining.append(doc_id)

        result_map: dict[str, dict[str, Any]] = {}
        if remaining:
            try:
                # Include all meta_fields (created_at is now always included) plus id
                output_fields = list(self.meta_fields) + ["id"]

                rows = await self._query_rows_by_ids(
                    remaining, output_fields, includes_vector=False
                )

                for row in rows:
                    if not row:
                        continue
                    row_id = row.get("id")
                    if row_id is not None:
                        result_map[str(row_id)] = row
            except Exception as e:
                if strict:
                    raise
                logger.error(
                    f"[{self.workspace}] Error retrieving vector data for "
                    f"{len(remaining)} IDs (sample: {remaining[:5]}): {e}"
                )
                return []

        return [
            buffered[doc_id] if doc_id in buffered else result_map.get(str(doc_id))
            for doc_id in ids
        ]

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Get vector embeddings for given IDs, with read-your-writes.

        Pending docs with `vector is None` trigger a lazy embed inside the
        lock; the resulting vector is cached on the buffered `_PendingVectorDoc`
        so the next flush won't re-embed the same content.
        """
        if not ids:
            return {}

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

            if docs_to_embed:
                contents = [pdoc.content for _, pdoc in docs_to_embed]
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
                if len(embeddings) != len(docs_to_embed):
                    raise RuntimeError(
                        f"[{self.workspace}] Embedding count mismatch: expected "
                        f"{len(docs_to_embed)}, got {len(embeddings)}"
                    )
                for i, ((doc_id, pdoc), embedding) in enumerate(
                    zip(docs_to_embed, embeddings), start=1
                ):
                    # Cache float32 to match the flush path so the buffered
                    # vector dtype is uniform regardless of which path embedded.
                    pdoc.vector = np.array(embedding, dtype=np.float32).tolist()
                    result[doc_id] = pdoc.vector.copy()
                    await _cooperative_yield(i)

        if not remaining:
            return result

        try:
            rows = await self._query_rows_by_ids(
                remaining, ["id", "vector"], includes_vector=True
            )

            for item in rows:
                if item and "vector" in item and "id" in item:
                    vector_data = item["vector"]
                    if isinstance(vector_data, np.ndarray):
                        vector_data = vector_data.tolist()
                    # Match get_by_ids: stringify the server-returned id so
                    # callers can index the dict by the original requested id.
                    result[str(item["id"])] = vector_data
            return result
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error retrieving vectors by IDs from {self.namespace}: {e}"
            )
            return result

    async def finalize(self):
        """Flush pending vector ops, then release the Milvus gRPC channel.

        Every other server-backed storage releases its client here (Neo4j
        driver, Postgres pool, Mongo client, OpenSearch ClientManager); the
        MilvusClient owns a gRPC channel that should be closed explicitly
        too — ``close()`` is already used for that purpose by
        ``_rebuild_milvus_client``. We still fail loudly when a transient
        bulk error left writes buffered — the caller must not believe
        storage finalized cleanly.
        """
        flush_error: Exception | None = None
        try:
            await self._flush_pending_vector_ops()
        except Exception as e:
            flush_error = e

        # Release the gRPC channel after the flush so the flush can still use
        # the client. Best-effort: close() on a dead channel is a no-op (see
        # _rebuild_milvus_client). The connection is freed on every exit path,
        # matching the close-on-release pattern of the other server-backed
        # storages (Neo4j / Postgres / Mongo / OpenSearch).
        if self._client is not None:
            try:
                self._client.close()
            except Exception as close_error:
                logger.warning(
                    f"[{self.workspace}] Failed to close Milvus client: {close_error}"
                )

        # Read the residual buffer sizes under the flush lock so the
        # snapshot is consistent with any racing late-arriving mutator
        # (cancellation paths can land an upsert/delete between the flush
        # above and the post-mortem check below).
        async with self._flush_lock:
            pending_docs = len(self._pending_vector_docs)
            pending_deletes = len(self._pending_vector_deletes)

        if flush_error is not None:
            raise RuntimeError(
                f"[{self.workspace}] MilvusVectorDBStorage.finalize() flush raised; "
                f"{pending_docs} pending upserts and {pending_deletes} pending "
                f"deletes were left buffered (data lost)"
            ) from flush_error
        if pending_docs or pending_deletes:
            raise RuntimeError(
                f"[{self.workspace}] MilvusVectorDBStorage.finalize() left "
                f"{pending_docs} pending upserts and {pending_deletes} pending "
                f"deletes buffered after final flush attempt (these writes have been lost)"
            )

    async def drop(self) -> dict[str, str]:
        """Drop all data from the Milvus collection. Destructive.

        MUST only be called when ``pipeline_status`` is idle (see the
        Pipeline concurrency contract in ``docs/design/PipelineConcurrencyContract.md``); the only
        in-tree caller ``clear_documents`` enforces this.

        Caveat — only this instance's buffers are cleared. Other
        ``MilvusVectorDBStorage`` instances aliased onto the same
        ``final_namespace`` (multi-worker processes, or distinct
        workspaces collapsed by ``MILVUS_WORKSPACE``) keep their own
        buffers; a sibling whose prior flush failed and left buffers
        intact will, on its next flush, upsert those stale rows into
        the freshly recreated collection. Direct callers bypassing the
        idle precondition MUST flush every aliased instance first.

        Readers of this instance (``query`` / ``get_by_id`` / ``get_by_ids`` /
        ``get_vectors_by_ids``) are held at ``_run_gated`` for the rebuild
        instead of seeing a missing collection, including instances aliased
        onto this same collection; reads already in flight are waited out
        before the collection is removed. Writers are already excluded by
        ``_flush_lock``. Readers on another loop or in another process are
        not, and cannot be -- see that method for what the gate does not
        close.

        Cancellation: the rebuild is uninterruptible, and no cancellation --
        the caller's own, or a shutdown cancelling every task -- returns this
        method before the pool thread is done. Two things carry that, and
        neither alone is enough: it is ONE submission rather than a sequence
        of awaits (see ``_rebuild_collection``), and it is submitted
        uninterruptibly from the caller's own task (see
        ``run_in_milvus_executor_uninterruptible``), so ``_flush_lock``, the
        closed reader gate and the caller's own ``destructive_busy``
        reservation all stay held for exactly as long as the work they exclude
        is running. The cancellation is re-raised afterwards, stamped, so a
        caller rewriting it knows the drop did land. The state this rules out
        does not self-heal like the ones
        ``AGENTS.md`` *Consistency without transactions* accepts: nothing
        recreates the collection at run time, and every later call fails on a
        missing collection.

        Every other copy of this workspace's vectors goes too, BEFORE the
        active collection is rebuilt: the un-suffixed legacy collection the
        model-suffix migration kept as a backup, and the ``_old`` / ``_temp``
        collections an in-place schema migration leaves behind. Each is a
        source ``initialize()`` refills a free collection name from, so one
        left in place puts the dropped rows back -- see *Workspace clear and
        sibling model containers* in ``docs/design/VectorSpaceProvenance.md``.
        A legacy collection with no ``vector`` field is left alone: nothing
        migrates it, and it may not be LightRAG's.

        Returns:
            dict[str, str]: ``{"status": "success"|"error", "message": str}``
        """

        def _rebuild_collection() -> None:
            """Remove the collection and put an empty one back, in ONE worker
            operation.

            Not four submissions: a task cancelled between them leaves the
            namespace with no collection, and nothing recreates it at run time.
            Awaiting is not what protects this sequence -- a shutdown that
            cancels every pending task (``asyncio.run``'s ``_cancel_all_tasks``,
            an ASGI teardown) reaches the inner task DIRECTLY, and a direct
            cancellation is one ``_wait_deferring_cancellation`` re-raises
            rather than defers. Once this is submitted the pool thread carries
            it to the end no matter what the loop does, which is the only form
            the guarantee can actually take.

            The backups go FIRST. A crash after them leaves the active
            collection still populated and nothing to refill it from, which a
            re-run clears; a crash the other way round leaves a free name
            beside a backup, which the next ``initialize()`` migrates or
            restores into it.

            Recreating must NOT route through _create_collection_if_not_exist:
            it would run the recovery and migration paths this method has just
            removed the sources of, for nothing.
            """
            self._drop_backup_collections()
            if self._client.has_collection(self.final_namespace):
                self._client.drop_collection(self.final_namespace)
            self._create_collection_with_schema(self.final_namespace)
            # The drop is durable from here on, and every later call loads the
            # collection on demand: a failed load must not report the drop
            # itself as failed.
            try:
                self._ensure_collection_loaded()
            except MilvusCollectionLoadError as e:
                logger.warning(
                    f"[{self.workspace}] Collection {self.namespace} recreated empty; "
                    f"initial load deferred to the next call: {e}"
                )

        try:
            async with self._flush_lock:
                # Discard any buffered writes before the collection is gone;
                # a concurrent flush would otherwise resurrect them.
                self._pending_vector_docs.clear()
                self._pending_vector_deletes.clear()

                # Close the reader gate for the window where the collection
                # does not exist: writers are excluded by _flush_lock, readers
                # are not. Closing refuses new leases; draining waits out the
                # reads that already hold one, so none of them is left querying
                # a collection this is about to remove. That set includes reads
                # still queued for a pool permit, so the drain can span a few
                # round trips on a saturated pool -- see _CollectionGate.
                gate = get_collection_gate(self.final_namespace)
                gate.close()
                try:
                    await gate.wait_idle()
                    # Inline, in the caller's own task, and submitted
                    # uninterruptibly. No inner task: one registered separately
                    # with the loop is one a shutdown can cancel on its own,
                    # and the unwinding would then reopen the gate and release
                    # _flush_lock -- and, above us, the destructive_busy
                    # reservation -- while the thread still had the collection
                    # to remove. A writer landing in that gap writes a row the
                    # rebuild then erases, which is the one outcome
                    # ``AGENTS.md`` *Consistency without transactions* never
                    # allows. Holding the caller until the thread exits keeps
                    # every one of those exclusions true for as long as the
                    # work they protect is running.
                    await run_in_milvus_executor_uninterruptible(_rebuild_collection)
                finally:
                    # Reopen even when the rebuild failed -- and even if the
                    # drain above was what failed: a waiting reader must get
                    # the server's real error, never hang behind a gate no
                    # later call reopens.
                    gate.reopen()

            logger.info(
                f"[{self.workspace}] Process {os.getpid()} drop Milvus collection {self.namespace}"
            )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error dropping Milvus collection {self.namespace}: {e}"
            )
            return {"status": "error", "message": str(e)}

    def _drop_backup_collections(self) -> None:
        """Drop every backup copy of the ACTIVE model's collection. Blocking.

        Runs on the Milvus pool, inside ``drop()``'s single submission. Two
        kinds are left in place, each with a warning:

          - a legacy collection (or its backup) with no ``vector`` field --
            the test ``initialize()`` applies before migrating one, so what
            is dropped is exactly what could come back;
          - any backup whose description carries ANOTHER owner's marker: two
            workspaces fold onto this name, and it is not ours to drop.
        """
        marker = self._ownership_marker()
        backups = [
            (f"{self.final_namespace}{tail}", False) for tail in ("_temp", "_old")
        ]
        if self.legacy_namespace != self.final_namespace:
            backups += [
                (f"{self.legacy_namespace}{tail}", True)
                for tail in ("_temp", "_old", "")
            ]
        for name, needs_vector_field in backups:
            if not self._client.has_collection(name):
                continue
            info = self._client.describe_collection(name)
            description = info.get("description") or ""
            if _OWNERSHIP_MARKER_PREFIX in description and marker not in description:
                logger.warning(
                    f"[{self.workspace}] Left collection '{name}' in place: it "
                    f"is marked as another owner's"
                )
                continue
            if needs_vector_field and not self._has_vector_field(info):
                logger.warning(
                    f"[{self.workspace}] Left collection '{name}' in place: it "
                    f"has no vector field, so nothing migrates it"
                )
                continue
            self._client.drop_collection(name)
            logger.info(
                f"[{self.workspace}] Dropped backup collection '{name}' with "
                f"the workspace drop"
            )

    def model_container_name(self, model_name: str, embedding_dim: int) -> str | None:
        suffix = self._collection_suffix_for(model_name, embedding_dim)
        return f"{self.legacy_namespace}_{suffix}" if suffix else None

    def _sibling_candidates(self) -> dict[str, list[tuple[str, str]]]:
        """Group sibling-shaped collections by the model collection they belong to.

        Blocking. Maps ``{ws}_{ns}_{model}_{dim}d`` to its existing members as
        ``(name, description)``, ordered ``_temp``, ``_old``, then the
        collection itself -- the order they must be dropped in, so a crash
        never leaves the name free beside a backup ``initialize()`` would
        restore into it. The active model's collections are excluded.
        """
        prefix = f"{self.legacy_namespace}_"
        groups: dict[str, dict[str, str]] = {}
        for name in self._client.list_collections():
            if not name.startswith(prefix):
                continue
            matched = _SIBLING_COLLECTION_RE.search(name)
            if not matched:
                continue
            base = name[: matched.start(1)] if matched.group(1) else name
            if base == self.final_namespace:
                continue
            description = self._client.describe_collection(name).get("description")
            groups.setdefault(base, {})[matched.group(1) or ""] = description or ""
        return {
            base: [
                (f"{base}{tail}", members[tail])
                for tail in ("_temp", "_old", "")
                if tail in members
            ]
            for base, members in groups.items()
        }

    def _sibling_ownership(self, members: list[tuple[str, str]]) -> str:
        """``"ours"``, ``"foreign"``, ``"conflict"`` or ``"unmarked"`` for one
        model's collections.

        Judged per family, not per collection: an ``_old`` backup keeps the
        description of the collection it was renamed from, which may predate
        the marker its rebuilt successor carries. So an UNMARKED member takes
        the family's verdict -- but a member marked as another owner's never
        does. When two workspaces fold onto one collection name, a schema
        migration by one leaves an ``_old`` carrying the other's marker beside
        its own live collection; a family holding both markers is a
        ``"conflict"``, and nothing in it is ours to drop.
        """
        marker = self._ownership_marker()
        descriptions = [description for _, description in members]
        ours = any(marker in d for d in descriptions)
        foreign = any(
            _OWNERSHIP_MARKER_PREFIX in d and marker not in d for d in descriptions
        )
        if ours and foreign:
            return "conflict"
        if foreign:
            return "foreign"
        return "ours" if ours else "unmarked"

    async def unvouched_sibling_containers(self) -> list[str]:
        def _list() -> list[str]:
            return sorted(
                base
                for base, members in self._sibling_candidates().items()
                if self._sibling_ownership(members) == "unmarked"
            )

        return await run_in_milvus_executor(_list)

    async def drop_sibling_models(
        self, vouched: Collection[str] = ()
    ) -> dict[str, str]:
        """Drop every other model's collections owned by this workspace+namespace.

        Collection names carry the workspace as a plain prefix, so one
        workspace's prefix also matches another's (``a`` + ``chunks`` vs.
        ``a_chunks_m`` + ``entities``). A collection is therefore dropped only
        on evidence:

          - its schema description carries this instance's ownership marker,
            which ``_create_schema_for_namespace`` writes at creation; or
          - it carries no marker at all and the caller ``vouched`` for it by
            the name ``model_container_name`` / ``unvouched_sibling_containers``
            gives.

        A collection marked as another owner's is skipped. One with no marker
        and no voucher is left in place and makes the result an ERROR naming
        it: it may hold this workspace's vectors, and it may be another
        workspace's. So does a family whose members carry BOTH this instance's
        marker and another owner's: a voucher never overrides a marker. A
        sibling's unmarked ``_temp`` / ``_old`` backups share its verdict and
        are dropped before it, and nothing is recreated -- no running instance
        serves a sibling. Same preconditions as ``drop()``.
        """
        vouched = frozenset(vouched)

        def _drop_siblings() -> tuple[list[str], list[str], list[str]]:
            dropped: list[str] = []
            unmarked: list[str] = []
            conflicting: list[str] = []
            for base, members in self._sibling_candidates().items():
                ownership = self._sibling_ownership(members)
                if ownership == "unmarked" and base in vouched:
                    ownership = "ours"
                if ownership == "ours":
                    for name, _ in members:
                        self._client.drop_collection(name)
                        dropped.append(name)
                elif ownership == "unmarked":
                    unmarked.append(base)
                elif ownership == "conflict":
                    conflicting.append(base)
                # "foreign": another workspace or namespace owns it.
            return dropped, unmarked, conflicting

        try:
            (
                dropped,
                unmarked,
                conflicting,
            ) = await run_in_milvus_executor_uninterruptible(_drop_siblings)
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error dropping sibling model collections "
                f"for Milvus namespace {self.namespace}: {e}"
            )
            return {"status": "error", "message": str(e)}
        if dropped:
            logger.info(
                f"[{self.workspace}] Dropped sibling Milvus model collections: {dropped}"
            )
        problems = []
        if unmarked:
            problems.append(
                f"collections without an ownership marker were left in place "
                f"and may hold this workspace's vectors: {sorted(unmarked)}. "
                f"Drop them with lightrag-clear-storage, which lists them and "
                f"asks first, or by hand."
            )
        if conflicting:
            problems.append(
                f"collections marked both as this workspace's and as another "
                f"owner's were left in place: {sorted(conflicting)}. Two "
                f"workspaces share these names; inspect them and drop what is "
                f"this workspace's by hand."
            )
        if problems:
            message = " ".join(problems)
            logger.warning(f"[{self.workspace}] {message}")
            return {"status": "error", "message": message}
        return {"status": "success", "message": "sibling models dropped"}
