from __future__ import annotations

import traceback
import asyncio
import math
import contextvars
import os
import threading
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

try:
    import httpx
except Exception:  # pragma: no cover - optional dependency
    httpx = None
from contextlib import asynccontextmanager, nullcontext
from dataclasses import InitVar, asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    NoReturn,
    TypeVar,
    cast,
    final,
    Literal,
    Mapping,
    Optional,
    List,
    Dict,
    Union,
)
from lightrag.prompt import (
    PROMPTS,
    get_default_entity_extraction_prompt_profile,
    load_user_prompt_prefix_source,
    resolve_entity_extraction_prompt_profile,
    validate_entity_extraction_prompt_profile_for_mode,
)
from lightrag.constants import (
    DEFAULT_CHUNK_P_SIZE,
    DEFAULT_WORKING_DIR,
    DEFAULT_MAX_GLEANING,
    DEFAULT_MAX_EXTRACTION_RECORDS,
    DEFAULT_MAX_EXTRACTION_ENTITIES,
    DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE,
    DEFAULT_TOP_K,
    DEFAULT_CHUNK_TOP_K,
    DEFAULT_MAX_ENTITY_TOKENS,
    DEFAULT_MAX_RELATION_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    ROLLBACK_REPORT_SAMPLE_CAP,
    DEFAULT_QUERY_PRIORITY,
    DEFAULT_COSINE_THRESHOLD,
    DEFAULT_RELATED_CHUNK_NUMBER,
    DEFAULT_ENABLE_RELATION_CANDIDATE_LIMIT,
    DEFAULT_KG_CHUNK_PICK_METHOD,
    DEFAULT_MIN_RERANK_SCORE,
    DEFAULT_SUMMARY_MAX_TOKENS,
    DEFAULT_SUMMARY_CONTEXT_SIZE,
    DEFAULT_SUMMARY_LENGTH_RECOMMENDED,
    DEFAULT_MAX_ASYNC,
    DEFAULT_MAX_DOCUMENT_TEXT_BYTES,
    DEFAULT_MAX_PARALLEL_INSERT,
    DEFAULT_MAX_GRAPH_NODES,
    DEFAULT_MAX_SOURCE_IDS_PER_ENTITY,
    DEFAULT_MAX_SOURCE_IDS_PER_RELATION,
    DEFAULT_SUMMARY_LANGUAGE,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_EMBEDDING_TIMEOUT,
    DEFAULT_EMBEDDING_BATCH_NUM,
    DEFAULT_EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE,
    DEFAULT_EMBEDDING_FUNC_MAX_ASYNC,
    DEFAULT_RERANK_TIMEOUT,
    DEFAULT_SOURCE_IDS_LIMIT_METHOD,
    SOURCE_IDS_LIMIT_METHOD_FIFO,
    DEFAULT_MAX_FILE_PATHS,
    DEFAULT_MAX_PARALLEL_ANALYZE,
    DEFAULT_MAX_PARALLEL_PARSE_NATIVE,
    DEFAULT_MAX_PARALLEL_PARSE_MINERU,
    DEFAULT_MAX_PARALLEL_PARSE_DOCLING,
    DEFAULT_QUEUE_SIZE_PARSE,
    DEFAULT_QUEUE_SIZE_ANALYZE,
    DEFAULT_QUEUE_SIZE_INSERT,
    DEFAULT_PIPELINE_SCHEDULING_PAGE_SIZE,
    DEFAULT_PIPELINE_REQUIRE_STRICT_STORAGE_READS,
    DEFAULT_MAX_PENDING_DOCUMENTS,
    DEFAULT_FILE_PATH_MORE_PLACEHOLDER,
    KG_PURGE_METADATA_KEY,
    KG_PURGE_PHASE_ANCHORS_PENDING,
    KG_PURGE_PHASE_COMPLETED,
    KG_PURGE_PHASE_DERIVED_COMMITTED,
    KG_PURGE_PHASE_PREPARED,
    KG_PURGE_PHASE_REBUILD_PENDING,
    KG_PURGE_PHASE_REBUILD_DEFERRED,
    KG_PURGE_SCHEMA_VERSION,
    KG_WRITE_STATE_PRE_GRAPH,
)
from lightrag.utils import get_env_value
from lightrag.parser.routing import _chunk_env_int, validate_chunk_token_sizes

from lightrag.kg import (
    deprecated_storage_message,
    verify_storage_implementation,
)


from lightrag.kg.working_dir_lock import (
    acquire_working_dir_lock,
    release_working_dir_lock,
    uses_working_dir,
)
from lightrag.kg.anchor_lock import (
    acquire_anchor_lock_shared,
    release_anchor_lock_shared,
)
from lightrag.kg.shared_storage import (
    PipelineReservationConflict,
    acquire_reservation,
    append_pipeline_history,
    check_pipeline_status_mutation,
    get_namespace_data,
    get_default_workspace,
    set_default_workspace,
    get_namespace_lock,
    get_pipeline_ingress,
    get_storage_keyed_lock,
    release_owned_reservation,
    with_reservation_lock,
)

from lightrag.base import (
    CURSOR_END,
    CURSOR_START,
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    CursorPosition,
    DocProcessingStatus,
    DocStatus,
    DocStatusStorage,
    QueryParam,
    StorageNameSpace,
    StoragesStatus,
    DeletionResult,
    OllamaServerInfos,
    QueryResult,
)
from lightrag.namespace import NameSpace
from lightrag.query_validation import (
    validate_query_not_empty,
    validate_query_top_k,
    validate_rag_query,
)
from lightrag.chunker import chunking_by_token_size
from lightrag.operate import (
    KGRebuildReport,
    _truncate_vdb_content,
    collect_kg_merge_candidates,
    extract_entities,
    kg_query,
    merge_nodes_and_edges,
    naive_query,
    normalize_keyword_extraction_json_mode,
    normalize_kg_chunk_pick_method,
    rebuild_knowledge_from_chunks,
    validate_query_doc_ids,
)
from lightrag.utils_pipeline import (
    CUSTOM_CHUNK_PATCH_METADATA_KEY,
    KG_RECOVERY_WARNINGS_METADATA_KEY,
    build_custom_chunk_full_doc,
    compute_text_content_hash,
    custom_chunk_token_size,
    doc_status_custom_chunk_patch,
    doc_status_field,
    doc_status_kg_purge_journal,
    doc_status_kg_write_state,
    enforce_strict_storage_capabilities,
    is_replayable_flush_failure,
    is_custom_chunk_full_doc,
    make_custom_chunk_id,
    make_custom_chunk_operation_id,
    make_kg_purge_operation_id,
    normalize_document_file_path,
    require_doc_status_record,
)
from lightrag.constants import (
    CUSTOM_CHUNK_SEPARATOR,
    GRAPH_FIELD_SEP,
    RELATION_NO_EVIDENCE_SOURCE_IDS,
)
from lightrag.legacy_chunks import SharedChunkConflict, guard_legacy_purge
from lightrag.vector_space_gate import StartupEvidence, check_vector_space_at_startup
from lightrag.config_store import (
    BaselineOrigin,
    UPDATED_BY_ADMIN_WRITE,
    CORPUS_VERSION_WRITE_OWNED_BY_BATCH,
    UPDATED_BY_CUSTOM_CHUNKS,
    UPDATED_BY_DELETE,
    advance_corpus_version,
    bind_configuration_identity,
    claim_embedding_baseline,
    configured_baseline,
    create_configuration_storage,
    default_configuration_storage,
    describe_configuration_container,
    flush_configuration_storage,
    precheck_embedding_baselines,
    preflight_configuration_anchor,
    read_embedding_baselines,
    resolve_config_dir,
    resolve_configuration_storage,
    warn_about_unrecorded_baselines,
)
from lightrag.config_shards import validate_deployment_workspace
from lightrag.exceptions import (
    ADMIN_WRITE_LOCK_BUSY_PREFIX,
    ADMIN_WRITE_PIPELINE_BUSY_PREFIX,
    AdminWriteGateRefusedError,
    AdminWriteHoldExceededError,
    ChunkTokenLimitExceededError,
    IndexFlushError,
    KGPurgeOperationConflictError,
    PipelineNotInitializedError,
    RecoveryAnchorMissingError,
    flush_may_have_lost_reference,
)
from lightrag.utils import (
    Tokenizer,
    cancellation_was_deferred,
    mark_cancellation_deferred,
    TiktokenTokenizer,
    EmbeddingFunc,
    describe_token_counter,
    always_get_an_event_loop,
    compute_mdhash_id,
    priority_limit_async_func_call,
    bind_embedding_timeout,
    bind_rerank_timeout,
    strip_control_characters,
    check_storage_env_vars,
    generate_track_id,
    get_content_summary,
    get_extract_cache_fence,
    graph_attribute_value_rejection,
    convert_to_user_format,
    logger,
    make_relation_vdb_ids,
    subtract_source_ids,
    make_relation_chunk_key,
    apply_source_ids_limit,
    has_chunk_tracking_row,
    merge_source_ids,
    normalize_entity_name,
    normalize_source_ids_limit_method,
    normalize_string_list,
    run_in_chunking_executor,
    TokenLimitTruncationTally,
    LLM_TRUNCATION_METADATA_KEY,
    merge_truncation_metadata,
    reject_reasoning_only_answer,
)
from lightrag.types import DocumentGraph, KnowledgeGraph
from dotenv import load_dotenv
from lightrag.pipeline import _PipelineMixin
from lightrag.kg.factory import get_storage_class
from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.addon_params import (
    ObservableAddonParams,
    normalize_addon_params,
)
from lightrag.llm_roles import (
    ROLE_NAMES,
    ROLES,
    RoleLLMConfig,
    RoleSpec,  # noqa: F401  # re-exported via lightrag/__init__.py
    _role_cache_system_prompt_seed,
    _role_max_async_seed,
    _RoleLLMMixin,
    _RoleLLMState,
)
from lightrag.storage_migrations import _StorageMigrationMixin

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)

_SyncResultT = TypeVar("_SyncResultT")

# ---------------------------------------------------------------------------
# Admin-write gate
# ---------------------------------------------------------------------------
#
# The eight public admin graph writers (``adelete_by_entity``,
# ``adelete_by_relation``, ``aedit_entity``, ``aedit_relation``,
# ``acreate_entity``, ``acreate_relation``, ``amerge_entities``,
# ``ainsert_custom_kg``) run their body inside ``LightRAG._admin_write_gate``.
# A rename, a merge and an entity deletion take the admin lock on every backend
# (they rewrite edges whose far endpoint they do not lock). Where
# ``_admin_write_gate_required()`` holds (a ``requires_single_writer`` graph
# storage, i.e. ``NetworkXStorage``, or chunk tracking on a KV storage that
# buffers per process, i.e. ``OpenSearchKVStorage``) it takes, in this fixed
# order:
#
#     admin lock (WAITS, bounded)  ->  pipeline ``busy`` reservation (REFUSES)
#                                  ->  the per-entity / per-edge keyed locks
#                                      the utils_graph flow takes itself
#
# and holds both across the whole mutate-and-commit body, embedding round-trip
# included. See the method docstring for why each half exists.

# Keyed-lock namespace suffix and key of the workspace-wide admin lock. A
# namespace of its own rather than a sentinel key inside ``{workspace}:GraphDB``:
# entity names are arbitrary normalized strings, so any in-namespace sentinel is
# a name a caller could collide with, and a namespace nothing else acquires makes
# the lock order above trivially acyclic.
ADMIN_WRITE_LOCK_NAMESPACE_SUFFIX = "GraphAdmin"
ADMIN_WRITE_LOCK_KEY = "admin"

# Re-flushes of a chunk-tracking write a commit kept after a transient failure,
# and the first backoff (doubled per attempt: 0.5 s, 1 s, 2 s). Spent while the
# caller still holds ``busy``; see ``LightRAG._require_tracking_commit_landed``.
_TRACKING_RETAINED_FLUSH_RETRIES = 3
_TRACKING_RETAINED_FLUSH_BACKOFF_SECONDS = 0.5
# Waits before each re-run of a pipeline flush that failed transiently. Spans
# a provider's per-minute quota window, on top of the binding's own 429 retry
# inside one embedding call.
_TRANSIENT_FLUSH_RETRY_DELAYS_SECONDS = (15.0, 30.0, 60.0)

# How long an admin write waits for a peer admin write to finish before it is
# refused (HTTP 409 with ``ADMIN_WRITE_LOCK_BUSY_PREFIX``). Admin writes are
# manual operations, so queueing them is the point; the bound only keeps a
# stuck peer from parking a request forever. It is also the ONLY bound on that
# wait: the multiprocess keyed lock polls the holder table with backoff and has
# no timeout of its own, so without this a waiter polls until its connection
# dies.
#
# A RESPONSIVENESS bound, deliberately NOT derived from the hold ceiling below
# -- the two answer different questions. The ceiling asks how long the worst
# LEGITIMATE write may run; this asks how long a caller should wait before
# being told to retry. Deriving one from the other makes them equal, which is
# the wrong answer to both: a waiter would sit out the full worst case (minutes,
# on an interactive edit) instead of getting the actionable 409 this refusal
# exists to give. So when a holder does run long -- an embedding retry storm --
# the queue degrades to fast failure rather than to a longer wait, and that is
# the intended degradation, not a gap in it.
ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT: float = get_env_value(
    "LIGHTRAG_ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT", 30.0, float
)

# Floor and embedding-timeout multiplier behind the hold ceiling's default; see
# ``_default_admin_write_hold_seconds`` for the derivation.
ADMIN_WRITE_HOLD_FLOOR_SECONDS: float = 180.0
ADMIN_WRITE_HOLD_EMBEDDING_MULTIPLIER: float = 6.0


def _default_admin_write_hold_seconds(embedding_timeout: float) -> float:
    """Default hold ceiling for an embedding timeout of ``embedding_timeout``.

    The embedding round-trip runs INSIDE the hold, so a fixed ceiling and a
    configurable embedding timeout drift apart the moment an operator raises
    the latter: every embedding retry would then be killed by a ceiling that was
    sized for the old timeout. Deriving it keeps that impossible by construction
    rather than by documentation.

    Takes the timeout as an ARGUMENT rather than reading ``EMBEDDING_TIMEOUT``
    itself, because the timeout is per-instance (``default_embedding_timeout``,
    which a direct ``LightRAG(...)`` caller may pass without touching the
    environment) while a module-level constant is per-process. Reading the
    environment here made the two disagree for exactly that caller, and the
    disagreement surfaced as a startup refusal on a configuration that is
    perfectly legal.

    What one hold has to cover, and where ``6x`` comes from::

        one embedding retry storm   3 x EMBEDDING_TIMEOUT + 8s of backoff = 98s
        one whole-graph GraphML commit (~200k nodes, measured)           ~ 17s
                                                                          -----
                                                                           115s

    ``openai_embed`` retries a transient error three times with a flat 4s
    between attempts (a throughput 429 longer, but the embedding queue cancels
    any call at 2 x EMBEDDING_TIMEOUT, inside this term), and ``write_nx_graph``
    serializes the WHOLE graph on every commit however small the edit was -- so
    both terms are floors the edit's own size cannot reduce. ``6x`` keeps
    ``6T >= 3T + 25`` for any ``T >= 9``, leaving the remainder as headroom for
    the handful of edges an edit touches (a rename or merge upserts them one at
    a time). The floor keeps the default at 180s for the default embedding
    timeout, so no existing deployment's behaviour changes.

    Erring high is deliberate. A ceiling that is too high defers ingestion
    longer, and a deferred pipeline start is sticky in the ingress mailbox --
    it self-heals. A ceiling that is too low kills a legitimate write whose
    commit may ALREADY have landed (see ``_AdminHoldCeiling``), which does not.
    ``AGENTS.md`` *Consistency without transactions* decides that direction.
    """
    return max(
        ADMIN_WRITE_HOLD_FLOOR_SECONDS,
        ADMIN_WRITE_HOLD_EMBEDDING_MULTIPLIER * embedding_timeout,
    )


# The EXPLICIT hold-ceiling override, or None when the operator set none. Not
# the effective ceiling: that is per-instance (``admin_write_max_hold_seconds``,
# resolved in ``__post_init__``), because the embedding timeout it is derived
# from is per-instance too. A module-level effective ceiling is what let an
# instance run with a ceiling sized for a different instance's timeout.
ADMIN_WRITE_MAX_HOLD_SECONDS_OVERRIDE: float | None = get_env_value(
    "LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS", None, float
)

# Strong references to the release-time queue drives (see
# ``_schedule_deferred_pipeline_drive``); a task held only by the loop's weak
# set can be garbage-collected mid-run. Discarded by a done-callback.
_ADMIN_RELEASE_DRIVE_TASKS: set[asyncio.Task] = set()

# True while a SYNCHRONOUS wrapper is driving the loop through
# ``run_until_complete`` (set by :func:`_run_sync`). The release-time queue
# drive reads it and runs INLINE instead of as a background task.
#
# Why it has to exist. ``run_until_complete`` stops the loop the moment the
# coroutine it was given returns, so a task created in that coroutine's
# ``finally`` is left parked at its first await -- and it resumes only if some
# later synchronous call happens to run the same loop. Measured, that is worse
# than never scheduling it: the drive gets far enough to CONSUME the mailbox's
# auto-rescan flag and take the ``busy`` reservation, then parks forever. The
# workspace is then held busy by a LIVE pid, which dead-owner reclaim cannot
# reclaim, and the document it was going to process has lost the sticky signal
# that would have recovered it.
#
# ``run_until_complete`` copies the calling thread's context into the task it
# creates, so a value set around that call is visible inside the coroutine.
#
# A synchronous caller has no request to return promptly to (that is R2.5's
# reason for backgrounding the drive at all), so awaiting it there costs only
# the wait, and only when a pipeline start was genuinely deferred.
_SYNC_WRAPPER_DRIVES_INLINE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "lightrag_sync_wrapper_drives_inline", default=False
)


class _AdminHoldCeiling:
    """Bound the time an ``async with`` body may run; expiry is a loud error.

    ``asyncio.wait_for`` wants a coroutine, and the admin-write gate is a
    context manager around a ``yield``, so the ceiling is a context manager
    too: a timer cancels the current task when it fires, and ``__aexit__``
    turns THAT cancellation -- and only that one -- into
    ``AdminWriteHoldExceededError``. A cancellation from anywhere else
    propagates unchanged.

    **What the error may NOT say.** Expiry cancels the task, but the admin
    flows deliberately withhold a cancellation while a storage commit is in
    flight: the edit/delete/merge paths through ``_finish_deferring_cancellation``
    (``lightrag/utils_graph.py``), and every path through
    ``commit_in_storage_io``, which finishes the GraphML write and its
    publication hook before re-raising. So a ceiling that fires mid-commit lets
    that commit LAND and only then gets its cancellation back. Reporting that as
    "aborted" would report a durable write as one that did not happen -- what
    ``AGENTS.md`` *Consistency without transactions* forbids, and what a caller
    would act on by retrying into "entity already exists".

    ``__aexit__`` therefore reads ``cancellation_was_deferred(exc)``, the stamp
    the uncancellable regions put on a cancellation they withheld across work
    that committed (``_wait_deferring_cancellation`` when the future it was
    handed succeeded, ``_bounded_submit_impl`` on behalf of an operation whose
    write landed but whose commit hook then failed), and says which case
    happened. Neither message claims nothing was written: a multi-step
    flow commits more than once (``_merge_entities_impl`` commits the merged node
    before the region that removes the sources), so even a cancellation caught at
    a clean await can follow a durable commit. Both messages send the caller to
    re-read the object before retrying.

    ``asyncio.timeout`` (3.11+) cancels the same way and rewrites the same
    exception unconditionally, which is exactly the distinction it cannot make;
    that is why this stays a context manager of its own rather than delegating.
    Its BOOKKEEPING is borrowed, though: ``__aenter__`` records
    ``task.cancelling()`` and ``__aexit__`` rewrites only while
    ``task.uncancel()`` does not exceed that baseline. Without the baseline, a
    shutdown or client-disconnect cancel arriving in the same window as the
    expiry would be swallowed -- ``uncancel()`` would drop it and the task would
    carry on as if it had never been cancelled. On 3.10 neither API exists, so
    there the ceiling still reports such a cancel as its own expiry: a misreport
    of the cause, never a lost release, since the gate's ``finally`` runs either
    way.
    """

    def __init__(self, seconds: float, what: str) -> None:
        self._seconds = seconds
        self._what = what
        self._task: asyncio.Task | None = None
        self._handle: asyncio.TimerHandle | None = None
        self._expired = False
        self._cancelling = 0

    def _expire(self) -> None:
        self._expired = True
        if self._task is not None:
            self._task.cancel()

    async def __aenter__(self) -> "_AdminHoldCeiling":
        self._task = asyncio.current_task()
        # The count of cancellations already requested on this task before the
        # timer could add one of its own. ``__aexit__`` compares against it to
        # tell "my expiry" from "my expiry AND somebody else's cancel". Absent
        # on 3.10, where the whole mechanism is unavailable.
        cancelling = getattr(self._task, "cancelling", None)
        self._cancelling = cancelling() if cancelling is not None else 0
        self._handle = asyncio.get_running_loop().call_later(
            self._seconds, self._expire
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        if self._handle is not None:
            self._handle.cancel()
        if not self._expired or exc_type is not asyncio.CancelledError:
            return False
        uncancel = getattr(self._task, "uncancel", None)
        if uncancel is not None and uncancel() > self._cancelling:
            # Our expiry is not the only cancellation outstanding: something
            # else -- a shutdown, a disconnected client, an outer timeout --
            # also cancelled this task. ``uncancel()`` above consumed OUR
            # request; theirs still stands, and rewriting the exception here
            # would swallow it and let the task run on. Propagate unchanged.
            return False
        preamble = (
            f"{self._what} exceeded the admin-write hold ceiling of "
            f"{self._seconds:g}s (LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS) and was "
            "stopped so it stops deferring document ingestion."
        )
        if cancellation_was_deferred(exc):
            # The ceiling fired while a storage commit was in flight AND that
            # commit's WRITE then landed -- the stamp is gated on that. Say so,
            # rather than sending the caller to retry a write that landed.
            detail = (
                " It was inside a region that must not be interrupted, so that "
                "region ran to completion first: the storage commit it had "
                "started IS durable and only the work after it was skipped."
            )
        else:
            # No stamp covers two cases and must not claim to tell them apart:
            # nothing was in flight, or a commit WAS in flight and failed
            # (``_bounded_submit_impl`` gives the cancellation precedence over
            # the write error, so both arrive here identically). Neither leaves
            # a new durable commit, but an earlier step of the same operation
            # may have made one.
            detail = (
                " No commit of its own is known to have completed, but anything "
                "it had committed at an EARLIER step of the same operation (a "
                "merge commits the merged node before it removes the sources) "
                "is still durable."
            )
        raise AdminWriteHoldExceededError(
            f"{preamble}{detail} Re-read the entity or relation before retrying. "
            "Raise the ceiling if the embedding round-trip legitimately takes "
            "that long."
        ) from None


# Ordered purge journal phases. Index = how much destructive work
# is already persisted, so a resumed purge can skip exactly that much:
#   prepared          — proof verified, journal durable, NOTHING deleted yet
#   derived_committed — graph/vector/tracking contributions repaired or removed
#   anchors_pending   — chunks deleted too; only the anchor rows remain
#   completed         — anchors deleted; the caller's finalization is all that's left
# Only phases at/after ``derived_committed`` are proof in their own right: they
# are the ones that may legitimately have removed the anchors.
_KG_PURGE_PHASE_ORDER: tuple[str, ...] = (
    KG_PURGE_PHASE_PREPARED,
    KG_PURGE_PHASE_REBUILD_PENDING,
    KG_PURGE_PHASE_REBUILD_DEFERRED,
    KG_PURGE_PHASE_DERIVED_COMMITTED,
    KG_PURGE_PHASE_ANCHORS_PENDING,
    KG_PURGE_PHASE_COMPLETED,
)
_KG_PURGE_RESUMABLE_PHASES: frozenset[str] = frozenset(_KG_PURGE_PHASE_ORDER)


def _release_admin_busy(status) -> None:
    """Owner-checked release action for the admin-write ``busy`` reservation."""
    status.update({"busy": False, "busy_owner": None})


class _PurgeStageError(Exception):
    """A purge step failed, tagged with which step it was.

    ``adelete_by_doc_id`` records the failing step in
    ``doc_status.metadata.deletion_failure_stage`` so an operator can see how
    far a failed deletion got. Now that the delete path delegates its KG
    cleanup to the purge primitive, the stage has to travel with the exception
    instead of being tracked by the caller — carried as an attribute rather
    than parsed back out of the message, which callers must not depend on.

    Subclasses ``Exception`` and keeps the historical ``Failed to ...`` message
    text, so existing callers and tests that match on either are unaffected.
    """

    def __init__(self, message: str, *, stage: str) -> None:
        super().__init__(message)
        self.purge_stage = stage


@dataclass(frozen=True)
class _PurgeRecoveryProof:
    """Why a whole-document purge is (or is not) allowed to delete anything.

    See :py:meth:`LightRAG._resolve_purge_recovery_proof`. ``proof_kind`` is
    ``None`` exactly when no proof applies, in which case ``missing_reason``
    carries the :class:`~lightrag.exceptions.RecoveryAnchorMissingError` reason
    to raise with.
    """

    proof_kind: Literal["anchors", "pre_graph", "journal", "empty_scope"] | None
    operation_id: str
    journal_phase: str | None = None
    write_state: str | None = None
    missing_namespaces: tuple[str, ...] = ()
    missing_reason: str | None = None
    # Candidates anchored ONLY in an unfinished custom-chunk patch journal.
    # Patch-mode merges deliberately skip the write-ahead anchor prewrite (the
    # journal is that operation's anchor) and union into the base document's
    # anchor rows only at commit — so until then these graph objects exist
    # while no anchor row names them. Whole-document purge must union them in,
    # or deleting the document removes the staged chunks and leaves those
    # objects orphaned.
    patch_candidate_entities: tuple[str, ...] = ()
    patch_candidate_relations: tuple[tuple[str, str], ...] = ()

    def phase_at_least(self, phase: str) -> bool:
        """True when the journal records ``phase`` or a later one."""
        if self.journal_phase is None:
            return False
        return _KG_PURGE_PHASE_ORDER.index(
            self.journal_phase
        ) >= _KG_PURGE_PHASE_ORDER.index(phase)


async def _drain_detached_releases(
    detached: list[asyncio.Future], *, workspace: str
) -> None:
    """Wait for shielded ``finalize()`` calls a cancellation left running.

    ``asyncio.shield`` keeps the child alive when the awaiting task is
    cancelled, but the ``await`` on it returns immediately -- so a caller that
    moves on has DETACHED the release, not completed it. The detached task
    then races the event loop's own shutdown, and what it was called to hand
    back is what gets lost: a flush still in flight, or a shared-namespace
    hold whose next claimer is refused by a process that has already exited.

    So every detached release is awaited here before the caller reports its
    teardown done and gives back the working-directory claim. Cancellations
    delivered while draining are absorbed for the same reason they were
    absorbed above, and a release that fails is logged, never raised: this
    runs from a ``finally`` that must not replace the exception on its way
    out.
    """
    for release in detached:
        while not release.done():
            try:
                await asyncio.shield(release)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if release.cancelled():
            continue
        error = release.exception()
        if error is not None:
            logger.error(
                f"[{workspace}] A storage release that a cancellation detached "
                f"failed after it was drained: {error}"
            )


def _run_sync(
    coro_factory: Callable[[], Coroutine[Any, Any, _SyncResultT]],
    *,
    sync_name: str,
    async_name: str,
    owning_loop: Optional[asyncio.AbstractEventLoop] = None,
) -> _SyncResultT:
    """Drive an async coroutine to completion from a synchronous wrapper.

    The synchronous wrappers (``insert``, ``query``, ``delete_by_entity``,
    …) all share the same shape: acquire an event loop and call
    ``loop.run_until_complete()``.  That call is only valid when the current
    thread has **no** running loop *and* the loop it ends up driving is the
    same one the instance's storages were initialized on.  Two misuse modes
    break this, and both have the same fix — use the ``a*`` coroutine from
    async code:

    * **Same thread, inside a running loop** (e.g. directly inside an
      ``async def`` / FastAPI handler): ``run_until_complete()`` would raise
      ``RuntimeError: This event loop is already running``.  Detected up front
      via :func:`asyncio.get_running_loop`.
    * **A different — but still alive — loop than the storages bound to**
      (e.g. ``loop.run_in_executor(None, rag.insert, …)`` runs the wrapper on a
      pool thread that spins up a fresh loop while the app's loop keeps
      running, or an asyncio loop runs on another thread): the shared
      ``asyncio.Lock`` objects in ``lightrag.kg.shared_storage`` are bound to
      ``owning_loop``, so acquiring them from a second loop raises
      ``RuntimeError: <Lock> is bound to a different event loop`` or stalls on
      a callback scheduled on an idle loop.  Detected by comparing the loop we
      are about to drive against ``owning_loop``.

    The cross-loop check only fires while ``owning_loop`` is still **open**.  A
    *closed* ``owning_loop`` means the loop the storages were initialized on is
    gone — e.g. the common ``rag = asyncio.run(initialize_rag())`` pattern,
    where ``asyncio.run`` closes the loop after ``initialize_storages()`` — so
    there is no live loop to clash with.  We let those calls through to run on a
    fresh loop, preserving the long-standing behavior (any lock still bound to
    the closed loop is handled by ``asyncio.Lock`` itself, exactly as before).

    These synchronous wrappers are compatibility conveniences for simple,
    single-threaded scripts. SDK integrations, async applications, and
    concurrent workloads should prefer the ``a*`` coroutine APIs. The wrappers
    are not cross-thread-safe entry points for concurrent calls against the same
    ``LightRAG`` instance; callers that must invoke them from multiple threads
    need to serialize access externally or route work through one event loop.

    The coroutine is created lazily via ``coro_factory`` so neither guard ever
    leaves an un-awaited coroutine behind when it raises.

    Args:
        coro_factory: Zero-arg callable returning the coroutine to run.
        sync_name: Name of the sync wrapper, used in the error message.
        async_name: Name of the async method to recommend instead.
        owning_loop: The loop the instance's storages were initialized on
            (``LightRAG._owning_loop``). ``None`` when storages have not been
            initialized yet, or closed, in which case the cross-loop check is
            skipped.

    Returns:
        The result of awaiting the coroutine.

    Raises:
        RuntimeError: if called from within a running asyncio event loop, or
            from a different loop while the loop the storages were bound to is
            still open.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass  # No running loop on this thread — safe to drive our own.
    else:
        raise RuntimeError(
            f"{sync_name}() cannot be called from within a running asyncio "
            f"event loop. Synchronous wrappers internally call "
            f"loop.run_until_complete(), which Python forbids while a loop is "
            f"already running on this thread. "
            f"Use `await {async_name}(...)` from async code instead."
        )
    loop = always_get_an_event_loop()
    if (
        owning_loop is not None
        and not owning_loop.is_closed()
        and loop is not owning_loop
    ):
        raise RuntimeError(
            f"{sync_name}() must run on the same event loop this LightRAG "
            f"instance was initialized on, but it is being driven from a "
            f"different loop — typically `loop.run_in_executor(None, "
            f"rag.{sync_name}, ...)`, or an asyncio loop running on another "
            f"thread. LightRAG's shared storage locks are bound to the original "
            f"loop, so running here would raise '<Lock> is bound to a different "
            f"event loop' or stall. "
            f"Use `await {async_name}(...)` on the original loop instead."
        )
    # See _SYNC_WRAPPER_DRIVES_INLINE: the loop below stops as soon as this
    # coroutine returns, so anything it left running in the background would be
    # stranded mid-operation. The token is reset in a finally, so a nested or
    # subsequent call in this thread is unaffected.
    inline_token = _SYNC_WRAPPER_DRIVES_INLINE.set(True)
    try:
        return loop.run_until_complete(coro_factory())
    finally:
        _SYNC_WRAPPER_DRIVES_INLINE.reset(inline_token)


# The cache types that are reachable ONLY through an owning chunk's
# ``llm_cache_list``, and therefore the only ones a failed chunk-reference
# commit can orphan. ``use_llm_func_with_cache`` records a reference exactly
# when it is given a ``chunk_id``, which today is the two ``cache_type="extract"``
# call sites in ``operate.py``; ``summary`` / ``smartheading`` / ``analysis``
# name no chunk, and ``query`` / ``keywords`` rows hold full LLM answers that
# no reachability rule covers. Quarantining by this set keeps the blast radius
# of a chunk-commit failure on the rows it can actually strand. See *LLM
# extraction cache reachability* in ``docs/design/PurgeRecoveryContract.md``.
_REFERENCE_CARRYING_CACHE_TYPES: frozenset[str] = frozenset({"extract"})

# The query-answer cache: the only types ``aclear_query_cache`` may delete
# outside the destructive reservation. Must stay disjoint from the set above.
QUERY_CACHE_TYPES: frozenset[str] = frozenset({"query", "keywords"})


def _real_graph_chunk_ids(source_id: Any) -> list[str]:
    """Split a stored ``source_id`` into real chunk ids, dropping the
    no-source placeholders (``UNKNOWN`` / ``manual_creation``)."""
    if not isinstance(source_id, str):
        return []
    return [
        chunk_id
        for chunk_id in (part.strip() for part in source_id.split(GRAPH_FIELD_SEP))
        if chunk_id and chunk_id not in RELATION_NO_EVIDENCE_SOURCE_IDS
    ]


def _base_never_wrote_graph(status_row: Any) -> bool:
    """Whether a patched document's base owns nothing in the graph.

    Its ``kg_write_state`` is still ``pre_graph`` (a ``skip_kg`` document), so
    it has no anchor rows to extend and the patch candidates are its whole
    candidate set: the union may create them. Left uncreated, a deletion
    would take the ``pre_graph`` proof and skip the graph, stranding the
    patch's objects. Accepted residue: the marker is not advanced by the
    patch, so it misleads a deletion only if these rows are lost later.

    Only an operation journaled before patches were limited to documents
    ``ainsert_custom_chunks`` created can meet such a base (on its resume or
    its rollback): a document this method creates never carries the marker.
    """
    return doc_status_kg_write_state(status_row) == KG_WRITE_STATE_PRE_GRAPH


def _anchor_row_usable(row: Any, list_key: str) -> bool:
    """The purge proof's test for one recovery anchor row: present, with a list."""
    return isinstance(row, dict) and isinstance(row.get(list_key), list)


def _tracked_chunk_ids(stored_row: Any, existing_source_id: Any) -> list[str]:
    """Use the tracking row, including an empty one, before graph provenance."""
    if has_chunk_tracking_row(stored_row):
        return [
            chunk_id
            for chunk_id in stored_row["chunk_ids"]
            if chunk_id and chunk_id not in RELATION_NO_EVIDENCE_SOURCE_IDS
        ]
    return _real_graph_chunk_ids(existing_source_id)


def _merge_custom_kg_file_paths(
    existing_file_path: Any,
    new_file_path: str,
    *,
    max_file_paths: int,
    placeholder: str,
    limit_method: str,
) -> str:
    """Union an existing ``file_path`` with a custom KG one, capped the way the
    pipeline merge caps it (``max_file_paths`` plus a ``...placeholder...``
    marker)."""
    paths: list[str] = []
    seen: set[str] = set()
    existing = existing_file_path if isinstance(existing_file_path, str) else ""
    for path in [*existing.split(GRAPH_FIELD_SEP), new_file_path]:
        path = path.strip()
        if not path or path.startswith(f"...{placeholder}") or path in seen:
            continue
        seen.add(path)
        paths.append(path)
    if len(paths) > max_file_paths:
        if limit_method == SOURCE_IDS_LIMIT_METHOD_FIFO:
            paths = paths[-max_file_paths:] + [f"...{placeholder}...(FIFO)"]
        else:
            paths = paths[:max_file_paths] + [f"...{placeholder}...(KEEP Old)"]
    return GRAPH_FIELD_SEP.join(paths)


@final
@dataclass
class LightRAG(_RoleLLMMixin, _StorageMigrationMixin, _PipelineMixin):
    """LightRAG: Simple and Fast Retrieval-Augmented Generation."""

    # Directory
    # ---

    working_dir: str = field(default=DEFAULT_WORKING_DIR)
    """Directory where cache and temporary files are stored."""

    # Storage
    # ---

    kv_storage: str = field(default="JsonKVStorage")
    """Storage backend for key-value data."""

    vector_storage: str = field(default="NanoVectorDBStorage")
    """Storage backend for vector embeddings."""

    graph_storage: str = field(default="NetworkXStorage")
    """Storage backend for knowledge graphs."""

    doc_status_storage: str = field(default="JsonDocStatusStorage")
    """Storage type for tracking document processing statuses."""

    # Workspace
    # ---

    workspace: str = field(default_factory=lambda: os.getenv("WORKSPACE", ""))
    """Workspace for data isolation. Defaults to empty string if WORKSPACE environment variable is not set."""

    # ---
    # TODO: Deprecated, use setup_logger in utils.py instead
    log_level: int | None = field(default=None)
    log_file_path: str | None = field(default=None)

    # Query parameters
    # ---

    top_k: int = field(default=get_env_value("TOP_K", DEFAULT_TOP_K, int))
    """Number of entities/relations to retrieve for each query."""

    chunk_top_k: int = field(
        default=get_env_value("CHUNK_TOP_K", DEFAULT_CHUNK_TOP_K, int)
    )
    """Maximum number of chunks in context."""

    max_entity_tokens: int = field(
        default=get_env_value("MAX_ENTITY_TOKENS", DEFAULT_MAX_ENTITY_TOKENS, int)
    )
    """Maximum number of tokens for entity in context."""

    max_relation_tokens: int = field(
        default=get_env_value("MAX_RELATION_TOKENS", DEFAULT_MAX_RELATION_TOKENS, int)
    )
    """Maximum number of tokens for relation in context."""

    max_total_tokens: int = field(
        default=get_env_value("MAX_TOTAL_TOKENS", DEFAULT_MAX_TOTAL_TOKENS, int)
    )
    """Maximum total tokens in context (including system prompt, entities, relations and chunks)."""

    related_chunk_number: int = field(
        default=get_env_value("RELATED_CHUNK_NUMBER", DEFAULT_RELATED_CHUNK_NUMBER, int)
    )
    """Number of related chunks to grab from single entity or relation."""

    kg_chunk_pick_method: str = field(
        default_factory=lambda: (
            get_env_value(
                "KG_CHUNK_PICK_METHOD", DEFAULT_KG_CHUNK_PICK_METHOD, str
            ).strip()
            or DEFAULT_KG_CHUNK_PICK_METHOD
        )
    )
    """Method for selecting text chunks: 'WEIGHT' for weight-based selection, 'VECTOR' for embedding similarity-based selection.

    Case-insensitive; any other value raises ``ValueError`` at construction.
    """

    enable_content_headings: bool = field(
        default_factory=lambda: get_env_value("ENABLE_CONTENT_HEADINGS", True, bool)
    )
    """Append each chunk's parent heading path as a `content_headings` field in the chunk JSON sent to the LLM."""

    # Entity extraction
    # ---

    entity_extract_max_gleaning: int = field(
        default=get_env_value("MAX_GLEANING", DEFAULT_MAX_GLEANING, int)
    )
    """Maximum number of entity extraction attempts for ambiguous content."""

    entity_extract_max_records: int = field(
        default=get_env_value(
            "MAX_EXTRACTION_RECORDS", DEFAULT_MAX_EXTRACTION_RECORDS, int
        )
    )
    """Per-response cap on total entity+relationship rows/records."""

    entity_extract_max_entities: int = field(
        default=get_env_value(
            "MAX_EXTRACTION_ENTITIES", DEFAULT_MAX_EXTRACTION_ENTITIES, int
        )
    )
    """Per-response cap on entity rows/objects."""

    force_llm_summary_on_merge: int = field(
        default=get_env_value(
            "FORCE_LLM_SUMMARY_ON_MERGE", DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE, int
        )
    )

    # Text chunking
    # ---

    chunk_token_size: int | None = field(default=None)
    """Maximum number of tokens per text chunk when splitting documents.

    ``None`` means "use ``addon_params['chunker']['chunk_token_size']``"
    (env-driven via ``CHUNK_SIZE``).  When the constructor is given a
    non-None value it overlays onto ``addon_params['chunker']`` in
    ``__post_init__`` so the per-document ``chunk_options`` snapshot
    actually picks it up.  Always an ``int`` after construction —
    back-filled from the resolved chunker config so legacy readers
    (``self.chunk_token_size``) keep working."""

    chunk_overlap_token_size: int | None = field(default=None)
    """Number of overlapping tokens between consecutive text chunks (F-strategy semantics).

    ``None`` means "use the per-strategy default in
    ``addon_params['chunker']``" (env-driven via
    ``CHUNK_F_OVERLAP_SIZE`` / ``CHUNK_R_OVERLAP_SIZE`` falling back to
    ``CHUNK_OVERLAP_SIZE``).  When non-None at construction time, the
    value overlays onto every strategy sub-dict that natively takes
    ``chunk_overlap_token_size`` (``fixed_token``, ``recursive_character``)
    so the per-doc snapshot reflects the constructor choice.  Per-strategy
    chunker parameters (R / V separators, thresholds, overlap overrides,
    etc.) live in ``addon_params['chunker']`` and are documented in
    :func:`lightrag.parser.routing.default_chunker_config`.  Per-doc
    snapshots are persisted to ``full_docs[doc_id]['chunk_options']``
    at enqueue time."""

    tokenizer: Optional[Tokenizer] = field(default=None)
    """
    A function that returns a Tokenizer instance.
    If None, and a `tiktoken_model_name` is provided, a TiktokenTokenizer will be created.
    If both are None, the default TiktokenTokenizer is used.

    Injection contract: token counting is CPU-bound and runs in worker threads so
    it does not block the event loop, so an injected tokenizer MUST be safe to
    call concurrently from multiple threads, and MUST survive ``copy.deepcopy``
    (``asdict`` in ``_build_global_config`` copies non-dataclass fields; an
    implementation guarding itself with a ``threading.Lock`` should declare
    ``__deepcopy__`` returning ``self``). LightRAG deliberately does not serialize
    it — a lock owned by LightRAG would be waited on by the event loop and would
    recreate the freeze the offload removes. The built-in ``TiktokenTokenizer``
    satisfies both. See :class:`lightrag.utils.Tokenizer`.
    """

    tiktoken_model_name: str = field(default="gpt-4o-mini")
    """Model name used for tokenization when chunking text with tiktoken. Defaults to `gpt-4o-mini`."""

    chunking_func: Callable[
        [
            Tokenizer,
            str,
            Optional[str],
            bool,
            int,
            int,
        ],
        Union[List[Dict[str, Any]], Awaitable[List[Dict[str, Any]]]],
    ] = field(default_factory=lambda: chunking_by_token_size)
    """
    Legacy chunking-function customization point. Synchronous or async.

    Server deployments can select an installed ``lightrag.chunkers`` entry-point
    registration with ``CUSTOM_CHUNKER`` / ``--custom-chunker``. Startup resolves
    and validates it before injection here. This is instance-wide: both ``C``
    and no-selector inserts invoke it; explicit F/R/V/P still use built-ins.
    See ``docs/ThirdPartyChunker.md``. Recorded plugin name/version is only a
    diagnostic observation and never controls dispatch or blocks reprocessing.

    **Where it runs.** A custom ``chunking_func`` is called on the event loop,
    exactly as before. The built-in default is dispatched to a worker thread
    instead, because chunking is CPU-bound and holding the loop for its duration
    stops the server answering anything (GHSA-26pm-px5v-8c4w). The extension
    point is deliberately excluded from that: "synchronous or async" is part of
    its contract, so an implementation that touches the running loop when called
    — a synchronous factory returning a Task, say — is supported and would fail
    outright in a worker thread, while an ``async def`` would gain nothing from
    the hop since its body runs on the loop regardless. A CPU-bound custom
    chunker should therefore do its own offload, or an installed synchronous
    plugin may declare ``ChunkerSpec.executor_safe=True`` to use LightRAG's
    bounded chunking executor. Async plugins cannot request executor offload.

    **When this function is actually invoked.** The chunker dispatch in
    ``_PipelineMixin.process_single_document`` is driven by the
    document's ``process_options``:

      - If ``process_options`` explicitly contains a built-in chunking
        selector (``F``/``R``/``V``/``P``), the dispatcher routes to a
        chunker that follows the new file-chunker contract — see
        :mod:`lightrag.chunker` (``chunking_by_fixed_token`` for ``F``,
        ``chunking_by_recursive_character`` for ``R``,
        ``chunking_by_semantic_vector`` for ``V``, and
        ``chunking_by_paragraph_semantic`` for ``P``). **This
        ``chunking_func`` is NOT called in that case**. If it was replaced
        with a custom callable, the dispatcher logs a warning that the
        selected strategy is bypassing it.

      - If ``process_options`` explicitly contains ``C``, the dispatcher
        invokes this ``chunking_func`` with the same legacy 6-arg signature.
        Sync and async callbacks both run on the event loop. If the callback
        is still the built-in default, background/reprocessing work logs one
        warning per attempt and uses the exact fixed-token file chunker as an
        observable fallback instead. Synchronous text/upload API boundaries
        reject that unavailable-custom configuration with HTTP 422.

      - If ``process_options`` does **not** name a chunking strategy
        (empty string, or only non-chunking flags such as ``i`` / ``t``
        / ``e`` / ``!``), the dispatcher invokes this ``chunking_func``
        with the legacy 6-arg signature below. This is the path taken
        by direct ``ainsert(text)`` calls and by any document whose
        ``process_options`` simply does not select a chunker.

    The presence/absence of the selector is exposed by
    :attr:`lightrag.parser.routing.ProcessOptions.chunking_explicit`.

    **Signature** — preserved unchanged from earlier LightRAG releases
    so externally-supplied chunkers continue to drop in without edits:

        - `tokenizer`: A Tokenizer instance to use for tokenization.
        - `content`: The text to be split into chunks.
        - `split_by_character`: The character to split the text on. If
          None, the text is split into chunks of `chunk_token_size`
          tokens.
        - `split_by_character_only`: If True, the text is split only on
          the specified character.
        - `chunk_overlap_token_size`: The number of overlapping tokens
          between consecutive chunks.
        - `chunk_token_size`: The maximum number of tokens per chunk.

    The function should return a list of dictionaries (or an awaitable
    that resolves to one), each containing:

        - `tokens` (int): The number of tokens in the chunk.
        - `content` (str): The text content of the chunk.
        - `chunk_order_index` (int): Zero-based index indicating the
          chunk's order in the document.

    Defaults to :func:`lightrag.chunker.chunking_by_token_size`.
    """

    # Embedding
    # ---

    embedding_func: EmbeddingFunc | None = field(default=None)
    """Function for computing text embeddings. Must be set before use."""

    embedding_token_limit: int | None = field(default=None, init=False)
    """Token limit for embedding model. Set automatically from embedding_func.max_token_size in __post_init__."""

    embedding_chunk_overlap_token_size: int = field(
        default=get_env_value(
            "EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE",
            DEFAULT_EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE,
            int,
        )
    )
    """Overlap (in tokens) the embedding hard fallback borrows from the tail of
    the previous window when a chunk still exceeds ``embedding_token_limit``
    after chunking and has to be token-window-split.

    Independent from the chunker's own ``chunk_overlap_token_size``: that field
    is a semantic-chunking concern (paragraph/heading-aware splitting), while
    this one only applies to the mechanical last-resort split that runs after
    chunking, on chunks the chunker already produced. Some strategies (e.g. V)
    deliberately zero out ``chunk_overlap_token_size`` for reasons unrelated to
    this fallback, so this field must never read or fall back to that one.

    ``0`` disables the fallback's overlap. Negative values raise ``ValueError``
    in ``__post_init__``. Effective overlap is clamped at runtime to
    ``previous_content_token_count - 1`` and retreats further (exponentially)
    if that still cannot make forward progress.
    """

    embedding_batch_num: int = field(
        default=get_env_value("EMBEDDING_BATCH_NUM", DEFAULT_EMBEDDING_BATCH_NUM, int)
    )
    """Batch size for embedding computations.

    Must be >= 1; 0 or negative values raise ``ValueError`` in
    ``__post_init__``.
    """

    embedding_func_max_async: int = field(
        default=get_env_value(
            "EMBEDDING_FUNC_MAX_ASYNC", DEFAULT_EMBEDDING_FUNC_MAX_ASYNC, int
        )
    )
    """Maximum number of concurrent embedding function calls.

    Must be >= 1; 0 or negative values raise ``ValueError`` in
    ``__post_init__`` (a non-positive limit would dispatch no workers).
    """

    # TODO: Deprecated, no-op since the embedding-similarity cache was removed
    embedding_cache_config: dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": False,
            "similarity_threshold": 0.95,
            "use_llm_check": False,
        }
    )
    """Accepted for backward compatibility only: the similarity-based answer
    cache it configured no longer exists, so no key changes behavior.
    ``enabled: True`` emits a ``UserWarning`` at construction. LLM response
    caching is controlled by ``enable_llm_cache``.
    """

    default_embedding_timeout: int = field(
        default=get_env_value("EMBEDDING_TIMEOUT", DEFAULT_EMBEDDING_TIMEOUT, int)
    )

    # LLM Configuration
    # ---

    llm_model_func: Callable[..., object] | None = field(default=None)
    """Function for interacting with the large language model (LLM). Must be set before use."""

    role_llm_configs: dict[str, RoleLLMConfig | dict[str, Any]] | None = field(
        default=None
    )
    """Per-role LLM overrides keyed by role name (see :data:`ROLES`).

    Each entry is a :class:`RoleLLMConfig` (or a plain dict with the same
    keys ``func`` / ``kwargs`` / ``max_async`` / ``timeout``). Any field left
    as ``None`` falls back to the corresponding base LLM setting. Roles not
    present in the dict are wrapped from the base ``llm_model_func`` and
    pick up ``{ROLE_PREFIX}_MAX_ASYNC_LLM`` env defaults."""

    llm_model_name: str = field(default="gpt-4o-mini")
    """Name of the LLM model used for generating responses."""

    summary_max_tokens: int = field(
        default=get_env_value("SUMMARY_MAX_TOKENS", DEFAULT_SUMMARY_MAX_TOKENS, int)
    )
    """Maximum tokens allowed for entity/relation description."""

    summary_context_size: int = field(
        default=get_env_value("SUMMARY_CONTEXT_SIZE", DEFAULT_SUMMARY_CONTEXT_SIZE, int)
    )
    """Maximum number of tokens allowed per LLM response."""

    summary_length_recommended: int = field(
        default=get_env_value(
            "SUMMARY_LENGTH_RECOMMENDED", DEFAULT_SUMMARY_LENGTH_RECOMMENDED, int
        )
    )
    """Recommended length of LLM summary output."""

    llm_model_max_async: int = field(
        default=get_env_value(
            "MAX_ASYNC_LLM",
            get_env_value("MAX_ASYNC", DEFAULT_MAX_ASYNC, int),
            int,
        )
    )
    """Maximum number of concurrent LLM calls.

    Must be >= 1; 0 or negative values raise ``ValueError`` in
    ``__post_init__`` (a non-positive limit would dispatch no workers).
    """

    llm_model_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional keyword arguments passed to the LLM model function."""

    default_llm_timeout: int = field(
        default=get_env_value("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT, int)
    )

    entity_extraction_use_json: bool = field(
        default=get_env_value("ENTITY_EXTRACTION_USE_JSON", False, bool)
    )
    """When True, entity extraction uses JSON structured output instead of delimiter-based text.
    JSON mode is slower but significantly improves extraction quality and compatibility with smaller models.
    Providers with native structured output support (OpenAI, Ollama, Gemini) will use their
    native capabilities. Other providers rely on JSON-formatted prompts with json_repair parsing.
    Default: False. Set ENTITY_EXTRACTION_USE_JSON=true in .env to enable."""

    # Rerank Configuration
    # ---

    rerank_model_func: Callable[..., object] | None = field(default=None)
    """Function for reranking retrieved documents. All rerank configurations (model name, API keys, top_k, etc.) should be included in this function. Optional."""

    rerank_model_max_async: int = field(
        default=get_env_value(
            "MAX_ASYNC_RERANK",
            get_env_value(
                "MAX_ASYNC_LLM",
                get_env_value("MAX_ASYNC", DEFAULT_MAX_ASYNC, int),
                int,
            ),
            int,
        )
    )
    """Maximum number of concurrent rerank calls.
    Falls back to MAX_ASYNC_LLM when MAX_ASYNC_RERANK is unset
    (MAX_ASYNC is still accepted as a deprecated alias).

    Must be >= 1; 0 or negative values raise ``ValueError`` in
    ``__post_init__`` (a non-positive limit would dispatch no workers)."""

    default_rerank_timeout: int = field(
        default=get_env_value("RERANK_TIMEOUT", DEFAULT_RERANK_TIMEOUT, int)
    )
    """Rerank request timeout in seconds.
    Independent from LLM_TIMEOUT since reranker calls are much shorter
    than full LLM generation."""

    min_rerank_score: float = field(
        default=get_env_value("MIN_RERANK_SCORE", DEFAULT_MIN_RERANK_SCORE, float)
    )
    """Minimum rerank score threshold for filtering chunks after reranking."""

    # Storage
    # ---

    vector_db_storage_cls_kwargs: dict[str, Any] = field(default_factory=dict)
    """Additional parameters for vector database storage."""

    enable_llm_cache: bool = field(default=True)
    """Enables caching for LLM responses to avoid redundant computations."""

    enable_llm_cache_for_entity_extract: bool = field(default=True)
    """If True, enables caching for entity extraction steps to reduce LLM costs."""

    vlm_process_enable: bool = field(
        default_factory=lambda: get_env_value("VLM_PROCESS_ENABLE", False, bool)
    )
    """Master switch for VLM multimodal analysis (i/t/e items).

    When False, the pipeline emits a warning and skips every multimodal item
    without invoking the VLM. When True, the configured VLM binding must
    support image inputs.
    """

    # Extensions
    # ---

    max_parallel_insert: int = field(
        default=get_env_value("MAX_PARALLEL_INSERT", DEFAULT_MAX_PARALLEL_INSERT, int)
    )
    """Maximum number of parallel insert operations."""

    max_parallel_parse_native: int = field(
        default=get_env_value(
            "MAX_PARALLEL_PARSE_NATIVE", DEFAULT_MAX_PARALLEL_PARSE_NATIVE, int
        )
    )
    max_parallel_parse_mineru: int = field(
        default=get_env_value(
            "MAX_PARALLEL_PARSE_MINERU", DEFAULT_MAX_PARALLEL_PARSE_MINERU, int
        )
    )
    max_parallel_parse_docling: int = field(
        default=get_env_value(
            "MAX_PARALLEL_PARSE_DOCLING", DEFAULT_MAX_PARALLEL_PARSE_DOCLING, int
        )
    )
    max_parallel_analyze: int = field(
        default=get_env_value("MAX_PARALLEL_ANALYZE", DEFAULT_MAX_PARALLEL_ANALYZE, int)
    )
    queue_size_parse: int = field(
        default=get_env_value("QUEUE_SIZE_PARSE", DEFAULT_QUEUE_SIZE_PARSE, int)
    )
    queue_size_analyze: int = field(
        default=get_env_value("QUEUE_SIZE_ANALYZE", DEFAULT_QUEUE_SIZE_ANALYZE, int)
    )
    queue_size_insert: int = field(
        default=get_env_value("QUEUE_SIZE_INSERT", DEFAULT_QUEUE_SIZE_INSERT, int)
    )

    pipeline_scheduling_page_size: int = field(
        default=get_env_value(
            "PIPELINE_SCHEDULING_PAGE_SIZE",
            DEFAULT_PIPELINE_SCHEDULING_PAGE_SIZE,
            int,
        )
    )
    """Bounded scheduling page size (LR2 Phase 2).

    The scheduler sweeps the doc_status backlog through keyset pages of this
    many records so memory stays O(page_size + inflight) instead of O(backlog).
    ``0`` disables paging: one page holds the whole result set, exactly
    reproducing the legacy single-scan behaviour. Negative values are rejected
    at initialization.
    """

    pipeline_require_strict_storage_reads: bool = field(
        default=get_env_value(
            "PIPELINE_REQUIRE_STRICT_STORAGE_READS",
            DEFAULT_PIPELINE_REQUIRE_STRICT_STORAGE_READS,
            bool,
        )
    )
    """Refuse to start when doc_status lacks a strict capability (LR2 §11).

    ``False`` (the default) logs a warning naming each gap and its operator-facing
    consequence, and ``/health`` reports the same under ``capabilities``. ``True``
    turns those gaps into a startup failure, for a deployment that would rather
    not run at all than serve 503s. Checked once, after storages initialize.

    There is deliberately no equivalent for bounded PAGING: the paging and typed
    source-resolution methods are ``@abstractmethod``, so a backend that lacks
    them cannot be instantiated in the first place.
    """

    max_pending_documents: int = field(
        default=get_env_value(
            "MAX_PENDING_DOCUMENTS",
            DEFAULT_MAX_PENDING_DOCUMENTS,
            int,
        )
    )
    """Admission capacity for ordinary ingestion (LR2 §9.1).

    A new upload / text insert is refused with
    :class:`~lightrag.exceptions.PipelineBackpressureError` (HTTP 429) when

        strict active count + other in-flight reservation weights + requested

    would exceed this value. Active means PENDING / PARSING / ANALYZING /
    PROCESSING. ``0`` (the default) disables admission control; negative values
    are rejected at initialization. Enabling it requires a doc_status backend
    with strict counting — every first-party backend has one.
    """

    max_graph_nodes: int = field(
        default=get_env_value("MAX_GRAPH_NODES", DEFAULT_MAX_GRAPH_NODES, int)
    )
    """Maximum number of graph nodes to return in knowledge graph queries."""

    max_source_ids_per_entity: int = field(
        default=get_env_value(
            "MAX_SOURCE_IDS_PER_ENTITY", DEFAULT_MAX_SOURCE_IDS_PER_ENTITY, int
        )
    )
    """Maximum number of source (chunk) ids in entity Grpah + VDB."""

    max_source_ids_per_relation: int = field(
        default=get_env_value(
            "MAX_SOURCE_IDS_PER_RELATION",
            DEFAULT_MAX_SOURCE_IDS_PER_RELATION,
            int,
        )
    )
    """Maximum number of source (chunk) ids in relation Graph + VDB."""

    source_ids_limit_method: str = field(
        default_factory=lambda: normalize_source_ids_limit_method(
            get_env_value(
                "SOURCE_IDS_LIMIT_METHOD",
                DEFAULT_SOURCE_IDS_LIMIT_METHOD,
                str,
            )
        )
    )
    """Strategy for enforcing source_id limits: IGNORE_NEW or FIFO."""

    max_file_paths: int = field(
        default=get_env_value("MAX_FILE_PATHS", DEFAULT_MAX_FILE_PATHS, int)
    )
    """Maximum number of file paths to store in entity/relation file_path field."""

    file_path_more_placeholder: str = field(default=DEFAULT_FILE_PATH_MORE_PLACEHOLDER)
    """Placeholder text when file paths exceed max_file_paths limit."""

    addon_params: InitVar[dict[str, Any] | None] = None
    _addon_params: ObservableAddonParams = field(
        default_factory=ObservableAddonParams,
        init=False,
        repr=False,
    )
    _addon_params_dirty: bool = field(default=True, init=False, repr=False)
    _entity_extraction_prompt_profile: dict[str, Any] = field(
        default_factory=get_default_entity_extraction_prompt_profile,
        init=False,
        repr=False,
    )
    _cached_entity_extraction_use_json: bool | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _resolved_summary_language: str = field(
        default=DEFAULT_SUMMARY_LANGUAGE,
        init=False,
        repr=False,
    )
    # A text_chunks commit has failed and no ordered pair commit has succeeded
    # since. Set and cleared in ``_flush_storages``; read by the failure
    # epilogue and the aborting-batch cleanup, which must NOT trust their own
    # retry of that namespace. See *LLM extraction cache reachability* in
    # ``docs/design/PurgeRecoveryContract.md``.
    _chunk_reference_commit_failed: bool = field(
        default=False,
        init=False,
        repr=False,
    )

    # Storages Management
    # ---

    # TODO: Deprecated (LightRAG will never initialize storage automatically on creation，and finalize should be call before destroying)
    auto_manage_storages_states: bool = field(default=False)
    """If True, lightrag will automatically calls initialize_storages and finalize_storages at the appropriate times."""

    cosine_better_than_threshold: float = field(
        default=get_env_value("COSINE_THRESHOLD", DEFAULT_COSINE_THRESHOLD, float)
    )

    ollama_server_infos: Optional[OllamaServerInfos] = field(default=None)
    """Configuration for Ollama server information."""

    _storages_status: StoragesStatus = field(default=StoragesStatus.NOT_CREATED)

    # Declared last on purpose. LightRAG is a plain dataclass, so SDK callers
    # may construct it positionally; inserting a field earlier would silently
    # rebind every positional argument after it -- an int meant for
    # `entity_extract_max_gleaning` would land on this string field and the
    # remaining values would configure the wrong options. New fields belong at
    # the end. Same rule as `QueryParam.disable_user_prompt_prefix`.
    user_prompt_prefix: str = field(default_factory=load_user_prompt_prefix_source)
    """Global instructions prepended to every request's `QueryParam.user_prompt`.

    Server-side output policy, sourced from `USER_PROMPT_PREFIX` or
    `USER_PROMPT_PREFIX_FILE`. Concatenated verbatim with no separator inserted:
    end it with your own newlines so it does not run into the caller's text.

    If a request's `user_prompt` is empty, this prefix alone becomes the
    instructions sent to the LLM. A request opts out with
    `QueryParam.disable_user_prompt_prefix`, but can never read or replace it.
    """

    # Declared last for the same reason as `user_prompt_prefix` above: new
    # fields go at the END of this dataclass, never mid-class. See
    # tests/test_dataclass_positional_compatibility.py.
    kg_extraction_validator: Callable | None = field(default=None)
    """
    Optional per-chunk extraction-quality hook, run BEFORE merge.

    Called once per chunk with ``(chunk_key, chunk_text, maybe_nodes,
    maybe_edges)`` and must return a ``(maybe_nodes, maybe_edges)`` pair of
    dicts of the same shapes, possibly filtered. Sync or async. ``None`` (the
    default) leaves the pipeline unchanged.

    Anything the hook drops never reaches the graph, the vector stores, or a
    ``source_id`` chain. Three rules a validator gets wrong at its own cost:
    filter relation ENDPOINTS as well as entity names (a bare endpoint is
    materialized as an ``UNKNOWN`` node); make the rule a function of the name,
    since chunks are judged concurrently and independently and core aggregates
    nothing across them; and canonicalize both sides of any grounding check,
    because ``maybe_nodes`` keys have been through
    :func:`lightrag.utils.normalize_entity_name`. Failures are not swallowed —
    a raising or malformed hook fails the chunk and the ingest.

    Full contract, worked example and the exact definition of ``chunk_text``:
    see "Extraction Quality Hook" in ``docs/ProgramingWithCore.md``.
    """

    admin_write_max_hold_seconds: float | None = field(
        default=ADMIN_WRITE_MAX_HOLD_SECONDS_OVERRIDE
    )
    """Ceiling on how long ONE admin graph write may hold both halves of
    ``_admin_write_gate``; ``None`` (the default) derives it from this
    instance's ``default_embedding_timeout``.

    While an admin write holds the pipeline ``busy`` reservation it DEFERS every
    pipeline start in the workspace, so an unbounded hold -- an embedding
    endpoint that hangs -- would fence ingestion; dead-owner reclaim does not
    cover that, because it detects a dead process, not a hung one. On expiry the
    operation fails loud (500) and the gate's ``finally`` releases both halves.

    Per-instance rather than a module constant BECAUSE the embedding timeout it
    is derived from is per-instance: ``LightRAG(default_embedding_timeout=300)``
    is legal without touching the environment, and a process-wide ceiling could
    not follow it. Set explicitly here or through
    ``LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS``; an explicit value below the
    embedding timeout is refused in ``__post_init__``.

    Applies only where ``_admin_write_gate_required()`` holds (a
    ``requires_single_writer`` graph storage, or chunk tracking on a KV storage
    that buffers per process); elsewhere a rename, a merge or an entity
    deletion takes the admin lock alone, with no ceiling.

    Declared LAST, away from the ``default_embedding_timeout`` it is derived
    from, because ``LightRAG`` is a plain dataclass without ``kw_only``: field
    order is public API, and a field inserted mid-class silently rebinds every
    positional argument after it. Placing it next to its logical neighbour
    shifted 43 of them. See ``tests/test_dataclass_positional_compatibility.py``.
    """

    # Declared last for the same reason as the fields above: new fields go at
    # the END of this dataclass, never mid-class. Placing this one next to the
    # other startup-behaviour flags shifted 55 of the constructor's parameters.
    # See ``tests/test_dataclass_positional_compatibility.py``.
    rebuilding_vector_storage: bool = field(default=False)
    """Declare that this instance exists to REPOPULATE the vector storages.

    Startup normally refuses a vector storage that holds nothing while the graph
    holds entities and at least one document is PROCESSED — the shape a changed
    embedding model leaves on a backend that names its container after the
    model, and equally the shape of a deleted vector file. An in-process rebuild
    starts from exactly that state on purpose, so it has to say so.

    ``lightrag/tools/rebuild_vdb.py`` does NOT need this: it drives the storages
    directly and never reaches the check. A program that rebuilds through a
    ``LightRAG`` instance does -- including the supported switch from
    ``NoopVectorDBStorage`` (graph-only ingestion, which writes no vectors by
    design) to a real vector backend.

    Constructor-only, deliberately: there is no environment variable. A
    fail-closed check whose bypass can be exported in a shell is one an operator
    silences at 3am and never revisits, and what it silences is a deployment
    that answers every vector query with nothing. Declaring it in code keeps the
    claim attached to the program that makes it true.

    See ``docs/design/VectorSpaceProvenance.md``.
    """

    # Declared last for the same reason as every field above: new fields go at
    # the END of this dataclass, never mid-class. Their logical home is beside
    # ``kv_storage``, and putting them there shifted 55 of the constructor's
    # positional parameters -- caught by
    # ``tests/test_dataclass_positional_compatibility.py``.
    config_storage: str = field(
        default_factory=lambda: os.getenv("LIGHTRAG_CONFIG_STORAGE", "")
    )
    """Storage backend for the configuration storage -- its own category.

    Admits ``JsonKVStorage``, ``MongoKVStorage``, ``PGKVStorage`` and
    ``OpenSearchKVStorage``; anything else is refused by name at construction.
    Left empty it follows ``kv_storage``, except Redis defaults to JSON.
    Existing admitted backends keep their configuration container. The JSON
    backend keeps this workspace's snapshot at a fixed path under
    ``working_dir`` (``WORKING_DIR/<workspace>/kv_workspace_config.json``);
    no setting moves it. See docs/design/ConfigurationStorageContract.md.
    """

    keyword_extraction_json_mode: str = field(
        default_factory=lambda: os.getenv("KEYWORD_EXTRACTION_JSON_MODE") or "auto"
    )
    """``response_format`` policy for query keyword extraction: ``auto``, ``json_object``
    or ``none``.

    - ``auto`` (default): ask for ``response_format={"type": "json_object"}`` first, and
      retry the same prompt once *without* it, but only when the provider rejects that
      field itself. This keeps the API-enforced JSON constraint everywhere it works and
      confines the fallback to servers that cannot accept it (LM Studio, for example,
      allows only ``json_schema``/``text`` and answers HTTP 400).
    - ``json_object``: always send the constraint. Pick this for a provider known to
      accept it when you also want failures to be loud rather than silently retried.
    - ``none``: never send it, for a provider known to reject it. The keyword parser
      tolerates fenced and repaired JSON, but it cannot turn genuinely free-form text
      into keywords, so expect empty results from models that would have honored the
      constraint.

    Default: ``auto``. Set ``KEYWORD_EXTRACTION_JSON_MODE=auto|json_object|none`` in
    .env.

    Declared at the end, away from ``entity_extraction_use_json``: field order is
    public API. See ``tests/test_dataclass_positional_compatibility.py``."""

    enable_relation_candidate_limit: bool = field(
        default=get_env_value(
            "ENABLE_RELATION_CANDIDATE_LIMIT",
            DEFAULT_ENABLE_RELATION_CANDIDATE_LIMIT,
            bool,
        )
    )
    """Bound the relations local retrieval reads from the graph storage.

    See "Relation candidate limit" in docs/ProgramingWithCore.md. Declared at
    the end because field order is public API."""

    max_document_text_bytes: int = field(
        default=get_env_value(
            "MAX_DOCUMENT_TEXT_BYTES", DEFAULT_MAX_DOCUMENT_TEXT_BYTES, int
        )
    )
    """Largest parsed text one document may have, in UTF-8 bytes; ``0`` disables.

    Checked before chunking: a larger document is marked FAILED with
    ``DocumentTextTooLargeError`` instead of being tokenized. A document is
    processed as one unit, so this bounds the memory one document can take.
    Declared at the end because field order is public API.
    """

    def _mark_addon_params_dirty(self) -> None:
        self._addon_params_dirty = True

    def _on_addon_params_changed(self) -> None:
        """Normalize a replacement chunker config before marking caches dirty.

        ``ObservableAddonParams`` observes top-level assignments, so replacing
        ``rag.addon_params['chunker']`` is corrected and reported immediately.
        Nested in-place mutation remains supported for compatibility; its first
        subsequent enqueue is normalized and cached by
        ``resolve_chunk_options``.

        The correction is applied in place so the caller's own nested
        ``recursive_character`` dict stays the object that is read later, and so
        it cannot recursively re-enter this callback through
        ``ObservableAddonParams.__setitem__``.

        The dirty mark is in a ``finally`` on purpose. By the time this callback
        runs the live mapping has ALREADY changed, so the derived cache is
        already stale — normalization raising (a malformed replacement chunker
        config such as ``{"separators": [1, 2]}`` reaches ``len()`` on a
        non-string) must not be able to leave the mapping ahead of a cache that
        still looks clean. The caller still sees the error; it just cannot cost
        us the invalidation.
        """
        try:
            chunker_config = self._addon_params.get("chunker")
            if isinstance(chunker_config, Mapping):
                from lightrag.parser.routing import normalize_chunker_r_separators

                normalized, corrected = normalize_chunker_r_separators(
                    chunker_config, context="addon_params['chunker']", in_place=True
                )
                if corrected and normalized is not chunker_config:
                    # ``in_place`` could not apply (an immutable mapping was
                    # supplied). Store the corrected copy without re-entering
                    # this callback; the dirty mark below already covers it.
                    dict.__setitem__(self._addon_params, "chunker", dict(normalized))
        finally:
            self._mark_addon_params_dirty()

    def _replace_addon_params(
        self, addon_params: Mapping[str, Any] | None, *, mark_dirty: bool
    ) -> None:
        wrapped = ObservableAddonParams(
            normalize_addon_params(addon_params),
            on_change=self._on_addon_params_changed,
        )
        self._addon_params = wrapped
        if mark_dirty:
            self._mark_addon_params_dirty()

    def _get_addon_params(self) -> ObservableAddonParams:
        """Return the live addon_params store.

        Mutations on the returned instance trigger a cache refresh on the next
        _build_global_config() call. If the whole mapping is replaced via the
        setter, previously captured references point at the old instance and
        will no longer propagate changes — always re-read `rag.addon_params`
        after replacement rather than caching references.
        """
        return self._addon_params

    def _set_runtime_addon_params(self, addon_params: Mapping[str, Any] | None) -> None:
        # All-or-nothing: a replacement the overlay rejects (a chunk size
        # below MIN_CHUNK_TOKEN_SIZE) must leave the previous configuration
        # in force, not a half-applied one.
        previous = (
            self._addon_params,
            self.chunk_token_size,
            self.chunk_overlap_token_size,
        )
        try:
            self._replace_addon_params(addon_params, mark_dirty=True)
            self._apply_chunk_size_overlay()
        except BaseException:
            (
                self._addon_params,
                self.chunk_token_size,
                self.chunk_overlap_token_size,
            ) = previous
            self._mark_addon_params_dirty()
            raise

    def _apply_chunk_size_overlay(self) -> None:
        """Reconcile chunk-size config across all four configuration tiers.

        Specificity-ordered precedence (high → low) per slot:

        1. ``addon_params['chunker']`` explicit (user-supplied dict that
           already carries the key).
        2. Strategy-specific env (``CHUNK_F_SIZE`` / ``CHUNK_R_SIZE`` /
           ``CHUNK_V_SIZE`` for per-strategy ``chunk_token_size``;
           ``CHUNK_F_OVERLAP_SIZE`` / ``CHUNK_R_OVERLAP_SIZE`` /
           ``CHUNK_P_OVERLAP_SIZE`` for overlap).  These are pre-filled into
           the strategy sub-dict by
           :func:`lightrag.parser.routing.default_chunker_config` when it
           builds the dict from scratch; for a *partial*
           ``addon_params['chunker']`` (which skips that builder) this overlay
           mirrors the size-env reads below so the env still applies.  Either
           way the slot is filled *only* when the env var is set.  No strategy
           env feeds the *top-level* ``chunk_token_size`` slot; that chain
           stays addon_params > legacy ctor > ``CHUNK_SIZE``.
        3. Legacy constructor field
           (``LightRAG(chunk_token_size=…, chunk_overlap_token_size=…)``).
           Strategy-agnostic; only fills slots that were not already set
           by tiers 1–2.
        4. Legacy env (``CHUNK_SIZE`` / ``CHUNK_OVERLAP_SIZE``) — final
           fallback.

        After this runs, ``self._addon_params['chunker']`` carries fully
        resolved values for every slot the pipeline needs, and the
        legacy ``self.chunk_token_size`` / ``self.chunk_overlap_token_size``
        instance fields are back-filled to ``int`` so downstream readers
        (e.g. ``process_single_document``'s
        ``chunk_opts.get("chunk_token_size") or self.chunk_token_size``
        fallback) keep working.
        """
        chunker_cfg = self._addon_params.get("chunker")
        if not isinstance(chunker_cfg, dict):
            chunker_cfg = {}
            self._addon_params["chunker"] = chunker_cfg

        # Top-level chunk_token_size — no strategy-specific env exists,
        # so the chain is: addon_params > legacy ctor > CHUNK_SIZE env.
        if "chunk_token_size" not in chunker_cfg:
            if self.chunk_token_size is not None:
                chunker_cfg["chunk_token_size"] = self.chunk_token_size
            else:
                chunker_cfg["chunk_token_size"] = _chunk_env_int("CHUNK_SIZE", 1200)
        # Per-strategy chunk_overlap_token_size — strategy env (if set)
        # already lives in the sub-dict.  Slots still missing fall back
        # to the legacy ctor field, then CHUNK_OVERLAP_SIZE env.
        if self.chunk_overlap_token_size is not None:
            legacy_overlap_default = self.chunk_overlap_token_size
        else:
            legacy_overlap_default = _chunk_env_int("CHUNK_OVERLAP_SIZE", 100)
        for strategy_key in (
            "fixed_token",
            "recursive_character",
            "paragraph_semantic",
        ):
            sub = chunker_cfg.get(strategy_key)
            if not isinstance(sub, dict):
                sub = {}
                chunker_cfg[strategy_key] = sub
            if "chunk_overlap_token_size" not in sub:
                sub["chunk_overlap_token_size"] = legacy_overlap_default

        # P-specific chunk_token_size backfill — P does NOT inherit the
        # top-level chunk_token_size (CHUNK_SIZE / legacy ctor) when
        # nothing more specific was set; paragraph-semantic merging
        # needs more headroom than the global default to keep related
        # paragraphs together.  ``default_chunker_config`` already
        # pre-fills this slot for the default-built chunker dict, but
        # when the caller hands us a partial ``addon_params['chunker']``
        # that lacks the slot (e.g. ``{"paragraph_semantic": {}}``)
        # ``normalize_addon_params`` does not re-run the defaults
        # builder — so this overlay is the last guard that ensures the
        # slot is always populated.  Precedence (high → low):
        # explicit ``addon_params`` > ``CHUNK_P_SIZE`` env >
        # ``DEFAULT_CHUNK_P_SIZE``.  ``setdefault`` preserves any
        # explicit value the caller did provide; the env read here
        # mirrors ``default_chunker_config`` so partial-addon-params
        # callers still pick up env overrides.
        chunker_cfg["paragraph_semantic"].setdefault(
            "chunk_token_size",
            _chunk_env_int("CHUNK_P_SIZE", DEFAULT_CHUNK_P_SIZE),
        )
        # Per-strategy F/R/V chunk_token_size from strategy env
        # (CHUNK_F_SIZE / CHUNK_R_SIZE / CHUNK_V_SIZE).  Same rationale as the
        # P backfill above: ``default_chunker_config`` seeds these when it
        # builds the chunker dict from scratch, but a partial
        # ``addon_params['chunker']`` skips that builder
        # (``normalize_addon_params`` only defaults the whole ``chunker`` key
        # when it is absent), so this overlay is the last guard.  Unlike P,
        # the slot is filled ONLY when the env is actually set — leaving it
        # absent otherwise so F/R/V inherit the top-level ``chunk_token_size``
        # at consumption time.  ``setdefault`` preserves an explicit
        # caller-supplied value (tier 1 wins over the env tier 2).
        for strategy_key, size_env in (
            ("fixed_token", "CHUNK_F_SIZE"),
            ("recursive_character", "CHUNK_R_SIZE"),
            ("semantic_vector", "CHUNK_V_SIZE"),
        ):
            size_val = _chunk_env_int(size_env, None)
            if size_val is None:
                continue
            sub = chunker_cfg.get(strategy_key)
            if not isinstance(sub, dict):
                sub = {}
                chunker_cfg[strategy_key] = sub
            sub.setdefault("chunk_token_size", size_val)

        # Every slot is resolved now, so this one check covers env, the
        # legacy constructor fields and addon_params alike.
        validate_chunk_token_sizes(chunker_cfg)

        # Back-fill legacy instance fields → always int afterwards.
        # Overlap mirrors the F-strategy resolved value, matching the
        # F-flavoured legacy ``self.chunk_overlap_token_size`` semantics
        # used by the legacy 6-arg ``chunking_func`` path.
        self.chunk_token_size = chunker_cfg["chunk_token_size"]
        self.chunk_overlap_token_size = chunker_cfg["fixed_token"][
            "chunk_overlap_token_size"
        ]

    def _refresh_addon_params_cache(self) -> None:
        summary_language = self._addon_params.get("language", DEFAULT_SUMMARY_LANGUAGE)
        if not isinstance(summary_language, str) or not summary_language.strip():
            summary_language = DEFAULT_SUMMARY_LANGUAGE
        self._resolved_summary_language = summary_language

        resolved_prompt_profile = resolve_entity_extraction_prompt_profile(
            self._addon_params,
            self.entity_extraction_use_json,
        )
        self._entity_extraction_prompt_profile = (
            validate_entity_extraction_prompt_profile_for_mode(
                resolved_prompt_profile,
                self.entity_extraction_use_json,
                self._addon_params.get("entity_type_prompt_file"),
            )
        )
        self._cached_entity_extraction_use_json = self.entity_extraction_use_json
        self._addon_params_dirty = False

    def _ensure_addon_params_cache(self) -> None:
        if (
            not self._addon_params_dirty
            and self._cached_entity_extraction_use_json
            == self.entity_extraction_use_json
        ):
            return
        self._refresh_addon_params_cache()

    def _build_global_config(self) -> dict[str, Any]:
        self._ensure_addon_params_cache()
        global_config = asdict(self)
        # Restore the tokenizer object itself, the same way __post_init__ restores
        # embedding_func. This is about IDENTITY, not cost: asdict has already
        # deep-copied every non-dataclass field by the time we get here, so the
        # copy is made and discarded, and an injected tokenizer must still survive
        # copy.deepcopy (a bare threading.Lock raises TypeError — see Tokenizer).
        #
        # What it buys is one tokenizer object instead of a per-operation copy
        # nobody can trace back. That copy was never the isolation it looked like:
        # tiktoken caches encodings in a process-wide registry and
        # Encoding.__setstate__ rebinds a copy's __dict__ to the registered
        # instance's, so every "independent" copy already shared one CoreBPE. Now
        # that the injection contract is thread safety, sharing is what it asks for.
        global_config["tokenizer"] = self.tokenizer
        global_config["embedding_func"] = self.embedding_func
        # The answer-cache queries read the workspace's corpus version from
        # this storage. ``asdict`` cannot carry it (it is not a dataclass
        # field), and during the first __post_init__ call it does not exist
        # yet, so a missing attribute reads as ``None`` and the query uses the
        # empty token.
        global_config["configuration_storage"] = getattr(
            self, "configuration_storage", None
        )
        # Same identity restoration for the extraction-quality hook, for a
        # different reason: a validator is allowed to be STATEFUL (an audit log
        # of reject reasons, say). asdict deep-copies a bound method's __self__,
        # a callable object, and a functools.partial, so without this line every
        # document would filter against a fresh throwaway copy and the collected
        # state would be lost silently. A plain function is deep-copied
        # atomically and was never affected, which is why this is easy to miss.
        global_config["kg_extraction_validator"] = self.kg_extraction_validator
        global_config.pop("_addon_params", None)
        global_config.pop("_addon_params_dirty", None)
        global_config.pop("_cached_entity_extraction_use_json", None)
        global_config["addon_params"] = dict(self._addon_params)
        # Inject runtime per-role wrapped LLM funcs (callable; not part of asdict
        # because they live in the private _role_llm_states map). The first
        # _build_global_config() call from __post_init__ runs before the role
        # state is built, so fall back to an empty dict in that case.
        states = getattr(self, "_role_llm_states", None) or {}
        global_config["role_llm_funcs"] = {
            spec.name: states[spec.name].wrapped if spec.name in states else None
            for spec in ROLES
        }
        global_config["llm_cache_identities"] = {
            spec.name: self._build_role_llm_cache_identity(
                spec.name, states.get(spec.name)
            )
            for spec in ROLES
        }
        return global_config

    def _build_role_llm_cache_identity(
        self, role: str, state: _RoleLLMState | None
    ) -> dict[str, Any]:
        # `state` is None during the first _build_global_config() call from
        # __post_init__ — role builders have not run yet, so metadata is empty
        # and we fall back to self.llm_model_name. Once roles are initialized
        # or aupdate_llm_role_config() runs, metadata always carries `model`.
        metadata = state.metadata if state is not None else {}
        return {
            "role": role,
            "binding": metadata.get("binding"),
            "model": metadata.get("model") or self.llm_model_name,
            "host": metadata.get("host"),
        }

    def __post_init__(self, addon_params: dict[str, Any] | None):
        from lightrag.kg.shared_storage import (
            initialize_share_data,
        )

        # Fail fast if deprecated ENTITY_TYPES env var is set
        if os.getenv("ENTITY_TYPES") is not None:
            raise SystemExit(
                "ERROR: ENTITY_TYPES environment variable is no longer supported. "
                "Please customize entity type guidance through the prompt template instead. "
                "Set addon_params={'entity_types_guidance': '...'} or replace the prompt template."
            )

        self._replace_addon_params(addon_params, mark_dirty=False)
        self._apply_chunk_size_overlay()
        self._refresh_addon_params_cache()

        # A post-INITIALIZED startup failure, once raised, so a retry re-raises
        # it instead of taking initialize_storages()'s already-initialized
        # early return: the embedding-space refusals, and every failure of the
        # configuration steps that follow them. A plain attribute, not a
        # dataclass field: field order here is public API (see
        # rebuilding_vector_storage) and this is internal state, never a
        # constructor argument.
        self._startup_refusal: Exception | None = None
        # Whether THIS instance holds the claim on its JSON configuration
        # directory (``config_dir``); see ``lightrag/kg/working_dir_lock.py``.
        # Set at the top of ``initialize_storages``, cleared by whichever
        # path gives it back.
        self._holds_working_dir: bool = False
        # Whether THIS instance holds a shared hold on the anchor lock; see
        # ``lightrag/kg/anchor_lock.py``. Taken before the directory claim
        # and given back after it.
        self._holds_anchor_lock: bool = False

        # Refused here, before any storage is built, so the message names the
        # rule rather than whichever backend happened to construct first:
        # path traversal and the reserved ``$`` prefix always, and -- when a
        # storage keeps a workspace directory under ``working_dir`` -- the
        # names that directory cannot take (``config_shards``).
        validate_deployment_workspace(
            self.workspace,
            storages=(
                self.kv_storage,
                self.vector_storage,
                self.graph_storage,
                self.doc_status_storage,
                self.config_storage or default_configuration_storage(self.kv_storage),
            ),
        )

        # Fail fast on a mistyped policy instead of at the first query, and store
        # the canonical spelling so a constructor argument such as "AUTO" works.
        self.keyword_extraction_json_mode = normalize_keyword_extraction_json_mode(
            self.keyword_extraction_json_mode
        )
        self.kg_chunk_pick_method = normalize_kg_chunk_pick_method(
            self.kg_chunk_pick_method
        )

        # Bounded scheduling page size: 0 disables paging (single-scan legacy
        # behaviour); a negative value is a misconfiguration, fail fast.
        if self.pipeline_scheduling_page_size < 0:
            raise ValueError(
                "PIPELINE_SCHEDULING_PAGE_SIZE must be >= 0 (0 disables "
                f"paging); got {self.pipeline_scheduling_page_size}"
            )

        # Admission capacity: 0 disables admission control; a negative capacity
        # would refuse every request, which is never what an operator meant.
        if self.max_pending_documents < 0:
            raise ValueError(
                "MAX_PENDING_DOCUMENTS must be >= 0 (0 disables admission "
                f"control); got {self.max_pending_documents}"
            )

        # Resolve the admin-write hold ceiling against THIS instance's embedding
        # timeout. Unconditional (not gated on the graph backend) so the
        # attribute is always a number a caller can read; whether it is ever
        # USED is decided by ``_admin_write_gate_required()``.
        if self.admin_write_max_hold_seconds is None:
            self.admin_write_max_hold_seconds = _default_admin_write_hold_seconds(
                self.default_embedding_timeout
            )

        # Embedding hard-fallback overlap: 0 disables it; negative is a
        # misconfiguration (there is no such thing as negative overlap).
        if self.embedding_chunk_overlap_token_size < 0:
            raise ValueError(
                "EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE must be >= 0 (0 disables "
                f"the embedding hard fallback's overlap); got "
                f"{self.embedding_chunk_overlap_token_size}"
            )

        # Embedding batch size is the stride of the vector-store flush
        # loop: 0 makes range() raise there and a negative value embeds
        # nothing, both surfacing only at the first insert with an error
        # that never names this setting. Fail fast instead.
        if self.embedding_batch_num < 1:
            raise ValueError(
                "EMBEDDING_BATCH_NUM must be >= 1 (it is the batch size "
                f"used when flushing embeddings to the vector store); got "
                f"{self.embedding_batch_num}"
            )

        # Concurrency limits feed priority_limit_async_func_call, which
        # dispatches exactly that many workers: 0 or negative dispatches
        # none, so the wrapped call would never execute and the pipeline
        # would hang without an error. Fail fast for every queue built
        # from these fields and from the per-role seeds below.
        if self.embedding_func_max_async < 1:
            raise ValueError(
                "EMBEDDING_FUNC_MAX_ASYNC must be >= 1 (a non-positive "
                "limit dispatches no workers, so embedding calls would "
                f"never run); got {self.embedding_func_max_async}"
            )
        if self.llm_model_max_async < 1:
            raise ValueError(
                "MAX_ASYNC_LLM must be >= 1 (a non-positive limit "
                "dispatches no workers, so LLM calls would never run); "
                f"got {self.llm_model_max_async}"
            )
        if self.rerank_model_max_async < 1:
            raise ValueError(
                "MAX_ASYNC_RERANK must be >= 1 (a non-positive limit "
                "dispatches no workers, so rerank calls would never "
                f"run); got {self.rerank_model_max_async}"
            )
        # Per-role seeds are checked here too, so a bad one is reported by
        # the name of the setting that supplied it and before any storage
        # object or the working directory is created.
        for spec in ROLES:
            role_max_async, source = _role_max_async_seed(spec, self.role_llm_configs)
            if role_max_async is not None and role_max_async < 1:
                raise ValueError(
                    f"{source} must be >= 1 (a non-positive limit "
                    f"dispatches no workers, so calls through the "
                    f"{spec.name!r} LLM role would never run); got "
                    f"{role_max_async}"
                )

        # Handle deprecated parameters
        if self.log_level is not None:
            warnings.warn(
                "WARNING: log_level parameter is deprecated, use setup_logger in utils.py instead",
                UserWarning,
                stacklevel=3,
            )
        if self.log_file_path is not None:
            warnings.warn(
                "WARNING: log_file_path parameter is deprecated, use setup_logger in utils.py instead",
                UserWarning,
                stacklevel=3,
            )
        # Any value was accepted silently before, None included, so only a
        # dict can enable the warning; nothing here may make construction fail.
        if isinstance(self.embedding_cache_config, dict) and (
            self.embedding_cache_config.get("enabled")
        ):
            warnings.warn(
                "WARNING: embedding_cache_config has no effect: the "
                "similarity-based answer cache it configured was removed, so "
                "enabling it saves no LLM calls. LLM response caching is "
                "controlled by enable_llm_cache.",
                UserWarning,
                stacklevel=3,
            )

        # Remove these attributes to prevent their use
        if hasattr(self, "log_level"):
            delattr(self, "log_level")
        if hasattr(self, "log_file_path"):
            delattr(self, "log_file_path")

        initialize_share_data()

        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        # The configuration storage is its OWN category, resolved before the
        # verification loop below so an unusable selection is refused by name
        # here rather than at the first missing method. Unset, it follows
        # ``kv_storage``: that is where an existing deployment's records are,
        # and any other default would read them as absent. Redis alone defaults
        # to JSON because Redis is not admitted for configuration.
        self.config_storage = resolve_configuration_storage(
            self.config_storage, kv_storage=self.kv_storage
        )
        # Derived, never chosen: the JSON snapshot directory of this
        # workspace ("" for a database backend). Through the shared resolver,
        # not a second copy of the rule: the Gunicorn master claims this
        # directory BEFORE forking, and a master that resolved it differently
        # would hand its workers no inheritable claim -- the first worker
        # would take the lock and every other one would be refused.
        self.config_dir = resolve_config_dir(
            self.config_storage, working_dir=self.working_dir, workspace=self.workspace
        )
        # The anchor, its lock and the bind lock are pinned to the directory
        # as it resolves NOW: a relative ``working_dir`` re-resolved after
        # the caller changed its CWD would read another deployment's anchor
        # against this container, and would release a lock path other than
        # the one it acquired.
        self._anchor_working_dir = os.path.abspath(self.working_dir)

        # Verify storage implementation compatibility and environment variables
        storage_configs = [
            ("KV_STORAGE", self.kv_storage),
            ("VECTOR_STORAGE", self.vector_storage),
            ("GRAPH_STORAGE", self.graph_storage),
            ("DOC_STATUS_STORAGE", self.doc_status_storage),
            ("CONFIG_STORAGE", self.config_storage),
        ]

        for storage_type, storage_name in storage_configs:
            # Verify storage implementation compatibility
            verify_storage_implementation(storage_type, storage_name)
            # Check environment variables
            check_storage_env_vars(storage_name)
            deprecation = deprecated_storage_message(storage_name)
            if deprecation:
                logger.warning(deprecation)

        # Ensure vector_db_storage_cls_kwargs has required fields
        self.vector_db_storage_cls_kwargs = {
            "cosine_better_than_threshold": self.cosine_better_than_threshold,
            **self.vector_db_storage_cls_kwargs,
        }

        # Init Tokenizer
        # Post-initialization hook to handle backward compatabile tokenizer initialization based on provided parameters
        injected_content_tokenizer = self.tokenizer
        if self.tokenizer is None:
            if self.tiktoken_model_name:
                self.tokenizer = TiktokenTokenizer(self.tiktoken_model_name)
            else:
                self.tokenizer = TiktokenTokenizer()

        # Initialize ollama_server_infos if not provided
        if self.ollama_server_infos is None:
            self.ollama_server_infos = OllamaServerInfos()

        # Validate config
        if self.force_llm_summary_on_merge < 3:
            logger.warning(
                f"force_llm_summary_on_merge should be at least 3, got {self.force_llm_summary_on_merge}"
            )
        if self.summary_context_size > self.max_total_tokens:
            logger.warning(
                f"summary_context_size({self.summary_context_size}) should not be greater than max_total_tokens({self.max_total_tokens})"
            )
        if self.summary_length_recommended > self.summary_max_tokens:
            logger.warning(
                f"summary_max_tokens({self.summary_max_tokens}) should be greater than summary_length_recommended({self.summary_length_recommended})"
            )

        # The queue is sized from the timeout, and bind_*_timeout hands the
        # same value to the bundled bindings' clients (see embedding_timeout /
        # rerank_timeout in lightrag.utils) without passing it as an argument.
        if self.rerank_model_func is not None:
            self.rerank_model_func = priority_limit_async_func_call(
                self.rerank_model_max_async,
                llm_timeout=self.default_rerank_timeout,
                queue_name="Rerank func",
                concurrency_group="rerank",
            )(bind_rerank_timeout(self.rerank_model_func, self.default_rerank_timeout))

        # Init Embedding
        # Step 1: Capture embedding_func and max_token_size before applying rate_limit decorator
        embedding_max_token_size = None
        if self.embedding_func and hasattr(self.embedding_func, "max_token_size"):
            embedding_max_token_size = self.embedding_func.max_token_size
            logger.debug(
                f"Captured embedding max_token_size: {embedding_max_token_size}"
            )
        self.embedding_token_limit = embedding_max_token_size
        if self.embedding_func is not None:
            explicit_embedding_tokenizer = self.embedding_func.tokenizer is not None
            if explicit_embedding_tokenizer and not (
                embedding_max_token_size and embedding_max_token_size > 0
            ):
                logger.warning(
                    "Embedding tokenizer is configured without a positive max_token_size; "
                    "the embedding token limit is disabled."
                )
            embedding_counter_note = "not used (no embedding token limit)"
            if explicit_embedding_tokenizer or (
                embedding_max_token_size and embedding_max_token_size > 0
            ):
                (
                    embedding_counter,
                    counter_source,
                ) = self.embedding_func._resolve_tokenizer_with_source(
                    injected_content_tokenizer
                )
                has_limit = bool(
                    embedding_max_token_size and embedding_max_token_size > 0
                )
                self.embedding_func = replace(
                    self.embedding_func,
                    tokenizer=embedding_counter,
                    # Without a limit nothing is enforced, so nothing is checked.
                    usage_monitor=EmbeddingUsageMonitor(
                        embedding_max_token_size, self.embedding_func.model_name
                    )
                    if has_limit
                    else None,
                )
                embedding_counter_note = (
                    f"{describe_token_counter(embedding_counter)} "
                    f"(selected by: {counter_source}), "
                    f"limit={embedding_max_token_size if has_limit else 'none'}"
                )
            logger.info(
                f"Tokenizers: content={describe_token_counter(self.tokenizer)}; "
                f"embedding limit counter={embedding_counter_note}"
            )

        # Fix global_config now
        global_config = self._build_global_config()

        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in global_config.items()])
        logger.debug(f"LightRAG init with param:\n  {_print_config}\n")

        # Step 2: Apply priority wrapper decorator to EmbeddingFunc's inner func
        # Create a NEW EmbeddingFunc instance with the wrapped func to avoid mutating the caller's object
        # This ensures _generate_collection_suffix can still access attributes (model_name, embedding_dim)
        # while preventing side effects when the same EmbeddingFunc is reused across multiple LightRAG instances
        if self.embedding_func is not None:
            wrapped_func = priority_limit_async_func_call(
                self.embedding_func_max_async,
                llm_timeout=self.default_embedding_timeout,
                queue_name="Embedding func",
                concurrency_group="embedding",
            )(
                bind_embedding_timeout(
                    self.embedding_func.func, self.default_embedding_timeout
                )
            )
            # Use dataclasses.replace() to create a new instance, leaving the original unchanged
            self.embedding_func = replace(self.embedding_func, func=wrapped_func)

        # Initialize all storages
        self.key_string_value_json_storage_cls: type[BaseKVStorage] = get_storage_class(
            self.kv_storage
        )  # type: ignore
        self.vector_db_storage_cls: type[BaseVectorStorage] = get_storage_class(
            self.vector_storage
        )  # type: ignore
        self.graph_storage_cls: type[BaseGraphStorage] = get_storage_class(
            self.graph_storage
        )  # type: ignore
        self.key_string_value_json_storage_cls = partial(  # type: ignore
            self.key_string_value_json_storage_cls, global_config=global_config
        )
        self.vector_db_storage_cls = partial(  # type: ignore
            self.vector_db_storage_cls, global_config=global_config
        )
        self.graph_storage_cls = partial(  # type: ignore
            self.graph_storage_cls, global_config=global_config
        )

        # Initialize document status storage
        self.doc_status_storage_cls = get_storage_class(self.doc_status_storage)

        self.llm_response_cache: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_LLM_RESPONSE_CACHE,
            workspace=self.workspace,
            global_config=global_config,
            embedding_func=self.embedding_func,
        )

        self.text_chunks: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_TEXT_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.full_docs: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_FULL_DOCS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.full_entities: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_FULL_ENTITIES,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.full_relations: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_FULL_RELATIONS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.entity_chunks: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_ENTITY_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.relation_chunks: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_RELATION_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.chunk_kg_refs: BaseKVStorage = self.key_string_value_json_storage_cls(  # type: ignore
            namespace=NameSpace.KV_STORE_CHUNK_KG_REFS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self.chunk_entity_relation_graph: BaseGraphStorage = self.graph_storage_cls(  # type: ignore
            namespace=NameSpace.GRAPH_STORE_CHUNK_ENTITY_RELATION,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
        )

        self._validate_admin_write_bounds()

        self.entities_vdb: BaseVectorStorage = self.vector_db_storage_cls(  # type: ignore
            namespace=NameSpace.VECTOR_STORE_ENTITIES,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
            meta_fields={"entity_name", "source_id", "content", "file_path"},
        )
        self.relationships_vdb: BaseVectorStorage = self.vector_db_storage_cls(  # type: ignore
            namespace=NameSpace.VECTOR_STORE_RELATIONSHIPS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
            meta_fields={"src_id", "tgt_id", "source_id", "content", "file_path"},
        )
        self.chunks_vdb: BaseVectorStorage = self.vector_db_storage_cls(  # type: ignore
            namespace=NameSpace.VECTOR_STORE_CHUNKS,
            workspace=self.workspace,
            embedding_func=self.embedding_func,
            meta_fields={"full_doc_id", "content", "file_path"},
        )

        # Initialize document status storage
        self.doc_status: DocStatusStorage = self.doc_status_storage_cls(
            namespace=NameSpace.DOC_STATUS,
            workspace=self.workspace,
            global_config=global_config,
            embedding_func=None,
        )

        # Per-role isolated LLM wrappers (independent queues per role).
        # The base ``self.llm_model_func`` is intentionally NOT queue-wrapped:
        # every code path that calls an LLM goes through one of the role
        # wrappers built below, so concurrency is enforced at the role layer.
        base_llm_func = self.llm_model_func
        if base_llm_func is None:
            raise ValueError("llm_model_func must be provided")

        self._llm_role_builder = None
        self._retired_llm_queue_cleanup_tasks: set[asyncio.Task] = set()
        self._chunk_tracking_migration_checked = False

        # The event loop this instance's storages bind to (set in
        # initialize_storages). Kept off the dataclass fields so asdict() in
        # _build_global_config() never tries to (deep)copy a live loop — that
        # raises TypeError on Python 3.14. _run_sync uses it only as a reference
        # for the cross-loop guard.
        self._owning_loop: Optional[asyncio.AbstractEventLoop] = None

        # Per-instance native-parser thread pool (lazily built; see
        # _get_parse_native_executor). Kept off the dataclass fields — a live
        # executor/Event must never be deep-copied by asdict(). The shutdown
        # event is polled by parser LLM bridges so an extract waiting on an
        # LLM exits within one poll interval of finalize_storages().
        self._parser_executor: Optional[ThreadPoolExecutor] = None
        self._parser_shutdown_event: threading.Event = threading.Event()

        user_role_configs = self.role_llm_configs or {}
        if not isinstance(user_role_configs, Mapping):
            raise TypeError(
                "role_llm_configs must be a Mapping or None, got "
                f"{type(user_role_configs).__name__}"
            )
        unknown_roles = [role for role in user_role_configs if role not in ROLE_NAMES]
        if unknown_roles:
            valid_roles = ", ".join(sorted(ROLE_NAMES))
            unknown = ", ".join(repr(role) for role in unknown_roles)
            raise ValueError(
                f"Unknown role_llm_configs key(s): {unknown}. "
                f"Valid roles are: {valid_roles}"
            )

        self._role_llm_states: dict[str, _RoleLLMState] = {}
        for spec in ROLES:
            override = user_role_configs.get(spec.name)
            if override is None:
                cfg = RoleLLMConfig()
            elif isinstance(override, RoleLLMConfig):
                cfg = override
            elif isinstance(override, Mapping):
                cfg = RoleLLMConfig(**dict(override))
            else:
                raise TypeError(
                    f"role_llm_configs[{spec.name!r}] must be RoleLLMConfig or "
                    f"a dict, got {type(override).__name__}"
                )

            max_async, _ = _role_max_async_seed(spec, user_role_configs)

            metadata = {}
            if cfg.metadata is not None:
                if not isinstance(cfg.metadata, Mapping):
                    raise TypeError(
                        f"role_llm_configs[{spec.name!r}].metadata must be a "
                        f"Mapping or None, got {type(cfg.metadata).__name__}"
                    )
                metadata = deepcopy(dict(cfg.metadata))

            self._role_llm_states[spec.name] = _RoleLLMState(
                raw_func=cfg.func or base_llm_func,
                kwargs=cfg.kwargs,
                max_async=max_async,
                timeout=cfg.timeout,
                metadata=metadata,
                cache_system_prompt_seed=_role_cache_system_prompt_seed(spec),
            )

        self._rebuild_role_llm_funcs()
        self._log_llm_role_config("initialized")

        # The configuration storage: its own backend, on a container named in
        # code -- a directory for the JSON backend, a fixed table / collection
        # / index for the other three. No workspace addresses it. Initialized
        # FIRST (step 1) and finalized with the rest, but CONSTRUCTED as the
        # LAST thing here that can raise: a storage may take a shared-pool
        # reference in its constructor, this method is synchronous with no
        # teardown reachable, and every constructor and validation above may
        # refuse (a missing ``llm_model_func``, a bad role config) -- so
        # nothing this storage holds may precede any of them. See *Cleanup
        # before INITIALIZED exists* in docs/design/ConfigurationStorageContract.md.
        self.config_storage_cls: type[BaseKVStorage] = get_storage_class(
            self.config_storage
        )  # type: ignore
        self.configuration_storage: BaseKVStorage = create_configuration_storage(
            self.config_storage_cls,
            global_config=global_config,
            embedding_func=self.embedding_func,
        )

        self._storages_status = StoragesStatus.CREATED

    def _business_storages(self) -> list[tuple[str, Any]]:
        """Every storage but the configuration one, in initialization order."""
        return [
            ("full_docs", self.full_docs),
            ("text_chunks", self.text_chunks),
            ("full_entities", self.full_entities),
            ("full_relations", self.full_relations),
            ("entity_chunks", self.entity_chunks),
            ("relation_chunks", self.relation_chunks),
            ("chunk_kg_refs", self.chunk_kg_refs),
            ("entities_vdb", self.entities_vdb),
            ("relationships_vdb", self.relationships_vdb),
            ("chunks_vdb", self.chunks_vdb),
            ("chunk_entity_relation_graph", self.chunk_entity_relation_graph),
            ("llm_response_cache", self.llm_response_cache),
            ("doc_status", self.doc_status),
        ]

    def _embedding_baselines_apply(self) -> bool:
        """Whether this instance keeps per-target embedding baselines at all.

        Not for a vector backend that persists no vectors (there is no space
        to record), and not when the embedding function declares no model
        name (nothing to record and nothing to compare -- the same rule the
        per-container marker follows).
        """
        if self.entities_vdb is None or not getattr(
            self.entities_vdb, "persists_vectors", True
        ):
            return False
        return (
            configured_baseline(self.embedding_func, origin=BaselineOrigin.EMPTY)
            is not None
        )

    def _retain_startup_failure(self, failure: BaseException) -> None:
        """Make ``failure`` the reason every later ``initialize_storages()`` raises.

        An ``Exception`` is retained as itself. A ``BaseException`` that is
        not one -- ``asyncio.CancelledError``, ``KeyboardInterrupt``,
        ``SystemExit`` -- is not re-raisable on a later, unrelated call, so a
        ``RuntimeError`` naming the interruption stands in for it.
        """
        if isinstance(failure, Exception):
            self._startup_refusal = failure
        else:
            self._startup_refusal = RuntimeError(
                f"initialize_storages() was interrupted by "
                f"{type(failure).__name__} before its startup checks completed; "
                f"this instance must not serve. Finalize it and start again "
                f"with a new instance."
            )

    async def _release_after_early_failure(
        self, started: list[tuple[str, Any]]
    ) -> None:
        """Best-effort teardown for a failure BEFORE ``INITIALIZED``.

        ``finalize_storages()`` releases nothing while the status is still
        ``CREATED``, so the storages that are up must be released here: in
        reverse order, the configuration storage last, every failure logged and
        none of them allowed to replace the exception that is propagating.

        Only the storages the rollback list names need releasing. No backend
        acquires a process-wide resource before its ``initialize()`` runs, so
        one the loop never reached is holding nothing -- and ``finalize()`` on
        it would not be an option anyway, since no backend promises that works
        on an instance that never initialized.
        See *Cleanup before INITIALIZED exists* in
        docs/design/ConfigurationStorageContract.md.
        """
        detached: list[asyncio.Future] = []
        try:
            for name, storage in reversed(started):
                if storage is None:
                    continue
                # Shielded, and the cancellation absorbed: a cancel delivered
                # while backing out (shutdown, a timeout escalating) must not
                # stop the releases that have not run yet, and must not become
                # the exception the caller sees instead of why the startup
                # failed. The startup failure is what propagates and what is
                # retained as sticky; a teardown cancellation is reported and
                # dropped, exactly as a teardown error is.
                release = asyncio.ensure_future(storage.finalize())
                try:
                    await asyncio.shield(release)
                except asyncio.CancelledError:
                    # The shield kept the release ALIVE; it did not finish it.
                    # Awaiting a shielded task returns the moment the awaiting
                    # task is cancelled, so moving on here would only DETACH
                    # the release -- and a detached release racing the loop's
                    # own shutdown loses exactly what it was called to hand
                    # back (a flush still in flight, a shared-namespace hold).
                    # So it is remembered and drained below, before the
                    # directory claim goes back.
                    detached.append(release)
                    logger.error(
                        f"[{self.workspace}] Cancelled while releasing {name} "
                        f"during startup rollback; the release itself was "
                        f"shielded and is awaited before the rollback returns"
                    )
                except Exception as teardown_error:
                    logger.error(
                        f"[{self.workspace}] Could not release {name} while backing "
                        f"out of a failed startup: {teardown_error}"
                    )
        finally:
            await _drain_detached_releases(detached, workspace=self.workspace)
            # The directory claim is taken before step 1, so it outlives every
            # storage in the rollback list and is given back last -- in a
            # ``finally`` because it is the one release nothing else can
            # perform, and leaving it held would refuse the retry. It goes
            # back only after the drain above, so no other server takes the
            # directory while a release of ours is still running.
            if self._holds_working_dir:
                self._holds_working_dir = False
                release_working_dir_lock(self.config_dir)
            # Taken before the directory claim, so given back after it.
            self._release_anchor_lock()

    def _release_anchor_lock(self) -> None:
        if self._holds_anchor_lock:
            self._holds_anchor_lock = False
            release_anchor_lock_shared(self._anchor_working_dir)

    def _configuration_container(self) -> str:
        return describe_configuration_container(self.config_storage, self.config_dir)

    async def _establish_embedding_baselines(
        self, bootstrap_targets: list[str], evidence: StartupEvidence
    ) -> None:
        """Step 7: claim a baseline for each target whose record was absent.

        What gets written depends on the evidence, per target: a source that
        is EMPTY records the configured space (``origin=empty``) only when
        that target's vector container is confirmed empty too; a populated
        source records only on a POSITIVE probe of THAT target
        (``origin=probe``). Every other case -- source or container
        unreadable, vectors surviving behind an empty source, probe
        inconclusive or unable to run -- writes NOTHING and is retried on the
        next start. No target is ever recorded on a sibling's verdict. See
        *Establishing a baseline* in docs/design/ConfigurationStorageContract.md.
        """
        for target in bootstrap_targets:
            populated = evidence.source_populated.get(target)
            if populated is False:
                index_empty = evidence.index_empty.get(target)
                if index_empty is False:
                    logger.warning(
                        f"[{self.workspace}] The embedding baseline for "
                        f"{target} stays unrecorded: its source holds no data "
                        f"but its vector storage still holds vectors, and "
                        f"nothing can vouch for the model they were written "
                        f"in. Rebuild them with lightrag-rebuild-vdb or clear "
                        f"the workspace; retried on the next start."
                    )
                    continue
                if index_empty is not True:
                    logger.warning(
                        f"[{self.workspace}] The embedding baseline for "
                        f"{target} stays unrecorded: whether its vector "
                        f"storage is empty could not be established. Retried "
                        f"on the next start."
                    )
                    continue
                origin = BaselineOrigin.EMPTY
            elif populated is True:
                if evidence.probes.get(target) is not True:
                    logger.warning(
                        f"[{self.workspace}] The embedding baseline for "
                        f"{target} stays unrecorded: the adoption probe could "
                        f"not vouch for the stored vectors "
                        f"({evidence.probe_details.get(target) or 'no verdict'}). "
                        f"Retried on the next start."
                    )
                    continue
                origin = BaselineOrigin.PROBE
            else:
                logger.warning(
                    f"[{self.workspace}] The embedding baseline for {target} "
                    f"stays unrecorded: whether its source holds data could not "
                    f"be established. Retried on the next start."
                )
                continue
            candidate = configured_baseline(self.embedding_func, origin=origin)
            if candidate is None:  # pragma: no cover - guarded by the caller
                return
            await claim_embedding_baseline(
                self.configuration_storage,
                workspace=self.workspace,
                target=target,
                candidate=candidate,
                embedding_func=self.embedding_func,
            )

    async def initialize_storages(self):
        """Bring every storage up, in the order the contract fixes.

        Nine steps (``docs/design/ConfigurationStorageContract.md``, *Startup
        sequence*), preceded by the anchor checks (0a-0c: the shared anchor
        lock, a strict read of the anchor, a refusal when it binds another
        backend type): the configuration storage first, then its identity
        verified against the anchor or bound (1b); a strict read of this
        workspace's three embedding baselines; a PRECHECK that refuses on a
        recorded mismatch BEFORE any vector storage initializes; the business
        storages, with a reverse-order rollback if one of them fails; the
        ``INITIALIZED`` mark; the coverage gate and the entity adoption probe;
        the baselines that were absent; a flush of the configuration storage.

        Rules a caller can rely on:

        * ``INITIALIZED`` means the resources exist and ``finalize_storages()``
          must release them -- NOT that the checks passed. A successful return
          is what means the instance may serve.
        * A failure before ``INITIALIZED`` releases everything it opened and
          leaves the status ``CREATED``.
        * Every failure FROM STEP 1 ON is sticky, cancellation included: this
          method re-raises it on every later call rather than early-returning
          as initialized or re-running the steps on storages a rollback has
          closed. Retry with a new instance. The preamble above step 1 --
          binding the loop, the default workspace, ``pipeline_status``, the
          anchor checks 0a-0c and the directory claim -- is
          deliberately outside that: it opens nothing and moves no status, so
          a failure there leaves the instance exactly as it was and the next
          call re-runs every step for real. Making it sticky would kill an
          instance over a transient shared-storage failure and buy nothing.
        """
        # Sticky. The storages below really are up -- which is why the status
        # says so, and why finalize_storages() can tear them down -- but a
        # verdict was NEGATIVE (or a claim or flush failed), and nothing about
        # calling this again changes that. Without this, a retry would take
        # the `status != CREATED` early return and come back successful
        # WITHOUT re-running anything, turning a fail-closed gate into a
        # one-shot one.
        if self._startup_refusal is not None:
            raise self._startup_refusal
        if self._storages_status != StoragesStatus.CREATED:
            return

        # Record the loop the storages (and their shared_storage locks) bind
        # to, so the synchronous wrappers can fail fast if later driven from a
        # different loop (run_in_executor / a loop on another thread).
        self._owning_loop = asyncio.get_running_loop()

        # Set the first initialized workspace will set the default workspace
        # Allows namespace operation without specifying workspace for backward compatibility
        default_workspace = get_default_workspace()
        if default_workspace is None:
            set_default_workspace(self.workspace)
        elif default_workspace != self.workspace:
            logger.info(
                f"Creating LightRAG instance with workspace='{self.workspace}' "
                f"while default workspace is set to '{default_workspace}'"
            )

        # Auto-initialize pipeline_status for this workspace
        from lightrag.kg.shared_storage import initialize_pipeline_status

        await initialize_pipeline_status(workspace=self.workspace)

        # Steps 0a-0c: the anchor lock (shared), a strict read of the anchor,
        # and the backend-type check -- all before the configuration storage
        # opens, so a KV change that moved the configuration's candidate
        # backend is refused with nothing initialized, no baseline written
        # and the anchor untouched. They open nothing, so a failure here is
        # an ordinary, non-sticky one that hands the lock back. See *The
        # anchor and the container identity* in
        # docs/design/ConfigurationStorageContract.md.
        acquire_anchor_lock_shared(self._anchor_working_dir)
        self._holds_anchor_lock = True
        try:
            preflight_configuration_anchor(
                working_dir=self._anchor_working_dir,
                backend=self.config_storage,
                container=self._configuration_container(),
            )
        except BaseException:
            self._release_anchor_lock()
            raise

        # Claim this workspace's JSON CONFIGURATION DIRECTORY when the
        # configuration storage is file-backed, and only then. Such a storage
        # shares its in-memory copy inside ONE process tree and publishes by
        # rewriting the whole file, so a second server on the same workspace
        # would overwrite this one's baselines with neither able to see it
        # happen -- losing the recorded decisions they existed to enforce.
        #
        # The claim follows the snapshot: servers on different workspaces
        # claim different files and run side by side, and a second server on
        # the same workspace is refused here. What this deliberately does NOT
        # do is refuse a deployment whose business data is file-backed while
        # its configuration is not: see the residue in working_dir_lock.py.
        self._holds_working_dir = uses_working_dir(
            type(self.configuration_storage).__name__
        )
        if self._holds_working_dir:
            try:
                acquire_working_dir_lock(self.config_dir)
            except BaseException as e:
                # Before step 1, so nothing is open yet and nothing is sticky:
                # a refusal here leaves the instance exactly as it was.
                self._holds_working_dir = False
                self._release_anchor_lock()
                raise e

        # From here until INITIALIZED, `started` is the list of what must be
        # released if a step fails. A storage is appended BEFORE its
        # initialize() runs: one that raises may already have allocated, and
        # the rollback owes it a finalize() too.
        started: list[tuple[str, Any]] = []
        baselines_apply = self._embedding_baselines_apply()
        bootstrap_targets: list[str] = []
        try:
            # Step 1. The configuration storage, before anything that depends
            # on what it records.
            started.append(("configuration_storage", self.configuration_storage))
            await self.configuration_storage.initialize()

            # Step 1b. The container's identity against the anchor -- or, with
            # no anchor, the bind that creates one. Before any baseline is
            # read: a baseline read from the wrong container is worse than
            # none. Sticky and rolled back like a step-2 failure.
            await bind_configuration_identity(
                self.configuration_storage,
                working_dir=self._anchor_working_dir,
                backend=self.config_storage,
                container=self._configuration_container(),
                workspace=self.workspace,
            )

            # Steps 2 and 3. Strict-read the three baselines and compare the
            # ones that exist. A mismatch refuses HERE, before any vector
            # storage initializes -- ahead of the legacy-container migration
            # Milvus, Qdrant and PostgreSQL run inside initialize(). A read
            # that could not complete is a startup failure, never "absent".
            if baselines_apply:
                recorded = await read_embedding_baselines(
                    self.configuration_storage, self.workspace
                )
                bootstrap_targets = precheck_embedding_baselines(
                    recorded, self.embedding_func, workspace=self.workspace
                )
                # A separately selected configuration backend is a new way to
                # point a running deployment at an empty store, and an empty
                # store reads exactly like a first start. Announced, not
                # enforced -- the protection stays where it already is: an
                # absent baseline is established only on positive evidence.
                warn_about_unrecorded_baselines(
                    bootstrap_targets,
                    workspace=self.workspace,
                    container=self._configuration_container(),
                )
            else:
                bootstrap_targets = []

            # Step 4. The business storages, one at a time to prevent
            # deadlock.
            for name, storage in self._business_storages():
                if storage:
                    started.append((name, storage))
                    await storage.initialize()

            # After initialize(), so a backend that derives capabilities during
            # startup (Redis builds its status/source indexes there) is judged on
            # what it can actually do. Raises only under require=True.
            enforce_strict_storage_capabilities(
                self.doc_status,
                require=bool(self.pipeline_require_strict_storage_reads),
            )
        except BaseException as failure:
            # Nothing above is covered by finalize_storages() -- the status
            # is still CREATED -- so release it here, in reverse order, the
            # configuration storage last. The original exception propagates;
            # a teardown failure is logged and never replaces it. Sticky too:
            # not every backend's finalize() is safe to undo (OpenSearch's
            # flushes its pending buffer ahead of its own client guard), so a
            # retry on this object could neither succeed honestly nor re-run
            # from step 1. A new instance is the retry.
            self._retain_startup_failure(failure)
            await self._release_after_early_failure(started)
            raise

        # Step 5. Marked INITIALIZED before the checks, not after. Every
        # storage above has completed initialize(), so they hold clients,
        # pools and locks -- and finalize_storages() skips the whole teardown
        # unless the status says so. A caller that catches a refusal below
        # (to report it, or to run a rebuild) would otherwise leak every one
        # of them, and a retry on the same object would initialize them
        # twice.
        self._storages_status = StoragesStatus.INITIALIZED

        try:
            # Step 6. The two checks no single storage can make for itself: a
            # vector storage holding nothing while the data it INDEXES is not
            # empty (an index that does not cover its source -- never built,
            # lost, half rebuilt, or replaced by an empty container after a
            # model change on a backend that names its container after the
            # model), and an unmarked container that has to be adopted before
            # its silence can end. Deliberately NOT in a backend's
            # initialize(): the first takes a source storage and its index
            # together, and `lightrag-rebuild-vdb` drives the storages
            # directly, so the tool that FIXES these conditions is never
            # blocked by them. See docs/design/VectorSpaceProvenance.md.
            evidence = StartupEvidence()
            if (
                self.entities_vdb is not None
                and self.chunk_entity_relation_graph is not None
            ):
                evidence = await check_vector_space_at_startup(
                    graph=self.chunk_entity_relation_graph,
                    entities_vdb=self.entities_vdb,
                    relationships_vdb=self.relationships_vdb,
                    chunks_vdb=self.chunks_vdb,
                    text_chunks=self.text_chunks,
                    doc_status=self.doc_status,
                    embedding_func=self.embedding_func,
                    expect_empty_vector_storage=self.rebuilding_vector_storage,
                    # The absent baselines. A probe's verdict is the only
                    # evidence one can be established on, whatever the
                    # container's own marker says -- one probe per absent
                    # target -- and their sources are read strictly, which
                    # the targets already recorded neither need nor pay for.
                    baseline_targets=bootstrap_targets,
                )

            # Steps 7 and 8. Claim the baselines that were absent, then flush
            # the configuration storage so the claims are durable before this
            # returns.
            if baselines_apply and bootstrap_targets:
                await self._establish_embedding_baselines(bootstrap_targets, evidence)
            # Through the store's own flush, not index_done_callback()
            # directly: each claim above already flushed inside its lock, so
            # this one is the guard that nothing is left buffered when startup
            # returns -- and a raise from it must not be read as a failed write
            # when the buffer is empty (the commit landed and only the refresh
            # after it failed). See *A flush that retained anything is a failed
            # flush here* in docs/design/ConfigurationStorageContract.md.
            await flush_configuration_storage(
                self.configuration_storage, "the startup claims"
            )
        except BaseException as failure:
            # Sticky (see the top of this method), cancellation included: a
            # CancelledError here leaves the status INITIALIZED with the checks
            # never completed, and only a retained failure keeps the next call
            # from early-returning as ready. The storages stay up so the
            # caller can finalize them.
            self._retain_startup_failure(failure)
            raise
        logger.debug("All storage types initialized")

    def _get_parse_native_executor(self) -> ThreadPoolExecutor:
        """Lazily build the per-instance native-parser thread pool.

        Owned by the rag instance (NOT the parser): parser objects are
        registry-cached singletons shared across instances, the pool size
        tracks this instance's ``max_parallel_parse_native``, and only the
        instance has a shutdown point (``finalize_storages``). Pool size
        equals the parse worker count, so at most one extract per worker —
        the pool itself never queues.
        """
        if self._parser_executor is None:
            self._parser_executor = ThreadPoolExecutor(
                max_workers=max(1, int(self.max_parallel_parse_native)),
                thread_name_prefix="parse-native",
            )
        return self._parser_executor

    def _shutdown_parser_executor(self) -> None:
        """Tear down the parser pool (idempotent; called by finalize).

        Order matters: set the CURRENT shutdown event first so any bridge
        blocked on an LLM wait exits within one poll interval, then shut the
        executor down without waiting (``cancel_futures`` only cancels
        not-yet-started work; running extracts exit via the event). A fresh
        event replaces the old one so a later re-initialize + parse does not
        observe a stale set event — in-flight bridges keep their reference
        to the old (set) event.
        """
        self._parser_shutdown_event.set()
        executor = self._parser_executor
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            self._parser_executor = None
        self._parser_shutdown_event = threading.Event()

    async def _commit_cache_pair_before_finalize(self) -> None:
        """Commit text_chunks then llm_response_cache, ordered, before teardown.

        ``strict_references``, and this is the only caller that passes it: the
        ordering has to withhold the cache when the chunk commit merely
        RETURNED with operations still buffered, not only when it failed. The
        gate before the cache's own finalize cannot cover that -- it runs after
        this pair, and a row this pair published is already on disk where no
        quarantine can reach it.

        Best effort: a shutdown must not raise over a commit, and a failure
        here is already recorded on the instance by ``_flush_storages`` --
        ``_quarantine_cache_before_finalize`` reads that record next.
        """
        pair = [
            inst
            for inst in (self.text_chunks, self.llm_response_cache)
            if inst is not None
        ]
        if len(pair) < 2:
            return
        try:
            await self._flush_storages(pair, strict_references=True)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Ordered cache commit before finalize failed: {e}")

    async def _quarantine_cache_before_finalize(
        self, *, chunks_finalize_failed: bool
    ) -> None:
        """Discard extract cache rows the references can no longer reach.

        Runs immediately before ``llm_response_cache.finalize()``, which on a
        deferred backend flushes the buffer and thereby publishes the whole
        namespace. The process is exiting, so there is no next run to publish
        the references afterwards: a row published here whose reference is not
        on disk is orphaned permanently.

        Not raising and not skipping the finalize itself: ``finalize`` also
        releases the backend's client, and skipping it would leak a connection
        on every backend that does not need this gate at all.

        The gate does NOT close on a snapshot backend, where the discard is a
        base-class no-op. That residue is recorded in *LLM extraction cache
        reachability*, ``docs/design/PurgeRecoveryContract.md``.
        """
        if self.llm_response_cache is None or self.text_chunks is None:
            return
        reason: str | None = None
        if chunks_finalize_failed:
            reason = "text_chunks.finalize() failed"
        elif self._chunk_reference_commit_failed:
            reason = "a chunk-reference commit failed earlier in this process"
        else:
            try:
                if await cast(
                    StorageNameSpace, self.text_chunks
                ).has_pending_index_ops():
                    reason = "text_chunks operations are still buffered"
            except Exception as e:
                logger.error(f"Failed to inspect pending chunk operations: {e}")
        if reason is None:
            return
        try:
            dropped = await cast(
                StorageNameSpace, self.llm_response_cache
            ).drop_pending_upserts(cache_types=set(_REFERENCE_CARRYING_CACHE_TYPES))
        except Exception as e:
            logger.error(f"Failed to quarantine LLM cache rows before finalize: {e}")
            return
        if dropped is not None:
            # 0 here is the ordinary case: the ordered pair above already
            # quarantined them when its chunk half failed.
            logger.error(
                f"Chunk references are not on disk at shutdown ({reason}); "
                f"{dropped} buffered extract cache rows were discarded before the "
                "final cache flush, and none is left unreachable. They are "
                "recomputed on the next run"
            )
        else:
            logger.error(
                f"Chunk references are not on disk at shutdown ({reason}) and this "
                "backend cannot discard the buffered extract cache rows separately. "
                "The final cache flush may publish rows whose owning chunk rows never "
                "reached disk; the process is exiting, so nothing will heal them. "
                "Deleting the affected documents will not reclaim those cache rows"
            )

    async def finalize_storages(self):
        """Asynchronously finalize the storages with improved error handling.

        Commits the ``text_chunks`` -> ``llm_response_cache`` pair BEFORE the
        finalize loop, and gates the cache's own finalize on the references
        having landed. Finalize is the one commit site with no next run to
        heal a mistake, and it is not otherwise ordered: the loop swallows a
        failure and carries on, and several backends flush inside
        ``finalize()``. On the default backend the loop alone is not even a
        failure path -- ``JsonKVStorage.finalize`` flushes ``*_cache``
        namespaces and nothing else, so a dirty ``text_chunks`` is never
        written while the cache publishes in full. See *LLM extraction cache
        reachability* in ``docs/design/PurgeRecoveryContract.md``, whose
        residue table records what this still cannot close.

        Cancellation-safe by construction: the queue drains stay
        interruptible, but the storage teardown runs as a shielded task that
        is drained to completion, and the working-directory claim is handed
        back only after it. A cancellation is re-raised once that is done.
        """
        self._shutdown_parser_executor()
        # The model queues own long-lived worker and health-check tasks, so
        # all of them are shut down here: closing an asyncio.run()/manual loop
        # after finalize would otherwise leave their queue.get() coroutines
        # pending on the destroyed event loop. They are shut down in two
        # steps around the storages, because the dependency runs both ways:
        # the LLM queues drain while the response cache is still usable, and
        # the embedding queue stays open until the vector storages have
        # flushed, since that flush embeds first.
        #
        # The embedding shutdown is deliberately NOT in a ``finally``. It is
        # permanent -- a closed wrapper rejects every later call -- so running
        # it after an interrupted finalize would make the retry's vector
        # flush fail and drop the buffered vectors while the storages are
        # still marked FINALIZED. A finalize whose storage teardown raises
        # therefore leaves the embedding queue open for the retry. Accepted
        # residue: with no retry, its workers stay pending until the event
        # loop closes (no data is lost by that; the unflushed vectors are
        # lost either way).
        #
        # A release-time queue drive still running at shutdown is
        # cancelled, not awaited: its auto-rescan flag stays armed in the
        # mailbox for the next run to honour.
        cancelled: asyncio.CancelledError | None = None
        try:
            try:
                await self._cancel_admin_release_drives()
                await self._shutdown_llm_and_rerank_queues()
            except asyncio.CancelledError as exc:
                # Absorbed HERE and re-raised at the end, rather than left to
                # propagate: draining an LLM queue waits on whatever is in
                # flight, so a shutdown timeout escalating to a cancel lands
                # in these two awaits more often than anywhere else -- and
                # letting it out would skip the storage teardown below while
                # the ``finally`` still hands back the directory claim. That
                # is the one combination the claim exists to prevent: another
                # server takes the directory while this process still holds
                # shared-namespace holds and unflushed writes. The drains stay
                # interruptible (a wedged queue must not wedge the shutdown);
                # what follows them does not.
                cancelled = exc
                logger.error(
                    f"[{self.workspace}] Cancelled while draining the queues at "
                    f"shutdown; the storages are released before the "
                    f"cancellation is re-raised"
                )
            # Shielded and drained to completion, for the same reason: once
            # the storage teardown has begun, no cancellation may leave it
            # half-done with the directory claim already handed back. Every
            # await below -- the cache-pair commit, each storage's finalize --
            # would otherwise be its own exit.
            teardown = asyncio.ensure_future(self._finalize_storages_impl())
            while not teardown.done():
                try:
                    await asyncio.shield(teardown)
                except asyncio.CancelledError as exc:
                    if cancelled is None:
                        cancelled = exc
            # Re-raises a teardown failure, which skips the embedding
            # shutdown below and leaves the queue open for the retry.
            teardown.result()
            # Reached only once every storage has been released, so the
            # vector flushes that embed have already run. Interruptible like
            # the LLM drains: a cancel here loses nothing but the queue
            # workers, which the loop's close reaps.
            try:
                await self._shutdown_embedding_queue()
            except asyncio.CancelledError as exc:
                if cancelled is None:
                    cancelled = exc
        finally:
            # Last, and in a ``finally``: the claim outlives every storage,
            # and it is the one release nothing else can perform -- a retry
            # returns early on the status, so a claim left held by a process
            # on its way out refuses the next server for nothing. Reached
            # only once the teardown task above has completed, so the
            # directory is never handed to another server while this one
            # still holds shared-namespace holds or unflushed writes.
            if self._holds_working_dir:
                self._holds_working_dir = False
                release_working_dir_lock(self.config_dir)
            self._release_anchor_lock()
        if cancelled is not None:
            raise cancelled

    async def _finalize_storages_impl(self) -> None:
        """Release every storage, in order, absorbing each failure.

        Runs as its own task that ``finalize_storages`` shields and drains, so
        a cancellation delivered to the caller cannot stop it part-way. Sets
        ``FINALIZED`` only once every release has been attempted. Only
        ``finalize_storages`` may call this: it relies on the LLM queues
        being drained already and on the embedding queue still being open.
        """
        if self._storages_status == StoragesStatus.INITIALIZED:
            await self._commit_cache_pair_before_finalize()
            storages = [
                ("full_docs", self.full_docs),
                ("text_chunks", self.text_chunks),
                ("full_entities", self.full_entities),
                ("full_relations", self.full_relations),
                ("entity_chunks", self.entity_chunks),
                ("relation_chunks", self.relation_chunks),
                ("chunk_kg_refs", self.chunk_kg_refs),
                ("entities_vdb", self.entities_vdb),
                ("relationships_vdb", self.relationships_vdb),
                ("chunks_vdb", self.chunks_vdb),
                ("chunk_entity_relation_graph", self.chunk_entity_relation_graph),
                ("llm_response_cache", self.llm_response_cache),
                ("doc_status", self.doc_status),
                # Initialized first, released last: a business storage's
                # final flush may still want it open. Exactly once -- the
                # early-failure rollback only runs while the status is
                # CREATED, which never reaches this branch.
                ("configuration_storage", self.configuration_storage),
            ]

            # Finalize each storage individually to ensure one failure doesn't prevent others from closing
            successful_finalizations = []
            failed_finalizations = []

            for storage_name, storage in storages:
                if storage:
                    try:
                        if storage is self.llm_response_cache:
                            await self._quarantine_cache_before_finalize(
                                chunks_finalize_failed=(
                                    "text_chunks" in failed_finalizations
                                )
                            )
                        await storage.finalize()
                        successful_finalizations.append(storage_name)
                        logger.debug(f"Successfully finalized {storage_name}")
                    except asyncio.CancelledError:
                        # Reachable only from inside the release itself --
                        # this task is shielded, so the caller's cancel does
                        # not arrive here. Absorbed either way: a cancel must
                        # not abandon every storage after this one, and an
                        # unfinalized file-backed storage keeps its hold on
                        # the shared namespace, so the next server would be
                        # refused by a process that was already shutting down.
                        logger.error(
                            f"Cancelled while finalizing {storage_name}; "
                            f"the remaining storages are still released"
                        )
                        failed_finalizations.append(storage_name)
                    except Exception as e:
                        error_msg = f"Failed to finalize {storage_name}: {e}"
                        logger.error(error_msg)
                        failed_finalizations.append(storage_name)

            # Log summary of finalization results
            if successful_finalizations:
                logger.info(
                    f"Successfully finalized {len(successful_finalizations)} storages"
                )

            if failed_finalizations:
                logger.error(
                    f"Failed to finalize {len(failed_finalizations)} storages: {', '.join(failed_finalizations)}"
                )
            else:
                logger.debug("All storages finalized successfully")

            self._storages_status = StoragesStatus.FINALIZED

    async def get_graph_labels(self):
        text = await self.chunk_entity_relation_graph.get_all_labels()
        return text

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int = None,
    ) -> KnowledgeGraph:
        """Get knowledge graph for a given label

        Args:
            node_label (str): Label to get knowledge graph for
            max_depth (int): Maximum depth of graph
            max_nodes (int, optional): Maximum number of nodes to return. Defaults to self.max_graph_nodes.

        Returns:
            KnowledgeGraph: Knowledge graph containing nodes and edges
        """
        # Use self.max_graph_nodes as default if max_nodes is None
        if max_nodes is None:
            max_nodes = self.max_graph_nodes
        else:
            # Limit max_nodes to not exceed self.max_graph_nodes
            max_nodes = min(max_nodes, self.max_graph_nodes)

        return await self.chunk_entity_relation_graph.get_knowledge_graph(
            node_label, max_depth, max_nodes
        )

    async def aget_document_graph(self, doc_id: str) -> DocumentGraph | None:
        """List the entities and relations one document contributed, by name.

        Read-only, and a point-in-time snapshot (reads are not locked against
        a running pipeline). Each object the document's ``full_entities`` /
        ``full_relations`` rows name is reported once: ``exclusive_*`` (what
        deleting the document removes), ``shared_*`` (what it keeps) or
        ``missing_*`` (no longer in the graph). Edges the rows do not name but
        deletion removes with an exclusive endpoint are in
        ``removed_with_endpoint_relations``. The known gap against deletion is
        in ``docs/LightRAG-API-Server.md``.

        Returns:
            A :class:`DocumentGraph`, or ``None`` when ``doc_id`` is unknown.

        Raises:
            DocumentGraphTooLargeError: the anchors name more objects than
                ``DOCUMENT_GRAPH_MAX_OBJECTS`` (nothing is read from the
                graph), or do once the edges removed with an endpoint are
                counted too.
        """
        from lightrag.utils_graph import get_document_graph

        return await get_document_graph(
            doc_id=doc_id,
            surviving_endpoint_chunks=self._surviving_endpoint_chunks,
            doc_status_storage=self.doc_status,
            full_entities_storage=self.full_entities,
            full_relations_storage=self.full_relations,
            entity_chunks_storage=self.entity_chunks,
            relation_chunks_storage=self.relation_chunks,
            chunk_entity_relation_graph=self.chunk_entity_relation_graph,
        )

    def get_document_graph(self, doc_id: str) -> DocumentGraph | None:
        """Sync wrapper of :meth:`aget_document_graph`."""
        return _run_sync(
            lambda: self.aget_document_graph(doc_id),
            sync_name="get_document_graph",
            async_name="aget_document_graph",
            owning_loop=self._owning_loop,
        )

    def insert(
        self,
        input: str | list[str],
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        ids: str | list[str] | None = None,
        file_paths: str | list[str] | None = None,
        track_id: str | None = None,
    ) -> str:
        """Sync Insert documents with checkpoint support

        Args:
            input: Single document string or list of document strings
            split_by_character: if split_by_character is not None, split the string by character, if chunk longer than
            chunk_token_size, it will be split again by token size.
            split_by_character_only: if split_by_character_only is True, split the string by character only, when
            split_by_character is None, this parameter is ignored.
            ids: single string of the document ID or list of unique document IDs, if not provided, MD5 hash IDs will be generated
            file_paths: single string of the file path or list of file paths, used for citation
            track_id: tracking ID for monitoring processing status, if not provided, will be generated

        Returns:
            str: tracking ID for monitoring processing status
        """
        return _run_sync(
            lambda: self.ainsert(
                input,
                split_by_character,
                split_by_character_only,
                ids,
                file_paths,
                track_id,
            ),
            sync_name="insert",
            async_name="ainsert",
            owning_loop=self._owning_loop,
        )

    async def ainsert(
        self,
        input: str | list[str],
        split_by_character: str | None = None,
        split_by_character_only: bool = False,
        ids: str | list[str] | None = None,
        file_paths: str | list[str] | None = None,
        track_id: str | None = None,
    ) -> str:
        """Async insert documents with checkpoint support (fixed-token chunking only).

        SDK convenience entry point. It **always** chunks with the fixed-token
        (F) strategy: ``process_options`` is intentionally not passed, so the
        document runs the F chunker. ``split_by_character`` /
        ``split_by_character_only`` are F-strategy runtime args; the rest of
        the F config (``chunk_token_size`` / ``chunk_overlap_token_size``,
        seeded from ``CHUNK_F_SIZE`` / ``CHUNK_SIZE`` etc.) comes from
        ``addon_params['chunker']['fixed_token']``. ``ainsert`` cannot select
        the recursive-character (R), semantic-vector (V), or paragraph-semantic
        (P) strategies.

        The LightRAG **server / REST API does not call this method** — it
        ingests via :meth:`apipeline_enqueue_documents` +
        :meth:`apipeline_process_enqueue_documents` with a per-document
        ``process_options`` selector, which is how F/R/V/P/C are chosen there.
        To use R/V/P/C (or pass an explicit per-document ``chunk_options``) from
        the SDK, call those two methods directly with ``process_options=…``
        instead of ``ainsert``.

        Args:
            input: Single document string or list of document strings
            split_by_character: if split_by_character is not None, split the string by character, if chunk longer than
            chunk_token_size, it will be split again by token size.
            split_by_character_only: if split_by_character_only is True, split the string by character only, when
            split_by_character is None, this parameter is ignored.
            ids: list of unique document IDs, if not provided, MD5 hash IDs will be generated
            file_paths: list of file paths corresponding to each document, used for citation
            track_id: tracking ID for monitoring processing status, if not provided, will be generated

        Returns:
            str: tracking ID for monitoring processing status
        """
        # Generate track_id if not provided
        if track_id is None:
            track_id = generate_track_id("insert")

        # Capture the F-strategy runtime args into a chunk_options
        # snapshot before enqueue so they become a per-document
        # setting.  ``apipeline_enqueue_documents`` itself doesn't take
        # split args — chunk_options is the canonical chunker-config
        # carrier; runtime split args are an ainsert-only concern.
        from lightrag.parser.routing import resolve_chunk_options

        chunk_opts = resolve_chunk_options(
            self.addon_params,
            split_by_character=split_by_character,
            split_by_character_only=split_by_character_only,
        )
        await self.apipeline_enqueue_documents(
            input,
            ids,
            file_paths,
            track_id,
            chunk_options=chunk_opts,
        )
        await self.apipeline_process_enqueue_documents()

        return track_id

    # TODO: deprecated, use insert instead
    def insert_custom_chunks(
        self,
        full_text: str,
        text_chunks: list[str],
        doc_id: str | list[str] | None = None,
    ) -> None:
        _run_sync(
            lambda: self.ainsert_custom_chunks(full_text, text_chunks, doc_id),
            sync_name="insert_custom_chunks",
            async_name="ainsert_custom_chunks",
            owning_loop=self._owning_loop,
        )

    # TODO: deprecated, use ainsert instead
    async def ainsert_custom_chunks(
        self, full_text: str, text_chunks: list[str], doc_id: str | None = None
    ) -> None:
        """Insert caller-chunked content as a journaled, recoverable operation.

        Custom-chunk operation semantics — one invocation is one incremental
        operation with a durable journal in ``doc_status.metadata``:

        - Target document absent → **create** mode: the document is created
          with full doc_status bookkeeping (the legacy behavior of this
          deprecated API, now crash-discoverable).
        - Target document ``PROCESSED`` and created by this method → **patch**
          mode: the chunks are added to the document; recovery anchors and
          ``chunks_list`` are unioned at commit, never overwritten. A document
          that came in through the file pipeline (or a legacy row without the
          ``custom_chunks`` marker) is refused: its source file, not the
          index, is its source of truth.
        - Target document carrying a journal for the SAME operation (same
          doc + same chunk set) → resume/roll-forward; for a DIFFERENT
          operation → rejected until the original is retried or rolled back
          by scan.
        - Target document in any other state → rejected.

        Identity is deterministic and document-scoped: chunk ids hash
        ``(doc_id, chunk_content)`` and the operation id hashes the ordered
        chunk-id set, so repeating the same logical input is idempotent
        (committed → no-op; failed → resume).

        On failure/cancellation after the journal is durable the document is
        marked ``FAILED`` with the journal (and any staged data) retained —
        the same call can be retried by the SDK caller, and ``/documents/scan``
        can roll the operation back. Partial work is never blind-flushed.

        The document's ``full_docs`` row is self-describing: ``content`` holds
        the caller's chunks joined by ``CUSTOM_CHUNK_SEPARATOR`` (create writes
        it, a committed patch or a rollback rewrites it from the document's
        chunks), with ``parse_format`` set to
        ``custom_chunks`` and ``chunk_options`` naming the fixed-token
        split that reproduces the chunks exactly. ``full_text`` only derives
        the default ``doc_id``; chunk text containing the separator raises
        ``ValueError``.

        Caller boundaries are preserved: when the embedding function declares a
        positive ``max_token_size``, a chunk over it raises
        ``ChunkTokenLimitExceededError`` before busy is reserved or anything is
        written, instead of being split or truncated. ``chunk_token_size`` is
        not a bound here. A retry is checked again under the current limit, so
        if the limit was lowered after a failed operation its retry is refused
        and the journal stays for ``/documents/scan`` to roll back.
        """
        # Owner token for the busy reservation, generated before any await so the
        # finally always holds it and can release the slot by owner (even if the
        # acquire is cancelled at the lock exit).
        token = uuid.uuid4().hex
        busy_acquired = False
        pipeline_status = None
        pipeline_status_lock = None
        # Set when the operation fails after acquiring busy: the finally then
        # discards partial buffers instead of flushing them
        # (failure finalization must not persist partial work).
        op_failed = False
        # Set once the operation starts writing; read at the exit, after the
        # flush. A dedup no-op returns before it and changes nothing.
        corpus_version_due = False
        try:
            # Clean input text without decoding literal HTML escapes (same
            # cleanup as apipeline_enqueue_documents). Ids hash the cleaned
            # text, so for text containing entities an operation journaled by a
            # release that still decoded them is not this one: retried with the
            # same doc_id it is refused as a DIFFERENT operation until
            # /documents/scan rolls the old journal back; without a doc_id it
            # targets a new document key instead.
            full_text = strip_control_characters(full_text).strip()
            text_chunks = [
                strip_control_characters(chunk).strip() for chunk in text_chunks
            ]
            file_path = normalize_document_file_path("")
            # The separator joins the chunks in full_docs.content, so a chunk
            # that contains it could not be split back out. Rejected before
            # anything is reserved or written; escaping it would defeat the
            # point of storing the segmentation.
            if any(CUSTOM_CHUNK_SEPARATOR in chunk for chunk in text_chunks):
                raise ValueError(
                    f"Custom chunk text must not contain the reserved "
                    f"separator {CUSTOM_CHUNK_SEPARATOR!r}."
                )

            # Process cleaned texts
            if doc_id is None:
                doc_key = compute_mdhash_id(full_text, prefix="doc-")
            else:
                doc_key = doc_id

            # Deterministic, document-scoped identity: chunk ids hash
            # (doc_key, content) — length-prefixed, see make_custom_chunk_id —
            # so identical text in two documents never shares a chunk row (a
            # shared row's full_doc_id would be clobbered, and rollback could
            # delete another document's chunk). The operation id hashes the
            # ordered chunk-id set so the same logical input is the same
            # operation across retries.
            chunk_entries: list[tuple[str, str, str]] = []
            seen_chunk_ids: set[str] = set()
            for chunk_text in text_chunks:
                if not chunk_text:
                    continue
                chunk_id = make_custom_chunk_id(doc_key, chunk_text)
                if chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(chunk_id)
                chunk_entries.append(
                    (chunk_id, chunk_text, compute_text_content_hash(chunk_text))
                )
            if not chunk_entries:
                logger.warning("No non-empty custom chunks to insert.")
                return

            # Validate the entire input before reserving busy or writing a
            # journal. The bound is the embedding limit only, the same hard
            # bound the file pipeline enforces before embedding:
            # ``chunk_token_size`` is advisory there (R/V chunkers may exceed
            # it), so it must not reject caller-defined chunks here. Encoding
            # stays off the event loop, bounded by the shared chunking
            # executor; the counts are reused for the staged payloads.
            embedding_token_limit = self.embedding_token_limit
            if embedding_token_limit is not None and embedding_token_limit <= 0:
                embedding_token_limit = None
            embedding = self.embedding_func
            count_embedding_tokens = (
                embedding.count_tokens
                if embedding is not None
                and (
                    embedding.tokenizer is not self.tokenizer
                    or embedding.document_prefix
                )
                else None
            )

            def _count_chunk_tokens() -> dict[str, int]:
                counts = {}
                for chunk_id, content, _ in chunk_entries:
                    count = len(self.tokenizer.encode(content))
                    if embedding_token_limit is not None:
                        embedding_count = (
                            count_embedding_tokens(content)
                            if count_embedding_tokens is not None
                            else count
                        )
                        if embedding_count > embedding_token_limit:
                            raise ChunkTokenLimitExceededError(
                                embedding_count,
                                embedding_token_limit,
                                chunk_preview=content,
                                limit_name="the embedding token limit",
                            )
                        if embedding is not None:
                            embedding.check_limit_risk(embedding_count)
                    counts[chunk_id] = count
                return counts

            chunk_token_counts = await run_in_chunking_executor(_count_chunk_tokens)
            operation_id = make_custom_chunk_operation_id(
                doc_key, [cid for cid, _, _ in chunk_entries]
            )

            # pipeline_status/lock are already initialized by
            # initialize_storages() (which is idempotent), so fetch the existing
            # shared state rather than re-initializing it here.
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=self.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=self.workspace
            )

            # Reserve the pipeline busy slot before doing any extraction/merge.
            # This path now writes the KG (Stage 3), so it must be mutually
            # exclusive with the processing loop, destructive ops, and another
            # custom-chunks insert — the single-writer contract the file
            # pipeline enforces via ``busy``. Entity-keyed locks already keep
            # the graph data consistent under concurrency, but without this a
            # second merger would still run: LLM concurrency doubles past
            # ``llm_model_max_async``, ``pipeline_status`` misreports idle, and
            # the shared ``cancellation_requested`` flag cross-cancels. Reject
            # (rather than queue) when the slot is taken, mirroring
            # ``_acquire_destructive_busy``; ``destructive_busy`` implies
            # ``busy`` so a running clear/delete is covered too.
            # Pre-arm owner-checked cleanup before acquire so cancellation at the
            # helper's lock exit cannot leak the slot.
            busy_acquired = True
            reservation = await acquire_reservation(
                pipeline_status,
                pipeline_status_lock,
                owner_key="busy_owner",
                owner=token,
                owner_kind="custom_chunks",
                flags={
                    "busy": True,
                    "operation_record": {
                        "kind": "custom_chunks",
                        "doc_id": doc_key,
                    },
                    "job_name": "Custom chunks insert",
                    "job_start": datetime.now(timezone.utc).isoformat(),
                    "latest_message": "Inserting custom chunks",
                    "cancellation_requested": False,
                    "cancellation_reason": None,
                    "cancellation_detail": None,
                },
                reject_when=(
                    (
                        "busy",
                        "Pipeline is busy with another operation; "
                        "ainsert_custom_chunks cannot run concurrently. Wait for "
                        "it to finish and retry.",
                    ),
                    (
                        "scanning",
                        "A document scan is in progress; ainsert_custom_chunks "
                        "cannot run concurrently. Wait for the scan to finish and "
                        "retry.",
                    ),
                ),
            )
            if not reservation.acquired:
                busy_acquired = False
                raise RuntimeError(reservation.message)

            # Per-document keyed lock: only one custom-chunk operation may be
            # active for a document (the purge-recovery contract). The busy reservation
            # already serializes writers globally; the keyed lock preserves
            # correctness if that global policy is ever relaxed.
            doc_lock_namespace = (
                f"{self.workspace}:DocPatch" if self.workspace else "DocPatch"
            )
            async with get_storage_keyed_lock(
                [doc_key], namespace=doc_lock_namespace, enable_logging=False
            ):
                # ---- Resolve operation mode under the reservation ----
                existing_row = await self.doc_status.get_by_id(doc_key)
                existing_journal = doc_status_custom_chunk_patch(existing_row)

                def _row_status_text(row: dict | None) -> str:
                    raw = (row or {}).get("status")
                    return raw.value if isinstance(raw, DocStatus) else str(raw or "")

                resume = False
                if _row_status_text(existing_row) == DocStatus.DELETING.value:
                    raise RuntimeError(
                        f"Document {doc_key} is partially deleted; re-run deletion first."
                    )
                if existing_journal is not None:
                    if existing_journal.get("operation_id") != operation_id:
                        raise RuntimeError(
                            f"Document {doc_key} has an unfinished custom-chunk "
                            f"operation {existing_journal.get('operation_id')}; "
                            "retry that operation with its original input, or "
                            "run /documents/scan to roll it back, before "
                            "submitting a different one."
                        )
                    mode = existing_journal.get("mode") or "patch"
                    resume = True
                elif existing_row is None:
                    mode = "create"
                elif _row_status_text(existing_row) == DocStatus.PROCESSED.value:
                    mode = "patch"
                else:
                    raise RuntimeError(
                        f"Document {doc_key} is in status "
                        f"'{_row_status_text(existing_row)}'; only PROCESSED "
                        "documents (or the document's own unfinished "
                        "operation) can receive a custom-chunk insert."
                    )

                # Patch mode only appends to documents this method created
                # (the caller owns their segmentation). A resume finishes the
                # document's own journaled operation, so it is not re-gated;
                # an operation journaled before the marker existed commits
                # without touching full_docs (base_full_doc is not marked).
                base_full_doc: dict[str, Any] | None = None
                if mode == "patch":
                    base_full_doc = await self.full_docs.get_by_id(doc_key)
                    if not resume and not is_custom_chunk_full_doc(base_full_doc):
                        raise RuntimeError(
                            f"Document {doc_key} was not created by "
                            "ainsert_custom_chunks; custom chunks can only be "
                            "added to documents created by "
                            "ainsert_custom_chunks. For an ingested file, "
                            "replace the source file and re-ingest it instead."
                        )

                if mode == "create" and not resume:
                    # Legacy dedup: a document created by an earlier call (or
                    # an old build without doc_status bookkeeping) is a
                    # committed no-op, mirroring the historical behavior.
                    missing_keys = await self.full_docs.filter_keys({doc_key})
                    if doc_key not in missing_keys:
                        logger.warning("This document is already in the storage.")
                        return

                if mode == "patch":
                    # Committed-content dedup: drop chunks whose content the
                    # base document already owns, so repeating an
                    # already-committed patch (or re-adding base content) is
                    # idempotent instead of double-merging contributions.
                    committed_ids = [
                        cid
                        for cid in ((existing_row or {}).get("chunks_list") or [])
                        if isinstance(cid, str) and cid
                    ]
                    committed_hashes: set[str] = set()
                    if committed_ids:
                        committed_rows = await self.text_chunks.get_by_ids(
                            committed_ids
                        )
                        for row in committed_rows:
                            if isinstance(row, dict) and row.get("content"):
                                committed_hashes.add(
                                    compute_text_content_hash(row["content"])
                                )
                    chunk_entries = [
                        entry
                        for entry in chunk_entries
                        if entry[2] not in committed_hashes
                    ]
                    if not chunk_entries and not resume:
                        logger.warning(
                            "All custom chunks are already committed to this "
                            "document; nothing to patch."
                        )
                        return

                logger.info(
                    f"Custom chunks {mode} for {doc_key}: "
                    f"{len(chunk_entries)} chunk(s), operation {operation_id}"
                    f"{' (resume)' if resume else ''}"
                )

                # ---- Journal first: durable PROCESSING + operation record
                # BEFORE any data store is touched (discoverability before
                # mutation). doc_status backends persist on upsert.
                now_iso = datetime.now(timezone.utc).isoformat()
                # Pre-operation llm_truncation snapshot (None = key absent).
                # Captured on the FIRST attempt, while ``existing_row`` is
                # still the untouched base document; a resume MUST reuse the
                # journaled value instead of re-reading the row, because the
                # failed attempt's terminal write already stamped its own
                # tally there. This snapshot is what the terminal writes merge
                # the operation tally INTO, and what a rollback restores.
                if existing_journal and "prior_llm_truncation" in existing_journal:
                    prior_truncation = existing_journal["prior_llm_truncation"]
                elif mode == "patch":
                    prior_truncation = ((existing_row or {}).get("metadata") or {}).get(
                        LLM_TRUNCATION_METADATA_KEY
                    )
                else:
                    # create: the document is born with this operation, so
                    # there is nothing prior to preserve or restore.
                    prior_truncation = None
                # Truncation accumulated by PREVIOUS attempts of this
                # operation. Truncated extraction responses are never cached,
                # so a resume re-runs those calls and can get a clean sample —
                # but the failed attempt's partial graph mutations stay (the
                # resume is additive, it never purges them). Without this
                # carry, a clean resume's terminal write would merge only
                # snapshot + its own empty tally and silently drop the record
                # of the truncated output still living in the graph. Captured
                # ONCE from the journal as loaded — the applying/FAILED writes
                # below fold the current attempt into the journal copy, and
                # recomputing from that copy would double-count (the merge
                # sums event counts exactly).
                carried_operation_truncation = (existing_journal or {}).get(
                    "operation_llm_truncation"
                )
                journal: dict[str, Any] = {
                    "schema_version": 1,
                    "operation_id": operation_id,
                    "mode": mode,
                    "chunk_ids": [cid for cid, _, _ in chunk_entries],
                    "content_hashes": [h for _, _, h in chunk_entries],
                    "phase": "prepared",
                    "entity_names": (existing_journal or {}).get("entity_names", []),
                    "relation_pairs": (existing_journal or {}).get(
                        "relation_pairs", []
                    ),
                    "prior_llm_truncation": prior_truncation,
                    "operation_llm_truncation": carried_operation_truncation,
                    "created_at": (existing_journal or {}).get("created_at") or now_iso,
                    "updated_at": now_iso,
                }
                # full_docs row a create writes with its chunks. A patch
                # rewrites the row from the document's chunks at commit
                # (_rewrite_custom_chunk_full_doc).
                if mode == "create":
                    full_doc_record: dict[str, Any] | None = (
                        build_custom_chunk_full_doc(
                            [content for _, content, _ in chunk_entries],
                            file_path,
                            chunk_token_size=max(
                                [*chunk_token_counts.values(), self.chunk_token_size]
                            ),
                        )
                    )
                else:
                    full_doc_record = None
                status_row = await self._upsert_custom_chunk_status(
                    doc_key,
                    DocStatus.PROCESSING,
                    base_row=existing_row,
                    journal=journal,
                    full_text=(
                        full_doc_record["content"]
                        if mode == "create" and full_doc_record
                        else full_text
                    ),
                    file_path=file_path,
                )
                # Operation-scoped truncation record, fed by both KG stages
                # below and stamped onto whichever terminal transition this
                # operation reaches — the same durable evidence the normal
                # pipeline writes, for the path that does not go through it.
                truncation_tally = TokenLimitTruncationTally()

                def _operation_truncation_record() -> dict[str, Any] | None:
                    """Previous attempts' accumulated payload + this attempt.

                    Always recomputed from ``carried_operation_truncation``
                    (previous attempts ONLY), never from the journal copy the
                    applying write already folded this attempt into — the
                    merge sums event counts exactly, so folding twice would
                    double-count.
                    """
                    return merge_truncation_metadata(
                        carried_operation_truncation,
                        truncation_tally.as_metadata(),
                    )

                def _terminal_truncation_kwargs() -> dict[str, Any]:
                    """Set-or-drop arguments for a terminal status write.

                    The operation-accumulated record (every attempt of this
                    operation, current one included) is merged into the
                    journal's pre-operation snapshot — never into the live
                    row, whose value after a failed attempt is that attempt's
                    own stamp and would double-count across resumes. Replace
                    semantics with an explicit drop: when neither the base run
                    nor any attempt of this operation truncated, the key must
                    come OFF the row (the live row may still carry a dead
                    attempt's stamp).
                    """
                    merged = merge_truncation_metadata(
                        journal.get("prior_llm_truncation"),
                        _operation_truncation_record(),
                    )
                    if merged is None:
                        return {"metadata_drop": (LLM_TRUNCATION_METADATA_KEY,)}
                    return {"metadata_extra": {LLM_TRUNCATION_METADATA_KEY: merged}}

                truncation_persist_lock = asyncio.Lock()

                async def _journal_truncation_write_ahead(
                    pending: TokenLimitTruncationTally,
                ) -> None:
                    """Journal a truncation event BEFORE the mutation it warns about.

                    Awaited by the merge's summary path between recording a
                    truncated summary and upserting the object that carries
                    it, so even a hard crash (no FAILED write) cannot leave
                    truncated output in the graph with no journaled evidence.
                    ``pending`` is the merge-local summary tally: its events
                    reach the operation tally only when the merge publishes,
                    which happens after every hook call has completed (a
                    failing phase drains its sibling tasks first) — so the two
                    sides of this merge are disjoint, and the later FAILED or
                    terminal recompute overwrites this snapshot with a
                    superset. A hook failure fails the recording entity or
                    relation itself — fail-closed into the normal FAILED
                    path. Fires once per truncation event (rare); serialized
                    because sibling merges can record concurrently.
                    """
                    nonlocal status_row
                    async with truncation_persist_lock:
                        status_row = await self._upsert_custom_chunk_status(
                            doc_key,
                            DocStatus.PROCESSING,
                            base_row=status_row,
                            journal={
                                **journal,
                                "operation_llm_truncation": merge_truncation_metadata(
                                    _operation_truncation_record(),
                                    pending.as_metadata(),
                                ),
                                "updated_at": datetime.now(timezone.utc).isoformat(),
                            },
                        )

                corpus_version_due = True
                try:
                    # Stage 1 (barrier): persist chunks BEFORE extraction.
                    # Extraction records per-chunk LLM cache references
                    # (update_chunk_cache_list -> text_chunks) keyed by chunk id
                    # and reads chunks back via get_by_id; running it
                    # concurrently with these upserts can observe a
                    # not-yet-persisted chunk and silently drop the cache
                    # reference.
                    inserting_chunks: dict[str, Any] = {
                        chunk_id: {
                            "content": content,
                            "full_doc_id": doc_key,
                            "tokens": chunk_token_counts[chunk_id],
                            "chunk_order_index": index,
                            "file_path": file_path,
                        }
                        for index, (chunk_id, content, _) in enumerate(chunk_entries)
                    }
                    stage1_writes = [
                        self.chunks_vdb.upsert(inserting_chunks),
                        self.text_chunks.upsert(inserting_chunks),
                    ]
                    if mode == "create":
                        stage1_writes.append(
                            self.full_docs.upsert({doc_key: full_doc_record})
                        )
                    await asyncio.gather(*stage1_writes)

                    # Stage 2: extract now that chunks are persisted, then make
                    # the staged chunks AND the extraction cache durable before
                    # any graph mutation — a resume must reuse the cached
                    # extraction, never call the LLM again and merge a
                    # different result into a partially applied operation.
                    chunk_results = await self._process_extract_entities(
                        inserting_chunks,
                        pipeline_status,
                        pipeline_status_lock,
                        truncation_tally=truncation_tally,
                    )
                    staging_flush = [
                        self.text_chunks,
                        self.chunks_vdb,
                        self.llm_response_cache,
                    ]
                    if mode == "create":
                        staging_flush.append(self.full_docs)
                    await self._flush_storages(staging_flush)

                    # Persist the complete candidate set in the journal BEFORE
                    # merging — the write-ahead anchor for this operation.
                    #
                    # UNIONED with the previous attempt's candidates (carried
                    # into ``journal`` at the prepared write), never replaced:
                    # truncated extraction responses are deliberately excluded
                    # from the LLM cache, so a resume re-runs those calls and
                    # can extract a DIFFERENT sample. A previous attempt whose
                    # Stage 3 merge partially applied has already written ITS
                    # candidates into the graph; dropping them here would strand
                    # exactly those objects — the journal is this operation's
                    # only recovery anchor and must keep naming the complete
                    # superset across every attempt. Union is safe on the
                    # consuming side by contract: candidates are a superset,
                    # and purge/commit treat absent objects as no-ops.
                    candidate_entities, candidate_relations = (
                        collect_kg_merge_candidates(chunk_results or [])
                    )
                    candidate_entities |= {
                        name
                        for name in (journal.get("entity_names") or [])
                        if isinstance(name, str) and name
                    }
                    candidate_relations |= {
                        (pair[0], pair[1])
                        for pair in (journal.get("relation_pairs") or [])
                        if isinstance(pair, (list, tuple)) and len(pair) == 2
                    }
                    journal = {
                        **journal,
                        "phase": "applying",
                        "entity_names": sorted(candidate_entities),
                        "relation_pairs": [
                            list(pair) for pair in sorted(candidate_relations)
                        ],
                        # Write-ahead for the truncation record too. The
                        # invariant: any truncation event whose subject's
                        # graph mutation has landed is already journaled —
                        # extraction-stage events by this write (which
                        # precedes ALL merge mutation), summary-stage events
                        # by _journal_truncation_write_ahead (awaited before
                        # the object carrying the truncated summary is
                        # upserted).
                        "operation_llm_truncation": _operation_truncation_record(),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    status_row = await self._upsert_custom_chunk_status(
                        doc_key,
                        DocStatus.PROCESSING,
                        base_row=status_row,
                        journal=journal,
                    )

                    # Stage 3: merge into the knowledge graph. In patch mode
                    # the merge must NOT touch the base document's
                    # full_entities/full_relations rows (passing None skips the
                    # merge's own anchor prewrite — the journal is this
                    # operation's anchor); candidates are UNIONED into the base
                    # rows only at commit. Create mode uses the merge's normal
                    # write-ahead anchor prewrite.
                    if chunk_results:
                        await merge_nodes_and_edges(
                            chunk_results=chunk_results,
                            knowledge_graph_inst=self.chunk_entity_relation_graph,
                            entity_vdb=self.entities_vdb,
                            relationships_vdb=self.relationships_vdb,
                            global_config=self._build_global_config(),
                            full_entities_storage=(
                                self.full_entities if mode == "create" else None
                            ),
                            full_relations_storage=(
                                self.full_relations if mode == "create" else None
                            ),
                            doc_id=doc_key,
                            pipeline_status=pipeline_status,
                            pipeline_status_lock=pipeline_status_lock,
                            llm_response_cache=self.llm_response_cache,
                            entity_chunks_storage=self.entity_chunks,
                            relation_chunks_storage=self.relation_chunks,
                            chunk_ids=list(inserting_chunks),
                            chunk_kg_refs_storage=self.chunk_kg_refs,
                            file_path=file_path,
                            truncation_tally=truncation_tally,
                            truncation_write_ahead=_journal_truncation_write_ahead,
                        )

                    # ---- Commit: flush ALL derived stores, union the
                    # accumulated candidates into the document's anchors, then
                    # write PROCESSED (the commit record) last with the
                    # journal cleared.
                    await self._insert_done()
                    # A retained tracking write would outlive busy; raising
                    # sends the operation down the op_failed discard path.
                    await self._require_tracking_commit_landed()
                    # So would the chunk rows and a create's full_docs row:
                    # PROCESSED must not be written while the only durable
                    # copy of the chunks' text is still in this process.
                    await self._require_tracking_commit_landed(
                        [self.text_chunks, self.full_docs]
                    )

                    # Patch mode AND resumed creates, not patch alone. Patch
                    # merges pass None for the anchor storages, so this union
                    # is their only anchor write. Create merges DO write
                    # anchors in Phase 0 — but from the current attempt's
                    # chunk_results only (replace semantics, correct for the
                    # pipeline's whole-document reprocess). A resumed create
                    # can extract a DIFFERENT sample (truncated responses are
                    # never cached), and the PROCESSED write below clears the
                    # journal — without this union, first-attempt-only graph
                    # objects would be named nowhere durable and stranded
                    # from later document purges. A first-attempt create
                    # skips it: Phase 0 already wrote exactly these
                    # candidates.
                    if mode == "patch" or resume:
                        await self._union_doc_recovery_anchors(
                            doc_key,
                            candidate_entities,
                            candidate_relations,
                            allow_create=(
                                mode == "create" or _base_never_wrote_graph(status_row)
                            ),
                        )
                    if mode == "patch":
                        base_chunks = [
                            cid
                            for cid in ((status_row or {}).get("chunks_list") or [])
                            if isinstance(cid, str) and cid
                        ]
                        final_chunks_list = list(
                            dict.fromkeys(base_chunks + list(inserting_chunks.keys()))
                        )
                    else:
                        final_chunks_list = list(inserting_chunks.keys())

                    content_override: str | None = None
                    if mode == "patch":
                        # Rewrite full_docs from the committed chunk set
                        # before the commit clears the journal: if this write
                        # lands and the status write below does not, a resume
                        # rewrites it again and a rollback rewrites it from
                        # the base chunks. A row without the custom_chunks
                        # marker (an operation journaled before it existed)
                        # is left alone.
                        content_override = await self._rewrite_custom_chunk_full_doc(
                            doc_key, final_chunks_list
                        )
                    elif full_doc_record is not None:
                        # create: the status row describes the stored chunks
                        # even when a resume finishes a create journaled
                        # before full_docs stored them.
                        content_override = full_doc_record["content"]

                    await self._upsert_custom_chunk_status(
                        doc_key,
                        DocStatus.PROCESSED,
                        base_row=status_row,
                        journal=None,
                        chunks_list=final_chunks_list,
                        content=content_override,
                        **_terminal_truncation_kwargs(),
                    )
                except BaseException as op_exc:
                    # Journal is durable: record FAILED, keep the journal and
                    # every staged artifact for SDK resume or scan rollback,
                    # then re-raise. Merge siblings are already drained by
                    # wait_tasks_with_drain inside merge_nodes_and_edges.
                    op_failed = True
                    try:
                        failed_journal = {
                            **journal,
                            "phase": "failed",
                            # Recompute — overwrites the applying write's and
                            # the write-ahead hook's copies (which already
                            # folded this attempt in) with the same
                            # carried-plus-current merge; the tally has
                            # absorbed the merge's summary events by now, so
                            # this is always a superset of those snapshots.
                            "operation_llm_truncation": (
                                _operation_truncation_record()
                            ),
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        }
                        await self._upsert_custom_chunk_status(
                            doc_key,
                            DocStatus.FAILED,
                            base_row=status_row,
                            journal=failed_journal,
                            error_msg=str(op_exc)[:500],
                            **_terminal_truncation_kwargs(),
                        )
                    except Exception as bookkeeping_error:
                        logger.error(
                            "Failed to record FAILED custom-chunk journal for "
                            f"{doc_key}: {bookkeeping_error}"
                        )
                    raise

        finally:
            # Everything here is gated on busy_acquired. If we rejected
            # (busy/scanning) or returned before acquiring, we neither own the
            # slot nor wrote any data, so we must NOT flush/discard the SHARED
            # pending buffers — doing so could commit or tear down another
            # running job's in-flight index ops.
            if busy_acquired:
                # The handoff decision consults the ingress mailbox: work that
                # arrived while we held busy lives only in the mailbox (a
                # document message, the auto-rescan flag, or a sticky manual
                # retry request that was refused a drive because WE were the
                # busy holder).  A resolve/probe failure fails TOWARD handoff:
                # the driven run re-probes the mailbox itself, so a transient
                # flake self-heals, and a persistent failure raises inside
                # that run whose finally releases busy — never a wedge, while
                # releasing here instead would silently defer a committed
                # manual retry or an enqueued document to the next unrelated
                # trigger.
                #
                # This await precedes the cancellation-resistant release —
                # safe only because get_pipeline_ingress is suspension-free
                # by contract (see its docstring): a pending re-cancellation
                # cannot be delivered here and skip the releases below.
                try:
                    handoff_ingress = await get_pipeline_ingress(self.workspace)
                except Exception as ingress_error:
                    handoff_ingress = None
                    logger.warning(
                        "custom-chunks exit: pipeline ingress unavailable; "
                        "failing toward handoff so mailbox-only work is not "
                        f"silently deferred: {ingress_error}"
                    )

                def _exit_action(status):
                    # Clear cancellation (mirroring the processing loop) and
                    # decide, atomically: if a doc was enqueued while we held
                    # busy, hand the slot to a processing run WITHOUT releasing
                    # busy (releasing first would open a busy=False window —
                    # with work resident only in the mailbox — in which a
                    # clear/delete/scan reservation could start and drop the
                    # accepted document); otherwise release the slot.
                    updates = {
                        # custom_chunks work is complete here; clear its
                        # operation_record so a later dead-owner reclaim does not
                        # read a stale target.
                        "operation_record": None,
                        "cancellation_requested": False,
                        "cancellation_reason": None,
                        "cancellation_detail": None,
                    }
                    if handoff_ingress is None:
                        ingress_has_work = True  # fail toward handoff
                    else:
                        try:
                            ingress_has_work = handoff_ingress.has_work()
                        except Exception as probe_error:
                            ingress_has_work = True  # fail toward handoff
                            logger.warning(
                                "custom-chunks exit: ingress has_work probe "
                                "failed; handing off so a committed manual "
                                "retry or enqueued document is not silently "
                                f"deferred: {probe_error}"
                            )
                    if ingress_has_work:
                        status.update(updates)
                        return "handoff"  # keep busy (owner stays ours)
                    updates.update({"busy": False, "busy_owner": None})
                    status.update(updates)
                    return "released"

                def _terminal_release(status):
                    # Owner-checked backstop: release the slot we still hold.
                    status.update(
                        {
                            "busy": False,
                            "busy_owner": None,
                            "operation_record": None,
                            "cancellation_requested": False,
                            "cancellation_reason": None,
                            "cancellation_detail": None,
                        }
                    )

                try:
                    # Flush first (while still busy so no other writer starts
                    # mid-flush). BOTH the release/handoff decision AND the
                    # handoff itself live in the inner finally so a flush error
                    # cannot skip them: _exit_action keeps busy=True for a
                    # handoff, so if the queued docs were not drained here the
                    # outer terminal release would clear busy and strand them
                    # in the mailbox with no active processor.
                    try:
                        if op_failed:
                            # Failure path: do NOT blind-flush partial work
                            # (the purge-recovery contract). Persist what is
                            # valuable (the LLM cache — handled inside the
                            # discard helper) and drop the partial buffers;
                            # the journal anchors whatever immediate-write
                            # backends already committed, and the same SDK
                            # call resumes from the staged data.
                            await self._discard_pending_index_ops(
                                skip_enqueue_owned=False
                            )
                        else:
                            await self._insert_done_with_cleanup()
                    finally:
                        decision = await with_reservation_lock(
                            pipeline_status,
                            pipeline_status_lock,
                            owner_key="busy_owner",
                            token=token,
                            action=_exit_action,
                        )
                        # After the flush and before any handed-off run: the
                        # chunks (and, on a failure, whatever an immediate-
                        # write backend already committed) change what a
                        # query retrieves.
                        if corpus_version_due:
                            await self._advance_corpus_version(
                                UPDATED_BY_CUSTOM_CHUNKS,
                                pipeline_status=pipeline_status,
                                pipeline_status_lock=pipeline_status_lock,
                            )
                        if decision == "handoff":
                            # busy is still True (ours); the handoff run takes
                            # over the slot and releases it at its own exit. Pass
                            # our token so it owns and releases the SAME
                            # reservation. Runs even when the flush raised — its
                            # error still propagates after this — so the queued
                            # docs are not stranded. A pending cancellation makes
                            # this await re-raise immediately, deferring the
                            # drain to the next trigger.
                            try:
                                await self.apipeline_process_enqueue_documents(
                                    _holding_busy=True, token=token
                                )
                            except Exception as drain_error:
                                logger.warning(
                                    "Failed to process queued documents handed "
                                    "off from a custom-chunks insert: "
                                    f"{drain_error}"
                                )
                finally:
                    # Guarantee release even if the flush / decision / handoff was
                    # cancelled or errored. Owner-checked + cancellation-resistant;
                    # a no-op if the handoff run already released the slot (or a
                    # later holder took over).
                    await with_reservation_lock(
                        pipeline_status,
                        pipeline_status_lock,
                        owner_key="busy_owner",
                        token=token,
                        action=_terminal_release,
                    )

    async def _upsert_custom_chunk_status(
        self,
        doc_key: str,
        status: DocStatus,
        *,
        base_row: dict[str, Any] | None,
        journal: dict[str, Any] | None,
        full_text: str | None = None,
        file_path: str | None = None,
        chunks_list: list[str] | None = None,
        error_msg: str | None = None,
        metadata_extra: dict[str, Any] | None = None,
        metadata_drop: tuple[str, ...] = (),
        content: str | None = None,
    ) -> dict[str, Any]:
        """Upsert the doc_status row for a custom-chunk operation.

        doc_status backends replace the whole record (and its ``metadata``
        blob) on upsert, so the full field set is rebuilt from ``base_row``
        (the previously fetched/returned record) — base-document metadata is
        carried verbatim with only the ``custom_chunk_patch`` key added
        (``journal``) or removed (``journal=None``, at commit). Returns the
        upserted payload so consecutive transitions can pass it back in as
        ``base_row`` without refetching.

        ``content`` (the document's new ``full_docs`` content) recomputes
        ``content_summary`` / ``content_length`` / ``content_hash`` instead of
        carrying them from ``base_row``; a committed patch passes it so the
        row describes the document's actual chunk set.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        if base_row:
            metadata = dict(base_row.get("metadata") or {})
            payload: dict[str, Any] = {
                "status": status,
                "content_summary": base_row.get("content_summary") or "",
                "content_length": base_row.get("content_length") or 0,
                "created_at": base_row.get("created_at") or now_iso,
                "updated_at": now_iso,
                "file_path": base_row.get("file_path")
                or file_path
                or normalize_document_file_path(""),
                "track_id": base_row.get("track_id"),
                "content_hash": base_row.get("content_hash"),
                "metadata": metadata,
            }
            existing_chunks = [
                cid
                for cid in (base_row.get("chunks_list") or [])
                if isinstance(cid, str) and cid
            ]
        else:
            payload = {
                "status": status,
                "content_summary": get_content_summary(full_text or ""),
                "content_length": len(full_text or ""),
                "created_at": now_iso,
                "updated_at": now_iso,
                "file_path": file_path or normalize_document_file_path(""),
                "track_id": generate_track_id("insert"),
                "content_hash": compute_text_content_hash(full_text or ""),
                "metadata": {},
            }
            existing_chunks = []

        if content is not None:
            payload["content_summary"] = get_content_summary(content)
            payload["content_length"] = len(content)
            payload["content_hash"] = compute_text_content_hash(content)

        effective_chunks = chunks_list if chunks_list is not None else existing_chunks
        payload["chunks_list"] = list(effective_chunks)
        payload["chunks_count"] = len(effective_chunks)

        if journal is None:
            payload["metadata"].pop(CUSTOM_CHUNK_PATCH_METADATA_KEY, None)
        else:
            payload["metadata"][CUSTOM_CHUNK_PATCH_METADATA_KEY] = journal

        # ``base_row``'s metadata is copied verbatim above, so keys the caller
        # does not name are left standing — the opposite default from the
        # pipeline's whitelist-rebuilt transition metadata, and the right one
        # here because a patch ADDS to a base document whose earlier records
        # still describe live graph objects. A caller that must retire a key
        # (rollback restoring "no truncation ever happened") therefore needs
        # ``metadata_drop``: as with doc_status_transition_metadata, passing
        # None/empty via ``metadata_extra`` would persist that value rather
        # than remove the key. ``metadata_drop`` wins over ``metadata_extra``.
        if metadata_extra:
            payload["metadata"].update(metadata_extra)
        for key in metadata_drop:
            payload["metadata"].pop(key, None)

        if error_msg is not None:
            payload["error_msg"] = error_msg
        elif status == DocStatus.PROCESSED:
            payload["error_msg"] = ""

        await self.doc_status.upsert({doc_key: payload})
        return payload

    async def _rewrite_custom_chunk_full_doc(
        self, doc_id: str, chunk_ids: list[str]
    ) -> str | None:
        """Rewrite a custom-chunk document's ``full_docs`` row from its chunks.

        ``content`` is rebuilt from the ``text_chunks`` rows of ``chunk_ids``
        (the document's ``chunks_list``, in order), never by editing the
        stored content, so a stale row cannot carry into the result. Call it
        under ``busy`` with the chunk set the status write that follows will
        commit. Returns the new content, or ``None`` when the row is left
        untouched: it lacks the ``custom_chunks`` marker, or a chunk of the
        set cannot be read. In the second case the stored row may hold the
        only remaining copy of that chunk's text, so it is kept, not
        rewritten without it (logged as a warning); it then lags the chunk
        set until a rewrite finds every row. A write a per-process buffer
        kept raises ``IndexFlushError`` (see
        ``_require_tracking_commit_landed``); if one lands late anyway, the
        next patch or rollback rewrites the row.
        """
        full_doc = await self.full_docs.get_by_id(doc_id)
        if not is_custom_chunk_full_doc(full_doc):
            return None
        rows = await self.text_chunks.get_by_ids(chunk_ids) if chunk_ids else []
        if len(rows) != len(chunk_ids):
            missing = list(chunk_ids)
        else:
            missing = [
                chunk_id
                for chunk_id, row in zip(chunk_ids, rows)
                if not (isinstance(row, dict) and isinstance(row.get("content"), str))
            ]
        if missing:
            logger.warning(
                f"Kept full_docs of custom-chunk document {doc_id} unchanged: "
                f"{len(missing)} chunk row(s) of its chunk set could not be read "
                f"(e.g. {missing[0]}), and the stored content may hold their only "
                "copy. It is rewritten once every chunk row is readable."
            )
            return None
        segments = [row["content"] for row in rows]
        record = build_custom_chunk_full_doc(
            segments,
            full_doc.get("file_path") or "",
            base=full_doc,
            chunk_token_size=await run_in_chunking_executor(
                custom_chunk_token_size,
                self.tokenizer,
                segments,
                self.chunk_token_size,
            ),
        )
        await self.full_docs.upsert({doc_id: record})
        await self._flush_storages([self.full_docs])
        await self._require_tracking_commit_landed([self.full_docs])
        return record["content"]

    async def _union_doc_recovery_anchors(
        self,
        doc_id: str,
        entity_names,
        relation_pairs,
        *,
        allow_create: bool,
    ) -> None:
        """Union a patch's candidates into the document's recovery anchors.

        A custom-chunk patch must never overwrite the base document's
        ``full_entities`` / ``full_relations`` rows — the base document keeps
        owning its previously committed contributions — so the patch
        candidates are unioned in and both rows flushed via the narrow
        barrier (the write-ahead barrier's commit step). Both callers clear
        the journal next, after which the anchors are the only durable record
        of the candidates, so a write a per-process buffer kept raises
        ``IndexFlushError`` here (see ``_require_tracking_commit_landed``).

        ``allow_create`` is for a writer whose candidates are the whole
        document: a create (and its resume), or a patch of a base that never
        wrote the graph (``_base_never_wrote_graph``). A patch extends a row only when it
        is usable by the purge proof's own test: built from the patch
        candidates alone, a missing row would read as a complete ``anchors``
        proof, and a deletion would strand the base document's other
        objects. It stays missing instead, so a deletion still fails closed.

        Rows are read strictly where the backend can: a best-effort miss of a
        row that exists (an ``OpenSearchKVStorage`` worker that saw its index
        dropped does not ask the server again) would skip the union, or
        overwrite the row with these candidates alone, and the journal
        would then go. An unconfirmed miss raises instead and keeps it.
        """

        async def _read_anchor_row(storage: Any) -> Any:
            if getattr(type(storage), "supports_strict_point_reads", False):
                return await storage.get_by_id_strict(doc_id)
            return await storage.get_by_id(doc_id)

        rows_written = []
        entity_row = await _read_anchor_row(self.full_entities)
        if allow_create or _anchor_row_usable(entity_row, "entity_names"):
            entity_row = entity_row or {}
            union_names = set(entity_row.get("entity_names") or []) | set(entity_names)
            await self.full_entities.upsert(
                {
                    doc_id: {
                        "entity_names": sorted(union_names),
                        "count": len(union_names),
                    }
                }
            )
            rows_written.append(self.full_entities)

        relation_row = await _read_anchor_row(self.full_relations)
        if allow_create or _anchor_row_usable(relation_row, "relation_pairs"):
            relation_row = relation_row or {}
            union_pairs = {
                tuple(pair) for pair in (relation_row.get("relation_pairs") or [])
            } | {tuple(pair) for pair in relation_pairs}
            await self.full_relations.upsert(
                {
                    doc_id: {
                        "relation_pairs": [list(pair) for pair in sorted(union_pairs)],
                        "count": len(union_pairs),
                    }
                }
            )
            rows_written.append(self.full_relations)

        if len(rows_written) < 2:
            logger.warning(
                f"Recovery anchors of document {doc_id} are missing or unusable; "
                "the patch candidates were not written into a new row, so "
                "deleting this document stays refused until "
                "`python -m lightrag.tools.kg_integrity_repair --apply` "
                "rebuilds its anchors."
            )
        if rows_written:
            await self._flush_storages(rows_written)
            await self._require_tracking_commit_landed(rows_written)

    async def arollback_failed_custom_chunk_patches(
        self,
        *,
        pipeline_status: dict | None = None,
        pipeline_status_lock: Any | None = None,
    ) -> dict[str, Any]:
        """Roll back every failed/stale custom-chunk operation.

        The administrative escape hatch invoked at the start of
        ``/documents/scan``: while the SDK caller owns roll-forward (repeating
        the same call resumes it), scan rolls incomplete operations BACK to
        the previously committed document state — repeated roll-forward may
        keep failing, and the journal row would otherwise stay dirty forever.

        Discovers candidates from ``doc_status`` directly (FAILED or stale
        PROCESSING rows carrying a ``custom_chunk_patch`` journal — SDK
        operations may have no scan-visible input file). A PROCESSING row is
        necessarily stale here: a live operation holds the pipeline ``busy``
        slot, and the scan reservation refuses to start while ``busy``.

        Per document, under the same per-document keyed lock the operations
        use: staged contributions are removed/rebuilt via the candidate-driven
        purge primitive (missing recovery cache triggers structural provenance
        repair plus a persistent warning; operational write failures retain the
        journal), operation-scoped LLM cache is deleted, anchor unions are
        pruned where the document no longer owns a contribution, and only then
        is the journal cleared:

        - ``patch`` mode: the base document is restored to ``PROCESSED``.
        - ``create`` mode: the document did not exist before the operation,
          so its remaining rows (``full_docs``, ``doc_status``) are removed.

        A rollback failure keeps the journal and the FAILED status — the next
        scan retries it — and drops the buffered upserts of the rows it
        rewrites (``full_docs`` and the recovery anchors), keeping buffered
        deletes, so call it, as the scan does, while no other writer is active. Absent
        objects are idempotent no-ops, but success is never reported merely
        because something was already missing.

        Returns ``{"rolled_back_count": int, "failed_count": int,
        "rolled_back_sample": [...], "failed_sample": [...]}``. Counts are
        exact; the id lists are bounded to ``ROLLBACK_REPORT_SAMPLE_CAP``,
        because a report that grows one entry per journaled document would
        reintroduce the O(N) accumulation this sweep exists to remove.
        """
        if pipeline_status is None or pipeline_status_lock is None:
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=self.workspace
            )
            pipeline_status_lock = get_namespace_lock(
                "pipeline_status", workspace=self.workspace
            )

        rolled_back_count = 0
        failed_count = 0
        attempted_rollback = False
        rolled_back_sample: list[str] = []
        failed_sample: list[str] = []
        doc_lock_namespace = (
            f"{self.workspace}:DocPatch" if self.workspace else "DocPatch"
        )

        async def _roll_back_batch(doc_ids: list[str]) -> None:
            """Roll back one page's journaled docs, accumulating only counts."""
            nonlocal rolled_back_count, failed_count, attempted_rollback
            for doc_id in doc_ids:
                async with get_storage_keyed_lock(
                    [doc_id], namespace=doc_lock_namespace, enable_logging=False
                ):
                    # Re-read under the lock: the SDK may have resumed (and
                    # committed) the operation between discovery and here.
                    row = await self.doc_status.get_by_id(doc_id)
                    journal = doc_status_custom_chunk_patch(row)
                    if journal is None:
                        continue
                    # A rollback removes staged chunks a query could already
                    # retrieve, and a failed one may have removed some of them.
                    attempted_rollback = True
                    try:
                        await self._rollback_one_custom_chunk_patch(
                            doc_id,
                            row,
                            journal,
                            pipeline_status=pipeline_status,
                            pipeline_status_lock=pipeline_status_lock,
                        )
                        rolled_back_count += 1
                        if len(rolled_back_sample) < ROLLBACK_REPORT_SAMPLE_CAP:
                            rolled_back_sample.append(doc_id)
                        log_message = (
                            f"[rollback] Rolled back custom-chunk operation "
                            f"{journal.get('operation_id')} on {doc_id} "
                            f"(mode: {journal.get('mode', 'patch')})"
                        )
                        logger.info(log_message)
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = log_message
                            append_pipeline_history(pipeline_status, log_message)
                    except BaseException as rollback_error:
                        # Journal and FAILED status remain; the next scan
                        # retries. A write this rollback left buffered (an
                        # anchor union or full_docs rewrite an OpenSearch KV
                        # retained) would otherwise land at this process's
                        # next flush, over whatever another worker commits to
                        # the document meanwhile. Drop those UPSERTS only:
                        # the purge's buffered DELETES are tombstones for
                        # objects already gone from the graph, which no retry
                        # reissues, so they must stay for a later flush.
                        await self._drop_rollback_rewrite_upserts(doc_id)
                        if not isinstance(rollback_error, Exception):
                            raise
                        failed_count += 1
                        if len(failed_sample) < ROLLBACK_REPORT_SAMPLE_CAP:
                            failed_sample.append(doc_id)
                        log_message = (
                            f"[rollback] Failed to roll back custom-chunk "
                            f"operation on {doc_id}: {rollback_error}"
                        )
                        logger.error(log_message)
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = log_message
                            append_pipeline_history(pipeline_status, log_message)

        # Scheduling-control-plane discovery, memory-bounded (LR2 Phase 2):
        # page the FAILED/PROCESSING keyset instead of materializing every such
        # row, taking journaled ids straight from the lightweight page's
        # has_custom_chunk_journal flag (no per-row hydration).
        #
        # Each page is rolled back BEFORE the next is fetched, so nothing
        # proportional to the journaled-document count is ever held — collecting
        # every id first would have kept the sweep O(N) on the assumption that
        # journaled docs are rare, which is a workload guess, not a bound.
        # Interleaving is safe against the live-view keyset: the sort key
        # ``(created_at, id)`` is immutable (``update_doc_status_fields``
        # refuses ``created_at``), and a rollback only ever leaves the
        # FAILED/PROCESSING set — it flips a row to PROCESSED or deletes it, and
        # never creates one — so it can only touch rows the sweep has already
        # consumed and passed.
        #
        # strict so a mid-pagination or per-record backend failure raises rather
        # than silently ending the sweep early and reporting the scan done. Docs
        # rolled back before that raise stay rolled back: each one is an
        # independent, idempotent unit committed under its own lock, and its
        # journal is gone, so the next scan simply skips it and picks up the
        # rest.
        try:
            page_size = getattr(self, "pipeline_scheduling_page_size", 0)
            if page_size > 0:
                position: CursorPosition = CURSOR_START
                while True:
                    page = await self.doc_status.get_docs_by_statuses_page(
                        [DocStatus.FAILED, DocStatus.PROCESSING],
                        limit=page_size,
                        position=position,
                        strict=True,
                    )
                    await _roll_back_batch(
                        [
                            doc_id
                            for doc_id, record in page.docs.items()
                            if record.has_custom_chunk_journal
                        ]
                    )
                    if page.next_position is CURSOR_END:
                        break
                    position = page.next_position
            else:
                # Paging disabled (PIPELINE_SCHEDULING_PAGE_SIZE=0): legacy scan.
                candidates = await self.doc_status.get_docs_by_statuses(
                    [DocStatus.FAILED, DocStatus.PROCESSING], strict=True
                )
                await _roll_back_batch(
                    [
                        doc_id
                        for doc_id, status_doc in candidates.items()
                        if doc_status_custom_chunk_patch(status_doc) is not None
                    ]
                )
        finally:
            # After the last rollback persisted, and also when the sweep
            # raised part-way: answers cached while the staged chunks were
            # retrievable must not be served once they are gone.
            if attempted_rollback:
                await self._advance_corpus_version(
                    UPDATED_BY_CUSTOM_CHUNKS,
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                )

        return {
            "rolled_back_count": rolled_back_count,
            "failed_count": failed_count,
            "rolled_back_sample": rolled_back_sample,
            "failed_sample": failed_sample,
        }

    async def _rollback_one_custom_chunk_patch(
        self,
        doc_id: str,
        row: dict[str, Any],
        journal: dict[str, Any],
        *,
        pipeline_status: dict,
        pipeline_status_lock: Any,
    ) -> None:
        """Roll a single journaled custom-chunk operation back (see caller)."""
        mode = journal.get("mode") or "patch"
        # Only the commit and the rollback write chunks_list, both together
        # with clearing the journal, so a row that still carries a journal
        # holds the pre-operation chunk set. An id the journal staged that is
        # already in it was committed before this operation: the patch
        # re-submitted the text of a committed chunk whose text_chunks row
        # was lost (the committed-content dedup reads rows, and chunk ids are
        # deterministic). It is base data, not this operation's, so it is
        # neither purged nor stripped. Accepted residue: what the failed
        # attempt merged from that chunk stays, the re-created row included.
        # Its text is the committed one (the id hashes it) and the extraction
        # is normally a cache hit, so the merge repeats what the graph holds;
        # a successful patch keeps exactly the same, and purging would delete
        # the base document's own contributions instead.
        committed_chunk_ids = (
            [
                cid
                for cid in ((row or {}).get("chunks_list") or [])
                if isinstance(cid, str) and cid
            ]
            if mode == "patch"
            else []
        )
        committed_set = set(committed_chunk_ids)
        journal_chunk_ids = [
            cid
            for cid in (journal.get("chunk_ids") or [])
            if isinstance(cid, str) and cid
        ]
        staged_chunk_ids = [
            cid for cid in journal_chunk_ids if cid not in committed_set
        ]
        # The failed attempt merged into the graph from these committed
        # chunks, and that merge is kept (see above).
        retains_attempt_merge = len(staged_chunk_ids) < len(journal_chunk_ids)
        candidate_entities = [
            name
            for name in (journal.get("entity_names") or [])
            if isinstance(name, str) and name
        ]
        candidate_relations = [
            (pair[0], pair[1])
            for pair in (journal.get("relation_pairs") or [])
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ]

        # Operation-scoped LLM cache ids must be collected BEFORE the purge
        # deletes the staged chunk rows that reference them.
        cache_ids: list[str] = []
        if staged_chunk_ids:
            staged_rows = await self.text_chunks.get_by_ids(staged_chunk_ids)
            for staged_row in staged_rows:
                if isinstance(staged_row, dict):
                    cache_ids.extend(
                        cid
                        for cid in (staged_row.get("llm_cache_list") or [])
                        if isinstance(cid, str) and cid
                    )
            cache_ids = list(dict.fromkeys(cache_ids))

        rebuild_report = KGRebuildReport()
        if staged_chunk_ids:
            rebuild_report = await self._purge_kg_contributions(
                doc_id,
                staged_chunk_ids,
                candidate_entities=candidate_entities,
                candidate_relations=candidate_relations,
                patch_only=(mode == "patch"),
                rebuild_policy="rollback",
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
            )

        if cache_ids and self.llm_response_cache:
            await self.llm_response_cache.delete(cache_ids)
            # text_chunks joins the flush so the pair is ordered and fenced:
            # publishing this namespace publishes every buffered extract row,
            # not only the ids deleted above.
            await self._flush_storages([self.text_chunks, self.llm_response_cache])

        warning_rows = await self._persist_kg_recovery_warning(
            doc_id,
            journal,
            rebuild_report,
            mode=mode,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
        )
        row = warning_rows.get(doc_id, row)

        if mode == "create":
            # The document did not exist before this operation: remove its
            # body and status row entirely. The purge above (whole-document
            # mode) already dropped the anchors. The doc_status delete MUST
            # be flushed here: unlike upsert (immediate-persist), delete is
            # deferred-commit on the JSON backend, and reporting a rollback
            # as successful while the FAILED journal row can reappear after
            # a crash would be a false success.
            await self.full_docs.delete([doc_id])
            await self.doc_status.delete([doc_id])
            await self._flush_storages([self.full_docs, self.doc_status])
            return

        # Patch mode: prune anchor unions this document no longer owns (a
        # previous attempt may have failed after the commit union), then
        # restore the base document to PROCESSED with the journal cleared and
        # its pre-operation chunks_list (see committed_chunk_ids above).
        if retains_attempt_merge:
            # A kept merge can have created objects that only the journal
            # anchors (the attempt failed before its commit union), so every
            # candidate is unioned in and none is pruned: ownership cannot be
            # read from tracking here, whose buffered rows an aborted attempt
            # may have discarded while its graph writes landed. Anchors are a
            # candidate superset; a deletion checks each candidate's sources
            # and leaves one this document does not source alone.
            await self._union_doc_recovery_anchors(
                doc_id,
                candidate_entities,
                candidate_relations,
                allow_create=_base_never_wrote_graph(row),
            )
        else:
            await self._prune_doc_recovery_anchors(
                doc_id,
                candidate_entities,
                candidate_relations,
                owned_chunk_ids=committed_set,
            )
        cleaned_chunks = committed_chunk_ids
        # The FAILED row this restore copies from carries the failed attempt's
        # llm_truncation stamp, describing extractions the purge above just
        # removed — restoring it verbatim would leave a clean base document
        # permanently advertising truncation from rolled-back content. The
        # journal's pre-operation snapshot is the authority: reinstate it, or
        # drop the key when the base never truncated. A journal written before
        # the snapshot existed has no key and changes nothing (its attempts
        # never stamped a tally either). A kept merge may carry truncated
        # output, so its attempts' record is merged back in; it can also name
        # purged chunks, which over-reports rather than hides truncation.
        truncation_restore: dict[str, Any] = {}
        if "prior_llm_truncation" in journal:
            prior_truncation = journal["prior_llm_truncation"]
            if retains_attempt_merge:
                prior_truncation = merge_truncation_metadata(
                    prior_truncation, journal.get("operation_llm_truncation")
                )
            if prior_truncation is None:
                truncation_restore["metadata_drop"] = (LLM_TRUNCATION_METADATA_KEY,)
            else:
                truncation_restore["metadata_extra"] = {
                    LLM_TRUNCATION_METADATA_KEY: prior_truncation
                }
        # A failed commit may have rewritten full_docs with the staged chunks
        # before its status write failed: rewrite it from the base chunks.
        restored_content = await self._rewrite_custom_chunk_full_doc(
            doc_id, cleaned_chunks
        )
        await self._upsert_custom_chunk_status(
            doc_id,
            DocStatus.PROCESSED,
            base_row=row,
            journal=None,
            chunks_list=cleaned_chunks,
            error_msg="",
            content=restored_content,
            **truncation_restore,
        )

    async def _persist_kg_recovery_warning(
        self,
        doc_id: str,
        journal: dict[str, Any],
        report: KGRebuildReport,
        *,
        mode: str,
        pipeline_status: dict,
        pipeline_status_lock: Any,
        surviving_chunk_rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Persist bounded degraded-recovery warnings on surviving owners.

        Patch rollback always includes the target document. Create rollback
        removes that target entirely, so its warning is attached to documents
        owning the surviving chunks that contributed to degraded aggregates.
        Deletion uses its already-read surviving chunk rows. If no document
        survives, its warning remains in the returned report and job history.
        """
        if not report.has_warnings:
            return {}

        owner_doc_ids: set[str] = set()
        surviving_chunk_ids = sorted(report.surviving_chunk_ids)
        if surviving_chunk_rows is not None or surviving_chunk_ids:
            chunk_rows = (
                surviving_chunk_rows
                if surviving_chunk_rows is not None
                else await self.text_chunks.get_by_ids(surviving_chunk_ids)
            )
            for chunk_row in chunk_rows:
                if not isinstance(chunk_row, dict):
                    continue
                owner_doc_id = chunk_row.get("full_doc_id")
                if isinstance(owner_doc_id, str) and owner_doc_id:
                    owner_doc_ids.add(owner_doc_id)

        if mode == "patch":
            owner_doc_ids.add(doc_id)
        else:
            owner_doc_ids.discard(doc_id)

        if not owner_doc_ids and mode != "delete":
            raise RuntimeError(
                "Cannot persist degraded KG recovery warning: no surviving "
                "owner document was found"
            )

        def _sample(values) -> dict[str, Any]:
            ordered = sorted(set(values))
            return {"count": len(ordered), "sample": ordered[:20]}

        relationship_labels = [
            f"{src}~{tgt}" for src, tgt in report.degraded_relationships
        ]
        event = {
            "code": "degraded_document_deletion"
            if mode == "delete"
            else "degraded_custom_chunk_rollback",
            "message": (
                "Document deletion completed but some KG aggregates could not "
                "be fully rebuilt; "
                "objects without live source chunks were preserved untouched."
                if mode == "delete"
                else "Custom-chunk rollback completed with structural provenance "
                "repair, but some KG semantic aggregates could not be fully "
                "rebuilt from extraction cache."
            ),
            "operation_id": journal.get("operation_id"),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "missing_cache_chunks": _sample(report.missing_cache_chunk_ids),
            "unusable_cache_chunks": _sample(report.unusable_cache_chunk_ids),
            "degraded_entities": _sample(report.degraded_entities),
            "degraded_relationships": _sample(relationship_labels),
            "surviving_chunks": _sample(surviving_chunk_ids),
        }

        updated_rows: dict[str, dict[str, Any]] = {}
        missing_owner_doc_ids: list[str] = []
        for owner_doc_id in sorted(owner_doc_ids):
            owner_row = await self.doc_status.get_by_id(owner_doc_id)
            if not isinstance(owner_row, dict):
                logger.warning(
                    "Cannot persist degraded KG recovery warning: document "
                    "status `%s` was not found",
                    owner_doc_id,
                )
                missing_owner_doc_ids.append(owner_doc_id)
                continue

            metadata = dict(owner_row.get("metadata") or {})
            raw_warnings = metadata.get(KG_RECOVERY_WARNINGS_METADATA_KEY)
            warnings_list = (
                [item for item in raw_warnings if isinstance(item, dict)]
                if isinstance(raw_warnings, list)
                else []
            )
            operation_id = event.get("operation_id")
            warnings_list = [
                item
                for item in warnings_list
                if not (
                    item.get("code") == event["code"]
                    and item.get("operation_id") == operation_id
                )
            ]
            warnings_list.append(event)
            metadata[KG_RECOVERY_WARNINGS_METADATA_KEY] = warnings_list[-10:]
            updated_row = {
                **owner_row,
                "metadata": metadata,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            updated_rows[owner_doc_id] = updated_row

        if missing_owner_doc_ids and mode != "delete":
            raise RuntimeError(
                "Cannot persist degraded KG recovery warning: document status "
                f"missing for {', '.join(missing_owner_doc_ids)}"
            )

        if updated_rows:
            await self.doc_status.upsert(updated_rows)
            await self._flush_storages([self.doc_status])

        log_message = (
            f"[purge] Degraded KG recovery during deletion: "
            f"{len(report.degraded_entities)} entity(ies), "
            f"{len(report.degraded_relationships)} relation(s); "
            f"warning recorded on {len(updated_rows)} surviving document(s)"
            if mode == "delete"
            else "[rollback] Degraded KG recovery warning for custom-chunk operation "
            f"{journal.get('operation_id')} persisted on "
            f"{len(updated_rows)} surviving document(s)"
        )
        logger.warning(log_message)
        async with pipeline_status_lock:
            pipeline_status["latest_message"] = log_message
            append_pipeline_history(pipeline_status, log_message)

        return updated_rows

    async def _prune_doc_recovery_anchors(
        self,
        doc_id: str,
        entity_names,
        relation_pairs,
        *,
        owned_chunk_ids: set[str],
    ) -> None:
        """Prune rolled-back candidates from the document's recovery anchors.

        A journal candidate stays in ``full_entities`` / ``full_relations``
        only if the document still owns a contribution to it through one of
        ``owned_chunk_ids`` (its committed base chunks, per the tracking
        stores) — e.g. a patch that added a source to a base-document entity.
        Candidates the document no longer contributes to are removed so the
        anchors stay a faithful recovery superset. No-op for anchors/keys
        that do not exist.
        """
        entity_candidates = set(entity_names or [])
        if entity_candidates:
            entity_row = await self.full_entities.get_by_id(doc_id)
            if entity_row and entity_row.get("entity_names"):
                keep: list[str] = []
                for name in entity_row["entity_names"]:
                    if name not in entity_candidates:
                        keep.append(name)
                        continue
                    tracking = (
                        await self.entity_chunks.get_by_id(name)
                        if self.entity_chunks
                        else None
                    )
                    sources = set((tracking or {}).get("chunk_ids") or [])
                    if sources & owned_chunk_ids:
                        keep.append(name)
                await self.full_entities.upsert(
                    {doc_id: {"entity_names": sorted(keep), "count": len(keep)}}
                )

        relation_candidates = {tuple(pair) for pair in (relation_pairs or [])}
        if relation_candidates:
            relation_row = await self.full_relations.get_by_id(doc_id)
            if relation_row and relation_row.get("relation_pairs"):
                keep_pairs: list[list[str]] = []
                for pair in relation_row["relation_pairs"]:
                    pair_tuple = tuple(pair)
                    if pair_tuple not in relation_candidates:
                        keep_pairs.append(list(pair))
                        continue
                    tracking = (
                        await self.relation_chunks.get_by_id(
                            make_relation_chunk_key(*pair_tuple)
                        )
                        if self.relation_chunks
                        else None
                    )
                    sources = set((tracking or {}).get("chunk_ids") or [])
                    if sources & owned_chunk_ids:
                        keep_pairs.append(list(pair))
                await self.full_relations.upsert(
                    {
                        doc_id: {
                            "relation_pairs": sorted(keep_pairs),
                            "count": len(keep_pairs),
                        }
                    }
                )

        await self._flush_storages([self.full_entities, self.full_relations])

    async def _process_extract_entities(
        self,
        chunk: dict[str, Any],
        pipeline_status=None,
        pipeline_status_lock=None,
        truncation_tally: TokenLimitTruncationTally | None = None,
    ) -> list:
        try:
            chunk_results = await extract_entities(
                chunk,
                global_config=self._build_global_config(),
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                llm_response_cache=self.llm_response_cache,
                text_chunks_storage=self.text_chunks,
                truncation_tally=truncation_tally,
            )
            return chunk_results
        except Exception as e:
            error_msg = f"Failed to extract entities and relationships: {str(e)}"
            logger.error(error_msg)
            # Guard the status write: this method may be called with no
            # pipeline_status/lock (both default to None). Without the guard,
            # ``async with None`` raises TypeError here and masks the real
            # extraction error ``e`` that we want to surface.
            if pipeline_status is not None and pipeline_status_lock is not None:
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = error_msg
                    append_pipeline_history(pipeline_status, error_msg)
            raise e

    def _index_storages(self) -> list:
        """All storages flushed together by index_done_callback / abort."""
        return [
            storage_inst
            for storage_inst in [
                self.full_docs,
                self.doc_status,
                self.text_chunks,
                self.full_entities,
                self.full_relations,
                self.entity_chunks,
                self.relation_chunks,
                self.chunk_kg_refs,
                self.llm_response_cache,
                self.entities_vdb,
                self.relationships_vdb,
                self.chunks_vdb,
                self.chunk_entity_relation_graph,
            ]
            if storage_inst is not None
        ]

    async def _drop_rollback_rewrite_upserts(self, doc_id: str) -> None:
        """Drop the buffered upserts a failed custom-chunk rollback left.

        Only the namespaces the rollback rewrites as whole rows
        (``full_docs`` and the recovery anchors) and only their UPSERTS:
        buffered deletes are tombstones a retry cannot reissue. Call it
        while no other writer is active, as the scan's exclusive phase
        guarantees. Best effort: a failure is logged, never raised.
        """
        for storage in (self.full_docs, self.full_entities, self.full_relations):
            if storage is None:
                continue
            try:
                await cast(StorageNameSpace, storage).drop_pending_upserts()
            except Exception as e:
                logger.error(
                    f"[rollback] Failed to drop buffered "
                    f"{getattr(storage, 'namespace', storage)} upserts after a "
                    f"failed rollback of {doc_id}: {e}"
                )

    async def _discard_pending_index_ops(
        self, *, skip_enqueue_owned: bool = True
    ) -> None:
        """Drop not-yet-flushed buffers on an aborting batch.

        Called when a batch aborts on an internal storage error. Each
        still-buffered KG/vector record belongs to a document that will be
        marked FAILED and fully reprocessed, so dropping the shared cross-file
        buffers is safe and stops the poisoned/stale records from being
        re-flushed by remaining in-flight documents or carried into the next
        batch.

        ``skip_enqueue_owned`` controls whether ``full_docs`` / ``doc_status``
        are cleared:

        * ``True`` (the file pipeline) — skip them. They are written by the
          concurrent ``apipeline_enqueue_documents`` path (under
          ``enqueue_serialize_lock``, which this cleanup does not hold), as
          ``full_docs.upsert -> index_done_callback -> doc_status.upsert``.
          Clearing ``full_docs``'s buffer in the window between an in-flight
          upload's upsert and its flush would drop the document body while the
          PENDING ``doc_status`` row still gets written, leaving an accepted
          document with no content. Those writes self-flush immediately, so
          skipping them discards nothing processing-owned.
        * ``False`` (direct, non-pipeline callers like ``ainsert_custom_chunks``
          via ``_insert_done_with_cleanup``) — clear them too. There is no
          concurrent-enqueue contract for these callers, and a permanent
          ``full_docs`` bulk failure (e.g. OpenSearch KV) must be cleared or it
          stays buffered and every later ``_insert_done()`` replays the same
          poisoned record. ``doc_status`` is immediate-write (no buffered
          backend overrides ``drop_pending_index_ops``), so dropping it is a
          no-op; only ``full_docs`` is meaningfully cleared. (Edge: a direct
          insert racing a concurrent enqueue mid-window could still drop that
          enqueue's in-flight body, but per-item backends only retain the
          failed item and the enqueue race is a pipeline-only concern.)

        The LLM response cache gets a final flush *before* its buffer is
        dropped, because — unlike regenerable KG data — re-running LLM calls
        is expensive, so cached results must be persisted maximally:

        * When the abort was NOT caused by the cache, the cache backend is
          healthy and this flush commits every still-buffered entry, leaving
          the buffer empty so the subsequent drop discards nothing persistable.
        * When a poisoned cache item is itself the abort cause (OpenSearch now
          raises on non-retryable bulk failures), the flush persists the
          writable entries (per-item backends pop successes) while the
          un-writable item stays buffered and the drop then clears it — so a
          bad cache entry cannot re-flush and re-abort every subsequent batch
          and wedge the pipeline.

        The cache's drop is ALWAYS upserts-only, on both paths: a buffered
        cache delete is a tombstone an already-returned deletion promised, a
        flush that returns does not prove it landed, and by the time one is
        buffered the document it belongs to is already gone.

        Backends that materialize writes in memory and only persist on a
        later save (FAISS / Nano) discard just the pending buffer here and do
        NOT roll back already-materialized-but-unsaved writes: the FAILED
        documents are reprocessed idempotently, so the rollback would be
        non-load-bearing and inconsistent with the server-backed backends
        (see those backends' ``drop_pending_index_ops`` docstrings).

        Best-effort throughout: a flush/clear failure is logged, not raised,
        so cleanup never masks the original abort cause.
        """
        # Reference before row, one last time, and BEFORE the loop: the loop
        # reaches text_chunks first and only DROPS its buffer, so a flush
        # placed beside the cache flush below would find nothing left. Commit
        # the chunk rows carrying this batch's llm_cache_list entries first, or
        # the cache flush publishes rows whose only reference is in a buffer
        # this cleanup is about to discard.
        #
        # When that commit does not land, the cache flush below is skipped:
        # here the buffer is dropped straight after, so the cached LLM results
        # are lost rather than deferred -- an accepted inconsistency, because
        # they are recomputed on the next run. An unreachable row holding
        # document text is not. See *LLM extraction cache reachability* in the
        # contract doc, ``docs/design/PurgeRecoveryContract.md``.
        # One fence over the whole cleanup: the pair below is the same shape
        # as _flush_storages', and a direct caller (_insert_done_with_cleanup)
        # can run this while the pipeline is live in the same process. The
        # pipeline's own workers are already joined when it reaches here, so
        # the acquire is normally uncontended.
        async with (
            get_extract_cache_fence(self.text_chunks)
            if (self.text_chunks is not None)
            else nullcontext()
        ):
            # Captured BEFORE the flush below: that flush is itself a retry of a
            # buffer the backend may have drained when it dropped the failed
            # operation, so it can report success over a reference that is gone.
            references_committed = not self._chunk_reference_commit_failed
            if self.text_chunks is not None and references_committed:
                try:
                    committed = await cast(
                        StorageNameSpace, self.text_chunks
                    ).index_done_callback()
                    references_committed = committed is not False
                    if (
                        references_committed
                        and await cast(
                            StorageNameSpace, self.text_chunks
                        ).has_pending_index_ops()
                    ):
                        # A successful return is not proof here. A per-item
                        # backend RETAINS retryable failures (408/429/5xx),
                        # logs a warning and returns normally -- accepted
                        # everywhere the retained ops replay on the next
                        # flush, but this cleanup DROPS that buffer a few
                        # lines below, so nothing ever replays them. Treat the
                        # retained reference as uncommitted: the cache is not
                        # flushed and its extract rows are quarantined instead
                        # of published over a buffer about to be discarded.
                        references_committed = False
                except Exception as e:
                    logger.error(
                        f"Failed to persist chunk cache references on abort: {e}"
                    )
                    references_committed = False
            if not references_committed:
                logger.error(
                    "Skipping the LLM cache flush on abort: this batch's chunk "
                    "references are not on disk (the commit failed, or it returned "
                    "with operations still buffered) and this cleanup drops both "
                    "buffers next. Cached results from healthy documents in the "
                    "batch are lost with it and recomputed on the next run"
                )

            for storage_inst in self._index_storages():
                if skip_enqueue_owned and (
                    storage_inst is self.full_docs or storage_inst is self.doc_status
                ):
                    # enqueue-owned (see docstring): skipped for the file pipeline
                    # to avoid racing a concurrent enqueue; direct callers pass
                    # skip_enqueue_owned=False so a poisoned full_docs op is cleared.
                    continue
                if storage_inst is self.llm_response_cache and references_committed:
                    # Persist what can still be written, then fall through to drop
                    # whatever could not (a poisoned item) so it cannot wedge the
                    # next batch.
                    try:
                        await cast(StorageNameSpace, storage_inst).index_done_callback()
                    except Exception as e:
                        logger.error(f"Failed to persist LLM cache on abort: {e}")
                try:
                    if storage_inst is self.llm_response_cache:
                        # The cache NEVER goes through drop_pending_index_ops:
                        # that takes the buffered DELETES with the upserts, and
                        # a cache tombstone is a promise an already-returned
                        # ``adelete_by_doc_id(delete_llm_cache=True)`` made.
                        # The flush above does not clear them either -- a
                        # per-item backend RETAINS a retryable delete and
                        # returns normally -- so a healthy reference commit is
                        # no reason to drop one. By then the document, its
                        # status and its chunks are gone, so discarding the
                        # tombstone leaves the row holding the document prompt
                        # with no recovery path at all.
                        #
                        # Which UPSERTS go still depends on the references.
                        # Everything when they landed: the batch is being
                        # abandoned and those rows are recomputable. Only the
                        # reference-carrying types when they did not, because
                        # the rest name no chunk, cannot be orphaned, and the
                        # next cache commit publishes them.
                        await cast(StorageNameSpace, storage_inst).drop_pending_upserts(
                            cache_types=(
                                None
                                if references_committed
                                else set(_REFERENCE_CARRYING_CACHE_TYPES)
                            )
                        )
                    else:
                        await cast(
                            StorageNameSpace, storage_inst
                        ).drop_pending_index_ops()
                except Exception as e:
                    logger.error(
                        f"Failed to discard pending ops on "
                        f"{type(storage_inst).__name__}: {e}"
                    )

    async def _record_chunk_reference_commit_failure(self, reason: str) -> None:
        """Record a failed `text_chunks` commit and quarantine what it orphaned.

        Two backends, two mechanisms, one trigger — call this wherever a chunk
        commit may have lost a reference, never set the flag or drop the
        buffer separately. On an exception, gate the call on
        `flush_may_have_lost_reference`: a backend that proved its raise
        dropped nothing has taken this situation away, and quarantining anyway
        discards paid-for LLM calls nothing could have orphaned.

        * On a per-item backend (`OpenSearchKVStorage`) an unclassified raise
          means the operation was PERMANENTLY rejected and already removed
          from the buffer: `_flush_pending_kv_ops` retains retryable failures
          silently, and its two raises that drop nothing say so in their type.
          The reference is gone for good, so the buffered cache rows naming it
          can never become reachable — deferring them only postpones
          publishing an orphan, which the next successful pair commit would do. Their UPSERTS are dropped instead; buffered
          deletes are kept, being tombstones an already-returned deletion
          promised.
        * On a snapshot backend (`JsonKVStorage`) the drop is a base-class
          no-op and the references are still in the shared dict, so the flag's
          deferral is the mechanism that works: the next pair commit publishes
          both.

        Best effort: a failure here is logged, never raised, so it cannot mask
        the flush failure that brought us in. See *LLM extraction cache
        reachability* in the contract doc,
        ``docs/design/PurgeRecoveryContract.md``.
        """
        self._chunk_reference_commit_failed = True
        if self.llm_response_cache is None:
            return
        try:
            # Upserts ONLY. ``drop_pending_index_ops`` would take the buffered
            # DELETES with them, and a cache tombstone is a promise some
            # already-returned operation made: ``adelete_by_doc_id`` with
            # ``delete_llm_cache=True`` buffers them, flushes with a plain
            # ``_insert_done`` precisely so they are not discarded, and reports
            # success after logging a flush error. Dropping one there would
            # leave the rows this whole ordering exists to make deletable on
            # disk with nothing left to find them. Backends that cannot
            # separate the two do nothing and fall back to deferral.
            #
            # Reference-carrying types ONLY: the buffer is shared by the whole
            # process, so an untyped drop would also take the query-answer rows
            # that a concurrent (or this very) query just paid an LLM call for,
            # and those name no chunk at all.
            dropped = await cast(
                StorageNameSpace, self.llm_response_cache
            ).drop_pending_upserts(cache_types=set(_REFERENCE_CARRYING_CACHE_TYPES))
        except Exception as e:
            logger.error(f"Failed to quarantine pending LLM cache rows: {e}")
        else:
            # Tri-state, by identity: None is "this backend cannot discard",
            # 0 is "it can and had nothing buffered". Reading 0 as the former
            # is the defect this whole log split exists to avoid -- it would
            # describe a snapshot backend's deferral on a per-item one that
            # had simply already been emptied.
            if dropped is None:
                logger.error(
                    f"Chunk cache references did not commit ({reason}); the LLM cache "
                    "commit is deferred until a full ordered pair lands. Nothing was "
                    "discarded: this backend keeps the rows and their references "
                    "together, so the next pair commit publishes both"
                )
            elif dropped:
                logger.error(
                    f"Chunk cache references did not commit ({reason}); discarded "
                    f"{dropped} buffered extract cache rows that name them -- every "
                    "one buffered in this process, not just the failing document's. "
                    "They are recomputed on the next run; an unreachable row holding "
                    "document text would not be"
                )
            else:
                logger.error(
                    f"Chunk cache references did not commit ({reason}); no extract "
                    "cache rows were buffered, so nothing is unreachable and nothing "
                    "was discarded"
                )

    async def _flush_storages(
        self, storages: list, *, strict_references: bool = False
    ) -> None:
        """Flush the given storage instances — a narrow, named flush barrier.

        Failure paths and write-ahead barriers must be able to
        flush a specific subset of storages (e.g. only the two recovery
        indexes) instead of the unconditional all-storage ``_insert_done``,
        which on a partially-failed operation would blindly flush partial
        work into every store. ``_insert_done`` delegates here with the full
        ``_index_storages()`` list.

        Raises ``IndexFlushError`` (carrying driver name + namespace) for the
        first failed flush after every flush has run to completion;
        ``CancelledError`` propagates as-is. A flush that returns an explicit
        ``False`` -- a DECLINED commit, which discards the pending mutation --
        counts as a failure here; see ``_flush_one``.

        The one exception to "every flush runs" is ``llm_response_cache``, which
        is chained AFTER ``text_chunks`` and therefore skipped when that one
        fails -- deliberately, and only a deferral: both buffers keep their
        pending state for the next commit, and the aborting-batch cleanup in
        ``_discard_pending_index_ops`` flushes the cache before dropping it.

        ``strict_references`` additionally withholds the cache when the chunk
        commit RETURNED but left operations buffered. Pass it ONLY from a
        caller that has no next commit -- ``_commit_cache_pair_before_finalize``
        is the only one today. Every other caller must leave it False; why
        that is not merely a conservative default is in *LLM extraction cache
        reachability*, ``docs/design/PurgeRecoveryContract.md``.
        """

        async def _flush_one(storage_inst) -> None:
            # Wrap each flush so a failure carries the driver name + namespace.
            # The pipeline uses this to abort the batch with an actionable
            # reason instead of misattributing a shared-buffer flush error to
            # whichever document happened to trigger index_done_callback.
            try:
                committed = await cast(
                    StorageNameSpace, storage_inst
                ).index_done_callback()
                if committed is False:
                    # A DECLINED commit, not a failed one: the backend refused
                    # to write because the file on disk has moved past the
                    # snapshot it holds, and it discarded the in-memory
                    # mutation to converge on that file
                    # (``NetworkXStorage.index_done_callback``'s first block).
                    # The mutation is gone, so acknowledging the flush would
                    # mark the document PROCESSED with its graph writes
                    # dropped and nothing to recover them from. Raising sends
                    # the batch through the FAILED path, whose reprocessing
                    # re-extracts and re-writes it -- the only route by which
                    # the discarded work comes back.
                    #
                    # Identity, not truthiness: ``BaseGraphStorage``'s
                    # signature is ``-> None`` and every other backend returns
                    # nothing, so only an explicit ``False`` is an answer.
                    # Same rule as ``utils_graph._commit_graph_or_raise``.
                    raise RuntimeError(
                        "index_done_callback declined the commit: the storage "
                        "reloaded a newer snapshot from disk and discarded the "
                        "pending mutation"
                    )
            except Exception as e:
                if storage_inst is self.text_chunks and flush_may_have_lost_reference(
                    e
                ):
                    # Sticky, because the failure does not survive in anything
                    # else. A per-item backend DROPS a permanently-failed
                    # operation from its buffer before raising, so every later
                    # retry of this namespace finds an empty buffer and reports
                    # success -- the failure epilogue's and the aborting-batch
                    # cleanup's alike. The exception cannot carry it either: it
                    # is only one of several gathered results and need not be
                    # the one that propagates. Cleared only by a full
                    # ordered pair commit -- _flush_cache_after_references
                    # below, or _query_done -- since only that proves the
                    # pair is consistent again.
                    await self._record_chunk_reference_commit_failure(
                        f"{type(storage_inst).__name__} flush failed"
                    )
                elif storage_inst is self.text_chunks:
                    # The backend proved this raise discarded nothing, so the
                    # two reasons the record exists both fall away: a later
                    # retry of this namespace is a truthful witness again
                    # (there is no drained buffer to report success over), and
                    # every already-published reference is durable. Recording
                    # it anyway would quarantine extract rows that nothing can
                    # orphan -- paid-for LLM calls thrown away, and on the
                    # aborting-batch path thrown away for good. The cache
                    # commit is still withheld HERE, by the chain below.
                    logger.error(
                        f"{type(storage_inst).__name__} flush failed without "
                        f"losing a chunk reference: {e}. The LLM cache commit "
                        "is deferred to the next ordered pair; nothing was "
                        "quarantined"
                    )
                namespace = getattr(storage_inst, "final_namespace", None) or getattr(
                    storage_inst, "namespace", ""
                )
                raise IndexFlushError(type(storage_inst).__name__, namespace, e) from e

        # Await every flush to completion (return_exceptions=True) before
        # raising. With the default gather, the first IndexFlushError is
        # propagated while sibling flush coroutines keep running detached —
        # they could commit records or race _discard_pending_index_ops after
        # the abort decision, and a second failing sibling would surface as a
        # "Task exception was never retrieved" warning. Collecting all results
        # first makes teardown deterministic and lets us report every failure.
        async def _flush_cache_after_references() -> None:
            # Reference before row, applied at the commit layer. An extract
            # cache row is reachable only through the owning chunk's
            # llm_cache_list, so committing the cache while the chunk rows are
            # still buffered can strand a row holding document text: on
            # OpenSearch a permanent bulk failure DROPS the chunk operation
            # before raising, so the reference is not even retained for a
            # retry. Chaining just this pair keeps every other namespace
            # concurrent, so the ordering costs one flush of latency rather
            # than a serialised commit. See *LLM extraction cache
            # reachability* in the contract doc,
            # ``docs/design/PurgeRecoveryContract.md``.
            # Fence out the extraction writers for the duration of the pair.
            # Chaining orders the two COMMITS; it does not stop a concurrent
            # document from attaching and writing in the gap between them,
            # which on a snapshot-at-commit backend publishes a cache row whose
            # reference postdates the chunk snapshot. The writer side is in
            # ``use_llm_func_with_cache``; the lock and why an in-process one
            # suffices are in ``get_extract_cache_fence``.
            async with get_extract_cache_fence(self.text_chunks):
                await _flush_one(self.text_chunks)
                if (
                    strict_references
                    and await cast(
                        StorageNameSpace, self.text_chunks
                    ).has_pending_index_ops()
                ):
                    # The commit returned, but a per-item backend kept its
                    # retryable failures buffered. For a caller with a next
                    # commit that is an accepted residue -- the retained
                    # operations replay and the pair converges. This caller has
                    # none: publishing the cache here strands its extract rows
                    # for good, and the quarantine downstream cannot reach a
                    # row already on disk. Record it instead, which also
                    # quarantines the rows that are still buffered, and leave
                    # the cache uncommitted.
                    await self._record_chunk_reference_commit_failure(
                        "chunk operations still buffered at the final commit"
                    )
                    return
                await _flush_one(self.llm_response_cache)
            # Both landed, in order: the namespaces are consistent again and
            # the sticky failure above is retired. Only a full ordered pair
            # may clear it (``_query_done`` is the other one) -- a standalone
            # text_chunks flush elsewhere proves nothing, since it may be
            # retrying a buffer the backend already drained.
            self._chunk_reference_commit_failed = False

        pending = [inst for inst in storages if inst is not None]
        # Identity, never ``in``: the storage classes are dataclasses, so ``==``
        # compares fields and two distinct namespaces can compare equal.
        chain_pair = (
            self.text_chunks is not None
            and any(inst is self.text_chunks for inst in pending)
            and self.llm_response_cache is not None
            and any(inst is self.llm_response_cache for inst in pending)
        )
        if chain_pair:
            pending = [
                inst
                for inst in pending
                if inst is not self.text_chunks and inst is not self.llm_response_cache
            ]

        results = await asyncio.gather(
            *[_flush_one(inst) for inst in pending],
            *([_flush_cache_after_references()] if chain_pair else []),
            return_exceptions=True,
        )
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:
            # A cooperative cancellation must propagate as-is, not be reported
            # as a storage flush failure (_flush_one's `except Exception` does
            # not catch CancelledError, so it lands here as a result).
            for exc in errors:
                if isinstance(exc, asyncio.CancelledError):
                    raise exc
            # Report the text_chunks failure preferentially. The chained pair
            # is appended after the other tasks, so gather would otherwise put
            # an unrelated namespace first and relegate the reference failure
            # to a log line -- which is the one an operator has to act on,
            # since it is the one that stops the cache from being committed.
            # Diagnostics only: the gate reads the sticky flag above, not this.
            chunk_namespace = (
                getattr(self.text_chunks, "final_namespace", None)
                or getattr(self.text_chunks, "namespace", "")
                if self.text_chunks is not None
                else None
            )
            errors.sort(
                key=lambda exc: (
                    not (
                        isinstance(exc, IndexFlushError)
                        and chunk_namespace is not None
                        and exc.namespace == chunk_namespace
                    )
                )
            )
            for extra in errors[1:]:
                logger.error(f"Additional index flush failure: {extra}")
            if isinstance(errors[0], IndexFlushError):
                errors[0].additional_failures = tuple(errors[1:])
            raise errors[0]

    async def _insert_done(
        self, pipeline_status=None, pipeline_status_lock=None
    ) -> None:
        await self._flush_storages(self._index_storages())

        log_message = "In memory DB persist to disk"
        logger.info(log_message)

        if pipeline_status is not None and pipeline_status_lock is not None:
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = log_message
                append_pipeline_history(pipeline_status, log_message)

    async def _require_tracking_commit_landed(
        self, storages: list[Any] | None = None
    ) -> None:
        """Fail when chunk tracking is still buffered after a commit returned.

        Call it after ``_insert_done()`` and BEFORE the PROCESSED write, from a
        caller that holds the pipeline ``busy`` reservation and has a failure
        path that discards the buffers (the document pipeline's batch abort,
        ``ainsert_custom_chunks``' ``op_failed`` branch, the admin-write
        gate's failure exit for ``ainsert_custom_kg``). It never discards
        anything itself: on the pipeline other in-flight documents share the
        buffer, and dropping their rows before the abort flag is set lets one
        of them reach PROCESSED with its tracking gone.

        A tracking row is a whole row produced by read-modify-write. Retained
        in a per-process buffer past ``busy`` (``OpenSearchKVStorage`` keeps a
        retryable bulk failure and returns normally), it lands later over
        whatever another worker committed in between and erases that writer's
        attribution. So a retained write is re-flushed a few times with
        backoff while ``busy`` is still held, and when it still does not land
        the caller fails with ``IndexFlushError``: the same path, and the same
        recovery, as a tracking flush that raised. Only storages declaring
        ``buffers_writes_per_process`` are asked. See *Per-process tracking
        buffers* in ``docs/design/PipelineConcurrencyContract.md``.

        ``storages`` replaces the default set (the two tracking stores) for
        another whole-row read-modify-write with the same hazard: a
        custom-chunk patch passes ``full_docs`` after appending to it.
        """
        label = "chunk tracking" if storages is None else "the commit"
        if storages is None:
            storages = [
                getattr(self, "entity_chunks", None),
                getattr(self, "relation_chunks", None),
            ]
        storages = [
            storage_inst
            for storage_inst in storages
            if storage_inst is not None
            and getattr(type(storage_inst), "buffers_writes_per_process", False)
        ]
        retained: list = []
        for attempt in range(_TRACKING_RETAINED_FLUSH_RETRIES + 1):
            retained = [
                storage_inst
                for storage_inst in storages
                if await storage_inst.has_retained_writes()
            ]
            if not retained or attempt == _TRACKING_RETAINED_FLUSH_RETRIES:
                break
            delay = _TRACKING_RETAINED_FLUSH_BACKOFF_SECONDS * (2**attempt)
            logger.warning(
                f"{label.capitalize()} kept a transiently failed write buffered "
                f"({', '.join(str(s.namespace) for s in retained)}); "
                f"re-flushing in {delay:.1f}s "
                f"(attempt {attempt + 1}/{_TRACKING_RETAINED_FLUSH_RETRIES})"
            )
            await asyncio.sleep(delay)
            await self._flush_storages(retained)
        if not retained:
            return
        storage_inst = retained[0]
        namespace = getattr(storage_inst, "final_namespace", None) or getattr(
            storage_inst, "namespace", ""
        )
        cause = RuntimeError(
            f"{label} was not made durable: the storage kept a "
            "transiently failed write buffered after "
            f"{_TRACKING_RETAINED_FLUSH_RETRIES} re-flushes"
        )
        raise IndexFlushError(type(storage_inst).__name__, namespace, cause) from cause

    async def _insert_done_retrying_transient(
        self, pipeline_status: dict, pipeline_status_lock
    ) -> None:
        """``_insert_done`` for the document pipeline, re-run on a transient failure.

        Call it only while holding the pipeline ``busy`` reservation, where a
        failed flush otherwise aborts the whole batch. A flush is re-run in
        place, after each delay of ``_TRANSIENT_FLUSH_RETRY_DELAYS_SECONDS``,
        only when ``is_replayable_flush_failure`` holds: EVERY storage that
        failed failed while embedding (``PendingEmbeddingError``, buffer
        intact) and transiently (timeout, connection error, throttling 429,
        5xx). A storage that failed in any other way may have dropped part of
        its buffer (a graph save that reloaded, a bulk item rejected for
        good), and a re-run would then succeed over the loss and write
        PROCESSED. Any other failure, and the last replayable one, is raised
        unchanged: it is never swallowed. A cancellation (the user's, or a
        sibling document's abort), checked before and during each wait, stops
        the retry by raising the flush failure itself, never
        ``PipelineCancelledException``: the flush did fail, and only the
        failure path marks the batch an internal abort, which is what makes
        the pipeline discard the shared buffers once its workers stop. See
        *Transient flush failures* in
        ``docs/design/PipelineConcurrencyContract.md``.
        """
        delays = _TRANSIENT_FLUSH_RETRY_DELAYS_SECONDS
        for attempt in range(len(delays) + 1):
            try:
                await self._insert_done()
                return
            except IndexFlushError as exc:
                if attempt == len(delays) or not is_replayable_flush_failure(exc):
                    raise
                if await self._cancellation_requested(
                    pipeline_status, pipeline_status_lock
                ):
                    raise
                delay = delays[attempt]
                logger.warning(
                    f"Index flush failed transiently ({exc}); re-flushing in "
                    f"{delay:.0f}s (attempt {attempt + 1}/{len(delays)})"
                )
                deadline = time.monotonic() + delay
                while (remaining := deadline - time.monotonic()) > 0:
                    await asyncio.sleep(min(remaining, 1.0))
                    if await self._cancellation_requested(
                        pipeline_status, pipeline_status_lock
                    ):
                        raise

    async def _insert_done_with_cleanup(self) -> None:
        """``_insert_done`` for UPSERT-oriented direct (non-pipeline) callers,
        discarding the pending buffers on a flush failure.

        The file pipeline aborts and calls ``_discard_pending_index_ops()``
        centrally, but direct insert callers (custom KG / chunks insert) have
        no such cleanup. Without it, a permanent flush failure leaves the
        poisoned op buffered — OpenSearch keeps a non-retryable bulk item;
        milvus/qdrant/postgres/mongo keep the whole buffer — and every later
        ``_insert_done()`` replays it, even after the caller submits otherwise
        valid work. Discard pending on ``IndexFlushError`` so the buffer is
        clean for the next attempt, then re-raise so the failure still
        surfaces to the caller.

        WARNING: do NOT use this on deletion paths. ``_discard_pending_index_ops``
        drops pending DELETES too, but deletes are not regenerable by
        reprocessing (the document is being removed, nothing re-issues them).
        Dropping them — while a deletion may still report success — would leave
        stale vectors/KV searchable. Deletion paths must use plain
        ``_insert_done`` so failed deletes stay buffered for a later retry.
        """
        try:
            await self._insert_done()
        except IndexFlushError:
            # Direct callers have no concurrent-enqueue contract, so clear
            # full_docs too (skip_enqueue_owned=False) — otherwise a permanent
            # full_docs bulk failure stays buffered and replays on every later
            # _insert_done().
            await self._discard_pending_index_ops(skip_enqueue_owned=False)
            raise

    def insert_custom_kg(
        self, custom_kg: dict[str, Any], full_doc_id: str = None
    ) -> None:
        _run_sync(
            lambda: self.ainsert_custom_kg(custom_kg, full_doc_id),
            sync_name="insert_custom_kg",
            async_name="ainsert_custom_kg",
            owning_loop=self._owning_loop,
        )

    async def ainsert_custom_kg(
        self,
        custom_kg: dict[str, Any],
        full_doc_id: str = None,
    ) -> None:
        """Insert caller-constructed KG objects directly into the stores.

        Entity names and relationship endpoints are normalized with the same
        contract used by document extraction before any storage write begins.
        Every ``file_path`` (on chunks, entities and relationships) is checked
        in that same phase against the rule graph attributes follow
        (``lightrag.utils.graph_attribute_value_rejection``): a value holding a
        lone surrogate, U+FFFE / U+FFFF or a control character other than tab,
        newline and carriage return raises ``ValueError`` and nothing is
        written. A chunk's path never reaches the graph, but the same source
        is stamped on the entities and relations taken from it.
        A chunk whose content is empty after control characters and surrounding
        whitespace are removed also raises ``ValueError`` before any write, and
        so does a relationship without a ``description`` or ``keywords`` key
        (an empty string is accepted).
        A relationship weight is bounded below by its number of distinct real
        evidence sources. Explicit weights may boost that baseline; omit the
        relationship ``source_id`` to use a fractional source-less weight.

        Writing an entity or relation that already exists replaces its
        description, type and keywords but MERGES its provenance: the custom
        chunk joins the ``entity_chunks`` / ``relation_chunks`` row, the graph
        ``source_id`` and ``file_path``, and an existing relationship endpoint
        gains the relationship's chunk. A merged relation keeps
        ``max(custom weight, stored weight, evidence count)``. Without the
        merge, deleting an earlier document would delete the curated object
        with it (see ``docs/ProgramingWithCore.md``, *Insert Custom KG*).

        .. warning:: (direct-writer audit)
           This path is OUTSIDE the document-level recovery guarantee. It has
           no durable operation journal and does not prewrite
           ``full_entities`` / ``full_relations`` recovery anchors, so a
           crash or partial failure mid-call can leave graph/vector/tracking
           contributions that per-document purge, retry, and scan rollback
           cannot discover. Use the journaled ingestion paths (``ainsert`` /
           ``ainsert_custom_chunks``) when crash recovery matters; the
           offline ``lightrag.tools.kg_integrity_repair`` audit can
           reconstruct anchors for data written here after the fact.
        """
        # Direct KG write path — refuse on a fenced workspace (recovery_required)
        # like the other SDK mutations, before touching any storage.
        await self._raise_if_recovery_required()

        # The eighth admin writer: a public graph writer that
        # takes only per-key locks and has no router busy check, so without the
        # gate it reproduces the mid-flow reload discard through a documented
        # hole. The gate covers the graph writes AND the commit in the finally.
        async with self._admin_write_gate("ainsert_custom_kg"):
            update_storage = False
            # The cancellation this call is unwinding on, if any. Recorded by
            # the handler below rather than read from ``sys.exc_info()`` in the
            # ``finally``: on the SUCCESS path that call returns whatever
            # exception an enclosing frame happens to be handling, and stamping
            # a stranger's cancellation would put this flush's durability claim
            # on an operation that has nothing to do with it.
            interrupted: BaseException | None = None
            try:
                from lightrag.utils_graph import (
                    _persist_graph_updates,
                    apply_relation_weight_floor,
                    relation_evidence_source_ids,
                    validate_relation_weight,
                )

                def _normalize_custom_kg_entity_name(value: Any, *, field: str) -> str:
                    if not isinstance(value, str):
                        raise ValueError(f"Custom KG {field} must be a string")
                    normalized_value = normalize_entity_name(value)
                    if not normalized_value:
                        raise ValueError(
                            f"Custom KG {field} cannot be empty after normalization"
                        )
                    return normalized_value

                def _validate_custom_kg_file_path(value: Any, *, field: str) -> None:
                    # Checked on the normalized value, the one the stores get.
                    # Rejected rather than cleaned, like a REST document source:
                    # the graph guard refuses these values on an entity or
                    # relation anyway, and on a chunk some stores fail the
                    # write while others silently store a cleaned name.
                    rejection = graph_attribute_value_rejection(
                        normalize_document_file_path(value)
                    )
                    if rejection is not None:
                        raise ValueError(f"Custom KG {field} {rejection}")

                # Validate and canonicalize the complete identifier set before
                # chunks or graph objects are written. Copies keep the caller's
                # custom_kg payload unchanged.
                # Materialized once: the build below walks the chunks again,
                # and a one-shot iterable would arrive there exhausted.
                custom_chunks = list(custom_kg.get("chunks", []))
                for index, chunk_data in enumerate(custom_chunks):
                    _validate_custom_kg_file_path(
                        chunk_data.get("file_path", "custom_kg"),
                        field=f"chunks[{index}].file_path",
                    )

                normalized_entities: list[dict[str, Any]] = []
                for index, entity_data in enumerate(custom_kg.get("entities", [])):
                    _validate_custom_kg_file_path(
                        entity_data.get("file_path", "custom_kg"),
                        field=f"entities[{index}].file_path",
                    )
                    normalized_entity_data = dict(entity_data)
                    normalized_entity_data["entity_name"] = (
                        _normalize_custom_kg_entity_name(
                            entity_data["entity_name"],
                            field=f"entities[{index}].entity_name",
                        )
                    )
                    normalized_entities.append(normalized_entity_data)

                normalized_relationships: list[dict[str, Any]] = []
                for index, relationship_data in enumerate(
                    custom_kg.get("relationships", [])
                ):
                    _validate_custom_kg_file_path(
                        relationship_data.get("file_path", "custom_kg"),
                        field=f"relationships[{index}].file_path",
                    )
                    # Read only when the edge is built, after chunks, tracking
                    # rows and nodes are written: a missing key found there
                    # would leave those writes behind.
                    for key in ("description", "keywords"):
                        if key not in relationship_data:
                            raise ValueError(
                                f"Custom KG relationships[{index}].{key} is required"
                            )
                    normalized_relationship_data = dict(relationship_data)
                    normalized_relationship_data["src_id"] = (
                        _normalize_custom_kg_entity_name(
                            relationship_data["src_id"],
                            field=f"relationships[{index}].src_id",
                        )
                    )
                    normalized_relationship_data["tgt_id"] = (
                        _normalize_custom_kg_entity_name(
                            relationship_data["tgt_id"],
                            field=f"relationships[{index}].tgt_id",
                        )
                    )
                    # Compared after normalization, because the normalized values
                    # are the ones written as the graph edge below: two spellings
                    # that canonicalize to the same name are the same self-loop.
                    # Extraction drops self-loops (operate.py) and amerge_entities
                    # refuses to form one, so accepting them here would make this
                    # the only path that puts src == tgt into the graph.
                    if (
                        normalized_relationship_data["src_id"]
                        == normalized_relationship_data["tgt_id"]
                    ):
                        raise ValueError(
                            f"Custom KG relationships[{index}] is a self-loop on "
                            f"'{normalized_relationship_data['src_id']}': src_id and "
                            "tgt_id must be different entities"
                        )
                    source_id = relationship_data.get("source_id", "")
                    # This is still a custom-KG alias rather than the graph edge's
                    # persisted source_id. Validate its shape now, but defer the
                    # evidence floor until chunk_to_source_map resolves the alias.
                    relation_evidence_source_ids(source_id)
                    normalized_relationship_data["source_id"] = source_id
                    normalized_relationship_data["weight"] = validate_relation_weight(
                        relationship_data.get("weight", 1.0),
                        "",
                        context=f"Custom KG relationships[{index}]",
                    )
                    normalized_relationships.append(normalized_relationship_data)

                # Insert chunks into vector storage
                all_chunks_data: dict[str, dict[str, str]] = {}
                chunk_to_source_map: dict[str, str] = {}

                def _build_custom_kg_chunks() -> None:
                    """Encode and assemble every custom-KG chunk in one hop.

                    ``self.tokenizer`` is shared with the chunking executor, and
                    this entry point is gated by neither max_parallel_insert nor the
                    pipeline busy flag, so leaving the loop here would let it encode
                    concurrently with a document being chunked.
                    """
                    for index, chunk_data in enumerate(custom_chunks):
                        chunk_content = strip_control_characters(
                            chunk_data["content"]
                        ).strip()
                        if not chunk_content:
                            raise ValueError(
                                f"Custom KG chunks[{index}].content must contain text "
                                "after normalization"
                            )
                        source_id = chunk_data["source_id"]
                        file_path = normalize_document_file_path(
                            chunk_data.get("file_path", "custom_kg")
                        )
                        tokens = len(self.tokenizer.encode(chunk_content))
                        chunk_order_index = (
                            0
                            if "chunk_order_index" not in chunk_data.keys()
                            else chunk_data["chunk_order_index"]
                        )
                        chunk_id = compute_mdhash_id(chunk_content, prefix="chunk-")

                        chunk_entry = {
                            "content": chunk_content,
                            "source_id": source_id,
                            "tokens": tokens,
                            "chunk_order_index": chunk_order_index,
                            "full_doc_id": full_doc_id
                            if full_doc_id is not None
                            else source_id,
                            "file_path": file_path,
                            "status": DocStatus.PROCESSED,
                        }
                        all_chunks_data[chunk_id] = chunk_entry
                        chunk_to_source_map[source_id] = chunk_id

                await run_in_chunking_executor(_build_custom_kg_chunks)

                # Validate the source IDs that will actually be persisted. Custom
                # KG relationships refer to chunk aliases, and even a historical
                # no-source placeholder can be a real alias that resolves to a
                # chunk hash. This second pass must run before the chunk upserts
                # below so an invalid mapped relation leaves every storage clean.
                for index, relationship_data in enumerate(normalized_relationships):
                    source_alias = relationship_data["source_id"]
                    source_id = (
                        chunk_to_source_map.get(source_alias, "UNKNOWN")
                        if source_alias
                        else ""
                    )
                    relationship_data["source_id"] = source_id
                    relationship_data["weight"] = validate_relation_weight(
                        relationship_data["weight"],
                        source_id,
                        context=f"Custom KG relationships[{index}]",
                    )

                if all_chunks_data:
                    update_storage = True
                    await asyncio.gather(
                        self.chunks_vdb.upsert(all_chunks_data),
                        self.text_chunks.upsert(all_chunks_data),
                    )

                # Keep the last declaration for each entity_name so batch backends
                # preserve the old serial upsert semantics deterministically.
                deduped_entities: dict[str, dict[str, Any]] = {}
                for entity_data in normalized_entities:
                    entity_name = entity_data["entity_name"]
                    deduped_entities.pop(entity_name, None)
                    deduped_entities[entity_name] = entity_data

                # Insert entities into knowledge graph (batch for performance)
                all_entities_data: list[dict[str, str]] = []
                entity_nodes: list[tuple[str, dict[str, str]]] = []
                for entity_data in deduped_entities.values():
                    entity_name = entity_data["entity_name"]
                    entity_type = entity_data.get("entity_type", "UNKNOWN")
                    description = entity_data.get(
                        "description", "No description provided"
                    )
                    source_chunk_id = entity_data.get("source_id", "UNKNOWN")
                    source_id = chunk_to_source_map.get(source_chunk_id, "UNKNOWN")
                    file_path = normalize_document_file_path(
                        entity_data.get("file_path", "custom_kg")
                    )

                    if source_id == "UNKNOWN":
                        logger.warning(
                            f"Entity '{entity_name}' has an UNKNOWN source_id. Please check the source mapping."
                        )

                    node_data: dict[str, str] = {
                        "entity_id": entity_name,
                        "entity_type": entity_type,
                        "description": description,
                        "source_id": source_id,
                        "file_path": file_path,
                        "created_at": int(time.time()),
                    }
                    entity_nodes.append((entity_name, node_data))
                    node_data_copy = dict(node_data)
                    node_data_copy["entity_name"] = entity_name
                    all_entities_data.append(node_data_copy)
                    update_storage = True

                # Relationship storage is undirected, so keep only the last update
                # for each endpoint pair regardless of order.
                deduped_relationships: dict[tuple[str, str], dict[str, Any]] = {}
                for relationship_data in normalized_relationships:
                    src_id = relationship_data["src_id"]
                    tgt_id = relationship_data["tgt_id"]
                    relation_key = tuple(sorted((src_id, tgt_id)))
                    deduped_relationships.pop(relation_key, None)
                    deduped_relationships[relation_key] = relationship_data

                # Coarse-grained keyed lock covering every entity name and every
                # relationship endpoint this batch will write. Keys collide with
                # the per-entity and sorted([src, tgt]) edge locks held by the
                # doc-ingest pipeline (operate.py:_locked_process_entity_name and
                # _locked_process_edges) in the same namespace, so a concurrent
                # insert_custom_kg waits behind an in-flight document ingest
                # rather than racing it. Two concurrent custom-KG inserts that
                # touch overlapping entities likewise mutually exclude here.
                # An empty batch skips the lock entirely — nothing to serialise on.
                lock_key_set: set[str] = {
                    entity_name for entity_name, _ in entity_nodes
                }
                for relationship_data in deduped_relationships.values():
                    lock_key_set.add(relationship_data["src_id"])
                    lock_key_set.add(relationship_data["tgt_id"])

                workspace = self.workspace or ""
                namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"

                async def _merge_existing_provenance(
                    global_config: dict[str, Any],
                ) -> dict[str, Any]:
                    """Fold this call's chunks into the objects already stored.

                    The caller's description, type and keywords replace the
                    stored ones, but provenance is MERGED the way the pipeline
                    merge does it: each tracking row (the purge's authority)
                    gains the custom chunks, an entity also gains the chunks of
                    the relationships naming it, and the graph ``source_id`` /
                    ``file_path`` keep what earlier documents contributed.
                    Without this, deleting an earlier document finds no
                    remaining source in the tracking row and deletes the
                    curated object with it.

                    Mutates ``entity_nodes`` / ``all_entities_data`` in place
                    and returns what the writes below need: the tracking rows,
                    the merged edge fields keyed by the sorted endpoint pair,
                    the updated stored endpoints, and the ``source_id`` of each
                    placeholder endpoint.
                    """
                    limit_method = global_config["source_ids_limit_method"]

                    def _merge_paths(existing: Any, new: str) -> str:
                        return _merge_custom_kg_file_paths(
                            existing,
                            new,
                            max_file_paths=global_config["max_file_paths"],
                            placeholder=global_config["file_path_more_placeholder"],
                            limit_method=limit_method,
                        )

                    def _merge_tracking(
                        stored_row: Any, stored_source_id: Any, new_ids: list[str]
                    ) -> tuple[list[str], bool]:
                        baseline = _tracked_chunk_ids(stored_row, stored_source_id)
                        full = merge_source_ids(baseline, new_ids)
                        changed = bool(full) and (
                            not has_chunk_tracking_row(stored_row) or full != baseline
                        )
                        return full, changed

                    # Every chunk this call attributes to each entity: its own
                    # declaration first, then each relationship naming it.
                    entity_new_ids: dict[str, list[str]] = {
                        name: _real_graph_chunk_ids(node_data["source_id"])
                        for name, node_data in entity_nodes
                    }
                    first_relation_source: dict[str, str] = {}
                    for relationship_data in deduped_relationships.values():
                        for name in (
                            relationship_data["src_id"],
                            relationship_data["tgt_id"],
                        ):
                            entity_new_ids.setdefault(name, []).extend(
                                _real_graph_chunk_ids(relationship_data["source_id"])
                            )
                            first_relation_source.setdefault(
                                name, relationship_data["source_id"]
                            )

                    names = sorted(entity_new_ids)
                    stored_nodes: dict[str, dict] = {}
                    entity_rows: dict[str, Any] = {}
                    if names:
                        stored_nodes = (
                            await self.chunk_entity_relation_graph.get_nodes_batch(
                                names
                            )
                        )
                        entity_rows = dict(
                            zip(names, await self.entity_chunks.get_by_ids(names))
                        )

                    explicit = {name: node_data for name, node_data in entity_nodes}
                    entity_vdb_data = {
                        dp["entity_name"]: dp for dp in all_entities_data
                    }
                    entity_tracking: dict[str, dict[str, Any]] = {}
                    endpoint_updates: list[tuple[str, dict[str, Any]]] = []
                    placeholder_source_ids: dict[str, str] = {}
                    for name in names:
                        stored = stored_nodes.get(name)
                        full, changed = _merge_tracking(
                            entity_rows.get(name),
                            stored.get("source_id") if stored else None,
                            entity_new_ids[name],
                        )
                        if changed:
                            entity_tracking[name] = {
                                "chunk_ids": full,
                                "count": len(full),
                            }
                        limited = apply_source_ids_limit(
                            full,
                            global_config["max_source_ids_per_entity"],
                            limit_method,
                            identifier=f"`{name}`",
                        )
                        merged_source_id = GRAPH_FIELD_SEP.join(limited)
                        node_data = explicit.get(name)
                        if node_data is not None:
                            if merged_source_id:
                                node_data["source_id"] = merged_source_id
                            if stored is not None:
                                node_data["file_path"] = _merge_paths(
                                    stored.get("file_path"), node_data["file_path"]
                                )
                            entity_vdb_data[name]["source_id"] = node_data["source_id"]
                            entity_vdb_data[name]["file_path"] = node_data["file_path"]
                        elif stored is not None:
                            # An existing endpoint keeps its own fields and
                            # only gains the relationships' chunks.
                            if merged_source_id and merged_source_id != stored.get(
                                "source_id"
                            ):
                                endpoint_updates.append(
                                    (name, {**stored, "source_id": merged_source_id})
                                )
                        else:
                            placeholder_source_ids[name] = (
                                merged_source_id or first_relation_source[name]
                            )

                    relation_tracking: dict[str, dict[str, Any]] = {}
                    merged_edges: dict[tuple[str, str], dict[str, Any]] = {}
                    pairs = list(deduped_relationships)
                    if pairs:
                        # Every pair is read, in one batch call. Endpoint
                        # absence is NOT proof of edge absence: data written
                        # before both endpoints were materialized (MongoDB,
                        # OpenSearch) can hold an edge whose endpoint has no
                        # node, and skipping it would overwrite its weight and
                        # source_id instead of merging them.
                        stored_edges = (
                            await self.chunk_entity_relation_graph.get_edges_batch(
                                [{"src": src, "tgt": tgt} for src, tgt in pairs]
                            )
                        )
                        row_keys = [make_relation_chunk_key(*pair) for pair in pairs]
                        relation_rows = dict(
                            zip(
                                row_keys,
                                await self.relation_chunks.get_by_ids(row_keys),
                            )
                        )
                    for pair in pairs:
                        relationship_data = deduped_relationships[pair]
                        row_key = make_relation_chunk_key(*pair)
                        stored_edge = stored_edges.get(pair) or stored_edges.get(
                            (pair[1], pair[0])
                        )
                        full, changed = _merge_tracking(
                            relation_rows.get(row_key),
                            stored_edge.get("source_id") if stored_edge else None,
                            _real_graph_chunk_ids(relationship_data["source_id"]),
                        )
                        if changed:
                            relation_tracking[row_key] = {
                                "chunk_ids": full,
                                "count": len(full),
                            }
                        if stored_edge is None:
                            continue
                        limited = apply_source_ids_limit(
                            full,
                            global_config["max_source_ids_per_relation"],
                            limit_method,
                            identifier=f"`{pair[0]}`~`{pair[1]}`",
                        )
                        source_id = (
                            GRAPH_FIELD_SEP.join(limited)
                            if limited
                            else relationship_data["source_id"]
                        )
                        # The weight contract: never below the evidence count of
                        # the stored edge, and an existing weight (accumulated
                        # by earlier merges) is not lowered by a curated one.
                        try:
                            stored_weight = float(stored_edge.get("weight"))
                        except (TypeError, ValueError):
                            stored_weight = 0.0
                        if not math.isfinite(stored_weight) or stored_weight < 0:
                            stored_weight = 0.0
                        merged_edges[pair] = {
                            "source_id": source_id,
                            "weight": apply_relation_weight_floor(
                                max(relationship_data["weight"], stored_weight),
                                source_id,
                            ),
                            "file_path": _merge_paths(
                                stored_edge.get("file_path"),
                                normalize_document_file_path(
                                    relationship_data.get("file_path", "custom_kg")
                                ),
                            ),
                        }
                    return {
                        "entity_tracking": entity_tracking,
                        "relation_tracking": relation_tracking,
                        "merged_edges": merged_edges,
                        "endpoint_updates": endpoint_updates,
                        "placeholder_source_ids": placeholder_source_ids,
                    }

                async def _do_graph_and_vdb_writes() -> None:
                    # Skipped entirely when there is nothing to insert (e.g. a
                    # chunks-only custom_kg) — _build_global_config is real
                    # work callers with no entities/relationships should not
                    # pay for. Built at most once per call and shared by the
                    # provenance merge and both VDB payloads below.
                    if not (all_entities_data or deduped_relationships):
                        return
                    global_config = self._build_global_config()
                    provenance = await _merge_existing_provenance(global_config)
                    entity_tracking = provenance["entity_tracking"]
                    relation_tracking = provenance["relation_tracking"]
                    merged_edges = provenance["merged_edges"]
                    endpoint_updates = provenance["endpoint_updates"]
                    placeholder_source_ids = provenance["placeholder_source_ids"]
                    # Construct and verify the entity VDB payload BEFORE the
                    # first graph mutation below (entity_nodes batch upsert): if
                    # truncation fails (a deterministic, non-retryable
                    # content-shape problem), nothing has been written yet. The
                    # actual VDB upsert I/O still happens after all graph writes,
                    # at the end of this function.
                    data_for_entities_vdb: dict[str, Any] = {}
                    if all_entities_data:
                        data_for_entities_vdb = {
                            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                                "content": _truncate_vdb_content(
                                    dp["entity_name"] + "\n" + dp["description"],
                                    global_config,
                                    f"entity:{dp['entity_name']}",
                                ),
                                "entity_name": dp["entity_name"],
                                "source_id": dp["source_id"],
                                "description": dp["description"],
                                "entity_type": dp["entity_type"],
                                "file_path": dp.get("file_path", "custom_kg"),
                            }
                            for dp in all_entities_data
                        }
                    # A stored endpoint that only gains chunks keeps its vector
                    # in step with its node, as the pipeline's relation merge
                    # does.
                    for name, stored in endpoint_updates:
                        data_for_entities_vdb[
                            compute_mdhash_id(name, prefix="ent-")
                        ] = {
                            "content": _truncate_vdb_content(
                                f"{name}\n{stored.get('description') or ''}",
                                global_config,
                                f"entity:{name}",
                            ),
                            "entity_name": name,
                            "source_id": stored["source_id"],
                            "description": stored.get("description") or "",
                            "entity_type": stored.get("entity_type") or "UNKNOWN",
                            "file_path": stored.get("file_path") or "custom_kg",
                        }

                    # Tracking rows are written AND committed under the keyed
                    # lock, before the first graph mutation, as every admin
                    # creation path does (see ``_persist_graph_updates``):
                    # - committing after the lock is released would let the
                    #   next writer of the same keys on another worker read the
                    #   old row from a per-process-buffered KV backend and drop
                    #   this call's addition when it merges its own;
                    # - an immediate-write graph backend makes the node durable
                    #   at once, so a row still in a buffer would leave an
                    #   object durable without the row carrying its attribution.
                    # The rows only GAIN chunks, so an interruption between here
                    # and the graph writes leaves an object retained, never
                    # lost, and a retry rewrites the same rows.
                    if entity_tracking:
                        await self.entity_chunks.upsert(entity_tracking)
                    if relation_tracking:
                        await self.relation_chunks.upsert(relation_tracking)
                    if entity_tracking or relation_tracking:
                        await _persist_graph_updates(
                            entity_chunks_storage=self.entity_chunks
                            if entity_tracking
                            else None,
                            relation_chunks_storage=self.relation_chunks
                            if relation_tracking
                            else None,
                            context="ainsert_custom_kg",
                        )

                    # Batch insert entities (reduces N serial awaits to 1).
                    # Writing entity_nodes here (before the relationship-endpoint
                    # discovery below) means has_nodes_batch naturally sees them,
                    # so a relationship endpoint that is also one of this batch's
                    # own explicit entities is never mistaken for a missing node.
                    if entity_nodes or endpoint_updates:
                        await self.chunk_entity_relation_graph.upsert_nodes_batch(
                            [*entity_nodes, *endpoint_updates]
                        )

                    # Insert relationships into knowledge graph (batch for performance)
                    all_relationships_data: list[dict[str, str]] = []
                    edge_list: list[tuple[str, str, dict[str, str]]] = []

                    # Batch check which relationship endpoints exist (1 await instead of 2M)
                    needed_node_ids: set[str] = set()
                    for relationship_data in deduped_relationships.values():
                        needed_node_ids.add(relationship_data["src_id"])
                        needed_node_ids.add(relationship_data["tgt_id"])

                    existing_nodes = (
                        await self.chunk_entity_relation_graph.has_nodes_batch(
                            list(needed_node_ids)
                        )
                    )

                    # Create missing nodes in batch
                    missing_nodes: list[tuple[str, dict[str, str]]] = []
                    for relationship_data in deduped_relationships.values():
                        src_id = relationship_data["src_id"]
                        tgt_id = relationship_data["tgt_id"]
                        source_id = relationship_data["source_id"]
                        file_path = normalize_document_file_path(
                            relationship_data.get("file_path", "custom_kg")
                        )
                        # An existing edge keeps the provenance merged above;
                        # placeholder endpoints still get this call's source.
                        merged_edge = merged_edges.get(tuple(sorted((src_id, tgt_id))))
                        edge_source_id = (
                            merged_edge["source_id"] if merged_edge else source_id
                        )
                        edge_file_path = (
                            merged_edge["file_path"] if merged_edge else file_path
                        )
                        edge_weight = (
                            merged_edge["weight"]
                            if merged_edge
                            else relationship_data["weight"]
                        )

                        if source_id == "UNKNOWN":
                            logger.warning(
                                f"Relationship from '{src_id}' to '{tgt_id}' has an UNKNOWN source_id. Please check the source mapping."
                            )

                        for need_insert_id in [src_id, tgt_id]:
                            if need_insert_id not in existing_nodes:
                                node_source_id = placeholder_source_ids.get(
                                    need_insert_id, source_id
                                )
                                missing_nodes.append(
                                    (
                                        need_insert_id,
                                        {
                                            "entity_id": need_insert_id,
                                            "source_id": node_source_id,
                                            "description": "UNKNOWN",
                                            "entity_type": "UNKNOWN",
                                            "file_path": file_path,
                                            "created_at": int(time.time()),
                                        },
                                    )
                                )
                                # The endpoint gets its vector with its node,
                                # as the pipeline's relation merge does: an
                                # endpoint without one is unreachable by
                                # entity retrieval, and a graph whose every
                                # node lacks one fails the coverage gate.
                                data_for_entities_vdb[
                                    compute_mdhash_id(need_insert_id, prefix="ent-")
                                ] = {
                                    "content": _truncate_vdb_content(
                                        f"{need_insert_id}\nUNKNOWN",
                                        global_config,
                                        f"entity:{need_insert_id}",
                                    ),
                                    "entity_name": need_insert_id,
                                    "source_id": node_source_id,
                                    "description": "UNKNOWN",
                                    "entity_type": "UNKNOWN",
                                    "file_path": file_path,
                                }
                                existing_nodes.add(need_insert_id)

                        normalized_src_id, normalized_tgt_id = sorted((src_id, tgt_id))

                        edge_data = {
                            "weight": edge_weight,
                            "description": relationship_data["description"],
                            "keywords": relationship_data["keywords"],
                            "source_id": edge_source_id,
                            "file_path": edge_file_path,
                            "created_at": int(time.time()),
                        }
                        edge_list.append((src_id, tgt_id, edge_data))

                        all_relationships_data.append(
                            {
                                "src_id": normalized_src_id,
                                "tgt_id": normalized_tgt_id,
                                "description": relationship_data["description"],
                                "keywords": relationship_data["keywords"],
                                "source_id": edge_source_id,
                                "weight": edge_weight,
                                "file_path": edge_file_path,
                                "created_at": int(time.time()),
                            }
                        )

                    # Construct and verify the relationship VDB payload BEFORE
                    # the graph mutations below (missing-node + edge batch
                    # upserts): if truncation fails, nothing has been written
                    # yet. The actual VDB upsert I/O still happens after all
                    # graph writes, at the end of this function. Reuses the
                    # entity-side global_config built above via closure — that
                    # guard (`all_entities_data or deduped_relationships`)
                    # already covers this branch, since non-empty
                    # all_relationships_data implies non-empty
                    # deduped_relationships.
                    data_for_rels_vdb: dict[str, Any] = {}
                    if all_relationships_data:
                        data_for_rels_vdb = {
                            compute_mdhash_id(
                                dp["src_id"] + dp["tgt_id"], prefix="rel-"
                            ): {
                                "src_id": dp["src_id"],
                                "tgt_id": dp["tgt_id"],
                                "source_id": dp["source_id"],
                                "content": _truncate_vdb_content(
                                    f"{dp['keywords']}\t{dp['src_id']}\n{dp['tgt_id']}\n{dp['description']}",
                                    global_config,
                                    f"relation:{dp['src_id']}-{dp['tgt_id']}",
                                ),
                                "keywords": dp["keywords"],
                                "description": dp["description"],
                                "weight": dp["weight"],
                                "file_path": dp.get("file_path", "custom_kg"),
                            }
                            for dp in all_relationships_data
                        }

                    # Batch insert missing placeholder nodes
                    if missing_nodes:
                        await self.chunk_entity_relation_graph.upsert_nodes_batch(
                            missing_nodes
                        )

                    # Batch insert edges
                    if edge_list:
                        await self.chunk_entity_relation_graph.upsert_edges_batch(
                            edge_list
                        )

                    legacy_rel_ids_to_delete = sorted(
                        {
                            rel_id
                            for dp in all_relationships_data
                            for rel_id in make_relation_vdb_ids(
                                dp["src_id"], dp["tgt_id"]
                            )[1:]
                        }
                    )

                    # Parallel VDB upserts (was serial in original)
                    await asyncio.gather(
                        self.entities_vdb.upsert(data_for_entities_vdb),
                        self.relationships_vdb.upsert(data_for_rels_vdb),
                    )

                    if legacy_rel_ids_to_delete:
                        await self.relationships_vdb.delete(legacy_rel_ids_to_delete)

                if lock_key_set:
                    if entity_nodes or deduped_relationships:
                        update_storage = True
                    async with get_storage_keyed_lock(
                        sorted(lock_key_set),
                        namespace=namespace,
                        enable_logging=False,
                    ):
                        await _do_graph_and_vdb_writes()
                else:
                    # No entities, no relationships — nothing to serialise on.
                    await _do_graph_and_vdb_writes()

            except Exception as e:
                logger.error(f"Error in ainsert_custom_kg: {e}")
                raise
            except BaseException as exc:
                # A cancellation -- the hold ceiling's, a disconnected client's.
                # Recorded, never handled: the flush below has to know it is
                # running under one. ``except Exception`` above cannot see it.
                interrupted = exc
                raise
            finally:
                if update_storage:
                    # This runs while a cancellation may already be propagating
                    # (the hold ceiling's, a disconnected client's). The flush
                    # still happens: the writes above are in memory, so it is
                    # the OWED commit finishing, exactly as
                    # ``_finish_deferring_cancellation`` lets an in-flight one
                    # finish rather than tearing it apart.
                    #
                    # What must not happen is the caller then being told nothing
                    # landed. This commit STARTS after the cancellation was
                    # delivered, so no cancellation is pending for
                    # ``_wait_deferring_cancellation`` to withhold and stamp,
                    # and ``_AdminHoldCeiling`` would report "no commit of its
                    # own is known to have completed" over a custom KG that is
                    # on disk. Stamp the very exception that is propagating --
                    # only after the flush returns, so the claim is true.
                    await self._insert_done_with_cleanup()
                    if interrupted is not None:
                        mark_cancellation_deferred(interrupted)
            # Success path only: every failure exit has already propagated, and
            # the gate drops the buffered tracking writes on those.
            if update_storage:
                await self._require_tracking_commit_landed()

    def query(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> str | AsyncIterator[str]:
        """
        Perform a sync query.

        Args:
            query (str): The query to be executed.
            param (QueryParam): Configuration parameters for query execution.
            system_prompt (Optional[str]): Custom answer template for fine-tuned control over the
                system's behavior. Defaults to None, which uses PROMPTS["rag_response"]
                (PROMPTS["naive_rag_response"] in ``naive`` mode). The retrieved context
                fills either ``{context_data}`` or ``{content_data}`` in every mode.

        Returns:
            str | AsyncIterator[str]: The same value :meth:`aquery` returns.
                With ``param.stream=False`` this is always a ``str``. With
                ``param.stream=True`` it is an ``AsyncIterator[str]`` when
                the answer is streamed, and still a ``str`` on a query-cache
                hit, when no context is found, or when the model does not
                stream.

            There is no synchronous stream: the iterator can only be consumed
            with ``async for``. Streaming callers should use
            ``await aquery(...)``; synchronous scripts that need text should
            pass ``stream=False``.

        Raises:
            Exception: a failed query raises, as in :meth:`aquery_llm`.
        """
        return _run_sync(
            lambda: self.aquery(query, param, system_prompt),
            sync_name="query",
            async_name="aquery",
            owning_loop=self._owning_loop,
        )

    async def aquery(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> str | AsyncIterator[str]:
        """
        Perform a async query (backward compatibility wrapper).

        This function is now a wrapper around aquery_llm that maintains backward compatibility
        by returning only the LLM response content in the original format.

        Args:
            query (str): The query to be executed.
            param (QueryParam): Configuration parameters for query execution.
            system_prompt (Optional[str]): Custom answer template for fine-tuned control over the
                system's behavior. Defaults to None, which uses PROMPTS["rag_response"]
                (PROMPTS["naive_rag_response"] in ``naive`` mode). The retrieved context
                fills either ``{context_data}`` or ``{content_data}`` in every mode.

        Returns:
            str | AsyncIterator[str]: The LLM response content.
                - Non-streaming: Returns str
                - Streaming: Returns AsyncIterator[str]

        Raises:
            Exception: a failed query raises, as in :meth:`aquery_llm`; it is
            never returned as ``None`` or an empty string.
        """
        # Call the new aquery_llm function to get complete results
        result = await self.aquery_llm(query, param, system_prompt)

        # Extract and return only the LLM response for backward compatibility
        llm_response = result.get("llm_response", {})

        if llm_response.get("is_streaming"):
            return llm_response.get("response_iterator")
        else:
            return llm_response.get("content", "")

    def query_data(
        self,
        query: str,
        param: QueryParam = QueryParam(),
    ) -> dict[str, Any]:
        """
        Synchronous data retrieval API: returns structured retrieval results without LLM generation.

        This function is the synchronous version of aquery_data, providing the same functionality
        for users who prefer synchronous interfaces.

        Args:
            query: Query text for retrieval.
            param: Query parameters controlling retrieval behavior (same as aquery).

        Returns:
            dict[str, Any]: Same structured data result as aquery_data.
        """
        return _run_sync(
            lambda: self.aquery_data(query, param),
            sync_name="query_data",
            async_name="aquery_data",
            owning_loop=self._owning_loop,
        )

    async def aquery_data(
        self,
        query: str,
        param: QueryParam = QueryParam(),
    ) -> dict[str, Any]:
        """
        Asynchronous data retrieval API: returns structured retrieval results without LLM generation.

        This function reuses the same logic as aquery but stops before LLM generation,
        returning the final processed entities, relationships, and chunks data that would be sent to LLM.

        Args:
            query: Query text for retrieval.
            param: Query parameters controlling retrieval behavior (same as aquery).

        Returns:
            dict[str, Any]: Structured data result in the following format:

            **Success Response:**
            ```python
            {
                "status": "success",
                "message": "Query executed successfully",
                "data": {
                    "entities": [
                        {
                            "entity_name": str,      # Entity identifier
                            "entity_type": str,      # Entity category/type
                            "description": str,      # Entity description
                            "source_id": str,        # Source chunk references
                            "file_path": str,        # Origin file path
                            "created_at": str,       # Creation timestamp
                            "reference_id": str      # Reference identifier for citations
                        }
                    ],
                    "relationships": [
                        {
                            "src_id": str,           # Source entity name
                            "tgt_id": str,           # Target entity name
                            "description": str,      # Relationship description
                            "keywords": str,         # Relationship keywords
                            "weight": float,         # Evidence floor plus optional boost
                            "source_id": str,        # Source chunk references
                            "file_path": str,        # Origin file path
                            "created_at": str,       # Creation timestamp
                            "reference_id": str      # Reference identifier for citations
                        }
                    ],
                    "chunks": [
                        {
                            "content": str,          # Document chunk content
                            "file_path": str,        # Origin file path
                            "chunk_id": str,         # Unique chunk identifier
                            "reference_id": str      # Reference identifier for citations
                        }
                    ],
                    "references": [
                        {
                            "reference_id": str,     # Reference identifier
                            "file_path": str         # Corresponding file path
                        }
                    ]
                },
                "metadata": {
                    "query_mode": str,           # Query mode used ("local", "global", "hybrid", "mix", "naive", "bypass")
                    "keywords": {
                        "high_level": List[str], # High-level keywords extracted
                        "low_level": List[str]   # Low-level keywords extracted
                    },
                    "processing_info": {
                        "total_entities_found": int,        # Total entities before truncation
                        "total_relations_found": int,       # Total relations before truncation
                        "entities_after_truncation": int,   # Entities after token truncation
                        "relations_after_truncation": int,  # Relations after token truncation
                        "merged_chunks_count": int,          # Chunks before final processing
                        "final_chunks_count": int            # Final chunks in result
                    }
                }
            }
            ```

            **Query Mode Differences:**
            - **local**: Focuses on entities and their related chunks based on low-level keywords
            - **global**: Focuses on relationships and their connected entities based on high-level keywords
            - **hybrid**: Combines local and global results using round-robin merging
            - **mix**: Includes knowledge graph data plus vector-retrieved document chunks
            - **naive**: Only vector-retrieved chunks, entities and relationships arrays are empty
            - **bypass**: All data arrays are empty, used for direct LLM queries

            ** processing_info is optional and may not be present in all responses, especially when query result is empty**

            **Failure Response:**
            ```python
            {
                "status": "failure",
                "message": str,  # Error description
                "data": {}       # Empty data object
            }
            ```

            **Common Failure Cases:**
            - Empty query string
            - A graph query has no usable keywords and, in mix mode, no vector hits
            - Query returns empty dataset
            - Missing tokenizer or system configuration errors

        Note:
            The function adapts to the new data format from convert_to_user_format where
            actual data is nested under the 'data' field, with 'status' and 'message'
            fields at the top level.
        """
        # `bypass` skips retrieval, so the RAG minimum does not apply to it —
        # but no mode may forward an empty prompt to the LLM.
        query = validate_query_not_empty(query)
        if param.mode != "bypass":
            query = validate_rag_query(query)
            validate_query_top_k(param.top_k, param.chunk_top_k)
        doc_ids = (
            None
            if param.doc_ids is None
            else await validate_query_doc_ids(param, self.doc_status, self.chunks_vdb)
        )

        global_config = self._build_global_config()

        # Create a copy of param to avoid modifying the original
        data_param = QueryParam(
            mode=param.mode,
            only_need_context=True,  # Skip LLM generation, only get context and data
            only_need_prompt=False,
            response_type=param.response_type,
            stream=False,  # Data retrieval doesn't need streaming
            top_k=param.top_k,
            chunk_top_k=param.chunk_top_k,
            max_entity_tokens=param.max_entity_tokens,
            max_relation_tokens=param.max_relation_tokens,
            max_total_tokens=param.max_total_tokens,
            hl_keywords=param.hl_keywords,
            ll_keywords=param.ll_keywords,
            conversation_history=param.conversation_history,
            user_prompt=param.user_prompt,
            disable_user_prompt_prefix=param.disable_user_prompt_prefix,
            enable_rerank=param.enable_rerank,
            include_retrieval_diagnostics=param.include_retrieval_diagnostics,
            doc_ids=list(doc_ids) if doc_ids is not None else None,
        )

        # Both retrieval paths return None when all evidence is lost. Keep
        # the trace here so that it survives that exit without changing the
        # no-result contract for callers that generate an answer.
        diagnostics = {} if data_param.include_retrieval_diagnostics else None
        query_result = None

        if data_param.mode in ["local", "global", "hybrid", "mix"]:
            logger.debug(f"[aquery_data] Using kg_query for mode: {data_param.mode}")
            query_result = await kg_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                data_param,  # Use data_param with only_need_context=True
                global_config,
                hashing_kv=self.llm_response_cache,
                system_prompt=None,
                diagnostics=diagnostics,
                chunks_vdb=self.chunks_vdb,
                chunk_kg_refs=self.chunk_kg_refs,
            )
        elif data_param.mode == "naive":
            logger.debug(f"[aquery_data] Using naive_query for mode: {data_param.mode}")
            query_result = await naive_query(
                query,
                self.chunks_vdb,
                data_param,  # Use data_param with only_need_context=True
                global_config,
                hashing_kv=self.llm_response_cache,
                system_prompt=None,
                diagnostics=diagnostics,
                text_chunks_db=self.text_chunks,
            )
        elif data_param.mode == "bypass":
            logger.debug("[aquery_data] Using bypass mode")
            # bypass mode returns empty data using convert_to_user_format
            empty_raw_data = convert_to_user_format(
                [],  # no entities
                [],  # no relationships
                [],  # no chunks
                [],  # no references
                "bypass",
            )
            query_result = QueryResult(content="", raw_data=empty_raw_data)
        else:
            raise ValueError(f"Unknown mode {data_param.mode}")

        # A result without raw_data is the canned fail_response that kg_query
        # and naive_query return before any retrieval runs (e.g. no keywords
        # could be extracted from the query); report it like an empty result.
        if query_result is None or not query_result.raw_data:
            no_result_message = "Query returned no results"
            if data_param.mode == "naive":
                no_result_message = "No relevant document chunks found."
            final_data: dict[str, Any] = {
                "status": "failure",
                "message": no_result_message,
                "data": {},
                "metadata": {
                    "failure_reason": "no_results",
                    "mode": data_param.mode,
                },
            }
            # Still empty if we stopped before search (e.g. no keywords).
            if diagnostics:
                final_data["metadata"]["retrieval_diagnostics"] = diagnostics
            logger.info("[aquery_data] Query returned no results.")
        else:
            # Extract raw_data from QueryResult
            final_data = query_result.raw_data

            # Log final result counts - adapt to new data format from convert_to_user_format
            if "data" in final_data:
                data_section = final_data["data"]
                entities_count = len(data_section.get("entities", []))
                relationships_count = len(data_section.get("relationships", []))
                chunks_count = len(data_section.get("chunks", []))
                logger.debug(
                    f"[aquery_data] Final result: {entities_count} entities, {relationships_count} relationships, {chunks_count} chunks"
                )
            else:
                logger.warning("[aquery_data] No data section found in query result")

        await self._query_done()
        return final_data

    async def aquery_llm(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
        progress_callback=None,
    ) -> dict[str, Any]:
        """
        Asynchronous complete query API: returns structured retrieval results with LLM generation.

        This function performs a single query operation and returns both structured data and LLM response,
        based on the original aquery logic to avoid duplicate calls.

        Args:
            query: Query text for retrieval and LLM generation.
            param: Query parameters controlling retrieval and LLM behavior.
            system_prompt: Optional custom system prompt for LLM generation.

        Returns:
            dict[str, Any]: Complete response with structured data and LLM response.
            A query that finds nothing returns ``status == "failure"`` with
            ``metadata["failure_reason"] == "no_results"`` and the canned
            ``PROMPTS["fail_response"]`` as content.

        Raises:
            Exception: whatever retrieval or the answering LLM call raised (a
            timeout, a connection or provider error). A failed query is never
            returned as a result, so it cannot be mistaken for an empty answer.
            A streamed answer can still fail while it is being iterated; that
            error is raised by the iterator.
        """
        # `bypass` skips retrieval, so the RAG minimum does not apply to it —
        # but no mode may forward an empty prompt to the LLM.
        query = validate_query_not_empty(query)
        if param.mode != "bypass":
            query = validate_rag_query(query)
            validate_query_top_k(param.top_k, param.chunk_top_k)
        doc_ids = (
            None
            if param.doc_ids is None
            else await validate_query_doc_ids(param, self.doc_status, self.chunks_vdb)
        )
        if doc_ids is not None:
            # A copy: the caller's QueryParam keeps the ids as given.
            param = replace(param, doc_ids=list(doc_ids))

        logger.debug(f"[aquery_llm] Query param: {param}")

        global_config = self._build_global_config()

        query_result = None

        if param.mode in ["local", "global", "hybrid", "mix"]:
            query_result = await kg_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                self.text_chunks,
                param,
                global_config,
                hashing_kv=self.llm_response_cache,
                system_prompt=system_prompt,
                chunks_vdb=self.chunks_vdb,
                progress_callback=progress_callback,
                chunk_kg_refs=self.chunk_kg_refs,
            )
        elif param.mode == "naive":
            query_result = await naive_query(
                query,
                self.chunks_vdb,
                param,
                global_config,
                hashing_kv=self.llm_response_cache,
                system_prompt=system_prompt,
                text_chunks_db=self.text_chunks,
                progress_callback=progress_callback,
            )
        elif param.mode == "bypass":
            # Bypass mode: directly use LLM without knowledge retrieval.
            # It is an interactive answer like kg/naive queries, so it takes
            # the same query priority on the query role queue.
            use_llm_func = partial(
                global_config["role_llm_funcs"]["query"],
                _priority=DEFAULT_QUERY_PRIORITY,
            )

            param.stream = True if param.stream is None else param.stream
            response = await use_llm_func(
                query,
                system_prompt=system_prompt,
                history_messages=param.conversation_history,
                enable_cot=True,
                stream=param.stream,
            )
            # A reasoning trace with no answer is a failed generation.
            reject_reasoning_only_answer(response)
            # isinstance, not exact type: a truncated non-streaming
            # response arrives as TruncatedResponse (a str subclass) and
            # must not be misclassified as a streaming iterator.
            if isinstance(response, str):
                return {
                    "status": "success",
                    "message": "Bypass mode LLM non streaming response",
                    "data": {},
                    "metadata": {},
                    "llm_response": {
                        "content": response,
                        "response_iterator": None,
                        "is_streaming": False,
                        "llm_generated": True,
                    },
                }
            else:
                return {
                    "status": "success",
                    "message": "Bypass mode LLM streaming response",
                    "data": {},
                    "metadata": {},
                    "llm_response": {
                        "content": None,
                        "response_iterator": response,
                        "is_streaming": True,
                        "llm_generated": True,
                    },
                }
        else:
            raise ValueError(f"Unknown mode {param.mode}")

        await self._query_done()

        # A result without raw_data is the canned fail_response that
        # kg_query and naive_query return before any retrieval runs (e.g.
        # no keywords could be extracted); report it like an empty result,
        # the same way aquery_data does.
        if query_result is None or not query_result.raw_data:
            return {
                "status": "failure",
                "message": "Query returned no results",
                "data": {},
                "metadata": {
                    "failure_reason": "no_results",
                    "mode": param.mode,
                },
                "llm_response": {
                    "content": PROMPTS["fail_response"],
                    "response_iterator": None,
                    "is_streaming": False,
                    # Canned text: no answering LLM was invoked.
                    "llm_generated": False,
                },
            }

        # Extract structured data from query result
        raw_data = query_result.raw_data
        raw_data["llm_response"] = {
            "content": query_result.content if not query_result.is_streaming else None,
            "response_iterator": query_result.response_iterator
            if query_result.is_streaming
            else None,
            "is_streaming": query_result.is_streaming,
            "llm_generated": query_result.llm_generated,
        }

        return raw_data

    def query_llm(
        self,
        query: str,
        param: QueryParam = QueryParam(),
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """
        Synchronous complete query API: returns structured retrieval results with LLM generation.

        This function is the synchronous version of aquery_llm, providing the same functionality
        for users who prefer synchronous interfaces.

        Args:
            query: Query text for retrieval and LLM generation.
            param: Query parameters controlling retrieval and LLM behavior.
            system_prompt: Optional custom system prompt for LLM generation.

        Returns:
            dict[str, Any]: Same complete response format as aquery_llm.

        Raises:
            Exception: a failed query raises, as in :meth:`aquery_llm`.
        """
        return _run_sync(
            lambda: self.aquery_llm(query, param, system_prompt),
            sync_name="query_llm",
            async_name="aquery_llm",
            owning_loop=self._owning_loop,
        )

    async def _query_done(self) -> bool:
        """Commit the query cache — ordered and fenced like every other one.

        A cache commit publishes the WHOLE namespace, so this one carries
        whatever extract rows the pipeline has buffered and must not run
        unordered. Do not drop the chunk commit to save a round trip: it is
        not free on every backend, and what it costs and what could narrow it
        are under *What the OpenSearch KV refresh actually protects* in
        ``docs/design/PurgeRecoveryContract.md``.

        Never raises over the chunk half — a query must not fail over a commit
        it did not ask for. A failure there is recorded instead, and the
        recording quarantines every extract cache row buffered IN THIS
        PROCESS, not just this query's.

        Gate on THIS call's chunk commit, never on the recorded failure: this
        site returns before its own clear, so reading the record would let one
        transient failure suppress every later query cache commit for the life
        of a query-only worker. Retire the record when both halves land.

        Returns whether the cache half committed. A query ignores it; a caller
        that changed the cache itself (``aclear_query_cache``) must not report
        success on ``False``. A cache-half raise propagates either way.
        """
        if self.text_chunks is None:
            return await self.llm_response_cache.index_done_callback() is not False
        async with get_extract_cache_fence(self.text_chunks):
            try:
                committed = await self.text_chunks.index_done_callback()
            except Exception as e:
                logger.error(
                    f"Failed to commit chunk references before query cache: {e}"
                )
                if flush_may_have_lost_reference(e):
                    await self._record_chunk_reference_commit_failure(
                        "query-path flush"
                    )
                # Otherwise nothing was dropped, so there is nothing to
                # quarantine and no other site to warn: this commit simply did
                # not happen. Return either way -- the cache half must not run
                # without a chunk commit that returned.
                return False
            if committed is False:
                # A DECLINED commit discarded the mutation, so the references
                # are not on disk either -- recorded like every other failed
                # chunk commit, or the next ordered commit retries an empty
                # buffer, reports success and publishes the row.
                await self._record_chunk_reference_commit_failure(
                    "query-path commit declined"
                )
                logger.error(
                    "Skipping the query cache commit: chunk references are not on "
                    "disk, so it would publish extract rows nothing can reach"
                )
                return False
            # Gated on THIS call's chunk commit, not on the sticky flag. The
            # flag is the deferral mechanism for OTHER sites, which commit the
            # cache without committing the references first; here the
            # references were just committed, which is precisely the event the
            # deferral was waiting for. Reading the flag instead would make
            # this the one site that can never satisfy its own gate: it
            # returns before the clear below, so a query-only worker would
            # suppress every later query cache commit for the rest of its life
            # over one transient failure.
            cache_committed = await self.llm_response_cache.index_done_callback()
            # The pair landed in order, so the namespaces are consistent again
            # and a flag set by an earlier failure is retired here too. Only a
            # full pair may clear it -- see the docstring.
            self._chunk_reference_commit_failed = False
            return cache_committed is not False

    async def _update_delete_retry_state(
        self,
        doc_id: str,
        doc_status_data: dict[str, Any],
        *,
        deletion_stage: str,
        doc_llm_cache_ids: list[str],
        error_message: str | None = None,
        failed: bool,
    ) -> dict[str, Any]:
        """Persist deletion retry metadata and return the updated status record.

        Re-reads the record first, and writes only the fields it changes. The
        caller's ``doc_status_data`` is a snapshot taken before deletion began,
        and the purge that runs in between writes its journal into
        ``metadata`` through a targeted update — so upserting the whole stale
        snapshot would silently clobber that journal, which is precisely what
        keeps the retry from being refused for missing recovery anchors.

        For the same reason the re-read must never silently fall back to that
        snapshot. Strict where the backend supports it, so a read failure
        raises (every caller wraps this in its own try/except and settles for
        logging). A ``None`` — confirmed absent under strict reads, ambiguous
        otherwise — skips the write entirely: rebuilding ``metadata`` from the
        pre-deletion snapshot when the row is actually alive (a masked read
        failure) would erase the journal, and an unrecorded retry state is
        recoverable while a clobbered journal is a permanent 409. Retry-state
        metadata is diagnostics; the journal is load-bearing.
        """
        strict_reads = getattr(self.doc_status, "supports_strict_point_reads", False)
        current = await (
            self.doc_status.get_by_id_strict(doc_id)
            if strict_reads
            else self.doc_status.get_by_id(doc_id)
        )
        if not isinstance(current, dict):
            logger.warning(
                "Skipping deletion retry-state write for document %s: its "
                "doc_status row is %s",
                doc_id,
                "confirmed absent" if strict_reads else "absent or unreadable",
            )
            return doc_status_data
        base_record = current
        metadata = base_record.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        backup_cache_ids = normalize_string_list(
            metadata.get("deletion_llm_cache_ids", []),
            context=f"doc {doc_id} metadata.deletion_llm_cache_ids",
        )
        retry_cache_ids = doc_llm_cache_ids or backup_cache_ids

        updated_metadata = dict(metadata)
        if retry_cache_ids:
            updated_metadata["deletion_llm_cache_ids"] = retry_cache_ids
        updated_metadata["last_deletion_attempt_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        if failed:
            updated_metadata["deletion_failed"] = True
            updated_metadata["deletion_failure_stage"] = deletion_stage
        else:
            updated_metadata.pop("deletion_failed", None)
            updated_metadata.pop("deletion_failure_stage", None)

        changed_fields = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "metadata": updated_metadata,
            "error_msg": error_message if failed else "",
        }

        # Targeted update, and ``missing_ok`` so a record a concurrent delete
        # already removed is not resurrected as a zombie by this write.
        await self.doc_status.update_doc_status_fields(
            doc_id, changed_fields, missing_ok=True
        )
        return {**base_record, **changed_fields}

    async def _get_existing_llm_cache_ids(self, cache_ids: list[str]) -> list[str]:
        """Return cache IDs that still exist in cache storage.

        Some KV storage backends only log delete failures and return without
        raising, so callers must verify which records still exist after delete.

        Returns an empty list immediately if cache storage is unavailable.
        Callers must check storage availability independently before treating
        an empty result as a confirmed deletion.
        """
        if not self.llm_response_cache or not cache_ids:
            return []

        try:
            existing_records = await self.llm_response_cache.get_by_ids(cache_ids)
        except Exception as verification_error:
            raise Exception(
                f"Failed to verify LLM cache deletion "
                f"(delete may have succeeded): {verification_error}"
            ) from verification_error
        return [
            cache_id
            for cache_id, record in zip(cache_ids, existing_records)
            if record is not None
        ]

    async def aclear_cache(self) -> None:
        """Drop every row of the LLM response cache storage.

        Caller contract:
            ``drop`` is destructive and **not** serialized by the storage
            class, so this method inherits its contract: the caller MUST hold
            the pipeline ``busy`` reservation before invoking it. Clearing
            concurrently with an active document pipeline wipes the extraction
            rows the in-flight chunks already paid for -- a later reprocess
            re-bills every one of those LLM calls -- and leaves those chunks'
            ``llm_cache_list`` naming rows that no longer exist.

            The REST surface reaches this through
            ``DELETE /documents?clear_llm_cache=true``, which runs inside the
            destructive reservation. There is deliberately no endpoint that
            calls it without one. To clear only the query-answer cache, which
            needs no reservation, use ``aclear_query_cache``.

        Gotcha: clearing the cache beside documents that stay makes every
        later deletion re-extract, with the LLM, the surviving chunks it
        rebuilds from, and a re-extraction may name things differently. See
        *Deletion rebuild evidence* in
        ``docs/design/PurgeRecoveryContract.md``.

        Raises:
            Exception: propagated from the storage; the cache may be partly
                dropped. Re-run to finish it.

        Example:
            # Clear all cache (caller already holds the reservation)
            await rag.aclear_cache()
        """
        if not self.llm_response_cache:
            logger.warning("No cache storage configured")
            return

        # Under the fence for the whole drop, not just the flush after it.
        # ``JsonKVStorage.drop`` clears under its namespace lock, RELEASES
        # it, and only then commits; an extraction attaching and writing in
        # that gap has its row published by the drop's own commit while the
        # reference stays in memory. The reservation above is what keeps an
        # extraction from running at all; the fence is what makes the pair
        # atomic if one somehow does.
        async with (
            get_extract_cache_fence(self.text_chunks)
            if self.text_chunks is not None
            else nullcontext()
        ):
            result = await self.llm_response_cache.drop()

        # ``drop``'s own result is the whole answer, and no commit follows it.
        # ``BaseKVStorage.drop`` requires the implementation to persist
        # immediately (``JsonKVStorage.drop`` calls ``index_done_callback``
        # itself, inside its try, so a commit failure is already reported as
        # {"status": "error"}). A second commit here would be redundant, and
        # propagating ITS failure would report a cache that is durably cleared
        # as one that was not -- the misreport *Consistency without
        # transactions* rules out.
        #
        # A non-raising failure comes back as {"status": "error"}; the dict is
        # truthy either way, so check the status rather than the return value.
        # Raise instead of logging: the caller decides what a half-cleared
        # cache means for its operation, and a drop reported as done while
        # rows remain is the mirror silent failure.
        if isinstance(result, dict) and result.get("status") != "success":
            raise RuntimeError(
                "Failed to clear the LLM response cache: "
                f"{result.get('message', 'unknown error')}"
            )

        logger.info("Cleared all cache")

    def clear_cache(self) -> None:
        """Synchronous version of aclear_cache."""
        return _run_sync(
            lambda: self.aclear_cache(),
            sync_name="clear_cache",
            async_name="aclear_cache",
            owning_loop=self._owning_loop,
        )

    async def aclear_query_cache(
        self, cache_types: Iterable[str] = QUERY_CACHE_TYPES
    ) -> int:
        """Delete the query-answer cache rows of the given types, in every mode.

        Unlike ``aclear_cache`` this needs no pipeline reservation and is safe
        while documents are being ingested: ``query`` / ``keywords`` rows name
        no chunk, so nothing references them, and the pipeline never writes or
        reads them. Extraction rows are never touched.

        Caller contract:
            ``cache_types`` must be a non-empty subset of
            ``QUERY_CACHE_TYPES``; anything else raises ``ValueError`` before
            any row is deleted.

        Returns:
            The number of rows deleted. The deletion is committed when this
            returns.

        Raises:
            RuntimeError: the rows were deleted but the commit did not land,
                or landed only in part (on a deferred backend they are gone
                from memory or sit in a buffer, and return after a restart).
                Re-run to finish it.
            Exception: propagated from the storage; the cache may be partly
                cleared. Re-run to finish it.
        """
        types = set(cache_types)
        if not types or not types <= QUERY_CACHE_TYPES:
            raise ValueError(
                f"cache_types must be a non-empty subset of "
                f"{sorted(QUERY_CACHE_TYPES)}, got {sorted(types)}"
            )
        if not self.llm_response_cache:
            logger.warning("No cache storage configured")
            return 0

        deleted = await self.llm_response_cache.delete_by_cache_types(types)
        # A cache commit publishes the whole namespace, extract rows the
        # pipeline has buffered included, so it must be the ordered, fenced
        # pair a query commits -- never a bare index_done_callback. Unlike a
        # query, this caller needs the outcome.
        if not await self._query_done():
            raise RuntimeError(
                f"Deleted {deleted} {sorted(types)} cache rows, but the commit "
                "did not land: the ordered text_chunks -> llm_response_cache "
                "commit was withheld or declined. The rows may return after a "
                "restart; re-run to finish."
            )
        # A per-item backend keeps a retryable bulk failure buffered and
        # returns from the commit normally, so "it returned" is not "it
        # landed". has_retained_writes ignores what concurrent queries
        # buffered after that flush, so it does not fail a clean clear.
        if await self.llm_response_cache.has_retained_writes():
            raise RuntimeError(
                f"Deleted {deleted} {sorted(types)} cache rows, but the commit "
                "landed only in part: the cache storage kept operations it "
                "could not write. They stay buffered in this process and are "
                "lost with it; re-run to finish."
            )
        logger.info(f"Cleared {deleted} {sorted(types)} query cache rows")
        return deleted

    def clear_query_cache(self, cache_types: Iterable[str] = QUERY_CACHE_TYPES) -> int:
        """Synchronous version of aclear_query_cache."""
        return _run_sync(
            lambda: self.aclear_query_cache(cache_types),
            sync_name="clear_query_cache",
            async_name="aclear_query_cache",
            owning_loop=self._owning_loop,
        )

    async def aget_docs_by_ids(
        self, ids: str | list[str]
    ) -> dict[str, DocProcessingStatus]:
        """Retrieves the processing status for one or more documents by their IDs.

        Args:
            ids: A single document ID (string) or a list of document IDs (list of strings).

        Returns:
            A dictionary where keys are the document IDs for which a status was found,
            and values are the corresponding DocProcessingStatus objects. IDs that
            are not found in the storage will be omitted from the result dictionary.
        """
        if isinstance(ids, str):
            # Ensure input is always a list of IDs for uniform processing
            id_list = [ids]
        elif (
            ids is None
        ):  # Handle potential None input gracefully, although type hint suggests str/list
            logger.warning(
                "aget_docs_by_ids called with None input, returning empty dict."
            )
            return {}
        else:
            # Assume input is already a list if not a string
            id_list = ids

        # Return early if the final list of IDs is empty
        if not id_list:
            logger.debug("aget_docs_by_ids called with an empty list of IDs.")
            return {}

        # Create tasks to fetch document statuses concurrently using the doc_status storage
        tasks = [self.doc_status.get_by_id(doc_id) for doc_id in id_list]
        # Execute tasks concurrently and gather the results. Results maintain order.
        # Type hint indicates results can be DocProcessingStatus or None if not found.
        results_list: list[Optional[DocProcessingStatus]] = await asyncio.gather(*tasks)

        # Build the result dictionary, mapping found IDs to their statuses
        found_statuses: dict[str, DocProcessingStatus] = {}
        # Keep track of IDs for which no status was found (for logging purposes)
        not_found_ids: list[str] = []

        # Iterate through the results, correlating them back to the original IDs
        for i, status_obj in enumerate(results_list):
            doc_id = id_list[
                i
            ]  # Get the original ID corresponding to this result index
            if status_obj:
                # If a status object was returned (not None), add it to the result dict
                found_statuses[doc_id] = status_obj
            else:
                # If status_obj is None, the document ID was not found in storage
                not_found_ids.append(doc_id)

        # Log a warning if any of the requested document IDs were not found
        if not_found_ids:
            logger.warning(
                f"Document statuses not found for the following IDs: {not_found_ids}"
            )

        # Return the dictionary containing statuses only for the found document IDs
        return found_statuses

    async def _purge_doc_chunks_and_kg(
        self,
        doc_id: str,
        chunk_ids: list[str],
        *,
        pipeline_status: dict,
        pipeline_status_lock: Any,
    ) -> None:
        """Remove a document's chunks and clean up its knowledge-graph contributions.

        Thin wrapper over :py:meth:`_purge_kg_contributions` in whole-document
        mode: candidates are discovered from the per-doc ``full_entities`` /
        ``full_relations`` recovery rows and those rows are deleted at the
        end. See the primitive for the detailed contract.

        Used by:
            - The pipeline resume branch in ``process_document`` when a
              document whose content is already extracted is re-processed
              under different ``process_options``: chunks must be wiped and
              entities/relations rebuilt fresh.
            - Future deletion paths that want a focused "purge KG only"
              operation without the LLM-cache / doc_status / full_docs
              cleanup that ``adelete_by_doc_id`` also performs.
        """
        await self._purge_kg_contributions(
            doc_id,
            chunk_ids,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
        )

    @staticmethod
    def _patch_journal_candidates(
        status_doc: Any,
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
        """Candidates anchored only in an in-flight custom-chunk patch journal.

        A patch-mode merge passes no anchor storages — the journal IS that
        operation's recovery anchor — and its candidates are unioned into the
        base document's ``full_entities`` / ``full_relations`` rows only at
        commit. So between a failed patch and its rollback, these graph objects
        exist while no anchor row names them, and a whole-document purge that
        consulted the anchors alone would delete the staged chunks and leave
        the objects behind.
        """
        journal = doc_status_custom_chunk_patch(status_doc)
        if journal is None:
            return (), ()
        entities = tuple(
            name
            for name in (journal.get("entity_names") or [])
            if isinstance(name, str) and name
        )
        relations = tuple(
            (pair[0], pair[1])
            for pair in (journal.get("relation_pairs") or [])
            if isinstance(pair, (list, tuple))
            and len(pair) == 2
            and all(isinstance(end, str) and end for end in pair)
        )
        return entities, relations

    async def _resolve_purge_recovery_proof(
        self,
        doc_id: str,
        chunk_ids: list[str],
    ) -> _PurgeRecoveryProof:
        """Decide whether a whole-document purge is allowed to delete anything.

        Fail-closed precondition for whole-document purge. A purge discovers what a
        document contributed to the shared graph from its write-ahead anchors;
        without them the reverse lookup (graph ``source_id`` → ``text_chunks``
        → ``full_doc_id``) is impossible once the chunks are gone. So rather
        than treating absent anchors as "no contributions" — which silently
        skipped graph cleanup and stranded unattributable entities — this
        resolves one of three PROOFS, or reports that none applies:

        * ``anchors`` — both anchor rows are present and structurally usable.
          Presence is the test, never list truthiness: a row holding an empty
          list is a valid proof (a document that extracted no entities), and
          conflating the two is the original bug.
        * ``pre_graph`` — persisted ``kg_write_state`` says the document never
          reached its first graph mutation, so there is provably nothing in the
          graph to find. The caller may clean up staged chunks with an
          explicitly empty candidate set.
        * ``journal`` — a ``kg_purge`` journal from a previous attempt records a
          phase past the point where the anchors were legitimately deleted.
          Without this, purge's own last step (deleting the anchors) would make
          every subsequent retry refuse forever.

        Never raises for a missing proof — returns it as
        :attr:`_PurgeRecoveryProof.missing_reason` so the caller raises after
        it has assembled a full, actionable message. A ``doc_status`` read
        failure DOES propagate: an unknown state must not be read as an absent
        journal (that would re-run a purge whose anchors are already gone).
        """
        # Strict-where-supported, honoring the docstring's "a read failure
        # DOES propagate": a plain get_by_id may present backend trouble as
        # None, which would silently discard an in-flight journal — the one
        # record distinguishing "anchors legitimately deleted" from "never
        # written". A None from the strict read is CONFIRMED absence, which
        # stays a legal input: every derived proof reads as unknown and the
        # resolution below fails closed with the actionable 409.
        strict_status_reads = getattr(
            self.doc_status, "supports_strict_point_reads", False
        )
        status_doc = await (
            self.doc_status.get_by_id_strict(doc_id)
            if strict_status_reads
            else self.doc_status.get_by_id(doc_id)
        )
        journal = doc_status_kg_purge_journal(status_doc)
        write_state = doc_status_kg_write_state(status_doc)
        operation_id = make_kg_purge_operation_id(doc_id, chunk_ids)
        patch_entities, patch_relations = self._patch_journal_candidates(status_doc)

        journal_phase: str | None = None
        if journal is not None:
            journal_operation_id = journal.get("operation_id")
            mismatched = (
                not isinstance(journal_operation_id, str)
                or journal_operation_id != operation_id
            )
            if mismatched and journal.get("phase") == KG_PURGE_PHASE_COMPLETED:
                # A ``completed`` journal describes a FINISHED purge, so it
                # holds no resume information worth protecting — and its
                # retirement is a separate write that a crash can skip. Treat a
                # stale one as ignorable rather than a conflict, or a document
                # re-purged with a different chunk set would be refused forever
                # over bookkeeping that no longer means anything.
                logger.info(
                    f"[purge] {doc_id}: ignoring a stale completed purge journal "
                    f"for operation {journal_operation_id!r} (now purging "
                    f"{operation_id!r})"
                )
                journal = None
            elif mismatched:
                raise KGPurgeOperationConflictError(
                    f"Document {doc_id} carries a KG purge journal for a different "
                    f"operation (journal={journal_operation_id!r}, "
                    f"requested={operation_id!r}); the document's chunk set changed "
                    f"since that purge started. Retry the operation that wrote the "
                    f"journal (its chunk set is unchanged, so its purge resumes), "
                    f"or resolve with audit_kg_integrity(..., apply=True) before "
                    f"retrying this one.",
                    doc_id=doc_id,
                    journal_operation_id=(
                        journal_operation_id
                        if isinstance(journal_operation_id, str)
                        else ""
                    ),
                    requested_operation_id=operation_id,
                )
            if journal is not None:
                phase = journal.get("phase")
                if phase in _KG_PURGE_RESUMABLE_PHASES:
                    journal_phase = phase

        # A journal past ``prepared`` is itself the proof: the anchors may
        # already be gone precisely BECAUSE a previous attempt got that far.
        if journal_phase is not None and journal_phase != KG_PURGE_PHASE_PREPARED:
            return _PurgeRecoveryProof(
                proof_kind="journal",
                operation_id=operation_id,
                journal_phase=journal_phase,
                write_state=write_state,
                patch_candidate_entities=patch_entities,
                patch_candidate_relations=patch_relations,
            )

        missing_namespaces: list[str] = []
        entities_row = await self.full_entities.get_by_id(doc_id)
        if not _anchor_row_usable(entities_row, "entity_names"):
            missing_namespaces.append("full_entities")
        relations_row = await self.full_relations.get_by_id(doc_id)
        if not _anchor_row_usable(relations_row, "relation_pairs"):
            missing_namespaces.append("full_relations")

        if not missing_namespaces:
            # Anchors name KG objects but the document owns no chunks to
            # attribute them to. Classification subtracts this document's
            # chunk ids from each object's sources, so an empty chunk set
            # classifies every object as "keep" and then the anchors are
            # deleted anyway — the same orphan outcome fail-closed exists to
            # prevent. Empty anchors with no chunks is fine: nothing to strand.
            if not chunk_ids and (
                entities_row["entity_names"] or relations_row["relation_pairs"]
            ):
                return _PurgeRecoveryProof(
                    proof_kind=None,
                    operation_id=operation_id,
                    journal_phase=journal_phase,
                    write_state=write_state,
                    missing_reason=RecoveryAnchorMissingError.REASON_CHUNKLESS_CONTRIBUTIONS,
                    patch_candidate_entities=patch_entities,
                    patch_candidate_relations=patch_relations,
                )
            return _PurgeRecoveryProof(
                proof_kind="anchors",
                operation_id=operation_id,
                journal_phase=journal_phase,
                write_state=write_state,
                patch_candidate_entities=patch_entities,
                patch_candidate_relations=patch_relations,
            )

        if write_state == KG_WRITE_STATE_PRE_GRAPH:
            return _PurgeRecoveryProof(
                proof_kind="pre_graph",
                operation_id=operation_id,
                journal_phase=journal_phase,
                write_state=write_state,
                missing_namespaces=tuple(missing_namespaces),
                patch_candidate_entities=patch_entities,
                patch_candidate_relations=patch_relations,
            )

        # Nothing that CARRIES attribution would be deleted, so there is no
        # damage for a proof to guard against. Fail-closed exists to stop a
        # purge from destroying the chunk rows and anchor rows that are the
        # only record of what a document contributed; an operation that
        # removes neither cannot strand anything, whatever the document's
        # history. Reached only when at least one anchor row is absent (the
        # both-present case returned above), so this covers exactly the
        # documents no proof can be produced for: a legacy row enqueued before
        # ``kg_write_state`` existed, still holding no chunks.
        #
        # Deliberately NOT generalised into a persisted marker. A stored
        # ``pre_graph`` says "this document never touched the graph", which
        # licenses deleting its chunks while skipping the graph — so inferring
        # one from observable state would turn a transient inconsistency (a
        # chunks_list that is momentarily empty) into a durable licence to
        # reproduce the silent-skip defect the moment the chunks reappear. This decision
        # is re-evaluated against live state on every call and grants nothing
        # beyond the call, which is why it is safe where a backfill is not.
        if (
            not chunk_ids
            and not (
                isinstance(entities_row, dict) and entities_row.get("entity_names")
            )
            and not (
                isinstance(relations_row, dict) and relations_row.get("relation_pairs")
            )
        ):
            return _PurgeRecoveryProof(
                proof_kind="empty_scope",
                operation_id=operation_id,
                journal_phase=journal_phase,
                write_state=write_state,
                missing_namespaces=tuple(missing_namespaces),
                patch_candidate_entities=patch_entities,
                patch_candidate_relations=patch_relations,
            )

        return _PurgeRecoveryProof(
            proof_kind=None,
            operation_id=operation_id,
            journal_phase=journal_phase,
            write_state=write_state,
            missing_namespaces=tuple(missing_namespaces),
            missing_reason=RecoveryAnchorMissingError.REASON_MISSING_ANCHOR_ROWS,
            patch_candidate_entities=patch_entities,
            patch_candidate_relations=patch_relations,
        )

    @staticmethod
    def _raise_missing_recovery_proof(
        doc_id: str, proof: _PurgeRecoveryProof
    ) -> NoReturn:
        """Turn an unproven purge into an actionable, client-safe refusal.

        Split out so the purge primitive and the delete path raise identical
        messages, and so the remedy (the offline audit tool) is named exactly
        once.
        """
        remedy = (
            "Nothing was deleted. Rebuild the recovery anchors with "
            "audit_kg_integrity(..., apply=True) "
            "(python -m lightrag.tools.kg_integrity_repair), then retry."
        )
        if (
            proof.missing_reason
            == RecoveryAnchorMissingError.REASON_CHUNKLESS_CONTRIBUTIONS
        ):
            message = (
                f"Refusing to purge document {doc_id}: its recovery anchors name "
                f"knowledge-graph objects, but the document owns no chunks to "
                f"attribute them to, so those objects cannot be classified and "
                f"would be orphaned. {remedy}"
            )
        else:
            missing = (
                ", ".join(proof.missing_namespaces) or "full_entities, full_relations"
            )
            message = (
                f"Refusing to purge document {doc_id}: recovery anchor row(s) "
                f"missing or unusable ({missing}) and the document may already "
                f"have written to the knowledge graph "
                f"(kg_write_state={proof.write_state or 'unknown'}). Purging now "
                f"would delete its chunks while leaving unattributable graph "
                f"objects behind. {remedy}"
            )
        raise RecoveryAnchorMissingError(
            message,
            doc_id=doc_id,
            reason=proof.missing_reason
            or RecoveryAnchorMissingError.REASON_MISSING_ANCHOR_ROWS,
            missing_namespaces=proof.missing_namespaces,
        )

    async def _write_kg_purge_phase(
        self,
        doc_id: str,
        phase: str,
        *,
        operation_id: str,
        chunk_count: int,
        stamp_deleting: bool = False,
    ) -> None:
        """Persist (and flush) the purge journal's phase for ``doc_id``.

        ``metadata`` is an opaque replace-on-write blob in every backend, so
        this is a read-modify-write of that one field via the targeted
        ``update_doc_status_fields`` primitive — never a whole-record upsert,
        which would drag ``chunks_list`` through memory.

        Flushed before returning: a journal that is only in memory proves
        nothing about what is already deleted on disk.

        Raises when the row cannot be read (strict where the backend supports
        it) or has vanished. Every call site runs while the row is guaranteed
        to exist — ``adelete_by_doc_id`` read it before starting, and the
        caller's finalization (which deletes it) comes only after the purge —
        so an unreadable row must abort the purge rather than skip the
        journal: a destructive purge that runs unjournaled loses the only
        record that lets a retry survive its own anchor deletion (step 8), and
        the failure mode it creates — anchors gone, journal absent — is a
        permanent fail-closed refusal.

        ``stamp_deleting`` moves the row to ``DocStatus.DELETING`` in the SAME
        targeted write as the journal (never a separate one), and refreshes
        ``updated_at`` with it. Only document deletion may pass it; see
        docs/design/PurgeRecoveryContract.md#visible-deletion-recovery.
        """
        status_doc = await require_doc_status_record(
            self.doc_status, doc_id, purpose=f"journal purge phase '{phase}'"
        )
        metadata = doc_status_field(status_doc, "metadata", {})
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        previous = metadata.get(KG_PURGE_METADATA_KEY, {})
        deferred_rebuild = phase in (
            KG_PURGE_PHASE_REBUILD_PENDING,
            KG_PURGE_PHASE_REBUILD_DEFERRED,
        ) or (
            isinstance(previous, dict)
            and previous.get("operation_id") == operation_id
            and previous.get("deferred_rebuild") is True
        )
        metadata[KG_PURGE_METADATA_KEY] = {
            "schema_version": KG_PURGE_SCHEMA_VERSION,
            "operation_id": operation_id,
            "phase": phase,
            "chunk_count": chunk_count,
            "updated_at": int(time.time()),
        }
        if deferred_rebuild:
            metadata[KG_PURGE_METADATA_KEY]["deferred_rebuild"] = True
        # missing_ok=False: the row vanishing between the read above and this
        # write is the same unjournaled-purge hazard, not a tolerable race.
        fields: dict[str, Any] = {"metadata": metadata}
        if stamp_deleting:
            fields["status"] = DocStatus.DELETING
            fields["updated_at"] = datetime.now(timezone.utc).isoformat()
        await self.doc_status.update_doc_status_fields(doc_id, fields)
        await self._flush_storages([self.doc_status])

    async def _clear_kg_purge_journal(
        self,
        doc_id: str,
        *,
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        """Retire a completed purge journal.

        Used by callers that KEEP the ``doc_status`` row after a purge (the
        pipeline's stale-extraction reset). A caller that deletes the row
        instead — ``adelete_by_doc_id`` — must NOT call this: the ``completed``
        journal is what keeps its own post-purge finalization retryable, and it
        disappears with the row.

        ``extra_fields`` rides in the same targeted write so the reset of
        ``chunks_list`` / ``chunks_count`` and the journal retirement land
        atomically — a crash between them would leave the document pointing at
        chunks this purge already deleted.

        Deliberately does NOT touch ``kg_write_state``. That marker is
        monotonic, and ``_mark_graph_mutation_started`` is its only writer, so
        neither direction is safe to guess here: forcing
        ``graph_mutation_started`` would make a document that provably never
        merged start demanding anchors it will never have (a false refusal that
        leaves it neither reprocessable nor deletable), while clearing it would
        discard the proof a still-pre-graph document depends on.

        Raises when the row cannot be read or has vanished, same as
        :py:meth:`_write_kg_purge_phase`: the one caller runs mid-pipeline
        with the row guaranteed present, and skipping silently would leave
        the stored ``chunks_list`` pointing at chunks the purge just deleted.
        """
        status_doc = await require_doc_status_record(
            self.doc_status, doc_id, purpose="retire the purge journal"
        )
        metadata = doc_status_field(status_doc, "metadata", {})
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        metadata.pop(KG_PURGE_METADATA_KEY, None)
        fields: dict[str, Any] = {"metadata": metadata}
        if extra_fields:
            fields.update(extra_fields)
        await self.doc_status.update_doc_status_fields(doc_id, fields)
        await self._flush_storages([self.doc_status])

    async def _purge_kg_contributions(
        self,
        doc_id: str,
        chunk_ids: list[str],
        *,
        candidate_entities: list[str] | None = None,
        candidate_relations: list[tuple[str, str]] | None = None,
        patch_only: bool = False,
        stamp_deleting: bool = False,
        defer_rebuild: bool = False,
        rebuild_policy: Literal["best_effort", "rollback"] = "best_effort",
        pipeline_status: dict,
        pipeline_status_lock: Any,
    ) -> KGRebuildReport:
        """Candidate-driven purge/rebuild primitive.

        Shared by whole-document purge (normal deletion / retry) and, in later
        phases, custom-chunk patch rollback. Candidates are a recovery
        SUPERSET — a candidate that never reached the graph is an idempotent
        no-op; ownership is verified per candidate from the union of
        chunk-tracking entries and graph ``source_id`` lists before anything
        is deleted or rebuilt.

        Only document deletion sets ``stamp_deleting``. Ingestion recovery
        keeps its ingestion status; deletion stamps the status with the durable
        journal before mutating contributions and never restores the old status.
        ``defer_rebuild`` retains recovery anchors after chunk removal, with a
        durable pending rebuild. The caller must finalize while holding the
        deletion reservation. A non-deferred retry honors that journal too.
        See *Deferred batch deletion* in ``docs/design/PurgeRecoveryContract.md``.

        What this method does:
            1. Resolves the candidate entity/relation set: the explicit
               ``candidate_entities`` / ``candidate_relations`` arguments if
               given, otherwise the per-doc ``full_entities`` /
               ``full_relations`` recovery rows.
            2. For each affected entity / relation, intersects the doc's
               ``chunk_ids`` with the union of chunk-tracking entries
               (``entity_chunks`` / ``relation_chunks``) and graph
               ``source_id`` lists, then classifies it as either
               *delete-outright* (no remaining sources) or *rebuild*
               (still references chunks from other documents). A candidate
               with no source at all holds nothing of the document and is
               left alone.
            3. For *delete-outright* entries: removes the relationship /
               entity from the graph storage, vector storage, and chunk
               tracking, then persists via :py:meth:`_insert_done`.
            4. Calls :func:`rebuild_knowledge_from_chunks` to rebuild any
               *rebuild* entries from their remaining chunks (so other
               documents that also contributed to the same entity /
               relation keep their data intact), then flushes the rebuilt
               state. Rollback policy repairs provenance structurally when
               extraction data is missing, but still raises on operational
               graph/vector/tracking failures.
            5. Only after every derived contribution is repaired/removed
               and flushed: deletes the chunks themselves from
               ``chunks_vdb`` and ``text_chunks`` and flushes them (safe
               destructive ordering — graph objects never point at deleted
               chunks).
            6. Unless ``patch_only``: deletes the per-doc ``full_entities``
               / ``full_relations`` index rows LAST and flushes, so every
               intermediate failure keeps the recovery anchors and stays
               retryable. A patch rollback must NOT drop the base
               document's recovery rows — the document keeps owning its
               previously committed contributions.

        Does NOT touch:
            - ``doc_status`` / ``full_docs`` records — caller manages those.
            - ``llm_response_cache``, except that a rebuild which re-extracts a
              surviving chunk replaces that chunk's unusable extract row and
              writes the new rows through the usual reference-before-row path.
            - Pipeline busy-flag — assumes the caller already holds the
              pipeline (i.e. this runs inside a pipeline run).

        Idempotent and RESUMABLE. In whole-document (anchor-driven) mode this
        additionally journals its progress to
        ``doc_status.metadata.kg_purge`` and refuses to start without a
        recovery proof — see :py:meth:`_resolve_purge_recovery_proof`. The
        journal is what makes fail-closed safe to combine with step 8: once
        the anchors are gone, only the journal can tell a retry that they were
        deleted legitimately rather than never written. A resumed purge skips
        exactly the phases already persisted, so it never re-runs the
        LLM-cache-backed rebuild. Repeating a partially-failed purge converges
        (absent objects are skipped, remaining ones are cleaned).

        Explicit-candidate mode (custom-chunk patch rollback) is NOT journaled
        and skips the proof: its caller's own operation journal already names
        the complete candidate superset, and an empty ``chunk_ids`` returns
        immediately without touching storage.
        """
        # Anchor-driven whole-document purge: the only mode that both needs a
        # recovery proof (it discovers candidates FROM the anchors) and deletes
        # the anchors at the end (so it needs a journal to stay retryable).
        journaled = (
            candidate_entities is None
            and candidate_relations is None
            and not patch_only
        )

        await guard_legacy_purge(self, doc_id, chunk_ids)

        proof: _PurgeRecoveryProof | None = None
        if journaled:
            proof = await self._resolve_purge_recovery_proof(doc_id, chunk_ids)
            if stamp_deleting and proof.journal_phase is not None:
                await self._write_kg_purge_phase(
                    doc_id,
                    proof.journal_phase,
                    operation_id=proof.operation_id,
                    chunk_count=len(chunk_ids),
                    stamp_deleting=True,
                )
            if proof.phase_at_least(KG_PURGE_PHASE_COMPLETED):
                logger.info(
                    f"[purge] {doc_id}: journal reports this purge already "
                    f"completed; nothing left to delete"
                )
                return KGRebuildReport()
            if proof.proof_kind is None:
                self._raise_missing_recovery_proof(doc_id, proof)
            if proof.proof_kind == "pre_graph":
                # The document's OWN merge provably never ran, so force an
                # EXPLICIT empty candidate set rather than inferring "no
                # candidates" from anchors that could not be read (the original
                # bug). The patch-journal extras still apply below: a patch-mode
                # merge mutates the graph without writing anchors, so those are
                # the one kind of contribution a pre-graph document can have.
                logger.warning(
                    f"[purge] {doc_id}: recovery anchor row(s) missing "
                    f"({', '.join(proof.missing_namespaces)}), but kg_write_state "
                    f"proves the document's own merge never started; cleaning up "
                    f"staged chunks"
                    + (
                        f" and {len(proof.patch_candidate_entities)} journal-anchored "
                        f"candidate(s)"
                        if proof.patch_candidate_entities
                        else " only"
                    )
                )
                candidate_entities = []
                candidate_relations = []
            elif proof.proof_kind == "empty_scope":
                # Nothing attribution-bearing is being deleted (no chunks, no
                # anchor row that names anything), so there is nothing for the
                # derived pass to do and no reason to read the graph.
                logger.info(
                    f"[purge] {doc_id}: no chunks and no populated recovery "
                    f"anchors, so nothing that carries attribution would be "
                    f"deleted; removing the empty record"
                )
                candidate_entities = []
                candidate_relations = []
            if proof.journal_phase is None:
                # Journal BEFORE the first destructive write. A crash between
                # here and step 8 is then distinguishable from a document that
                # never had anchors at all.
                await self._write_kg_purge_phase(
                    doc_id,
                    KG_PURGE_PHASE_PREPARED,
                    operation_id=proof.operation_id,
                    chunk_count=len(chunk_ids),
                    stamp_deleting=stamp_deleting,
                )
        elif not chunk_ids:
            return KGRebuildReport()

        deferred_phases = (
            KG_PURGE_PHASE_REBUILD_PENDING,
            KG_PURGE_PHASE_REBUILD_DEFERRED,
        )
        # A pre-graph document normally needs no rebuild. An unfinished custom
        # patch can still carry graph candidates in its own durable journal.
        deferred = (
            journaled
            and proof is not None
            and (
                proof.journal_phase in deferred_phases
                or (
                    defer_rebuild
                    and (
                        proof.proof_kind == "anchors"
                        or (
                            proof.proof_kind == "pre_graph"
                            and (
                                proof.patch_candidate_entities
                                or proof.patch_candidate_relations
                            )
                        )
                    )
                )
            )
        )
        rebuild_report = KGRebuildReport()

        # ---- Steps 1-6: repair or remove every derived contribution ----
        derived_phase = (
            KG_PURGE_PHASE_REBUILD_PENDING
            if deferred
            else KG_PURGE_PHASE_DERIVED_COMMITTED
        )
        if proof is None or not proof.phase_at_least(derived_phase):
            rebuild_report = await self._purge_derived_kg_contributions(
                doc_id,
                chunk_ids,
                candidate_entities=candidate_entities,
                candidate_relations=candidate_relations,
                extra_candidate_entities=(
                    proof.patch_candidate_entities if proof is not None else ()
                ),
                extra_candidate_relations=(
                    proof.patch_candidate_relations if proof is not None else ()
                ),
                rebuild_policy=rebuild_policy,
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                # A journal from an earlier attempt means its step 2 may have
                # persisted narrowed tracking before its rebuild failed.
                resuming=proof is not None and proof.journal_phase is not None,
                defer_rebuild=deferred,
            )
            if journaled and proof is not None:
                await self._write_kg_purge_phase(
                    doc_id,
                    derived_phase,
                    operation_id=proof.operation_id,
                    chunk_count=len(chunk_ids),
                    stamp_deleting=stamp_deleting,
                )
        else:
            logger.info(
                f"[purge] {doc_id}: resuming at phase "
                f"'{proof.journal_phase}'; derived contributions already clean"
            )

        # ---- 7. Delete chunks themselves ----
        chunks_deleted_phase = (
            KG_PURGE_PHASE_REBUILD_DEFERRED
            if deferred
            else KG_PURGE_PHASE_ANCHORS_PENDING
        )
        if chunk_ids and (
            proof is None or not proof.phase_at_least(chunks_deleted_phase)
        ):
            # Deleted only AFTER every derived graph/vector/tracking contribution
            # has been repaired or removed AND flushed. The INVERSE order --
            # dropping the chunks first -- is the unsafe one: it strands graph
            # objects referencing chunks that no longer exist, and the anchors
            # that would say what to clean up are gone with them. See
            # docs/design/PurgeRecoveryContract.md. A failure before this point
            # leaves the chunks in place, so graph objects never reference
            # deleted chunks. The chunks' forward-index rows go with them: a
            # row left behind by a failure here names objects already handled
            # and is never reached (queries start from chunks), and the retry
            # repeats this step.
            try:
                await self.chunks_vdb.delete(chunk_ids)
                await self.text_chunks.delete(chunk_ids)
                await self.chunk_kg_refs.delete(chunk_ids)
                await self._flush_storages(
                    [self.chunks_vdb, self.text_chunks, self.chunk_kg_refs]
                )
                async with pipeline_status_lock:
                    log_message = f"[purge] {doc_id}: deleted {len(chunk_ids)} chunk(s) from storage"
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    append_pipeline_history(pipeline_status, log_message)
            except Exception as e:
                logger.error(f"[purge] Failed to delete chunks for {doc_id}: {e}")
                raise _PurgeStageError(
                    f"Failed to delete document chunks: {e}", stage="delete_chunks"
                ) from e

        if deferred and proof is not None:
            if not proof.phase_at_least(KG_PURGE_PHASE_REBUILD_DEFERRED):
                await self._write_kg_purge_phase(
                    doc_id,
                    KG_PURGE_PHASE_REBUILD_DEFERRED,
                    operation_id=proof.operation_id,
                    chunk_count=len(chunk_ids),
                    stamp_deleting=stamp_deleting,
                )
            if defer_rebuild:
                return rebuild_report
            # A normal single-document retry must pay a previously deferred
            # obligation before its recovery anchors can be removed.
            try:
                rebuild_report = await self._rebuild_deferred_kg_contributions(
                    [doc_id],
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                )
            except Exception as error:
                raise _PurgeStageError(
                    f"Deferred KG rebuild failed: {error}",
                    stage="rebuild_knowledge_graph",
                ) from error

        # Chunk deletion is confirmed durable: the anchors may now go. This
        # phase is the one that keeps step 8 retryable — without it, a failure
        # after the first anchor delete would make every retry see "anchors
        # missing" and refuse forever.
        if (
            journaled
            and proof is not None
            and not proof.phase_at_least(KG_PURGE_PHASE_ANCHORS_PENDING)
        ):
            await self._write_kg_purge_phase(
                doc_id,
                KG_PURGE_PHASE_ANCHORS_PENDING,
                operation_id=proof.operation_id,
                chunk_count=len(chunk_ids),
            )

        # ---- 8. Delete per-doc full_entities / full_relations index rows ----
        # LAST, so every intermediate purge failure keeps the recovery
        # anchors and stays retryable. Patch-only rollback keeps the base
        # document's recovery rows: the document still owns its previously
        # committed contributions.
        if not patch_only:
            try:
                await self.full_entities.delete([doc_id])
                await self.full_relations.delete([doc_id])
                await self._flush_storages([self.full_entities, self.full_relations])
            except Exception as e:
                logger.error(
                    f"[purge] Failed to delete full_entities/full_relations rows for {doc_id}: {e}"
                )
                raise _PurgeStageError(
                    f"Failed to delete from full_entities/full_relations: {e}",
                    stage="delete_doc_graph_metadata",
                ) from e

        if journaled and proof is not None:
            # The caller finalizes from here (doc_status / full_docs / LLM
            # cache). The journal stays until the caller either retires it
            # (_clear_kg_purge_journal) or deletes the doc_status row, so a
            # finalization failure retries as a no-op purge instead of
            # tripping the missing-anchor refusal.
            await self._write_kg_purge_phase(
                doc_id,
                KG_PURGE_PHASE_COMPLETED,
                operation_id=proof.operation_id,
                chunk_count=len(chunk_ids),
            )

        return rebuild_report

    async def _surviving_endpoint_chunks(
        self, endpoints: set[str], deleted_chunks: set[str]
    ) -> dict[str, list[str]]:
        """Stored chunks that the incident edges of ``endpoints`` still cite.

        A purge calls this for the entities it is about to delete: an edge
        that keeps a live chunk needs both of its endpoints. The rule and its
        residue are *Endpoints kept by their edges* in
        docs/design/PurgeRecoveryContract.md.
        """
        incident = await self.chunk_entity_relation_graph.get_nodes_edges_batch(
            list(endpoints)
        )
        pairs = sorted(
            {tuple(sorted(pair)) for edges in incident.values() for pair in edges}
        )
        if not pairs:
            return {}

        tracking = await self.relation_chunks.get_by_ids(
            [make_relation_chunk_key(src, tgt) for src, tgt in pairs]
        )
        # Legacy relations can have graph provenance but no tracking row.
        # A present, empty row still wins over the graph's capped source_id.
        untracked = [
            {"src": src, "tgt": tgt}
            for (src, tgt), row in zip(pairs, tracking, strict=True)
            if not has_chunk_tracking_row(row)
        ]
        graph_edges = (
            await self.chunk_entity_relation_graph.get_edges_batch(untracked)
            if untracked
            else {}
        )
        cited: dict[str, list[str]] = {}
        for pair, row in zip(pairs, tracking, strict=True):
            source_id = (graph_edges.get(pair) or {}).get("source_id")
            remaining = [
                chunk_id
                for chunk_id in _tracked_chunk_ids(row, source_id)
                if chunk_id not in deleted_chunks
            ]
            for name in endpoints.intersection(pair):
                cited[name] = merge_source_ids(cited.get(name, []), remaining)

        # A tracking row can name a chunk that is gone; only a stored chunk
        # supports an endpoint.
        chunk_ids = list(dict.fromkeys(c for ids in cited.values() for c in ids))
        if not chunk_ids:
            return {}
        stored = await self.text_chunks.get_by_ids(chunk_ids)
        live = {
            chunk_id for chunk_id, chunk in zip(chunk_ids, stored, strict=True) if chunk
        }
        return {
            name: kept
            for name, ids in cited.items()
            if (kept := [chunk_id for chunk_id in ids if chunk_id in live])
        }

    async def _purge_derived_kg_contributions(
        self,
        doc_id: str,
        chunk_ids: list[str],
        *,
        candidate_entities: list[str] | None,
        candidate_relations: list[tuple[str, str]] | None,
        extra_candidate_entities: tuple[str, ...] = (),
        extra_candidate_relations: tuple[tuple[str, str], ...] = (),
        rebuild_policy: Literal["best_effort", "rollback"],
        pipeline_status: dict,
        pipeline_status_lock: Any,
        resuming: bool = False,
        defer_rebuild: bool = False,
    ) -> KGRebuildReport:
        """Steps 1-6 of :py:meth:`_purge_kg_contributions`.

        Repairs or removes every DERIVED contribution of ``chunk_ids`` —
        graph nodes/edges, entity/relation vectors, chunk tracking — and
        flushes, leaving the chunks themselves and the recovery anchors in
        place. Split out so a resumed purge whose journal already records
        ``derived_committed`` can skip it wholesale: it is the expensive part
        (candidate re-analysis plus an LLM-cache-backed rebuild).

        Candidates are a recovery SUPERSET: an explicit ``[]`` means "provably
        nothing to clean" (the caller established that), while ``None`` means
        "resolve from this document's anchor rows". The caller is responsible
        for having proven that the anchors are readable — passing ``None`` with
        absent anchors is exactly the silent-skip bug this fails closed against.

        ``extra_candidate_*`` are unioned in after that resolution, for objects
        the anchor rows cannot name yet (an in-flight custom-chunk patch
        journal). They are additive only, so they can never mask a missing
        anchor: an empty union with absent anchors still resolves to nothing.

        ``resuming``: an earlier attempt of this journaled purge may already
        have persisted step 2's narrowed tracking and then failed in its
        rebuild. Its candidates then show no tracking delta, and a capped graph
        ``source_id`` need not name the deleted chunks either, so every
        candidate with remaining sources is rebuilt, as under ``rollback``.
        ``defer_rebuild`` commits classification and outright removals only;
        the caller journals that obligation before removing any chunk rows.
        """
        rebuild_report = KGRebuildReport()
        rebuild_every_survivor = resuming or rebuild_policy == "rollback"

        # Set view for membership/intersection checks below (chunk_ids stays a list
        # so it satisfies the storage delete contract: ``delete(ids: list[str])``).
        chunk_ids_set = set(chunk_ids)
        # ---- 1. Analyze affected entities/relations from the candidate set ----
        entities_to_delete: set[str] = set()
        entities_to_rebuild: dict[str, list[str]] = {}
        relationships_to_delete: set[tuple[str, str]] = set()
        relationships_to_rebuild: dict[tuple[str, str], list[str]] = {}
        entity_chunk_updates: dict[str, list[str]] = {}
        relation_chunk_updates: dict[tuple[str, str], list[str]] = {}
        kept_without_source: list[str] = []

        try:
            if candidate_relations is None:
                doc_relations_data = await self.full_relations.get_by_id(doc_id)
                candidate_relations = (
                    doc_relations_data["relation_pairs"]
                    if doc_relations_data and "relation_pairs" in doc_relations_data
                    else []
                )

            if candidate_entities is None:
                doc_entities_data = await self.full_entities.get_by_id(doc_id)
                entity_names = (
                    doc_entities_data["entity_names"]
                    if doc_entities_data and "entity_names" in doc_entities_data
                    else []
                )
                # Migrated anchors can name an endpoint only in full_relations.
                # Its own tracking still decides whether to remove or rebuild it.
                names = dict.fromkeys(entity_names)
                names.update(
                    (name, None) for pair in candidate_relations for name in pair
                )
                candidate_entities = list(names)

            # Union the anchor-independent extras (order-preserving dedup).
            if extra_candidate_entities:
                merged_entities = list(candidate_entities)
                seen_names = set(merged_entities)
                for name in extra_candidate_entities:
                    if name not in seen_names:
                        seen_names.add(name)
                        merged_entities.append(name)
                candidate_entities = merged_entities
            if extra_candidate_relations:
                merged_relations = list(candidate_relations)
                seen_pairs = {tuple(pair) for pair in merged_relations}
                for pair in extra_candidate_relations:
                    if tuple(pair) not in seen_pairs:
                        seen_pairs.add(tuple(pair))
                        merged_relations.append(pair)
                candidate_relations = merged_relations

            affected_nodes: list[dict[str, Any]] = []
            affected_edges: list[dict[str, Any]] = []

            if candidate_entities:
                nodes_dict = await self.chunk_entity_relation_graph.get_nodes_batch(
                    list(candidate_entities)
                )
                for entity_name in candidate_entities:
                    node_data = nodes_dict.get(entity_name)
                    # Absent graph node: the candidate was prewritten but the
                    # mutation never landed (or a previous purge already
                    # removed it) — an idempotent no-op, not an error.
                    if node_data:
                        if "id" not in node_data:
                            node_data["id"] = entity_name
                        affected_nodes.append(node_data)

            if candidate_relations:
                edge_pairs_dicts = [
                    {"src": pair[0], "tgt": pair[1]} for pair in candidate_relations
                ]
                edges_dict = await self.chunk_entity_relation_graph.get_edges_batch(
                    edge_pairs_dicts
                )
                for pair in candidate_relations:
                    src, tgt = pair[0], pair[1]
                    edge_data = edges_dict.get((src, tgt))
                    if edge_data:
                        if "source" not in edge_data:
                            edge_data["source"] = src
                        if "target" not in edge_data:
                            edge_data["target"] = tgt
                        affected_edges.append(edge_data)
        except Exception as e:
            logger.error(
                f"[purge] Failed to analyze affected graph elements for {doc_id}: {e}"
            )
            raise _PurgeStageError(
                f"Failed to analyze graph dependencies: {e}",
                stage="analyze_graph_dependencies",
            ) from e

        # ---- 2. Classify entities/relations into delete vs rebuild ----
        try:
            for node_data in affected_nodes:
                node_label = node_data.get("entity_id")
                if not node_label:
                    continue

                existing_sources: list[str] = []
                graph_sources: list[str] = []
                if self.entity_chunks:
                    stored_chunks = await self.entity_chunks.get_by_id(node_label)
                    # NOTE: this deliberately keeps truthiness semantics and
                    # does NOT distinguish a present-but-empty tracking row from an
                    # absent one. Here an empty `existing_sources` falls back to the
                    # graph `source_id` below; treating a present-empty row as
                    # authoritative (as the edit paths now do) would instead keep
                    # an object whose `source_id` still names the deleted chunks,
                    # a deletion-behavior change that needs its own issue + tests
                    # before being applied.
                    if stored_chunks and isinstance(stored_chunks, dict):
                        existing_sources = [
                            chunk_id
                            for chunk_id in stored_chunks.get("chunk_ids", [])
                            if chunk_id
                        ]

                if node_data.get("source_id"):
                    graph_sources = [
                        chunk_id
                        for chunk_id in node_data["source_id"].split(GRAPH_FIELD_SEP)
                        if chunk_id
                    ]

                if not existing_sources:
                    existing_sources = graph_sources

                if not existing_sources:
                    # No source at all, so nothing of this document's to
                    # subtract (*Candidates without a source* in
                    # docs/design/PurgeRecoveryContract.md).
                    kept_without_source.append(node_label)
                    continue

                remaining_sources = subtract_source_ids(existing_sources, chunk_ids)
                graph_references_deleted_chunks = bool(
                    graph_sources and set(graph_sources) & chunk_ids_set
                )

                if not remaining_sources:
                    entities_to_delete.add(node_label)
                    entity_chunk_updates[node_label] = []
                elif (
                    remaining_sources != existing_sources
                    or graph_references_deleted_chunks
                    or rebuild_every_survivor
                ):
                    entities_to_rebuild[node_label] = remaining_sources
                    entity_chunk_updates[node_label] = remaining_sources

            # Older KEEP merges recorded over-cap chunks on the edge alone.
            # Removing its endpoint would also remove a surviving document's
            # edge (*Endpoints kept by their edges* in
            # docs/design/PurgeRecoveryContract.md).
            if entities_to_delete and self.relation_chunks:
                surviving = await self._surviving_endpoint_chunks(
                    entities_to_delete, chunk_ids_set
                )
                entities_to_delete.difference_update(surviving)
                entities_to_rebuild.update(surviving)
                entity_chunk_updates.update(surviving)

            async with pipeline_status_lock:
                log_message = (
                    f"[purge] {doc_id}: {len(entities_to_rebuild)} entity(ies) "
                    f"to rebuild, {len(entities_to_delete)} to delete"
                )
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                append_pipeline_history(pipeline_status, log_message)

            for edge_data in affected_edges:
                src = edge_data.get("source")
                tgt = edge_data.get("target")
                if not src or not tgt or "source_id" not in edge_data:
                    continue

                edge_tuple = tuple(sorted((src, tgt)))
                if (
                    edge_tuple in relationships_to_delete
                    or edge_tuple in relationships_to_rebuild
                ):
                    continue

                existing_sources = []
                graph_sources = []
                if self.relation_chunks:
                    storage_key = make_relation_chunk_key(src, tgt)
                    stored_chunks = await self.relation_chunks.get_by_id(storage_key)
                    # NOTE: as with the entity branch above, truthiness is
                    # kept here on purpose — a present-but-empty relation tracking
                    # row falls back to the graph `source_id` rather than being
                    # treated as authoritative "tracks no chunks", which would keep an
                    # edge whose `source_id` still names the deleted chunks. Changing
                    # that is a deletion-behavior change and belongs in its own
                    # issue + tests.
                    if stored_chunks and isinstance(stored_chunks, dict):
                        existing_sources = [
                            chunk_id
                            for chunk_id in stored_chunks.get("chunk_ids", [])
                            if chunk_id
                        ]

                if edge_data.get("source_id"):
                    graph_sources = [
                        chunk_id
                        for chunk_id in edge_data["source_id"].split(GRAPH_FIELD_SEP)
                        if chunk_id
                    ]

                if not existing_sources:
                    existing_sources = graph_sources

                if not existing_sources:
                    # Same as for entities; an edge without a `source_id`
                    # field is skipped above for the same reason. An edge
                    # whose endpoint is deleted below goes with it (step 4),
                    # so it is not reported as kept.
                    if not entities_to_delete.intersection(edge_tuple):
                        kept_without_source.append(f"{edge_tuple[0]}~{edge_tuple[1]}")
                    continue

                remaining_sources = subtract_source_ids(existing_sources, chunk_ids)
                graph_references_deleted_chunks = bool(
                    graph_sources and set(graph_sources) & chunk_ids_set
                )

                if not remaining_sources:
                    relationships_to_delete.add(edge_tuple)
                    relation_chunk_updates[edge_tuple] = []
                elif (
                    remaining_sources != existing_sources
                    or graph_references_deleted_chunks
                    or rebuild_every_survivor
                ):
                    relationships_to_rebuild[edge_tuple] = remaining_sources
                    relation_chunk_updates[edge_tuple] = remaining_sources

            async with pipeline_status_lock:
                log_message = (
                    f"[purge] {doc_id}: {len(relationships_to_rebuild)} relation(s) "
                    f"to rebuild, {len(relationships_to_delete)} to delete"
                )
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                append_pipeline_history(pipeline_status, log_message)
                if kept_without_source:
                    # The accepted residue's recovery path: these are kept, so
                    # say which, for an operator who wants them gone.
                    log_message = (
                        f"[purge] {doc_id}: kept {len(kept_without_source)} "
                        "candidate(s) with no source: "
                        + ", ".join(kept_without_source[:10])
                        + (" ..." if len(kept_without_source) > 10 else "")
                    )
                    logger.info(log_message)
                    append_pipeline_history(pipeline_status, log_message)

            # Update entity/relation chunk-tracking with the remaining sources.
            current_time = int(time.time())
            if entity_chunk_updates and self.entity_chunks:
                entity_upsert_payload = {}
                for entity_name, remaining in entity_chunk_updates.items():
                    if not remaining:
                        continue
                    entity_upsert_payload[entity_name] = {
                        "chunk_ids": remaining,
                        "count": len(remaining),
                        "updated_at": current_time,
                    }
                if entity_upsert_payload:
                    await self.entity_chunks.upsert(entity_upsert_payload)

            if relation_chunk_updates and self.relation_chunks:
                relation_upsert_payload = {}
                for edge_tuple, remaining in relation_chunk_updates.items():
                    if not remaining:
                        continue
                    # relation_chunks is the authoritative chunk list, so the
                    # historical no-evidence placeholders must not be written
                    # into it. `remaining` inherits them from a legacy tracking
                    # row or edge source_id (nothing subtracts them -- they are
                    # not deleted chunk IDs). The stage-6 rebuild writes the same
                    # rows filtered the same way; filtering here too keeps the
                    # authoritative row clean across the whole purge, including
                    # the summary-bearing rebuild window and a crash inside it.
                    tracked = [
                        chunk_id
                        for chunk_id in remaining
                        if chunk_id not in RELATION_NO_EVIDENCE_SOURCE_IDS
                    ]
                    storage_key = make_relation_chunk_key(*edge_tuple)
                    relation_upsert_payload[storage_key] = {
                        "chunk_ids": tracked,
                        "count": len(tracked),
                        "updated_at": current_time,
                    }
                if relation_upsert_payload:
                    await self.relation_chunks.upsert(relation_upsert_payload)
        except Exception as e:
            logger.error(
                f"[purge] Failed to process graph analysis results for {doc_id}: {e}"
            )
            raise _PurgeStageError(
                f"Failed to process graph dependencies: {e}",
                stage="update_chunk_tracking",
            ) from e

        # ---- 3. Delete relationships with no remaining sources ----
        if relationships_to_delete:
            try:
                rel_ids_to_delete = []
                for src, tgt in relationships_to_delete:
                    rel_ids_to_delete.extend(
                        [
                            compute_mdhash_id(src + tgt, prefix="rel-"),
                            compute_mdhash_id(tgt + src, prefix="rel-"),
                        ]
                    )
                await self.relationships_vdb.delete(rel_ids_to_delete)
                await self.chunk_entity_relation_graph.remove_edges(
                    list(relationships_to_delete)
                )
                if self.relation_chunks:
                    relation_storage_keys = [
                        make_relation_chunk_key(src, tgt)
                        for src, tgt in relationships_to_delete
                    ]
                    await self.relation_chunks.delete(relation_storage_keys)
                async with pipeline_status_lock:
                    log_message = (
                        f"[purge] {doc_id}: deleted "
                        f"{len(relationships_to_delete)} relation(s)"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    append_pipeline_history(pipeline_status, log_message)
            except Exception as e:
                logger.error(
                    f"[purge] Failed to delete relationships for {doc_id}: {e}"
                )
                raise _PurgeStageError(
                    f"Failed to delete relationships: {e}",
                    stage="delete_relationships",
                ) from e

        # ---- 4. Delete entities with no remaining sources ----
        if entities_to_delete:
            try:
                nodes_edges_dict = (
                    await self.chunk_entity_relation_graph.get_nodes_edges_batch(
                        list(entities_to_delete)
                    )
                )

                edges_to_delete: set[tuple[str, str]] = set()
                for entity, edges in nodes_edges_dict.items():
                    if edges:
                        for src, tgt in edges:
                            edges_to_delete.add(tuple(sorted((src, tgt))))

                if edges_to_delete:
                    rel_ids_to_delete = []
                    for src, tgt in edges_to_delete:
                        rel_ids_to_delete.extend(
                            [
                                compute_mdhash_id(src + tgt, prefix="rel-"),
                                compute_mdhash_id(tgt + src, prefix="rel-"),
                            ]
                        )
                    await self.relationships_vdb.delete(rel_ids_to_delete)
                    if self.relation_chunks:
                        relation_storage_keys = [
                            make_relation_chunk_key(src, tgt)
                            for src, tgt in edges_to_delete
                        ]
                        await self.relation_chunks.delete(relation_storage_keys)
                    logger.info(
                        f"[purge] {doc_id}: cleaned {len(edges_to_delete)} residual "
                        f"edge(s) from VDB and chunk-tracking storage"
                    )

                await self.chunk_entity_relation_graph.remove_nodes(
                    list(entities_to_delete)
                )

                entity_vdb_ids = [
                    compute_mdhash_id(entity, prefix="ent-")
                    for entity in entities_to_delete
                ]
                await self.entities_vdb.delete(entity_vdb_ids)

                if self.entity_chunks:
                    await self.entity_chunks.delete(list(entities_to_delete))

                async with pipeline_status_lock:
                    log_message = (
                        f"[purge] {doc_id}: deleted "
                        f"{len(entities_to_delete)} entity(ies)"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    append_pipeline_history(pipeline_status, log_message)
            except Exception as e:
                logger.error(f"[purge] Failed to delete entities for {doc_id}: {e}")
                raise _PurgeStageError(
                    f"Failed to delete entities: {e}", stage="delete_entities"
                ) from e

        # ---- 5. Persist pre-rebuild changes ----
        # Use plain _insert_done (no discard-on-failure): the pending buffer
        # here holds DELETES, which are not regenerable by reprocessing. On a
        # flush failure they must stay buffered for a later retry, not be
        # discarded (see _insert_done_with_cleanup docstring).
        try:
            await self._insert_done()
        except Exception as e:
            logger.error(f"[purge] Failed to persist pre-rebuild changes: {e}")
            raise _PurgeStageError(
                f"Failed to persist pre-rebuild changes: {e}",
                stage="persist_pre_rebuild_changes",
            ) from e

        # ---- 6. Rebuild entities/relations that still have remaining sources ----
        if not defer_rebuild and (entities_to_rebuild or relationships_to_rebuild):
            try:
                rebuild_report = await rebuild_knowledge_from_chunks(
                    entities_to_rebuild=entities_to_rebuild,
                    relationships_to_rebuild=relationships_to_rebuild,
                    knowledge_graph_inst=self.chunk_entity_relation_graph,
                    entities_vdb=self.entities_vdb,
                    relationships_vdb=self.relationships_vdb,
                    text_chunks_storage=self.text_chunks,
                    llm_response_cache=self.llm_response_cache,
                    global_config=self._build_global_config(),
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                    entity_chunks_storage=self.entity_chunks,
                    relation_chunks_storage=self.relation_chunks,
                    rebuild_policy=rebuild_policy,
                    doc_status_storage=self.doc_status,
                )
            except Exception as e:
                logger.error(f"[purge] Failed to rebuild knowledge from chunks: {e}")
                raise _PurgeStageError(
                    f"Failed to rebuild knowledge graph: {e}",
                    stage="rebuild_knowledge_graph",
                ) from e

            # Persist the rebuilt graph/vector/tracking state before the
            # source chunks disappear — a crash after this flush leaves a
            # fully repaired graph plus still-present chunks (retryable),
            # never repaired-in-memory-only state.
            try:
                await self._insert_done()
            except Exception as e:
                logger.error(f"[purge] Failed to persist rebuilt knowledge: {e}")
                raise _PurgeStageError(
                    f"Failed to persist rebuilt knowledge: {e}",
                    stage="persist_rebuilt_knowledge",
                ) from e

        return rebuild_report

    async def _rebuild_deferred_kg_contributions(
        self,
        doc_ids: list[str],
        *,
        pipeline_status: dict,
        pipeline_status_lock: Any,
    ) -> KGRebuildReport:
        """Re-derive deferred targets from anchors and live chunk tracking.

        The caller holds the deletion reservation. All source chunks must have
        been durably removed before this call. Anchors remain until the rebuilt
        graph, vectors and tracking have been flushed and every document's
        journal has advanced to ``derived_committed``.
        """
        entities: set[str] = set()
        relations: set[tuple[str, str]] = set()
        journals: dict[str, dict] = {}
        for doc_id in dict.fromkeys(doc_ids):
            row = await require_doc_status_record(
                self.doc_status, doc_id, purpose="finalize deferred deletion"
            )
            journal = doc_status_kg_purge_journal(row)
            if not journal or journal.get("phase") != KG_PURGE_PHASE_REBUILD_DEFERRED:
                raise _PurgeStageError(
                    f"Document {doc_id} has no completed deferred purge",
                    stage="rebuild_knowledge_graph",
                )
            entity_row = await self.full_entities.get_by_id(doc_id)
            relation_row = await self.full_relations.get_by_id(doc_id)
            anchors_present = (
                isinstance(entity_row, dict)
                and isinstance(entity_row.get("entity_names"), list)
                and isinstance(relation_row, dict)
                and isinstance(relation_row.get("relation_pairs"), list)
            )
            if not anchors_present and (
                doc_status_kg_write_state(row) != KG_WRITE_STATE_PRE_GRAPH
            ):
                raise _PurgeStageError(
                    f"Recovery anchors missing for deferred document {doc_id}",
                    stage="rebuild_knowledge_graph",
                )
            if anchors_present:
                entities.update(entity_row["entity_names"])
                relations.update(
                    tuple(sorted(pair)) for pair in relation_row["relation_pairs"]
                )
            patch_entities, patch_relations = self._patch_journal_candidates(row)
            entities.update(patch_entities)
            relations.update(tuple(sorted(pair)) for pair in patch_relations)
            journals[doc_id] = journal

        entity_targets: dict[str, list[str]] = {}
        relation_targets: dict[tuple[str, str], list[str]] = {}
        nodes = await self.chunk_entity_relation_graph.get_nodes_batch(sorted(entities))
        edges = await self.chunk_entity_relation_graph.get_edges_batch(
            [{"src": src, "tgt": tgt} for src, tgt in sorted(relations)]
        )
        entity_names = [name for name in sorted(entities) if nodes.get(name)]
        relation_pairs = [pair for pair in sorted(relations) if edges.get(pair)]
        entity_tracking = (
            await self.entity_chunks.get_by_ids(entity_names)
            if self.entity_chunks is not None and entity_names
            else [None] * len(entity_names)
        )
        relation_tracking = (
            await self.relation_chunks.get_by_ids(
                [make_relation_chunk_key(*pair) for pair in relation_pairs]
            )
            if self.relation_chunks is not None and relation_pairs
            else [None] * len(relation_pairs)
        )

        def tracked_sources(tracking, graph_data):
            source_ids = (
                tracking.get("chunk_ids", [])
                if isinstance(tracking, dict)
                else graph_data.get("source_id", "").split(GRAPH_FIELD_SEP)
            )
            return list(
                dict.fromkeys(
                    source_id
                    for source_id in source_ids
                    if source_id and source_id not in RELATION_NO_EVIDENCE_SOURCE_IDS
                )
            )

        entity_sources = {
            name: tracked_sources(tracking, nodes[name])
            for name, tracking in zip(entity_names, entity_tracking)
        }
        relation_sources = {
            pair: tracked_sources(tracking, edges[pair])
            for pair, tracking in zip(relation_pairs, relation_tracking)
        }
        all_sources = sorted(
            {
                chunk_id
                for sources in (*entity_sources.values(), *relation_sources.values())
                for chunk_id in sources
            }
        )
        chunk_rows = (
            await self.text_chunks.get_by_ids(all_sources) if all_sources else []
        )
        live_chunks = {
            chunk_id: row
            for chunk_id, row in zip(all_sources, chunk_rows)
            if isinstance(row, dict)
        }
        skipped_entities: dict[str, list[str]] = {}
        skipped_relations: dict[tuple[str, str], list[str]] = {}
        for name, sources in entity_sources.items():
            remaining = [chunk_id for chunk_id in sources if chunk_id in live_chunks]
            if remaining:
                entity_targets[name] = remaining
            elif sources or tracked_sources(None, nodes[name]):
                skipped_entities[name] = sources
        for pair, sources in relation_sources.items():
            remaining = [chunk_id for chunk_id in sources if chunk_id in live_chunks]
            if remaining:
                relation_targets[pair] = remaining
            elif sources or tracked_sources(None, edges[pair]):
                skipped_relations[pair] = sources

        report = await rebuild_knowledge_from_chunks(
            entities_to_rebuild=entity_targets,
            relationships_to_rebuild=relation_targets,
            knowledge_graph_inst=self.chunk_entity_relation_graph,
            entities_vdb=self.entities_vdb,
            relationships_vdb=self.relationships_vdb,
            text_chunks_storage=self.text_chunks,
            llm_response_cache=self.llm_response_cache,
            global_config=self._build_global_config(),
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            entity_chunks_storage=self.entity_chunks,
            relation_chunks_storage=self.relation_chunks,
            doc_status_storage=self.doc_status,
        )
        # No live evidence means no safe provenance rewrite. Keep the object,
        # vector and tracking untouched, and surface the gap without preventing
        # document deletion. Source-less manual objects need no warning.
        report.degraded_entities.update(skipped_entities)
        report.degraded_relationships.update(skipped_relations)
        report.referenced_chunk_ids.update(all_sources)
        if report.has_warnings:
            await self._persist_kg_recovery_warning(
                doc_ids[0],
                {
                    "operation_id": compute_mdhash_id(
                        "\n".join(
                            sorted(
                                journal["operation_id"] for journal in journals.values()
                            )
                        ),
                        prefix="delete-",
                    )
                },
                report,
                mode="delete",
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                surviving_chunk_rows=list(live_chunks.values()),
            )
        await self._insert_done()
        for doc_id, journal in journals.items():
            await self._write_kg_purge_phase(
                doc_id,
                KG_PURGE_PHASE_DERIVED_COMMITTED,
                operation_id=journal["operation_id"],
                chunk_count=journal["chunk_count"],
                stamp_deleting=True,
            )
        return report

    async def afinalize_document_deletions(
        self, doc_ids: list[str], *, delete_llm_cache: bool = False
    ) -> list[DeletionResult]:
        """Route-only finalization under the document-delete reservation.

        The document route owns the destructive reservation and its
        ``Deleting ...`` job name. Library callers retry a deferred document
        through ``adelete_by_doc_id`` instead.
        Only pass documents whose ``adelete_by_doc_id(defer_rebuild=True)``
        returned ``deferred``. One aggregate rebuild precedes per-document
        cleanup. Rebuild failure retains every document and its anchors for
        re-deletion; individual cleanup failures retain their existing journal.
        """
        if not doc_ids:
            return []
        doc_ids = list(dict.fromkeys(doc_ids))
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=self.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=self.workspace
        )
        async with pipeline_status_lock:
            if not (
                pipeline_status.get("busy")
                and pipeline_status.get("destructive_busy")
                and str(pipeline_status.get("job_name", ""))
                .lower()
                .startswith("deleting")
            ):
                raise RuntimeError(
                    "Deferred finalization requires the batch deletion reservation"
                )
        try:
            await self._rebuild_deferred_kg_contributions(
                doc_ids,
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
            )
        except Exception as error:
            message = (
                f"Batch KG rebuild failed; documents remain DELETING for retry: {error}"
            )
            results = []
            for doc_id in doc_ids:
                row = await require_doc_status_record(
                    self.doc_status, doc_id, purpose="record deferred rebuild failure"
                )
                await self._update_delete_retry_state(
                    doc_id,
                    row,
                    deletion_stage="rebuild_knowledge_graph",
                    doc_llm_cache_ids=[],
                    error_message=message,
                    failed=True,
                )
                results.append(
                    DeletionResult(
                        status="fail",
                        doc_id=doc_id,
                        message=message,
                        status_code=500,
                        file_path=doc_status_field(row, "file_path"),
                    )
                )
            await self._flush_storages([self.doc_status])
            async with pipeline_status_lock:
                pipeline_status["latest_message"] = message
                append_pipeline_history(pipeline_status, message)
            return results
        return [
            await self.adelete_by_doc_id(doc_id, delete_llm_cache=delete_llm_cache)
            for doc_id in doc_ids
        ]

    async def adelete_by_doc_id(
        self,
        doc_id: str,
        delete_llm_cache: bool = False,
        *,
        defer_rebuild: bool = False,
    ) -> DeletionResult:
        """Delete a document and all its related data, including chunks, graph elements.

        This method orchestrates a comprehensive deletion process for a given document ID.
        It ensures that not only the document itself but also all its derived and associated
        data across different storage layers are removed or rebuilt. If entities or relationships
        are partially affected, they are rebuilt from the extraction cache of the remaining
        documents' chunks; a surviving chunk whose initial extraction is not cached is
        re-extracted with the LLM, and a failure leaves the document ``DELETING`` for a retry
        (*Deletion rebuild evidence* in ``docs/design/PurgeRecoveryContract.md``).

        **Concurrency Control Design:**

        This function implements a pipeline-based concurrency control to prevent data corruption:

        1. **Single Document Deletion** (when WE acquire pipeline):
           - Sets job_name to "Single document deletion" (NOT starting with "deleting")
           - Prevents other adelete_by_doc_id calls from running concurrently
           - Ensures exclusive access to graph operations for this deletion

        2. **Batch Document Deletion** (when background_delete_documents acquires pipeline):
           - Sets job_name to "Deleting {N} Documents" (starts with "deleting")
           - Allows multiple adelete_by_doc_id calls to join the deletion queue
           - Each call validates the job name to ensure it's part of a deletion operation

        The validation logic `if not job_name.startswith("deleting") or "document" not in job_name`
        ensures that:
        - adelete_by_doc_id can only run when pipeline is idle OR during batch deletion
        - Prevents concurrent single deletions that could cause race conditions
        - Rejects operations when pipeline is busy with non-deletion tasks

        Args:
            doc_id (str): The unique identifier of the document to be deleted.
            delete_llm_cache (bool): Whether to delete cached LLM extraction results
                associated with the document. Defaults to False. It does not
                cover cached query ANSWERS: those become unreachable when the
                deletion moves the workspace's corpus version, but the rows,
                which may quote the document, stay until
                ``aclear_query_cache`` removes them.
            defer_rebuild (bool): Stage an anchor-backed purge for aggregate
                finalization. Requires the caller's destructive batch reservation.
                A deferred result retains document records, anchors and cache IDs.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.
                - `status` (str): "success", "deferred", "not_found", "not_allowed", or "fail".
                - `doc_id` (str): The ID of the document attempted to be deleted.
                - `message` (str): A summary of the operation's result.
                - `status_code` (int): HTTP status code (e.g., 200, 404, 403, 500).
                - `file_path` (str | None): The file path of the deleted document, if available.
        """
        # Get pipeline status shared data and lock for validation
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=self.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=self.workspace
        )

        # Track whether WE acquired the pipeline. ``token`` owns the busy slot so
        # the finally releases it by owner (never clobbering a later holder).
        we_acquired_pipeline = False
        token = uuid.uuid4().hex

        # Initialized BEFORE the try so the finally can always read them, even
        # when the acquire itself (or the post-acquire status logging) raises.
        deletion_operations_started = False
        deletion_fully_completed = False
        in_final_delete_stage = False
        doc_llm_cache_ids: list[str] = []
        deletion_stage = "initializing"
        doc_status_data: dict[str, Any] | None = None
        file_path: str | None = None

        # Set by the exits after which cached answers must not be served: a
        # completed deletion, and a FAILED one, which may have removed chunks
        # or rewritten the graph before it failed (the insert run moves the
        # version on the same grounds). The write itself waits for the final
        # flush in the ``finally`` below: a query that read the new token
        # before that flush would cache an answer built from the old snapshot
        # under it.
        corpus_version_due = False

        # Acquire (or join a batch delete) INSIDE the same handoff-aware
        # try/finally as the deletion itself: any escape after the slot is
        # stamped — a cancellation or RPC failure at the acquire/logging lock
        # exit included — reaches the same owner-checked exit decision as the
        # main flow (probe ``has_work()`` → handoff or release).  A concurrent
        # enqueue can commit mailbox work the instant the reservation lock is
        # released, so an unconditional early release in that window would
        # strand it.
        try:
            # Pre-arm ownership before acquire so cancellation after the atomic
            # update cannot leak this token's reservation (the finally is
            # owner-checked; a stamp that never happened makes it a no-op).
            we_acquired_pipeline = True
            reservation = await acquire_reservation(
                pipeline_status,
                pipeline_status_lock,
                owner_key="busy_owner",
                owner=token,
                owner_kind="delete",
                flags={
                    "busy": True,
                    "operation_record": {"kind": "delete", "doc_id": doc_id},
                    "job_name": "Single document deletion",
                    "job_start": datetime.now(timezone.utc).isoformat(),
                    "docs": 1,
                    "batchs": 1,
                    "cur_batch": 0,
                    "cancellation_requested": False,
                    "latest_message": f"Starting deletion for document: {doc_id}",
                },
                reject_when=(("busy", "Pipeline is busy with another operation."),),
            )
            if reservation.acquired:
                history = (reservation.snapshot or {}).get("history_messages")
                if history is not None:
                    history[:] = [f"Starting deletion for document: {doc_id}"]
            else:
                we_acquired_pipeline = False
                if (
                    reservation.conflict
                    is PipelineReservationConflict.RECOVERY_REQUIRED
                ):
                    return DeletionResult(
                        status="not_allowed",
                        doc_id=doc_id,
                        message=reservation.message or "Pipeline recovery is required.",
                        status_code=503,
                        file_path=None,
                    )
                # Pipeline already busy - verify it's a batch deletion job.
                snapshot = reservation.snapshot or {}
                job_name = str(snapshot.get("job_name", "")).lower()
                if not job_name.startswith("deleting") or "document" not in job_name:
                    return DeletionResult(
                        status="not_allowed",
                        doc_id=doc_id,
                        message=(
                            "Deletion not allowed: current job "
                            f"'{snapshot.get('job_name')}' is not a document deletion job"
                        ),
                        status_code=403,
                        file_path=None,
                    )
                # Pipeline is busy with batch deletion - join without acquiring.

            if defer_rebuild and (
                we_acquired_pipeline or not pipeline_status.get("destructive_busy")
            ):
                return DeletionResult(
                    status="not_allowed",
                    doc_id=doc_id,
                    message="Deferring a rebuild requires the batch deletion reservation",
                    status_code=403,
                )

            async with pipeline_status_lock:
                log_message = f"Starting deletion process for document {doc_id}"
                logger.info(log_message)
                pipeline_status["latest_message"] = log_message
                append_pipeline_history(pipeline_status, log_message)

            # 1. Get the document status and related data
            doc_status_data = await self.doc_status.get_by_id(doc_id)
            if not doc_status_data:
                logger.warning(f"Document {doc_id} not found")
                return DeletionResult(
                    status="not_found",
                    doc_id=doc_id,
                    message=f"Document {doc_id} not found.",
                    status_code=404,
                    file_path="",
                )
            file_path = doc_status_data.get("file_path")

            # Check document status and log warning for non-completed documents
            raw_status = doc_status_data.get("status")
            try:
                doc_status = DocStatus(raw_status)
            except ValueError:
                doc_status = raw_status

            if doc_status != DocStatus.PROCESSED:
                if doc_status == DocStatus.PENDING:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: PENDING)"
                    )
                elif doc_status == DocStatus.PROCESSING:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: PROCESSING)"
                    )
                elif doc_status == DocStatus.PREPROCESSED:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: PREPROCESSED)"
                    )
                elif doc_status == DocStatus.FAILED:
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: FAILED)"
                    )
                elif doc_status == DocStatus.DELETING:
                    warning_msg = (
                        f"Resuming interrupted deletion of {doc_id} {file_path}"
                    )
                else:
                    status_text = (
                        doc_status.value
                        if isinstance(doc_status, DocStatus)
                        else str(doc_status)
                    )
                    warning_msg = (
                        f"Deleting {doc_id} {file_path}(previous status: {status_text})"
                    )
                logger.info(warning_msg)
                # Update pipeline status for monitoring
                async with pipeline_status_lock:
                    pipeline_status["latest_message"] = warning_msg
                    append_pipeline_history(pipeline_status, warning_msg)

            # 2. Get chunk IDs from document status
            metadata = doc_status_data.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            deferred_cleanup = (
                isinstance(metadata.get(KG_PURGE_METADATA_KEY), dict)
                and metadata[KG_PURGE_METADATA_KEY].get("deferred_rebuild") is True
            )
            metadata_cache_ids = normalize_string_list(
                metadata.get("deletion_llm_cache_ids", []),
                context=f"doc {doc_id} metadata.deletion_llm_cache_ids",
            )
            # Parse-stage LLM cache keys (docx smart_heading) ride their own
            # metadata key — no chunk llm_cache_list exists at parse time.
            # Merge them into the same deletion pool (order-preserving dedup);
            # a failed delete then persists the union back into
            # deletion_llm_cache_ids for the retry path.
            metadata_cache_ids = list(
                dict.fromkeys(
                    metadata_cache_ids
                    + normalize_string_list(
                        metadata.get("smartheading_llm_cache_ids", []),
                        context=f"doc {doc_id} metadata.smartheading_llm_cache_ids",
                    )
                )
            )
            # Order-preserving dedup so chunk_ids stays a list and satisfies the
            # storage delete contract (``delete(ids: list[str])``); a set view is
            # built below for membership/intersection checks. Staged chunks of
            # an unfinished custom-chunk operation live
            # only in the journal until commit unions them into chunks_list —
            # include them so deleting the document also cleans the staging.
            journal = metadata.get(CUSTOM_CHUNK_PATCH_METADATA_KEY)
            journal_chunk_ids = (
                normalize_string_list(
                    journal.get("chunk_ids", []),
                    context=f"doc {doc_id} custom_chunk_patch.chunk_ids",
                )
                if isinstance(journal, dict)
                else []
            )
            chunk_ids = list(
                dict.fromkeys(
                    normalize_string_list(
                        doc_status_data.get("chunks_list", []),
                        context=f"doc {doc_id} chunks_list",
                    )
                    + journal_chunk_ids
                )
            )

            if not chunk_ids:
                logger.warning(f"No chunks found for document {doc_id}")

                # Fail closed before touching anything. This
                # branch used to delete doc_status + full_docs and report
                # success WITHOUT looking at the graph at all — so a document
                # whose anchors still named live entities was reported deleted
                # while those entities stayed behind, now unattributable
                # (removing doc_status is what breaks the provenance chain).
                #
                # Run the same primitive as the chunk-backed path: with an
                # empty chunk set it refuses exactly that case, and otherwise
                # cleans up a genuinely empty stub — including its two empty
                # anchor rows, which this branch used to leave behind keyed to
                # a document that no longer exists.
                try:
                    deletion_stage = "validate_recovery_anchors"
                    await self._purge_kg_contributions(
                        doc_id,
                        chunk_ids,
                        stamp_deleting=True,
                        pipeline_status=pipeline_status,
                        pipeline_status_lock=pipeline_status_lock,
                    )
                except _PurgeStageError as purge_error:
                    deletion_stage = purge_error.purge_stage
                    raise

                # Mark that deletion operations have started
                deletion_operations_started = True

                # A prior failed deletion may have collected LLM cache IDs before the
                # chunks were removed. If delete_llm_cache is requested and persisted IDs
                # exist, clean them up now before removing the doc/status entries.
                if delete_llm_cache and metadata_cache_ids:
                    if not self.llm_response_cache:
                        no_cache_msg = (
                            f"Cannot delete LLM cache for document {doc_id}: "
                            "cache storage is unavailable"
                        )
                        logger.error(no_cache_msg)
                        async with pipeline_status_lock:
                            pipeline_status["latest_message"] = no_cache_msg
                            append_pipeline_history(pipeline_status, no_cache_msg)
                        raise Exception(no_cache_msg)
                    try:
                        deletion_stage = "delete_llm_cache"
                        await self.llm_response_cache.delete(metadata_cache_ids)
                        remaining_cache_ids = await self._get_existing_llm_cache_ids(
                            metadata_cache_ids
                        )
                        if remaining_cache_ids:
                            raise Exception(
                                f"{len(remaining_cache_ids)} LLM cache entries still exist after delete"
                            )
                        logger.info(
                            "Cleaned up %d LLM cache entries from prior attempt for document %s",
                            len(metadata_cache_ids),
                            doc_id,
                        )
                    except Exception as cache_err:
                        raise Exception(
                            f"Failed to delete LLM cache for document {doc_id}: {cache_err}"
                        ) from cache_err

                try:
                    # Still need to delete the doc status and full doc.
                    # Delete doc_status first: if full_docs.delete fails on retry, the
                    # doc_status record is already gone so the retry finds no record and
                    # treats the document as already deleted rather than creating a zombie.
                    deletion_stage = "delete_doc_entries"
                    if deferred_cleanup:
                        await self.full_docs.delete([doc_id])
                        await self._flush_storages([self.full_docs])
                        await self.doc_status.delete([doc_id])
                        await self._flush_storages([self.doc_status])
                    else:
                        await self.doc_status.delete([doc_id])
                        await self.full_docs.delete([doc_id])
                except Exception as e:
                    logger.error(
                        f"Failed to delete document {doc_id} with no chunks: {e}"
                    )
                    raise Exception(f"Failed to delete document entry: {e}") from e

                async with pipeline_status_lock:
                    log_message = (
                        f"Document deleted without associated chunks: {doc_id}"
                    )
                    logger.info(log_message)
                    pipeline_status["latest_message"] = log_message
                    append_pipeline_history(pipeline_status, log_message)

                deletion_fully_completed = True
                corpus_version_due = True
                return DeletionResult(
                    status="success",
                    doc_id=doc_id,
                    message=log_message,
                    status_code=200,
                    file_path=file_path,
                )

            # Mark that deletion operations have started
            deletion_operations_started = True

            if chunk_ids:
                # Always collect/persist cache IDs for chunk-backed documents, even when
                # this call does not request cache deletion. If a delete fails after the
                # chunks/graph have already been removed, a later retry may turn on
                # delete_llm_cache=True, and doc_status metadata is then the only durable
                # place left to recover the cache keys for cleanup.
                deletion_stage = "collect_llm_cache"
                doc_llm_cache_ids = list(metadata_cache_ids)
                if not self.text_chunks:
                    logger.info(
                        "Skipping LLM cache id collection for document %s because text chunk storage is unavailable",
                        doc_id,
                    )
                else:
                    try:
                        chunk_data_list = await self.text_chunks.get_by_ids(chunk_ids)
                        seen_cache_ids: set[str] = set(doc_llm_cache_ids)
                        for chunk_data in chunk_data_list:
                            if not chunk_data or not isinstance(chunk_data, dict):
                                continue
                            cache_ids = chunk_data.get("llm_cache_list", [])
                            if not isinstance(cache_ids, list):
                                continue
                            for cache_id in cache_ids:
                                if (
                                    isinstance(cache_id, str)
                                    and cache_id
                                    and cache_id not in seen_cache_ids
                                ):
                                    doc_llm_cache_ids.append(cache_id)
                                    seen_cache_ids.add(cache_id)
                    except Exception as cache_collect_error:
                        logger.error(
                            "Failed to collect LLM cache ids for document %s: %s",
                            doc_id,
                            cache_collect_error,
                        )
                        raise Exception(
                            f"Failed to collect LLM cache ids for document {doc_id}: {cache_collect_error}"
                        ) from cache_collect_error

                if doc_llm_cache_ids:
                    try:
                        doc_status_data = await self._update_delete_retry_state(
                            doc_id,
                            doc_status_data,
                            deletion_stage=deletion_stage,
                            doc_llm_cache_ids=doc_llm_cache_ids,
                            failed=False,
                        )
                    except Exception as status_write_error:
                        logger.error(
                            "Failed to persist LLM cache IDs for document %s to retry state: %s",
                            doc_id,
                            status_write_error,
                        )
                        # Describe whether this is a fresh attempt or a retry so
                        # operators can tell whether prior partial deletions exist.
                        attempt_context = (
                            "retry — prior partial deletions may exist"
                            if metadata_cache_ids
                            else "deletion not yet started"
                        )
                        raise Exception(
                            f"Failed to persist LLM cache IDs for document {doc_id} "
                            f"({attempt_context}): {status_write_error}"
                        ) from status_write_error
                    logger.info(
                        "Collected %d LLM cache entries for document %s",
                        len(doc_llm_cache_ids),
                        doc_id,
                    )
                else:
                    logger.info("No LLM cache entries found for document %s", doc_id)

            # 4. Purge every KG contribution of this document, then its chunks.
            #
            # Delegated to the shared primitive rather than reimplemented here
            # Two things follow from that:
            #
            #  * The primitive refuses to start without a recovery proof, so a
            #    document whose anchors were lost fails closed with a 409
            #    instead of silently skipping graph cleanup and orphaning its
            #    entities. Candidates anchored ONLY in an unfinished
            #    custom-chunk patch journal are covered too — the primitive
            #    reads that journal itself and unions them in, since a
            #    patch-mode merge writes no anchor rows of its own — and this
            #    path already merged the journal's staged chunk ids into
            #    ``chunk_ids`` above.
            #  * Destructive ordering is the primitive's (correct) one. The
            #    inline implementation this replaces deleted the chunks BEFORE
            #    repairing the graph, which is the window where a mid-delete
            #    failure left graph objects pointing at chunks that no longer
            #    existed.
            #
            # The failing step travels on the exception as ``purge_stage`` so
            # ``deletion_failure_stage`` keeps reporting the same granularity
            # it always did.
            try:
                deletion_stage = "validate_recovery_anchors"
                await self._purge_kg_contributions(
                    doc_id,
                    chunk_ids,
                    stamp_deleting=True,
                    defer_rebuild=defer_rebuild,
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                )
            except _PurgeStageError as purge_error:
                deletion_stage = purge_error.purge_stage
                raise

            if defer_rebuild:
                current = await require_doc_status_record(
                    self.doc_status, doc_id, purpose="check deferred deletion outcome"
                )
                journal = doc_status_kg_purge_journal(current)
                if journal and journal.get("phase") == KG_PURGE_PHASE_REBUILD_DEFERRED:
                    return DeletionResult(
                        status="deferred",
                        doc_id=doc_id,
                        message="Document purge staged; awaiting batch KG rebuild",
                        file_path=file_path,
                    )

            # 9. Delete LLM cache while the document status still exists so a failure
            # remains retryable via the same doc_id.
            log_message = f"Document {doc_id} successfully deleted"
            if delete_llm_cache and doc_llm_cache_ids:
                if not self.llm_response_cache:
                    log_message = (
                        f"Cannot delete LLM cache for document {doc_id}: "
                        "cache storage is unavailable"
                    )
                    logger.error(log_message)
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = log_message
                        append_pipeline_history(pipeline_status, log_message)
                    raise Exception(log_message)
                try:
                    deletion_stage = "delete_llm_cache"
                    await self.llm_response_cache.delete(doc_llm_cache_ids)
                    # Some storage implementations do not raise on delete errors and
                    # instead only log internally, so confirm the cache entries are
                    # actually gone before deleting the document/status records.
                    remaining_cache_ids = await self._get_existing_llm_cache_ids(
                        doc_llm_cache_ids
                    )
                    if remaining_cache_ids:
                        doc_llm_cache_ids = remaining_cache_ids
                        raise Exception(
                            f"{len(remaining_cache_ids)} LLM cache entries still exist after delete"
                        )
                    cache_log_message = f"Successfully deleted {len(doc_llm_cache_ids)} LLM cache entries for document {doc_id}"
                    logger.info(cache_log_message)
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = cache_log_message
                        append_pipeline_history(pipeline_status, cache_log_message)
                    log_message = cache_log_message
                except Exception as cache_delete_error:
                    log_message = (
                        f"Failed to delete LLM cache for document {doc_id}: "
                        f"{cache_delete_error}"
                    )
                    logger.error(log_message)
                    logger.error(traceback.format_exc())
                    async with pipeline_status_lock:
                        pipeline_status["latest_message"] = log_message
                        append_pipeline_history(pipeline_status, log_message)
                    raise Exception(log_message) from cache_delete_error

            # 10. (The recovery anchor rows were deleted by the purge above —
            # LAST within that operation, and only once its journal recorded
            # that the chunks were gone. Deleting them again here would be
            # redundant, and doing it BEFORE the LLM cache step, as this
            # function used to, removed the retry's recovery proof while work
            # remained.)

            # 11. Delete original document and status.
            # doc_status is deleted first so that if full_docs.delete fails, a retry
            # finds no doc_status record and treats the document as already gone,
            # rather than finding a doc_status that points to a missing full_docs entry.
            try:
                deletion_stage = "delete_doc_entries"
                if deferred_cleanup:
                    # The journal remains the retry anchor until all remaining
                    # payload cleanup is durable, including on a single retry.
                    await self.full_docs.delete([doc_id])
                    await self._flush_storages([self.full_docs])
                    await self.doc_status.delete([doc_id])
                    await self._flush_storages([self.doc_status])
                else:
                    in_final_delete_stage = True
                    await self.doc_status.delete([doc_id])
                    await self.full_docs.delete([doc_id])
            except Exception as e:
                logger.error(f"Failed to delete document and status: {e}")
                raise Exception(f"Failed to delete document and status: {e}") from e

            deletion_fully_completed = True
            corpus_version_due = True
            return DeletionResult(
                status="success",
                doc_id=doc_id,
                message=log_message,
                status_code=200,
                file_path=file_path,
            )

        except SharedChunkConflict as e:
            return DeletionResult(
                status="fail",
                doc_id=doc_id,
                message=str(e),
                status_code=409,
                file_path=file_path,
            )
        except (RecoveryAnchorMissingError, KGPurgeOperationConflictError) as e:
            # A refused PRECONDITION, not a failed deletion: the purge raised
            # before its first write, so nothing was deleted and the document
            # is exactly as it was. Surfaced as 409 rather than 500 because
            # retrying unchanged will refuse again — the operator has to run
            # the integrity audit first. The message is written to be
            # client-safe and names that remedy.
            error_message = str(e)
            logger.error(f"Refusing to delete document {doc_id}: {e}")
            try:
                if doc_status_data is not None:
                    doc_status_data = await self._update_delete_retry_state(
                        doc_id,
                        doc_status_data,
                        deletion_stage="validate_recovery_anchors",
                        doc_llm_cache_ids=doc_llm_cache_ids,
                        error_message=error_message,
                        failed=True,
                    )
            except Exception as status_update_error:
                logger.error(
                    "Failed to record recovery-anchor refusal for document %s: %s",
                    doc_id,
                    status_update_error,
                )
            return DeletionResult(
                status="fail",
                doc_id=doc_id,
                message=error_message,
                status_code=409,
                file_path=file_path,
            )

        except Exception as e:
            error_message = f"Error while deleting document {doc_id}: {e}"
            logger.error(error_message)
            logger.error(traceback.format_exc())
            try:
                # Do not attempt to write retry state if doc_status was already deleted:
                # upsert would re-create the record as a zombie. All earlier stages still
                # have doc_status intact and can safely update it, even if some chunk/graph
                # data has already been removed.
                if doc_status_data is not None and not in_final_delete_stage:
                    doc_status_data = await self._update_delete_retry_state(
                        doc_id,
                        doc_status_data,
                        deletion_stage=deletion_stage,
                        doc_llm_cache_ids=doc_llm_cache_ids,
                        error_message=error_message,
                        failed=True,
                    )
            except Exception as status_update_error:
                logger.error(
                    "Failed to update deletion retry state for document %s: %s",
                    doc_id,
                    status_update_error,
                )
                logger.error(traceback.format_exc())
                error_message = (
                    f"{error_message}. Additionally, failed to persist retry state: "
                    f"{status_update_error}. Manual cleanup may be required."
                )
            corpus_version_due = True
            return DeletionResult(
                status="fail",
                doc_id=doc_id,
                message=error_message,
                status_code=500,
                file_path=file_path,
            )

        finally:
            # A direct SDK delete holds ``busy`` WITHOUT ``destructive_busy``,
            # so concurrent enqueues are permitted the whole time: an
            # ``ainsert`` lands its PENDING row + document message, and its
            # busy-refused process call arms the auto-rescan flag.  Those
            # signals live only in the mailbox — releasing without a handoff
            # would strand them until an unrelated trigger.  Mirror the
            # custom-chunks exit: probe ``has_work()`` in the owner-checked
            # critical section and hand the slot to a processing run instead
            # of releasing.  A resolve/probe failure fails TOWARD handoff (the
            # driven run re-probes and its finally releases — never a wedge).
            #
            # This await precedes the cancellation-resistant release — safe
            # only because get_pipeline_ingress is suspension-free by contract
            # (see its docstring).  Only resolved when WE own the slot: a
            # joined batch delete leaves the handoff to the batch's own exit.
            handoff_ingress = None
            if we_acquired_pipeline:
                try:
                    handoff_ingress = await get_pipeline_ingress(self.workspace)
                except Exception as ingress_error:
                    logger.warning(
                        "single-delete exit: pipeline ingress unavailable; "
                        "failing toward handoff so mailbox-only work is not "
                        f"silently deferred: {ingress_error}"
                    )

            def _release_action(status):
                # Owner-checked exit decision (+ cancellation reset +
                # completion log), applied atomically. Runs via
                # with_reservation_lock so it is cancellation-resistant and
                # cannot clobber a later holder.
                completion_msg = f"Deletion process completed for document: {doc_id}"
                updates = {
                    "operation_record": None,
                    "cancellation_requested": False,
                    "latest_message": completion_msg,
                }
                if handoff_ingress is None:
                    ingress_has_work = True  # fail toward handoff
                else:
                    try:
                        ingress_has_work = handoff_ingress.has_work()
                    except Exception as probe_error:
                        ingress_has_work = True  # fail toward handoff
                        logger.warning(
                            "single-delete exit: ingress has_work probe "
                            "failed; handing off so a committed manual retry "
                            "or enqueued document is not silently deferred: "
                            f"{probe_error}"
                        )
                append_pipeline_history(status, completion_msg)
                logger.info(completion_msg)
                if ingress_has_work:
                    status.update(updates)
                    return "handoff"  # keep busy (owner stays ours)
                updates.update({"busy": False, "busy_owner": None})
                status.update(updates)
                return "released"

            def _terminal_release(status):
                # Owner-checked backstop: release the slot we still hold (a
                # no-op when the handoff run — or a later holder — already
                # released it).
                status.update(
                    {
                        "busy": False,
                        "busy_owner": None,
                        "operation_record": None,
                        "cancellation_requested": False,
                    }
                )

            try:
                # ALWAYS ensure persistence if any deletion operations were started
                if deletion_operations_started:
                    # Plain _insert_done: this finally reports the deletion as
                    # successful after logging a persistence error, so discarding
                    # pending DELETES here would drop them with no retry and leave
                    # stale vectors/KV behind. Keep them buffered for a later flush.
                    try:
                        await self._insert_done()
                    except Exception as persistence_error:
                        persistence_error_msg = f"Failed to persist data after deletion attempt for {doc_id}: {persistence_error}"
                        logger.error(persistence_error_msg)
                        logger.error(traceback.format_exc())

                        if deletion_fully_completed:
                            # All deletion stages succeeded; the flush error is a post-cleanup
                            # concern. Do not override the success result already returned.
                            logger.error(
                                "Post-deletion persistence flush failed for %s, "
                                "but deletion completed successfully: %s",
                                doc_id,
                                persistence_error,
                            )
                        # Otherwise an except block already returned the fail result, or a
                        # BaseException (e.g. a cancellation) is propagating. Only log the
                        # persistence error: a return here would swallow that exception.
                else:
                    logger.debug(
                        f"No deletion operations were started for document {doc_id}, skipping persistence"
                    )

                # After the flush, still inside the slot. A deletion the
                # batch itself issued leaves the one write to the batch's
                # exit; any other one, joined or not, writes its own.
                if corpus_version_due and not CORPUS_VERSION_WRITE_OWNED_BY_BATCH.get():
                    await advance_corpus_version(
                        self.configuration_storage,
                        self.workspace,
                        source=UPDATED_BY_DELETE,
                        pipeline_status=pipeline_status,
                        pipeline_status_lock=pipeline_status_lock,
                    )
            finally:
                # Exit the slot even if the flush above was cancelled or
                # returned — owner-checked + cancellation-resistant, so a cancel
                # during _insert_done can never leave the pipeline wedged.
                if we_acquired_pipeline:
                    try:
                        decision = await with_reservation_lock(
                            pipeline_status,
                            pipeline_status_lock,
                            owner_key="busy_owner",
                            token=token,
                            action=_release_action,
                        )
                        if decision == "handoff":
                            # busy is still True (ours); the handoff run takes
                            # over the slot and releases it at its own exit.
                            # Pass our token so it owns and releases the SAME
                            # reservation. A pending cancellation makes this
                            # await re-raise immediately, deferring the drain
                            # to the next trigger — the backstop below still
                            # releases the slot.
                            try:
                                await self.apipeline_process_enqueue_documents(
                                    _holding_busy=True, token=token
                                )
                            except Exception as drain_error:
                                logger.warning(
                                    "Failed to process queued documents handed "
                                    "off from a single-document delete: "
                                    f"{drain_error}"
                                )
                    finally:
                        await with_reservation_lock(
                            pipeline_status,
                            pipeline_status_lock,
                            owner_key="busy_owner",
                            token=token,
                            action=_terminal_release,
                        )

    # ------------------------------------------------------------------
    # Admin-write gate
    # ------------------------------------------------------------------

    def _admin_write_gate_required(self) -> bool:
        """Whether every admin write takes the whole gate.

        Where this holds, every writer takes the admin lock, the ``busy``
        reservation and its hold ceiling. Elsewhere only a rename, a merge and
        an entity deletion take the admin lock (see ``_admin_write_gate``).

        Decided by two class-level declarations and by nothing else:

        * the graph storage's ``requires_single_writer`` (``NetworkXStorage``):
          its reload on a peer commit discards an uncommitted mutation;
        * a chunk-tracking KV storage's ``buffers_writes_per_process``
          (``OpenSearchKVStorage``): the pipeline's tracking writes stay in
          its worker's buffer until the document is flushed, so an admin write
          on another worker would merge into a row that lacks them and
          overwrite the pipeline's addition. Holding ``busy`` excludes that,
          because the pipeline flushes every document before it releases
          ``busy``.

        Nothing else qualifies. ``NanoVectorDBStorage`` and
        ``FaissVectorDBStorage`` replay their pending buffers over a reloaded
        snapshot, ``JsonKVStorage`` / ``JsonDocStatusStorage`` have no reload
        path at all (their data is a shared Manager mapping), and every other
        server-backed store writes immediately with row/transaction-level
        concurrency of its own. Those combinations take the admin lock only for
        the writers that need it: excluding the pipeline, or serializing
        writers the keyed locks already order, would be a throughput
        regression for no correctness gain.
        """
        if getattr(
            type(self.chunk_entity_relation_graph), "requires_single_writer", False
        ):
            return True
        return any(
            getattr(type(storage), "buffers_writes_per_process", False)
            for storage in (
                getattr(self, "entity_chunks", None),
                getattr(self, "relation_chunks", None),
            )
        )

    def _admin_write_hold_ceiling(self) -> float:
        """The effective hold ceiling, never ``None``.

        ``__post_init__`` resolves the field for every real instance, so this
        normally just returns it. The fallback covers an instance built without
        it -- ``LightRAG.__new__(LightRAG)`` test rigs, or an attribute reset to
        ``None`` at runtime -- which would otherwise reach
        ``loop.call_later(None, ...)`` and fail with ``delay must not be None``,
        an error naming nothing that would help. It repeats the same derivation,
        so a fully built instance cannot take a different value through it.
        """
        configured = getattr(self, "admin_write_max_hold_seconds", None)
        if configured is not None:
            return configured
        return _default_admin_write_hold_seconds(
            getattr(self, "default_embedding_timeout", DEFAULT_EMBEDDING_TIMEOUT)
        )

    def _validate_admin_write_bounds(self) -> None:
        """Refuse a hold ceiling that cannot survive one embedding round-trip.

        Called from ``__post_init__`` once the graph storage exists, and ONLY
        when ``_admin_write_gate_required()`` -- a backend combination that
        never takes the reservation must not be refused startup over a knob it
        does not use.

        The relation was documented in ``env.example`` and enforced nowhere. A
        ceiling below the embedding timeout stops every admin write that
        reaches the embedder, and stops it at a point where a commit may
        already have landed -- the one failure mode this whole gate works to
        report honestly. Only an EXPLICIT ceiling can get here: the derived
        default is ``6x`` the same instance's timeout, so it cannot.

        **Not checked here: ``acquire timeout <= ceiling``.** An earlier
        revision warned on it, reasoning that the ceiling releases the admin
        lock first so any longer wait is wasted. That reasoning is wrong, and
        the warning pushed operators toward shorter timeouts and avoidable
        409s. The admin lock is taken BEFORE the ceiling starts (the
        ``pipeline_status`` fetch and the reservation acquire run inside the
        lock and outside the ceiling) and released AFTER it ends, and a
        cancellation-resistant commit runs to completion past the expiry --
        measured at 5.01s of lock hold under a 1s ceiling. So the lock is
        always held longer than the ceiling, by an amount no static comparison
        can bound, and a longer acquire timeout genuinely does let a queued
        write through. Do not reinstate the check.
        """
        if not self._admin_write_gate_required():
            return
        if self.admin_write_max_hold_seconds < self.default_embedding_timeout:
            raise ValueError(
                "LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS "
                f"({self.admin_write_max_hold_seconds:g}s) must be at least the "
                f"embedding timeout ({self.default_embedding_timeout:g}s): the "
                "embedding round-trip runs inside the admin-write hold, so a "
                "lower ceiling stops every knowledge-graph edit that reaches "
                "the embedder -- possibly after its commit has already landed. "
                "Raise the ceiling (at least "
                f"{ADMIN_WRITE_HOLD_EMBEDDING_MULTIPLIER:g}x the embedding "
                "timeout is recommended, which is what leaving it unset gives "
                "you) or lower EMBEDDING_TIMEOUT."
            )

    def _admin_write_lock_namespace(self) -> str:
        workspace = self.workspace or ""
        if workspace:
            return f"{workspace}:{ADMIN_WRITE_LOCK_NAMESPACE_SUFFIX}"
        return ADMIN_WRITE_LOCK_NAMESPACE_SUFFIX

    async def _acquire_admin_lock(self, admin_lock, operation: str) -> None:
        """Wait for the workspace admin lock, bounded; 409 after the timeout."""
        # WAIT for a peer admin write, bounded. ``_KeyedLockContext.__aenter__``
        # rolls back partially acquired keys under a shield on cancellation, so
        # a timeout here leaks nothing. ``asyncio.timeout`` (3.11+) runs the
        # acquire in THIS task, so an acquisition that lands in the same tick
        # as the expiry is either kept or rolled back -- never completed in a
        # wrapper task whose result the timeout then throws away; ``wait_for``
        # is the 3.10 fallback.
        try:
            timeout_cm = getattr(asyncio, "timeout", None)
            if timeout_cm is not None:
                async with timeout_cm(ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT):
                    await admin_lock.__aenter__()
            else:  # pragma: no cover - Python 3.10 only
                await asyncio.wait_for(
                    admin_lock.__aenter__(), timeout=ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT
                )
        except asyncio.TimeoutError:
            raise AdminWriteGateRefusedError(
                f"{ADMIN_WRITE_LOCK_BUSY_PREFIX}: `{operation}` waited "
                f"{ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT:g}s for the workspace admin "
                "lock held by another entity/relation edit. Retry once that edit "
                "has finished.",
                fence="admin_lock",
            ) from None

    @asynccontextmanager
    async def _admin_write_gate(
        self, operation: str, *, rewrites_neighbour_edges: bool = False
    ):
        """Serialize an admin graph write against its peers and the pipeline.

        Wraps the body of every public admin graph writer -- the seven
        ``utils_graph`` flows plus ``ainsert_custom_kg``. Where
        ``_admin_write_gate_required()`` -- the graph storage's class declares
        ``requires_single_writer`` (``NetworkXStorage``), or a chunk-tracking
        KV storage declares ``buffers_writes_per_process``
        (``OpenSearchKVStorage``) -- every writer takes the whole gate.
        Elsewhere only a writer passing ``rewrites_neighbour_edges`` (a rename,
        a merge, an entity deletion) takes the admin lock, with no reservation
        and no hold ceiling: a rename or merge rewrites edges whose far
        endpoint it does not lock and then deletes the old node, so two
        concurrent edits of adjacent entities lose the edge between them. The
        other writers lock both endpoints of every edge they write, so the
        per-entity keyed locks already order them.

        Two halves, one fixed acquisition order::

            admin lock (WAITS)  ->  admin reservation (REFUSES)  ->  per-key locks

        The admin lock queues a peer admin write for up to
        ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``, then refuses with 409. The
        reservation takes the pipeline's ``busy`` flag as ``kind="admin"`` and
        refuses immediately on ``busy`` / ``scanning``, also 409; the two are
        told apart by the leading phrase of the message. Both cover mutate AND
        commit, embedding round-trip included -- a lock around the commit alone
        would leave the mid-flow reload open, which is the whole defect.

        Rules for anyone extending this:

        * **Never acquire the admin lock inside ``lightrag/utils_graph.py``.**
          Wrapping at this level is what keeps the order automatic for any
          helper added later, and the per-entity keys must stay INSIDE it --
          ``amerge_entities`` takes several at once and the reverse order
          deadlocks.
        * The lock is taken first on purpose: the reservation refuses without
          waiting, so the other order would refuse the second concurrent admin
          write instead of queueing it.
        * A pipeline start deferred during the hold is driven once on release;
          a cancellation exit gives up the operation's unpublished graph
          mutations. Both are handled below, in the ``except`` and ``finally``.
        * Every exit after the body ran, a failed one included, moves the
          workspace's corpus version so answers cached before the edit are
          not served; a refused or cancelled write does not.

        **Accepted residue.** The hold ceiling stops a write by cancelling it,
        and a commit already in flight is allowed to finish, so an operation
        reported as failed may have written durably. It is reported rather than
        hidden (``_AdminHoldCeiling`` reads the deferred-cancellation stamp and
        says which case happened); recovery is to re-read the object, and a
        blind retry is what turns this into "entity already exists".

        ``pipeline_status`` not bootstrapped (a test rig without
        ``initialize_storages``) means there is no pipeline to exclude, so only
        the admin lock is taken.

        **Full contract: ``docs/design/PipelineConcurrencyContract.md``** --
        why each half exists, what the reservation does and does not set, crash
        semantics, and the release-time drive obligation including why a
        synchronous wrapper must await it.
        """
        gate_required = self._admin_write_gate_required()
        if not gate_required and not rewrites_neighbour_edges:
            async with self._corpus_version_after_admin_write():
                yield
            return

        workspace = self.workspace or ""
        admin_lock = get_storage_keyed_lock(
            [ADMIN_WRITE_LOCK_KEY],
            namespace=self._admin_write_lock_namespace(),
            enable_logging=False,
        )
        if not gate_required:
            # The admin lock alone. A rename or merge rewrites every incident
            # edge without locking its far endpoint and then deletes the old
            # node, which cascades: two unserialized edits of adjacent
            # entities each delete the edge the other has just written.
            await self._acquire_admin_lock(admin_lock, operation)
            try:
                async with self._corpus_version_after_admin_write():
                    yield
            finally:
                await admin_lock.__aexit__(None, None, None)
            return
        await self._acquire_admin_lock(admin_lock, operation)

        # Generated BEFORE any await so the ``finally`` can release by owner
        # even if the acquire below is cancelled at its lock exit.
        token = uuid.uuid4().hex
        reserved = False
        cancelled = False
        # Whether the body actually ran. Only then can this operation own
        # uncommitted graph mutations -- and only then is the single-writer
        # invariant established, so that only then may they be given up.
        entered_body = False
        try:
            try:
                pipeline_status = await get_namespace_data(
                    "pipeline_status", workspace=workspace
                )
            except PipelineNotInitializedError:
                pipeline_status = None
            if pipeline_status is not None:
                pipeline_status_lock = get_namespace_lock(
                    "pipeline_status", workspace=workspace
                )
                # Set before the acquire: a cancellation at its lock exit must
                # still reach the owner-checked release below.
                reserved = True
                result = await acquire_reservation(
                    pipeline_status,
                    pipeline_status_lock,
                    owner_key="busy_owner",
                    owner=token,
                    owner_kind="admin",
                    flags={"busy": True},
                    reject_when=(
                        (
                            "busy",
                            f"{ADMIN_WRITE_PIPELINE_BUSY_PREFIX}. Wait for the "
                            "running job to finish before editing the knowledge "
                            "graph.",
                        ),
                        (
                            "scanning",
                            f"{ADMIN_WRITE_PIPELINE_BUSY_PREFIX}. A document scan "
                            "is in progress; wait for it to complete before "
                            "editing the knowledge graph.",
                        ),
                    ),
                )
                if not result.acquired:
                    # The slot is somebody else's: we never held it, so there is
                    # nothing to release and -- more to the point -- no pipeline
                    # start can have been deferred by a hold we do not have. Clear
                    # the flag so the ``finally`` skips the release-time drive
                    # instead of driving the queue on a write that never ran.
                    reserved = False
                    raise AdminWriteGateRefusedError(
                        result.message, conflict=result.conflict, fence=result.fence
                    )
            async with _AdminHoldCeiling(
                self._admin_write_hold_ceiling(), f"Admin write `{operation}`"
            ):
                entered_body = True
                yield
        except (asyncio.CancelledError, AdminWriteHoldExceededError) as exc:
            # The one exit the operation's own handlers never see: every admin
            # flow guards its body with ``except Exception``, which cannot catch
            # a ``CancelledError``, so a write killed between its graph mutation
            # and its commit leaves that mutation in the process-wide in-memory
            # graph with nothing owing anything about it. Give it up here, while
            # the admin lock and the reservation are still held so no other
            # writer can be mid-mutation -- otherwise the release-time drive or
            # the next unrelated admin write commits it, and an operation
            # reported as failed becomes durable after the fact.
            #
            # ONLY once the body ran. The graph is process-wide and shared with
            # the pipeline, and the "no other writer" clause above is exactly
            # what the reservation buys: before it, a cancellation here (waiting
            # on ``get_namespace_data`` or the reservation lock, with the
            # PIPELINE holding ``busy``) would condemn the pipeline's own
            # in-flight mutations, which then vanish through a reload that is
            # deliberately exempt from the dirty-graph backstop -- its batch
            # commits successfully WITHOUT the changes it made.
            if entered_body:
                self._discard_uncommitted_graph_mutations(operation)
                self._discard_buffered_tracking_writes(operation)
            # Only a real cancellation suppresses the release-time drive:
            # driving the pipeline from a cancelled task would start work
            # nobody is waiting for, and the mailbox flag is sticky so the next
            # scan or upload picks it up. A ceiling expiry is a completed
            # failure of THIS write, not of the caller, so it still drives.
            #
            # Catching the cancellation out here rather than around the body
            # also covers the acquire: a cancellation landing at the
            # reservation lock's exit can leave ``busy`` ours, which is why
            # ``reserved`` is set before the acquire.
            cancelled = isinstance(exc, asyncio.CancelledError)
            raise
        except Exception:
            # A failed write must not leave chunk-tracking rows in a
            # per-process buffer: released from the gate, a later flush would
            # publish them over whatever another worker committed since. Every
            # failure exit drops them here, in one place, rather than in each
            # flow -- see ``_discard_buffered_tracking_writes``.
            if entered_body:
                self._discard_buffered_tracking_writes(operation)
            raise
        finally:
            try:
                if reserved:
                    # Owner-checked and cancellation-resistant: a no-op if the
                    # acquire was cancelled at its lock exit without taking the
                    # slot, or if the slot was reclaimed from us. A refusal never
                    # gets here -- it clears ``reserved`` above.
                    await release_owned_reservation(
                        workspace,
                        owner_key="busy_owner",
                        token=token,
                        action=_release_admin_busy,
                    )
            finally:
                await admin_lock.__aexit__(None, None, None)
            try:
                # The write's commit is behind us and the slot is released;
                # the version moves before a deferred pipeline run starts, so
                # that run's length is not added to how long the answers
                # cached before this edit stay reachable. A cancelled write
                # gave its mutations up above and moves nothing.
                if entered_body and not cancelled:
                    await self._advance_corpus_version(
                        UPDATED_BY_ADMIN_WRITE,
                        pipeline_status=pipeline_status,
                        pipeline_status_lock=(
                            None if pipeline_status is None else pipeline_status_lock
                        ),
                    )
            finally:
                if reserved and not cancelled:
                    await self._drive_pipeline_if_deferred(workspace)

    @asynccontextmanager
    async def _corpus_version_after_admin_write(self):
        """Move the corpus version once the wrapped admin write has exited.

        For the gate's two exits that hold no reservation. A write that
        FAILED may have mutated before it failed, so it moves the version
        too; a cancelled one does not (nothing reports what it left behind,
        and the next corpus change moves the version anyway).
        """
        try:
            yield
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._advance_corpus_version(UPDATED_BY_ADMIN_WRITE)
            raise
        else:
            await self._advance_corpus_version(UPDATED_BY_ADMIN_WRITE)

    async def _advance_corpus_version(self, source: str, **history: Any) -> bool:
        """Move this workspace's corpus version; never raises ``Exception``.

        Called from ``finally`` and ``except`` blocks, where a second error
        would replace the operation's own. The storage is read with
        ``getattr`` for that reason: an instance whose storages were never
        built reports a failed write like any other, instead of raising.
        A caller that holds no pipeline status gets the workspace's own, so
        a failed write reaches the history on every path that has one.
        """
        if history.get("pipeline_status") is None:
            try:
                history = {
                    "pipeline_status": await get_namespace_data(
                        "pipeline_status", workspace=self.workspace
                    ),
                    "pipeline_status_lock": get_namespace_lock(
                        "pipeline_status", workspace=self.workspace
                    ),
                }
            except Exception:
                # Not initialized (or unreachable): the log still reports.
                history = {}
        return await advance_corpus_version(
            getattr(self, "configuration_storage", None),
            self.workspace,
            source=source,
            **history,
        )

    def _discard_uncommitted_graph_mutations(self, operation: str) -> None:
        """Give up graph mutations an interrupted admin write left unpublished.

        Called from the gate's cancellation exit only, and deliberately: every
        other way out of the body ran the flow's own ``except Exception``
        handlers, whose per-path residues are decided and documented where they
        happen. A cancellation runs none of them.

        Synchronous all the way down (see
        :meth:`BaseGraphStorage.discard_uncommitted_mutations`), so it cannot be
        interrupted by a second cancellation the way an ``await`` here could.
        Unconditional: the base method is a no-op returning ``False``, so the
        backends with nothing to give up need no test of their own here.

        Never raises. It runs while a cancellation or the ceiling's error is
        already propagating, and swallowing that to report a bookkeeping
        failure would lose the reason the operation actually failed.
        """
        graph = getattr(self, "chunk_entity_relation_graph", None)
        if graph is None:
            return
        try:
            graph.discard_uncommitted_mutations(
                f"admin write `{operation}` was interrupted before its commit"
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.error(
                f"Failed to discard uncommitted graph mutations after the "
                f"interrupted admin write `{operation}`: {e}"
            )

    def _discard_buffered_tracking_writes(self, operation: str) -> None:
        """Drop chunk-tracking writes a failed admin write left buffered.

        Called on EVERY failure exit of the gate's body -- an exception, a
        cancellation, the hold ceiling -- while the admin lock and the
        reservation are still held. A tracking row is a whole row produced by
        read-modify-write, so one that outlives its operation in a per-process
        buffer is flushed later over a newer commit and erases that writer's
        attribution. What is dropped leaves a row too broad or stale, never an
        object without attribution it had.

        Only a storage declaring ``buffers_writes_per_process`` has anything to
        drop. Synchronous and never raising, for the reasons given on
        :meth:`_discard_uncommitted_graph_mutations`.
        """
        for name in ("entity_chunks", "relation_chunks"):
            storage = getattr(self, name, None)
            if storage is None or not getattr(
                type(storage), "buffers_writes_per_process", False
            ):
                continue
            try:
                dropped = storage.discard_buffered_writes()
            except Exception as e:  # pragma: no cover - defensive
                logger.error(
                    f"Failed to discard buffered {name} writes after the failed "
                    f"admin write `{operation}`: {e}"
                )
                continue
            if dropped:
                logger.warning(
                    f"Admin write `{operation}` failed with {dropped} uncommitted "
                    f"{name} write(s) buffered; they were discarded so they "
                    "cannot overwrite a later commit."
                )

    async def _drive_pipeline_if_deferred(self, workspace: str) -> None:
        """Start the release-time queue drive when the hold turned a start away.

        Read-only on the mailbox: ``counts()["auto_rescan_pending"]`` does not
        consume the flag, so a drive that never runs (a failure here, or a
        cancelled one) leaves it armed for the next scan or upload. Any error
        is logged, never raised -- the admin write already succeeded or failed
        on its own terms.

        Backgrounded on an event loop that outlives this call, AWAITED under a
        synchronous wrapper -- see :data:`_SYNC_WRAPPER_DRIVES_INLINE` for why
        a background task there is not merely ineffective but harmful. So a
        synchronous ``create_entity`` / ``edit_relation`` / ... blocks until the
        queue is drained, and only when a pipeline start was actually deferred
        during its hold.
        """
        try:
            ingress = await get_pipeline_ingress(workspace)
            if not ingress.counts().get("auto_rescan_pending"):
                return
        except Exception as e:
            logger.error(
                f"[{workspace}] Could not read the pipeline ingress after an "
                f"admin write; a deferred pipeline start, if any, stays armed "
                f"for the next scan or upload: {e}"
            )
            return
        if _SYNC_WRAPPER_DRIVES_INLINE.get():
            await self._deferred_pipeline_drive(workspace)
            return
        self._schedule_deferred_pipeline_drive(workspace)

    async def _deferred_pipeline_drive(self, workspace: str) -> None:
        """Drive the document queue once. Never raises into the admin result.

        The admin write has already finished on its own terms by the time this
        runs, so a failure here is logged and swallowed. A cancellation still
        propagates: the mailbox flag is re-armed by
        ``apipeline_process_enqueue_documents``'s own bookkeeping if it had
        consumed one, and the caller (a shutdown, or ``finalize_storages``)
        must not be told the drive completed.
        """
        try:
            await self.apipeline_process_enqueue_documents()
        except asyncio.CancelledError:
            logger.info(
                f"[{workspace}] Deferred pipeline drive after an admin write "
                "was cancelled; the queued request stays armed for the next "
                "scan or upload."
            )
            raise
        except Exception as e:
            logger.error(
                f"[{workspace}] Deferred pipeline drive after an admin write "
                f"failed: {e}"
            )

    def _schedule_deferred_pipeline_drive(self, workspace: str) -> asyncio.Task | None:
        """Drive the document queue once, in the background.

        The admin request handler must return promptly, so the drive is not
        awaited. The task is held by a strong reference
        (``_ADMIN_RELEASE_DRIVE_TASKS`` plus this instance's own set, both
        discarded by a done-callback) so it cannot be garbage-collected
        mid-run, logs its own failures, and is cancelled -- not awaited -- by
        ``finalize_storages``. Returns ``None`` when no loop can run it (loop
        closed or shutting down); the mailbox flag stays armed in that case.

        ONLY for a loop that outlives this call, and the synchronous wrappers
        set :data:`_SYNC_WRAPPER_DRIVES_INLINE` to take the inline path instead.
        What an SDK caller of the ``a*`` methods gets depends on how their loop
        is driven, and only one shape is harmful (measured, not reasoned):

        * a loop that keeps running, or ``asyncio.run(main())`` with further
          awaits after the edit -- the drive completes;
        * ``asyncio.run`` where the edit is the last step, or is followed
          straight by ``finalize_storages`` -- the drive is CANCELLED in flight.
          ``asyncio.run`` cancels pending tasks rather than draining them, and
          ``finalize_storages`` cancels these ones itself. Benign either way:
          the pipeline's own cleanup releases ``busy`` and the sticky
          auto-rescan request stays armed for the next scan or upload;
        * a hand-managed loop stopped and restarted with repeated
          ``loop.run_until_complete`` and never finalized -- the task advances
          only while the loop happens to run, so it can take the ``busy``
          reservation and then park. Dead-owner reclaim cannot clear a live
          pid. That is the stranded case, it is not a supported pattern, and it
          is what the inline path removes for the synchronous wrappers.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        if loop.is_closed():
            return None

        task = loop.create_task(
            self._deferred_pipeline_drive(workspace),
            name=f"lightrag-admin-release-drive:{workspace}",
        )
        _ADMIN_RELEASE_DRIVE_TASKS.add(task)
        drives = self._admin_release_drives()
        drives.add(task)

        def _done(t: asyncio.Task) -> None:
            _ADMIN_RELEASE_DRIVE_TASKS.discard(t)
            drives.discard(t)

        task.add_done_callback(_done)
        return task

    def _admin_release_drives(self) -> set[asyncio.Task]:
        """This instance's live release-time drives (created lazily: the
        attribute must not become a dataclass field)."""
        drives = self.__dict__.get("_admin_release_drive_tasks")
        if drives is None:
            drives = set()
            self.__dict__["_admin_release_drive_tasks"] = drives
        return drives

    async def _cancel_admin_release_drives(self) -> None:
        """Cancel and join this instance's pending release-time drives.

        Called from ``finalize_storages``: a drive still running at shutdown
        is skipped, and its mailbox flag stays armed for the next run.
        """
        drives = list(self._admin_release_drives())
        for task in drives:
            task.cancel()
        for task in drives:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def _raise_if_recovery_required(self) -> None:
        """Refuse a graph/data mutation while the workspace is fenced for
        recovery (a worker died mid custom_chunks/delete/clear, possibly leaving
        storage partially committed).

        The REST graph-edit routes go through ``check_pipeline_busy_or_raise``,
        which already refuses a fenced workspace, but a DIRECT SDK caller of the
        ``a{create,edit,delete,merge}_*`` methods bypasses that. This is the
        SDK-level fence so "refuse all mutations while fenced" holds on both
        paths. It intentionally does NOT check ``busy`` (SDK graph edits may run
        concurrently with the pipeline, guarded by per-entity keyed locks). No-op
        when pipeline_status was never initialised (test rigs).
        """
        from lightrag.exceptions import PipelineNotInitializedError

        try:
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=self.workspace
            )
        except PipelineNotInitializedError:
            return
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=self.workspace
        )
        result = await check_pipeline_status_mutation(
            pipeline_status, pipeline_status_lock
        )
        if not result.acquired:
            raise RuntimeError(result.message)

    async def adelete_by_entity(self, entity_name: str) -> DeletionResult:
        """Asynchronously delete an entity and all its relationships.

        Args:
            entity_name: Name of the entity to delete.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import adelete_by_entity

        async with self._admin_write_gate(
            "adelete_by_entity", rewrites_neighbour_edges=True
        ):
            return await adelete_by_entity(
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                entity_name,
                entity_chunks_storage=self.entity_chunks,
                relation_chunks_storage=self.relation_chunks,
            )

    def delete_by_entity(self, entity_name: str) -> DeletionResult:
        """Synchronously delete an entity and all its relationships.

        Args:
            entity_name: Name of the entity to delete.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.
        """
        return _run_sync(
            lambda: self.adelete_by_entity(entity_name),
            sync_name="delete_by_entity",
            async_name="adelete_by_entity",
            owning_loop=self._owning_loop,
        )

    async def adelete_by_relation(
        self, source_entity: str, target_entity: str
    ) -> DeletionResult:
        """Asynchronously delete a relation between two entities.

        Args:
            source_entity: Name of the source entity.
            target_entity: Name of the target entity.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import adelete_by_relation

        async with self._admin_write_gate("adelete_by_relation"):
            return await adelete_by_relation(
                self.chunk_entity_relation_graph,
                self.relationships_vdb,
                source_entity,
                target_entity,
                relation_chunks_storage=self.relation_chunks,
            )

    def delete_by_relation(
        self, source_entity: str, target_entity: str
    ) -> DeletionResult:
        """Synchronously delete a relation between two entities.

        Args:
            source_entity: Name of the source entity.
            target_entity: Name of the target entity.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.
        """
        return _run_sync(
            lambda: self.adelete_by_relation(source_entity, target_entity),
            sync_name="delete_by_relation",
            async_name="adelete_by_relation",
            owning_loop=self._owning_loop,
        )

    async def get_processing_status(self) -> dict[str, int]:
        """Get current document processing status counts

        Returns:
            Dict with counts for each status
        """
        return await self.doc_status.get_status_counts()

    async def aget_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """Get documents by track_id

        Args:
            track_id: The tracking ID to search for

        Returns:
            Dict with document id as keys and document status as values
        """
        return await self.doc_status.get_docs_by_track_id(track_id)

    async def get_entity_info(
        self, entity_name: str, include_vector_data: bool = False
    ) -> dict[str, str | None | dict[str, str]]:
        """Get detailed information of an entity.

        Args:
            entity_name: Name of the entity to look up.
            include_vector_data: DEPRECATED. Attaches a ``vector_data`` field
                read from the entity vector store. The vector store no longer
                returns the embedding, so this payload is derived from the
                graph node (the authoritative source) and duplicates
                ``graph_data``; the only signal it adds is whether a VDB record
                exists at all. No LightRAG code path sets this — it is kept for
                backward compatibility only and may be removed in a future
                release. For graph/VDB consistency, use the offline
                ``lightrag-rebuild-vdb`` check instead.

        Returns:
            ``{"entity_name", "source_id", "graph_data"}`` (plus a redundant
            ``"vector_data"`` when ``include_vector_data`` is True).
        """
        from lightrag.utils_graph import get_entity_info

        return await get_entity_info(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            entity_name,
            include_vector_data,
        )

    async def get_relation_info(
        self, src_entity: str, tgt_entity: str, include_vector_data: bool = False
    ) -> dict[str, str | None | dict[str, str]]:
        """Get detailed information of a relationship.

        Args:
            src_entity: Source entity name.
            tgt_entity: Target entity name.
            include_vector_data: DEPRECATED. Attaches a ``vector_data`` field
                read from the relationship vector store. The vector store no
                longer returns the embedding, so this payload is derived from
                the graph edge (the authoritative source) and duplicates
                ``graph_data``; the only signal it adds is whether a VDB record
                exists at all. No LightRAG code path sets this — it is kept for
                backward compatibility only and may be removed in a future
                release. For graph/VDB consistency, use the offline
                ``lightrag-rebuild-vdb`` check instead.

        Returns:
            ``{"src_entity", "tgt_entity", "source_id", "graph_data"}`` (plus a
            redundant ``"vector_data"`` when ``include_vector_data`` is True).
        """
        from lightrag.utils_graph import get_relation_info

        return await get_relation_info(
            self.chunk_entity_relation_graph,
            self.relationships_vdb,
            src_entity,
            tgt_entity,
            include_vector_data,
        )

    async def aedit_entity(
        self,
        entity_name: str,
        updated_data: dict[str, str],
        allow_rename: bool = True,
        allow_merge: bool = False,
    ) -> dict[str, Any]:
        """Asynchronously edit entity information.

        Updates entity information in the knowledge graph and re-embeds the entity in the vector database.
        Also synchronizes entity_chunks_storage and relation_chunks_storage to track chunk references.

        Args:
            entity_name: Name of the entity to edit
            updated_data: Dictionary containing updated attributes, e.g. {"description": "new description", "entity_type": "new type"}
            allow_rename: Whether to allow entity renaming, defaults to True
            allow_merge: Whether to merge into an existing entity when renaming to an existing name

        Returns:
            Dictionary containing updated entity information
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import aedit_entity

        async with self._admin_write_gate(
            "aedit_entity", rewrites_neighbour_edges="entity_name" in updated_data
        ):
            return await aedit_entity(
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                entity_name,
                updated_data,
                allow_rename,
                allow_merge,
                self.entity_chunks,
                self.relation_chunks,
            )

    def edit_entity(
        self,
        entity_name: str,
        updated_data: dict[str, str],
        allow_rename: bool = True,
        allow_merge: bool = False,
    ) -> dict[str, Any]:
        return _run_sync(
            lambda: self.aedit_entity(
                entity_name, updated_data, allow_rename, allow_merge
            ),
            sync_name="edit_entity",
            async_name="aedit_entity",
            owning_loop=self._owning_loop,
        )

    async def aedit_relation(
        self, source_entity: str, target_entity: str, updated_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Asynchronously edit relation information.

        Updates relation (edge) information in the knowledge graph and re-embeds the relation in the vector database.
        Also synchronizes the relation_chunks_storage to track which chunks reference this relation.

        Args:
            source_entity: Name of the source entity
            target_entity: Name of the target entity
            updated_data: Dictionary containing updated attributes. The final
                relation must satisfy ``weight >=`` its distinct real source
                count; set ``source_id`` to an empty string in the same edit to
                use a smaller fractional weight.

        Returns:
            Dictionary containing updated relation information
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import aedit_relation

        async with self._admin_write_gate("aedit_relation"):
            return await aedit_relation(
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                source_entity,
                target_entity,
                updated_data,
                self.relation_chunks,
            )

    def edit_relation(
        self, source_entity: str, target_entity: str, updated_data: dict[str, Any]
    ) -> dict[str, Any]:
        return _run_sync(
            lambda: self.aedit_relation(source_entity, target_entity, updated_data),
            sync_name="edit_relation",
            async_name="aedit_relation",
            owning_loop=self._owning_loop,
        )

    async def acreate_entity(
        self, entity_name: str, entity_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Asynchronously create a new entity.

        Creates a new entity in the knowledge graph and adds it to the vector database.

        Args:
            entity_name: Name of the new entity
            entity_data: Dictionary containing entity attributes, e.g. {"description": "description", "entity_type": "type"}

        Returns:
            Dictionary containing created entity information
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import acreate_entity

        async with self._admin_write_gate("acreate_entity"):
            return await acreate_entity(
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                entity_name,
                entity_data,
                before_create=self._migrate_chunk_tracking_before_creation,
                entity_chunks_storage=self.entity_chunks,
                relation_chunks_storage=self.relation_chunks,
            )

    def create_entity(
        self, entity_name: str, entity_data: dict[str, Any]
    ) -> dict[str, Any]:
        return _run_sync(
            lambda: self.acreate_entity(entity_name, entity_data),
            sync_name="create_entity",
            async_name="acreate_entity",
            owning_loop=self._owning_loop,
        )

    async def acreate_relation(
        self, source_entity: str, target_entity: str, relation_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Asynchronously create a new relation between entities.

        Creates a new relation (edge) in the knowledge graph and adds it to the vector database.

        Args:
            source_entity: Name of the source entity
            target_entity: Name of the target entity
            relation_data: Dictionary containing relation attributes. ``weight``
                is the evidence-count floor plus an optional boost. It must be
                at least the distinct real ``source_id`` count. Omit
                ``source_id`` to create a source-less fractional-weight edge.

        Returns:
            Dictionary containing created relation information
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import acreate_relation

        async with self._admin_write_gate("acreate_relation"):
            return await acreate_relation(
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                source_entity,
                target_entity,
                relation_data,
                before_create=self._migrate_chunk_tracking_before_creation,
                relation_chunks_storage=self.relation_chunks,
            )

    def create_relation(
        self, source_entity: str, target_entity: str, relation_data: dict[str, Any]
    ) -> dict[str, Any]:
        return _run_sync(
            lambda: self.acreate_relation(source_entity, target_entity, relation_data),
            sync_name="create_relation",
            async_name="acreate_relation",
            owning_loop=self._owning_loop,
        )

    async def amerge_entities(
        self,
        source_entities: list[str],
        target_entity: str,
        merge_strategy: dict[str, str] = None,
        target_entity_data: dict[str, Any] = None,
    ) -> dict[str, Any]:
        """Asynchronously merge multiple entities into one entity.

        Merges multiple source entities into a target entity, handling all relationships,
        and updating both the knowledge graph and vector database.

        Redirected relations that collapse onto the same endpoint use
        ``max(input weights, distinct merged evidence sources)`` so neither an
        explicit boost nor the evidence-count floor regresses.

        Args:
            source_entities: List of source entity names to merge
            target_entity: Name of the target entity after merging
            merge_strategy: Merge strategy configuration, e.g. {"description": "concatenate", "entity_type": "keep_first"}
                Supported strategies:
                - "concatenate": Concatenate all values (for text fields)
                - "keep_first": Keep the first non-empty value
                - "keep_last": Keep the last non-empty value
                - "join_unique": Join all unique values (for fields separated by delimiter)
            target_entity_data: Dictionary of specific values to set for the target entity,
                overriding any merged values, e.g. {"description": "custom description", "entity_type": "PERSON"}

        Returns:
            Dictionary containing the merged entity information
        """
        await self._raise_if_recovery_required()

        from lightrag.utils_graph import amerge_entities

        async with self._admin_write_gate(
            "amerge_entities", rewrites_neighbour_edges=True
        ):
            return await amerge_entities(
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.relationships_vdb,
                source_entities,
                target_entity,
                merge_strategy,
                target_entity_data,
                self.entity_chunks,
                self.relation_chunks,
            )

    def merge_entities(
        self,
        source_entities: list[str],
        target_entity: str,
        merge_strategy: dict[str, str] = None,
        target_entity_data: dict[str, Any] = None,
    ) -> dict[str, Any]:
        return _run_sync(
            lambda: self.amerge_entities(
                source_entities, target_entity, merge_strategy, target_entity_data
            ),
            sync_name="merge_entities",
            async_name="amerge_entities",
            owning_loop=self._owning_loop,
        )

    async def aexport_data(
        self,
        output_path: str,
        file_format: Literal["csv", "excel", "md", "txt"] = "csv",
        include_vector_data: bool = False,
    ) -> None:
        """
        Asynchronously exports all entities, relations, and relationships to various formats.
        Args:
            output_path: The path to the output file (including extension).
            file_format: Output format - "csv", "excel", "md", "txt".
                - csv: Comma-separated values file
                - excel: Microsoft Excel file with multiple sheets
                - md: Markdown tables
                - txt: Plain text formatted output
            include_vector_data: Whether to include data from the vector database.

        Raises:
            ValueError: If the format is unsupported or a cell exceeds Excel's
                32,767 UTF-16 code unit limit. Both checks precede opening the file.
        """
        from lightrag.utils import aexport_data as utils_aexport_data

        await utils_aexport_data(
            self.chunk_entity_relation_graph,
            self.entities_vdb,
            self.relationships_vdb,
            output_path,
            file_format,
            include_vector_data,
        )

    def export_data(
        self,
        output_path: str,
        file_format: Literal["csv", "excel", "md", "txt"] = "csv",
        include_vector_data: bool = False,
    ) -> None:
        """
        Synchronously exports all entities, relations, and relationships to various formats.
        Args:
            output_path: The path to the output file (including extension).
            file_format: Output format - "csv", "excel", "md", "txt".
                - csv: Comma-separated values file
                - excel: Microsoft Excel file with multiple sheets
                - md: Markdown tables
                - txt: Plain text formatted output
            include_vector_data: Whether to include data from the vector database.

        Raises:
            ValueError: If the format is unsupported or a cell exceeds Excel's
                32,767 UTF-16 code unit limit. Both checks precede opening the file.
        """
        _run_sync(
            lambda: self.aexport_data(output_path, file_format, include_vector_data),
            sync_name="export_data",
            async_name="aexport_data",
            owning_loop=self._owning_loop,
        )


# `addon_params` is declared as an InitVar on the dataclass so it can still be
# passed through LightRAG(addon_params=...). InitVars are not stored as
# instance attributes, which frees the name to be installed here as a property
# that routes reads/writes through the observable `_addon_params` store.
# Declaring it as both a dataclass field and a property is not supported by
# @dataclass, so the property is attached after class creation.
LightRAG.addon_params = property(  # type: ignore[attr-defined]
    LightRAG._get_addon_params,
    LightRAG._set_runtime_addon_params,
)
