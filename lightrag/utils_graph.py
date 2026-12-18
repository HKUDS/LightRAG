from __future__ import annotations

import time
import asyncio
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterable, cast

from .base import DeletionResult
from .exceptions import CommitBookkeepingError
from .kg.shared_storage import get_storage_keyed_lock
from .constants import GRAPH_FIELD_SEP, RELATION_NO_EVIDENCE_SOURCE_IDS
from .operate import _truncate_vdb_content
from .utils import (
    VectorStorageConsistencyError,
    _consume_future_exception,
    _wait_deferring_cancellation,
    compute_mdhash_id,
    graph_attribute_value_rejection,
    log_without_raising,
    logger,
    make_relation_vdb_ids,
    normalize_entity_name,
    safe_vdb_operation_with_exception,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    DocStatusStorage,
    StorageNameSpace,
)

if TYPE_CHECKING:
    from .types import DocumentGraph

# Field specs for the manual entity/relation mutation APIs. The value is the
# expected shape: "text" for a string attribute, "number" for a numeric one.
#
# These are an allowlist, not documentation. `updated_data` used to be merged
# into the stored object wholesale (`{**node_data, **updated_data}`), so any key
# a caller invented was written with whatever value it carried -- including
# values no graph backend can store. See `_sanitize_graph_fields`.
_TEXT_FIELD = "text"
_NUMBER_FIELD = "number"

# `entity_name` is the rename target, which `aedit_entity` resolves and writes
# back into `updated_data` before the merge; it is a legal edit field but not a
# legal *create* field (create takes the name as its own argument).
_EDITABLE_ENTITY_FIELDS: dict[str, str] = {
    "entity_name": _TEXT_FIELD,
    "entity_type": _TEXT_FIELD,
    "description": _TEXT_FIELD,
    "source_id": _TEXT_FIELD,
    "file_path": _TEXT_FIELD,
}
_ENTITY_DATA_FIELDS: dict[str, str] = {
    key: kind for key, kind in _EDITABLE_ENTITY_FIELDS.items() if key != "entity_name"
}
_RELATION_DATA_FIELDS: dict[str, str] = {
    "description": _TEXT_FIELD,
    "keywords": _TEXT_FIELD,
    "source_id": _TEXT_FIELD,
    "file_path": _TEXT_FIELD,
    "weight": _NUMBER_FIELD,
}


def _sanitize_graph_fields(
    data: dict[str, Any],
    *,
    allowed_fields: dict[str, str],
    object_type: str,
    reject_unknown: bool,
) -> dict[str, Any]:
    """Return *data* reduced to well-typed, storable graph attributes.

    Two call shapes, because the two families of caller differ in what they do
    with a key they do not recognise:

    * ``reject_unknown=True`` (the edit/merge paths) -- these merge the caller's
      mapping into the stored object, so an unrecognised key *is written*. It
      has to be refused, and refused loudly: silently dropping it on an edit
      endpoint would report success for a change that never happened.
    * ``reject_unknown=False`` (the create paths) -- these already copy a fixed
      set of named fields out of the mapping, so an unrecognised key is
      structurally incapable of reaching storage. Only the values of the
      recognised keys need checking, and refusing extra keys here would break
      payloads that work today for no security gain.

    Per-field types matter as much as the allowlist. A value can be a perfectly
    storable scalar and still be wrong: ``{"source_id": 123}`` serializes fine
    (GraphML long, JSON number), reaches disk, survives a restart, and then
    breaks every later reader that splits ``source_id`` on ``GRAPH_FIELD_SEP``
    -- a durable failure, unlike the transient one a non-scalar causes.

    Args:
        data: Caller-supplied attribute mapping.
        allowed_fields: Field name to expected shape (``_TEXT_FIELD`` /
            ``_NUMBER_FIELD``).
        object_type: ``"entity"`` or ``"relation"``, for error messages.
        reject_unknown: Whether an unrecognised key is an error (see above).

    Returns:
        A new mapping holding only recognised fields, with numeric fields
        coerced to ``float``.

    Raises:
        ValueError: On an unknown field (when ``reject_unknown``), a field whose
            value has the wrong shape, or a value no graph backend can store.
    """
    sanitized: dict[str, Any] = {}
    for key, value in data.items():
        kind = allowed_fields.get(key)
        if kind is None:
            if reject_unknown:
                raise ValueError(
                    f"Unknown {object_type} field '{key}'. Allowed fields: "
                    f"{', '.join(sorted(allowed_fields))}"
                )
            continue

        rejection = graph_attribute_value_rejection(value)
        if rejection is not None:
            raise ValueError(f"{object_type.capitalize()} field '{key}' {rejection}")

        if kind == _NUMBER_FIELD:
            # bool is an int subclass, and `float(True)` would quietly become
            # 1.0 -- a boolean weight is a caller mistake, not a number.
            if isinstance(value, bool):
                raise ValueError(
                    f"{object_type.capitalize()} field '{key}' must be a number, "
                    "got bool"
                )
            try:
                # A numeric string is accepted because the create paths have
                # always run the value through `float()`; normalizing here means
                # the *stored* attribute is a float on the edit paths too,
                # instead of a string that only the VDB payload converted.
                coerced = float(value)
            except (TypeError, ValueError, OverflowError):
                # OverflowError is what `float()` raises for an int too large to
                # convert. The int64 bound in `graph_attribute_value_rejection`
                # already refuses those above, so this is belt-and-braces for a
                # future caller passing some other type whose `__float__`
                # overflows -- without it the endpoint returns 500 for what is a
                # validation failure.
                raise ValueError(
                    f"{object_type.capitalize()} field '{key}' must be a number, "
                    f"got {value!r}"
                ) from None
            # Re-check the *coerced* value. The check above ran on what the
            # caller sent, and for a numeric string that is a perfectly storable
            # `str` -- it is this conversion that can produce the non-scalar the
            # contract forbids ("nan" -> NaN, "1e999" -> inf). Skipping it would
            # accept the request and then fail in storage: PGTableGraphStorage's
            # jsonb column rejects the bare `NaN` json.dumps emits, so a 400
            # would arrive as a 500, while permissive backends keep the value.
            rejection = graph_attribute_value_rejection(coerced)
            if rejection is not None:
                raise ValueError(
                    f"{object_type.capitalize()} field '{key}' {rejection}"
                )
            sanitized[key] = coerced
        elif not isinstance(value, str):
            raise ValueError(
                f"{object_type.capitalize()} field '{key}' must be a string, got "
                f"{type(value).__name__}"
            )
        else:
            sanitized[key] = value

    return sanitized


def relation_evidence_source_ids(source_id: str) -> list[str]:
    """Return ordered distinct source IDs that count as relation evidence.

    Empty values and historical no-source placeholders are intentionally
    excluded. New manual relations store an omitted source as an empty string;
    the placeholders remain here only so legacy rows keep the same meaning.
    """
    if not isinstance(source_id, str):
        raise ValueError(
            "Relation field 'source_id' must be a string, got "
            f"{type(source_id).__name__}"
        )

    return list(
        dict.fromkeys(
            source
            for source in source_id.split(GRAPH_FIELD_SEP)
            if source and source not in RELATION_NO_EVIDENCE_SOURCE_IDS
        )
    )


def relation_evidence_count(source_id: str) -> int:
    """Return the number of distinct real evidence sources on a relation."""
    return len(relation_evidence_source_ids(source_id))


def validate_relation_weight(
    weight: Any,
    source_id: str,
    *,
    context: str = "Relation",
) -> float:
    """Normalize a relation weight and enforce its evidence-count floor.

    A relation weight is its evidence count plus an optional manual boost. A
    caller may choose a fractional weight only when the relation has no real
    source IDs; negative weights are therefore always invalid.
    """
    normalized = _sanitize_graph_fields(
        {"weight": weight, "source_id": source_id},
        allowed_fields=_RELATION_DATA_FIELDS,
        object_type="relation",
        reject_unknown=True,
    )
    normalized_weight = normalized["weight"]
    evidence_count = relation_evidence_count(normalized["source_id"])
    if normalized_weight < evidence_count:
        raise ValueError(
            f"{context} weight {normalized_weight} cannot be less than its "
            f"distinct-source evidence count {evidence_count}"
        )
    return normalized_weight


def apply_relation_weight_floor(weight: Any, source_id: str) -> float:
    """Normalize a stored weight and repair it to the evidence-count floor."""
    normalized = _sanitize_graph_fields(
        {"weight": weight, "source_id": source_id},
        allowed_fields=_RELATION_DATA_FIELDS,
        object_type="relation",
        reject_unknown=True,
    )
    return max(
        normalized["weight"],
        float(relation_evidence_count(normalized["source_id"])),
    )


def _require_non_empty_description(
    description: Any, *, operation: str, object_type: str
) -> None:
    if description is None or not str(description).strip():
        raise ValueError(
            f"{object_type.capitalize()} description cannot be empty for {operation} operation"
        )


def _reject_self_loop_relation(
    source_entity: Any, target_entity: Any, *, operation: str
) -> None:
    """Refuse a relation whose two endpoints are the same entity.

    One of the ingresses enforcing a STORE-level invariant: a graph must not
    contain a self-loop (see ``BaseGraphStorage.node_degree``, which is why
    degree is not defined on one). A self-loop carries no connectivity for
    graph retrieval — it only widens the surface where the rest of the code has
    to reason about ``src == tgt``.

    The other ingresses: ``operate.py`` drops ``source == target`` in both
    record parsers and again in ``_merge_edges_then_upsert``,
    ``amerge_entities`` skips any endpoint pair that would collapse into one,
    ``ainsert_custom_kg`` refuses one after name normalization, and
    ``tools/migrate_graph_storage.py`` refuses a source graph that holds one.
    Manual creation is the ingress THIS function covers.

    Rejected at the same layer as an empty description: before the keyed lock,
    so a refusal writes nothing.
    """
    if source_entity == target_entity:
        raise ValueError(
            f"Cannot {operation} a self-loop relation on '{source_entity}': "
            "source and target must be different entities"
        )


class _InvalidEntityNameError(ValueError):
    """A caller-supplied entity name that cannot address any node.

    A ``ValueError``, so every route that maps ``ValueError`` to 400 keeps
    doing so; the subclass lets the deletion helpers, which report failures
    through ``DeletionResult`` instead of raising, tell this caller error
    (400) apart from a storage failure (500).
    """


def _normalize_manual_entity_name(entity_name: Any) -> str:
    """Apply the extraction naming contract to a manual entity identifier."""
    if not isinstance(entity_name, str):
        raise _InvalidEntityNameError("Entity name must be a string")
    return normalize_entity_name(entity_name)


def _rejected_deletion(doc_id: Any, error: Exception) -> DeletionResult:
    """The ``DeletionResult`` for a deletion refused on its arguments."""
    message = f"Invalid deletion request: {error}"
    logger.warning(message)
    return DeletionResult(
        status="fail", doc_id=str(doc_id), message=message, status_code=400
    )


def _manual_entity_lock_keys(*spellings: tuple[str, str]) -> list[str]:
    """Keyed-lock keys covering every candidate a manual entity name can resolve to.

    Each argument is a ``(requested, normalized)`` pair. Both spellings are
    locked because :func:`_resolve_manual_entity_name` may pick either, and
    the doc-ingest pipeline locks the canonical names in the same
    ``GraphDB`` namespace. An empty normalized name is never a node, so it is
    not locked.
    """
    keys = set()
    for requested, normalized in spellings:
        keys.add(requested)
        if normalized:
            keys.add(normalized)
    return sorted(keys)


async def _resolve_manual_entity_name(
    chunk_entity_relation_graph,
    requested_name: str,
    normalized_name: str,
    *,
    role: str = "Entity",
) -> str:
    """Resolve a caller's entity spelling to the node identifier it addresses.

    The rule every manual graph entry point shares: an exact key that differs
    from its normalized form wins when such a node exists, so a node stored
    before manual names were normalized stays reachable; otherwise the
    extraction-normalized identifier that ``acreate_entity`` stores.

    Call it under a keyed lock taken with :func:`_manual_entity_lock_keys` for
    the same pair, so the chosen node cannot be renamed away before the caller
    mutates it. Raises ``ValueError`` (``"<role> name cannot be empty after
    normalization"``) when the name normalizes to nothing and no node holds the
    exact spelling.
    """
    if requested_name != normalized_name and await chunk_entity_relation_graph.has_node(
        requested_name
    ):
        return requested_name
    if normalized_name:
        return normalized_name
    raise _InvalidEntityNameError(f"{role} name cannot be empty after normalization")


async def _require_stored_entity_name(
    chunk_entity_relation_graph,
    requested_name: str,
    normalized_name: str,
    *,
    role: str,
    operation: str,
) -> None:
    """Refuse a node-removing operation unless ``requested_name`` is stored.

    Merging an entity away, renaming it and deleting it remove the node they
    address, and their documented recovery is to retry the same request. A
    resolved name would make that retry unsafe: once the first attempt removed
    the exact node, the same spelling resolves to its normalized form, which
    can be a DIFFERENT live entity. Use this for the removed side of such an
    operation instead of :func:`_resolve_manual_entity_name`.

    Raises ``ValueError``; when the normalized spelling is a node, the message
    names it so the caller can retry by the stored name.
    """
    if await chunk_entity_relation_graph.has_node(requested_name):
        return
    if (
        normalized_name
        and normalized_name != requested_name
        and await chunk_entity_relation_graph.has_node(normalized_name)
    ):
        raise ValueError(
            f"{role} '{requested_name}' does not exist; it is stored as "
            f"'{normalized_name}'. {operation} it by that name."
        )
    raise ValueError(f"{role} '{requested_name}' does not exist")


async def resolve_entity_name_for_lookup(
    chunk_entity_relation_graph, entity_name: str
) -> str:
    """Resolve an entity name for a read, the way the manual write paths do.

    Lets a lookup find the node a caller created through ``acreate_entity``
    with the spelling that call accepted. Takes no lock, so the answer can be
    stale by the time the caller acts on it; write paths must use
    :func:`_resolve_manual_entity_name` under their keyed lock instead. A
    lookup answers for a name rather than refusing it: a non-string, or a name
    that normalizes to nothing, is returned unchanged and simply finds nothing.
    """
    if not isinstance(entity_name, str):
        return entity_name
    normalized_name = normalize_entity_name(entity_name)
    if not normalized_name:
        return entity_name
    return await _resolve_manual_entity_name(
        chunk_entity_relation_graph, entity_name, normalized_name
    )


def _declined_commit_error(context: str) -> RuntimeError:
    """The single wording for a graph backend that refused to publish a write.

    Raised from both commit sites (``_commit_graph_or_raise`` and the phase-2
    flush of ``_persist_graph_updates``) so a declined commit reads the same way
    whichever path reached it.
    """
    return RuntimeError(
        f"{context}: the graph commit was skipped because another process "
        "updated the graph, so the in-memory mutation was discarded"
    )


def _discard_scoped_vector_writes(
    storage: Any, ids: Iterable[str], context: str
) -> None:
    """Synchronously drop buffered vector writes for the given IDs only.

    Used while a cancellation or error is propagating, so there is no await
    (one could be interrupted) and no exception may mask the original one.
    Never acquires the admin lock.
    """
    id_set = set(ids)
    if not id_set or storage is None:
        return
    discard = getattr(storage, "discard_buffered_writes", None)
    if not callable(discard):
        return
    try:
        dropped = discard(ids=id_set)
    except Exception as e:
        logger.error(
            f"{context}: failed to discard {len(id_set)} scoped buffered "
            f"vector write(s): {e}"
        )
        return
    if dropped:
        logger.warning(
            f"{context}: discarded {dropped} uncommitted vector write(s) "
            "so they cannot be replayed by a later flush."
        )


async def _discard_buffered_tracking(tracking_storages, *, only_retained: bool) -> list:
    """Drop uncommitted chunk-tracking writes; return the storages dropped from.

    Only a storage declaring ``buffers_writes_per_process`` is touched. With
    ``only_retained`` a storage is dropped from only when it still has buffered
    operations; without it, unconditionally (after a raise, when what the
    buffer holds is unknown). See ``_require_tracking_drained`` for why such a
    write must not survive the operation that issued it.
    """
    dropped = []
    for storage_inst in tracking_storages:
        if storage_inst is None or not getattr(
            type(storage_inst), "buffers_writes_per_process", False
        ):
            continue
        if only_retained and not await storage_inst.has_pending_index_ops(
            include_deletes=True
        ):
            continue
        await storage_inst.drop_pending_index_ops()
        dropped.append(storage_inst)
    return dropped


async def _require_tracking_drained(tracking_storages, context: str) -> None:
    """Fail when a tracking flush returned normally but left rows buffered.

    A per-item backend (``OpenSearchKVStorage``) keeps a retryable bulk
    failure (408/429/5xx) in its per-process buffer and returns from
    ``index_done_callback`` without raising. For most namespaces the next
    flush heals that. A chunk-tracking row does not heal: it is a whole row
    produced by read-modify-write, so a row retained here would be written
    later OVER whatever another worker committed in between, erasing that
    writer's attribution while both operations reported success.

    So the retained operations are discarded and the caller is failed. Before
    a graph mutation that leaves nothing published; after one it leaves a row
    that is too broad or stale, the direction every staging in this module
    already accepts. Discarding is safe because only a storage declaring
    ``buffers_writes_per_process`` is asked, and that declaration puts every
    admin writer under ``LightRAG._admin_write_gate``: no pipeline batch and no
    other admin write has operations in this buffer.

    A flush that RAISES keeps its buffer too (a transport error pops nothing),
    so ``_persist_graph_updates`` discards on that exit as well, before
    re-raising: the failed operation's rows must not be flushed by a later
    commit of this process.
    """
    retained = await _discard_buffered_tracking(tracking_storages, only_retained=True)
    if not retained:
        return
    names = ", ".join(
        str(getattr(storage_inst, "namespace", storage_inst))
        for storage_inst in retained
    )
    raise RuntimeError(
        f"{context}: chunk tracking ({names}) was not made durable -- the "
        "storage kept a transiently failed write buffered instead of "
        "committing it. The buffered tracking writes were discarded so they "
        "cannot overwrite a later commit; retry the operation."
    )


async def _persist_graph_updates(
    entities_vdb=None,
    relationships_vdb=None,
    chunk_entity_relation_graph=None,
    entity_chunks_storage=None,
    relation_chunks_storage=None,
    context: str = "Graph update",
) -> None:
    """Unified callback to persist updates after graph operations.

    Ensures all relevant storage instances are properly persisted after
    operations like delete, edit, create, or merge.

    A ``CommitBookkeepingError`` from any of them is logged, not propagated: it
    says that store's write is durable and only its publication failed, so
    raising it would fold a flush that DID land into the caller's failure
    handling — reporting a completed deletion as ``fail``/500, and stranding the
    tracking rows the retry would then believe it still owed. Every other
    exception still propagates: those mean the flush did not happen.

    A tracking flush that returns normally but leaves rows buffered is a
    failure too: see ``_require_tracking_drained``.

    Commit order -- the tracking rows are committed BEFORE the
    graph, in two phases:

        1. ``entity_chunks_storage`` / ``relation_chunks_storage``
        2. ``chunk_entity_relation_graph`` and the vector stores

    The invariant behind the split is one-directional: **a graph object must
    never be durable while the tracking row that carries its attribution is
    not.** With the row absent, the union in ``_purge_kg_contributions``
    degrades to the KEEP-truncated graph ``source_id``, from which a later
    document purge can conclude "no remaining sources" and delete an entity
    other documents still reference -- the one over-deletion direction this
    module exists to prevent. Flushing every store in one ``asyncio.gather``
    left that outcome to whichever write the interpreter finished first, so a
    hard process exit inside a *single, uncontended* ``acreate_entity`` could
    put it on disk; no concurrency and no co-tenant flush were required.

    The residue the order accepts instead is the mirror one -- a tracking row
    whose object never became durable. It is the same state ``adelete_by_entity``
    already stages for and documents: harmless to queries, unable to be
    inherited by a new object (the explicit creation paths reset evidence on
    creation), and repairable with the offline chunk-tracking rebuild.

    **What this ordering does and does not buy.** It orders the *flushes issued
    by this call*, nothing more. It does not order the mutations themselves: by
    the time a caller reaches this helper, ``upsert_node`` / ``upsert_edge`` has
    already run, which on an immediate-write backend (Neo4j, PostgreSQL) is
    already durable, and on a deferred backend has already mutated the
    process-wide in-memory graph, where the *next* flush by any co-tenant
    publishes it. Phase 1 failing therefore only guarantees that *this call*
    does not publish the object -- it cannot unwrite what the caller already
    wrote. Keeping the forbidden state unreachable is consequently the caller's
    job, and the creation paths do it by writing and flushing the tracking row
    BEFORE the graph mutation; this helper's two phases are the second line of
    defence for the flush that follows.

    Contract for callers, because the order is only correct in one direction:
    this helper is for callers that ADD to a tracking row. A caller that REMOVES
    from one must commit the graph itself first -- ``_commit_graph_or_raise`` --
    and only then call this helper with the tracking storages alone, so the
    removal lands in the same benign direction. A caller whose update does both
    (``aedit_relation``) has to stage it as grow-then-shrink: the superset row
    first, then the graph, then the final row. Every deletion path in this
    module already commits the graph itself, which is why none of them passes
    ``chunk_entity_relation_graph`` and a tracking storage together.

    A graph backend that DECLINES its commit -- ``NetworkXStorage`` reloading
    from disk and discarding the in-memory mutation because a peer committed
    first -- is raised as a ``RuntimeError``, exactly as in
    ``_commit_graph_or_raise``. Returning normally there would report a mutation
    that was thrown away as a success, and would leave the tracking row phase 1
    just made durable describing an object that never reached disk.

    Args:
        entities_vdb: Entity vector database storage (optional)
        relationships_vdb: Relationship vector database storage (optional)
        chunk_entity_relation_graph: Graph storage instance (optional)
        entity_chunks_storage: Entity-chunk tracking storage (optional)
        relation_chunks_storage: Relation-chunk tracking storage (optional)
        context: Operation prefix used in the declined-commit error message
    """

    async def _flush(storage_inst, *, require_commit: bool = False) -> None:
        try:
            committed = await cast(StorageNameSpace, storage_inst).index_done_callback()
        except CommitBookkeepingError as e:
            log_without_raising(
                logger.error,
                f"Persisting {getattr(storage_inst, 'namespace', storage_inst)} "
                f"landed, but publishing it failed: {e.__cause__}. The data is "
                "durable; cross-process visibility is deferred to the next "
                "commit.",
            )
            return
        # Only an explicit False means "did not commit"; the base signature is
        # ``-> None``, so backends that return nothing are unaffected.
        if require_commit and committed is False:
            raise _declined_commit_error(context)

    # Phase 1: attribution carriers.
    tracking_storages = [
        storage_inst
        for storage_inst in (entity_chunks_storage, relation_chunks_storage)
        if storage_inst is not None
    ]
    # Phase 2: the objects those rows describe, plus their vector records. Only
    # the graph is checked for a declined commit -- the vector stores have no
    # such fence, and their staleness is the rebuildable window accepted
    # elsewhere in this module.
    object_storages = [
        (storage_inst, storage_inst is chunk_entity_relation_graph)
        for storage_inst in (
            entities_vdb,
            relationships_vdb,
            chunk_entity_relation_graph,
        )
        if storage_inst is not None
    ]

    # Within a phase the order is unconstrained, so they still flush in
    # parallel; only the boundary between the two phases is ordered.
    # ``return_exceptions=True`` keeps a raising flush from stranding its
    # siblings as never-awaited tasks. A declined graph commit is re-raised
    # ahead of any sibling failure: it is the one answer that says the caller's
    # mutation was thrown away, and a stale vector store must not mask it.
    phases = [
        [(storage_inst, False) for storage_inst in tracking_storages],
        object_storages,
    ]
    for phase in phases:
        if not phase:
            continue
        results = await asyncio.gather(
            *[
                _flush(storage_inst, require_commit=require_commit)
                for storage_inst, require_commit in phase
            ],
            return_exceptions=True,
        )
        errors = [
            (require_commit, result)
            for (_, require_commit), result in zip(phase, results)
            if isinstance(result, BaseException)
        ]
        if errors:
            if phase is phases[0]:
                await _discard_buffered_tracking(tracking_storages, only_retained=False)
            errors.sort(key=lambda item: not item[0])
            raise errors[0][1]
        if phase is phases[0]:
            await _require_tracking_drained(tracking_storages, context)


async def _finish_deferring_cancellation(coro, description: str) -> None:
    """Run ``coro`` to completion even if this task is cancelled meanwhile.

    Cancellation can arrive *after* the graph commit has already landed:
    ``commit_in_storage_io`` deliberately finishes the GraphML write and its
    commit hook before re-raising ``CancelledError``, and ``CancelledError`` is a
    ``BaseException``, so the deletion helpers' ``except Exception`` does not see
    it either. Returning there would leave the object durably gone with its
    tracking rows intact — and for an entity the incident relation rows are then
    unreachable by the ``not_found`` sweep, so a recreated relation would read
    them back as authoritative provenance: exactly the defect this module exists
    to prevent, and with no audit line, since the code that logs the stranded
    keys never runs.

    Loop-and-shield rather than a bare ``asyncio.shield``: a second cancel would
    let the caller escape while the cleanup is still running. Same idiom, and
    same reason, as ``_bounded_submit_impl``'s own deferred commit hook.
    """
    future = asyncio.ensure_future(coro)
    future.add_done_callback(_consume_future_exception)
    pending_cancel = await _wait_deferring_cancellation(future, None)
    error = None if future.cancelled() else future.exception()
    if pending_cancel is not None:
        if error is not None:
            # The caller is about to get CancelledError, so this is the only
            # place this failure can still be seen.
            logger.error(
                f"{description} failed while its caller was cancelled: {error}"
            )
        raise pending_cancel
    if error is not None:
        raise error


async def _commit_graph_or_raise(chunk_entity_relation_graph, context: str) -> None:
    """Commit the graph, and refuse to continue unless it actually persisted.

    ``NetworkXStorage.index_done_callback`` does not raise when it declines to
    write: if another process committed since this one last read the graph, it
    reloads from disk, DISCARDS the in-memory mutation and returns ``False``.
    Treating a normal return as proof of a commit would let a deletion whose node
    is still live go on to drop that node's tracking rows and report success —
    precisely the state the staging in :func:`adelete_by_entity` exists to
    prevent, reached with no crash and no error surfaced anywhere.

    Only an explicit ``False`` counts as "did not commit". The base signature is
    ``-> None``, so backends that simply return nothing are unaffected.

    ``CommitBookkeepingError`` is the opposite answer and is caught here: it
    means the write DID land and only its publication failed. Letting it out
    would reach the caller's generic ``except Exception`` and be reported as a
    deletion that did not happen, so the tracking rows of an object that is
    durably gone would be left behind — and for an entity the incident relation
    rows are then unreachable, since the edges that named them are gone with the
    node. ``NetworkXStorage`` already absorbs its own publication failure, so no
    shipped backend raises this today; this is the standing answer for any graph
    backend that hands the decision to its caller instead, because the default
    (treat it as a declined commit) is the one that loses data.
    """
    try:
        committed = await chunk_entity_relation_graph.index_done_callback()
    except CommitBookkeepingError as e:
        log_without_raising(
            logger.error,
            f"{context}: the graph write is durable, but publishing it failed: "
            f"{e.__cause__}. Continuing with the tracking cleanup this removal "
            "owes; cross-process visibility is deferred to the next commit.",
        )
        return
    if committed is False:
        raise _declined_commit_error(context)


async def _sweep_orphan_tracking_row(
    tracking_storage, storage_key: str, description: str
) -> bool:
    """Drop a chunk-tracking row whose graph object no longer exists.

    Returns True when a row was found and deleted. The caller must flush
    regardless of that answer — see the call sites: an in-memory row is not the
    same question as pending durable state. Presence is tested with a plain
    ``is not None`` rather than :func:`has_chunk_tracking_row`: a legacy or
    partial row (``{}``, ``{"count": 0}``) is still stored attribution for an
    object that is gone, and sweeping it is exactly as correct as sweeping a
    well-formed one. A backend error is NOT swallowed: it reaches the caller's
    generic handler, so a missing object whose tracking backend is down reports
    ``fail``/500 rather than ``not_found``/404. That is deliberate — a 404 over a
    row this call failed to sweep would be a silent failure, while a 500 tells
    the caller to retry, which is what makes the ordering converge.
    """
    if tracking_storage is None:
        return False
    if await tracking_storage.get_by_id(storage_key) is None:
        return False
    await tracking_storage.delete([storage_key])
    logger.info(f"Delete: swept orphan chunk tracking row for {description}")
    return True


async def adelete_by_entity(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    entity_name: str,
    entity_chunks_storage=None,
    relation_chunks_storage=None,
) -> DeletionResult:
    """Asynchronously delete an entity and all its relationships.

    Also cleans up entity_chunks_storage and relation_chunks_storage to remove chunk tracking.

    ``entity_name`` must be the STORED name: unlike every other manual entry
    point it is not resolved to a normalized spelling, so a retry of the same
    request always targets the same node. Resolution would let a retry after a
    partial failure (the documented recovery) fall through to a DIFFERENT live
    node once the first attempt removed the exact one, and delete it; see
    ``docs/ProgramingWithCore.md``. When the exact name is absent but its
    normalized spelling is a node, the ``not_found`` message names that stored
    spelling. A non-string name answers ``fail`` with ``status_code=400``
    rather than raising.

    Tracking rows are removed only AFTER the graph node is gone, matching the
    ordering of the document purge path. The reverse order is forbidden by the
    purge recovery contract: a tracking row is the authoritative attribution
    carrier, so dropping it while the object survives (a transient vector or
    graph failure below) leaves a live entity whose provenance has silently
    degraded to the truncated graph ``source_id`` — from which a later purge can
    conclude "no remaining sources" and delete an entity other documents still
    reference. The residual window of the ordering used here is the inverse and
    strictly milder: an orphan tracking row whose object is already gone, which
    the ``not_found`` sweep below converges on retry.

    The ordering is enforced at the DURABLE level, not just the call level, and
    holds for any mix of backends. Storage families differ in when a mutation
    becomes durable — a deferred graph (NetworkX/JSON) commits only in
    ``index_done_callback``, an immediate-write tracking store (Redis/PG) commits
    inside ``delete()`` — so neither ordering the calls nor ordering the flushes
    is sufficient alone. The work is therefore staged: (1) commit the graph
    object's removal by itself and verify it actually happened — a graph backend
    may decline to write and report that by return value rather than by raising
    (see :func:`_commit_graph_or_raise`), (2) only then delete and commit the tracking
    rows, (3) flush the vector storages last, so a vector failure cannot abort a
    deletion whose node is already durably gone and strand rows the sweep cannot
    reach. A stale vector record is the recoverable, rebuildable residue this
    codebase already accepts elsewhere.

    A commit whose WRITE landed and whose PUBLICATION failed is not a failed
    commit, and this function does not treat it as one: the file backends absorb
    it themselves, and :func:`_commit_graph_or_raise` /
    :func:`_persist_graph_updates` absorb a ``CommitBookkeepingError`` from any
    backend that hands it up instead. The cleanup is attempted either way. If it
    then fails for a real reason, the handling is unchanged — the orphaned
    relation keys are named in the log and the call answers ``fail``/500. If it
    succeeds, the deletion answers ``success``; what the publication failure cost
    is cross-process visibility, deferred to the next commit and logged there,
    not the removal itself.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        entity_name: Name of the entity to delete
        entity_chunks_storage: Optional KV storage for tracking chunks that reference this entity
        relation_chunks_storage: Optional KV storage for tracking chunks that reference relations

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    requested_entity_name = entity_name
    try:
        normalized_entity_name = _normalize_manual_entity_name(requested_entity_name)
    except _InvalidEntityNameError as e:
        return _rejected_deletion(requested_entity_name, e)

    # Use keyed lock for entity to ensure atomic graph and vector db operations.
    # The doc-ingest pipeline locks edges under sorted([src, tgt]) in this same
    # namespace, so locking the entity's names already mutually excludes any
    # concurrent edge write that locks both endpoints — get_storage_keyed_lock
    # acquires one mutex per key, and identical key strings share the same
    # mutex. A neighbour's rename or merge rewrites this entity's edges under
    # its own keys only; the admin lock in ``LightRAG._admin_write_gate``
    # orders those.
    workspace = entities_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
    async with get_storage_keyed_lock(
        _manual_entity_lock_keys((requested_entity_name, normalized_entity_name)),
        namespace=namespace,
        enable_logging=False,
    ):
        try:
            # Check if the entity exists
            if not await chunk_entity_relation_graph.has_node(entity_name):
                not_found_message = f"Entity '{entity_name}' not found."
                if (
                    normalized_entity_name
                    and normalized_entity_name != entity_name
                    and await chunk_entity_relation_graph.has_node(
                        normalized_entity_name
                    )
                ):
                    # A hint, never a redirect: see the docstring.
                    not_found_message = (
                        f"Entity '{entity_name}' not found; it is stored as "
                        f"'{normalized_entity_name}'. Delete it by that name."
                    )
                logger.warning(not_found_message)
                # An absent node with a surviving tracking row is by definition
                # an orphan: a previous deletion removed the node but failed
                # before its tracking row, or an older release never cleaned up
                # at all. Sweeping it here is what makes the staging documented
                # in the docstring converge on retry. Only this entity's own row
                # can be reached — the node is gone, so its incident edges are
                # unknowable.
                await _sweep_orphan_tracking_row(
                    entity_chunks_storage, entity_name, f"entity `{entity_name}`"
                )
                # Flush whether or not a row was visible. A deferred backend
                # whose commit failed during an earlier attempt still holds that
                # delete in memory while the stale row sits on disk, so keying
                # the flush off in-memory presence would make the failure
                # permanent: the retry would see nothing and skip the commit
                # that is exactly what is owed. Both stores are flushed because
                # the failed attempt may have been an entity deletion that got
                # as far as its incident relation rows. These callbacks are
                # dirty-gated, so with nothing pending this costs nothing.
                await _persist_graph_updates(
                    entity_chunks_storage=entity_chunks_storage,
                    relation_chunks_storage=relation_chunks_storage,
                )
                return DeletionResult(
                    status="not_found",
                    doc_id=entity_name,
                    message=not_found_message,
                    status_code=404,
                )
            # Retrieve related relationships before deleting the node
            edges = await chunk_entity_relation_graph.get_node_edges(entity_name)
            related_relations_count = len(edges) if edges else 0

            # Resolve the incident relation keys while the edges are still
            # readable; the rows themselves are deleted after the node below.
            relation_keys_to_delete: list[str] = []
            if relation_chunks_storage is not None and edges:
                from .utils import make_relation_chunk_key

                for src, tgt in edges:
                    # Normalize entity order for consistent key generation
                    normalized_src, normalized_tgt = sorted([src, tgt])
                    relation_keys_to_delete.append(
                        make_relation_chunk_key(normalized_src, normalized_tgt)
                    )

            # PHASE 2 — the node is gone for good; drop its tracking rows.
            # Relation rows first: an entity row left behind is reachable by the
            # not_found sweep, while an orphaned relation row is not once the
            # node is deleted, so the unrecoverable step takes the earliest slot
            # and names its keys in the log if it fails.
            async def _commit_graph_and_drop_entity_tracking() -> None:
                await chunk_entity_relation_graph.delete_node(entity_name)

                # PHASE 1 — make the node's removal durable, and nothing else.
                # Only a confirmed graph commit is a safe point to touch the
                # authoritative tracking rows.
                # A `CancelledError` out of this await is NOT caught, and must
                # not be. It carries no information about what landed, and the
                # two cases it covers want opposite handling:
                #
                #   * cancelled before the write was submitted (waiting for a
                #     storage-IO permit, e.g. at loop shutdown) -- nothing is
                #     durable, so deleting the tracking rows would put an
                #     immediate-write store's row in the grave while the node
                #     survives on disk: the one state the purge recovery
                #     contract forbids;
                #   * cancelled while the write was in flight -- durable, so the
                #     cleanup is owed.
                #
                # Reaching the line below is the only reliable evidence that the
                # commit landed, so that is what the cleanup is predicated on.
                # The caller's own cancellation never surfaces here -- it is
                # deferred by the shield in `_finish_deferring_cancellation` and
                # re-raised after this whole region returns -- so the case being
                # given up is a DIRECT cancellation of this task mid-write. Its
                # residue (node gone, relation rows stale) is the documented,
                # recoverable one; the alternative is the forbidden one.
                await _commit_graph_or_raise(
                    chunk_entity_relation_graph, f"Entity Delete: '{entity_name}'"
                )

                if relation_keys_to_delete:
                    try:
                        await relation_chunks_storage.delete(relation_keys_to_delete)
                    except Exception:
                        logger.error(
                            "Entity Delete: failed to remove relation chunk tracking; "
                            f"these rows are now orphaned: {relation_keys_to_delete}"
                        )
                        raise
                    logger.info(
                        f"Entity Delete: removed chunk tracking for {len(relation_keys_to_delete)} relations"
                    )

                if entity_chunks_storage is not None:
                    # Delete entity's entry from entity_chunks_storage
                    await entity_chunks_storage.delete([entity_name])
                    logger.info(
                        f"Entity Delete: removed chunk tracking for `{entity_name}`"
                    )

                await _persist_graph_updates(
                    entity_chunks_storage=entity_chunks_storage,
                    relation_chunks_storage=relation_chunks_storage,
                )

            # The graph mutation, its durable commit and the tracking cleanup
            # are one cancellation-deferring region. commit_in_storage_io can
            # raise a deferred CancelledError from the commit await itself; if
            # only phase 2 were protected, execution would never reach it.
            await _finish_deferring_cancellation(
                _commit_graph_and_drop_entity_tracking(),
                f"Entity Delete: '{entity_name}' graph and tracking cleanup",
            )

            # PHASE 3 — vector stores last. Bundling their flush with the graph
            # would let a vector failure abort a deletion whose node is already
            # durably gone, stranding tracking rows the sweep cannot reach.
            # Their own residue is the window this codebase already accepts
            # elsewhere: graph updated, vector storage stale and rebuildable.
            await entities_vdb.delete_entity(entity_name)
            await relationships_vdb.delete_entity_relation(entity_name)
            await _persist_graph_updates(
                entities_vdb=entities_vdb,
                relationships_vdb=relationships_vdb,
            )

            message = f"Entity Delete: remove '{entity_name}' and its {related_relations_count} relations"
            logger.info(message)
            return DeletionResult(
                status="success",
                doc_id=entity_name,
                message=message,
                status_code=200,
            )
        except Exception as e:
            error_message = f"Error while deleting entity '{entity_name}': {e}"
            logger.error(error_message)
            return DeletionResult(
                status="fail",
                doc_id=entity_name,
                message=error_message,
                status_code=500,
            )


async def adelete_by_relation(
    chunk_entity_relation_graph,
    relationships_vdb,
    source_entity: str,
    target_entity: str,
    relation_chunks_storage=None,
) -> DeletionResult:
    """Asynchronously delete a relation between two entities.

    Also cleans up relation_chunks_storage to remove chunk tracking.

    Both endpoints are resolved with :func:`_resolve_manual_entity_name`. A
    pair that resolves to one node is NOT refused: deleting is how a self-loop
    an older release stored gets removed. A name that cannot address any node
    answers ``fail`` with ``status_code=400`` rather than raising.

    As in :func:`adelete_by_entity`, the tracking row is removed only after the
    edge itself is gone, so a failure can never strand a live relation without
    its authoritative provenance; the inverse residue (an orphan row) is swept
    by the ``not_found`` branch on the next attempt.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        relationships_vdb: Vector database storage for relationships
        source_entity: Name of the source entity
        target_entity: Name of the target entity
        relation_chunks_storage: Optional KV storage for tracking chunks that reference this relation

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    relation_str = f"{source_entity} -> {target_entity}"
    requested_source_entity = source_entity
    requested_target_entity = target_entity
    try:
        normalized_source_entity = _normalize_manual_entity_name(
            requested_source_entity
        )
        normalized_target_entity = _normalize_manual_entity_name(
            requested_target_entity
        )
    except _InvalidEntityNameError as e:
        return _rejected_deletion(relation_str, e)

    # Use keyed lock for relation to ensure atomic graph and vector db operations
    workspace = relationships_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
    async with get_storage_keyed_lock(
        _manual_entity_lock_keys(
            (requested_source_entity, normalized_source_entity),
            (requested_target_entity, normalized_target_entity),
        ),
        namespace=namespace,
        enable_logging=False,
    ):
        try:
            resolved_source = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_source_entity,
                normalized_source_entity,
                role="Source entity",
            )
            resolved_target = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_target_entity,
                normalized_target_entity,
                role="Target entity",
            )
            # Normalize entity order for undirected graph (ensures consistent
            # key generation). Both endpoints may resolve to one node: that is
            # deliberately NOT refused here. A self-loop is invariant-violating
            # data (see `_reject_self_loop_relation`), and this is the call
            # that removes one an older release left behind.
            source_entity, target_entity = sorted([resolved_source, resolved_target])

            # Check if the relation exists
            edge_exists = await chunk_entity_relation_graph.has_edge(
                source_entity, target_entity
            )
            from .utils import make_relation_chunk_key

            # Normalize entity order for consistent key generation
            normalized_src, normalized_tgt = sorted([source_entity, target_entity])
            storage_key = make_relation_chunk_key(normalized_src, normalized_tgt)

            if not edge_exists:
                message = f"Relation from '{source_entity}' to '{target_entity}' does not exist"
                logger.warning(message)
                await _sweep_orphan_tracking_row(
                    relation_chunks_storage,
                    storage_key,
                    f"relation `{normalized_src}`~`{normalized_tgt}`",
                )
                # Unconditional for the same reason as in adelete_by_entity: a
                # retry must be able to commit a delete an earlier attempt left
                # pending in memory.
                await _persist_graph_updates(
                    relation_chunks_storage=relation_chunks_storage
                )
                return DeletionResult(
                    status="not_found",
                    doc_id=relation_str,
                    message=message,
                    status_code=404,
                )

            async def _commit_graph_and_drop_relation_tracking() -> None:
                await chunk_entity_relation_graph.remove_edges(
                    [(source_entity, target_entity)]
                )

                # Same ordered phases as adelete_by_entity — see there for why
                # the graph commit must be confirmed before tracking is touched.
                # Not wrapped in a cancellation catch -- see the entity path
                # for why reaching the next line is the only sound evidence that
                # the commit landed.
                await _commit_graph_or_raise(
                    chunk_entity_relation_graph,
                    f"Relation Delete: `{source_entity}`~`{target_entity}`",
                )

                if relation_chunks_storage is not None:
                    await relation_chunks_storage.delete([storage_key])
                    logger.info(
                        f"Relation Delete: removed chunk tracking for `{source_entity}`~`{target_entity}`"
                    )
                await _persist_graph_updates(
                    relation_chunks_storage=relation_chunks_storage,
                )

            # Protect the graph mutation and commit as well as the owed cleanup;
            # the commit await itself is where deferred cancellation reappears.
            await _finish_deferring_cancellation(
                _commit_graph_and_drop_relation_tracking(),
                f"Relation Delete: `{source_entity}`~`{target_entity}` graph and tracking cleanup",
            )

            # PHASE 3 — vector store last, after the graph removal is durable.
            rel_ids_to_delete = [
                compute_mdhash_id(source_entity + target_entity, prefix="rel-"),
                compute_mdhash_id(target_entity + source_entity, prefix="rel-"),
            ]
            await relationships_vdb.delete(rel_ids_to_delete)
            await _persist_graph_updates(relationships_vdb=relationships_vdb)

            message = f"Relation Delete: `{source_entity}`~`{target_entity}` deleted successfully"
            logger.info(message)
            return DeletionResult(
                status="success",
                doc_id=relation_str,
                message=message,
                status_code=200,
            )
        except _InvalidEntityNameError as e:
            return _rejected_deletion(relation_str, e)
        except Exception as e:
            error_message = f"Error while deleting relation from '{source_entity}' to '{target_entity}': {e}"
            logger.error(error_message)
            return DeletionResult(
                status="fail",
                doc_id=relation_str,
                message=error_message,
                status_code=500,
            )


def _entity_chunk_tracking_update(
    stored_data: Any,
    node_data: dict[str, Any],
    new_node_data: dict[str, Any],
) -> tuple[list[str], list[str]] | None:
    """Work out the chunk-tracking row an entity edit should leave behind.

    Returns ``(final_chunk_ids, superset_chunk_ids)``, or ``None`` when this
    edit has no reason to touch the row at all (the ``source_id`` is unchanged
    and a row already exists).

    ``superset_chunk_ids`` is the row plus this edit's genuine ADDITIONS and
    nothing removed, which is what may be made durable ahead of the graph
    mutation; ``final_chunk_ids`` is what the row must end up holding. They are
    equal whenever the edit removes nothing, which is the common case.

    The split exists because the two delta directions have opposite safe
    orderings, exactly as in ``aedit_relation`` -- see the staging comments at
    both call sites. This function is pure so both branches of
    ``_edit_entity_impl`` derive the row from the same rules; only the ordering
    of the writes differs between them.
    """
    from .utils import compute_incremental_chunk_ids, has_chunk_tracking_row

    # Row presence by schema, never list truthiness -- see
    # has_chunk_tracking_row for the authority model.
    has_stored_row = has_chunk_tracking_row(stored_data)

    old_source_id = node_data.get("source_id", "")
    old_chunk_ids = [cid for cid in old_source_id.split(GRAPH_FIELD_SEP) if cid]

    new_source_id = new_node_data.get("source_id", "")
    new_chunk_ids = [cid for cid in new_source_id.split(GRAPH_FIELD_SEP) if cid]

    if set(new_chunk_ids) == set(old_chunk_ids) and has_stored_row:
        return None

    existing_full_chunk_ids: list[str] = []
    if has_stored_row:
        existing_full_chunk_ids = [
            cid for cid in stored_data.get("chunk_ids", []) if cid
        ]
    else:
        # Reseed from the graph's source_id only when no tracking row exists at
        # all; a present-but-empty row must not be repopulated from a possibly
        # stale source_id.
        existing_full_chunk_ids = old_chunk_ids.copy()

    final_chunk_ids = compute_incremental_chunk_ids(
        existing_full_chunk_ids, old_chunk_ids, new_chunk_ids
    )
    # Built once, not per element: a popular entity's row can hold thousands of
    # chunk ids, and rebuilding the set inside the comprehension makes an
    # ordinary source edit quadratic in that count.
    existing_chunk_id_set = set(existing_full_chunk_ids)
    additions = [cid for cid in final_chunk_ids if cid not in existing_chunk_id_set]
    superset_chunk_ids = existing_full_chunk_ids + additions
    return final_chunk_ids, superset_chunk_ids


async def _edit_entity_impl(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    entity_name: str,
    updated_data: dict[str, str],
    *,
    entity_chunks_storage=None,
    relation_chunks_storage=None,
) -> dict[str, Any]:
    """Internal helper that edits an entity without acquiring storage locks.

    This function performs the actual entity edit operations without lock management.
    It should only be called by public APIs that have already acquired necessary locks.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        entity_name: Name of the entity to edit
        updated_data: Dictionary containing updated attributes (including optional entity_name for renaming)
        entity_chunks_storage: Optional KV storage for tracking chunks
        relation_chunks_storage: Optional KV storage for tracking relation chunks

    Returns:
        Dictionary containing updated entity information

    Note:
        Caller must acquire appropriate locks before calling this function.
        If renaming (entity_name in updated_data), this function will check if the new name exists.
    """
    new_entity_name = updated_data.get("entity_name", entity_name)
    is_renaming = new_entity_name != entity_name

    original_entity_name = entity_name

    node_exists = await chunk_entity_relation_graph.has_node(entity_name)
    if not node_exists:
        raise ValueError(f"Entity '{entity_name}' does not exist")
    node_data = await chunk_entity_relation_graph.get_node(entity_name)

    if is_renaming:
        existing_node = await chunk_entity_relation_graph.has_node(new_entity_name)
        if existing_node:
            raise ValueError(
                f"Entity name '{new_entity_name}' already exists, cannot rename"
            )

    new_node_data = {**node_data, **updated_data}
    new_node_data["entity_id"] = new_entity_name

    if "entity_name" in new_node_data:
        del new_node_data[
            "entity_name"
        ]  # Node data should not contain entity_name field

    # Set by the non-rename branch below when its tracking delta REMOVES ids, so
    # the removal can be applied after the graph commit that justifies it.
    pending_entity_shrink: list[str] | None = None
    entity_tracking_key: str | None = None
    old_entity_id: str | None = None
    relations_to_update: list[tuple[str, str, dict[str, Any]]] = []
    relations_to_delete: list[str] = []
    buffered_ent_vdb_ids: set[str] = set()
    buffered_rel_vdb_ids: set[str] = set()

    if is_renaming:
        logger.info(f"Entity Edit: renaming `{entity_name}` to `{new_entity_name}`")

        await chunk_entity_relation_graph.upsert_node(new_entity_name, new_node_data)

        edges = await chunk_entity_relation_graph.get_node_edges(entity_name)
        if edges:
            for source, target in edges:
                edge_data = await chunk_entity_relation_graph.get_edge(source, target)
                if edge_data:
                    edge_data = dict(edge_data)
                    edge_source_id = edge_data.get("source_id") or ""
                    edge_data["source_id"] = edge_source_id
                    edge_data["weight"] = apply_relation_weight_floor(
                        edge_data.get("weight", 1.0), edge_source_id
                    )
                    relations_to_delete.append(
                        compute_mdhash_id(source + target, prefix="rel-")
                    )
                    relations_to_delete.append(
                        compute_mdhash_id(target + source, prefix="rel-")
                    )
                    # Rename every matching endpoint. A self-loop has the old
                    # entity on both sides, so changing only the first match
                    # would create (new, old), which is then removed together
                    # with the old node below.
                    renamed_source = (
                        new_entity_name if source == entity_name else source
                    )
                    renamed_target = (
                        new_entity_name if target == entity_name else target
                    )
                    await chunk_entity_relation_graph.upsert_edge(
                        renamed_source, renamed_target, edge_data
                    )
                    relations_to_update.append(
                        (renamed_source, renamed_target, edge_data)
                    )

        # The old node is removed inside the cancellation-deferring region
        # below, not here. On an immediate-write graph backend (Neo4j, Memgraph,
        # MongoDB, PostgreSQL -- their graph `index_done_callback` is a no-op)
        # `delete_node` is durable the moment it returns, so removing it at this
        # point would leave every await between here and the retirement able to
        # exit with the old node gone and its tracking rows still on disk.
        # adelete_by_entity stages its own `delete_node` the same way.
        old_entity_id = compute_mdhash_id(entity_name, prefix="ent-")
        buffered_ent_vdb_ids.add(old_entity_id)
        try:
            await entities_vdb.delete([old_entity_id])
        except BaseException:
            _discard_scoped_vector_writes(
                entities_vdb,
                buffered_ent_vdb_ids,
                f"Entity Edit: `{original_entity_name}`",
            )
            raise

        entity_name = new_entity_name
    else:
        # Non-rename edit: stage the tracking row grow-then-shrink around this
        # mutation. The row has to be durable BEFORE the mutation
        # is issued, not merely before the flush -- on Neo4j or PostgreSQL
        # `upsert_node` is durable the moment it returns, and on NetworkX the
        # node is already in the process-wide in-memory graph, where the next
        # flush by any co-tenant publishes it. Growing edits are the ones that
        # need this: without it the node lands citing chunks its row does not
        # name, the `rows subset-of graph` state a purge misreads as "no
        # remaining sources".
        #
        # A single ordering cannot serve both delta directions -- committing a
        # NARROWED row ahead of the graph is itself that same over-deleting
        # state -- so the superset row goes first and the removals are applied
        # after the graph commit, below. The rename branch above needs no such
        # staging: it writes a fresh node whose `source_id` already matches the
        # row it stages, and it flushes that row before the commit.
        if entity_chunks_storage is not None:
            tracking_update = _entity_chunk_tracking_update(
                await entity_chunks_storage.get_by_id(entity_name),
                node_data,
                new_node_data,
            )
            if tracking_update is not None:
                final_chunk_ids, superset_chunk_ids = tracking_update
                await entity_chunks_storage.upsert(
                    {
                        entity_name: {
                            "chunk_ids": superset_chunk_ids,
                            "count": len(superset_chunk_ids),
                        }
                    }
                )
                await _persist_graph_updates(
                    entity_chunks_storage=entity_chunks_storage,
                )
                if set(superset_chunk_ids) != set(final_chunk_ids):
                    pending_entity_shrink = final_chunk_ids
                    entity_tracking_key = entity_name
                logger.info(
                    f"Entity Edit: find {len(final_chunk_ids)} chunks related to `{entity_name}`"
                )

        try:
            await chunk_entity_relation_graph.upsert_node(entity_name, new_node_data)
        except BaseException as e:
            # Accepted residue, and the one place in this staging that cannot be
            # closed. A cancellation delivered INSIDE this await -- after an
            # immediate-write backend accepted the row, before control returns
            # -- tears the edit down before the shrink can run, leaving the node
            # narrowed with the row still at the staged superset.
            #
            # It cannot be deferred away: the CancelledError originates in this
            # coroutine, so `_finish_deferring_cancellation` has nothing to
            # defer, and issuing the call from inside that region changes
            # nothing (measured -- the residue is identical either way).
            #
            # It must not be settled blind either. Whether the backend accepted
            # the mutation is unknowable from here, and narrowing the row when
            # it did NOT would leave the row a strict SUBSET of the graph --
            # over-deletion, which AGENTS.md ranks as losing data, traded
            # against a residue that merely retains a chunk id. So the row stays
            # wide on purpose and the diagnostic is what is owed.
            #
            # It is owed for an ORDINARY exception too, not just a teardown. An
            # RPC acknowledgement that times out after the backend applied the
            # update carries exactly the same ambiguity, and the error the
            # caller gets says "the graph write failed" -- not "your tracking
            # row may now be wider than the node, and only the offline tool can
            # prune it". The line only fires for a SHRINKING edit whose write
            # failed, so it is not noise, and it is hedged because whether the
            # write landed is precisely what is unknown.
            if pending_entity_shrink is not None:
                logger.error(
                    f"Entity Edit: `{entity_name}`'s graph write did not complete "
                    f"({type(e).__name__}: {e}). If the backend applied it anyway "
                    f"-- an immediate-write backend may have, and an "
                    f"acknowledgement can be lost after the fact -- then its "
                    f"chunk tracking row `{entity_tracking_key}` is now wider "
                    "than the node's evidence: it still names the IDs this edit "
                    "removed, and no retry will prune them, because the next "
                    "edit reads the narrowed source_id and skips the staging. "
                    "Run lightrag-repair-chunk-tracking to reconcile it."
                )
            raise

    description = new_node_data.get("description", "")
    source_id = new_node_data.get("source_id", "")
    entity_type = new_node_data.get("entity_type", "")
    entity_id = compute_mdhash_id(entity_name, prefix="ent-")

    # Old keys whose rows may only be retired once the graph state that
    # replaced them is durable -- see the retirement block below.
    tracking_keys_to_retire: list[tuple[Any, str]] = []

    try:
        if entity_chunks_storage is not None or relation_chunks_storage is not None:
            from .utils import make_relation_chunk_key, has_chunk_tracking_row

            # Rename only. The non-rename edit stages its own row above, ahead of
            # the graph mutation; reaching this point for it would put the row's
            # write after the mutation again, which is the defect that ordering fixed.
            if is_renaming and entity_chunks_storage is not None:
                stored_data = await entity_chunks_storage.get_by_id(
                    original_entity_name
                )
                # A rename always migrates the row, even when the source_id is
                # untouched and the helper would leave it alone: the row has to
                # reappear under the new key. `final` is used directly -- a rename
                # writes a FRESH node whose source_id already equals what this row
                # will name, so there is no wider durable evidence to stay above and
                # no reason to stage a superset.
                tracking_update = _entity_chunk_tracking_update(
                    stored_data, node_data, new_node_data
                )
                if tracking_update is not None:
                    updated_chunk_ids = tracking_update[0]
                else:
                    # `None` means the helper saw an unchanged source_id AND a
                    # present row, so the row is already the authoritative list and
                    # migrating it verbatim is the whole job. There is deliberately
                    # no reseed-from-source_id arm here: an absent row cannot reach
                    # this branch, and reseeding one that could would be the stale
                    # source_id reseed -- the graph's ``source_id`` is a
                    # KEEP-truncated view that can still name chunks a previous
                    # purge pruned, so seeding a row from it resurrects stale
                    # attribution (see ``has_authoritative_chunk_ids``).
                    updated_chunk_ids = [
                        cid for cid in stored_data.get("chunk_ids", []) if cid
                    ]

                # On rename, write the new key BEFORE deleting the old one: on
                # RPC-backed KV storages each call commits independently, so the
                # reverse order opens a crash window in which the row exists under
                # neither key — turning a curated row absent and re-arming the
                # stale reseed. An orphaned old-key row is dead bookkeeping; a
                # lost row is the bug.
                await entity_chunks_storage.upsert(
                    {
                        entity_name: {
                            "chunk_ids": updated_chunk_ids,
                            "count": len(updated_chunk_ids),
                        }
                    }
                )
                # Retired below, after the graph commit that actually removes the
                # old node. Deleting it here would strip the provenance of an
                # entity still on disk.
                tracking_keys_to_retire.append(
                    (entity_chunks_storage, original_entity_name)
                )

                logger.info(
                    f"Entity Edit: find {len(updated_chunk_ids)} chunks related to `{entity_name}`"
                )

            if (
                is_renaming
                and relation_chunks_storage is not None
                and relations_to_update
            ):
                for src, tgt, edge_data in relations_to_update:
                    old_src = original_entity_name if src == entity_name else src
                    old_tgt = original_entity_name if tgt == entity_name else tgt

                    old_normalized_src, old_normalized_tgt = sorted([old_src, old_tgt])
                    new_normalized_src, new_normalized_tgt = sorted([src, tgt])

                    old_storage_key = make_relation_chunk_key(
                        old_normalized_src, old_normalized_tgt
                    )
                    new_storage_key = make_relation_chunk_key(
                        new_normalized_src, new_normalized_tgt
                    )

                    if old_storage_key != new_storage_key:
                        old_stored_data = await relation_chunks_storage.get_by_id(
                            old_storage_key
                        )
                        # Row presence by schema (see has_chunk_tracking_row): a
                        # curated row — including an empty one — is authoritative and
                        # must be migrated as-is; an absent or legacy/partial shape is
                        # unknown and reseeded from the edge's source_id.
                        old_row_present = has_chunk_tracking_row(old_stored_data)
                        relation_chunk_ids = []

                        if old_row_present:
                            relation_chunk_ids = [
                                cid
                                for cid in old_stored_data.get("chunk_ids", [])
                                if cid and cid not in RELATION_NO_EVIDENCE_SOURCE_IDS
                            ]
                        else:
                            relation_source_id = edge_data.get("source_id", "")
                            relation_chunk_ids = relation_evidence_source_ids(
                                relation_source_id
                            )

                        # Migrate the row to the new key. A present-but-empty row is
                        # authoritative ("this relation tracks no chunks") and must
                        # survive the rename; dropping it would make the row absent and
                        # cause the next relation edit to reseed it from a possibly-stale
                        # source_id — the exact bug this PR fixes, re-armed at rename.
                        # Only skip the write when the row was absent AND source_id
                        # yielded nothing to seed from. Upsert the new key BEFORE
                        # deleting the old one: on RPC-backed KV storages each call
                        # commits independently, and the reverse order opens a crash
                        # window in which the row exists under neither key — losing the
                        # curated row this migration exists to preserve.
                        if old_row_present or relation_chunk_ids:
                            await relation_chunks_storage.upsert(
                                {
                                    new_storage_key: {
                                        "chunk_ids": relation_chunk_ids,
                                        "count": len(relation_chunk_ids),
                                    }
                                }
                            )

                        tracking_keys_to_retire.append(
                            (relation_chunks_storage, old_storage_key)
                        )
                logger.info(
                    f"Entity Edit: migrate {len(relations_to_update)} relations after rename"
                )

        # Commit the graph on its own, and confirm it, before retiring any old
        # tracking key. A rename removes the old node and republishes its edges
        # under new keys; until that is durable the OLD objects are what is on disk,
        # and their rows are the only authoritative provenance those objects have.
        # A declined commit discards the rename entirely, so it must not be read as
        # success either -- same staging, and same reason, as adelete_by_entity.
        #
        # The migrated rows are written before this point on purpose: that ordering
        # is the fix for the opposite failure, where a crash left the row
        # under neither key. An orphaned new-key row is dead bookkeeping a retry
        # overwrites; a live object with no row is the bug.
        # Same staging as the merge: the migrated rows have to be on disk before the
        # commit that removes the objects the old rows describe. A deferred KV
        # backend keeps them in shared memory until this flush, so a process exit
        # between the commit and it would restart with the renamed graph and only
        # the old keys' rows -- the surviving node and its relations with no
        # authoritative tracking at all.
        if is_renaming:
            try:
                await _persist_graph_updates(
                    entity_chunks_storage=entity_chunks_storage,
                    relation_chunks_storage=relation_chunks_storage,
                )
            except Exception as e:
                raise VectorStorageConsistencyError(
                    f"Persisting the migrated chunk tracking failed while renaming "
                    f"`{original_entity_name}` to `{new_entity_name}`: {e}. The old "
                    "node was NOT removed and still carries its chunk tracking, so "
                    "nothing has lost its provenance. Retry the rename."
                ) from e

        async def _commit_graph_and_settle_tracking() -> None:
            # `entity_name` has been rebound to the new name by now, so the removal
            # names the original explicitly.
            if is_renaming:
                await chunk_entity_relation_graph.delete_node(original_entity_name)

            await _commit_graph_or_raise(
                chunk_entity_relation_graph, f"Entity Edit: `{original_entity_name}`"
            )

            for storage, key in tracking_keys_to_retire:
                try:
                    await storage.delete([key])
                except Exception as e:
                    orphaned = [k for _, k in tracking_keys_to_retire]
                    logger.error(
                        "Entity Edit: failed to retire chunk tracking after renaming "
                        f"`{original_entity_name}`; these rows are now orphaned: "
                        f"{orphaned}"
                    )
                    # Typed for the same reason as the merge path: the rename is
                    # already durable here, so a failure that reads as "the rename
                    # did not happen" would be a lie about the graph.
                    raise VectorStorageConsistencyError(
                        f"Retiring the chunk tracking of `{original_entity_name}` failed "
                        f"after renaming it to `{new_entity_name}`: {e}. The rename "
                        "itself is durable -- the old node is gone and its relations "
                        f"were republished -- but these rows survive as orphans: "
                        f"{orphaned}. They describe objects that no longer exist and are "
                        "dead bookkeeping unless the same keys reappear later, at which "
                        "point extraction would read them back as authoritative "
                        "provenance."
                    ) from e

            # Flushed inside the region: on a deferred KV backend the deletes above
            # only touch memory, so a cancellation delivered before this flush would
            # leave the retired rows on disk -- the orphan the region prevents.
            #
            # Rename-only, because retiring is the only thing that needs it. A
            # non-rename edit touches neither storage here -- its superset row was
            # flushed before the graph mutation and its shrink flushes its own row
            # below -- so flushing them anyway only added a way to fail: this helper
            # re-raises the first phase-1 error, so an unrelated
            # `relation_chunks_storage` flush failure would skip the shrink and
            # surface an error naming neither the row nor the repair tool.
            if is_renaming:
                await _persist_graph_updates(
                    entity_chunks_storage=entity_chunks_storage,
                    relation_chunks_storage=relation_chunks_storage,
                )

            # Shrink phase of the non-rename staging (mutually exclusive with the
            # rename retirement above): the graph write that justifies dropping
            # these ids is durable now, so the row may finally lose them.
            #
            # Inside the region for the same reason the retirement is. A
            # cancellation delivered during the commit is deferred to the END of
            # this coroutine, so a shrink placed after the region would simply never
            # run -- `CancelledError` is a `BaseException`, so no `except Exception`
            # out there can catch it either. That leaves the un-healable residue: a
            # row still holding the staged superset, which no retry reaches because
            # the next edit reads the already-narrowed source_id and
            # `_entity_chunk_tracking_update` returns None.
            #
            # A failure raises `VectorStorageConsistencyError`, matching the
            # retirement above and `aedit_relation`: the edit IS durable, so the
            # message says so, but the row is left wider than the node's evidence
            # and only the offline tool can reconcile it. When a cancel is already
            # pending, `_finish_deferring_cancellation` logs it instead -- that is
            # the one place the failure can still be seen. The residue is the
            # accepted direction (a row naming ids the entity no longer cites);
            # reordering to avoid it would produce the over-deleting mirror.
            if pending_entity_shrink is not None:
                try:
                    await entity_chunks_storage.upsert(
                        {
                            entity_tracking_key: {
                                "chunk_ids": pending_entity_shrink,
                                "count": len(pending_entity_shrink),
                            }
                        }
                    )
                    await _persist_graph_updates(
                        entity_chunks_storage=entity_chunks_storage,
                    )
                except Exception as e:
                    logger.error(
                        f"Entity Edit: `{entity_name}` is durable, but pruning its "
                        f"chunk tracking row `{entity_tracking_key}` down to "
                        f"{pending_entity_shrink} failed: {e}"
                    )
                    raise VectorStorageConsistencyError(
                        f"Pruning the chunk tracking row `{entity_tracking_key}` "
                        f"failed after editing entity `{entity_name}`: {e}. The edit "
                        "itself is durable -- the graph carries the new values -- but "
                        "the row still names chunk IDs the edit removed, so it is "
                        "wider than the entity's evidence. No data is lost (a purge "
                        "reading the wider row is more conservative, not less), and "
                        "re-issuing the edit cannot repair it: the second run sees an "
                        "unchanged source_id and skips the tracking staging. Run "
                        "lightrag-repair-chunk-tracking to reconcile the row. The "
                        "vector records were not flushed either, so re-issue the edit "
                        "or run lightrag-rebuild-vdb for those."
                    ) from e

        # One cancellation-deferring region, as in adelete_by_entity: after the
        # commit the old node is gone for good, so its rows describe nothing and the
        # cleanup is owed; a cancellation delivered mid-cleanup would strand them.
        # The region starts before the commit because that await is itself where a
        # deferred cancellation reappears, and it ENDS after the tracking is
        # settled -- retired on a rename, shrunk on a non-rename edit -- because
        # everything it owes the graph state has to survive a cancel.
        await _finish_deferring_cancellation(
            _commit_graph_and_settle_tracking(),
            f"Entity Edit: `{original_entity_name}` graph and tracking cleanup",
        )

        if is_renaming:
            if relations_to_delete:
                buffered_rel_vdb_ids.update(relations_to_delete)
                await relationships_vdb.delete(relations_to_delete)

            for src, tgt, edge_data in relations_to_update:
                normalized_src, normalized_tgt = sorted([src, tgt])

                rel_description = edge_data.get("description", "")
                rel_keywords = edge_data.get("keywords", "")
                rel_source_id = edge_data.get("source_id", "")
                rel_weight = float(edge_data.get("weight", 1.0))

                relation_id = compute_mdhash_id(
                    normalized_src + normalized_tgt, prefix="rel-"
                )
                buffered_rel_vdb_ids.add(relation_id)

                # The graph rename cascade above already mutated this edge; a
                # truncation failure here is the same "graph updated, VDB
                # payload could not be completed" class of failure.
                try:
                    content = _truncate_vdb_content(
                        f"{rel_keywords}\t{normalized_src}\n{normalized_tgt}\n{rel_description}",
                        relationships_vdb.global_config,
                        f"relation:{normalized_src}-{normalized_tgt}",
                    )
                    relation_data_for_vdb = {
                        relation_id: {
                            "content": content,
                            "src_id": normalized_src,
                            "tgt_id": normalized_tgt,
                            "source_id": rel_source_id,
                            "description": rel_description,
                            "keywords": rel_keywords,
                            "weight": rel_weight,
                            "file_path": edge_data.get("file_path", ""),
                        }
                    }
                    await relationships_vdb.upsert(relation_data_for_vdb)
                except Exception as e:
                    raise VectorStorageConsistencyError(
                        f"Vector storage upsert failed for relation `{normalized_src}`~`{normalized_tgt}` "
                        f"while renaming entity `{original_entity_name}` to `{new_entity_name}`: {e}. "
                        "The knowledge graph was already updated, so it may now be inconsistent "
                        "with the vector storage. No data is lost (the graph is the authoritative "
                        "source). Stop the LightRAG server and run the offline rebuild tool "
                        "(lightrag-rebuild-vdb) to restore consistency."
                    ) from e

        # The entity's vector record is written only once the graph state it mirrors
        # is durable AND the tracking is settled. It used to sit between the
        # mutation and that region, which made it one more thing that could strand
        # the pending shrink: on an immediate-write backend `upsert_node` is already
        # durable when this runs, so a truncation or upsert failure left the node
        # narrowed with the row still holding the superset -- and nothing heals
        # that, because the next edit reads the narrowed source_id and skips the
        # staging. Writing it here instead removes the hazard rather than guarding
        # it, and matches what the note below has always said about vector residue.
        try:
            content = _truncate_vdb_content(
                entity_name + "\n" + description,
                entities_vdb.global_config,
                f"entity:{entity_name}",
            )
            entity_data = {
                entity_id: {
                    "content": content,
                    "entity_name": entity_name,
                    "source_id": source_id,
                    "description": description,
                    "entity_type": entity_type,
                    "file_path": new_node_data.get("file_path", ""),
                }
            }
            buffered_ent_vdb_ids.add(entity_id)
            await entities_vdb.upsert(entity_data)
        except Exception as e:
            raise VectorStorageConsistencyError(
                f"Vector storage upsert failed for entity `{entity_name}` during entity edit: "
                f"{e}. The knowledge graph was already updated, so it may now be inconsistent "
                "with the vector storage. No data is lost (the graph is the authoritative "
                "source). Stop the LightRAG server and run the offline rebuild tool "
                "(lightrag-rebuild-vdb) to restore consistency."
            ) from e

        # Vector stores last: their residue is the rebuildable window this codebase
        # accepts elsewhere, and bundling them earlier would let a vector failure
        # abort an edit whose graph state is already durable. It is also strictly
        # AFTER the tracking is settled inside the region above, so a raising vector
        # callback can no longer strand the staged shrink. The reverse exposure is
        # the acceptable one: a shrink failure skips this flush, leaving vector
        # records a re-issued edit rewrites and `lightrag-rebuild-vdb` restores,
        # rather than a tracking row nothing but the offline tool can heal.
        #
        # A rename that fails here raises `VectorStorageConsistencyError`, as the
        # final flush of `_merge_entities_impl` does: the rename is durable by now,
        # and the retry a bare error invites is refused because the new name
        # already exists. A non-rename edit keeps the bare error, since re-issuing
        # it rewrites these records. On a deferred-embedding backend (NanoVectorDB,
        # the default) the embedding call runs in this flush, not in the upsert
        # above, so the wrapper around that upsert never sees it.
        try:
            await _persist_graph_updates(
                entities_vdb=entities_vdb,
                relationships_vdb=relationships_vdb,
            )
        except Exception as e:
            if not is_renaming:
                raise
            raise VectorStorageConsistencyError(
                f"Vector storage flush failed after renaming entity "
                f"`{original_entity_name}` to `{entity_name}`: {e}. The rename is "
                "durable -- the knowledge graph (the authoritative source) already "
                "carries the new name, so re-issuing the rename is refused -- but the "
                "vector storage may not mirror it yet. No data is lost: the "
                "uncommitted vector writes for this rename were discarded rather "
                "than left in a pending buffer, so they cannot be replayed by a "
                "later flush. Stop the LightRAG server and run the offline rebuild "
                "tool (lightrag-rebuild-vdb) to restore consistency."
            ) from e
    except BaseException:
        _discard_scoped_vector_writes(
            entities_vdb,
            buffered_ent_vdb_ids,
            f"Entity Edit: `{original_entity_name}`",
        )
        _discard_scoped_vector_writes(
            relationships_vdb,
            buffered_rel_vdb_ids,
            f"Entity Edit: `{original_entity_name}`",
        )
        raise

    logger.info(f"Entity Edit: `{entity_name}` successfully updated")
    return await get_entity_info(
        chunk_entity_relation_graph,
        entities_vdb,
        entity_name,
        include_vector_data=False,
    )


async def aedit_entity(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    entity_name: str,
    updated_data: dict[str, str],
    allow_rename: bool = True,
    allow_merge: bool = False,
    entity_chunks_storage=None,
    relation_chunks_storage=None,
) -> dict[str, Any]:
    """Asynchronously edit entity information.

    Updates entity information in the knowledge graph and re-embeds the entity in the vector database.
    Also synchronizes entity_chunks_storage and relation_chunks_storage to track chunk references.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        entity_name: Name of the entity to edit. An edit that keeps the name
            resolves it like the other manual names (exact stored name first,
            otherwise the normalized one). A RENAME requires the stored name,
            because it removes the node it addresses: a resolved name would let
            a retry after a partial failure reach a different entity. A
            spelling whose normalized form is stored is refused with that form
            named in the error.
        updated_data: Attributes to update. Allowed fields: ``entity_name``
            (rename target), ``entity_type``, ``description``,
            ``source_id``, ``file_path`` -- all strings. Any other key,
            or a value that is not a storable string, is rejected with
            ``ValueError``.
        allow_rename: Whether to allow entity renaming, defaults to True
        allow_merge: Whether to merge into an existing entity when renaming to an existing name, defaults to False
        entity_chunks_storage: Optional KV storage for tracking chunks that reference this entity
        relation_chunks_storage: Optional KV storage for tracking chunks that reference relations

    Returns:
        Dictionary containing updated entity information and operation summary with the following structure:
        {
            "entity_name": str,           # Name of the entity
            "description": str,           # Entity description
            "entity_type": str,           # Entity type
            "source_id": str,            # Source chunk IDs
            ...                          # Other entity properties
            "operation_summary": {
                "merged": bool,          # Whether entity was merged
                "merge_status": str,     # "success" | "failed" | "not_attempted"
                "merge_error": str | None,  # Error message if merge failed
                "operation_status": str, # "success" | "partial_success" | "failure"
                "target_entity": str | None,  # Target entity name if renaming/merging
                "final_entity": str,     # Final entity name after operation
                "renamed": bool          # Whether entity was renamed
            }
        }

        operation_status values:
            - "success": Operation completed successfully (update/rename/merge all succeeded)
            - "partial_success": Non-name updates succeeded but merge failed
            - "failure": Operation failed completely

        merge_status values:
            - "success": Entity successfully merged into target
            - "failed": Merge operation failed
            - "not_attempted": No merge was attempted (normal update/rename)

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    # Order matters: the empty-description check runs first so a `None`
    # description keeps reporting itself as empty (which is what it means to a
    # caller) rather than as a type error. Both refuse before any storage is
    # touched, so the ordering is about the message, not about safety.
    if "description" in updated_data:
        _require_non_empty_description(
            updated_data.get("description"), operation="edit", object_type="entity"
        )

    # Reduce to allowed, well-typed fields before anything else: this runs
    # outside the storage lock and before the first graph read, so a rejected
    # payload has touched nothing at all.
    updated_data = _sanitize_graph_fields(
        updated_data,
        allowed_fields=_EDITABLE_ENTITY_FIELDS,
        object_type="entity",
        reject_unknown=True,
    )

    requested_entity_name = entity_name
    normalized_entity_name = _normalize_manual_entity_name(requested_entity_name)

    has_new_entity_name = "entity_name" in updated_data
    requested_new_entity_name = updated_data.get("entity_name")
    normalized_new_entity_name = (
        _normalize_manual_entity_name(requested_new_entity_name)
        if has_new_entity_name
        else None
    )

    # Lock every exact/canonical source and target candidate before resolving
    # legacy manual names. The doc-ingest pipeline acquires
    # edge locks as sorted([src, tgt]) in the same namespace, and
    # get_storage_keyed_lock takes one mutex per key — so locking the
    # entity name already mutually excludes any concurrent edge write that
    # locks both of its endpoints. A rename or merge of a NEIGHBOUR does not:
    # it rewrites this entity's edge holding only its own keys, which is why
    # a rename, a merge and an entity deletion also take the workspace admin
    # lock in ``LightRAG._admin_write_gate``, on every backend.
    spellings = [(requested_entity_name, normalized_entity_name)]
    if has_new_entity_name:
        spellings.append((requested_new_entity_name, normalized_new_entity_name))

    workspace = entities_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"

    async with get_storage_keyed_lock(
        _manual_entity_lock_keys(*spellings),
        namespace=namespace,
        enable_logging=False,
    ):
        try:
            entity_name = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_entity_name,
                normalized_entity_name,
            )

            if has_new_entity_name:
                new_entity_name = await _resolve_manual_entity_name(
                    chunk_entity_relation_graph,
                    requested_new_entity_name,
                    normalized_new_entity_name,
                )
                updated_data["entity_name"] = new_entity_name
            else:
                new_entity_name = entity_name

            is_renaming = new_entity_name != entity_name
            if is_renaming and entity_name != requested_entity_name:
                # A rename removes the node it addresses, so its source is
                # matched exactly, never resolved -- see
                # `_require_stored_entity_name`. Plain edits keep resolving.
                await _require_stored_entity_name(
                    chunk_entity_relation_graph,
                    requested_entity_name,
                    normalized_entity_name,
                    role="Entity",
                    operation="Rename",
                )
            operation_summary: dict[str, Any] = {
                "merged": False,
                "merge_status": "not_attempted",
                "merge_error": None,
                "operation_status": "success",
                "target_entity": None,
                "final_entity": new_entity_name if is_renaming else entity_name,
                "renamed": is_renaming,
            }

            if is_renaming and not allow_rename:
                raise ValueError(
                    "Entity renaming is not allowed. Set allow_rename=True to enable this feature"
                )

            if is_renaming:
                target_exists = await chunk_entity_relation_graph.has_node(
                    new_entity_name
                )
                if target_exists:
                    if not allow_merge:
                        raise ValueError(
                            f"Entity name '{new_entity_name}' already exists, cannot rename"
                        )

                    logger.info(
                        f"Entity Edit: `{entity_name}` will be merged into `{new_entity_name}`"
                    )

                    # Track whether non-name updates were applied
                    non_name_updates_applied = False
                    non_name_updates = {
                        key: value
                        for key, value in updated_data.items()
                        if key != "entity_name"
                    }

                    # Apply non-name updates first
                    if non_name_updates:
                        try:
                            logger.info(
                                "Entity Edit: applying non-name updates before merge"
                            )
                            await _edit_entity_impl(
                                chunk_entity_relation_graph,
                                entities_vdb,
                                relationships_vdb,
                                entity_name,
                                non_name_updates,
                                entity_chunks_storage=entity_chunks_storage,
                                relation_chunks_storage=relation_chunks_storage,
                            )
                            non_name_updates_applied = True
                        except Exception as update_error:
                            # If update fails, re-raise immediately
                            logger.error(
                                f"Entity Edit: non-name updates failed: {update_error}"
                            )
                            raise

                    # Attempt to merge entities
                    try:
                        merge_result = await _merge_entities_impl(
                            chunk_entity_relation_graph,
                            entities_vdb,
                            relationships_vdb,
                            [entity_name],
                            new_entity_name,
                            merge_strategy=None,
                            target_entity_data=None,
                            entity_chunks_storage=entity_chunks_storage,
                            relation_chunks_storage=relation_chunks_storage,
                        )

                        # Merge succeeded
                        operation_summary.update(
                            {
                                "merged": True,
                                "merge_status": "success",
                                "merge_error": None,
                                "operation_status": "success",
                                "target_entity": new_entity_name,
                                "final_entity": new_entity_name,
                            }
                        )
                        return {**merge_result, "operation_summary": operation_summary}

                    except VectorStorageConsistencyError:
                        # Fail-loud: the merge is durably applied to the graph and
                        # a step after it -- the vector storage write, or the
                        # chunk-tracking retirement -- did not complete. This must
                        # reach the caller (mapped to a 500 by the route), NOT be
                        # folded into the partial-success summary below, which
                        # answers HTTP 200 and names `entity_name` as the surviving
                        # entity: the very source this merge has just removed.
                        logger.error(
                            f"Entity Edit: merge of '{entity_name}' into "
                            f"'{new_entity_name}' is durable but a following step "
                            "failed; re-raising VectorStorageConsistencyError"
                        )
                        raise

                    except Exception as merge_error:
                        # Merge failed, but update may have succeeded
                        logger.error(f"Entity Edit: merge failed: {merge_error}")

                        # Return partial success status (update succeeded but merge failed)
                        operation_summary.update(
                            {
                                "merged": False,
                                "merge_status": "failed",
                                "merge_error": str(merge_error),
                                "operation_status": "partial_success"
                                if non_name_updates_applied
                                else "failure",
                                "target_entity": new_entity_name,
                                "final_entity": entity_name,  # Keep source entity name
                            }
                        )

                        # Get current entity info (with applied updates if any)
                        entity_info = await get_entity_info(
                            chunk_entity_relation_graph,
                            entities_vdb,
                            entity_name,
                            include_vector_data=False,
                        )
                        return {**entity_info, "operation_summary": operation_summary}

            # Normal edit flow (no merge involved)
            edit_result = await _edit_entity_impl(
                chunk_entity_relation_graph,
                entities_vdb,
                relationships_vdb,
                entity_name,
                updated_data,
                entity_chunks_storage=entity_chunks_storage,
                relation_chunks_storage=relation_chunks_storage,
            )
            operation_summary["operation_status"] = "success"
            return {**edit_result, "operation_summary": operation_summary}

        except Exception as e:
            logger.error(f"Error while editing entity '{entity_name}': {e}")
            raise


async def aedit_relation(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    source_entity: str,
    target_entity: str,
    updated_data: dict[str, Any],
    relation_chunks_storage=None,
) -> dict[str, Any]:
    """Asynchronously edit relation information.

    Updates relation (edge) information in the knowledge graph and re-embeds the relation in the vector database.
    Also synchronizes the relation_chunks_storage to track which chunks reference this relation.

    Both endpoints are resolved with :func:`_resolve_manual_entity_name`, so
    the spelling ``acreate_entity`` accepted works here too. Two spellings of
    one node are refused as a self-loop; delete one instead of editing it.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        source_entity: Name of the source entity
        target_entity: Name of the target entity
        updated_data: Attributes to update. Allowed fields:
            ``description``, ``keywords``, ``source_id``, ``file_path``
            (strings) and ``weight`` (number). Any other key, or a value
            of the wrong shape, is rejected with ``ValueError``. The complete
            updated relation must satisfy ``weight >=`` its number of distinct
            real ``source_id`` values. Set ``source_id`` to an empty string in
            the same edit when assigning a fractional weight below the
            previous evidence count.
        relation_chunks_storage: Optional KV storage for tracking chunks that reference this relation

    Returns:
        Dictionary containing updated relation information

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    # See `aedit_entity` for the ordering rationale.
    if "description" in updated_data:
        _require_non_empty_description(
            updated_data.get("description"), operation="edit", object_type="relation"
        )

    updated_data = _sanitize_graph_fields(
        updated_data,
        allowed_fields=_RELATION_DATA_FIELDS,
        object_type="relation",
        reject_unknown=True,
    )

    requested_source_entity = source_entity
    requested_target_entity = target_entity
    normalized_source_entity = _normalize_manual_entity_name(requested_source_entity)
    normalized_target_entity = _normalize_manual_entity_name(requested_target_entity)

    # Use keyed lock for relation to ensure atomic graph and vector db operations
    workspace = relationships_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
    async with get_storage_keyed_lock(
        _manual_entity_lock_keys(
            (requested_source_entity, normalized_source_entity),
            (requested_target_entity, normalized_target_entity),
        ),
        namespace=namespace,
        enable_logging=False,
    ):
        try:
            resolved_source = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_source_entity,
                normalized_source_entity,
                role="Source entity",
            )
            resolved_target = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_target_entity,
                normalized_target_entity,
                role="Target entity",
            )
            # Two spellings of one node resolve to a self-loop, which an edit
            # must not write back; an existing one is removed by deleting it.
            _reject_self_loop_relation(
                resolved_source, resolved_target, operation="edit"
            )
            # Normalize entity order for undirected graph. The sorted pair is
            # also the VDB identity `acreate_relation` writes, and resolution
            # can reorder a pair (`Ｂ公司` sorts after `C公司`, `B公司` before).
            source_entity, target_entity = sorted([resolved_source, resolved_target])

            # 1. Get current relation information
            edge_exists = await chunk_entity_relation_graph.has_edge(
                source_entity, target_entity
            )
            if not edge_exists:
                raise ValueError(
                    f"Relation from '{source_entity}' to '{target_entity}' does not exist"
                )
            edge_data = await chunk_entity_relation_graph.get_edge(
                source_entity, target_entity
            )
            # 2. Recalculate relation's vector representation. Construct and
            # verify the VDB payload BEFORE any mutation below: if truncation
            # fails (a deterministic, non-retryable content-shape problem),
            # nothing has been touched yet. The actual VDB delete/upsert I/O
            # calls happen strictly after the graph write AND after the
            # tracking row it justifies is settled, so a transient VDB I/O
            # failure (unlike a truncation failure) still leaves the normal
            # recoverable (graph-updated, VDB-stale) window -- the new relation
            # content is never lost, and no vector failure can come between the
            # graph write and the shrink that answers it.
            new_edge_data = {**edge_data, **updated_data}
            description = new_edge_data.get("description", "")
            keywords = new_edge_data.get("keywords", "")
            source_id = new_edge_data.get("source_id") or ""
            if "weight" in updated_data or "source_id" in updated_data:
                weight = validate_relation_weight(
                    new_edge_data.get("weight", 1.0),
                    source_id,
                    context=f"Relation `{source_entity}`~`{target_entity}`",
                )
            else:
                # An unrelated edit is also a safe repair point for a legacy
                # row that predates the evidence-floor contract.
                weight = apply_relation_weight_floor(
                    new_edge_data.get("weight", 1.0), source_id
                )
            new_edge_data["source_id"] = source_id
            new_edge_data["weight"] = weight

            content = _truncate_vdb_content(
                f"{keywords}\t{source_entity}\n{target_entity}\n{description}",
                relationships_vdb.global_config,
                f"relation:{source_entity}-{target_entity}",
            )

            relation_id = compute_mdhash_id(
                source_entity + target_entity, prefix="rel-"
            )
            relation_data = {
                relation_id: {
                    "content": content,
                    "src_id": source_entity,
                    "tgt_id": target_entity,
                    "source_id": source_id,
                    "description": description,
                    "keywords": keywords,
                    "weight": weight,
                    "file_path": new_edge_data.get("file_path", ""),
                }
            }

            # 3. Synchronize relation chunk tracking after source edits, when
            #    tracking is missing, or when a legacy row still contains a
            #    historical no-evidence placeholder.
            #
            #    An edit can both ADD and REMOVE evidence IDs, and the two have
            #    opposite safe orderings: an addition must be durable before the
            #    graph write that relies on it, a removal only after it. A
            #    single ordering cannot serve both -- it just moves which edit
            #    direction leaves an over-deleting row on disk. So the update is
            #    staged as grow-then-shrink around the graph write: the superset
            #    row first, the graph write next, the shrunken row last. The row
            #    is then never a strict subset of the durable graph evidence,
            #    and the only residue is a row that still names IDs the edit
            #    removed -- under-deletion, the direction this codebase accepts.
            pending_tracking_shrink: list[str] | None = None
            tracking_storage_key: str | None = None
            if relation_chunks_storage is not None:
                from .utils import (
                    make_relation_chunk_key,
                    compute_incremental_chunk_ids,
                    has_chunk_tracking_row,
                )

                storage_key = make_relation_chunk_key(source_entity, target_entity)

                # Check if storage has existing data
                stored_data = await relation_chunks_storage.get_by_id(storage_key)
                # Row presence by schema, never list truthiness — see
                # has_chunk_tracking_row for the authority model.
                has_stored_row = has_chunk_tracking_row(stored_data)
                stored_chunk_ids = (
                    [cid for cid in stored_data["chunk_ids"] if cid]
                    if has_stored_row
                    else []
                )
                tracking_has_legacy_placeholder = any(
                    cid in RELATION_NO_EVIDENCE_SOURCE_IDS for cid in stored_chunk_ids
                )

                # Get old and new source_id
                old_source_id = edge_data.get("source_id", "")
                old_chunk_ids = relation_evidence_source_ids(old_source_id)

                new_source_id = new_edge_data.get("source_id", "")
                new_chunk_ids = relation_evidence_source_ids(new_source_id)

                source_id_changed = set(new_chunk_ids) != set(old_chunk_ids)
                raw_source_id_changed = new_source_id != old_source_id

                # Update if: the evidence set or the raw source_id changed, no
                # tracking row exists, or a legacy row still carries a
                # no-evidence placeholder this edit can repair.
                if (
                    source_id_changed
                    or raw_source_id_changed
                    or tracking_has_legacy_placeholder
                    or not has_stored_row
                ):
                    # Get existing full chunk_ids from storage
                    existing_full_chunk_ids = []
                    if has_stored_row:
                        existing_full_chunk_ids = [
                            cid
                            for cid in stored_chunk_ids
                            if cid and cid not in RELATION_NO_EVIDENCE_SOURCE_IDS
                        ]

                    # Reseed from the graph's source_id only when no tracking row exists
                    # at all; a present-but-empty row must not be repopulated from a
                    # possibly stale source_id.
                    if not has_stored_row:
                        existing_full_chunk_ids = old_chunk_ids.copy()

                    # Use utility function to compute incremental updates
                    updated_chunk_ids = compute_incremental_chunk_ids(
                        existing_full_chunk_ids, old_chunk_ids, new_chunk_ids
                    )

                    # Grow phase: everything the row already held, plus the
                    # genuine additions. Identical to the final row whenever
                    # this edit removes nothing, which is the common case.
                    # Set built once -- see the same note in
                    # `_entity_chunk_tracking_update`: rebuilding it per element
                    # makes the edit quadratic in the row's chunk count.
                    existing_chunk_id_set = set(existing_full_chunk_ids)
                    additions = [
                        cid
                        for cid in updated_chunk_ids
                        if cid not in existing_chunk_id_set
                    ]
                    superset_chunk_ids = existing_full_chunk_ids + additions
                    if set(superset_chunk_ids) != set(updated_chunk_ids):
                        pending_tracking_shrink = updated_chunk_ids
                        tracking_storage_key = storage_key

                    # Update storage (Update even if the list is empty)
                    await relation_chunks_storage.upsert(
                        {
                            storage_key: {
                                "chunk_ids": superset_chunk_ids,
                                "count": len(superset_chunk_ids),
                            }
                        }
                    )
                    await _persist_graph_updates(
                        relation_chunks_storage=relation_chunks_storage,
                    )

                    logger.info(
                        f"Relation Edit: update chunk tracking for `{source_entity}`~`{target_entity}`"
                    )

            # 4. Update relation information in the graph
            try:
                await chunk_entity_relation_graph.upsert_edge(
                    source_entity, target_entity, new_edge_data
                )
            except BaseException as e:
                # Accepted residue, and the one place in this staging that
                # cannot be closed -- the same one `_edit_entity_impl` documents
                # around its `upsert_node`. A cancellation delivered INSIDE this
                # await, after an immediate-write backend accepted the edge and
                # before control returns, tears the edit down before the shrink
                # can run, leaving the edge narrowed with the row still at the
                # staged superset.
                #
                # It cannot be deferred away: the `CancelledError` originates in
                # this coroutine, so `_finish_deferring_cancellation` has
                # nothing to defer. It must not be settled blind either --
                # whether the backend accepted the mutation is unknowable from
                # here, and narrowing the row when it did NOT would leave the
                # row a strict SUBSET of the graph, over-deletion, which
                # AGENTS.md ranks as losing data. So the row stays wide on
                # purpose and the diagnostic is what is owed.
                #
                # Owed for an ordinary exception too: an acknowledgement lost
                # after the backend applied the write carries the same
                # ambiguity, and the error the caller gets says only that the
                # graph write failed. The line fires only for a SHRINKING edit,
                # so it is not noise, and it is hedged because whether the write
                # landed is precisely what is unknown.
                if pending_tracking_shrink is not None:
                    logger.error(
                        f"Relation Edit: `{source_entity}`~`{target_entity}`'s "
                        f"graph write did not complete ({type(e).__name__}: {e}). "
                        "If the backend applied it anyway -- an immediate-write "
                        "backend may have, and an acknowledgement can be lost "
                        "after the fact -- then its chunk tracking row "
                        f"`{tracking_storage_key}` is now wider than the "
                        "relation's evidence: it still names the IDs this edit "
                        "removed, and no retry will prune them, because the next "
                        "edit reads the narrowed source_id and skips the "
                        "staging. Run lightrag-repair-chunk-tracking to "
                        "reconcile it."
                    )
                raise

            async def _commit_graph_and_settle_tracking() -> None:
                # 5. Commit the graph on its own, and confirm it, before the row
                #    that describes it is allowed to narrow.
                #
                #    This used to be one `_persist_graph_updates` call flushing
                #    the graph and `relationships_vdb` together, with the shrink
                #    after it -- so a failure of the vector half exited the edit
                #    before the shrink ran, leaving the row on the staged
                #    superset with nothing reported about it.
                #    Committing the graph alone here keeps the ranking
                #    without needing the combined call: a declined commit raises
                #    at this line, before the vector flush is attempted at all,
                #    so it still outranks any vector failure -- and the wording
                #    is the same, both sites raise `_declined_commit_error`.
                await _commit_graph_or_raise(
                    chunk_entity_relation_graph,
                    f"Relation Edit: `{source_entity}`~`{target_entity}`",
                )

                # 6. Shrink phase: the graph write that justifies dropping these
                #    IDs is durable now, so the row may finally lose them.
                #
                #    Inside the region, and before the vector work, for the two
                #    reasons the entity one was moved. A cancellation
                #    delivered during the commit above is deferred to the END of
                #    this coroutine -- `commit_in_storage_io` finishes the write
                #    and its commit hook first -- and `CancelledError` is a
                #    `BaseException`, so a shrink placed outside would simply
                #    never run and no `except Exception` out there could notice.
                #
                #    A failure here raises `VectorStorageConsistencyError`, the
                #    type this codebase already uses for "a step AFTER a durable
                #    graph update failed" -- its docstring names a chunk-tracking
                #    retirement as one of its two cases, and the rename branch of
                #    `_edit_entity_impl` raises it for exactly this shape. The
                #    edit IS durable, so the message says so; what must not
                #    happen is answering 200 and letting the caller believe the
                #    row matches. Logging alone would be a swallowed failure
                #    (AGENTS.md, *Consistency without transactions*): the residue
                #    may heal at leisure, the failure may not go unreported. It
                #    is also the one residue in this function a retry CANNOT
                #    heal -- the second edit sees an unchanged source_id and
                #    skips the tracking block entirely -- so the operator is the
                #    only recovery path, and a silent 200 guarantees they never
                #    learn to take it. When a cancel is already pending,
                #    `_finish_deferring_cancellation` logs it instead: that is
                #    the one place the failure can still be seen. The residue
                #    itself stays the accepted direction (a row naming IDs the
                #    relation no longer cites); reordering to avoid it would
                #    produce the over-deleting mirror instead.
                if pending_tracking_shrink is not None:
                    try:
                        await relation_chunks_storage.upsert(
                            {
                                tracking_storage_key: {
                                    "chunk_ids": pending_tracking_shrink,
                                    "count": len(pending_tracking_shrink),
                                }
                            }
                        )
                        await _persist_graph_updates(
                            relation_chunks_storage=relation_chunks_storage,
                        )
                    except Exception as e:
                        logger.error(
                            f"Relation Edit: `{source_entity}`~`{target_entity}` is "
                            f"durable, but pruning its chunk tracking row "
                            f"`{tracking_storage_key}` down to "
                            f"{pending_tracking_shrink} failed: {e}"
                        )
                        raise VectorStorageConsistencyError(
                            f"Pruning the chunk tracking row `{tracking_storage_key}` "
                            f"failed after editing relation `{source_entity}`~"
                            f"`{target_entity}`: {e}. The edit itself is durable -- "
                            "the graph carries the new values -- but the row still "
                            "names chunk IDs the edit removed, so it is wider than "
                            "the relation's evidence. No data is lost (a purge "
                            "reading the wider row is more conservative, not less), "
                            "and re-issuing the edit cannot repair it: the second "
                            "run sees an unchanged source_id and skips the tracking "
                            "update. Run lightrag-repair-chunk-tracking to reconcile "
                            "the row. The vector records were not written either, so "
                            "re-issue the edit or run lightrag-rebuild-vdb for those."
                        ) from e

            # One cancellation-deferring region, as in `_edit_entity_impl`: it
            # starts before the commit, because that await is itself where a
            # deferred cancellation reappears, and it ENDS after the tracking is
            # settled, because the narrowing the durable edge now owes its row
            # has to survive a cancel.
            await _finish_deferring_cancellation(
                _commit_graph_and_settle_tracking(),
                f"Relation Edit: `{source_entity}`~`{target_entity}` graph commit "
                "and tracking shrink",
            )

            # 7. The relation's vector record is written only once the graph
            #    state it mirrors is durable AND the tracking is settled. It
            #    used to sit between the edge mutation and the commit, which
            #    made it one more thing that could strand the pending shrink: on
            #    an immediate-write backend `upsert_edge` is already durable
            #    when this runs, so a delete or upsert failure left the edge
            #    narrowed with the row still holding the superset -- and nothing
            #    heals that, because the next edit reads the narrowed source_id
            #    and skips the staging. The reverse exposure is the acceptable
            #    one: vector records a re-issued edit rewrites and
            #    `lightrag-rebuild-vdb` restores.
            # Delete the old relation record from the vector database.
            # Delete both permutations to handle relationships created
            # before normalization.
            rel_ids_to_delete = [
                compute_mdhash_id(source_entity + target_entity, prefix="rel-"),
                compute_mdhash_id(target_entity + source_entity, prefix="rel-"),
            ]
            scoped_vector_ids = {*rel_ids_to_delete, relation_id}
            try:
                try:
                    await relationships_vdb.delete(rel_ids_to_delete)
                    logger.debug(
                        f"Relation Edit: delete vdb for `{source_entity}`~`{target_entity}`"
                    )
                    await relationships_vdb.upsert(relation_data)
                except Exception as e:
                    raise VectorStorageConsistencyError(
                        f"Vector storage write failed for relation `{source_entity}`~"
                        f"`{target_entity}` during relation edit: {e}. The knowledge "
                        "graph was already updated, so it may now be inconsistent with "
                        "the vector storage. No data is lost (the graph is the "
                        "authoritative source). Stop the LightRAG server and run the "
                        "offline rebuild tool (lightrag-rebuild-vdb) to restore "
                        "consistency."
                    ) from e

                # Vector store last: its residue is the rebuildable window this
                # codebase accepts elsewhere, and it is strictly AFTER the tracking
                # is settled inside the region above, so a raising vector callback
                # can no longer strand the staged shrink.
                await _persist_graph_updates(relationships_vdb=relationships_vdb)
            except BaseException:
                _discard_scoped_vector_writes(
                    relationships_vdb,
                    scoped_vector_ids,
                    f"Relation Edit: `{source_entity}`~`{target_entity}`",
                )
                raise

            logger.info(
                f"Relation Edit: `{source_entity}`~`{target_entity}` successfully updated"
            )
            return await get_relation_info(
                chunk_entity_relation_graph,
                relationships_vdb,
                source_entity,
                target_entity,
                include_vector_data=False,
            )
        except Exception as e:
            logger.error(
                f"Error while editing relation from '{source_entity}' to '{target_entity}': {e}"
            )
            raise


async def acreate_entity(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    entity_name: str,
    entity_data: dict[str, Any],
    entity_chunks_storage=None,
    relation_chunks_storage=None,
    *,
    before_create: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Asynchronously create a new entity.

    Creates a new entity in the knowledge graph and adds it to the vector database.
    Replaces entity chunk tracking with the distinct real source IDs supplied
    for this creation, or an explicit empty row when there are none. Historical
    no-source placeholders do not count as evidence.
    Manual creation does not protect the entity or its description from deletion:
    once documents mention it, purging its last real source may delete it entirely.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        entity_name: Name of the new entity
        entity_data: Dictionary containing entity attributes, e.g. {"description": "description", "entity_type": "type"}
        entity_chunks_storage: Optional KV storage for tracking chunks that reference this entity
        relation_chunks_storage: Optional KV storage for tracking chunks that reference relations
        before_create: Optional migration hook, awaited after validation and before writes

    Returns:
        Dictionary containing created entity information

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    _require_non_empty_description(
        entity_data.get("description"), operation="create", object_type="entity"
    )

    # The named-field copy below stops an unknown *key* from reaching storage,
    # but not an unstorable *value* on a known one: a non-scalar `entity_type`
    # reaches `upsert_node` unexamined. Type-check the recognised fields (extra
    # keys stay ignored, as they always were -- see `_sanitize_graph_fields`).
    entity_data = _sanitize_graph_fields(
        entity_data,
        allowed_fields=_ENTITY_DATA_FIELDS,
        object_type="entity",
        reject_unknown=False,
    )

    requested_entity_name = entity_name
    entity_name = _normalize_manual_entity_name(requested_entity_name)
    if not entity_name:
        raise ValueError("Entity name cannot be empty after normalization")

    # Lock both spellings so an existing pre-normalization manual entity cannot
    # race a canonical create and become a semantic duplicate.
    workspace = entities_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
    async with get_storage_keyed_lock(
        sorted({requested_entity_name, entity_name}),
        namespace=namespace,
        enable_logging=False,
    ):
        try:
            if (
                requested_entity_name != entity_name
                and await chunk_entity_relation_graph.has_node(requested_entity_name)
            ):
                raise ValueError(f"Entity '{requested_entity_name}' already exists")

            # Check if the normalized entity already exists.
            existing_node = await chunk_entity_relation_graph.has_node(entity_name)
            if existing_node:
                raise ValueError(f"Entity '{entity_name}' already exists")

            # Prepare node data with defaults if missing
            node_data = {
                "entity_id": entity_name,
                "entity_type": entity_data.get("entity_type", "UNKNOWN"),
                "description": entity_data.get("description", ""),
                "source_id": entity_data.get("source_id", "manual_creation"),
                "file_path": entity_data.get("file_path", "manual_creation"),
                "created_at": int(time.time()),
            }

            # Prepare content for entity. Construct and verify the VDB
            # payload BEFORE the first graph mutation below: if truncation
            # fails (a deterministic, non-retryable content-shape problem
            # that a rebuild would hit identically), nothing has been
            # written yet. The actual VDB I/O call still happens after the
            # graph write below -- only this cheap verification step is
            # front-loaded, so a transient VDB I/O failure still leaves a
            # recoverable (graph updated, VDB stale) window.
            description = node_data.get("description", "")
            source_id = node_data.get("source_id", "")
            entity_type = node_data.get("entity_type", "")
            content = _truncate_vdb_content(
                entity_name + "\n" + description,
                entities_vdb.global_config,
                f"entity:{entity_name}",
            )

            # Calculate entity ID
            entity_id = compute_mdhash_id(entity_name, prefix="ent-")

            # Prepare data for vector database update
            entity_data_for_vdb = {
                entity_id: {
                    "content": content,
                    "entity_name": entity_name,
                    "source_id": source_id,
                    "description": description,
                    "entity_type": entity_type,
                    "file_path": entity_data.get("file_path", "manual_creation"),
                }
            }

            if before_create is not None:
                await before_create()

            # Write and commit the attribution row BEFORE the graph mutation
            # Ordering only the flushes is not enough: an
            # immediate-write backend makes `upsert_node` durable on the spot,
            # and a deferred one leaves the node in the process-wide in-memory
            # graph, where any co-tenant flush publishes it. Both reach the
            # forbidden state -- an entity durable with no row carrying its
            # attribution -- before this function's own flush is even reached.
            # Writing the row first makes the only residue the benign mirror: a
            # row whose node never became durable.
            if entity_chunks_storage is not None:
                source_id = node_data.get("source_id", "")
                chunk_ids = list(
                    dict.fromkeys(
                        cid
                        for cid in source_id.split(GRAPH_FIELD_SEP)
                        if cid and cid not in RELATION_NO_EVIDENCE_SOURCE_IDS
                    )
                )

                # Explicit creation starts new attribution, never inherits an
                # orphan row from a previously deleted object.
                await entity_chunks_storage.upsert(
                    {
                        entity_name: {
                            "chunk_ids": chunk_ids,
                            "count": len(chunk_ids),
                        }
                    }
                )
                await _persist_graph_updates(
                    entity_chunks_storage=entity_chunks_storage,
                )
                logger.info(
                    f"Entity Create: tracked {len(chunk_ids)} chunks for `{entity_name}`"
                )

            # Add entity to knowledge graph
            await chunk_entity_relation_graph.upsert_node(entity_name, node_data)

            # Update vector database
            try:
                await entities_vdb.upsert(entity_data_for_vdb)

                # Save changes
                await _persist_graph_updates(
                    entities_vdb=entities_vdb,
                    relationships_vdb=relationships_vdb,
                    chunk_entity_relation_graph=chunk_entity_relation_graph,
                    context=f"Entity Create: `{entity_name}`",
                )
            except BaseException:
                _discard_scoped_vector_writes(
                    entities_vdb,
                    [entity_id],
                    f"Entity Create: `{entity_name}`",
                )
                raise

            logger.info(f"Entity Create: '{entity_name}' successfully created")
            return await get_entity_info(
                chunk_entity_relation_graph,
                entities_vdb,
                entity_name,
                include_vector_data=False,
            )
        except Exception as e:
            logger.error(f"Error while creating entity '{entity_name}': {e}")
            raise


async def acreate_relation(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    source_entity: str,
    target_entity: str,
    relation_data: dict[str, Any],
    relation_chunks_storage=None,
    *,
    before_create: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Asynchronously create a new relation between entities.

    Creates a new relation (edge) in the knowledge graph and adds it to the vector database.
    Replaces relation chunk tracking with the distinct real source IDs supplied
    for this creation, or an explicit empty row when there are none. Orphan rows
    from a previous relation are never inherited.
    Manual creation does not protect the relation or its description from deletion:
    once documents mention it, purging its last real source may delete it entirely.

    Both endpoints are resolved with :func:`_resolve_manual_entity_name`, so
    the spelling ``acreate_entity`` accepted works here too. Two spellings of
    one node are refused as a self-loop.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        source_entity: Name of the source entity
        target_entity: Name of the target entity
        relation_data: Dictionary containing relation attributes. ``weight``
            defaults to 1.0 and must be at least the number of distinct real
            values in ``source_id``. An omitted ``source_id`` is stored as an
            empty string and permits a non-negative fractional weight.
        relation_chunks_storage: Optional KV storage for tracking chunks that reference this relation
        before_create: Optional migration hook, awaited after validation and before writes

    Returns:
        Dictionary containing created relation information

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    _require_non_empty_description(
        relation_data.get("description"), operation="create", object_type="relation"
    )
    # Cheap early refusal, before the lock: identical strings resolve to one
    # node whatever the graph holds. Two DIFFERENT spellings of one node are
    # caught after resolution below.
    _reject_self_loop_relation(source_entity, target_entity, operation="create")

    # Same reasoning as `acreate_entity`: values of the recognised fields are
    # type-checked, unrecognised keys stay ignored.
    relation_data = _sanitize_graph_fields(
        relation_data,
        allowed_fields=_RELATION_DATA_FIELDS,
        object_type="relation",
        reject_unknown=False,
    )

    requested_source_entity = source_entity
    requested_target_entity = target_entity
    normalized_source_entity = _normalize_manual_entity_name(requested_source_entity)
    normalized_target_entity = _normalize_manual_entity_name(requested_target_entity)

    # Use keyed lock for relation to ensure atomic graph and vector db operations
    workspace = relationships_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
    async with get_storage_keyed_lock(
        _manual_entity_lock_keys(
            (requested_source_entity, normalized_source_entity),
            (requested_target_entity, normalized_target_entity),
        ),
        namespace=namespace,
        enable_logging=False,
    ):
        try:
            # The caller's direction is kept: the graph edge below is written
            # source -> target, only the VDB identity is sorted.
            source_entity = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_source_entity,
                normalized_source_entity,
                role="Source entity",
            )
            target_entity = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_target_entity,
                normalized_target_entity,
                role="Target entity",
            )
            _reject_self_loop_relation(source_entity, target_entity, operation="create")

            # Check if both entities exist
            source_exists = await chunk_entity_relation_graph.has_node(source_entity)
            target_exists = await chunk_entity_relation_graph.has_node(target_entity)

            if not source_exists:
                raise ValueError(f"Source entity '{source_entity}' does not exist")
            if not target_exists:
                raise ValueError(f"Target entity '{target_entity}' does not exist")

            # Check if relation already exists
            existing_edge = await chunk_entity_relation_graph.has_edge(
                source_entity, target_entity
            )
            if existing_edge:
                raise ValueError(
                    f"Relation from '{source_entity}' to '{target_entity}' already exists"
                )

            source_id = relation_data.get("source_id", "")
            weight = validate_relation_weight(
                relation_data.get("weight", 1.0),
                source_id,
                context=f"Relation `{source_entity}`~`{target_entity}`",
            )

            # Prepare edge data with defaults if missing. An omitted source is
            # genuinely source-less; do not synthesize an evidence ID.
            edge_data = {
                "description": relation_data.get("description", ""),
                "keywords": relation_data.get("keywords", ""),
                "source_id": source_id,
                "weight": weight,
                "file_path": relation_data.get("file_path", "manual_creation"),
                "created_at": int(time.time()),
            }

            # Normalize entity order for the VDB record's identity — kept
            # separate from source_entity/target_entity used for the graph
            # edge write below, which must use the caller's original
            # direction.
            vdb_src, vdb_tgt = (
                (target_entity, source_entity)
                if source_entity > target_entity
                else (source_entity, target_entity)
            )

            # Prepare content for embedding
            description = edge_data.get("description", "")
            keywords = edge_data.get("keywords", "")
            source_id = edge_data["source_id"]
            weight = edge_data["weight"]

            # Construct and verify the VDB payload BEFORE the first graph
            # mutation below: if truncation fails (a deterministic,
            # non-retryable content-shape problem), nothing has been
            # written yet. The actual VDB I/O call still happens after the
            # graph write below.
            content = _truncate_vdb_content(
                f"{keywords}\t{vdb_src}\n{vdb_tgt}\n{description}",
                relationships_vdb.global_config,
                f"relation:{vdb_src}-{vdb_tgt}",
            )

            # Calculate relation ID
            relation_id = compute_mdhash_id(vdb_src + vdb_tgt, prefix="rel-")

            # Prepare data for vector database update
            relation_data_for_vdb = {
                relation_id: {
                    "content": content,
                    "src_id": vdb_src,
                    "tgt_id": vdb_tgt,
                    "source_id": source_id,
                    "description": description,
                    "keywords": keywords,
                    "weight": weight,
                    "file_path": relation_data.get("file_path", "manual_creation"),
                }
            }

            if before_create is not None:
                await before_create()

            # Attribution row first, graph second -- see the same staging in
            # `acreate_entity` for why ordering the flushes alone leaves the
            # forbidden state reachable.
            if relation_chunks_storage is not None:
                from .utils import make_relation_chunk_key

                storage_key = make_relation_chunk_key(vdb_src, vdb_tgt)

                source_id = edge_data.get("source_id", "")
                chunk_ids = relation_evidence_source_ids(source_id)

                # Explicit creation starts new attribution, never inherits an
                # orphan row from a previously deleted object.
                await relation_chunks_storage.upsert(
                    {
                        storage_key: {
                            "chunk_ids": chunk_ids,
                            "count": len(chunk_ids),
                        }
                    }
                )
                await _persist_graph_updates(
                    relation_chunks_storage=relation_chunks_storage,
                )
                logger.info(
                    f"Relation Create: tracked {len(chunk_ids)} chunks for `{vdb_src}`~`{vdb_tgt}`"
                )

            # Add relation to knowledge graph
            await chunk_entity_relation_graph.upsert_edge(
                source_entity, target_entity, edge_data
            )

            # Update vector database
            try:
                await relationships_vdb.upsert(relation_data_for_vdb)

                # Save changes
                await _persist_graph_updates(
                    relationships_vdb=relationships_vdb,
                    chunk_entity_relation_graph=chunk_entity_relation_graph,
                    context=f"Relation Create: `{vdb_src}`~`{vdb_tgt}`",
                )
            except BaseException:
                _discard_scoped_vector_writes(
                    relationships_vdb,
                    [relation_id],
                    f"Relation Create: `{vdb_src}`~`{vdb_tgt}`",
                )
                raise

            logger.info(
                f"Relation Create: `{vdb_src}`~`{vdb_tgt}` successfully created"
            )
            return await get_relation_info(
                chunk_entity_relation_graph,
                relationships_vdb,
                vdb_src,
                vdb_tgt,
                include_vector_data=False,
            )
        except Exception as e:
            logger.error(
                f"Error while creating relation from '{source_entity}' to '{target_entity}': {e}"
            )
            raise


async def _merge_entities_impl(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    source_entities: list[str],
    target_entity: str,
    *,
    merge_strategy: dict[str, str] = None,
    target_entity_data: dict[str, Any] = None,
    entity_chunks_storage=None,
    relation_chunks_storage=None,
) -> dict[str, Any]:
    """Internal helper that merges entities without acquiring storage locks.

    This function performs the actual entity merge operations without lock management.
    It should only be called by public APIs that have already acquired necessary locks.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        source_entities: List of source entity names to merge
        target_entity: Name of the target entity after merging
        merge_strategy: Deprecated. Merge strategy for each field (optional)
        target_entity_data: Dictionary of specific values to set for target entity (optional)
        entity_chunks_storage: Optional KV storage for tracking chunks
        relation_chunks_storage: Optional KV storage for tracking relation chunks

    Returns:
        Dictionary containing the merged entity information

    Note:
        Caller must acquire appropriate locks before calling this function.
        All source entities and the target entity should be locked together.
        When redirected relations collapse onto the same endpoint, their
        weight is ``max(input weights, distinct merged evidence sources)``.

    Failure semantics:
        The knowledge graph is the authoritative data source. If a vector
        storage upsert fails after retries (steps 7/8), this function raises
        VectorStorageConsistencyError instead of attempting any rollback: the
        graph already holds the merged state, no data is lost, and the source
        entities have NOT been deleted yet (step 11 is never reached). The
        vector storage may then lag behind the graph; running the offline
        rebuild tool (``lightrag-rebuild-vdb``) restores full consistency.
    """
    # Default merge strategy for entities
    default_entity_merge_strategy = {
        "description": "concatenate",
        "entity_type": "keep_first",
        "source_id": "join_unique",
        "file_path": "join_unique",
    }
    effective_entity_merge_strategy = default_entity_merge_strategy
    if merge_strategy:
        logger.warning(
            "Entity Merge: merge_strategy parameter is deprecated and will be ignored in a future release."
        )
        effective_entity_merge_strategy = {
            **default_entity_merge_strategy,
            **merge_strategy,
        }
    target_entity_data = {} if target_entity_data is None else target_entity_data

    # 1. Check if all source entities exist
    source_entities_data = {}
    for entity_name in source_entities:
        node_exists = await chunk_entity_relation_graph.has_node(entity_name)
        if not node_exists:
            raise ValueError(f"Source entity '{entity_name}' does not exist")
        node_data = await chunk_entity_relation_graph.get_node(entity_name)
        source_entities_data[entity_name] = node_data

    # 2. Check if target entity exists and get its data if it does
    target_exists = await chunk_entity_relation_graph.has_node(target_entity)
    existing_target_entity_data = {}
    if target_exists:
        existing_target_entity_data = await chunk_entity_relation_graph.get_node(
            target_entity
        )

    # 3. Merge entity data. A target listed among the sources is already in
    # source_entities_data; adding it again would concatenate its description
    # twice, doubling it on every such merge.
    target_listed = target_entity in source_entities_data
    merged_entity_data = _merge_attributes(
        list(source_entities_data.values())
        + (
            [existing_target_entity_data] if target_exists and not target_listed else []
        ),
        effective_entity_merge_strategy,
        filter_none_only=False,  # Use entity behavior: filter falsy values
    )

    # Apply any explicitly provided target entity data (overrides merged data)
    for key, value in target_entity_data.items():
        merged_entity_data[key] = value

    # 4. Get all relationships of the source entities and target entity (if exists)
    all_relations = []
    entities_to_collect = source_entities.copy()

    # If target entity exists and not already in source_entities, add it
    if target_exists and target_entity not in source_entities:
        entities_to_collect.append(target_entity)

    # get_node_edges does not say which endpoint comes first: some backends
    # list the queried node first, others (MongoDB, Memgraph, OpenSearch) keep
    # the stored direction. Relations are undirected, so take every incident
    # edge whichever side the entity is on. An edge between two collected
    # entities is listed by both; it always becomes a self-loop and is skipped
    # below, so seen_edges only saves its second get_edge read.
    seen_edges: set[tuple[str, str]] = set()
    for entity_name in entities_to_collect:
        # Get all relationships of the entities
        edges = await chunk_entity_relation_graph.get_node_edges(entity_name)
        if edges:
            for src, tgt in edges:
                edge_key = (src, tgt) if src <= tgt else (tgt, src)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                edge_data = await chunk_entity_relation_graph.get_edge(src, tgt)
                if edge_data is None:
                    # Removed since get_node_edges listed it -- by a document
                    # deletion, whose removal step takes no per-entity lock
                    # (only its rebuild does). Nothing left to redirect, and
                    # its vector and tracking rows are that deletion's to
                    # remove.
                    continue
                all_relations.append((src, tgt, edge_data))

    # 5. Create or update the target entity. A missing target is intentional:
    # spelling-repair merges may consolidate sources into a new canonical name.
    merged_entity_data["entity_id"] = target_entity
    await chunk_entity_relation_graph.upsert_node(target_entity, merged_entity_data)
    target_action = "updated" if target_exists else "created"
    logger.info(f"Entity Merge: {target_action} target '{target_entity}'")

    # 6. Recreate all relations pointing to the target entity in KG
    # Also collect chunk tracking information in the same loop
    relation_updates = {}  # Track relationships that need to be merged
    relations_to_delete = []

    # Initialize chunk tracking variables
    relation_chunk_tracking = {}  # key: storage_key, value: list of chunk_ids
    old_relation_keys_to_delete = []

    for src, tgt, edge_data in all_relations:
        relations_to_delete.append(compute_mdhash_id(src + tgt, prefix="rel-"))
        relations_to_delete.append(compute_mdhash_id(tgt + src, prefix="rel-"))

        # Collect old chunk tracking key for deletion
        if relation_chunks_storage is not None:
            from .utils import make_relation_chunk_key, has_chunk_tracking_row

            old_storage_key = make_relation_chunk_key(src, tgt)
            old_relation_keys_to_delete.append(old_storage_key)

        new_src = target_entity if src in source_entities else src
        new_tgt = target_entity if tgt in source_entities else tgt

        # Skip relationships between source entities to avoid self-loops
        if new_src == new_tgt:
            logger.info(f"Entity Merge: skipping `{src}`~`{tgt}` to avoid self-loop")
            continue

        # Normalize entity order for consistent duplicate detection (undirected relationships)
        normalized_src, normalized_tgt = sorted([new_src, new_tgt])
        relation_key = f"{normalized_src}|{normalized_tgt}"

        # Process chunk tracking for this relation
        if relation_chunks_storage is not None:
            storage_key = make_relation_chunk_key(normalized_src, normalized_tgt)

            # Get chunk_ids from storage for this original relation
            stored = await relation_chunks_storage.get_by_id(old_storage_key)

            # Row presence by schema, consistent with the edit/rename paths —
            # see has_chunk_tracking_row for the authority model. Legacy
            # no-evidence placeholders are dropped so the merged row keeps only
            # real chunk attribution.
            if has_chunk_tracking_row(stored):
                chunk_ids = [
                    cid
                    for cid in stored["chunk_ids"]
                    if cid and cid not in RELATION_NO_EVIDENCE_SOURCE_IDS
                ]
            else:
                # Fallback to source_id from graph
                source_id = edge_data.get("source_id", "")
                chunk_ids = relation_evidence_source_ids(source_id)

            # Accumulate chunk_ids with ordered deduplication
            if storage_key not in relation_chunk_tracking:
                relation_chunk_tracking[storage_key] = []

            existing_chunks = set(relation_chunk_tracking[storage_key])
            for chunk_id in chunk_ids:
                if chunk_id not in existing_chunks:
                    existing_chunks.add(chunk_id)
                    relation_chunk_tracking[storage_key].append(chunk_id)

        if relation_key in relation_updates:
            # Merge relationship data
            existing_data = relation_updates[relation_key]["data"]
            updated_relation = _merge_attributes(
                [existing_data, edge_data],
                {
                    "description": "concatenate",
                    "keywords": "join_unique_comma",
                    "source_id": "join_unique",
                    "file_path": "join_unique",
                    "weight": "max",
                },
                filter_none_only=True,  # Use relation behavior: only filter None
            )
            logger.debug(
                f"Entity Merge: deduplicating relation `{normalized_src}`~`{normalized_tgt}`"
            )
        else:
            updated_relation = edge_data.copy()
            relation_updates[relation_key] = {
                "graph_src": new_src,
                "graph_tgt": new_tgt,
                "norm_src": normalized_src,
                "norm_tgt": normalized_tgt,
                "data": updated_relation,
            }

        # Every distinct real source contributes a baseline evidence count of
        # 1. Apply the floor to the first redirected relation as well as later
        # duplicates so every relation rewritten by the merge repairs legacy
        # undersized weights. The "max" merge strategy still preserves the
        # strongest input boost and FIFO-accumulated weights.
        updated_relation["weight"] = apply_relation_weight_floor(
            updated_relation.get("weight", 1.0),
            updated_relation.get("source_id") or "",
        )
        relation_updates[relation_key]["data"] = updated_relation

    # Apply relationship updates
    logger.info(f"Entity Merge: updating {len(relation_updates)} relations")
    for rel_data in relation_updates.values():
        await chunk_entity_relation_graph.upsert_edge(
            rel_data["graph_src"], rel_data["graph_tgt"], rel_data["data"]
        )
        logger.info(
            f"Entity Merge: updating relation `{rel_data['graph_src']}`~`{rel_data['graph_tgt']}`"
        )

    # Update relation chunk tracking storage. Upsert the migrated rows BEFORE
    # deleting the old keys: on RPC-backed KV storages each call commits
    # independently, so the reverse order opened a crash window in which every
    # migrated relation row was lost — turning curated rows absent and
    # re-arming the stale source_id reseed. A key can be both old and
    # new (relations already attached to an existing target keep their key),
    # so only keys outside the new key set are deleted; deleting them after
    # the upsert would drop the rows just written.
    #
    # Bound before the guard, not inside it: step 11b reads this list
    # unconditionally, and merging entities that carry no incident edges
    # leaves `all_relations` empty. Assigning only in the branch below made
    # that case raise UnboundLocalError AFTER the graph commit had already
    # removed the source entities -- reporting failure for a merge that had
    # in fact landed.
    stale_relation_keys: list[str] = []
    if relation_chunks_storage is not None and all_relations:
        if relation_chunk_tracking:
            updates = {}
            for storage_key, chunk_ids in relation_chunk_tracking.items():
                updates[storage_key] = {
                    "chunk_ids": chunk_ids,
                    "count": len(chunk_ids),
                }

            await relation_chunks_storage.upsert(updates)
            logger.info(
                f"Entity Merge: {len(updates)} relation chunk tracking records updated"
            )

        # Deleted only in step 11b, once the graph state that replaced these
        # keys is durable. Deleting here would retire the authoritative rows of
        # relations that are still on disk -- either because the redirected
        # edges have not been committed yet, or because the source node whose
        # removal takes the old edges with it has not been either.
        stale_relation_keys = [
            key
            for key in dict.fromkeys(old_relation_keys_to_delete)
            if key not in relation_chunk_tracking
        ]

    # The sources that step 11 actually removes, and whose tracking rows step
    # 11b retires once that removal is durable -- never before it: a row retired
    # ahead of the object it describes is the state the purge recovery contract
    # forbids. Bound here, ahead of every consumer, so the retirement never
    # depends on a branch having run -- the shape of the `stale_relation_keys`
    # defect.
    entities_to_remove = [e for e in source_entities if e != target_entity]

    # 9. Merge entity chunk tracking (source entities first, then target entity)
    if entity_chunks_storage is not None:
        from .utils import has_chunk_tracking_row

        all_chunk_id_lists = []
        any_row_present = False

        # Build list of entities to process (source entities first, then target entity)
        entities_to_process = []

        # Add source entities first (excluding target if it's already in source list)
        for entity_name in source_entities:
            if entity_name != target_entity:
                entities_to_process.append(entity_name)

        # Add target entity last (if it exists)
        if target_exists:
            entities_to_process.append(target_entity)

        # Pre-merge node data captured in steps 1-2, BEFORE step 5 overwrote
        # the target node with the merged payload (whose source_id unions
        # every input's contribution and must not be attributed to any single
        # input entity).
        pre_merge_node_data = dict(source_entities_data)
        if target_exists:
            pre_merge_node_data[target_entity] = existing_target_entity_data

        # Process all entities in order with unified logic. Row presence by
        # schema, never list truthiness (see has_chunk_tracking_row) — and
        # decided PER INPUT ENTITY: one entity's curated-empty row asserts
        # only that THAT entity tracks no chunks, never that another input's
        # unknown (absent/malformed) row is empty too. An input without a
        # usable row falls back to its own pre-merge graph source_id, exactly
        # as a single-entity edit would; folding such an input into an
        # authoritative empty target row would silently discard its
        # attribution with no later recovery path (the empty row is
        # authoritative from then on).
        for entity_name in entities_to_process:
            stored = await entity_chunks_storage.get_by_id(entity_name)
            if has_chunk_tracking_row(stored):
                any_row_present = True
                chunk_ids = [cid for cid in stored.get("chunk_ids", []) if cid]
            else:
                node_source_id = (pre_merge_node_data.get(entity_name) or {}).get(
                    "source_id"
                ) or ""
                chunk_ids = [
                    cid for cid in node_source_id.split(GRAPH_FIELD_SEP) if cid
                ]
            if chunk_ids:
                all_chunk_id_lists.append(chunk_ids)

        # Merge chunk_ids with ordered deduplication (preserves order, source entities first)
        merged_chunk_ids = []
        seen = set()
        for chunk_id_list in all_chunk_id_lists:
            for chunk_id in chunk_id_list:
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    merged_chunk_ids.append(chunk_id)

        # Update target entity's chunk tracking BEFORE deleting the source
        # rows: on RPC-backed KV storages each call commits independently, so
        # the reverse order opens a crash window in which the merged
        # attribution exists under no key at all. Write only when at least
        # one input had a usable row: a present row is what licenses an
        # authoritative target row (the source_id fallbacks above only fill
        # in the other inputs' contributions within that write). With no row
        # present the merged attribution is entirely unknown, and the target
        # row stays absent — fabricating one would promote UNKNOWN to
        # authoritative.
        if any_row_present:
            await entity_chunks_storage.upsert(
                {
                    target_entity: {
                        "chunk_ids": merged_chunk_ids,
                        "count": len(merged_chunk_ids),
                    }
                }
            )
            logger.info(
                f"Entity Merge: find {len(merged_chunk_ids)} chunks related to '{target_entity}'"
            )

    # 9b. Make every migrated row durable BEFORE the first commit that publishes
    # the objects they describe. On a deferred KV backend (the default
    # JsonKVStorage) an upsert only touches shared memory, so a commit ahead of
    # this flush publishes new graph objects whose authoritative tracking exists
    # nowhere on disk -- and a process exit in between comes back to a graph
    # that can only fall back to the KEEP-truncated `source_id` a purge misreads.
    #
    # The invariant is stated over EVERY commit in this function, not just the
    # source removal: a graph commit may only publish objects whose tracking
    # rows are already on disk. That is why the tracking construction above was
    # moved ahead of step 8b as well -- covering only the removal commit left
    # the first publication (the merged target and its redirected relations)
    # outside it.
    #
    # Flushing first leaves the opposite residue: rows on disk for objects that
    # do not exist yet, which is dead bookkeeping a retry overwrites -- the same
    # trade f86ef93c settled for the upsert-before-delete ordering.
    try:
        await _persist_graph_updates(
            entity_chunks_storage=entity_chunks_storage,
            relation_chunks_storage=relation_chunks_storage,
        )
    except Exception as e:
        raise VectorStorageConsistencyError(
            f"Persisting the migrated chunk tracking failed while merging into "
            f"'{target_entity}': {e}. Nothing has been published yet -- the "
            "source entities are intact and still carry their chunk tracking, "
            "so no provenance is lost. Retry the merge."
        ) from e

    # 10. Persist the graph and vector storages now — before any source-entity
    # deletion (step 11). Deferred-embedding backends (e.g. nano/faiss) do NOT
    # call the embedder inside upsert(); they embed and persist in
    # index_done_callback, so an embedder outage surfaces only at flush time,
    # outside the upsert try/except above. Flushing here, while the source
    # entities are still intact, keeps the fail-loud guarantee true for those
    # backends: on failure we raise VectorStorageConsistencyError before
    # deleting anything, and the error message ("source entities not deleted")
    # remains accurate. The graph is flushed first so it is the authoritative
    # on-disk source the offline rebuild tool can recover from.
    #
    # Checked, not bare: a declined commit RELOADS the graph from disk and
    # discards the in-memory merge (see _commit_graph_or_raise). Continuing past
    # that would run step 11's node deletions against the reloaded state, so a
    # later successful commit would publish the source entities' removal without
    # the relation redirection that is supposed to preserve them.
    await _commit_graph_or_raise(
        chunk_entity_relation_graph, f"Entity Merge: into '{target_entity}'"
    )
    merge_rel_vdb_ids: set[str] = set()
    merge_ent_vdb_ids: set[str] = set()
    try:
        # 7. Update relationship vector representations
        logger.debug(
            f"Entity Merge: deleting {len(relations_to_delete)} relations from vdb"
        )
        if relations_to_delete:
            merge_rel_vdb_ids.update(relations_to_delete)
            try:
                await safe_vdb_operation_with_exception(
                    operation=lambda ids=relations_to_delete: relationships_vdb.delete(
                        ids
                    ),
                    operation_name="merge_relation_delete",
                    entity_name=target_entity,
                    max_retries=3,
                    retry_delay=0.2,
                )
            except Exception as e:
                raise VectorStorageConsistencyError(
                    f"Vector storage delete of {len(relations_to_delete)} stale relation "
                    f"record(s) failed while merging entities into '{target_entity}': {e}. "
                    "The knowledge graph was updated but the vector storage was not, so they "
                    "may now be inconsistent. No data is lost (the graph is the authoritative "
                    "source and the source entities were not deleted). Stop the LightRAG server "
                    "and run the offline rebuild tool (lightrag-rebuild-vdb) to restore "
                    "consistency."
                ) from e

        for rel_data in relation_updates.values():
            edge_data = rel_data["data"]
            normalized_src = rel_data["norm_src"]
            normalized_tgt = rel_data["norm_tgt"]

            description = edge_data.get("description", "")
            keywords = edge_data.get("keywords", "")
            source_id = edge_data.get("source_id", "")
            weight = float(edge_data.get("weight", 1.0))
            relation_id = compute_mdhash_id(
                normalized_src + normalized_tgt, prefix="rel-"
            )
            merge_rel_vdb_ids.add(relation_id)

            # The graph was already updated above (step 6); a truncation failure
            # here is the same class of "graph updated, VDB payload could not be
            # completed" failure as a VDB-operation failure below, so it gets the
            # same VectorStorageConsistencyError treatment.
            try:
                # Use normalized order for content and relation ID
                content = _truncate_vdb_content(
                    f"{keywords}\t{normalized_src}\n{normalized_tgt}\n{description}",
                    entities_vdb.global_config,
                    f"relation:{normalized_src}-{normalized_tgt}",
                )
                relation_data_for_vdb = {
                    relation_id: {
                        "content": content,
                        "src_id": normalized_src,
                        "tgt_id": normalized_tgt,
                        "source_id": source_id,
                        "description": description,
                        "keywords": keywords,
                        "weight": weight,
                        "file_path": edge_data.get("file_path", ""),
                    }
                }
                await safe_vdb_operation_with_exception(
                    operation=lambda payload=relation_data_for_vdb: (
                        relationships_vdb.upsert(payload)
                    ),
                    operation_name="merge_relation_upsert",
                    entity_name=f"{normalized_src}-{normalized_tgt}",
                    max_retries=3,
                    retry_delay=0.2,
                )
            except Exception as e:
                raise VectorStorageConsistencyError(
                    f"Vector storage upsert failed for relation `{normalized_src}`~`{normalized_tgt}` "
                    f"while merging entities into '{target_entity}': {e}. "
                    "The knowledge graph was updated but the vector storage was not, so they may "
                    "now be inconsistent. No data is lost (the graph is the authoritative source "
                    "and the source entities were not deleted). Stop the LightRAG server and run "
                    "the offline rebuild tool (lightrag-rebuild-vdb) to restore consistency."
                ) from e
            logger.debug(
                f"Entity Merge: updating vdb `{normalized_src}`~`{normalized_tgt}`"
            )

        logger.info(f"Entity Merge: {len(relation_updates)} relations in vdb updated")

        # 8. Update entity vector representation
        description = merged_entity_data.get("description", "")
        source_id = merged_entity_data.get("source_id", "")
        entity_type = merged_entity_data.get("entity_type", "")
        entity_id = compute_mdhash_id(target_entity, prefix="ent-")
        merge_ent_vdb_ids.add(entity_id)

        # The graph was already updated above (step 5); a truncation failure here
        # is the same class of "graph updated, VDB payload could not be
        # completed" failure as a VDB-operation failure below, so it gets the
        # same VectorStorageConsistencyError treatment.
        try:
            content = _truncate_vdb_content(
                target_entity + "\n" + description,
                entities_vdb.global_config,
                f"entity:{target_entity}",
            )
            entity_data_for_vdb = {
                entity_id: {
                    "content": content,
                    "entity_name": target_entity,
                    "source_id": source_id,
                    "description": description,
                    "entity_type": entity_type,
                    "file_path": merged_entity_data.get("file_path", ""),
                }
            }
            await safe_vdb_operation_with_exception(
                operation=lambda payload=entity_data_for_vdb: entities_vdb.upsert(
                    payload
                ),
                operation_name="merge_entity_upsert",
                entity_name=target_entity,
                max_retries=3,
                retry_delay=0.2,
            )
        except Exception as e:
            raise VectorStorageConsistencyError(
                f"Vector storage upsert failed for entity '{target_entity}' during entity merge: {e}. "
                "The knowledge graph was updated but the vector storage was not, so they may "
                "now be inconsistent. No data is lost (the graph is the authoritative source "
                "and the source entities were not deleted). Stop the LightRAG server and run "
                "the offline rebuild tool (lightrag-rebuild-vdb) to restore consistency."
            ) from e
        logger.info(f"Entity Merge: updating vdb `{target_entity}`")

        try:
            await safe_vdb_operation_with_exception(
                operation=relationships_vdb.index_done_callback,
                operation_name="merge_relation_flush",
                entity_name=target_entity,
                max_retries=3,
                retry_delay=0.2,
            )
            await safe_vdb_operation_with_exception(
                operation=entities_vdb.index_done_callback,
                operation_name="merge_entity_flush",
                entity_name=target_entity,
                max_retries=3,
                retry_delay=0.2,
            )
        except Exception as e:
            raise VectorStorageConsistencyError(
                f"Vector storage flush failed after merging entities into '{target_entity}': {e}. "
                "The knowledge graph was updated but the vector storage embeddings could not be "
                "persisted, so they may now be inconsistent. No data is lost (the graph is the "
                "authoritative source and the source entities were not deleted). Stop the LightRAG "
                "server and run the offline rebuild tool (lightrag-rebuild-vdb) to restore consistency."
            ) from e
    except BaseException:
        _discard_scoped_vector_writes(
            relationships_vdb,
            merge_rel_vdb_ids,
            f"Entity Merge: into '{target_entity}'",
        )
        _discard_scoped_vector_writes(
            entities_vdb,
            merge_ent_vdb_ids,
            f"Entity Merge: into '{target_entity}'",
        )
        raise

    # 11. Delete the source entities' vector records, BEFORE the node removals
    # below. On an immediate-write graph backend (Neo4j, Memgraph, MongoDB,
    # PostgreSQL -- their graph `index_done_callback` is a no-op) `delete_node`
    # is durable the moment it returns, so a vector failure after it would exit
    # with the source already gone and its tracking rows unretired. Doing the
    # vector work first leaves the inverse residue -- a live node whose vector
    # record is missing -- which is the rebuildable window this codebase already
    # accepts.
    if target_entity in source_entities:
        logger.warning(
            f"Entity Merge: source entity'{target_entity}' is same as target entity"
        )

    source_vdb_ids: set[str] = set()
    source_removal_committed = False
    try:
        for entity_name in entities_to_remove:
            logger.info(f"Entity Merge: deleting '{entity_name}' from vdb")

            entity_id = compute_mdhash_id(entity_name, prefix="ent-")
            source_vdb_ids.add(entity_id)
            try:
                await safe_vdb_operation_with_exception(
                    operation=lambda eid=entity_id: entities_vdb.delete([eid]),
                    operation_name="merge_source_entity_delete",
                    entity_name=entity_name,
                    max_retries=3,
                    retry_delay=0.2,
                )
            except Exception as e:
                raise VectorStorageConsistencyError(
                    f"Vector storage delete of merged-away source entity '{entity_name}' "
                    f"failed while finalizing the merge into '{target_entity}': {e}. "
                    "The source entities were NOT removed from the knowledge graph (the "
                    "authoritative source) and still carry their chunk tracking, so no "
                    "data is lost and nothing has lost its provenance; retrying the "
                    "merge is safe. Vector records deleted before this failure leave "
                    "those entities with no embedding until the merge is retried or the "
                    "offline rebuild tool (lightrag-rebuild-vdb) is run."
                ) from e
    except BaseException:
        _discard_scoped_vector_writes(
            entities_vdb,
            source_vdb_ids,
            f"Entity Merge: source removal for '{target_entity}'",
        )
        raise

    # 11b. Make the source entities' removal durable, and only then retire the
    # tracking rows they and their old relation keys owned. Same staging as
    # adelete_by_entity, and for the same reason: an authoritative row must
    # never predecease the object it describes, because a later
    # _purge_kg_contributions then falls back to the KEEP-truncated graph
    # source_id and can conclude "no remaining sources".
    #
    # The upserts above deliberately stay BEFORE this commit -- that ordering is
    # f86ef93c's fix for the opposite failure, where the row existed
    # under neither key. An orphaned new-key row is dead bookkeeping and is
    # overwritten by a retry; a row that is absent while its object lives is the
    # bug. Both invariants hold with the upserts before the commit and the
    # deletes after it.
    async def _commit_source_removal_and_retire_tracking() -> None:
        nonlocal source_removal_committed
        # The node removals belong INSIDE the region, not before it: on an
        # immediate-write graph backend they are durable as they run, so a
        # cancellation between them and the commit would strand the tracking
        # rows of objects that are already gone. adelete_by_entity stages its
        # own `delete_node` the same way.
        for entity_name in entities_to_remove:
            logger.info(f"Entity Merge: deleting '{entity_name}' from KG")
            await chunk_entity_relation_graph.delete_node(entity_name)

        try:
            await _commit_graph_or_raise(
                chunk_entity_relation_graph,
                f"Entity Merge: removing sources merged into '{target_entity}'",
            )
        except Exception as e:
            raise VectorStorageConsistencyError(
                f"Persisting the source-entity removal failed while finalizing the merge "
                f"into '{target_entity}': {e}. The merged relations are already on disk, "
                "but the source entities were NOT removed and still carry their chunk "
                "tracking, so nothing has lost its provenance. Retry the merge; it is "
                "idempotent from this state."
            ) from e
        source_removal_committed = True

        # A failure below is raised as VectorStorageConsistencyError, not bare:
        # the merge is already durable at this point, and only that type is
        # re-raised by the `allow_merge` handler in `_edit_entity_impl`.
        # Anything else is folded there into a partial-success summary that
        # answers HTTP 200 with `final_entity` set to the source entity -- a
        # source this commit has just removed. Reporting a landed merge as one
        # that did not happen is worse than the orphan rows themselves.
        if relation_chunks_storage is not None and stale_relation_keys:
            try:
                await relation_chunks_storage.delete(stale_relation_keys)
            except Exception as e:
                logger.error(
                    "Entity Merge: failed to retire relation chunk tracking; "
                    f"these rows are now orphaned: {stale_relation_keys}"
                )
                raise VectorStorageConsistencyError(
                    f"Retiring the relation chunk tracking failed while finalizing "
                    f"the merge into '{target_entity}': {e}. The merge itself is "
                    "durable -- the source entities are removed and their relations "
                    "redirected -- but the tracking rows of the replaced relation "
                    f"keys survive as orphans: {stale_relation_keys}. They describe "
                    "objects that no longer exist and are dead bookkeeping unless "
                    "the same relation endpoints reappear later, at which point "
                    "extraction would read them back as authoritative provenance."
                ) from e
        if entity_chunks_storage is not None and entities_to_remove:
            try:
                await entity_chunks_storage.delete(entities_to_remove)
            except Exception as e:
                logger.error(
                    "Entity Merge: failed to retire entity chunk tracking; "
                    f"these rows are now orphaned: {entities_to_remove}"
                )
                raise VectorStorageConsistencyError(
                    f"Retiring the entity chunk tracking failed while finalizing the "
                    f"merge into '{target_entity}': {e}. The merge itself is durable "
                    "-- the source entities are removed and their relations "
                    "redirected -- but their tracking rows survive as orphans: "
                    f"{entities_to_remove}. They describe entities that no longer "
                    "exist and are dead bookkeeping unless the same names are "
                    "extracted again, at which point extraction would read them back "
                    "as authoritative provenance."
                ) from e

        # Flushed inside the region, not after it: on a deferred KV backend the
        # deletes above only touch memory, so a cancellation delivered between
        # them and this flush would leave the retired rows on disk -- exactly
        # the orphan the region exists to prevent.
        try:
            await _persist_graph_updates(
                entity_chunks_storage=entity_chunks_storage,
                relation_chunks_storage=relation_chunks_storage,
            )
        except Exception as e:
            raise VectorStorageConsistencyError(
                f"Persisting the retired chunk tracking failed while finalizing the "
                f"merge into '{target_entity}': {e}. The merge has been applied to the "
                "knowledge graph (the authoritative source) and the source entities "
                "were removed, but their chunk tracking rows may survive as orphans. "
                "No data is lost; the stale rows are dead bookkeeping."
            ) from e

    # The source removal, its durable commit and the tracking retirement are one
    # cancellation-deferring region, for the same reason as adelete_by_entity:
    # once the commit lands, the tracking rows describe objects that no longer
    # exist, and a cancellation delivered mid-cleanup would strand them. The
    # commit await is itself where a deferred cancellation reappears, so the
    # region has to start before it -- protecting only the deletes would mean
    # never reaching them.
    try:
        await _finish_deferring_cancellation(
            _commit_source_removal_and_retire_tracking(),
            f"Entity Merge: source removal and tracking cleanup for '{target_entity}'",
        )
    except BaseException:
        if not source_removal_committed:
            _discard_scoped_vector_writes(
                entities_vdb,
                source_vdb_ids,
                f"Entity Merge: source removal for '{target_entity}'",
            )
        raise

    # 12. Save the vector storages. The graph is already committed above, so
    # flushing it again here would rewrite the whole file for nothing.
    try:
        try:
            await _persist_graph_updates(
                entities_vdb=entities_vdb,
                relationships_vdb=relationships_vdb,
            )
        except Exception as e:
            raise VectorStorageConsistencyError(
                f"Persisting the merged state failed while finalizing the merge into "
                f"'{target_entity}': {e}. The merge has been applied to the knowledge graph "
                "(the authoritative source) and the source entities were removed, but the "
                "vector storage may not be fully persisted, so they may now be "
                "inconsistent. No data is lost. Stop the LightRAG server and run the "
                "offline rebuild tool (lightrag-rebuild-vdb) to restore consistency."
            ) from e
    except BaseException:
        _discard_scoped_vector_writes(
            entities_vdb,
            source_vdb_ids,
            f"Entity Merge: into '{target_entity}'",
        )
        raise

    logger.info(
        f"Entity Merge: successfully merged {len(source_entities)} entities into '{target_entity}'"
    )
    return await get_entity_info(
        chunk_entity_relation_graph,
        entities_vdb,
        target_entity,
        include_vector_data=False,
    )


async def amerge_entities(
    chunk_entity_relation_graph,
    entities_vdb,
    relationships_vdb,
    source_entities: list[str],
    target_entity: str,
    merge_strategy: dict[str, str] = None,
    target_entity_data: dict[str, Any] = None,
    entity_chunks_storage=None,
    relation_chunks_storage=None,
) -> dict[str, Any]:
    """Asynchronously merge multiple entities into one entity.

    Merges multiple source entities into a target entity, handling all relationships,
    and updating both the knowledge graph and vector database.
    Also merges chunk tracking information from entity_chunks_storage and relation_chunks_storage.

    Args:
        chunk_entity_relation_graph: Graph storage instance
        entities_vdb: Vector database storage for entities
        relationships_vdb: Vector database storage for relationships
        source_entities: List of source entity names to merge. Each must be
            the STORED name: sources are removed by the merge, so they are not
            resolved to a normalized spelling, and a retry of a merge that
            failed after removing them cannot reach a different entity. A
            spelling whose normalized form is stored is refused with that form
            named in the error.
        target_entity: Name of the target entity after merging. Resolved like
            the other manual names: an exact stored name wins, otherwise the
            normalized name, created if absent.
        merge_strategy: Deprecated (Each field uses its own default strategy). If provided,
            customizations are applied but a warning is logged.
        target_entity_data: Dictionary of specific values to set for the target entity,
            overriding any merged values, e.g. {"description": "custom description", "entity_type": "PERSON"}
        entity_chunks_storage: Optional KV storage for tracking chunks that reference entities
        relation_chunks_storage: Optional KV storage for tracking chunks that reference relations

    Returns:
        Dictionary containing the merged entity information

    Concurrency: the public ``LightRAG`` method that calls this runs it inside
    ``LightRAG._admin_write_gate``. Where ``LightRAG._admin_write_gate_required()``
    holds (``NetworkXStorage``, or tracking on ``OpenSearchKVStorage``) the gate
    serializes admin writes against each other (a workspace-wide admin lock the
    second caller WAITS on, refused with 409 only after
    ``ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT``) and against the document pipeline (the
    ``busy`` reservation: a pipeline start is deferred until this write
    commits, a running pipeline refuses this write with 409), and a hold longer
    than ``admin_write_max_hold_seconds`` fails the operation (500) and
    releases both. Elsewhere a rename, a merge and an entity deletion take the
    admin lock alone. The gate is taken BEFORE the per-entity keyed locks below
    and must not be re-acquired here. See ``docs/ProgramingWithCore.md`` for
    the accepted residue.
    """
    if not source_entities:
        raise ValueError("At least one source entity is required for merge")

    # `_merge_entities_impl` copies these keys onto the merged node verbatim
    # (`merged_entity_data[key] = value`), which is the same wholesale merge the
    # edit paths do. Not reachable from the HTTP route today -- the merge
    # endpoint does not pass it -- but it is part of the public Python API.
    if target_entity_data:
        target_entity_data = _sanitize_graph_fields(
            target_entity_data,
            allowed_fields=_ENTITY_DATA_FIELDS,
            object_type="entity",
            reject_unknown=True,
        )

    requested_source_entities = list(source_entities)
    normalized_source_entities = [
        _normalize_manual_entity_name(entity_name)
        for entity_name in requested_source_entities
    ]
    requested_target_entity = target_entity
    normalized_target_entity = _normalize_manual_entity_name(requested_target_entity)

    # Lock every exact/canonical candidate before resolving legacy keys. This
    # shares the extraction pipeline's canonical locks while preserving access
    # to historical manually-created names.
    lock_keys = _manual_entity_lock_keys(
        *zip(requested_source_entities, normalized_source_entities, strict=True),
        (requested_target_entity, normalized_target_entity),
    )

    workspace = entities_vdb.global_config.get("workspace", "")
    namespace = f"{workspace}:GraphDB" if workspace else "GraphDB"
    async with get_storage_keyed_lock(
        lock_keys, namespace=namespace, enable_logging=False
    ):
        try:
            # Sources are removed by the merge, so they are matched exactly,
            # never resolved -- see `_require_stored_entity_name`.
            resolved_source_entities: list[str] = []
            seen_source_entities: set[str] = set()
            for requested_name, normalized_name in zip(
                requested_source_entities,
                normalized_source_entities,
                strict=True,
            ):
                await _require_stored_entity_name(
                    chunk_entity_relation_graph,
                    requested_name,
                    normalized_name,
                    role="Source entity",
                    operation="Merge",
                )

                # A source listed twice is merged once, so relations, vectors
                # and deletion are not processed repeatedly.
                if requested_name not in seen_source_entities:
                    seen_source_entities.add(requested_name)
                    resolved_source_entities.append(requested_name)

            target_entity = await _resolve_manual_entity_name(
                chunk_entity_relation_graph,
                requested_target_entity,
                normalized_target_entity,
                role="Target entity",
            )

            return await _merge_entities_impl(
                chunk_entity_relation_graph,
                entities_vdb,
                relationships_vdb,
                resolved_source_entities,
                target_entity,
                merge_strategy=merge_strategy,
                target_entity_data=target_entity_data,
                entity_chunks_storage=entity_chunks_storage,
                relation_chunks_storage=relation_chunks_storage,
            )
        except Exception as e:
            logger.error(f"Error merging entities: {e}")
            raise


def _merge_attributes(
    data_list: list[dict[str, Any]],
    merge_strategy: dict[str, str],
    filter_none_only: bool = False,
) -> dict[str, Any]:
    """Merge attributes from multiple entities or relationships.

    This unified function handles merging of both entity and relationship attributes,
    applying different merge strategies per field.

    Args:
        data_list: List of dictionaries containing entity or relationship data
        merge_strategy: Merge strategy for each field. Supported strategies:
            - "concatenate": Join all values with GRAPH_FIELD_SEP
            - "keep_first": Keep the first non-empty value
            - "keep_last": Keep the last non-empty value
            - "join_unique": Join unique items separated by GRAPH_FIELD_SEP
            - "join_unique_comma": Join unique items separated by comma and space
            - "max": Keep the maximum numeric value (for numeric fields)
        filter_none_only: If True, only filter None values (keep empty strings, 0, etc.).
            If False, filter all falsy values. Default is False for backward compatibility.

    Returns:
        Dictionary containing merged data
    """
    merged_data = {}

    # Collect all possible keys
    all_keys = set()
    for data in data_list:
        all_keys.update(data.keys())

    # Merge values for each key
    for key in all_keys:
        # Get all values for this key based on filtering mode
        if filter_none_only:
            values = [data.get(key) for data in data_list if data.get(key) is not None]
        else:
            values = [data.get(key) for data in data_list if data.get(key)]

        if not values:
            continue

        # Merge values according to strategy
        strategy = merge_strategy.get(key, "keep_first")

        if strategy == "concatenate":
            # Convert all values to strings and join with GRAPH_FIELD_SEP
            merged_data[key] = GRAPH_FIELD_SEP.join(str(v) for v in values)
        elif strategy == "keep_first":
            merged_data[key] = values[0]
        elif strategy == "keep_last":
            merged_data[key] = values[-1]
        elif strategy == "join_unique":
            # Handle fields separated by GRAPH_FIELD_SEP.
            # Deduplicate while preserving first-seen order. Both fields merged
            # with this strategy are truncated POSITIONALLY downstream (FIFO
            # keeps the tail, IGNORE_NEW/KEEP the head), so the order decides
            # what survives: apply_source_ids_limit() for source_id, and the
            # max_file_paths cap in _merge_nodes_then_upsert() /
            # _merge_edges_then_upsert() for file_path -- which has no
            # chunk-tracking row to restore an order from, so this string is the
            # only one it ever has. A set here made both caps drop arbitrary
            # entries, and differently in every process.
            unique_items = []
            for value in values:
                unique_items.extend(str(value).split(GRAPH_FIELD_SEP))
            merged_data[key] = GRAPH_FIELD_SEP.join(dict.fromkeys(unique_items))
        elif strategy == "join_unique_comma":
            # Handle fields separated by comma, join unique items with comma
            unique_items = set()
            for value in values:
                items = str(value).split(",")
                unique_items.update(item.strip() for item in items if item.strip())
            merged_data[key] = ",".join(sorted(unique_items))
        elif strategy == "max":
            # For numeric fields like weight
            try:
                merged_data[key] = max(float(v) for v in values)
            except (ValueError, TypeError):
                # Fallback to first value if conversion fails
                merged_data[key] = values[0]
        else:
            # Default strategy: keep first value
            merged_data[key] = values[0]

    return merged_data


async def get_entity_info(
    chunk_entity_relation_graph,
    entities_vdb,
    entity_name: str,
    include_vector_data: bool = False,
) -> dict[str, str | None | dict[str, str]]:
    """Get detailed information of an entity.

    ``entity_name`` is resolved with :func:`resolve_entity_name_for_lookup`;
    the returned ``entity_name`` is the stored identifier.
    """
    entity_name = await resolve_entity_name_for_lookup(
        chunk_entity_relation_graph, entity_name
    )

    # Get information from the graph
    node_data = await chunk_entity_relation_graph.get_node(entity_name)
    source_id = node_data.get("source_id") if node_data else None

    result: dict[str, str | None | dict[str, str]] = {
        "entity_name": entity_name,
        "source_id": source_id,
        "graph_data": node_data,
    }

    # Optional: Get vector database information
    if include_vector_data:
        entity_id = compute_mdhash_id(entity_name, prefix="ent-")
        vector_data = await entities_vdb.get_by_id(entity_id)
        result["vector_data"] = vector_data

    return result


async def get_relation_info(
    chunk_entity_relation_graph,
    relationships_vdb,
    src_entity: str,
    tgt_entity: str,
    include_vector_data: bool = False,
) -> dict[str, str | None | dict[str, str]]:
    """
    Get detailed information of a relationship between two entities.
    Relationship is unidirectional, swap src_entity and tgt_entity does not change the relationship.

    Args:
        src_entity: Source entity name
        tgt_entity: Target entity name
        include_vector_data: Whether to include vector database information

    Both names are resolved with :func:`resolve_entity_name_for_lookup`; the
    returned ``src_entity`` / ``tgt_entity`` are the stored identifiers.

    Returns:
        Dictionary containing relationship information
    """
    src_entity = await resolve_entity_name_for_lookup(
        chunk_entity_relation_graph, src_entity
    )
    tgt_entity = await resolve_entity_name_for_lookup(
        chunk_entity_relation_graph, tgt_entity
    )

    # Get information from the graph
    edge_data = await chunk_entity_relation_graph.get_edge(src_entity, tgt_entity)
    source_id = edge_data.get("source_id") if edge_data else None

    result: dict[str, str | None | dict[str, str]] = {
        "src_entity": src_entity,
        "tgt_entity": tgt_entity,
        "source_id": source_id,
        "graph_data": edge_data,
    }

    # Optional: Get vector database information
    if include_vector_data:
        vector_data = None
        for rel_id in make_relation_vdb_ids(src_entity, tgt_entity):
            vector_data = await relationships_vdb.get_by_id(rel_id)
            if vector_data is not None:
                break
        result["vector_data"] = vector_data

    return result


# A preview lists every name the document's anchors carry, so it is bounded
# by the anchor counts, checked before any graph read. Objects are read and
# classified in batches; only names are kept between batches.
DOCUMENT_GRAPH_MAX_OBJECTS = 100_000
DOCUMENT_GRAPH_BATCH_SIZE = 1000


def _document_object_is_exclusive(
    tracking_row: Any, graph_data: dict[str, Any], doc_chunk_ids: set[str]
) -> bool:
    """Whether the object loses all its own sources before endpoint checks.

    Mirrors step 2 of ``LightRAG._purge_kg_contributions`` on purpose: a
    non-empty tracking row, else the graph ``source_id`` (so an empty row
    falls back too), empty ids dropped and nothing else; a source that
    survives the subtraction, a ``manual_creation`` / ``UNKNOWN`` placeholder
    included, keeps the object, and so does having no source at all.
    """
    sources: Any = None
    if isinstance(tracking_row, dict) and tracking_row:
        sources = tracking_row.get("chunk_ids")
    if not (isinstance(sources, list) and any(sources)):
        source_id = graph_data.get("source_id")
        sources = source_id.split(GRAPH_FIELD_SEP) if source_id else []
    found = False
    for chunk_id in sources:
        if not chunk_id:
            continue
        if chunk_id not in doc_chunk_ids:
            return False
        found = True
    return found


def _anchor_list(row: Any, key: str) -> list | None:
    if isinstance(row, dict) and isinstance(row.get(key), list):
        return row[key]
    return None


async def get_document_graph(
    *,
    surviving_endpoint_chunks: Callable[
        [set[str], set[str]], Awaitable[dict[str, list[str]]]
    ],
    doc_id: str,
    doc_status_storage: DocStatusStorage,
    full_entities_storage: BaseKVStorage,
    full_relations_storage: BaseKVStorage,
    entity_chunks_storage: BaseKVStorage,
    relation_chunks_storage: BaseKVStorage,
    chunk_entity_relation_graph: BaseGraphStorage,
) -> DocumentGraph | None:
    """Build the :class:`~lightrag.types.DocumentGraph` of one document.

    Read-only, and a point-in-time snapshot: nothing is locked against a
    running pipeline. Names come from the document's ``full_entities`` /
    ``full_relations`` rows (relation endpoints included); each is read from
    the graph and classified as deletion would. Edges the rows do not name
    but deletion removes with an endpoint are listed separately. Returns
    ``None`` when ``doc_status`` does not know ``doc_id``.

    Raises:
        DocumentGraphTooLargeError: the anchors name more than
            ``DOCUMENT_GRAPH_MAX_OBJECTS`` objects (raised before any graph
            read), or do once the edges removed with an endpoint are added.
    """
    from .exceptions import DocumentGraphTooLargeError
    from .types import DocumentGraph
    from .utils import make_relation_chunk_key

    status_row = await doc_status_storage.get_by_id(doc_id)
    if status_row is None:
        return None

    status = status_row.get("status")
    status = getattr(status, "value", status)
    file_path = status_row.get("file_path")
    chunks_list = status_row.get("chunks_list")
    doc_chunk_ids = (
        {chunk_id for chunk_id in chunks_list if isinstance(chunk_id, str)}
        if isinstance(chunks_list, list)
        else set()
    )

    entity_row, relation_row = await asyncio.gather(
        full_entities_storage.get_by_id(doc_id),
        full_relations_storage.get_by_id(doc_id),
    )
    raw_names = _anchor_list(entity_row, "entity_names")
    raw_pairs = _anchor_list(relation_row, "relation_pairs")

    relation_pairs: list[tuple[str, str]] = []
    seen_pair_keys: set[tuple[str, str]] = set()
    for pair in raw_pairs or []:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(part, str) and part for part in pair)
        ):
            # A self-loop pair is kept: migration preserves a legacy one, and
            # deletion classifies it like any other relation.
            continue
        key = tuple(sorted(pair))
        if key in seen_pair_keys:
            continue
        seen_pair_keys.add(key)
        relation_pairs.append((pair[0], pair[1]))
    # A relation's endpoints are candidates of the document even when an old
    # row left them out of entity_names, as they are for deletion.
    entity_names = sorted(
        {name for name in raw_names or [] if isinstance(name, str) and name}
        | {name for pair in relation_pairs for name in pair}
    )

    if len(entity_names) + len(relation_pairs) > DOCUMENT_GRAPH_MAX_OBJECTS:
        raise DocumentGraphTooLargeError(
            len(entity_names), len(relation_pairs), DOCUMENT_GRAPH_MAX_OBJECTS
        )

    classify = bool(doc_chunk_ids)
    exclusive_entities: list[str] = []
    shared_entities: list[str] = []
    missing_entities: list[str] = []
    for start in range(0, len(entity_names), DOCUMENT_GRAPH_BATCH_SIZE):
        batch = entity_names[start : start + DOCUMENT_GRAPH_BATCH_SIZE]
        nodes_data, rows = await asyncio.gather(
            chunk_entity_relation_graph.get_nodes_batch(batch),
            entity_chunks_storage.get_by_ids(batch)
            if classify
            else asyncio.sleep(0, result=[None] * len(batch)),
        )
        for name, row in zip(batch, rows):
            node = nodes_data.get(name)
            # An empty record is a stored node (a bare endpoint some backends
            # create); deletion skips it and keeps it, like one without
            # entity_id.
            if node is None:
                missing_entities.append(name)
                continue
            if classify:
                # Deletion skips a node without entity_id: it is kept.
                if node.get("entity_id") and _document_object_is_exclusive(
                    row, node, doc_chunk_ids
                ):
                    exclusive_entities.append(name)
                else:
                    shared_entities.append(name)

    # An edge with a live chunk outside this document can keep an endpoint
    # even when the entity's own tracking row has lost that chunk.
    removed_names = set(exclusive_entities)
    for start in range(0, len(exclusive_entities), DOCUMENT_GRAPH_BATCH_SIZE):
        batch = exclusive_entities[start : start + DOCUMENT_GRAPH_BATCH_SIZE]
        rescued = await surviving_endpoint_chunks(set(batch), doc_chunk_ids)
        removed_names.difference_update(rescued)
        shared_entities.extend(rescued)
    exclusive_entities = sorted(removed_names)
    shared_entities.sort()

    # Deletion removes every edge of an entity it removes, including edges the
    # anchors never named (hand-made relations). Only their names are kept.
    anchored_pair_keys = {tuple(sorted(pair)) for pair in relation_pairs}
    endpoint_pair_keys: set[tuple[str, str]] = set()
    for start in range(0, len(exclusive_entities), DOCUMENT_GRAPH_BATCH_SIZE):
        batch = exclusive_entities[start : start + DOCUMENT_GRAPH_BATCH_SIZE]
        incident = await chunk_entity_relation_graph.get_nodes_edges_batch(batch)
        for edges in incident.values():
            for src, tgt in edges or []:
                key = tuple(sorted((src, tgt)))
                if key not in anchored_pair_keys:
                    endpoint_pair_keys.add(key)
        object_count = len(entity_names) + len(relation_pairs) + len(endpoint_pair_keys)
        if object_count > DOCUMENT_GRAPH_MAX_OBJECTS:
            raise DocumentGraphTooLargeError(
                len(entity_names),
                len(relation_pairs) + len(endpoint_pair_keys),
                DOCUMENT_GRAPH_MAX_OBJECTS,
            )

    exclusive_relations: list[list[str]] = []
    shared_relations: list[list[str]] = []
    missing_relations: list[list[str]] = []
    # Every anchored pair is read, as deletion reads it: a legacy edge can
    # outlive an endpoint node on some backends.
    for start in range(0, len(relation_pairs), DOCUMENT_GRAPH_BATCH_SIZE):
        batch_pairs = relation_pairs[start : start + DOCUMENT_GRAPH_BATCH_SIZE]
        edges_data, rows = await asyncio.gather(
            chunk_entity_relation_graph.get_edges_batch(
                [{"src": src, "tgt": tgt} for src, tgt in batch_pairs]
            ),
            relation_chunks_storage.get_by_ids(
                [make_relation_chunk_key(src, tgt) for src, tgt in batch_pairs]
            )
            if classify
            else asyncio.sleep(0, result=[None] * len(batch_pairs)),
        )
        for pair, row in zip(batch_pairs, rows):
            edge = edges_data.get(pair)
            if edge is None:
                missing_relations.append(list(pair))
                continue
            if not classify:
                continue
            # Removing either endpoint also removes the edge, regardless of sources.
            if removed_names.intersection(pair) or (
                "source_id" in edge
                and _document_object_is_exclusive(row, edge, doc_chunk_ids)
            ):
                exclusive_relations.append(list(pair))
            else:
                shared_relations.append(list(pair))

    return DocumentGraph(
        doc_id=doc_id,
        file_path=file_path if isinstance(file_path, str) else None,
        status=str(status) if status is not None else None,
        anchors_found=raw_names is not None or raw_pairs is not None,
        exclusive_entities=exclusive_entities if classify else None,
        shared_entities=shared_entities if classify else None,
        exclusive_relations=sorted(exclusive_relations) if classify else None,
        shared_relations=sorted(shared_relations) if classify else None,
        removed_with_endpoint_relations=(
            [list(key) for key in sorted(endpoint_pair_keys)] if classify else None
        ),
        missing_entities=missing_entities,
        missing_relations=sorted(missing_relations),
    )
