# Purge Recovery Contract

Read this before changing `_purge_kg_contributions`, `adelete_by_doc_id`, `merge_nodes_and_edges` Phase 0 anchors, the `kg_write_state` / `kg_purge` doc-status metadata, the metadata carry-over whitelists in `lightrag/utils_pipeline.py`, `compute_incremental_chunk_ids`, the cache write ordering in `use_llm_func_with_cache` / `update_chunk_cache_list`, what `normalize_entity_name` produces (see [Entity name normalization changes](#entity-name-normalization-changes)), or how the deletion rebuild reads its evidence (see [Deletion rebuild evidence](#deletion-rebuild-evidence)). Summary in [AGENTS.md](../../AGENTS.md#purge-recovery-contract).

The KG is shared across documents, so "what did this document contribute?" can only be answered from the per-document **write-ahead recovery anchors** (`full_entities` / `full_relations`, written and flushed in `merge_nodes_and_edges` Phase 0 *before* the first graph mutation). The reverse lookup — graph `source_id` → `text_chunks` → `full_doc_id` — is not a fallback, because purge deletes those chunks.

The governing invariant is narrower than "every purge needs a proof":

> **A purge must never delete something that CARRIES attribution — a chunk row or an anchor row that names objects — and leave those objects behind.** An operation that removes no such carrier cannot strand anything and needs no proof.

`_purge_kg_contributions` therefore **fails closed** (`RecoveryAnchorMissingError`, surfaced as HTTP 409, nothing deleted) when it would remove a carrier without one of these proofs. Treating absent anchors as an empty candidate list was the silent-skip defect this contract exists for: graph cleanup was skipped while the chunks went anyway, stranding unattributable entities that `audit_kg_integrity` can only report as unrecoverable orphans.

| Proof | Established by |
|---|---|
| `anchors` | Both anchor ROWS present and structurally usable. **Row presence is the test, never list truthiness** — an empty row is a document that extracted no entities, and conflating the two is the original bug. So only a writer that knows the document's whole candidate set may create a row (a create's Phase 0 and its resume, `kg_integrity_repair`, and a patch of a base still marked `pre_graph`, which owns nothing in the graph: left without rows, its deletion would take the `pre_graph` proof and skip the patch's objects. Accepted residue: the patch does not advance `kg_write_state`, so the stale `pre_graph` misleads a deletion only if those rows are later lost, since the `anchors` proof is checked first); a custom-chunk patch, its commit and its scan rollback only extend a usable row (`_union_doc_recovery_anchors(allow_create=False)`), because a row built from the patch candidates alone would pass this test while missing the base document's objects. A missing row stays missing and deletion keeps failing closed. |
| `pre_graph` | `doc_status.metadata.kg_write_state`. Stamped `pre_graph` at enqueue so every pre-merge failure state inherits it by carry-over; advanced to `graph_mutation_started` only by `merge_nodes_and_edges`' `on_anchors_durable` hook. **Monotonic** — nothing writes it back, because re-stamping `pre_graph` on reprocess would let the resume purge skip and orphan the previous run's contributions. Absent means UNKNOWN (a row enqueued before the marker existed), which fails closed. |
| `journal` | `doc_status.metadata.kg_purge` at a phase past `prepared`, i.e. a previous attempt got far enough to have deleted the anchors itself. |
| `empty_scope` | No chunks AND no anchor row that names anything — so the delete removes no carrier at all and the invariant is satisfied outright. This is what lets a row enqueued before the marker existed, still holding no chunks, be deleted directly (no scan, no audit). |

**`kg_write_state` must never be inferred.** `pre_graph` asserts "this document never touched the graph", which licenses deleting its chunks while *skipping the graph* — sound only because the marker is written once, at enqueue, when it is necessarily true and the document has no history to misread. A backfill keying off a momentarily-empty `chunks_list` would stamp a document that does own graph objects, and because the stamp is durable the damage lands later, when the chunks reappear: chunks deleted, graph skipped, the original silent-skip defect reproduced exactly. `empty_scope` is safe where such a backfill is not, because it is re-evaluated against live state on every call and grants nothing beyond that call. `tests/pipeline/test_purge_fail_closed.py::test_a_false_pre_graph_marker_would_reproduce_the_original_defect` pins the cost.

Anchor-driven whole-document purge is **journaled and resumable** through four ordered phases — `prepared` → `derived_committed` → `anchors_pending` → `completed` — keyed by an operation id over the document key plus its chunk SET. The journal is *required by* fail-closed rather than an optimisation: purge's last step deletes the anchors, so without it any later failure would make every retry refuse forever. A resumed purge skips exactly the phases already persisted (so it never re-runs the LLM-cache-backed rebuild); an in-flight journal for a different operation is refused (`KGPurgeOperationConflictError`), while a stale `completed` one is ignored as dead bookkeeping.

Both metadata keys are in the `_DOC_STATUS_METADATA_CARRY_OVER_KEYS` **and** `_DOC_STATUS_METADATA_DIRECTIVE_KEYS` whitelists in `lightrag/utils_pipeline.py`; dropping either at a transition or a FAILED→PENDING reset turns a resumable purge into a permanent refusal. Retiring one requires `doc_status_transition_metadata(..., drop=...)` — passing it via `extra` would persist the value, and omitting it lets carry-over restore it.

### Deferred batch deletion

The document-delete route holds `busy` and `destructive_busy` through staging,
aggregate rebuild, record cleanup and source-file cleanup. Each document is
classified incrementally against current ownership. Cancellation stops staging
new documents; it never classifies against the whole requested batch's chunk set.
An untouched document therefore retains its contributions and original status.

An anchor-backed deferred purge follows the schema-2 branch
`prepared` → `rebuild_pending` → `rebuild_deferred` → `derived_committed` →
`anchors_pending` → `completed`. `rebuild_pending` is flushed after classification
and outright removal, before any chunk deletion. It records an unpaid rebuild
even if the process dies after deleting chunks but before the next checkpoint.
`rebuild_deferred` confirms chunk removal. Both phases retain the document's
`full_entities`, `full_relations`, `full_docs` and `doc_status` records. The nested
`kg_purge.deferred_rebuild` flag survives every checkpoint for that operation;
the existing metadata carry-over rules preserve the containing journal.

`adelete_by_doc_id(..., defer_rebuild=True)` requires an existing destructive
batch reservation and returns `DeletionResult.status == "deferred"` when work
remains. `afinalize_document_deletions` runs inside that reservation. It unions
the retained anchors and unfinished patch candidates, skips graph objects already
removed outright, and resolves remaining sources from live tracking, falling
back to graph provenance only when tracking is absent. Missing chunk rows are
filtered before rebuilding, so stale sources never enter a rebuilt tracking row.
A target whose recorded sources are all dangling is kept untouched in the
graph, vectors and tracking. It is reported as degraded recovery and does not
block document deletion. Staging may already have narrowed its tracking row;
the untouched graph `source_id` can still name deleted documents' chunks, and
its description can retain their contributions until a later rebuild or edit
rewrites the object. This case is not fully sequential-equivalent: tracking
remains authoritative and queries filter missing chunk rows, so the retained
graph provenance is harmless in direction. The report is persisted in
`kg_recovery_warnings` on surviving document owners; when none can be found, it remains in the returned
report and pipeline history. Intentionally source-less objects are preserved.
Tracking and chunk-existence reads are batched across the target set.

There is one `rebuild_knowledge_from_chunks` call for the staged documents, using
`_build_global_config()` and the existing extraction-evidence policy. Only after
its graph/vector/tracking writes are flushed do the journals advance to
`derived_committed`. Cleanup then uses the ordinary per-document delete path.
Deferred document payloads are flushed away before their status rows, leaving
the journal available if payload cleanup fails. Physical source files and
successful-deletion counts wait for finalized results. Rebuild failure records
diagnostics on every affected `DELETING` row and reports those deletions as failed.

A single-document re-delete recognizes either deferred phase from the journal,
finishes chunk removal if necessary, and rebuilds as a batch of one. A failure
after the rebuilt state was flushed but before every checkpoint landed can
repeat a rebuild; it cannot discard its obligation or its recovery anchors.
There is no automatic destructive recovery at startup.

During staging, graph summaries may still describe removed contributions.
Queries filter missing chunk rows, so references to those chunks drop from
context. The writer exclusion bounds this window through finalization; a failed
or interrupted batch leaves its `DELETING` rows visible for explicit retry.

The schema version is informational; readers do not validate it. Before
downgrading to code without the schema-2 phases, complete all pending deletions.
An older reader ignores the unknown phase and performs a non-resuming purge,
which can silently leave stale summaries because it misses the unpaid rebuild.

Callers: `adelete_by_doc_id` (delegates wholly to the primitive; the chunk-less branch runs it too), and the pipeline's resume path `_purge_stale_extraction_if_resuming` (which retires the journal and persists `chunks_list=[]` in one targeted write). Explicit-candidate mode — custom-chunk patch rollback — is neither journaled nor proof-checked, because its own operation journal already names the complete candidate superset; the primitive reads that journal to union in candidates no anchor row can name yet.

A document can legitimately own nothing: `skip_kg` (`process_options` `'!'`) skips extraction and the merge, so no anchor rows are ever written. Post-change those documents carry `pre_graph` and delete normally; older ones have neither proof, and anchor repair has nothing to rebuild from.

The offline remedy for a document with no proof is `audit_kg_integrity(..., apply=True)` (`lightrag/tools/kg_integrity_repair.py`): it rebuilds anchors from surviving chunk provenance, and — because it enumerates the **whole** graph, which the hot paths never do — it can additionally certify that a document appearing nowhere in that scan owns nothing, writing it the empty anchor rows that are the normal proof for such a document (`anchorless_docs` in the report). The same scan certifies one side at a time: a document that owns entities but no relations (or the reverse) and lacks the empty row on that side — v1.4.6 to v1.5.4 wrote an anchor row only when it was non-empty — gets that empty row written beside its real names (an empty list under `missing_relation_anchors` / `missing_entity_anchors`). A row counts as present by the purge's own test, a dict whose name list is a list. Absence is only ever concluded from the completed scan; a document that does own graph objects is repaired with its real names, never blanked.

## Visible deletion recovery

Whole-document deletion passes `stamp_deleting=True` to the purge primitive. Its first journal write persists `DocStatus.DELETING` in the same targeted write as `prepared`, before any destructive mutation. A retry with an existing journal also stamps the status before resuming, which covers journals written by older code and an ingestion purge's journal that a later deletion takes over (`test_retry_with_existing_journal_stamps_deleting`). The stamp refreshes `updated_at` in the same write. Ingestion's stale-extraction reset and explicit-candidate patch rollback leave the flag disabled: their documents remain ingestion work.

After the checkpoint, a failed or interrupted deletion retains `DELETING` and the purge journal. Diagnostic metadata records failures; retrying deletion uses the journal, never the status, to decide what remains. A refusal before a valid recovery proof or a cache-collection failure before the checkpoint leaves the previous status because no destructive purge began. Successful deletion removes the row. There is no transition from `DELETING` back to ingestion.

The status exists because the old behavior was worse than invisible. `adelete_by_doc_id` also accepts PENDING, PROCESSING and FAILED rows, and a failure after the checkpoint used to leave that status in place: PENDING / PROCESSING are auto-resumed and FAILED is manually retryable, so the scheduler could turn a half-finished deletion back into ingestion work. `DELETING` is scheduling-neutral because no scheduler allowlist names it.

Automatic and manual ingestion scheduling exclude this status. Scan leaves its source files and aliases untouched with a warning, while enqueue refuses a matching identity with instructions to re-run deletion. Status counts, pagination, and the WebUI's Deleting filter expose the row so users can select and delete it again. This does not defer rebuilds: each document still uses the existing purge.

**Downgrade:** complete pending deletions before rolling back to a version without `DocStatus.DELETING`; older versions cannot parse rows whose status is `deleting`.

### Deletion status consumer audit

| Consumer | Behavior and regression coverage |
|---|---|
| Automatic ingestion / manual FAILED retry | Positive status allowlists exclude `DELETING`; `tests/pipeline/test_deleting_status.py` drives both scheduling paths against a real row. |
| Scan classification | Checks deletion before source-file/alias classification, keeps both files, records a warning; `test_deleting_keeps_source_and_alias_without_resuming`. |
| Enqueue dedup | Existing ID, canonical source, and content hash remain duplicates; diagnostic asks the user to re-run deletion. `test_failed_delete_remains_visible_and_retry_completes` covers refusal without replacing the original row. |
| Custom-chunk insertion | Refuses `DELETING` before checking a resumable patch journal, so patch recovery cannot overwrite deletion state; `test_custom_chunks_refuse_deleting_row_with_patch_journal` pins the case the generic status check would not reach. |
| Delete entry points | No ingestion-status allowlist; the journal remains authoritative. The lifecycle test deletes the `DELETING` row successfully on retry. |
| Custom-chunk rollback sweep / `audit_kg_integrity` anchorless scan | Enumerate FAILED / PROCESSING and PROCESSED / FAILED, so they skip `DELETING`. The deletion purge already unions the patch journal's candidates, and a `DELETING` row carries a purge journal rather than missing anchors. |
| Clear | Drops namespaces rather than selecting statuses; existing `tests/api/routes/test_clear_documents_*` coverage applies unchanged. |
| Counts and pagination | Enum-derived/default counts and raw grouped status values include deletion. Lifecycle and API pagination tests pin the public projection. |
| PostgreSQL | Public pagination binds `deleting` through the existing `status = ANY($2)` parameter; scheduling pages retain one equality branch per status. `tests/kg/postgres_impl/test_pg_scheduling_pages.py` pins both SQL shapes. No index or schema change. |
| Redis | `_status_value` derives status ZSET keys; the transition test in `tests/kg/redis_impl/test_redis_scheduling_pages.py` checks removal from processed, insertion into deleting, count and page reads. |
| Health scheduling view | `_build_scheduling_status` projects reservation/mailbox fields, not document status buckets; deletion does not become scheduled ingestion. |
| WebUI | Typed status, badge, filter, per-filter page memory and all locale labels; rendered `DocumentManager.test.tsx` verifies badge, selection and filter request. |

The PostgreSQL checks above verify generated SQL, not a live database planner. Backend integration tests can additionally exercise real service indexes.

## Upgraded manifests that share a chunk

The v1.4.16 pipeline identified chunks by content. Two document manifests can name the same row. Whole-document deletion, reprocessing and patch rollback check their candidate IDs before entering the destructive purge. Current ordered pipeline IDs bypass this check. For a legacy-shaped ID, an unverified workspace needs one strict scan of all document statuses, including staged claims. A second owner of a candidate refuses the purge and names the offline repair command (SDK deletion result 409). A complete scan with no shared IDs records verification for the workspace. Other conflicts elsewhere leave the workspace unverified. Verification certifies manifest ownership only. Direct KG imports without manifests have their own key-format compatibility problem.

**OpenSearch deployments.** On versions where OpenSearch scans can accept timed-out or partial-shard responses, a missing claim can falsely certify the workspace and an incomplete graph walk can lose attribution. If an upgraded workspace uses OpenSearch for document status or graph storage, suspend document deletion, reprocessing and patch rollback, and defer the offline repair. Resume only on a version that rejects incomplete responses on every page of the ownership and graph scans. A clean preview on the affected version cannot establish completeness.

**Operator procedure.** Use the same working directory, workspace, storage bindings, embedding model and dimension as the upgraded service. Persistent vector backends use the configured dimension, or resolve the binding default through the server embedding factory when the dimension is unset. Resolving that default requires the same API and provider packages as the service. Graph-only workspaces need no embedding configuration. Stop every server, worker and SDK writer for this workspace, and keep them stopped through a successful apply or resume. Keep a consistent backup of the workspace and its configuration together. Preview the source IDs and their owning documents, then apply:

```shell
python -m lightrag.tools.repair_shared_chunks
python -m lightrag.tools.repair_shared_chunks --apply
```

The tool gives each owner a separate chunk row with its file path and chunk order, copies the stored embedding and carries over the extraction cache references. It expands the corresponding tracking rows, updates the graph and vector metadata, and unions the affected documents' recovery anchors. Graph-only workspaces skip vector operations. Each split ID is a fixed-length ASCII hash that fits the 64-byte Milvus primary key. Normal source caps still apply to the graph. The historical row cannot distinguish the authors of individual facts. If it also records a direct writer, its physical row and attribution survive. The cache list continues to use the regular shared-cache semantics described under [Deletion rebuild evidence](#deletion-rebuild-evidence), including explicit cache deletion.

The chunk order comes from the legacy row for the owner that wrote it last, and from the position in the manifest for every other owner. v1.4.16 compacted a manifest when a document repeated a paragraph, so a manifest position after a repeat can match another chunk's stored order. The order is metadata only.

**Interruption and retry.** Before publishing copies, the tool checkpoints the original shared IDs and their owners in workspace configuration. After a partial manifest switch the live manifests alone can no longer reconstruct that map. During the copy phase old chunks stay available. Once replacement rows, graph references, recovery anchors and manifest switches have been flushed, the retirement checkpoint allows the tool to finish deleting old chunks even if one store already removed them. Rerun the same command with `--apply`; duplicate copies and old rows during repair are recoverable. The final verified marker replaces this temporary map. If an earlier development version wrote an unfinished checkpoint with chunk IDs as object keys, restore its pre-repair backup before using this version; the two versions generate different destination IDs. Restore configuration and business data from the same point in time.

An affected document with any purge journal requires a consistent pre-purge backup. Even a `prepared` journal may outlive a durable graph deletion. Preview and apply both refuse the repair before copying chunks. The tool reports staged patches, missing source data and destination collisions. If an earlier delete already destroyed the evidence, a key migration alone cannot recreate it.

## Chunk tracking authority

**Chunk tracking outranks graph `source_id`.** Within a surviving entity or relation, the `entity_chunks` / `relation_chunks` row is the authoritative chunk list; the graph node's `source_id` is only a truncated view of it (`apply_source_ids_limit`) and may legitimately still name chunks a previous purge already pruned — `_purge_kg_contributions` reads tracking first, falls back to `source_id` only when the row is absent (the legacy anchor backfill `_migrate_entity_relation_data` follows the same order, so the anchors it writes name every tracked object), and its `graph_references_deleted_chunks` branch exists to repair exactly that lag. So code that folds a `source_id` delta back into tracking must append genuine additions only: restoring an ID that is in the graph but not in tracking writes stale attribution into the authoritative store, and a later purge would rebuild or retain KG objects from chunks that no longer exist. `compute_incremental_chunk_ids` carries this rule and `tests/utils/test_compute_incremental_chunk_ids.py` pins it. Genuinely missing attribution is repaired by `audit_kg_integrity`, never by the incremental path.

Relation chunk tracking is the authoritative chunk list, so the no-source placeholders must never be written into it.

A tracking row whose graph object is gone is not repairable one row at a time: `BaseKVStorage` has no enumeration API, so nothing can sweep for it. The operator remedy is the offline `lightrag-repair-chunk-tracking` tool, run only after every writer for the workspace has stopped. It replaces one or both namespaces from current graph keys, retains authoritative rows for live objects (including rename/merge/manual-create results), and supplements them from cached extraction results. It never seeds from graph `source_id`, whose reuse is precisely the provenance downgrade this section forbids. It is ungated, unlike `_migrate_chunk_tracking_storage`, which only fires on an empty namespace. See [ProgramingWithCore.md → Repairing chunk tracking](../ProgramingWithCore.md#repairing-chunk-tracking).

## LLM extraction cache reachability

An extraction cache row (`cache_type="extract"`) stores the prompt that produced it — which embeds the chunk text verbatim — together with the entities and relations extracted from it. Nothing indexes those rows by document: the only thing that ever reaches one again is the owning chunk's `llm_cache_list`. That list is therefore an attribution carrier in the sense of the governing invariant above, and `adelete_by_doc_id(delete_llm_cache=True)` is the promise that rests on it.

> **The reference is always recorded before the row, and committed before the row.**

The row and the reference are two writes with no transaction between them, so the ordering does not remove the intermediate state, it only chooses which one survives. Writing the row first and attaching afterwards left an unreachable row whenever the gap was cut short — a sibling chunk's exception cancelling the task through `extract_entities`' `FIRST_EXCEPTION` wait, a hard kill, or a storage failure inside the attach, which is swallowed and only logged. Attaching first can lose the reference but never the row.

The rule has to hold at **both** layers, because on a deferred KV backend they are not the same event:

| Layer | On an immediate-write backend (PG, Redis, Mongo) | On a deferred one (`JsonKVStorage`, the default, and `OpenSearchKVStorage`) |
|---|---|---|
| write | `update_chunk_cache_list` returns only after the reference is durable, so `save_to_cache` can never outlive it | `upsert` reaches memory only — a shared dict or a pending buffer; the return orders the two writes but proves nothing about disk |
| commit | `index_done_callback` is a cheap no-op | `index_done_callback` is the commit point, so the **commit order is what makes the write order durable** |

The two deferred backends defer differently, and the difference decides which residue applies to which. `JsonKVStorage` keeps a `Manager().dict()` every process shares and publishes the WHOLE namespace on any commit, so another process's commit can carry this one's writes. `OpenSearchKVStorage` keeps a per-process buffer of individual operations and flushes exactly those, so a commit elsewhere carries nothing of this process's — but a single operation can fail on its own, which the snapshot backend has no equivalent of.

That second row is why the commit order is enforced at **every** place the two namespaces are committed together, not just the failure epilogue. A cache commit publishes the WHOLE namespace rather than the row that prompted it, so a commit issued for an unrelated reason — a query finishing, a rollback deleting cache ids — carries whatever extract rows the pipeline has buffered, and is ordered and fenced for exactly that reason:

| Site | Ordering |
|---|---|
| `_flush_storages` (every `_insert_done`) | the pair is chained — `text_chunks`, then `llm_response_cache` — instead of gathered beside each other; every other namespace stays concurrent, so the rule costs one flush of latency, not a serialised commit. A failed chunk flush skips the cache flush. Chaining orders the two commits; the **fence** below is what keeps writers out of the gap between them. |
| `_persist_llm_response_cache_best_effort` — **every** stage boundary: the failure epilogue, the stage-cancellation path, the smart-heading parse commit, and both multimodal ones | commits `text_chunks`, then `llm_response_cache`, and **defers** the second when the first did not land. The ordering lives in this helper rather than in its callers precisely so a stage boundary added later inherits it; callers must not take the fence themselves, since it is not reentrant. It never decides from its own retry: a per-item backend drops a permanently-failed operation before raising, so a second flush of that namespace finds an empty buffer and reports success. It reads `_chunk_reference_commit_failed` instead. |
| `_discard_pending_index_ops` | flushes `text_chunks` **before the loop** — the loop reaches it first and only *drops* its buffer — and skips the cache flush when that did not land, on the same recorded fact rather than on its own retry. Here the cached results are lost rather than deferred, because the buffer is dropped on the next lines. That drop is **upserts-only on both paths** — the cache never takes `drop_pending_index_ops` — and additionally narrowed to the **reference-carrying types** when the references did not land, so the answer rows survive too. See below for why a healthy reference commit is no reason to drop a tombstone. This is one of the sites that ask `has_pending_index_ops()` after a *successful* chunk commit — the shutdown path is the other, and asks twice: the retryable-retention residue below is accepted because the retained operations replay on the next flush, and this path is the one that discards them instead, so here a successful return is not proof. |
| `_query_done` | queries run in the pipeline's process, so this commit publishes whatever extract rows are buffered. Ordered and fenced like the rest; the chunk half never raises, because a query must not fail over a commit it did not ask for, and a DECLINED commit is recorded here too rather than merely skipped once. The extra commit is free only on a snapshot backend, which returns at once when nothing is dirty; `OpenSearchKVStorage` refreshes unconditionally after the flush, so there it costs one refresh round trip on `text_chunks` per query (see the residue below). It is a full ordered pair, so it gates on **its own** chunk commit rather than on the recorded failure, and **retires** that record when both halves land — the record defers sites that commit the cache without committing the references first, and this one just committed them. A worker that only ever serves queries runs no other pair site, so a gate reading the record would return before its own clear and suppress every later query cache commit for the life of the worker after one transient chunk failure. |
| the custom-chunk rollback in `adelete_by_doc_id`'s patch path | flushes `text_chunks` alongside `llm_response_cache` rather than the cache alone, which routes it through the chained pair above. |
| `finalize_storages` | commits the pair **before** the finalize loop, because the loop is not a commit site it can order: it swallows a failure and carries on to the next storage, and several backends flush inside `finalize()`. On `JsonKVStorage` the loop is not even a failure path — `finalize` flushes `*_cache` namespaces and nothing else, so a dirty `text_chunks` would never be written while the cache published in full. That pair runs in **strict** mode, the only caller that does: it withholds the cache when the chunk commit merely RETURNED with operations still buffered, not only when it failed. The gate before the cache's own `finalize` quarantines too, but it cannot be the only check — it runs after the pair, and a row the pair published is already on disk where no quarantine reaches it. Every other caller of the shared helper leaves strict mode off, because there the retained operations replay on the next flush and tightening it would make this ordering stricter than the pipeline's own PROCESSED write, which acknowledges the identical buffered flush. Nothing here raises and the finalize is never skipped: `finalize` also releases the client. |
| `aclear_cache` | holds the fence across the whole `drop`, not just the commit after it: `JsonKVStorage.drop` clears under its namespace lock, releases it, and only then commits, so a writer's pair fits in the gap. The fence only keeps the publish from straddling a writer; what keeps a writer from running at all is the pipeline `busy` reservation `drop` requires its caller to hold. `aclear_cache` states that same contract and does not take the reservation itself — the REST surface reaches it only through `DELETE /documents?clear_llm_cache=true`, inside the destructive reservation, and there is deliberately no endpoint that clears the whole cache without one. |
| `aclear_query_cache` (`DELETE /documents/query_cache`) | deletes only `query` / `keywords` rows, so it takes **no** reservation and runs during ingestion: those rows name no chunk, the pipeline neither writes nor reads them, and on `JsonKVStorage` their keys are disjoint from every key the pipeline writes. Its commit is still a cache commit — it publishes the whole namespace, extract rows the pipeline has buffered included — so it is the same ordered, fenced pair `_query_done` runs, and it is that call. Unlike a query it needs the outcome: a chunk half that raised or declined is reported as a **failure**, because the deletion then lives only in memory and a crash brings the rows back from the file. On `OpenSearchKVStorage` the deletes are buffered tombstones, matching rows in the process's upsert buffer (read **first**, so a row flushed mid-call is still seen by the scan) and on the server, and land with the cache half of the pair; a **retryable** bulk failure keeps them buffered behind a commit that returns normally, so the call asks `has_retained_writes()` afterwards and reports a **failure** when it answers yes: a buffered tombstone is lost with the process, and until it replays every other worker still serves the row. The tombstones stay buffered, and a re-run finishes the job either way. `has_pending_index_ops(include_deletes=True)` is the wrong question here: it answers for every buffered upsert, and concurrent queries keep one there, so the route would report spurious failures. PG, Redis and Mongo delete durably before the pair runs. Under multiple workers on `JsonKVStorage` the pair can straddle the pipeline's write in another process — the residue below, which every cached query served by a non-pipeline worker already produces. A query that retrieved before the call and writes its answer after it leaves that row behind; deleting rows cannot prevent that. It no longer serves a stale answer, because the answer key carries the corpus version ([Query-answer cache and the corpus version](#query-answer-cache-and-the-corpus-version)): the late row is filed under the version the query started from. What the call is for now is reclaiming space and erasing cached text, and it is the remedy when a version write fails. |

Committing the cache alone — which the narrow `_persist_llm_response_cache_best_effort` did on its own — puts a row on disk whose only reference is still in memory, and the next crash strands it: the extract-stage epilogue runs on exactly the sibling-cancellation path this ordering exists for. A deferred cache commit costs a re-run of the LLM; an unreachable row holding document text is permanent.

Dropping matters as much as crashing. `OpenSearchKVStorage._flush_pending_kv_ops` keeps only *retryable* failures buffered and **removes a permanently-failed operation before raising**, so on that backend an unordered commit needs no crash at all: one permanent bulk failure on a chunk row loses the reference outright while the concurrent cache flush succeeds.

**A failed chunk commit is remembered, never re-read.** `_flush_storages` records it on the instance and only a full ordered pair commit retires it. Two things make a retry the wrong witness: a per-item backend (`OpenSearchKVStorage`) *drops* a permanently-failed operation from its buffer before raising, so the next flush of that namespace succeeds over a reference that is gone; and the flush error is one of several gathered results, so the exception that reaches an epilogue need not be the one naming `text_chunks`. The gathered errors are additionally ordered to report the `text_chunks` failure first, which is diagnostics — the gate does not depend on it.

**A permanently rejected reference quarantines the rows that name it.** Deferring the cache assumes the reference eventually lands, which is true when the failure was transient. On a per-item backend it need not be: `_flush_pending_kv_ops` retains retryable failures silently and **raises for permanent ones**, having already removed the operation. So a raise there that does not carry the typed answer below means the reference is gone for good, and the buffered cache rows naming it can never become reachable — the next successful pair commit would simply publish orphans. `_record_chunk_reference_commit_failure` therefore drops the pending `llm_response_cache` **upserts** as it sets the flag, and the two are never done separately. Upserts of the **reference-carrying cache types** only — `extract` today, the set `use_llm_func_with_cache` records a reference for, which is exactly the calls that pass a `chunk_id`. The buffer is shared by the whole process, so an untyped discard would also take the `query` / `keywords` rows, which hold full LLM answers, name no chunk and are covered by no reachability rule at all; on the query path it would discard the answer the very query that triggered it had just paid for. The buffer key is the flattened `{mode}:{cache_type}:{hash}` cache key, so the backend filters on it directly; a key that does not parse is kept, being not what the caller named. Upserts only, through `drop_pending_upserts`: the buffer also holds **deletes**, and a cache tombstone is a promise an already-returned operation made — `adelete_by_doc_id(delete_llm_cache=True)` buffers them, flushes with a plain `_insert_done` precisely so they survive a failure, and reports success after merely logging a flush error. Discarding one there would leave on disk exactly the rows this ordering exists to keep deletable, with the chunk rows naming them already gone. A backend whose buffer cannot separate the two keeps the base no-op, which reports `None` rather than a count, and falls back to deferral. The distinction is load-bearing for what the operator is told: `None` means the rows are still pending and the backend cannot quarantine them, while `0` means it can and had nothing buffered — reading the second as the first raises a permanent-orphan alarm over rows an earlier quarantine already took. The rule is about the situation, not one function: **every** place that discards the cache buffer narrows to upserts — the quarantine, and the aborting-batch cleanup on BOTH its paths. The healthy path is the one that is easy to get wrong, because the cleanup flushes the cache first and a flush that returns looks like proof the buffer is empty. It is not: a per-item backend retains a **retryable delete** and returns normally. The deletion that promised that tombstone has already returned success — its own verification read is buffer-aware, so a merely-buffered tombstone reads as gone — and the document, its status and its chunks are already deleted. The cleanup is the worse of the two to get wrong, since by then the document, its status and its chunks are gone and nothing can reissue the tombstone. On a snapshot backend the drop is a base-class no-op and the references are still in the shared dict, so there the flag's deferral is the mechanism that works. One trigger, two backends, two mechanisms.

**Writers are fenced out of the commit pair.** Chaining the two flushes orders them against each other, not against a concurrent document: on a backend that publishes a snapshot taken at commit time (`JsonKVStorage`, `OpenSearchKVStorage`), another in-flight document attaching and writing between the two flushes lands its row in the cache snapshot while the chunk snapshot predates its reference. `get_extract_cache_fence` is held by both the writer's attach+write pair and every commit pair in the table above, so the two can no longer straddle each other. It is a plain `asyncio.Lock`, which fences the **writers** completely *given two preconditions*. The first: extract cache rows are written only by the ingestion pipeline, which the `busy` reservation keeps to **one process per workspace** ([Pipeline concurrency contract](PipelineConcurrencyContract.md)).

The second is a rule of this codebase rather than a consequence of one, and it belongs here because the lock's placement rests on it:

> **One `LightRAG` instance per workspace per process.** Two instances on one workspace in one process are not allowed, and there is no reason to construct them.

The lock lives on the `text_chunks` storage object. Two instances on one workspace hold two such objects over the same shared data — on `JsonKVStorage` literally the same `Manager().dict()` — so they would build two locks and fence nothing: a query commit on one could straddle a writer's pair on the other. Nothing in `__post_init__` prevents it today; it logs only when the workspace differs from the default. Keying the lock by workspace instead would trade this for a worse problem, since two instances need not share an event loop and an `asyncio.Lock` is not safe across loops. The API server builds exactly one instance, for `args.workspace`. Other processes write only query-cache rows, which name no owning chunk and need no reference. Relaxing that exclusivity silently un-fences this. It does **not** fence the *committers*, which run wherever a query does — see the residue below.

When the reference cannot be recorded the cache write is **skipped** rather than performed anyway: a lost cache entry is recomputed on the next run, while an unreachable row holding document text is permanent. Extraction caching therefore depends on `text_chunks` being writable, and that degradation is reported rather than silent — `extract_entities` publishes the first occurrence plus one end-of-stage aggregate to `pipeline_status`, on the same discipline as token-limit truncation, because an unwritable chunk store skips on every chunk of the document and one line each would evict the rest of the run from the bounded history ring.

Two goals meet here, and their ranking is fixed. The **partial cache** of a document that failed midway must survive: a large file is many chunks, and when chunk *n* raises, chunks 1..n-1 have already paid for their LLM calls, so their rows have to reach disk or the reprocess re-bills them. That is why the failure epilogue commits the cache at all. But **a cache row that does not reach disk is an accepted inconsistency** — the next run recomputes it — while an unreachable row holding document text is permanent. So wherever the two conflict, the cache yields: every site above withholds it when the references did not land, and none of them writes it anyway to save the recomputation.

The conflict is narrow in practice, because it arises only when `text_chunks` itself is failing — the one case where a reprocess has nothing to attach the rows to either. In the ordinary mid-file failure the chunk store is healthy, the references commit, and the partial cache lands. A reprocess does not need the *old* reference to benefit: the hit is keyed on the prompt, and the cache-hit branch re-attaches the key to the freshly written chunk row.

### What a failed commit says about references

A caller that gets an exception out of `index_done_callback` has exactly one question to answer: **could this raise have lost a durable reference?** Only the backend can answer it. Inspecting the buffer afterwards cannot: `OpenSearchKVStorage._flush_pending_kv_ops` removes a permanently-failed operation before raising, so a permanent bulk failure empties the buffer exactly as a successful flush does, and one flush can carry a permanent and a retryable failure at once — neither an empty buffer nor a non-empty one settles it.

So the backend says it, in the type it raises. `ReferencesIntactFlushError` (`lightrag/exceptions.py`) means **no**: nothing buffered was discarded and nothing already durable was unwritten. Every other exception means **yes, assume one is gone**. The fail-safe answer is therefore the *absence* of a claim rather than a claim someone has to remember to make, which is what keeps every backend that implements nothing on today's behavior. Callers ask `flush_may_have_lost_reference`, never `isinstance`: every flush failure reaches `_flush_storages`' callers wrapped in the `IndexFlushError` that predicate unwraps — and unwraps *only* that, since an exception chained onto an intact one has made a claim of its own (`OpenSearchKVStorage.finalize` chains a "these writes have been lost" `RuntimeError` onto exactly such a flush, because it then releases the client and nothing will ever replay the buffer).

Two shapes qualify on `OpenSearchKVStorage`, and they are the two the quarantine was over-reaching on:

| Raise | Why nothing was lost |
|---|---|
| the bulk call itself (`OpenSearchException`) | every buffer edit happens after it, so all operations replay on the next flush. `async_bulk` streams, so some rows may already be written — that costs a redundant re-index, not a reference |
| `indices.refresh` | the flush before it returned, so it popped every operation that landed and raised for any it dropped; every reference this commit published is durable and only its *visibility* is late |

The permanent-4xx `RuntimeError` keeps the default, and so does a flush that mixed permanent with retryable per-item failures — it dropped something, whatever else it retained. `_ensure_index_ready`'s own raise is deliberately left unclassified: its buffers are untouched, but it can be a permanent mapping rejection that no later flush clears, and the claim has to be about the flush rather than about the moment it failed at. `OpenSearchVectorDBStorage` has the same two shapes and answers identically; no caller branches on a vector commit's answer today, since the reference carrier is a KV namespace, but the contract belongs to the storage layer rather than to one namespace.

What the answer buys each caller:

* `_flush_storages` skips the record entirely, so the extract rows stay buffered instead of being discarded. The cache half is still withheld here — by the chain, not by the flag.
* the stage epilogue (`_persist_chunk_cache_references_best_effort`) trusts its own retry again. What makes a retry untrustworthy is a buffer the backend drained behind its back; where that did not happen the retry is a truthful witness, and the partial cache this epilogue exists to save survives a transport blip.
* `_query_done` returns without quarantining every extract row in the process.
* `_discard_pending_index_ops` and `_commit_cache_pair_before_finalize` need no change: both already read their own retry or the buffer, and both become truthful once the flag is not set over a flush that dropped nothing.

**"Intact" is not "durable", and the drop site is why the two are not collapsed the other way.** A transport raise leaves the references buffered, not on disk; a refresh raise leaves them on disk. Every site above defers the cache commit either way, and that is right for both. `_discard_pending_index_ops` is the one place the difference would matter — it drops the buffer next, so a merely-retained reference is as good as a lost one there — and it does not read this answer at all: it re-flushes and believes the result. A third state for "durable" would be readable only at the one site whose answer must not be optimistic, so it is not built.

### Accepted residue

| State | Why it is accepted |
|---|---|
| A reference to a row that was never written — a crash between the attach and the write, or a `save_to_cache` that no-ops on empty content | Harmless in direction, and every reader already tolerates it: `adelete_by_doc_id` and `_rollback_one_custom_chunk_patch` pass the ids to `llm_response_cache.delete()`, where a missing id is a no-op, and `_get_cached_extraction_results` (also used by the chunk-tracking repair tool) drops `None` entries from its batch get. It goes away with the chunk row itself. |
| A cache commit that proceeded while `text_chunks` operations were still buffered, on `OpenSearchKVStorage` after a **retryable** bulk failure (408/429/5xx) | `_flush_pending_kv_ops` keeps those operations for the next flush, logs a WARNING and returns normally, so the ordered pair sees a successful chunk commit and goes on to commit the cache while the references are not yet durable. That return is read the same way by every other consumer on this backend — `_flush_storages`, `_insert_done`, and the PROCESSED status write all treat it as landed — so tightening it here alone would make this ordering stricter than the pipeline's own success path, which marks a document PROCESSED under the identical buffered flush; the larger exposure would stay open. The retained operations replay on the next `index_done_callback`, so only a process that never flushes again strands the row. Closing it means having the backend report an incomplete commit — a storage-contract change that alters what all of those callers see, with its own blast radius, and not an ordering change. |
| ~~One `text_chunks` refresh round trip per query on `OpenSearchKVStorage`~~ — **closed** by the read-site refresh below | `index_done_callback` there did two unrelated things: it flushed the client-side buffer, and it refreshed the index. The flush returns at once on an empty buffer; the **refresh did not**, so ordering the query cache commit behind its references cost a round trip on the largest index, on every query, in every process. The refresh now lives at the two readers that go through `search`, and the commit refreshes only while it owes one — so a commit of an idle namespace is a full no-op and the ordered pair is free on the query path. Narrowing **(a)**, skipping the pair when the cache buffer holds no reference-carrying row, is no longer needed for cost and stays unbuilt: it would need a tri-state backend answer so a snapshot backend's "cannot say" does not read as "no" and skip an ordering that does matter there, and it fixes only this one call site. |
| A **transient** chunk-commit failure quarantining the extract rows instead of deferring them | **Closed on `OpenSearchKVStorage`** by the typed answer above: its two transient raises — the bulk call and the refresh — now say that they dropped nothing, and every gate reads that instead of guessing from a buffer that cannot discriminate. What remains is the default rather than a gap: a backend that raises a plain exception keeps the over-discard, which is the fail-safe direction and the price of not having to trust an unwritten claim. One narrower case also survives, on the aborting-batch path: `_discard_pending_index_ops` drops the buffer next, so it believes its own retry and not this answer, and a retained reference there is as good as a lost one — when that retry fails again the extract rows still go. The cost stays bounded and stays money, not data. |
| At `finalize_storages`, a cache flush publishing extract rows whose references did not reach disk, on a **snapshot** backend | The gate before the cache's `finalize` discards the buffered extract rows, and on `JsonKVStorage` that discard is a base-class no-op: its data is the shared dict itself, not a buffer of pending operations, so there is nothing to separate out. Reaching it needs the ordered pair before the loop to have failed for `text_chunks` while the cache's own file write still succeeds — both are writes into one working directory, so they usually fail together. This is the one site with **no heal path**: the process is exiting, and the shared dict dies with it. It is logged at ERROR naming the consequence. Closing it needs either a way to finalize without flushing (no such API, and skipping `finalize` leaks the client on every backend that does not need the gate) or per-key dirty tracking in `JsonKVStorage` so the discard becomes real — which would also make the over-discard above bite the default backend, so it is only worth doing on top of the cache-type narrowing. |
| A commit pair run in ANOTHER process straddling a writer's pair, on `JsonKVStorage` under multiple workers | Its data is a `Manager().dict()` every process shares and a commit publishes the whole namespace, so a query process committing `text_chunks` and then `llm_response_cache` can publish a row the pipeline process wrote in between. The fence is per-process, so the two never meet. No other KV backend is exposed: OpenSearch buffers per process, so a query process flushes only its own operations, and PG/Redis/Mongo make both writes durable in order on the write path. It heals on the pipeline's next `text_chunks` commit, one document later. Closing it needs a cross-process fence held across a whole-namespace file rewrite, on the query path and once per LLM call, for every backend — a throughput cost on the production ones to protect a backend supported for small-scale testing and validation only. |

Dangling references already occur independently of this ordering: two chunks whose prompts are byte-identical share one cache row, so deleting one document with `delete_llm_cache=True` leaves the other's reference dangling. The next deletion rebuild that needs that chunk re-extracts it ([Deletion rebuild evidence](#deletion-rebuild-evidence)).

### What the OpenSearch KV refresh actually protects

`OpenSearchKVStorage.index_done_callback` runs two mechanisms that are unrelated to each other, and only the first is about the client-side buffer:

1. **The flush** publishes the buffered operations. This is why this backend's commit does real work at all, where PG / Redis / Mongo write immediately (`index_done_callback` is `pass`) and `JsonKVStorage` writes its file only when its dirty flag is set.
2. **The refresh** makes the just-written rows visible to `search`. That is Lucene's near-real-time model, not the buffer: even with the buffer removed entirely, a row that a bulk call has acknowledged is not yet in a searchable segment. No other KV backend has a "written but not yet queryable" state.

Which reads that refresh serves is narrower than it looks. Every runtime read of this storage goes through `mget` by `_id` — `get_by_id`, `get_by_id_strict`, `get_by_ids`, `filter_keys` — and a GET by id is **real time**: it consults the translog and is unaffected by refresh. Only two readers go through search, and neither is on the request path:

| Search-based reader | API | Who calls it |
|---|---|---|
| `is_empty` | `client.count` | `_migrate_chunk_tracking_storage`'s startup check for `entity_chunks` / `relation_chunks` |
| `_iter_raw_docs` | PIT + `search_after` | the offline tools only: `clean_llm_query_cache`, `migrate_llm_cache`, `rebuild_vdb` |

Where this codebase genuinely needs read-after-write through search, it does **not** rely on this refresh: `OpenSearchDocStatusStorage` passes `refresh="wait_for"` on the write itself, in all four of its write paths (`upsert`, `update_doc_status_fields`, `repair_source_conflict`, `delete`), because `get_docs_by_statuses` and the other scheduling readers must see the row immediately. The strong guarantee is per-write and at the write site; the KV commit's refresh is the weak, belt-and-braces one.

### Where the refresh lives now

The refresh was moved to the two readers in that table and off the commit path, which is the only place it was ever needed:

* `index_done_callback` refreshes only while it **owes** one. A flush that issues writes bumps `_write_generation`; a refresh that returned records the generation it covered in `_refreshed_generation`. A commit of an idle namespace touches neither and is a full no-op, so the ordered `text_chunks` → `llm_response_cache` pair costs nothing on the query path, where a query-only worker never has a chunk operation buffered.
* `is_empty` and `_iter_raw_docs` call `_refresh_for_search()` themselves, before the `count` and before the PIT opens. This is the same shape as `OpenSearchDocStatusStorage`'s `refresh="wait_for"`: the guarantee belongs at the site that needs it.

**The debt is per storage, not per call, and this is the part a rewrite gets wrong.** The unconditional refresh was doing one thing worth keeping: a refresh that failed was retried by the next commit, whatever that commit had buffered. Gating on what *this* call's flush wrote — the obvious formulation — silently drops that, because the buffer is empty on every later commit and nothing would ever retry it, leaving written rows outside every search-based reader until the server's own periodic refresh catches up. For the same reason the generation is sampled *before* the refresh and recorded *after*: a flush landing mid-refresh may or may not be covered by it, so the debt has to stand. Neither rule is expressible with one dirty bool, and `tests/kg/opensearch_impl/test_opensearch_storage.py::TestKVRefreshGating` fails against both wrong shapes.

The generation is bumped before the bulk rather than from its reported success count, because `async_bulk` streams: a transport error can raise with earlier chunks already written, and the aborting pipeline then discards the buffer that would have resent them. Over-counting costs one refresh — what this storage did unconditionally until now.

`_refresh_for_search` does not settle that debt, though it does refresh the index. The counters describe what this storage's own commits owe, and the read-side call is best effort by contract — an obligation retired by a path that swallows its own failures is not retired. The cost is one redundant refresh at the next commit, on a path that runs at startup and in the offline tools.

**Nor does a missing index void the debt**, which is the same rule seen from the other side. `_mark_index_missing` is reached from a dozen call sites and most are read paths, which cannot know whether a streaming bulk is still in flight — and that bulk auto-creates the index and goes on writing rows. A read that settled the debt on their behalf would strand exactly those rows: the commit path would owe nothing, and the buffer is empty on every later commit, so nothing in this process would notice. So `_mark_index_missing` only flips `_index_ready`, and `index_done_callback`'s missing-index branch returns with the counters apart. While the index is gone no refresh is attempted at all (the readiness check short-circuits ahead of the debt check, and an empty-buffer flush returns before `_ensure_index_ready`), so a dropped namespace stays free; the debt is paid once, the first time a commit finds the index back. That over-count is the one the previous paragraph already accepts.

**What this trades.** A commit no longer publishes *another* process's unrefreshed writes as a side effect. That incidental guarantee is not lost where it mattered, because a reader-side refresh publishes the index, not this process's share of it — so both search-based readers now see every process's writes, which the commit-side refresh only did by luck of timing. What is genuinely given up is the sub-second convergence a busy namespace got for free everywhere else, and LightRAG sets no `index.refresh_interval`, so the server's own periodic refresh covers that. `_refresh_for_search` is best effort by contract: a failure is logged and the caller reads the pre-refresh view, which is what it got unconditionally before.

### Not closed by the ordering

A resume purge deletes a document's chunk rows — and with them every reference to its cache rows — before re-chunking, and deliberately does not touch `llm_response_cache`. Re-extraction hits those rows and the cache-hit branch re-attaches them to the freshly written chunk rows, so the loop closes on its own; a run that dies in between leaves them unreferenced until the next attempt.

Reprocessing under **changed** chunking never closes it at all: the chunk text differs, so the old prompts are never reissued and no hit occurs. That is unreachable by any ordering — the prompt is gone. Reclaiming those rows needs an operator-invoked sweep (`lightrag/tools/gc_llm_cache.py`) that deletes extract rows whose `chunk_id` names a chunk that no longer exists **and** that no live chunk's `llm_cache_list` references — a row's `chunk_id` names only its first writer, so the first condition alone would delete a shared row a surviving chunk still uses as its rebuild evidence (see [Deletion rebuild evidence](#deletion-rebuild-evidence)). The `summary`, `smartheading` and multimodal `analysis` rows are out of that sweep's reach — none of them carries a chunk reference — and of the three only `summary` has no deletion path at all: `smartheading` rows ride `smartheading_llm_cache_ids` into the deletion pool and `analysis` rows ride the multimodal chunk's merged `llm_cache_list`.

## Query-answer cache and the corpus version

A cached answer (`query` rows of `llm_response_cache`) records nothing about
which documents produced it, so it cannot be invalidated selectively. Instead
every workspace has a **corpus version**, a random token in the configuration
storage (the record, its readers and its writers are in
[ConfigurationStorageContract.md](ConfigurationStorageContract.md#corpus-version-the-answer-caches-invalidation-token)),
and the answer cache key carries it. An operation that changes the corpus
writes a new token after its last commit; answers cached under an earlier
token are never looked up again. Nothing is scanned or deleted on the
ingestion path, and `keywords` rows, which depend on the query text alone,
are not versioned.

- A query reads the token **once, before retrieval**, and uses it for both
  the lookup and the write. An answer computed while the corpus moves is
  therefore filed under the version it started from.
- A read that fails bypasses the answer cache for that query. It is never
  taken for the empty token of a workspace with no record.
- A version write that fails is reported at ERROR and in the pipeline
  history and does not change the outcome of the operation, which is durable
  by then.
- **The rows are unreachable, not removed.** An answer cached before a
  deletion may still quote the deleted document, with or without
  `delete_llm_cache=True`: that flag covers the document's extraction rows
  only. `aclear_query_cache` (`DELETE /documents/query_cache`) erases them.

### Accepted residues

| State | Direction | Heals |
|---|---|---|
| A query that starts after an operation's last commit and before its version write is served an answer cached before the operation | a stale answer for the length of one configuration write (the insert pipeline writes after it releases `busy`, so that a slow configuration storage never holds the pipeline) | the write |
| A query that starts in that window and misses caches a fresh answer under the old token | one wasted row | nothing to heal |
| While a run is in progress, queries see partly written state and may cache answers built from it | those answers become unreachable at the run's version write | end of the run |
| Documents enqueued while a run is busy join it, so under steady ingestion the version moves only when the run ends | answers stale for the length of the run | end of the run |
| A version write that fails leaves the answers cached before the operation reachable | stale answers, reported loudly | the next corpus change, or `DELETE /documents/query_cache` |
| A deletion, an insert run, a custom-chunk insert or a rebuild that is **cancelled** or whose process dies after it changed data writes no version (a cancelled admin graph write gives its mutations up at the gate, so it has nothing to report); so does a deletion whose final flush failed and whose buffered writes land with a later flush | stale answers, not reported by this mechanism (the flush failure is logged) | the retry of that operation, the next corpus change, or the manual route |
| A version write for an operation that changed nothing (a deletion that failed before its first mutation, a run whose documents all failed before any write, an admin graph write refused by its own validation: the gate cannot tell a failure before the first mutation from one after it) | one generation of answers recomputed needlessly | nothing to heal |
| A storage driver that retries a version write whose first attempt had already committed (a lost acknowledgement) replays the same token; if another operation changed the corpus and wrote its own token inside that retry backoff, the replay restores the earlier one. The token is last-writer-wins by design: KV storages offer no compare-and-set, and a fresh token per retry would need every backend's retry loop to know this record. To recognise it afterwards: the server log has one `Corpus version moved to <token> by <writer>` line per write, the driver's retry warning (`PostgreSQL transient connection issue on attempt ...`) sits between two of them, and the stored row carries the EARLIER line's token and an `updated_at` older than the later line | answers cached between the two writes become reachable again | the next corpus change, or `DELETE /documents/query_cache` |
| Unreachable rows accumulate, one generation per corpus change | space, and cached text at rest | `DELETE /documents/query_cache` |
| A JSON configuration storage is one host's file, and a Redis KV deployment defaults to it. Two hosts sharing such a workspace's data do not share the version | stale answers on the host that did not run the operation | a database configuration storage, which [ServerInstanceContract.md](ServerInstanceContract.md) already requires of servers that share data |

**Every operation that changes what a query retrieves moves the version:**
the insert pipeline, document deletion, the admin graph writes (`acreate_*` /
`aedit_*` / `adelete_by_entity` / `adelete_by_relation` / `amerge_entities` /
`ainsert_custom_kg`, at the exit of `_admin_write_gate`),
`ainsert_custom_chunks`, `lightrag-rebuild-vdb` and both clear paths. A new
writer of the graph, the chunks or the vectors must be added to that list:
nothing else tells the answer cache that the corpus moved.

## Deletion rebuild evidence

Read this before changing `rebuild_knowledge_from_chunks`, `_load_chunk_extract_rows`, `_rebuild_single_entity` / `_rebuild_single_relationship`, or what the order of a chunk's `llm_cache_list` means.

Deleting a document rebuilds every entity and relation that another document still supports, from the surviving chunks named in its chunk tracking. The rebuild's only source of per-chunk facts is each surviving chunk's extraction cache rows; it rewrites the objects it was asked to rebuild and nothing else. Until this section was written, a surviving chunk without a usable row contributed nothing, and two fallbacks then wrote nothing at all: the deleted document's description, `source_id` and `file_path` stayed in the graph behind a `success`, and nothing ever repaired them.

### Attribution

A row is attributed to **every** requested chunk whose `llm_cache_list` references it, never through the row's own `chunk_id`. The cache key hashes the prompt, which carries the chunk text but no document identity, while chunk ids carry the document id, so two documents with one identical paragraph are two chunks sharing one row, and the row's `chunk_id` names only its first writer. Grouping by `chunk_id` dropped the shared row whenever its first writer was the deleted document. Attribution through the reference is safe because a chunk references a row only if its own prompt hashed to that key.

### What counts as evidence

A chunk's extraction is one initial call plus optional gleaning, each with its own row, attached to `llm_cache_list` in call order. The rebuild decides per surviving chunk, under the `best_effort` policy (deletion and the pipeline's resume purge):

| State of the chunk | Treatment |
|---|---|
| First extract row present, an initial extraction, and parseable | Complete. No LLM call. |
| No extract key, first extract row absent, or first extract row is a gleaning row | Re-extract. |
| First extract row present but unparseable (no text) | Delete that row, then re-extract; re-extracting alone would hit it again. |
| A later (gleaning) row absent or unparseable | Accepted as gleaning that did not run. No LLM call. |
| Chunk written by `ainsert_custom_kg`: no extract key, and its row carries `source_id` or its `full_doc_id` has no `doc_status` row | Never re-extracted: user-supplied text is not sent to the LLM on another document's deletion. Contributes nothing. |
| Chunk row missing | Nothing to read or re-extract. Contributes nothing. |

"First extract row" is not simply the first key: a **truncated** initial response is never cached, while the gleaning call after it is, so such a chunk's first extract key is a gleaning row. `_is_gleaning_extract_row` recognizes one by its stored prompt, whose last line is the serialized history only the gleaning call passes. The decision never recomputes a key from the current configuration, so a prompt or model change alone re-extracts nothing. A legacy key that does not parse as `{mode}:{cache_type}:{hash}` counts only when its row is an extract row.

The custom KG test reads `doc_status` because the `source_id` alias does not survive every backend: `PGKVStorage` stores only the pipeline's chunk columns. A pipeline chunk always belongs to a document with a status record, and `ainsert_custom_kg` creates none (`_find_custom_kg_chunks`).

The `rollback` policy (custom-chunk patch rollback) keeps its own contract: it never calls the extraction LLM, records missing and unusable rows in `KGRebuildReport`, and repairs provenance structurally.

Cached records then go through `kg_extraction_validator`, as ingestion's do (`_apply_kg_extraction_validator`): a cache row holds the raw LLM answer, written before the hook runs, so without it a rebuild would bring back what the hook rejected at ingestion, and a re-extraction whose hook raised would be rebuilt unfiltered on the retry. A hook failure fails the rebuild. Multimodal (drawing, table, equation) chunks additionally get their core-generated entity and association edges from the chunk's `sidecar` block (`_inject_multimodal_records`), exactly as ingestion does, because no cache row can hold them.

### Re-extraction

Chunks marked for re-extraction go through `extract_entities`, the function ingestion uses: the same prompts, gleaning, `kg_extraction_validator`, multimodal injection and reference-before-row cache ordering. It runs once per chunk per rebuild, before any object is rewritten and outside the per-entity keyed locks, bounded by `llm_model_max_async`. Before the call the chunk's extract keys are dropped from its `llm_cache_list`, so the keys the new run attaches make the new initial extraction first again; without that, a configuration change would leave a dead first key and re-extract the chunk on every later rebuild. With the cache enabled the new row satisfies every later rebuild; with `enable_llm_cache_for_entity_extract=False` the run is uncached and the next rebuild that needs the chunk pays again.

A failed re-extraction raises. The purge fails at stage `rebuild_knowledge_graph`, the document stays `DELETING` with its journal, its chunks are still present, and a retry repeats the step. The retry cannot rely on classification to find the work: the failed attempt has already persisted the narrowed tracking rows (step 2), and a capped graph `source_id` (`SOURCE_IDS_LIMIT_METHOD=FIFO`, or more chunks than the cap) need not name the deleted chunks, so its candidates show no reference to the document. A purge that resumes a journal therefore rebuilds every anchored candidate that still has sources (`_purge_derived_kg_contributions(resuming=True)`), as the rollback policy always does. The cost is an idempotent rebuild of candidates that needed none. The pipeline history names the surviving documents whose chunks were re-extracted, because those are the documents to reprocess if the graph lost facts (see *Recovery* below).

### Objects no surviving record names

An object every surviving chunk was read for, but none of whose records name it, is **kept**: its semantic fields stay as they are and its `source_id` / `file_path` are rewritten to the surviving chunks. Under `best_effort` the one exception is an entity a surviving chunk's relation records still name as an endpoint (an LLM often emits a relation without declaring its endpoint): its description is re-summarized from its edges, which are already rebuilt, while its `source_id` / `file_path` are still rewritten to the surviving chunks (an edge's `file_path` can name files outside the entity's chunks and carries the edge's own truncation marker). Kept objects are listed in `KGRebuildReport.degraded_*` and in one pipeline-history line.

Removing such an object was proposed and rejected. Absence of a record under the stored name is not evidence that only deleted chunks supported it: it is also what an admin rename (`aedit_entity`) leaves behind, what `amerge_entities` leaves for a target supported only by its sources' chunks, what an object stored under an older `normalize_entity_name` rule sees (see [Entity name normalization changes](#entity-name-normalization-changes)), and what an `ainsert_custom_kg` entity sees. Each of those would be deleted, and losing data outranks retaining text. Re-summarizing a kept entity from its edges was rejected for the same reason: it replaces a curated description with its relations' text, which a kept relation may still carry from the deleted document.

### Candidates without a source

A document's anchors are a candidate superset, and nothing rewrites them: they still name a key after `adelete_by_entity`, `adelete_by_relation`, a rename or a merge removed the object. An object created by hand under that key afterwards can carry no source at all: an `acreate_relation` or `ainsert_custom_kg` relation without `source_id`, or an entity created with an empty `source_id`. Neither its tracking row nor its `source_id` names a chunk, so it holds nothing of this document, and the purge neither deletes nor rebuilds it. It used to delete it, which removed a curated object the document never supported. An entity created with the default `manual_creation` placeholder was already kept, because subtracting the deleted chunks leaves the placeholder. A kept relation still goes when the purge deletes one of its endpoints, since an edge cannot outlive its node.

Accepted residue: an object whose sources `aedit_entity` / `aedit_relation` cleared (for a relation, the documented way to lower a weight below its evidence count) is kept by the deletion of the document it came from, as a hand-made object. Retaining direction. The deletion's pipeline history names every candidate kept this way (`kept N candidate(s) with no source: ...`); delete them with `adelete_by_entity` / `adelete_by_relation` if they must go.

### Endpoints kept by their edges

A relation's chunks support both of its endpoints. `_merge_edges_then_upsert` therefore records every chunk of the incoming relation records on both endpoints' `entity_chunks` rows, including a chunk the relation's own source limit left out of the edge's `source_id` and a batch that the KEEP limit skips entirely. Each endpoint applies its own limit to its `source_id`.

Versions before this rule recorded an over-limit chunk on the relation row alone. The endpoint's row can then lack a chunk of a surviving document, so deleting the documents it does name would remove the entity and, with it, an edge that the surviving document still supports. Nothing rewrites those rows, so the purge checks at the point of loss: before it deletes an entity, it reads the tracking rows of the entity's incident edges (the edge's `source_id` only when a row is absent). If one still names a chunk that is stored in `text_chunks` and is not being deleted, the entity is kept and rebuilt from those chunks, which also become its tracking row.

Anchors built by `_migrate_entity_relation_data` have the same gap, because they were derived from the same rows: a document's `full_entities` anchor can omit an endpoint that its `full_relations` anchor names. The purge therefore adds the endpoints of the document's candidate relations to its candidate entities. Each one is still classified by its own tracking row.

Accepted residue: the check does not verify that the cited chunk attests the entity. A hand-made relation that cites a live chunk (`acreate_relation` or `aedit_relation` with a `source_id`) keeps an endpoint whose own documents are all deleted. Retaining direction; the entity goes with the last such chunk, or through `adelete_by_entity`. Verifying the citation against anchors was rejected: a rename leaves the anchors naming the old pair, so the check needs the chunk's extraction records and can call the LLM during classification, and its only gain is deleting a curated edge that cites a live chunk.

### Failure propagation

Relations are rebuilt first, and entities only after every relation task succeeded; within a phase the first failure cancels and drains its siblings (`wait_tasks_with_drain`). Any per-object failure is raised under both policies, after a `KG rebuild failed: ...` summary reaches the pipeline history, and surfaces through the same `rebuild_knowledge_graph` purge stage. Logging it and reporting the deletion as `success` left the same stale state as a missing extraction.

### Accepted residues

| State | Direction and recovery |
|---|---|
| A kept object's description still holds the deleted document's text | Retains text, deletes nothing. Healed when the object is next rewritten from records naming it (a later rebuild from fresh rows, a reprocess), or by an admin edit. |
| **Name drift**: a re-extraction names things differently from the extraction the graph was built from (LLM output is not deterministic, and the configuration may have changed) | A rebuilt object still named is rebuilt from the new wording; one no longer named by this chunk loses its facts if other chunks attest it, and is kept as above if none does; a new name is not merged, because the rebuild rewrites only the objects it was asked to rebuild. The graph may hold *fewer* facts of a *surviving* document, never facts of a deleted one, except on an object a rename or merge moved (see [Merge and rename failure model](#merge-and-rename-failure-model)). Recovery below. |
| Lost gleaning: an object only a lost gleaning row named | Kept as above; nothing re-extracts it, because gleaning is optional and the chunk's evidence is complete without it. |
| `adelete_by_doc_id(delete_llm_cache=True)` removes a row another document's chunk shares | There is no reverse index from a row to its referencing chunks. The next rebuild that needs it re-extracts, at one LLM call per chunk, or loses that chunk's gleaning. |
| Old extract rows a re-extraction stopped referencing (superseded gleaning, a key from an older configuration) | Unreachable from `llm_cache_list`, so `delete_llm_cache=True` no longer finds them. Retains rows. The offline cache sweep keeps them while their chunk lives (a later re-extraction of the same prompt hits them by key), and reclaims them once that chunk is deleted, unless another live chunk still references them. |
| `aclear_cache` beside surviving documents (SDK only; the REST surface clears the cache only with every document) | Every later deletion re-extracts the chunks it touches: the graph slowly thins and mixes two generations of names, more so after a model or entity-type change. |
| A deletion whose rebuild needs re-extraction while the LLM is unavailable | A retryable failure instead of a silent degradation. |
| An `ainsert_custom_kg` call given the `full_doc_id` of an existing document, on a backend that drops `source_id` | Its chunks look like that document's pipeline chunks and are re-extracted when a rebuild needs them. A missing `doc_status` row on a pipeline chunk errs the other way: the chunk is not re-extracted and its objects are kept. |

### Recovery from name drift

The pipeline history of the deletion says `Re-extracting N surviving chunk(s) ... from document(s): <ids>. Reprocess these documents if the knowledge graph lost facts.` No endpoint reprocesses a successfully processed document (a scan archives it, `/documents/reprocess_failed` takes failed ones), so the procedure is a delete and a new ingestion, run end to end by `tests/pipeline/test_rebuild_reextraction.py::test_name_drift_is_reported_and_recovered_by_reprocessing`:

1. Delete each listed document **keeping its cache rows and its source**: `DELETE /documents/delete_document` with `delete_llm_cache=false` and `delete_file=false` (SDK: `adelete_by_doc_id(doc_id)`).
2. Ingest the same content again: upload the file, or put it back in `INPUT_DIR` and scan (SDK: `ainsert` with the same id). The re-extracted rows answer the extraction from the cache, so with the cache enabled no LLM call is made.
3. Confirm the new names reached the graph: `GET /graph/entity/exists?name=<new name>` returns `true`, and the old name is gone unless another document still supports it.

## Merge and rename failure model

Read this before reordering anything in `_merge_entities_impl` or the rename branch of `_edit_entity_impl`. Both write to three stores that have **no transaction between them** — the graph, the chunk-tracking KV, and the vector storage — so every ordering has intermediate states. The question a change has to answer is never "does an inconsistent state exist" (one always does) but **which** inconsistency it keeps.

### The rule

> Without a distributed transaction, an inconsistency is acceptable when it **heals itself later** or is **harmless in direction**. A change may only trade one accepted residue for a better one; a change that merely moves the window to the opposite direction is not an improvement.

"Better" is ranked: losing data outranks retaining an object that could have been deleted, which outranks surfacing chunks a query did not need.

The two directions are mutually exclusive by construction, which is why the choice is forced:

| Direction | Reached by | Consequence |
|---|---|---|
| rows ⊃ graph | flushing tracking **before** the graph commit | a purge subtracting from the row is more conservative: it can keep an object it could have deleted, and retrieval can surface chunks of a source whose merge did not land. **No data is lost.** |
| rows ⊂ graph | flushing tracking **after** the graph commit | a purge concludes the object has no remaining sources and deletes it, while the graph already carries the merged evidence. **Data is lost.** |

Both paths therefore flush the migrated rows before the first commit that publishes the objects they describe, and accept the first direction.

### Ordering invariants

1. **A graph commit may only publish objects whose tracking rows are already on disk.** Stated over *every* commit in the function, not just the last one — `_merge_entities_impl` commits twice, and the first one publishes the merged target and its redirected relations.
2. **A tracking row is retired only after a confirmed commit removed the object it described.** The reverse is the state the governing invariant above forbids: a live object whose attribution carrier is gone, from which a purge reads the KEEP-truncated `source_id` and can conclude "no remaining sources".
3. **The new key is written before the old key is deleted** (f86ef93c). An orphaned new-key row is dead bookkeeping a retry overwrites; a row under neither key loses the curated list outright.
4. **The removal, its commit and the retirement are one cancellation-deferring region** (`_finish_deferring_cancellation`), starting *before* `delete_node`: on an immediate-write graph backend (Neo4j, Memgraph, MongoDB, PostgreSQL — their graph `index_done_callback` is a no-op) the removal is durable as it returns, so a region that began at the commit would already be too late.
5. **A failure after a durable graph mutation is raised as `VectorStorageConsistencyError`.** `_edit_entity_impl`'s `allow_merge` branch re-raises only that type and folds everything else into a partial-success summary answering HTTP 200 with `final_entity` set to the source — a source the commit has just removed. A landed merge must never be reported as one that did not happen.
6. **The removed side is addressed by its stored name only** (`_require_stored_entity_name`). That covers the sources of `amerge_entities` and the entity an `aedit_entity` call renames. Retrying is how the residues below heal, and a client may resend a request that had succeeded. A source name resolved to its normalized spelling would make the second call unsafe: the first one removed the exact legacy node, so the same spelling now resolves to the normalized node, which can be a different live entity, and the retry merges it away. A refusal is the right answer to a retry whose source is already gone. The target side is not removed, so it keeps resolving. `adelete_by_entity` follows the same rule.

### Accepted residues

| State | Why it is accepted |
|---|---|
| A document deleted after a rename or merge moved its facts: the renamed entity, the merge target and the redirected relations keep its chunk ids and descriptions, and an object only that document supported is not removed | Retaining direction, accepted by decision. A rename or merge is a curation of the graph, and the knowledge base it leaves no longer guarantees exact per-document deletion. The cause: the document's `full_entities` / `full_relations` anchors still name the removed objects, and deletion finds a document's contributions only through those anchors, so it never visits the new names. Recovery: edit or delete the affected objects (`aedit_entity`, `adelete_by_entity`, `adelete_by_relation`). |
| Tracking rows on disk for objects the commit did not publish (failed or declined commit, or a crash) | Self-healing: the content written is what a successful merge or rename is supposed to write, so a retry reads it as its baseline, `merge_source_ids` deduplicates, and the commit brings the graph into line. Harmless in direction (rows ⊃ graph). For an **existing** target the row is not dead bookkeeping — it over-claims for a live object — which is why this is listed rather than dismissed. |
| Orphaned old-key rows after a durable removal (a retirement failure, a crash, or a direct cancellation of the region) | Dead bookkeeping until the key recurs; the failure names the keys in the log and raises typed. Nothing converges on it automatically — tracked in the follow-up issue on orphaned chunk-tracking rows. |
| Vector storage lagging the graph | The graph is authoritative; `lightrag-rebuild-vdb` restores it. |
| A vector record deleted while its graph object survives (the merge deletes source vectors before removing the nodes) | Chosen deliberately over the inverse: a missing embedding is rebuildable, a vanished node with live tracking rows is not. |
| A rename partially applied — new node and edges durable, old node intact | No carrier was deleted ahead of its object, and the new objects fall back to the `source_id` copied from the old edge. Not retryable because of the target-exists precheck; tracked with the orphaned-row follow-up. |
| A multi-source merge whose `delete_node` raises mid-loop on an immediate-write backend | Fails closed: on a deferred backend `delete_node` returning is not evidence of durability, so retiring the rows of "successfully deleted" sources would retire authoritative rows of nodes still on disk. Tracked with the orphaned-row follow-up. |

### Rejected remedies

- **Reporting a durable write as a failure** to protect unnotified workers. It fences no one — a worker that missed the reload notification is in the same state whether the commit returns `True`, returns `False`, or raises — while costing the two defects above (skipped retirement, documents marked FAILED whose graph writes are on disk). The fence needs a channel that cannot fail with the shared-storage manager, which is its own follow-up.
- **A persistent journal** of the staged cleanup. Removed from this series on purpose in 0258af56, which kept the cancellation region and dropped the journal.
- **An in-memory undo log** restoring the previous rows on a failed first commit. It covers only the process-survives path — the one that already heals on retry — and does nothing for a crash.
- **Naming the moved objects in the source documents' anchors** at rename or merge time, so a later document deletion reaches them. Each moved object must be attributed to the documents its own chunks belong to: a redirected pair handed to a document it does not carry was deleted with that document when it had no evidence of its own (a source-less manual relation), until the purge stopped deleting candidates with no source ([Candidates without a source](#candidates-without-a-source)). Even done right, it only removes objects the deleted document supported alone and repairs provenance; a moved object other documents support keeps the deleted document's text in its description (the first residue of [Accepted residues](#accepted-residues)). The gain does not pay for a second write path into the anchors.
- **Treating a call's return as durability evidence.** `delete_node` returning normally means nothing on a deferred backend; only a confirmed `index_done_callback` does, which is what `_commit_graph_or_raise` checks (an explicit `False` is a decline; backends returning `None` are unaffected).

## Entity name normalization changes

Read this before changing what `normalize_entity_name` (and with it the single-line mode of `normalize_extracted_info`) produces for any input.

A rebuild takes the names it rebuilds from the stored objects, but their content from somewhere else: `rebuild_knowledge_from_chunks` re-parses each surviving chunk's **cached LLM output** with the normalizer of the running code, and `_rebuild_single_entity` / `_rebuild_single_relationship` keep only the records whose re-parsed name equals the stored key. Stored names, by contrast, were produced by the normalizer of whatever version extracted them, and nothing migrates them. A change to the rules therefore decides, for every stored object, which of its cached records the next rebuild still finds.

### The rule

> **A change may only merge names that used to differ, never split names that used to be equal.** Equivalently: the new result must be a function of the old result.

| Direction | Example | What the next rebuild of a stored object sees |
|---|---|---|
| split | `<br>` becoming a space: `AcmeCorp` and `Acme<br>Corp` were both stored as `AcmeCorp`, and now normalize to `AcmeCorp` and `Acme Corp` | **Some** records still match. The object is rebuilt from those alone, the no-data fallback never runs, and the facts of the other records are dropped from its description. **Data is lost.** |
| merge | collapsing whitespace: `Acme\nCorp` and `Acme  Corp` were two stored names, and now both normalize to `Acme Corp` | Each old object matches **all** of its records or **none** of them, because every raw spelling that produced its name moves to the same new name. "None" takes the no-data path: the object keeps its stored semantic fields and gets its provenance rewritten, unless a surviving relation record still names the entity as an endpoint, in which case it is re-summarized from its relations ([Deletion rebuild evidence](#deletion-rebuild-evidence)). |

A split also breaks the agreement between extraction paths in a fresh graph: an entity and a relation endpoint that spelled the same name differently land on different nodes. That was the case when whitespace was collapsed *before* the non-breaking space conversion, so `Acme&nbsp;&nbsp;Corp` kept two spaces while `Acme  Corp` got one; the collapse now runs after it.

### Consequences in the current rules

- Paragraph and line break tags are **removed** from a single-line value (`Acme<br>Corp` → `AcmeCorp`), not replaced with a space, although a space would read better.
- Vertical tab and form feed stay **deleted** by `sanitize_text_for_encoding` in a single-line value, for the same reason. Descriptions convert them to a line break first.
- The whitespace collapse (spaces, tabs, `\n`, `\r`, U+0085, U+2028, U+2029 into one space) runs **after** the rules that produce the value, so it can only merge.
- The rules that remove the space between Chinese characters, and between Chinese and Latin text, run **a second time on the final result** of a single-line value whose inner quotes are removed (names, relation endpoints, types, keywords). Removing a quote next to a Chinese character can leave such a space behind (`Apple "苹果"` → `Apple 苹果`), which the first run was too early to see, while the unquoted spelling gives `Apple苹果`. The second run comes after the collapse, the strip and the numeric filters, so it is a function of the previous result and can only merge. The extraction parsers cut a name to `DEFAULT_ENTITY_NAME_MAX_LENGTH` characters and `DEFAULT_ENTITY_NAME_MAX_BYTES` bytes, and the stored key is the cut name, so they run the second pass **after the cut** (`_finalize_extracted_identifier`, with `normalize_entity_name(..., final_space_pass=False)` before it). Run before the cut, a pass that shortens a name lets two spellings that used to be cut to one key be cut to two: with `p = "A" * 255`, `p + " B"` and `p + ' "苹果"'` were both stored as `p + " "`, and the second would become `p + "苹"`. A future rule that changes a name's length has the same problem: run before the cut, it can split names even when it only merges uncut ones.
- The interpunct rule is such a rule. The same values write the Korean interpunct `ㆍ` (U+318D HANGUL LETTER ARAEA) as `·` (U+00B7 MIDDLE DOT): Korean statutes and official documents use the letter as the interpunct (`남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률`), and an LLM copies it in some chunks and writes `·` in others, which gave one statute two nodes. It runs last, after the second pass, so it is a function of the previous result and can only merge. It makes a name shorter in bytes (3 to 2), so the extraction parsers run it after the cut too, behind the second pass. Run before the cut, it would split: with `p = "苹" * 169`, `p + "ㆍㆍA"` and `p + "ㆍㆍ苹"` were both stored as `p + "ㆍ"`, and would become `p + "··A"` and `p + "··"`. A name without `ㆍ` is unchanged. An entity named after the letter itself (`ㆍ`, a Middle Korean vowel) becomes `·` too: accepted, because such names are rare and the rule still only merges.
- The Hangul quote rule removes the straight quotes `"` and `'` next to a Hangul syllable (U+AC00 to U+D7A3), as the quote rule does next to a Chinese character: `"삼성"전자` and `삼성전자` were two nodes for one company, while `“삼성”전자` already became `삼성전자` because curly quotes are always removed. No space is removed, since Korean separates words with spaces (`Apple "사과"` → `Apple 사과`). It runs last, after the interpunct rule, so it is a function of the previous result and can only merge; it makes a name shorter, so the extraction parsers run it after the cut too. Accepted limits, shared with the Chinese quote rule where it has them: a quote whose only neighbours are Latin text or a space stays, so `"LG"전자` becomes `"LG전자`, still not `LG전자`; an apostrophe next to a syllable goes too (`철수's` → `철수s`); and only precomposed syllables count, so a quote next to a lone jamo (`ㅋㅋ`) or to decomposed (NFD) Hangul stays. Each leaves names apart that could be one, or changes how a name reads, and none splits.
- Descriptions are not identifiers and are free to change: there, tags and line break characters become `\n`.

### Accepted residue

An object stored under a name the current rules no longer produce (`Acme\nCorp`, `Acme  Corp`) is not migrated: a new extraction of the same entity lands on the merged name, a second node next to the old one. Harmless in direction (an extra node, nothing deleted). Manual edits and merges still reach the old node because `aedit_entity` / `amerge_entities` try the exact spelling before the normalized one, which is also the way to fold the two together.

### Accepted split: JSON identifiers that are not strings

The JSON extraction parser (`_json_extraction_field_text` in `lightrag/operate.py`) once read every identifier with `str()`, so a JSON `null` name or endpoint became `None` and an array became its Python repr (`["Marie Curie"]` → `['Marie Curie']`). It now drops a `null`, a several-item array and an object, and reads a one-item array as its item. That splits two pairs that used to be equal: `null` and the string `"None"`, and `["Marie Curie"]` and the string `"['Marie Curie']"`. The string forms are kept as written, because a string is the model's own text and nothing says it was a repr.

The split was accepted once, against the rule above, because the alternatives were worse for good: keeping the old rules stores a `None` entity and repr-named entities for every such reply from now on, and making the new rules a function of the old result would drop a real entity named `None` and rewrite bracketed strings, turning an old `str()` artifact into a permanent naming rule.

- **What is affected**: only a stored node named `None` or named like a Python list or dict repr, and only when its cached replies contain both the JSON form and the string form. A deletion rebuild of such a node keeps the string-form records alone, so the facts of the JSON-form records are dropped from its description. Any other node is unaffected.
- **Recovery**: reprocess the documents behind the node as in [Recovery from name drift](#recovery-from-name-drift), or fold the node into the correctly named one with `amerge_entities`.
- **Not a precedent**: later changes to identifier parsing follow the rule above.
