# File-Backed Snapshot Contract

Read this before changing `lightrag/kg/nano_vector_db_impl.py`,
`lightrag/kg/faiss_impl.py`, `lightrag/kg/json_kv_impl.py`,
`lightrag/kg/json_doc_status_impl.py`, or `lightrag/kg/file_fingerprint.py`.

Four storages keep their data in process memory and persist it by rewriting a
whole file. Two of them — `NanoVectorDBStorage` and `FaissVectorDBStorage` —
share one design and are documented together here. The other two,
`JsonKVStorage` and `JsonDocStatusStorage`, use a *fundamentally different*
cross-process model and are covered in their own section; compare carefully
before changing either side.

The graph store, `NetworkXStorage`, is the fifth file-backed storage and the
one that behaves differently on a write conflict. Its contract is
[NetworkXSingleWriterContract.md](NetworkXSingleWriterContract.md), and the
comparison between the two is
[the section below](#why-these-backends-never-decline-a-stale-write).

## Scope

All five file-backed storages are supported for **small-scale testing and
validation only**. Production deployments run server-backed storages. The cost
of a whole-file rewrite is therefore not a consideration, and no change to these
files may be justified by — or blocked on — it.

## The vector backends

`NanoVectorDBStorage` and `FaissVectorDBStorage`.

### Storage model

`NanoVectorDBStorage` keeps a single `NanoVectorDB` instance in process memory
and serializes its full state to one JSON file at
`working_dir/[workspace/]vdb_<namespace>.json`.

`FaissVectorDBStorage` splits its state across two fields — `self._index` (the
Faiss index) and `self._id_to_meta` (`dict[int_faiss_id, metadata]`) — and two
files per `(workspace, namespace)`:

* `working_dir/[workspace/]faiss_index_<namespace>.index` — the Faiss index,
  binary, written by `faiss.write_index`.
* `…<namespace>.index.meta.json` — `_id_to_meta` as JSON, **without** the
  `__vector__` field; vectors are reconstructed from the index on load.

Cosine similarity is obtained by storing L2-normalized vectors in an
`IndexFlatIP` (inner-product search over normalized vectors is cosine).

In both cases the file(s) are the **only** cross-process synchronization surface
— no shared memory, no message bus, no network channel. Cross-process visibility
is mediated by (a) an atomic file write at commit time and (b) a per-namespace
`storage_updated` flag distributed through `lightrag.kg.shared_storage`.

**Faiss cross-file atomicity is not guaranteed.** The two `atomic_write` renames
in `_save_faiss_index` are independent, so a crash between them can leave
`.index` and `.meta.json` referring to different snapshots. `_load_faiss_index`
tolerates both directions: `meta > index` rows are dropped silently;
`index > meta` — the more dangerous case — is logged as a warning but **not**
auto-repaired, so orphan vectors remain in the loaded index, unreachable through
custom-id lookups. Repair semantics (truncate index vs rebuild meta) are
deliberately left to a follow-up.

### Unreadable state is fail-loud (Nano and Faiss)

State that exists but cannot be read back — truncated or overwritten by a
crashed, killed, or disk-full writer — is a **fail-loud** condition in both
vector storages: `_build_client` / `_load_faiss_index` raise
`CorruptStorageSnapshotError` (chaining the underlying error) at startup and
on every reader reload, and never drop or rebuild the files themselves.

The bar is reconstituting the payload, not parsing one layer of it. Nano
refuses a damaged base64 matrix and a matrix whose length no longer divides
the row width exactly as it refuses malformed JSON; Faiss refuses whatever
`faiss.read_index` rejects, an unparseable `.meta.json`, and a `.meta.json`
that is ABSENT beside a present index (the metadata is the pair's commit
marker, so its absence contradicts the index that is there). It also refuses a
`.space.json` provenance marker that is present but not JSON: reading that one
as "not recorded" is the single answer that lets a same-dimension model swap
through, on the very file kept to catch it. What is not corruption: no index
at all (a first start), an ABSENT `.space.json` or a marker payload this
version cannot interpret (absent evidence never refuses, or every pre-upgrade
store is refused), an embedding-space mismatch (its own typed refusal), and an
I/O or permission failure, which propagates as itself — the recovery below
destroys a container, and data that was merely unreachable for a moment must
not be destroyed.

Telling those last two apart cannot be done on exception type alone. Nano
reads through Python, so a permission failure arrives as `PermissionError`
and falls outside its caught set by construction. `faiss.read_index` runs in
C++ and reports EVERY failure as a bare `RuntimeError` — a truncated index
and one the OS refused to open are the same type with different text — so
that path re-asks the question in Python (`_raise_if_unreadable`) before it
labels anything corrupt. Residue: the probe runs after the failure, so a
fault that clears in between reads as corruption; that direction still costs
only a confirmed, backed-up rebuild, while the reverse silently destroys an
intact index.

A backup holds the same documents and metadata as the store it copies and is
kept indefinitely, so it must never be more readable than what it copies —
and not "eventually": from the instant the file exists. `lightrag/private_file.py`
owns that, and its rule is that the restriction goes IN to the creation call
rather than being applied to a file that already exists. A backup that cannot
be created private, or cannot be proven private, removes itself and aborts the
recovery with the originals intact (`PrivateFileError`).

On POSIX the mechanism is the mode: `os.open` with 0600, which the umask can
only narrow, verified from the open descriptor.

On Windows the mode carries none of this — `os.open` there sets the read-only
ATTRIBUTE and writes no ACL, so the file would appear carrying the parent
directory's inherited entries. Tightening afterwards does not repair that,
and this is the part worth remembering: **Windows checks access when a handle
is OPENED**, so a process that opened the file during the window keeps reading
through that handle after any later tightening succeeds, including rows
written after it. Creating the file empty does not help either, and `O_EXCL`
refuses to create over an existing file without granting exclusive ACCESS to
the one it creates. So the Windows path uses `CreateFileW` with a
`SECURITY_ATTRIBUTES` descriptor built from `O:<sid>D:P(A;;FA;;;<sid>)` — the
SID read from the process's own access token, never from `USERNAME` — and
`dwShareMode=0`, then reads the DACL back off that same handle before handing
it to Python via `msvcrt.open_osfhandle`. The two settings cover different
windows and neither substitutes for the other: the DACL governs every open
after this one, including long after the handle closes, while the share mode
stops a second handle being opened while the copy is in flight. A filesystem
that does not persist ACLs fails the read-back and is refused rather than
silently storing the data unprotected. Three details there are load-bearing and each
was got wrong once. The SID comes from the thread token and falls back to the
process token ONLY on `ERROR_NO_TOKEN` — any other failure would grant the
file to a different identity than the one that owns it. A failed
`CreateFileW` is recognised by comparing against `c_void_p(-1).value` rather
than `-1`: a pointer restype returns the unsigned bit pattern, so the literal
comparison reads every failure as a success and the cleanup that follows
deletes whatever file was already at that path. And the SID in the DACL read
back is compared by VALUE (`ConvertStringSidToSidW` + `EqualSid`), never as
text: Windows abbreviates any account with a well-known alias on the way out,
so a file created by the built-in Administrator is written as
`S-1-5-21-…-500` and read back as `LA`. Text comparison refuses every file
that account creates while passing for an ordinary user whose SID has no
alias — green locally, red on the runner.

Which source files exist is decided by OPENING them and catching
`FileNotFoundError` from that one call, never by a prior `exists()`. Only that
one exception means "this half of a torn pair is missing"; a permission fault
or a vanished directory names a file whose rows still exist and are not being
preserved, so it aborts. A failure partway through leaves every source
untouched, the backups that completed durable, and no stub for the one that
did not.

Because the mode carries none of this on Windows, a `0600` assertion proves
nothing there and `chmod(0)` does not revoke read access, so the tests relying
on either are POSIX-only. The native behaviour runs alongside the vector deletion tests in
`.github/workflows/windows-storage.yml` on `windows-latest`. Both groups share
one dependency setup and run serially. The job also fails if a required
Windows-only case is missing, skipped or failed in the combined JUnit report.

**A refusal's `artifacts` must cover every file that storage's `drop()`
removes.** That is the whole protocol in one line: the tool backs up
`artifacts` and then calls `drop()`, so a file in the second set and not the
first is destroyed with nothing holding it. `artifacts` is therefore stated by
each raiser, never derived from `container` — the two answer different
questions, and Faiss refusing on its marker names one file as the container
and three as the scope. The field has no default for that reason: a storage
that grows a sidecar must say so rather than inherit a guess that was only
ever right for a single-file store. The other half of that separation is
that `container` must name the file that actually failed, which a multi-file
store cannot work out after the fact: `json.JSONDecodeError` carries no
`filename`, so the Faiss load path remembers which file it is reading rather
than defaulting to the `.index` it opened first — a garbled `.meta.json`
otherwise sends the operator to inspect an intact index. `RuntimeError` is the
one thing attributed by type instead, because only faiss raises it.

A backup failure aborts without deleting anything. A refusal that names NO
local file is refused recovery outright: nothing can be preserved, so nothing may be destroyed. Backups
survive failed and successful rebuilds; operators decide when they can be
removed. An accessible source is not proof that it contains every original
row. Keep every writer stopped throughout; restart only after the rebuilt
data and its embedding baseline are committed. No manual file move or
preliminary server restart is required.

Accepted residues:

* A failed backup may leave a partial backup sibling, while the originals stay
  intact. A member that does not exist is skipped, not fabricated.
* A failure after a successful backup/drop may leave an empty or partially
  rebuilt vector target; its backups are retained, its baseline is not
  advanced on failure, and rerunning the offline rebuild converges.
* Faiss's reload path resets `_index` to an empty index *before* it loads, so
  a refusal there leaves that empty index in the field. It is never served:
  the refusal happens before the fingerprint is adopted and before the
  `storage_updated` flag is consumed, so every later access re-enters the
  reload and raises again. Normal startup and reader reloads never perform the
  recovery above.

### Concurrency invariants

The code is correct *only* while all three hold.

1. **Single writer per workspace.** The document pipeline's `busy` /
   `destructive_busy` flags (see
   [PipelineConcurrencyContract.md](PipelineConcurrencyContract.md)) guarantee
   at most one process performs `upsert` / `delete` / `index_done_callback` at
   any time. Every other process is read-only with respect to this storage.
2. **Eventual consistency is sufficient.** Read-only processes only need to
   observe the writer's data *after* the writer's `index_done_callback`
   completes. Reads landing in the gap between a writer's in-memory mutation and
   its commit may legitimately return the pre-update snapshot.
3. **Mutations are synchronous and stay on the event loop.** Under a
   single-threaded asyncio loop, `client.upsert` / `client.query` /
   `client.delete` (Nano) and `index.add` / `index.remove_ids` /
   `self._id_to_meta` mutations (Faiss) cannot be preempted by another
   coroutine, which gives them implicit mutual exclusion. This is why the
   methods do not hold `_storage_lock` while calling into them.

   Faiss has one part that runs in a worker thread, `_save_faiss_index`, and it
   is compatible with the invariant because it only READS: it takes its
   `self._id_to_meta` snapshot on the loop before offloading, and reads
   `self._index` while holding `_storage_lock`, which excludes every mutation
   above. The only unlocked Faiss access, `query`'s `index.search`, is a read as
   well. Moving a MUTATION — or an unsnapshotted dict iteration — into the pool
   would break the invariant and would require widening the lock scope instead.

### Cross-process sync protocol

Two independent tests decide whether this process holds a current snapshot,
OR-ed at the one place that asks (`_reload_client_from_disk_locked` /
`_reload_index_from_disk_locked`). They are not redundant — their blind spots do
not overlap. The mechanism lives in `lightrag.kg.file_fingerprint`; the canonical
prose is the same-named section of
[NetworkXSingleWriterContract.md](NetworkXSingleWriterContract.md#cross-process-sync-protocol).

* **Authoritative channel — the file fingerprint.** `(st_mtime_ns, st_size)`
  against what this process recorded when it last loaded or wrote the file.
  State, not an event: nothing consumes it and a failed notification cannot lose
  it. Blind spot: two commits inside one filesystem timestamp tick with
  identical sizes.
* **Accelerator channel — the `storage_updated` flag.** Read first, because a
  `True` value already answers the question. `set_all_update_flags` publishes it
  with one Manager RPC per process, so a partial publication leaves a peer
  unnotified — that loss is its blind spot, and it is what the file channel
  exists for. In exchange it covers the fingerprint's tick collision, which needs
  a healthy, fast-committing system.

**Faiss: both files must have moved** for a change to count. The publication
renames them one at a time, so a pair where only one moved does not describe a
single state, and reloading THAT is the corruption vector — `_load_faiss_index`
binds every in-range metadata row to whatever vector the other file now holds. A
partial change therefore reports "no change" and this process keeps the older
self-consistent snapshot until the writer's retry completes the set (see
`file_fingerprint.peer_commit_detected`).

#### Writer side (`index_done_callback` / `finalize`)

1. Atomically write the in-memory state to disk (`atomic_write` swaps a tmp file
   into place; for Faiss, per file — cross-file atomicity is best-effort).
2. Record the fingerprint of what was just written, so this process does not
   later read its own save as a peer's. Done inside `_save_to_disk_locked` /
   `_save_faiss_index` — before the caller's bookkeeping, because that publishes
   through the manager and can fail, while this is a local `stat`.
3. `set_all_update_flags` flips every process's `storage_updated` flag
   (including the writer's own), then reset the writer's own flag to `False`.

**Faiss, on a FAILED save, adopts the pair anyway.** Step 1 is two
`atomic_write` calls, so a failure between them publishes a MISMATCHED pair — a
new `.index` beside the previous `.meta.json` — which is this process's own
doing, not a peer's. The in-memory index plus the redo logs are the authority
the retry writes from; reloading the mismatched pair instead would bind one
row's metadata to another's vector, and the replay would then delete the wrong
one. This is the opposite direction from `NetworkXStorage`, which reloads after a
failed save because it has no redo log, making its in-memory graph the
untrustworthy side. (It does not reach that reload by invalidating its
fingerprint — the file did not move, so the fingerprint still describes it — but
through a process-local `_recovery_reload_pending` flag.)

Adoption covers the failing writer only. Every OTHER process is covered by the
both-files-must-move rule above: they never recorded this pair, so nothing local
tells them the publication was interrupted; only the shape of the change on disk
does.

#### Reader and writer side

1. Inside `_storage_lock`, test the flag; if it is `False`, test the fingerprint.
2. On either, **fully reload**. Nano re-parses the entire JSON file and rebuilds
   a fresh in-memory matrix; Faiss re-inits `self._index` from `IndexFlatIP`,
   clears `self._id_to_meta`, and calls `_load_faiss_index` to re-parse both
   files. Neither library has an incremental sync API.
3. Record the new fingerprint **and** reset the flag, whichever channel fired.

### Why these backends never decline a stale write

`NetworkXStorage` refuses to save when the file has moved past its snapshot,
because it has no way to keep the mutation. Here the write path is
**reload-then-replay**: `index_done_callback` reloads the peer's snapshot and
`_flush_pending_locked` replays the pending buffer and the `_unsaved_upserts` /
`_unsaved_deletes` redo logs on top of it, so both sides survive and there is
nothing to report as a failure.

Replay is idempotent: an unchanged file matches by fingerprint and writes
nothing, and a genuinely newer row under the same id is declined by
`_resident_supersedes_redo`.

Consequently the flush-failure propagation `NetworkXStorage` needs — a declined
commit must not be acknowledged as durable, see `LightRAG._flush_storages` — has
no counterpart here.

**`NanoVectorDBStorage.adopt_vector_space` is a write path and follows the same
rule**, which is easy to miss because it looks like metadata. Nano keeps the
embedding-space marker in the *same JSON object as the rows*, so stamping it
rewrites the whole namespace; and it is called immediately after an embedding
probe allowed to take 30 seconds, which is an unusually wide window for a peer
to commit into. It therefore reloads and replays under the lock before saving,
exactly like `index_done_callback`, and sets certification *after* the reload —
`_reload_client_from_disk_locked` re-derives certification from the snapshot it
loads, so setting it first would have the reload discard the probe's verdict.

`FaissVectorDBStorage.adopt_vector_space` has no such hazard and deliberately
does not reconcile: its marker is a separate sidecar that is not part of the
fenced `.index` / `.meta.json` publication, so adopting leaves the pair and its
fingerprint untouched and there is nothing a peer could lose.

The reason the graph store cannot do the same is recorded in
[its contract](NetworkXSingleWriterContract.md#why-not-reload-then-replay-as-the-vector-backends-do):
these buffers hold complete rows keyed by id, so replaying is last-writer-wins
per id, which is already their contract; graph payloads are accumulate-over-read
and replaying one drops the evidence a peer accumulated.

### Accepted residues

See *Consistency without transactions* in `AGENTS.md` — a documented residue is a
decision, an undocumented one is a defect.

* The tick collision above, **and** the notification lost for this process: the
  peer commit is not observed. Recovery: the next commit by any process flips
  the flag and changes the fingerprint; the redo logs mean this process's own
  rows are replayed rather than lost either way.
* A `stat` this process cannot perform (for Faiss, on either file): the file
  channel reports "no change" and the fence degrades to the flag alone, i.e. to
  the behaviour that predates it. See `kg.file_fingerprint` for why the other
  direction is worse.

### Lock scope

`_storage_lock` is a per-`(namespace, workspace)` keyed lock spanning both
intra-process coroutines and inter-process workers. It wraps only the *reload*
and *commit* critical sections, not every `client.xxx` call. Operating outside
the lock is safe *because of invariant 3* — if that premise is ever broken
(mutations moved to a thread pool, or the library swapped for an async one), the
lock scope must be widened to cover the mutation/read itself.

Faiss wraps, specifically: `_get_index` reload checks; pending-buffer mutations
in `upsert` and pending-buffer reads in `get_by_id` / `get_by_ids` /
`get_vectors_by_ids`; the single critical section in `index_done_callback` and
`finalize` (reload → flush → save → notify); the pending-cancel + rebuild
sections in `delete` / `delete_entity_relation`; and the entire `drop` body.

The lock is **non-reentrant**, so `_flush_pending_locked` /
`_remove_faiss_ids_locked` / `_save_faiss_index` /
`_reload_index_from_disk_locked` all require the caller to already hold it and
never re-enter via `_get_index` — the last of these runs its writes in a worker
thread, where re-entering would deadlock on a lock the caller already holds.

**Caveat — synchronous `client_storage` reads.** `client_storage` is a
synchronous property and does not go through `_get_index` / `_get_client`, so in
a reader process it can return data older than the latest committed snapshot
until some other method triggers a reload. The async read methods funnel through
the reload check after consulting the pending buffer, so they observe the latest
on-disk snapshot.

### Deferred-embedding protocol

`upsert` does **not** call the embedding model. It only buffers a pending doc
(content-bearing record + `vector=None`) in the minimal `self._pending_upserts`
area, overwriting any prior pending doc for the same id — which also clears a
temp vector a previous `get_vectors_by_ids` may have cached. The model is called
once per id at flush time (`_flush_pending_locked`), so repeated upserts of the
same id, and many small upsert calls, embed only once. `OpenSearchVectorDBStorage`
carries the same protocol.

Embedding runs **inside `_storage_lock`** during the flush, not in `upsert`:
under the single-writer invariant this keeps the content used for embedding
consistent with the record written to disk, and prevents a destructive op from
interleaving between embed and write. The lock is non-reentrant, so
`_flush_pending_locked` requires the caller to already hold it and operates on
the client / index directly.

**Faiss vector invariant:** once a `_PendingFaissDoc.vector` is set it is an
**already-L2-normalized float32 1D ndarray** — both flush and lazy
`get_vectors_by_ids` normalize the entire batch with `faiss.normalize_L2` before
caching back, so a later flush can `vstack` and `index.add` without
re-normalizing.

Reads are read-your-writes: `get_by_id` / `get_by_ids` / `get_vectors_by_ids`
consult `_pending_upserts` first, then fall back to the materialized store.
`get_vectors_by_ids` lazily embeds a pending doc on demand and caches the vector
back for the next flush. `query` and `client_storage` see only data already
materialized — unflushed pending data is intentionally not queryable.

A flush failure (embedding error, count mismatch, or save IO error) raises
through `index_done_callback`; the pending buffer is preserved. The flush embeds
in `embedding_batch_num` batches, concurrently, through
`BaseVectorStorage._embed_pending_batches` (shared by all seven vector
backends): a batch that succeeds caches its vectors on its pending docs even
when another batch fails, and then the first failure is raised. Nothing is
materialized by a failed flush, and the next one embeds only the docs still
without a vector — so a flush larger than a provider's per-minute quota makes
progress across retries instead of re-embedding everything each time. The raised error is `PendingEmbeddingError` (from the first failed batch's error), which tells the pipeline that this flush may be re-run. A batch
whose vector count differs from its texts is a failure of that batch only. The
cached vectors live only as long as the buffer: the pipeline's batch abort
discards them with it (*Transient flush failures* in
[PipelineConcurrencyContract.md](PipelineConcurrencyContract.md)). If only the save
failed, the flushed docs have moved into the `_unsaved_upserts` redo log (record
+ cached vector) and the dirty flag stays `True`: a later commit or `finalize`
reloads whatever another writer committed meanwhile and replays the logged rows
on top — **without re-embedding**. The log is cleared only once a save lands.

### Deferred-delete protocol

`delete` mirrors the buffering above: it cancels any pending upsert for the id
and queues the id in `self._pending_deletes` instead of removing the row.
`_flush_pending_locked` applies every queued id in **one** `client.delete` call,
and does so **before** materializing pending upserts, so an id that was deleted
and re-upserted in the same batch ends up with exactly the new row.

The motivation is cost: `NanoVectorDB.delete` rebuilds the entire matrix
(`np.delete`) on every call, and the entity/relation merge stage deletes the
stale forward/reverse rows once per relation — so an eager delete copied the
whole matrix per merged relation.

**Two buffers, because the flush and the save can fail independently:**

* `_pending_deletes` — queued, not applied to the client.
* `_unsaved_deletes` — applied to the client but not yet on disk, kept as
  `id -> a fingerprint of the removed row`. This is a redo log, not a pending
  buffer.

The redo log exists because a removal that reached the client can still be
undone: if the save fails, `index_done_callback`'s unconditional reload replaces
the client with the on-disk snapshot and the row returns. Replaying the log after
that reload removes it again, so the reload stays lossless for deletes. Upserts
carry the mirror log, so a materialized-but-unsaved upsert is replayed after the
same reload.

#### Replay matches on the row, not on the id alone

Ids are content hashes, so another writer can publish a *new* row under an id we
removed, and deleting by id would destroy it. The log therefore stores
`_row_fingerprint` of the row it removed — a digest of the whole stored record,
stable across a save/reload — and a replay removes only a row that still matches
it.

A whole-second `__created_at__` is not enough on its own: `upsert` stamps
`int(time.time())`, so a rewrite inside the same second as the removed row
carries the same timestamp. A rewrite *identical* in content to the row removed
is still a distinct row version: every write also stamps its own `__write_seq__`
token (see `write_seq`), so it fingerprints differently and the replay preserves
it — whether we wrote it or another writer did. Only a row written before the
token existed is indistinguishable from the row we removed, and the replay
removes it.

#### Ordering rule for the upsert replay

An id whose stored row already fingerprints equal to the logged record has
nothing to redo. Any *other* row under that id is ordered against ours by the
`__write_seq__` token, or by whole-second `__created_at__` when one of them
predates it: a strictly newer one is left alone and our redo entry is dropped
(another writer legitimately superseded us — a reprocess of the same document
under the same content-hash id — and reverting it would undo a completed
reprocess), while an older one is overwritten by ours. Only a tie no token can
break still falls back to being overwritten by the replay.

A removal request evicts the id's redo entry (`delete` / `delete_entity` /
`delete_entity_relation`), or the replay would resurrect the row the removal just
took out.

The read paths apply that same ordering rule over the same find-all row set
(`_resolve_resident_rows`), so read-your-writes never reports a row the replay is
about to decline to restore — not even in a corrupt store where one id carries
several rows.

Ids that matched no row are not logged at all — there is nothing to persist for
them, and replaying them could only hit a row they were never meant to touch. The
log is cleared once a save lands, and an aborting batch keeps it:
`drop_pending_index_ops` discards buffered work, not removals that already
reached the client.

`delete_entity` / `delete_entity_relation` stay eager — they are off the merge
hot path — but their removals are applied-and-unsaved just the same, so they are
recorded in the log too.

#### Why the two buffers are scoped differently

`_pending_deletes` holds a *request*: the caller named an id, so the flush
removes whatever row carries that id — the by-id contract every server-backed
backend implements, and the one purge relies on to leave nothing behind.
Version-scoping a request would silently skip a delete the caller asked for, and
pinning the version at `delete` time would also put back the per-call `O(rows)`
lookup this protocol exists to remove.

`_unsaved_deletes` holds a *record* of a removal that already happened, so it is
version-scoped: replaying it must not remove a row that has since taken the id's
place.

The read-your-writes paths mirror both rules. `get_by_id` / `get_by_ids` /
`get_vectors_by_ids` consult the buffers after `_pending_upserts`: a queued id
reads as absent, while a logged one hides only the row the entry names — a
replacement the replay would preserve stays readable. An `upsert` cancels a
*queued* delete for the same id (`client.upsert` overwrites the row in place, so
applying it first would be redundant work) but never the redo log: the buffered
row may be discarded by an aborting batch before it materializes, and dropping
the entry then would leave the reload nothing to replay. `query` and
`client_storage` are unchanged: they read the materialized index, so a queued
delete still surfaces there until the flush — the same contract the Qdrant and
PostgreSQL buffers document.

Both buffers are in-memory only: they are dropped by `drop` and lost on a crash
before the flush.

#### Being replayable is what lets `finalize` reload before it retries a save

Without the logs it had to choose between skipping the reload (saving a
pre-commit snapshot over another writer's rows) and reloading (dropping its own
unsaved changes). With both logs, every retry path reloads first and replays on
top. The reload is unconditional: `finalize` runs it even when both logs are
empty and only the dirty flag is set, since a bare dirty flag still means the
in-memory state may be stale relative to disk. What a replay deliberately does
*not* restore is a row another writer has since superseded with a strictly newer
one.

### Deleting vector snapshots

Nano and Faiss attempt each removal directly and ignore only
`FileNotFoundError`. An `exists()` preflight is not a deletion verdict: a
permission failure during its stat can look like absence and would skip the
removal while reporting a successful drop. All other removal errors keep the
existing failure path, without clearing buffers or publishing a successful
reset. This includes Windows sharing violations and read-only attributes;
release the conflicting handle or correct the attribute, then retry.

Faiss still deletes the index before the metadata. Failure on the second file
is a partial deletion, reported as an error, not rolled back. Marker cleanup
is best-effort after both data files are gone: an orphan marker produces a
warning without changing the completed data deletion to a failure. A later
successful drop retries its removal. Post-deletion notification failures retain
the existing success semantics documented by each backend's `drop()`.

`tests/kg/test_vector_drop_errors.py` covers hidden existence errors and retry
semantics. `.github/workflows/windows-storage.yml` additionally exercises
real Windows handles without `FILE_SHARE_DELETE`, read-only files and Faiss
partial deletion. The native tests require no second account or assumed ACL
layout, and their JUnit report must contain the named cases without skips.

### Non-pipeline write paths

The pipeline's `busy` gate serializes `upsert` / `delete` /
`index_done_callback` called from the document ingestion and purge flows. These
entry points are **not** serialized by it and must be guarded externally:

* `drop` — gated by the API layer (the `/documents/clear` endpoint takes the
  pipeline busy reservation before invoking it).
* `delete_entity` / `delete_entity_relation` — reached from the `utils_graph.py`
  admin flows, which the WebUI exercises through the `/graph/*` endpoints.
  Admin-vs-pipeline is guarded by `check_pipeline_busy_or_raise`. Admin-vs-admin
  is not, and deliberately stays that way: these backends replay rather than
  decline, so an overlapping pair loses nothing, which is why the workspace-wide
  admin lock that `NetworkXStorage` requires is not requested here. (A rename,
  a merge and an entity deletion take it on every backend anyway, for a graph
  reason unrelated to these classes: see *Admin graph writes* in
  [PipelineConcurrencyContract.md](PipelineConcurrencyContract.md).) See
  [the admin write paths](NetworkXSingleWriterContract.md#admin-write-paths).

A flush here publishes every pending upsert buffered in this instance, not only
the caller's, so a co-tenant's unfinished sequence can become durable on someone
else's commit. Unlike the graph store these classes lose nothing to it (a peer
commit is reloaded and the buffers replayed on top), but the *timing* is still
not the caller's to choose.

### Maintenance consistency capabilities

`get_exact_count()` (the `BaseVectorStorage` capability the offline check in
`lightrag/tools/rebuild_vdb.py` compares against the source count) is
implemented on both vector backends and nowhere else yet.

* It reloads first, like every read, and then **refuses** with
  `StorageCapabilityError("unflushed_writes")` while this process holds
  anything not yet on disk: pending upserts or deletes, unsaved redo entries,
  or a dirty client/index. The answer is therefore always the size of a
  persisted snapshot, by construction rather than by the caller's promise. The
  tool runs with no writers, so in practice it never refuses there.
* It refuses on a snapshot it cannot count exactly: a Nano data collection
  that is malformed or holds a row without an id or two rows with one id; a
  Faiss index whose slot count, positions or ids disagree with its metadata
  (`index_meta_skew`). Those states are uncertainty, not proof of drift: the
  check reports `inconclusive` and does not recommend a rebuild from them.
* It never repairs or mutates what it finds.

## `JsonKVStorage` and `JsonDocStatusStorage` — shared in-memory state, no reload path

These two classes use a fundamentally different cross-process model from the
three above, which keep one in-memory copy per process and reconcile via file
reloads.

`JsonDocStatusStorage` does not inherit from `JsonKVStorage` — it reimplements
the same protocol against the same `shared_storage` primitives
(`get_namespace_data`, `namespace_init_claim`, `set_all_update_flags`,
`clear_all_update_flags`). Everything below therefore describes both, and a
change to one of them is almost always a change the other needs too. Where they
deliberately diverge is called out where it arises: the flush trigger in
[the commit trigger section](#commit-trigger-deferred-for-kv-immediate-for-doc-status),
the prep-outside-the-lock note under [Lock scope](#lock-scope-1), and the wider
read surface under
[Caveats](#caveats-vs-the-file-backed-implementations).

### Storage model

`self._data` is **not** a per-process dict — it is the value returned by
`get_namespace_data(namespace, workspace=...)`, i.e. a reference into
`shared_storage._shared_dicts`. In multiprocess mode this is a
`multiprocessing.Manager().dict()` proxy that every worker sees the **same
instance** of; in single-process mode it degrades to a plain `dict`. Either way,
a mutation in any process is *immediately* visible to every other process —
there is no reload needed.

The on-disk file at `working_dir/[workspace/]kv_store_<namespace>.json` exists
for durability only. It is the source of truth at startup and the target of
`index_done_callback` flushes, but is **not** part of the steady-state
read/write path. The configuration namespace is the one exception to that
path: its file is `working_dir/[workspace/]kv_workspace_config.json`
(`CONFIG_JSON_FILE_NAME`), one snapshot per workspace beside that
workspace's data — see *JSON configuration shards* in
[ConfigurationStorageContract.md](ConfigurationStorageContract.md).

### First-time load (`initialize`)

`namespace_init_claim` is a global init lock that yields `True` to exactly one
process per `(namespace, workspace)`. That process reads the JSON file and
populates `self._data` under `_storage_lock`. Other processes skip the load —
they will see the data through the same shared proxy.

**The load must stay inside the claim.** The flag behind it says "loaded" from
the moment it is taken, not once the data is in the shared dict, so a load that
fails would otherwise leave the namespace marked loaded and EMPTY for the life
of the process tree: the instance that hit the failure raises, and every
instance after it reads absence where the file has rows — then overwrites those
rows on the next commit, because a commit publishes the whole namespace.
Leaving the claim by exception, cancellation included, hands it back so the
next instance reads the file again. A transient read failure is recoverable; a
persistent one fails again, loudly, in the next claimer.

`try_initialize_namespace` still exists as the primitive the claim is built on,
and a caller that uses it directly owes the same release
(`release_namespace_init`).

Each instance owns at most one claim: repeated `initialize()` calls, including
concurrent calls and reinitialization after `drop()`, do not acquire extra
holds. The held-state check and successful acquisition are serialized by the
initialization lock. After `finalize()` releases the hold, that instance may
initialize again.

**Until it does, a finalized instance refuses every call**
(`StorageNotInitializedError`). The last release empties the shared dict, and
the instance still points at it: a write would land in the empty dict and its
flush would publish that over the file, dropping every row written before.
`finalize()` therefore clears the instance's namespace lock, which every
method checks before it touches the dict.

### One file per namespace per process tree

The key is `workspace:namespace`. It says nothing about which FILE backs it,
and for the JSON pair the container's identity *is* the file — so two
`working_dir` roots in one process tree meet on one in-memory copy. Ordinary
namespaces hide this behind the workspace (two tenants under different names
never collide). The `config` namespace keeps a fixed container tag as its
`workspace`, so `JsonKVStorage` keys its bookkeeping for that namespace by the
snapshot's real path instead (`<tag>@<realpath of its directory>`): several
workspaces' configuration snapshots, or two roots, open in one process tree
each get their own key.

What sharing a key costs, and what the claim asserts against: the second
instance skipped the load, read its own file's rows as **absent**, and then
published the union into whichever file flushed first — the other never being
written at all. For a baseline that loses the recorded decision (a new one
then needs fresh evidence). No lock fixes it, because nothing here is a race:
serialize the two perfectly and they still share one dict.

So the claim carries the file (`backing=`), and a second, DIFFERENT file while
the first is still held is refused with
`SharedNamespaceBackingConflictError`. Two rules follow:

- **Refused at once, allowed in turn.** The hold is given back by `finalize()`,
  and it is *counted*: a process tree's workers each hold the same namespace
  and finalize independently, so only the last one out releases it. A caller
  whose startup fails AFTER `INITIALIZED` still owes that teardown — the
  refusal is sticky, but the resources are open.
- **The flag and the data are released together.** The flag means "this
  namespace carries a file's contents", so dropping one without the other
  leaves the next instance either re-reading into rows that are already there
  (the load is `update`, not a replace) or trusting rows nobody loaded. The
  dict is emptied **in place**, never replaced: `get_namespace_data` caches the
  object per process and documents it as stable for the life of the shared
  data.

This is a process-tree guard, and only that. Two separate process trees on one
`working_dir` AND one workspace are still unsupported and still undetected here
(different workspaces use different files and are supported; see
`ServerInstanceContract.md`) — that needs a
lock on the directory itself, which is a different mechanism for a different
failure.

### Reversed flag semantics

Anyone writing (`upsert` / `delete` / `drop`):

1. Mutate `self._data` under `_storage_lock` (same lock, same dict, all
   processes see the change immediately).
2. Call `set_all_update_flags` to mark **every** process's `storage_updated`
   flag `True`. Here `True` means *"there is dirty data that still needs to be
   flushed"*, **not** *"there is fresher data on disk that I need to reload"* as
   in the file-backed classes.

Commit (`index_done_callback`):

1. Under `_storage_lock`, if `storage_updated.value` is `True`, snapshot
   `self._data` and write it to disk via `write_json` (atomic).
2. `clear_all_update_flags` — wipe every process's flag back to `False`. Because
   the in-memory state is already consistent across processes, there is nothing
   for the *other* processes to do; the clear is just a "the dirty data has been
   persisted" signal.

### Commit trigger: deferred for KV, immediate for doc-status

The protocol above is identical in both classes; *when* the flush fires is not.

`JsonKVStorage` defers every ordinary write. `upsert` and `delete` mutate shared
memory and raise the dirty flag only; the disk write happens at the pipeline's
batched `_insert_done()`. Its one extra flush is in `finalize`, and only for
`*_cache` namespaces: those churn throughout query and extract without the
pipeline necessarily ending at a commit point, so a shutdown flush is what keeps
the next run from re-paying for cached LLM calls.

`JsonDocStatusStorage` flushes synchronously from every write that changes a
document's scheduling state: `upsert`, `update_doc_status_fields`, and the
source-conflict repair each `await self.index_done_callback()` before returning.
Doc-status is the ingest pipeline's recovery anchor — if the process dies after
an in-memory upsert but before the next batch commit, the document must still be
on disk as PENDING/PROCESSING, or the next run has no record that it was ever
enqueued. Its `delete` stays deferred, because losing a deletion leaves a row
that the next purge or rescan removes again — the harmless direction under
[*Consistency without transactions*](../../AGENTS.md).

`drop` flushes synchronously in both: it is the one write whose entire point is
that the empty state is durable.

### Lock scope

Unlike the file-backed classes, which only lock reload/commit critical sections,
these classes **hold `_storage_lock` over every `self._data` access** — read or
write — because the underlying `Manager().dict()` is not free-threaded across
processes.

Two places intentionally do work outside the lock for latency reasons:

* `JsonKVStorage.upsert` performs its per-key timestamp prep loop inside the
  lock but yields to the event loop via `_cooperative_yield` between keys (safe:
  `NamespaceLock` is non-reentrant, so siblings blocked on it stay blocked).
* `JsonDocStatusStorage.upsert` prepares its caller-supplied dict (the
  `chunks_list` default) entirely outside the lock — it only mutates the input,
  not the shared store — and yields the same way while doing it.

### Commit granularity — a commit publishes the whole namespace

`index_done_callback` snapshots the entire `_data` dict and rewrites the whole
JSON file. There is no scoped or transactional commit, and adding one was
considered and rejected for the file-backed storages. So **any writer's flush
durably publishes every other writer's pending in-memory mutation in this
namespace.**

This matters most for the chunk-tracking namespaces (`entity_chunks` /
`relation_chunks`), whose rows are the authoritative attribution carriers behind
`_purge_kg_contributions`: a row and the graph object it describes live in
different stores with no transaction between them, and the forbidden ordering is
the object durable without the row. `utils_graph._persist_graph_updates` commits
the rows first for exactly that reason; a co-tenant's flush can still publish a
row early, which lands in the benign direction. The full residue is in
[the dirty-graph backstop section](NetworkXSingleWriterContract.md#accepted-residue-crash).

### Who can write

Pipeline `busy` still serializes the document ingest / purge flows, but the
*file-flush trigger* is symmetric: any process whose `storage_updated.value` is
`True` when `index_done_callback` fires will perform the write. In a
single-writer pipeline this is always the same process; if you ever permit
multiple writers, two processes may race to flush the same in-memory state —
that race is safe (both flush the same shared dict, `write_json` is atomic per
file) but wasteful, and the `clear_all_update_flags` after each flush means
subsequent re-flushes are no-ops.

### Caveats vs the file-backed implementations

* **No reload path.** If something writes to the on-disk file out of band,
  neither class will pick it up until restart. The file is only ever written by
  `index_done_callback` and read once in `initialize`.
* **No `_get_*` entry method.** Adding one would be wrong — there is nothing to
  "get fresher than", since the in-memory state is already the shared,
  authoritative view.
* **Reads must not leak the proxy.** `JsonDocStatusStorage`'s read side
  (`get_docs_by_statuses`, `get_docs_by_track_id`, `get_docs_paginated`,
  `get_doc_by_file_path`, …) is much wider than `JsonKVStorage`'s, and every
  method of it follows the same template: take `_storage_lock`, scan
  `self._data`, then `deepcopy` the row or convert it into a
  `DocProcessingStatus` before returning. Returning a live reference into the
  `Manager().dict()` proxy would hand the caller a value another process can
  mutate underneath it.
* **`write_json` may sanitize.** If sanitization happens, the on-disk JSON
  differs from what was in memory; the callback re-reads the cleaned file back
  into `self._data` under the same lock so the shared view stays consistent with
  disk.

Because nothing here can discard an uncommitted write, neither class carries a
`requires_single_writer` capability flag — see
[the admin write paths](NetworkXSingleWriterContract.md#admin-write-paths).

### Non-pipeline write paths

* `drop` — destructive, **not** serialized by either storage class. Currently
  gated by the API layer (`/documents/clear`); any new caller must hold the
  pipeline `busy` reservation. That includes the `llm_response_cache`
  namespace: `LightRAG.aclear_cache` states the contract but does not take the
  reservation, and the only REST path to it is `DELETE
  /documents?clear_llm_cache=true`, which runs inside the destructive
  reservation. A standalone endpoint that drops the whole cache is what this
  rules out — clearing mid-ingestion wipes the extraction rows in-flight
  chunks already paid for. `DELETE /documents/query_cache` is not a `drop`:
  it deletes only the `query` / `keywords` rows, which no chunk references,
  and commits through the ordered pair (see *LLM extraction cache
  reachability* in `PurgeRecoveryContract.md`).
* `upsert` / `delete` invoked from non-pipeline admin flows (cache management,
  etc.) — safe under the shared-lock model, but consumers should still respect
  the pipeline gate to avoid interleaving with batched ingest work.

## Reading a snapshot file

`JsonKVStorage`, `JsonDocStatusStorage` and `NanoVectorDBStorage` parse a whole
snapshot with `json.loads`, which takes the document as one `str`. All three
read it through `lightrag.utils.read_json_text`: the first two by way of
`load_json`, the vector store by way of `_load_nano_storage`, which stands in
for `nano_vectordb.dbs.load_storage`. `FaissVectorDBStorage` is not involved:
its metadata file is written with `json.dump`'s default `ensure_ascii=True` and
holds no character above U+007F.

### One character sets the width of the whole text

CPython stores a `str` at the width of its widest code point (PEP 393): one
byte per character up to U+00FF, two up to U+FFFF, four above. A snapshot is
mostly ASCII (base64 vectors, keys, punctuation) and is written with
`ensure_ascii=False`, so a single character of ingested text decides what every
other character costs. Loading a 200 MiB vector snapshot through a text-mode
read peaks at 625 MiB when the file is pure ASCII, 713 MiB with one CJK
character in one row and 1114 MiB with one emoji in one row (CPython 3.12,
Linux, peak RSS of a fresh process). The transient text, not the parsed data,
sets the peak of a load, and the vector store pays it again on every reload.

This is not the scaling limit [Scope](#scope) already accepts for these
storages. It multiplies the cost of a file of any size by up to four, on the
strength of one character.

### What `read_json_text` does

1. A file under 1 MiB takes the plain `utf-8-sig` text-mode read.
2. Otherwise one streaming pass counts its characters by the width they force,
   read off the UTF-8 lead bytes: ASCII, U+0080..U+00FF, U+0100..U+FFFF, above.
3. Three reads are priced in bytes of the `str` they produce: the plain one; one
   that returns each character above U+FFFF as a `\uXXXX` surrogate pair (12
   characters); one that returns each character above U+00FF as an escape (6 or
   12 characters).
4. The cheapest is taken if it is at most 75% of the plain read's size.
   Otherwise the plain read runs, exactly as before.
5. The rewriting read takes the file as bytes, replaces the chosen characters
   and decodes the result. JSON defines the escape as the same character, and
   bytes above 0x7F are valid only inside string literals, so the document
   parses to the same value.

Text that is dense in wide characters therefore keeps the plain read: a CJK
character costs two bytes in the `str` it forces and six as an escape.

Read this way, each of the three files above peaks at 625 MiB.

### Invariants

- **Same value.** `json.loads` of the returned text equals `json.loads` of a
  text-mode read of the file. The returned text is not the file's text and must
  not be compared, hashed or written back as if it were.
- **Same failures.** A file the text-mode read cannot load raises the same
  exception type here. The vector store depends on that to tell a corrupt
  snapshot from other refusals
  ([Unreadable state is fail-loud](#unreadable-state-is-fail-loud-nano-and-faiss)):
  - invalid UTF-8 raises `UnicodeDecodeError` and wins over any JSON error, as
    it does when decoding precedes parsing;
  - a lone backslash in front of a rewritten character raises
    `json.JSONDecodeError`. Rewriting it would turn an invalid escape into a
    valid escaped backslash and load a different string;
  - a file with no printable ASCII byte holds no JSON token and is left to the
    plain read, so `load_json` still treats a blank file as missing.
  - one deliberate exception: the vector store now accepts a snapshot with a
    leading UTF-8 BOM. `nano_vectordb.dbs.load_storage` opened the file as
    `utf-8` and refused one with `json.JSONDecodeError`; `read_json_text`
    drops it, as `load_json` always has. The library never writes a BOM, so
    only a hand-edited file sees the difference, and it moves from refused to
    loaded.
- **Dense text does not pay.** A file the price rule does not favour is read by
  the unchanged code path. The counting pass before it holds one 1 MiB window.

### Accepted residues

- A file of 1 MiB or more is read twice, once to count and once to load.
  A writer may swap the file between the two (`atomic_write`); the read is then
  priced on the older file, which can cost memory and never correctness, since
  any choice of characters to escape parses to the same value.
- The rewriting read holds the file's bytes and the rewritten bytes together,
  about twice the file, before the text is decoded.
- The 1 MiB floor and the 75% gain are judgment values. Neither was tuned.
- `_read_stored_dimension`, the failure path of `_build_client`, still reads in
  text mode. It runs only after a load has already been refused.
- Memory held after the load is unchanged. Only the transient shrinks.
- The rewriting read can be slower than the plain one. Each run of adjacent
  rewritten characters costs a Python-level step, so a file just past the price
  rule with many short runs (CJK text interleaved with ASCII words in every
  row) pays for them: a 237 MiB vector snapshot of 1024-dimension rows, each
  with about 600 CJK characters in mixed text, loaded in 2.1 s instead of
  1.05 s, with its peak down from 1158 MiB to 694 MiB. Files with few runs
  (a matrix-dominated snapshot, a stray emoji) load faster than before.
  Load time is not what these storages are kept for (see [Scope](#scope)).

### Rejected alternatives

- **Escape every non-ASCII character.** One rule instead of a price, and wrong
  for dense text: an accented Latin letter goes from one byte of `str` to six,
  a CJK character from two to six.
- **Write with `ensure_ascii=True`.** It does nothing for a file already on
  disk until that file is next rewritten, it doubles CJK text on disk (three
  bytes to six), and it would change the bytes of the vector snapshot.
- **A parser that needs no `str`.** A streaming or bytes-native JSON library is
  a new dependency for storages kept for small-scale use.
- **Subclass `NanoVectorDB` instead of replacing `dbs.load_storage`.** The
  library's `__post_init__` resolves `load_storage` from its module globals and
  offers no hook, so a subclass would re-implement the constructor and have to
  follow the library's changes to it.

## Writing a vector snapshot

`NanoVectorDBStorage` commits through `NanoVectorDB.save()`, which
`_save_nano_storage` replaces on the class. The library's version turns the
whole matrix into one base64 string and hands it to `json.dump`. During a save
that holds several copies of the encoded matrix, about four times the matrix on
top of the matrix itself, and the encode is a few single C calls that keep the
GIL, so the event loop stops even though the save runs in the storage-IO pool.

`_save_nano_storage` writes the same document with the matrix encoded in 3 MiB
blocks. Everything else still goes through `json.dump`.

For a 252 MiB snapshot (30000 rows of 1024 dimensions, CPython 3.12, Linux) the
memory a save adds goes from 469 MiB to 9 MiB, and the longest time another
thread waits for the GIL from 1.35 s to under 0.02 s.

### Invariants

- **Same bytes.** The file is byte-identical to the library's, so snapshots
  written before and after are interchangeable.
- **Same failures.** A record that cannot be encoded raises what `json.dump`
  raises. `atomic_write` owns the tmp file, so a failed save leaves the previous
  snapshot in place.
- **The block size is a multiple of 3.** Otherwise every block ends in padding
  and the concatenation is not the base64 of the matrix.

### The write buffer

Each write syscall releases the GIL. When another thread is running Python, as
the event loop is during ingestion, taking it back can cost a whole switch
interval (5 ms by default), and a text file with the default buffer makes a
syscall every 8 KiB. Whether the save falls into that pattern varies from run to
run: with one other thread busy, writing the same 151 MiB snapshot took between
1.2 s and 18 s with the default buffer, and 0.9 s to 1.0 s with 1 MiB.

### Accepted residues

- The file is still rewritten whole on every commit. On a disk that is already
  behind, the disk sets how long that takes, not this code.
- The 3 MiB block and the 1 MiB buffer are judgment values. Neither was tuned.
- Memory held between saves is unchanged. Only the transient shrinks.

### Rejected alternatives

- **Encode the rows one at a time with the C encoder.** It costs the same CPU
  as `json.dump` over all of them, and a row of many megabytes is then held one
  extra time and written slower.
- **A binary or chunked file format.** It would also shrink the file, but it
  needs a migration and breaks every reader of the current one.
- **Subclass `NanoVectorDB`.** The client is built in one place, but the loader
  is already replaced on the library, and one mechanism for both is easier to
  follow.

## The file fingerprint channel

`lightrag/kg/file_fingerprint.py` implements the file half of the fence for all
three reload-based storages. The mechanism lives there once, because its hazards
are in the details rather than the shape, and three copies of them is how it
rots. This section is the reasoning behind it.

### The deferred remedy for the tick collision

**Recorded here so it is not rediscovered from scratch.**: make the writer guarantee mtime monotonicity --
`stat` the target before the commit and, if `os.replace` did not advance
its mtime, bump it with `os.utime`. That would make the file channel exact
on its own. It is deliberately NOT done, because the bump has no good value on
a coarse filesystem: `+1 ns` is truncated away on a 1 s (ext3, HFS+) or 2 s
(FAT) granularity, and a whole-granule bump produces user-visible future
timestamps. It costs one extra `stat` per commit plus a rare `utime`, so
cost is not the objection. Do it only if the `_missed_notification_reloads`
counters that each storage logs ever show this window occurring in a real
deployment -- those counters are the evidence this decision waits on, which is
why the next section exists.

### `_missed_notification_reloads`: one increment per unannounced state

Each storage keeps this counter, and its contract is exactly:

    **it increments once per distinct on-disk state this process found
    unannounced -- not per detection of one, and not per attempt to reload
    out of one.**

A *state*, not a commit, and the difference is not pedantry: this is a state
channel and not a log. It can only ever ask "is the file the one I recorded?",
so several peer commits that land before this process next looks are one
observation and one increment. Reading the contract as "one per commit" is
what makes the batching below look like a defect rather than the shape of the
instrument.

It reads like a log line and is not one. It is the instrument the `os.utime`
decision above waits on, so a bias in it is not cosmetic: it silently decides
whether that work is ever judged necessary. Both directions are defects, and
review found this counter wrong in five distinct ways, each fixed in a
different place. They are indexed here because no single site shows the whole
contract, and the next person to touch any one of them will be looking at a
fragment:

1. **Do not arm a cross-process channel for a process-local fact.**
   `NetworkXStorage` recovers from a failed save by discarding its
   unpersisted graph. Arming that through `_loaded_fingerprint` made the
   file channel report a peer commit that never happened. It uses a
   process-local `_recovery_reload_pending` bool instead -- see that class's
   *Recovery reload*. (Overcount.)
2. **Classify before a reload that discharges several conditions at once.**
   That same recovery flag outranks both channels, and one reload satisfies
   all of them, so a peer commit arriving while recovery is pending would be
   handled and never counted. Every reload that could discharge it counts
   first: both recovery branches, and the failed-save handler's reload --
   the one that arms the flag when it fails. (Undercount.)
3. **Count states, not attempts.** A reload that raises leaves the reader's
   recorded fingerprint untouched, so the same commit is re-detected by every
   later call. `counts_as_a_new_lost_notification` plus each storage's
   `_counted_peer_fingerprint` makes it once-per-state. (Overcount, and it
   was unbounded.)
4. **End that marker at the reload it was protecting -- and not before.**
   Kept longer, it suppresses a state that RECURS -- a drop, a notified
   recreation, a second drop -- which is a real second loss and not the
   tick-collision residue. Cleared in each storage's `_adopt_fingerprint`,
   the single point a new state is recorded and one reached only after a load
   or commit landed. **Only when that adoption records a CONCRETE state**,
   though: `adopted(UNREADABLE)` is `None`, which means "nothing
   recorded" and against which any state reads as a change, so clearing there
   forgets which commit was counted and counts it again. The post-drop
   fingerprint is `(None,)`, a real state, so a drop still clears. (Both
   directions: undercount if kept too long, double-count if dropped too
   early.)
5. **Once a call is committed to adopting, it must not observe the file
   again.** Every step from there -- deciding there is a divergence, counting
   it, adopting the new state -- runs on ONE sample. A second observation can
   come back `UNREADABLE` while the first succeeded, and then its step is
   skipped while the adoption still happens on the good sample, erasing the
   divergence a later call would have counted. So the counting callers pass
   their sample to `divergence_detected`, to
   `counts_as_a_new_lost_notification` and to their reload alike.
   An observation *before* that point is fine and the vector backends use one:
   theirs gates the whole function and returns early, adopting nothing, so a
   failure there costs a retry rather than the event. Found twice, both after
   the commit point: first the count-vs-adopt pair, then the divergence test
   that was still re-observing. (Loss, not merely undercount.)

Two blind spots remain by design, and they are not the same kind. The five
above were neither -- they were defects.

* **The tick collision**: two commits sharing one `(st_mtime_ns, st_size)`,
  so the second raises no divergence at all. This is the residue the
  `os.utime` remedy above would remove, and it is the dangerous one -- not
  because of the count but because a commit the channel cannot see is a
  commit it cannot rescue a stale writer out of.
* **Batching**: N unannounced commits observed as one state, counted once.
  Inherent to a state channel, and the `os.utime` remedy does nothing for
  it -- monotone timestamps cannot make countable a state that was never
  observed. Only a monotonic generation persisted with the data would, which
  is a larger change than the remedy above and buys resolution rather than
  safety: batching understates how OFTEN the window occurs and cannot hide
  THAT it occurs, which is the question the counter is read to answer. So it
  is recorded here and not fixed.

Neither is an excuse for the five defects above: each of those could bias the
count in a deployment where the window occurs at all, and two could erase the
evidence outright.

The mechanism lives here, once, because its hazards are in the details rather
than the shape, and three copies of them is how it rots:

* **Sample BEFORE reading the file, never after.** A fingerprint taken after
  the parse can belong to a newer file than the one now in memory, and
  recording it would suppress the reload that newer file needs -- the one way
  this fence could *introduce* a lost write. Sampling early can only cost a
  redundant reload. Callers own this ordering; the functions cannot enforce it.
* **An unreadable `stat` is not an absent file.** `UNREADABLE` reports "no
  change" so the fence degrades to the flag alone, i.e. to the behaviour that
  predates it. Failing towards a reload instead would install an empty
  snapshot from a file it cannot read, and the next commit would serialize that
  over the real one.
* **`st_ino` is deliberately excluded.** `atomic_write` renames a tmp file
  over the target, freeing the previous inode, and the allocator hands that
  same inode straight back to the next tmp file in the directory -- measured at
  28 reuses across 30 consecutive commits. It is near-constant across commits
  and discriminates nothing. `st_size` is a helper that catches nothing on
  its own (an equal-length attribute rewrite keeps it); `mtime` carries the
  signal.
* **Single-process mode has no peer that could have committed**, so the test is
  skipped there: a divergent file means an external edit, and reloading for it
  would discard the process's own uncommitted mutations.
* **A multi-file storage must look completely published**, judged from the
  files themselves: it publishes them in a fixed order and renames the last one
  -- the commit marker -- LAST, so a completed publication leaves the marker
  STRICTLY newer than the files it commits. Reloading a torn set is the
  corruption vector, and strictness is what keeps a coarse filesystem clock
  from passing one off as complete. `paths` is therefore given in PUBLICATION
  ORDER. See `publication_complete`.

Each storage keeps its own recorded value and wires these into its reload,
commit and drop paths; see [*Cross-process sync protocol*](NetworkXSingleWriterContract.md#cross-process-sync-protocol)
for the full contract, including the accepted residues.
