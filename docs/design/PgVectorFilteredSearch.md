# PostgreSQL filtered vector search (iterative index scan)

Status: mitigation, not a guarantee. This document states what
`PostgreSQLDB.iterative_scan_statement`, `ef_search_statement` and
`_fetch_with_iterative_scan` fix, what they leave, and why.

## The defect

`chunks` / `entities` / `relationships` queries are

```sql
WHERE workspace = $1 AND content_vector <=> $q < $t
ORDER BY content_vector <=> $q LIMIT $k
```

while the HNSW index is global: one table holds every workspace. When the
planner walks the index, it receives only the `hnsw.ef_search` (default 40)
nearest candidates of the *whole table* and applies `workspace` afterwards. A
workspace holding a small share of the table gets about `40 x share` rows, i.e.
usually **0 rows and no error**.

## What the setting does

`SET hnsw.iterative_scan = strict_order` (pgvector >= 0.8) lets the index scan
resume and fetch further batches until `LIMIT` is satisfied, or a scan budget
is exhausted. `strict_order` keeps nearest-first order and the distance bound;
`relaxed_order` may return rows out of order and is not acceptable here.

It is applied with **`SET LOCAL` in the query's own transaction**
(`_fetch_with_iterative_scan`: `BEGIN`, `SET LOCAL`, the query, `COMMIT`), not
as a session setting at connection init or pool reset. Behind a
transaction-pooling proxy (PgBouncer / Supavisor in transaction mode, a
deployment `env.example` already anticipates) the backend that took a session
`SET` can be returned to the proxy before the `SELECT`, which then runs with
the scan off and no error. A setting made in the same transaction as the query
is the only one guaranteed to be in force when the scan runs, in session and
transaction pooling alike, and nothing has to be replayed after `RESET ALL`.

Cost: two to three extra round trips per vector query (measured locally, trivial
statement: 0.3 ms to 1.3 ms; the absolute figure grows with network latency,
against scans that already take 5-30 ms). The setting is plain `SET LOCAL`;
do not `LOAD 'vector'` first. A not-yet-loaded extension GUC is kept as a
placeholder and adopted when the library loads, whereas `LOAD` is refused for
non-superusers (managed databases).

If the `SET LOCAL` fails, only that transaction is aborted: the failure is
logged once and the query runs without the setting, as before this change.
A failure of the query itself is re-raised and does not fall back to a plain
query. The normal transient-error retry around `PostgreSQLDB.query`
(`_run_with_retry`) still applies to it, as to every other query.

### Old pgvector (< 0.8)

The parameter does not exist, and the failure is **silent on a new
connection**: `SET hnsw.<unknown>` is accepted as a placeholder and only
dropped when the library first loads, with a server-side `WARNING`; the client
sees no exception. Once the library is loaded on the connection the same
`SET` raises `InvalidNameError`. The outcome therefore cannot be read from the
exception, so the extension version is probed once at startup
(`_probe_iterative_scan_support`): below 0.8 the `SET` is skipped and one
warning is logged. If the version cannot be read, the `SET LOCAL` is still
attempted and its failure falls back as described above.

## Measured behaviour

PostgreSQL 18.4, pgvector 0.8.6, 212,240 rows of 16-d random vectors, HNSW
`m=16`, `LIMIT 20`, 15 queries per cell. `off` is the behaviour before the
change.

Threshold loose (every row qualifies), mean rows returned / median latency:

| workspace share (rows) | off | strict_order | strict + `max_scan_tuples=200k` + `work_mem=64MB` |
|---|---|---|---|
| 4.7% (10,000) | 1.9 rows / 1 ms | 20 / 5 ms | 20 / 5 ms |
| 0.94% (2,000) | 0.3 / 1 ms | 20 / 18 ms | 20 / 21 ms |
| 0.09% (200) | 0.0 / 1 ms | 16 / 31 ms | 20 / 127 ms |
| 0.02% (40) | 0.0 / 1 ms | 3 / 30 ms | 20 / 568 ms |

Threshold tight (almost no row qualifies): 0 rows in every configuration, but
latency rises from ~1 ms to ~30 ms, because the scan runs to its budget before
giving up.

## HNSW candidate list (ef_search)

`hnsw.ef_search` (default 40) is also the size of each scan batch, and so a
bound on the query's `LIMIT` that has nothing to do with workspaces: without
iterative scan an HNSW query returns at most `ef_search` rows. A `top_k` of
60 or 100 then silently returns 40, however many rows qualify. With
`strict_order` the rows are complete, but the first batch was searched with a
narrower candidate list, so recall is lower.

`PostgreSQLDB.ef_search_statement(top_k)` therefore raises the setting to the
query's `top_k` for HNSW and HNSW_HALFVEC, in the same transaction and the
same round trip as the iterative-scan `SET LOCAL`:

```sql
SELECT set_config('hnsw.ef_search',
  GREATEST(COALESCE(NULLIF(current_setting('hnsw.ef_search', true), '')::int, 40), <top_k>)::text,
  true)
```

* **It only raises.** A plain `SET LOCAL hnsw.ef_search = <top_k>` would
  lower a value the operator configured (`ALTER ROLE` / `ALTER DATABASE` /
  `POSTGRES_SERVER_SETTINGS`), so the value in force is kept when larger.
  `NULLIF(..., '')` covers a connection where the library is not loaded yet:
  after one transaction-local `set_config` the placeholder reads `''`, not
  `NULL`, until the library loads.
* **It is capped at 1000**, the GUC's maximum; a larger value raises and
  would fail the query. A `top_k` above 1000 (possible through the core API;
  the REST API caps it at 1000) relies on the iterative scan for the rest.
* **pgvector < 0.8** gets it too: there it is the only bound that can be
  widened.
* A failure of the combined statement falls back to a plain query, as above,
  losing both settings for that query (logged once).

Measured (PostgreSQL 18.4, pgvector 0.8.6, 50,000 rows of 32-d random vectors,
HNSW `m=16`, single workspace, `LIMIT 100`, 10 queries; recall against the
exact top 100):

| configuration | rows | recall |
|---|---|---|
| iterative scan off, `ef_search=40` (pgvector < 0.8, before) | 40 | 0.40 |
| iterative scan off, `ef_search=100` | 100 | 0.89 |
| `strict_order`, `ef_search=40` (before) | 100 | 0.78 |
| `strict_order`, `ef_search=100` | 100 | 0.89 |

Also verified on a real connection: an operator value of 200 stays 200 for
`top_k=100` and becomes 500 for `top_k=500`, and is back to 200 after the
transaction; `top_k=5000` sets 1000 without error. The cost is the candidate
list itself: a larger `top_k` searches more of the graph, as it should.
Random vectors are a hard case; real embeddings usually show a smaller recall
gap.

## What remains

1. **Very small workspaces.** The scan is bounded by `hnsw.max_scan_tuples`
   (default 20,000) *and* by memory (`work_mem` x `hnsw.scan_mem_multiplier`).
   Raising only one of them changes nothing; both must be raised. The cost is
   the latency above, paid by every query.
2. **Latency on "few qualify" queries.** Where fewer than `LIMIT` rows satisfy
   the distance threshold (common for entities / relationships), the scan always
   runs to its budget. A ~30 ms floor replaces ~1 ms. This was measured on a
   small table; larger rows or dimensions cost more.
3. **VCHORDRQ** is not covered; its filtering behaviour was not examined.
4. **IVFFlat is covered, with a weaker guarantee** (see below).
5. **pgvector < 0.8** keeps the old filtering behaviour (a warning is logged);
   only its `ef_search` is widened.

## IVFFlat

IVFFlat has the same defect: it scans `ivfflat.probes` lists (default 1 of
`lists`) and filters afterwards. Measured (212,240 rows, `lists=100`,
`LIMIT 20`, threshold loose):

| workspace share (rows) | default (`probes=1`) | `relaxed_order` |
|---|---|---|
| 4.7% (10,000) | 20 rows | 20 rows |
| 0.94% (2,000) | 19.1 rows | 20 rows |
| 0.09% (200) | **2.1 rows** | 20 rows (14.6 ms vs 2.4 ms) |

IVFFlat accepts **only** `relaxed_order`; `strict_order` is ignored with a
server WARNING. Under `relaxed_order` the rows are **not in distance order**
(30 of 30 sampled queries) and the planner adds no sort, so the result would
break the nearest-first contract the callers rely on. The IVFFlat query is
therefore wrapped (`_with_distance_resort`):

```sql
WITH relaxed AS MATERIALIZED (<template> + distance AS _distance)
SELECT * FROM relaxed ORDER BY _distance + 0
```

This is the pgvector-documented remedy. `MATERIALIZED` forces the scan to
finish before the sort, and `+ 0` keeps the planner from deciding the sort is
redundant because the index "already" ordered the rows. It restores *order* only: which rows
make the top `LIMIT` is still decided by the approximate scan, as it always was
for an ANN index. The helper column is removed before rows reach callers.

## Rejected / deferred

* Raising `max_scan_tuples` / `work_mem` by default: the table above shows the
  price, and the right value depends on the deployment's workspace-size
  distribution.
* Partitioning by workspace or per-workspace partial indexes: the structural
  fix (the query becomes tenant-local, as Qdrant's tenant index does in
  `VectorSpaceProvenance.md`), at the cost of DDL per workspace. Deferred.
* Materialising the workspace first (`WITH scoped AS MATERIALIZED ...`): exact,
  but linear in the workspace size on every query.

## Filtering chunks by document (`doc_ids`)

`QueryParam.doc_ids` adds `AND full_doc_id = ANY($5::varchar[])` to the
`chunks` query. A selection is usually far smaller than a workspace, so it is
the defect above at its worst: the iterative scan walks the global index and
stops at its budget long before it has met a few documents' rows.

`PGVectorStorage.setup_table` therefore ensures a btree on
`(workspace, full_doc_id)` for every chunk table, new or existing
(`_ensure_doc_filter_index`). With it the planner chooses per query: an exact
scan of the selection's rows when they are few, the vector index when they are
many.

The build is a plain `CREATE INDEX IF NOT EXISTS` in one transaction that
first takes `pg_advisory_xact_lock` on the index name and re-reads the
catalog, all on one pooled connection:

* **Servers starting together take turns.** The later ones wait for the lock,
  find the index valid and stop.
* **It holds behind a transaction-pooling proxy** (PgBouncer / Supavisor in
  transaction mode, see the iterative-scan section above): the proxy keeps a
  transaction on one backend, so the lock, the re-read and the build cannot
  land on different backends. A session-level lock would not survive it, for
  the reason `PostgresLegacyVectorMigration.md` gives.
* **A failed build leaves nothing behind.** It rolls back, and the next start
  tries again.
* **One connection, never a second.** Nothing after the acquire goes through
  `db.query` / `db.execute`: with `POSTGRES_MAX_CONNECTIONS=1` a second acquire
  would wait forever for the one already held.

Rejected:

* **`CREATE INDEX CONCURRENTLY`**, which keeps writes going during the build.
  It cannot run inside a transaction, so its coordination has to be a session
  lock, which a transaction-pooling proxy breaks. Without coordination, three
  servers running `CREATE INDEX CONCURRENTLY IF NOT EXISTS` on one table
  together deadlocked in 3 of 3 runs (PostgreSQL 18, 2,000,000 rows): the
  server that was building was the deadlock victim and left an `INVALID`
  index, which the others had skipped as existing.
* **Dropping an `INVALID` index.** None is left by this method now, so one
  comes from a `CONCURRENTLY` run outside LightRAG, which may still be in
  progress. It is reported with the command to drop it, never dropped.

Accepted residue: writes to the chunk table wait for the build, once, at the
first start after the upgrade; reads do not. Measured with the method itself,
three servers starting together, each with a pool of one connection, a writer
inserting throughout (PostgreSQL 18, 2,000,000 rows, a 1.1 GB table): the
index was built once and valid, and the slowest insert waited 2.0-2.4 s with
the table in the operating system's cache. Right after the bulk load the first
read of the table also set its hint bits, and the build took 12 s. The wait
grows with the table. Every later start costs one catalog lookup.

Measured on pgvector 1.0.0 / PostgreSQL 16, 200,000 chunks x 384 dimensions in
2,000 documents, HNSW `m=16, ef_construction=64`, `top_k=20`, 10 queries per
size; recall is against an exact search of the selection:

| Selected documents (rows) | no btree, threshold 0.2 | no btree, no threshold | btree, no threshold |
|---|---|---|---|
| 1 (100) | 100% (0 rows qualify) | 55% | 100%, 1 ms |
| 10 (1,000) | 98% | 18% | 100%, 2 ms |
| 100 (10,000) | 84% | 82% | 100%, 8 ms |
| 1,000 (100,000) | 76% | 80% | 100%, 75 ms |
| 2,000 (all) | 98% | 76% | 100%, 127 ms |

What remains:

* Between the two plans (a selection too large for the exact scan to be
  chosen, too small for the index to find its rows quickly) recall is that of
  the iterative scan; a live check at 30 of 300 documents gave 91%. It is
  bounded by the same settings as *What remains* above.
* No-DDL mode (`POSTGRES_AUTO_MIGRATE=false`) creates no index; the filter
  still works, at the recall of the "no btree" columns. `docs/PostgreSQLNoDDL.md`
  lists the index for administrators.
* A failed index build is logged as a warning and leaves the same state, as
  does a start that skips because another server holds the lock, until that
  server's build completes.
* The same live check passed with `IVFFLAT` (through the re-sort wrapper) and
  `HNSW_HALFVEC`: no row outside the selection, distance order kept. At 30 of
  300 documents recall was 79% with `IVFFLAT` (its probes bound it, as for an
  unfiltered search) and 92% with `HNSW_HALFVEC`. `VCHORDRQ` is unexamined.

## Index choice for multi-workspace deployments

When many workspaces share one vector table, prefer **`HNSW` or
`HNSW_HALFVEC` with pgvector >= 0.8**: a strict-order iterative scan, no
re-sort, no ordering caveat. `IVFFLAT` is protected too but relies on the
re-sort wrapper and on `ivfflat.probes` for recall. `VCHORDRQ` is unexamined.
A single-workspace deployment is not exposed to this defect whatever the index.

### When the shared table is the wrong shape: Qdrant

The defect exists because workspaces share one global ANN index and the
workspace filter runs after it. Iterative scan reduces the symptom; it does not
remove the shape. For a deployment with many workspaces, or many small ones next
to a large one, the backend built around tenant-local search is the structural
answer:

* `QdrantVectorDBStorage` keeps all workspaces in one collection but tags every
  point with `workspace_id`, indexes that field as a tenant
  (`KeywordIndexParams(is_tenant=True)`), and builds the collection with
  `HnswConfigDiff(m=0, payload_m=16)`: **no global graph, one graph per tenant**.
  A workspace-filtered query is tenant-local by construction, so it cannot hit
  this defect and needs no scan budget. See `VectorSpaceProvenance.md`.
* `MilvusVectorDBStorage` is not exposed either, for a different reason: it
  uses one collection per workspace (`{workspace}_{namespace}_{model_suffix}`),
  so there is no shared index. Its cost is collection count, not recall.

What this is **not** a recommendation about:

* **It is about multiple workspaces, not multiple Gunicorn workers.** Worker
  processes only need a network-reachable store; PostgreSQL, Qdrant and Milvus
  are all fine, and the file-backed stores are the ones that are not.
* **It is not free.** PGVectorStorage can share one PostgreSQL with the KV,
  graph (AGE) and doc-status stores; Qdrant adds a second system to operate,
  back up and monitor. Changing the vector backend means rebuilding the vector
  data (a full re-embedding, e.g. `lightrag-rebuild-vdb` against the new backend); the other three stores are unaffected.
* **Latency and recall were not measured here.** The Qdrant argument is
  structural (what the index can and cannot return), not a benchmark.

Pick PostgreSQL + HNSW (pgvector >= 0.8) when workspaces are few or large and a
single database is worth more than tenant-local search; pick Qdrant when the
workspace count is large, sizes are very uneven, or the defect above has
already been observed.
