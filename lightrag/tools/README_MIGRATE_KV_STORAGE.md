# KV and Doc-Status Storage Migration

Offline tool for moving one workspace's document data from `JsonKVStorage` /
`JsonDocStatusStorage` to `PGKVStorage` / `PGDocStatusStorage` without
re-indexing the documents. Supported pairs:

| Source | Target |
| --- | --- |
| `JsonKVStorage` (+ `JsonDocStatusStorage`) | `PGKVStorage` (+ `PGDocStatusStorage`) |

It moves the eight parts that describe a workspace's documents, together:

| Part | Holds |
| --- | --- |
| `full_docs` | the parsed document text |
| `text_chunks` | the chunks, with their `llm_cache_list` |
| `full_entities`, `full_relations` | each document's write-ahead anchors |
| `entity_chunks`, `relation_chunks` | chunk tracking per entity and relation |
| `chunk_kg_refs` | the entities and relations extracted from each chunk |
| `doc_status` | status, chunk list, dates, and `metadata` |

They move as one unit or not at all. Together they carry the deletion recovery
state (the anchors, chunk tracking, and the `kg_write_state` / purge journals
inside `doc_status.metadata`, see
[PurgeRecoveryContract.md](../../docs/design/PurgeRecoveryContract.md)), so a
target holding only some of them could not finish an interrupted deletion.
Every row keeps its id and every field PostgreSQL stores; `metadata` is copied
verbatim (see [What PostgreSQL does not keep](#what-postgresql-does-not-keep)).

The tool uses the public storage API only (`iter_rows`, `get_by_ids`,
`get_docs_by_statuses` and `get_status_counts` to read; `upsert` to write;
`delete` to undo; `drop` for `--force-empty-target`). It issues no raw SQL.

Other data has its own tool and is **not** moved by this one:

| Data | Tool |
| --- | --- |
| LLM cache | [README_MIGRATE_LLM_CACHE.md](README_MIGRATE_LLM_CACHE.md) |
| Graph | [README_MIGRATE_GRAPH_STORAGE.md](README_MIGRATE_GRAPH_STORAGE.md) |
| Vectors | [README_REBUILD_VDB.md](README_REBUILD_VDB.md) |
| Configuration storage | [README_MIGRATE_CONFIG.md](README_MIGRATE_CONFIG.md) |

## Before you run it

**Stop every LightRAG process that serves the workspace.** The JSON storages
keep their rows in memory and rewrite whole files, so a running server can
change the source while it is read. The tool takes the workspace directory's
claim for the whole run and refuses while another process holds it. Only a
server whose **configuration** storage is JSON takes that claim: a server
running with `LIGHTRAG_CONFIG_STORAGE` set to a database backend holds no
claim, so the tool cannot see it, even though its KV and doc-status data are
still the JSON files being read. On a filesystem without working locks (some
NFS and SMB mounts) the claim cannot be taken either, and a warning is logged.
In both cases only you can make sure nothing is running.

**The target must be empty for the workspace**, part by part. A non-empty part
is refused before anything is written. `--force-empty-target` drops the eight
target parts of that workspace instead (only those eight: the graph, the
vectors, the LLM cache and the configuration are left alone).

**One workspace per run, with the same name on both sides.** `--workspace`
(default: the `WORKSPACE` variable) selects the JSON directory
`WORKING_DIR/<workspace>` and the PostgreSQL workspace; it must be a single
directory name (no `/`, `.` or `..`). The `WORKSPACE` default is sanitized as
the server does (`my-project` becomes `my_project`), so the tool opens the
workspace the server serves; an explicit `--workspace` is used exactly as
written. An empty workspace
means the JSON files directly under `WORKING_DIR` and the PostgreSQL workspace
`default`. `POSTGRES_WORKSPACE`, or `workspace` under `[postgres]` in
`config.ini`, outranks the name PostgreSQL is given, so the tool refuses a run
in which either one names a different workspace, before it connects.

The tool reads `.env` from the **current directory** without overriding
variables already set, like the server. Run it from the directory the server
is started from, so `WORKING_DIR` and the `POSTGRES_*` variables are the
server's.

## Usage

```bash
# Dry run (default): reads and checks everything, writes nothing.
# Initializing PostgreSQL still creates its tables if they are missing.
python -m lightrag.tools.migrate_kv_storage --workspace my_ws

# Perform the migration.
python -m lightrag.tools.migrate_kv_storage --workspace my_ws --apply

# Compare the target with the source again; writes nothing. Only meaningful
# before a server has written to the target.
python -m lightrag.tools.migrate_kv_storage --workspace my_ws --verify
```

| Option | Meaning |
| --- | --- |
| `--apply` | Perform the migration |
| `--verify` | Compare an already migrated target with the source |
| `--workspace` | The workspace to migrate (default: `WORKSPACE`, sanitized as the server does) |
| `--force-empty-target` | Drop the eight target parts instead of refusing a non-empty target |
| `--batch-size` | Rows per read page and per write batch (default 200) |
| `--source-backend`, `--target-backend` | The pair; only the one above is accepted |

The tool prints one JSON report and exits 0 on success and 1 on any refusal
or failure (2 for a command-line usage error). On a stdout that is not UTF-8
(a Windows code-page pipe), non-ASCII text in the report is written as
`\uXXXX` escapes, which parse to the same JSON. The report lists the row count
per part, whether the result was verified, `dropped_fields`: the source
fields PostgreSQL has no column for, with how many rows held each (see below),
and `filled_fields`: the legacy rows given a `file_path` (see the next section).

## What it checks, and what happens on failure

Before writing, the tool reads every source row and refuses the whole run when:

- a row lacks a field PostgreSQL requires (it would fail mid-write, or, for
  `doc_status`, be skipped while the write reports success);
- a `doc_status` date cannot be parsed (PostgreSQL would store NULL);
- a value cannot be stored faithfully in PostgreSQL text or JSONB (NUL,
  lone surrogates, NaN, infinities, negative zero);
- a value does not fit its PostgreSQL column: a non-text value in a text
  column, text longer than a fixed-width column holds (an id over 255
  characters, a `content_summary` over 255, a `status` over 64, ...), a count
  or index that is not an integer in 32-bit range, or a `chunk_options`,
  `heading` or `sidecar` that is not an object (PostgreSQL reads it back as
  `{}`). These would otherwise fail part-way through the write, after
  `--force-empty-target` had already dropped the old target rows;
- a `doc_status` row has a status LightRAG does not know, so the listing by
  status would be incomplete;
- the source workspace directory does not exist, or holds no rows at all
  (usually a wrong `WORKING_DIR` or `--workspace`).

A workspace from an older LightRAG that has no `full_entities`,
`full_relations`, `entity_chunks` or `relation_chunks` yet migrates with those
parts empty. The server's startup migration fills them from the graph on its
first start on PostgreSQL, exactly as it would have on JSON.
A `doc_status` row with no `file_path`, or an empty one, is written as
`no-file-path`, which is what LightRAG already shows for it. A `processed` row
with `multimodal_processed: false` (written by RAG-Anything) is written as
`preprocessed`, the status LightRAG already shows for it: PostgreSQL has no
column for the flag. Both are counted in the report under `filled_fields`.

It writes `doc_status` last, so a run that stops part-way never leaves a status
row pointing at chunks that were not written. It then reads every part back
and compares every kept field of every row, type for type.

If a write or the verification fails, or the run is interrupted, the tool
deletes exactly the ids it wrote (exact because the target was empty) and
reports `compensated: true`. If that cleanup itself fails, the report says
`compensation_error` and lists `written_ids` to delete by hand. An interrupted
run prints the same report before it exits. The source is only read, never
written.

## What PostgreSQL does not keep

PostgreSQL stores fixed columns per part. Fields with no column are dropped and
counted in `dropped_fields`; LightRAG reads none of them back from a stored row:

- `text_chunks`: `split_part`, `split_total` and `split_type` (written when a
  chunk had to be split), and the `source_id` / `status` of chunks inserted
  through `insert_custom_kg`.
- Every part: `create_time` and `update_time` are managed by the storage and
  are set anew by PostgreSQL. `doc_status` `created_at` / `updated_at`, the
  dates shown in the WebUI, are kept.

## Switching the server over

After a successful run:

1. Move the LLM cache with `python -m lightrag.tools.migrate_llm_cache` (JSON
   to PostgreSQL, same workspace). Without it nothing breaks, but a later
   deletion re-extracts the surviving chunks with the LLM instead of reusing
   the cache.
2. Set `LIGHTRAG_KV_STORAGE=PGKVStorage` and
   `LIGHTRAG_DOC_STATUS_STORAGE=PGDocStatusStorage`.
3. Decide where the configuration storage lives. It follows
   `LIGHTRAG_KV_STORAGE` when `LIGHTRAG_CONFIG_STORAGE` is unset, and the
   server refuses to start when that differs from the backend recorded in
   `config_storage_anchor.json`. Either keep it on JSON with
   `LIGHTRAG_CONFIG_STORAGE=JsonKVStorage`, or move it first with
   `lightrag-migrate-config` ([README_MIGRATE_CONFIG.md](README_MIGRATE_CONFIG.md)).
4. Keep `INPUT_DIR` where it is. `full_docs.sidecar_location` holds absolute
   `file://` paths to each document's parsed files there, and they are copied
   as they are. A server that cannot reach them (another host, or a container
   without that mount) skips the parsed files instead of failing.
5. Leave the graph and vector settings as they were, unless you move those
   too with their own tools (see the table above). The graph and the vectors
   are keyed by the same entity, relation and chunk ids, so they stay valid
   alongside the migrated KV data.

Keep the JSON files until the server has run on PostgreSQL for a while; the
tool never deletes them.
