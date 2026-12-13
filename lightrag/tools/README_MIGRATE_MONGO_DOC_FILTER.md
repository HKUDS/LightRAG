# MongoDB `doc_ids` Index Migration Tool

`lightrag-migrate-mongo-doc-filter` adds `full_doc_id` as a filter field to an
existing MongoDB chunk vector index, so that `QueryParam.doc_ids` (and the REST
`doc_ids` field) can filter the chunk vector search by document.

## When do I need this?

Atlas Vector Search accepts a `$vectorSearch` filter only on a field the index
declares as a `filter` field. LightRAG declares `full_doc_id` in every chunk
index it creates. A chunk index created by an earlier release does not have it,
and the server does not change that index at startup: rebuilding it would stop
every vector query on the collection until the build ends. Instead the server
keeps serving unfiltered queries and refuses `doc_ids` with a message naming
this tool.

You do not need it for a new deployment, for an index that already declares the
field, or for backends other than MongoDB.

## What it does

For ONE workspace's chunk index (`chunks` collection):

1. Reads the index. Missing, or Atlas already serving the field (proven by a
   filtered search): nothing to do. A field submitted earlier that is still
   building is waited for, not submitted again.
2. Asks Atlas to update the index in place. Atlas documents that the old
   index keeps serving queries while the new version builds. A build with the
   field that failed in an earlier run is retried the same way, unless you
   pass `--recreate`.
3. Only with `--recreate`, and only if Atlas refuses the update or the build
   with the field already failed: drops the index and creates it again.
   **Every vector query on the collection, unfiltered ones included, fails
   until the new index is built** (6 to 30 seconds per 100,000 chunks of 384
   dimensions on a laptop with MongoDB Atlas Local; longer on larger
   collections). The tool says so and asks you to type `recreate` first;
   `--yes` skips the question.
4. Waits until Atlas serves the field (`READY`), then runs a filtered
   `$vectorSearch` to prove it. Only then does it report success. A build that
   fails stops the wait at once, with Atlas's reason; rerun with `--recreate`
   if retrying in place does not help. A connection error or a time limit on
   the update request is never followed by a drop.

If creating the index fails after the drop, the index stays dropped and the
tool says so (exit 1). Restart the server: it creates the index, with the
filter field, at startup. A rerun of the tool does not create it.

It never changes documents or vectors, and never touches another workspace or
the entity and relation indexes.

A running server needs no restart: before refusing `doc_ids` it re-reads the
index, so it accepts them from the first query after Atlas serves the field.

`/documents/clear` also adds the field: the collection is empty then, so the
server rebuilds a chunk index without it, and the tool is not needed. The
build of an empty index is short (about a second on Atlas Local), and vector
queries fail until it ends.

## Usage

```bash
lightrag-migrate-mongo-doc-filter                 # in-place update only
lightrag-migrate-mongo-doc-filter --recreate      # fall back to drop + recreate
lightrag-migrate-mongo-doc-filter --workspace my_space --recreate --yes
python -m lightrag.tools.migrate_mongo_doc_filter
```

| Option | Meaning |
|---|---|
| `--workspace NAME` | Exact workspace name (an empty string for the default workspace). If omitted, `WORKSPACE` is normalized as the server does. `MONGODB_WORKSPACE` still overrides it, as in the server. |
| `--recreate` | If Atlas refuses the in-place update, or a build with the field already failed, drop and recreate the index (query outage, see above). |
| `--yes` | Do not ask before recreating. Without a terminal, `--recreate` needs it. |
| `--timeout SECONDS` | How long to wait for the build (default 3600). A timeout exits 1; rerun the tool to keep waiting. |

It reads the same `.env` / environment as the server: `MONGO_URI`,
`MONGO_DATABASE`, `WORKSPACE`, `MONGODB_WORKSPACE`.

Exit code 0 means the index declares the field and a filtered search succeeds
(or there was nothing to do); 1 means it does not yet, and the output says why.

## Notes

- MongoDB Atlas Local (`mongodb/mongodb-atlas-local`) rejects in-place updates
  of vector indexes (`"mappings" is required`), so there only `--recreate`
  works. Atlas documents in-place updates of vector indexes; this tool tries
  that first everywhere.
- Run it while the server is stopped or idle if you use `--recreate`, or accept
  that its vector queries fail during the build.
