# Graph Import Tool

`lightrag-import-graph` reads a `graph.jsonl` written by
[`lightrag-export-graph`](../lightrag/tools/README_EXPORT_GRAPH.md) and writes its entities and
relations into a workspace's **empty** graph storage. Use it to restore a
backup, move a graph to another host, workspace or graph backend, or load a
graph that was edited offline. It does not merge a file into a graph that
already holds data (see [The target must be empty](#the-target-must-be-empty)).

Like the exporter, it works on **graph storage only**. It does not write
vectors, documents, chunks or the LLM cache. After an import, rebuild the
entity and relation vectors from the restored graph with
[`lightrag-rebuild-vdb`](../lightrag/tools/README_REBUILD_VDB.md).

**Stop the server (and any other writer) for the target workspace before you
import.** The tool writes to the storage directly. It does not go through the
server's pipeline or admin locks.

## Usage

```bash
# Restore into an empty workspace on the configured backend
lightrag-import-graph --input ./graph_export/graph.jsonl --workspace space1

# Validate the file and check the target, without writing
lightrag-import-graph --input graph.jsonl --dry-run

# Finish an import of the same file that failed part-way
lightrag-import-graph --input ./graph_export/graph.jsonl --workspace space1 --resume

# Then rebuild the entity and relation vectors of the same workspace
lightrag-rebuild-vdb --workspace space1
```

The tool reads the same `.env` as the server and the exporter:
`LIGHTRAG_GRAPH_STORAGE` selects the backend (or pass `--graph-storage`), its
usual connection variables locate it, and `WORKSPACE` selects the workspace
unless `--workspace` names one exactly (`--workspace ""` is the default
workspace). With `NetworkXStorage`, the GraphML file under `WORKING_DIR` is
written. `lightrag-rebuild-vdb` reads its graph backend from
`LIGHTRAG_GRAPH_STORAGE` only, so after an import with `--graph-storage`, run
it with that variable set to the same backend; the summary's `next_step` gives
the full command.

A deprecated per-storage variable (`NEO4J_WORKSPACE`, `POSTGRES_WORKSPACE`, ...
or `[postgres] workspace` in `config.ini`) outranks both. An explicit
`--workspace` that such an override would redirect is refused. A deployment that runs with one
sets `WORKSPACE` as its server does and omits `--workspace`: the graph is then
written where that server reads it, and `next_step` names the `WORKSPACE` whose
vectors to rebuild.

| Option | Default | Meaning |
|---|---|---|
| `--input` | (required) | the `graph.jsonl` to import |
| `--workspace` | `WORKSPACE` | exact workspace name |
| `--graph-storage` | `LIGHTRAG_GRAPH_STORAGE` | graph storage class |
| `--resume` | off | finish a failed run of the same file; allows a target whose every node and edge is in the file |
| `--skip-dangling-edges` | off | drop edges whose endpoint is not in the file |
| `--batch-size` | `500` | nodes or edges per storage call |
| `--dry-run` | off | validate and check the target, write nothing |

The summary is printed as JSON on stdout. Warnings go to stderr, so stdout
always parses. Exit code `0` means the import finished (or the dry run passed),
`1` means the graph storage could not be initialized, and `2` means the import
was refused and nothing was written.

## What is checked before the first write

The tool reads the whole file once before it writes anything. Any of these
refuses the import (exit code `2`), names the line, and writes nothing:

| Check | Why |
|---|---|
| The first record is a header with `format: "lightrag-graph"` and `version: 1` | the file must be an export in a version this tool reads |
| Records come in the exporter's order: header, nodes, edges | the dangling-edge check needs every node before the first edge |
| Node ids are unique and every id, `source` and `target` is a non-empty string | a duplicate would silently replace the earlier node |
| No edge has the same source and target | a graph must not contain a self-loop |
| Each undirected pair has one edge (`A->B` beside `B->A` is refused) | a graph holds one edge per pair, and backends disagree on how a second write to it combines with the first |
| Every property passes `validate_graph_attributes` | the shared rule for values every graph backend can store |
| The reserved fields have the type the graph edit API requires: `entity_type`, `description`, `keywords`, `source_id` and `file_path` are strings, `weight` is a number (a numeric string such as `"2.5"` is stored as `2.5`, as the edit API stores it) | backends parse them on write (MongoDB and OpenSearch split `source_id`), so a wrong type would fail part-way through the import |
| Every edge endpoint is a node in the file | most backends would create a bare endpoint node without properties |

An export that reported `"consistent": false` can hold dangling edges. Pass
`--skip-dangling-edges` to import the rest of the graph. The summary then
counts the skipped edges under `dangling_edges_skipped` and lists up to 20
under `dangling_edge_examples`.

Every node is written with an `entity_id` property equal to its id, because
backends look nodes up by it. A stored `entity_id` that differs from the id
(an export can carry one, and an offline edit that renames `id` leaves one
behind) is rewritten to the id, not refused: Neo4j and Memgraph merge a node
on `entity_id` and then copy the properties onto it, so keeping the old value
would rename the node and leave its edges without an endpoint. The summary
counts the rewritten nodes under `entity_id_rewritten` and lists up to 20
`[id, old entity_id]` pairs under `entity_id_rewritten_examples`.

Fields a backend adds to its own records are dropped before validation:
`_id` and `source_ids` (MongoDB and OpenSearch nodes and edges), and on edges
`source_node_id` / `target_node_id` (both), `edge_lo` / `edge_hi` (MongoDB)
and `endpoints` (OpenSearch). The target backend derives its own from
`source_id` and the endpoints, so `source_id` alone carries the provenance
(an empty one stays empty, whatever `source_ids` still listed). The validation
then checks the properties exactly as they will be written, the filled-in
`entity_id` included.

An edge `weight` below the relation's evidence count (the number of distinct
real ids in its `source_id`) is raised to that count, the same repair an edit,
a merge or a rebuild applies to a stored relation
([relation weight contract](ProgramingWithCore.md#relation-weight-contract)):
retrieval ranks by the stored weight, and an export that holds undersized
legacy rows stays importable. A negative weight on a source-less edge becomes
`0`. The summary counts the repaired edges under `weight_floor_repaired` and
lists up to 20 `[source, target, old weight]` entries under
`weight_floor_repaired_examples`. An edge without a `weight` is left without
one.

Values the exporter wrote as the strings `"NaN"`, `"Infinity"` and
`"-Infinity"` are imported as those strings (see *Non-finite numbers* in the
export README), except in `weight`, which must be a finite number: such an
edge is refused.

## The target must be empty

A target graph that already holds any node or edge is refused. This is what makes the
checks above sufficient: every node and edge is written exactly once, so what
a backend stores is the record that was validated. Writing a record over an
existing object would combine the two in a backend-specific way (some merge
properties, some replace the object), and neither the checks nor the weight
repair could vouch for the result. To combine two graphs, load both into a
workspace through the application (`insert_custom_kg`, the entity and
relation edit API), which writes the vectors along with the graph.

An export of a directed edge table (the deprecated Apache AGE backend) can
hold both `A->B` and `B->A`; the exporter reports them as
`duplicate_edge_pairs_kept`. Merge each such pair into one record before
importing, or move that graph with
[`lightrag-migrate-graph-storage`](../lightrag/tools/README_MIGRATE_GRAPH_STORAGE.md).

## Imported objects have no document provenance

An import writes the graph only. The imported entities and relations get no
chunk-tracking rows (`entity_chunks` / `relation_chunks`) and no per-document
anchors (`full_entities` / `full_relations`), and the chunks their `source_id`
names are not in the target's `text_chunks`. They therefore behave like data
inserted with `insert_custom_kg`:

- When a later document extracts an imported entity or relation that carries
  a `source_id`, its chunk tracking is seeded from the imported ids. Deleting
  that document later keeps the object, because the imported chunk ids still
  name it, but the rebuild has no record behind those ids to regenerate the
  description from, so the description keeps the deleted document's text.
- An imported object with **no** `source_id` (missing or empty) is different:
  the later document's chunks become its only tracked sources, so deleting
  that document **deletes the imported object** as well, exactly as for an
  entity created by hand without a source. Give objects that must survive a
  `source_id` before importing, or re-import them after the deletion.
When deletions must stay exact, move or restore the whole workspace (its KV,
document-status and vector stores along with the graph) instead of importing
the graph alone.

## How it writes

1. Validation pass: node ids and edge pairs go to a private temporary SQLite
   file (removed when the run ends), so memory does not grow with the graph.
2. Node pass: nodes are written with `upsert_nodes_batch`, `--batch-size` at a
   time.
3. Edge pass: edges are written with `upsert_edges_batch`, `--batch-size` at a
   time.
4. Commit: `index_done_callback` makes the writes durable. A NetworkX commit
   that is declined because another process changed the file fails the run
   instead of being reported as an import.

## When a run fails part-way

There is no transaction across the batches. If a storage error stops the run
after some batches were written, the error is printed and the exit code is not
`0`. The target then holds part of the graph. Upserts are idempotent, so
re-running the same command with `--resume` completes the import: it writes
every record of the file again, over what the failed run left.

`--resume` is not a merge. It first checks that every node and every edge in
the target is in the file and refuses the run otherwise, so it cannot be
pointed at a graph that holds other data.
