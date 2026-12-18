# Rebuild the chunk → objects forward index

`lightrag-rebuild-chunk-kg-refs` writes the `chunk_kg_refs` rows of data
indexed before the forward index existed.

Ingestion writes one row per chunk: the entities and relations extracted from
it (`entity_names`, `relation_pairs`). A chunk that extracted nothing gets an
empty row, and so does every chunk of a `skip_kg` document, so a missing row
means only "indexed before the index existed".
The rows are a candidate list for queries restricted to documents; nothing
deletes or rebuilds graph data from them (see *Chunk → objects forward index*
in [PurgeRecoveryContract.md](../../docs/design/PurgeRecoveryContract.md)).

## What it does

1. Walks the graph's entities and relations, and reads each one's chunk
   tracking row (`entity_chunks` / `relation_chunks`).
2. Inverts them into chunk → names and pairs. A relation's endpoints go into
   its chunk's row, as at ingestion.
3. For each chunk present in `text_chunks`, writes the **union** of the stored
   row and the inversion. Each chunk of a PROCESSED document that no object
   names gets an empty row.

It never removes a name or a row, so it is safe to rerun.

An applied run that wrote a row moves the workspace's corpus version, a failed
run included, so `doc_ids` answers cached before the rows existed are not
served after them. If the tool reports that the version could not be updated,
clear the query cache (`DELETE /documents/query_cache`) before serving
queries.

**Tracking only.** The graph `source_id` is never used: it is a capped view of
the tracking rows and can name chunks a purge already removed. An object
without a tracking row is in no forward row. The report counts these objects
and names the first 20 on stderr. To include them, run
`lightrag-repair-chunk-tracking` (see
[README_CHUNK_TRACKING_REPAIR.md](./README_CHUNK_TRACKING_REPAIR.md)), then
run this tool again: the union adds them to the rows that already exist.

A relation whose entity name contains the tracking-key separator (`<SEP>`)
is in no row either, because its tracking key could belong to another pair.
The report counts these relations separately: repairing chunk tracking does
not change them.

## Usage

Stop every LightRAG server, worker and SDK writer of the workspace first. A
pipeline that writes while the tool runs can be overtaken by an older
inversion for the chunks it just extracted.

```bash
lightrag-rebuild-chunk-kg-refs            # dry run: counts only
lightrag-rebuild-chunk-kg-refs --apply    # write the rows
```

The tool reads `.env` and the environment like the server (`WORKING_DIR`,
`WORKSPACE`, `LIGHTRAG_KV_STORAGE`, `LIGHTRAG_GRAPH_STORAGE`,
`LIGHTRAG_DOC_STATUS_STORAGE`). It opens no vector storage and never calls the
LLM or the embedding model.

| Option | Meaning |
| --- | --- |
| `--apply` | Write the rows (default: dry run) |
| `--yes` | Confirm that every writer is stopped, without the prompt |
| `--allow-empty-graph` | Run although the graph is empty while PROCESSED documents exist |
| `--spool-dir DIR` | Directory for the temporary inversion file (default: the system temp directory) |

**Empty graph.** With an empty graph and PROCESSED documents present, the tool
refuses: a wrong `LIGHTRAG_GRAPH_STORAGE` or `WORKSPACE` would otherwise give
every chunk an empty row. Pass `--allow-empty-graph` only when the graph is
empty on purpose.

**Cost.** One graph walk, one tracking read per object, and one read of the
stored row per chunk. A batch read that misses is confirmed by a point read,
so a store where most chunks have no row yet does about one extra read per
chunk. The graph, the documents and the chunks are all read in pages of 500,
and the inversion is spooled to a temporary SQLite file, so memory does not
grow with the store; the file needs space for one entry per chunk, per
(chunk, name) and per (chunk, pair).

**Interrupted run.** The rows already written are valid. Run the tool again to
finish.

## Report

```
Graph: 1520 entities, 2380 relations
Rows written: 410 new (12 of them empty), 3 extended; 0 already complete
Chunk ids skipped, not in text_chunks: 0
```

`extended` rows already existed and gained names or pairs. `Chunk ids
skipped` counts ids that tracking names but `text_chunks` no longer holds.
