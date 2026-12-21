# `doc_ids` in the knowledge-graph query modes

`QueryParam.doc_ids` restricts a query to selected documents. In `naive` mode
the chunk vector storage filters its own search (see
[Restricting a query to documents](../ProgramingWithCore.md#restricting-a-query-to-documents-doc_ids)).
The graph modes (`local`, `global`, `hybrid`, `mix`) cannot do that: the entity
and relation vector stores hold objects that several documents share, and no
object row records which documents it came from. This document describes how
the graph modes answer from the selection instead, what they do not filter, and
which alternatives were rejected. The code is `lightrag/query_doc_scope.py`,
called from `lightrag/operate.py`; nothing in it runs without `doc_ids`.

## The chunk-first funnel

Constants are in `query_doc_scope.py`. `k` is `top_k`; `k_c` is `chunk_top_k`,
or `top_k` when unset.

1. **Pool.** Up to three filtered chunk searches, all with `doc_ids`: the
   question, the low-level keywords (local, hybrid, mix) and the high-level
   keywords (global, hybrid, mix). Each asks for `POOL_WIDENING × k_c` (5×)
   rows under the store's own `cosine_better_than_threshold`. Every row is
   checked again (`full_doc_id` in the selection; an outside row is dropped
   and logged as an error, by the same check `naive` uses). A text given to
   two searches (the keyword fallback) is searched once. The lists are merged
   rank by rank into one pool.
2. **Sub-graph.** One batched read of the pool's `chunk_kg_refs` rows (the
   chunk → objects forward index, see *Chunk → objects forward index* in
   [PurgeRecoveryContract.md](PurgeRecoveryContract.md)). Walking the pool in
   order gives the entities and relations its chunks name, each with the pool
   chunks that name it ("support"). Each kind stops taking new objects at
   `MAX_SUBGRAPH_OBJECTS` (2000); objects already taken keep collecting
   support.
3. **Ranking.** Local retrieval ranks the sub-graph's entities, global the
   sub-graph's relations, by cosine similarity between the query embedding and
   each object's stored vector (read by id in batches of
   `VECTOR_FETCH_BATCH`, `VECTOR_FETCH_CONCURRENCY` at a time), keeping scores
   at or above the store's threshold, best `k`. This is an exact cosine over
   the vectors `get_vectors_by_ids` returns, so it ranks as the store's own
   search would, except for an ANN index's approximation and near-ties (see
   *Accepted residues*). The kept objects' vector rows are read back
   (`get_by_ids_strict`, aligned with the ids) so the context gets the
   stored row, its `created_at` included. A relation stored under both endpoint
   orders takes one place, by its better vector. Every built-in vector storage
   has both reads; a custom one without `get_by_ids_strict` (the base class
   raises `StorageCapabilityError`) fails a graph-mode `doc_ids` query at this
   step instead of being refused before retrieval.
4. **Relations of local entities, entities of global relations.** Local
   retrieval reads the kept entities' edges as usual
   (`get_ranked_edges_batch` under the relation candidate limit) and keeps an
   edge only when a chunk of the selection names it: it is in the sub-graph,
   or its `source_id` names a pool chunk, or a `source_id` chunk belongs to a
   selected document. The check runs before local and global relations are
   merged, so a dropped edge takes no place in the merge's interleave, and a
   dropped edge is not replaced by the next candidate. Global retrieval keeps
   only the endpoints the sub-graph holds.
5. **Chunk check.** Every entity and relation that reaches the context is a
   copy whose `source_id` lists only chunks of the selected documents, and
   whose `file_path` is rebuilt from those chunks. The candidates are the
   record's own `source_id` chunks, then its support (`source_id` is capped at
   write time, so a pool chunk can be missing from it). A record left with no
   chunk is dropped. The `VECTOR` / `WEIGHT` chunk pick then runs unchanged
   on those lists. In `mix`, the vector chunks are the first `k_c` rows of the
   question's filtered search.
6. **Final check.** After the chunk merge, a chunk outside the selection is
   dropped and logged as an error. No correct path produces one; it is a
   backstop, like the row check in step 1.
7. **Cache.** The answer cache key carries the sorted selection, only when
   `doc_ids` is set, so every other key is unchanged.

Reads per query, beyond an unfiltered one: up to three filtered chunk
searches, one forward-index read, the vector reads of the sub-graph (at most
2000 objects of the ranked kind), one vector row read of the kept objects, and
up to three `text_chunks` reads of source chunks (step 4 for local edges,
step 5 for entities and for relations; each reads only chunks not read yet,
so a chunk is read once per query).

Those `text_chunks` reads fetch whole rows, content included: the KV interface
has no read of `full_doc_id` alone. Step 4 reads the source chunks of every
local edge that is neither in the sub-graph nor names a pool chunk, so its row
count follows the relation candidate limit times the edges' `source_id`
length, not `top_k`: a kept hub entity with a few thousand edges can cost a
few thousand rows while only a few dozen relations reach the context. With the
limit disabled (`ENABLE_RELATION_CANDIDATE_LIMIT=false`) nothing bounds it,
just as nothing bounds the edge read itself.

## Strict descriptions

With `doc_ids_strict=True`, step 5 also scores the selected source chunks
against the question in batches. The VECTOR picker reuses those scores.
Each object contributes its nearest five chunks, breaking ties in source
order and placing missing vectors last. If the query embedding is unavailable,
source order determines the five. The limit applies before cache lookup.

The query reads these chunks again for their current `llm_cache_list` and
checks their document IDs before parsing. Identical chunks can share a cache
row whose first writer belongs to another document. The selected chunk's
cache list establishes attribution. The deletion rebuild parser reads each
initial extraction and gleaning. Matching uses the normalized entity name or
unordered endpoint pair. Distinct descriptions follow similarity order, then
extraction order. The first matching type and distinct relation keyword strings
replace merged metadata before token fitting.

A cache miss or rename can leave no matching record. The query reports the
counts once, omits those objects and keeps their selected chunks eligible.
It never summarizes or re-extracts. Only objects whose original source list
was empty or contained just `manual_creation` or `UNKNOWN` retain stored text,
even when a forward row supplies support. Edits to sourced objects cannot be
separated from merged text. Strict answers have a separate cache key, including
the rendered graph context so changes to extraction availability take effect.

## Limits

- **Default descriptions span documents.** An entity or relation description is a
  summary written across every document that mentions the object. The filter
  decides which objects and which chunks reach the context, not what a
  description says; a description can mention facts from an unselected
  document.
- **It is not access control.** It narrows relevance; workspaces are the
  isolation mechanism.

## Accepted residues

- **Data indexed before the forward index existed has no rows.** Its chunks
  can still be pool chunks (and `mix` vector chunks), but they name no
  entities or relations, so a graph-mode query over such documents returns
  fewer objects or none. The query logs a warning with the count and the tool
  name; `lightrag-rebuild-chunk-kg-refs` fills the rows
  ([README](../../lightrag/tools/README_REBUILD_CHUNK_KG_REFS.md)) and moves
  the corpus version, so answers cached without them are not served again.
- **Rows record extraction, not later graph edits.** A renamed or merged
  entity is missing from the sub-graph until the rebuild tool runs again: its
  old name has no vector and scores nothing. If the old name is later reused
  by a new entity, the stale row brings that entity in, with the row's pool
  chunk as its support: one extra object, the harmless direction.
  `ainsert_custom_kg` writes no rows either. This is the forward index's
  own residue, stated in the purge contract; the query only reads the rows.
- **The forward-index read is a plain batch read.** Every built-in KV backend
  raises on a failed read, so a failure fails the query rather than shrinking
  the sub-graph. A custom backend that returns `None` for an unreadable row
  makes that chunk count as "no row" for that query.
- **A vector read that fails partially is skipped for that query.**
  `OpenSearchVectorDBStorage.get_vectors_by_ids` logs a transport error and
  returns the vectors it read. An object whose vector is missing scores
  nothing for that query. The unfiltered `VECTOR` chunk pick already reads
  chunk vectors the same way.
- **Near-ties can order differently from the store's own search.** A store
  may return a compressed copy from `get_vectors_by_ids` while its search
  scores full-precision vectors: `NanoVectorDBStorage` decodes a float16 copy,
  and the scores then differ by about 1e-5. Objects whose scores are that
  close can swap places, which can also move one record across the
  `top_k` or token-budget cut. Measured on the 86-document store behind the
  RFC numbers, against a simulation that ranks with the store's search: every
  object that moved was within 2e-5 of the cut.
- **A dropped edge is not replaced.** Step 4 reads within the relation
  candidate limit, so a local query can show fewer relations than an
  unfiltered one; reading further candidates would make the cost unbounded on
  a hub entity.
- **Very large selections are bounded, not exhaustive.** The pool is
  `5 × k_c` rows per search and the sub-graph at most 2000 objects per kind,
  so an object that only chunks ranked below the pool name is not a
  candidate. The bounds are constants, not configuration.
- **MongoDB can miss chunks of a very large selection.** Its filtered
  `$vectorSearch` gathers `numCandidates` at 10 times the limit (at most
  10,000, Atlas's ceiling); an unfiltered search keeps `max(limit, 100)`.
  Measured on Atlas Local 8 with synthetic clustered vectors (384
  dimensions, 100 chunks per document) and random queries, recall against
  an exact search of the selection: the pool searches (limit 100 and 200)
  went from a mean of 95.0% and 97.8% to 100% for a 30,000-row selection of
  a 100k store, and from 67.2% and 76.0% to 100% for a 90,000-row selection
  of a 300k store. The gain is not Atlas falling back to an exact search:
  at limit 100 on the 100k store it searched only 3% of the selection
  exactly and still reached 100% (Atlas decides that share itself; it
  ranged from 3% to 84% across these cases). A `naive` search at the default
  limit of 20 gains less (95.0% to 97.1%, and 77.2% to 89.5%). No search
  returned a row outside the selection, so the filter stays exact; only the
  ranking is approximate. The wider pool costs latency on the largest
  selections: the median at limit 100 on the 300k store went from 20 to
  34 ms, where an exact search of the selection took 29 ms.

## Rejected alternatives

- **Post-filtering an unfiltered graph search** (search entities and
  relations store-wide, then keep those a selected document names). A small
  selection's objects are rarely in a store-wide top `k`, so the result
  shrinks to nothing as the corpus grows; widening the search to compensate
  has no bound that works for every selection size.
- **Per-object document lists in the vector stores.** Needs a schema change
  and a backfill on every vector backend, and a write on every object each
  time a document is added or deleted.
- **Confirming each forward-index miss with a strict read**, or one strict
  read when every row is missing. It separates "unreadable" from "not
  indexed" on a backend that does not raise, at the cost of a second read on
  every query over legacy data; every built-in backend already raises.
