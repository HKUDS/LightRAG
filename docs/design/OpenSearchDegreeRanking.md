# OpenSearch degree ranking

How `OpenSearchGraphStorage` ranks entities by degree for
`get_knowledge_graph('*')` and `get_popular_labels`, why edge documents carry
an `endpoints` field, and which inconsistencies are accepted. Read it before
changing `_edge_endpoints`, `_ensure_edge_endpoints_ready`,
`_degree_map_from_edge_index` or any code that writes an edge document in
`lightrag/kg/opensearch_impl.py`.

## Rules at a glance

- Every write of an edge document goes through `_edge_document`, which sets
  `endpoints` to both endpoint ids. A new write path that omits it silently
  drops those edges from the ranking until the next startup backfills them.
- A write emits `endpoints` only after the field's `keyword` mapping is
  confirmed (`_edge_endpoints_mapped`). The index is `dynamic: true`, so a
  write that came first would map the field as `text`, which cannot be
  aggregated and cannot be changed without a reindex.
- `endpoints` is storage-internal. It is filtered out of
  `KnowledgeGraphEdge.properties`, like `source_node_id` and `source_ids`.
- The readiness check degrades to the legacy ranking; it never fails startup.
- The index `_meta` flag `edge_endpoints_v1` means "a backfill completed". It
  is not proof that every document carries the field, so each startup
  re-checks coverage.
- A coverage probe that fails is not a clean result, and neither is a count
  that some shards did not answer.

## The problem

Degree used to come from two `terms` aggregations on the edge index, one on
`source_node_id` and one on `target_node_id`, each returning its own top N
buckets. The ranking summed the two lists. An entity whose out-degree and
in-degree both fell outside their respective lists never reached the sort,
whatever its undirected degree was; an entity present in only one list was
ranked from half its degree. The `max_nodes` cutoff normally lands among
entities of degree 1 or 2, so an entity with one inbound and one outbound edge
outside both lists is an ordinary case on a large graph.

Sorting cannot repair this: the data the sort needs never reaches the client.

## The mechanism

An edge document carries `endpoints`, a multi-valued `keyword` field holding
both ids. A `terms` aggregation buckets by value and counts documents, so one
aggregation over `endpoints` returns one bucket per entity whose count is its
undirected degree, and its top N is the global top N. Buckets with equal
counts come back in ascending key order, which is the label tie-break of the
`BaseGraphStorage.get_knowledge_graph` contract.

Both callers ask for twice the number of entities they return. The extra
candidates replace dangling endpoint ids (an id with edge documents but no
node document), which are dropped after the ranking.

### Startup

`_ensure_edge_endpoints_ready` runs in `initialize()` after the
canonical-edge-id migration, so documents that migration writes are covered by
the same backfill:

1. An index this process creates is stamped with the flag in the create
   request: it is empty and built from the current mapping.
2. On an existing index, add the `keyword` mapping if the field is absent.
   From here on this process's writes emit the field. A field that is already
   mapped as anything else stops here: the process keeps the legacy ranking
   and emits nothing, and the index needs a reindex.
3. With the flag set, a `count` with `terminate_after=1` asks whether any
   document that has both endpoint ids lacks `endpoints`. None: ready. Some,
   or the probe failed: continue with step 4.
4. Count the documents to fill, run one scripted `update_by_query` with
   `conflicts=proceed`, and count again.
5. Only a zero recount sets the `_meta` flag and the in-process
   `_edge_endpoints_ready`. The `_meta` write spreads the existing `_meta` so
   the canonical-edge-id flag is kept.

Every count must be answered by all shards; a partial answer is treated as a
failure. While `_edge_endpoints_ready` is false, `_degree_map_from_edge_index`
uses the two legacy aggregations.

## Accepted residues

Each of these costs ranking quality only: an entity ranked from a degree lower
than its real one. None loses or corrupts an edge.

- **Rolling deploy.** A process running a release without `endpoints` can
  write or replace an edge document after the flag is set. That edge is
  outside the aggregation until the next startup of a current process, whose
  coverage check finds and backfills it. Closing the window would need a write
  fence across versions, which nothing else in this backend has.
- **A backfill longer than the client timeout** (`OPENSEARCH_TIMEOUT`, 30 s by
  default). The client gives up and the process keeps the legacy ranking, but
  the server-side task continues. The client's timeout retry may start the
  same `update_by_query` again; with `conflicts=proceed` the two runs are
  harmless. The next startup finds the index filled. On a large legacy index,
  expect the exact ranking after one restart.
- **A process that could not confirm the mapping writes edges without
  `endpoints`** (the mapping request or the read before it failed). A process
  that is ready meanwhile ranks without those edges until the next startup
  backfills them. The alternative, emitting the field unmapped, turns a
  transient failure into a `text` field that only a reindex removes.
- **A degraded process stays degraded** until its next `initialize`, even if
  another process completes the backfill meanwhile. Workers of one server can
  therefore rank differently until they are restarted.
- **Multi-shard indexes.** A `terms` aggregation merges each shard's own top
  `shard_size` buckets, so counts can be short. `shard_size` is four times
  `size` to shrink the error; a non-zero `doc_count_error_upper_bound` is
  logged once per process. The single-shard default
  (`OPENSEARCH_NUMBER_OF_SHARDS=1`) is exact.
- **Documents with only one endpoint id** are neither backfilled nor counted
  as missing. No write path produces one, and counting them would hold the
  flag back for ever.

## Rejected alternatives

- **Materialized per-node degree on the node document.** It would also rank
  isolated entities without a second pass, but every edge write and delete
  would have to maintain a counter on two other documents with no transaction,
  which adds a hot-path cost and a new way for the count to drift.
- **Exact ranking from the two legacy aggregations** by fetching exact degrees
  for the union and widening until the N-th degree exceeds the sum of the two
  cut-off counts. On the usual graph the cutoff sits in a band of equal
  degrees, where that bound never becomes strict, so the loop does not end.
- **A composite aggregation** pages every term exactly but cannot order by
  count, so it would read the whole edge index on every call.
- **Failing startup when the backfill cannot complete**, as the
  canonical-edge-id migration does. That migration has no correct fallback;
  this one has the ranking that shipped before.
