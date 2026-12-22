# HydraDB graph storage

`HydraDBGraphStorage` (`lightrag/kg/hydradb_impl.py`) stores the LightRAG
knowledge graph in [HydraDB](https://github.com/hydra-db/hydradb), a graph
database whose durable state lives in an object store. It is an **experimental,
optional** `GRAPH_STORAGE` backend. KV, vector and doc-status storage are
unaffected and are chosen independently.

It talks to HydraDB's HTTPS query API with `aiohttp`, which LightRAG already
depends on. No driver or new dependency is installed.

## Configuration

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `HYDRADB_URL` | yes | – | Base URL of the HTTP query endpoint, e.g. `https://hydradb.example:8443` |
| `HYDRADB_AUTH_TOKEN` | no | – | Bearer token; sent as `Authorization: Bearer …` when set |
| `HYDRADB_NAMESPACE` | no | `default` | Sent as `X-Graph-Namespace`; must match the node's `GRAPH_NAMESPACE` |
| `HYDRADB_GRAPH_ID` | no | `default` | Graph in the request path `/v1/graphs/{graph_id}/query` |
| `HYDRADB_CELL_ID` | no | `cell-0` | Cell every request is routed to |
| `HYDRADB_TIMEOUT` | no | `60` | Per-request timeout in seconds |

```bash
LIGHTRAG_GRAPH_STORAGE=HydraDBGraphStorage
HYDRADB_URL=http://127.0.0.1:8443
HYDRADB_AUTH_TOKEN=...
HYDRADB_NAMESPACE=local
```

## Data model

| LightRAG | HydraDB |
|---|---|
| workspace | one node label (see below) |
| entity | one vertex with a numeric `id`, plus `entity_id`, `workspace` and `data` |
| entity attributes | one JSON object in the `data` string property |
| relation (undirected) | one `LIGHTRAG_RELATES` relationship, stored low vertex id → high vertex id |
| relation attributes | one JSON object in the relationship's `data` property |

### Identity mapping

HydraDB vertices are addressed by a non-negative 64-bit integer, and LightRAG
entities by a string. The vertex id is the first 63 bits of
`SHA-256(workspace || 0x00 || entity_id)`. It is deterministic, needs no
lookup table, and is stable across processes.

HydraDB ids are **global to a graph, not scoped by label** — a `MERGE` on an id
another label already uses updates that same vertex. That is why the workspace
is part of the hash, and why collisions are checked rather than assumed away:

* Every read is anchored on the workspace label **and** compares the stored
  `entity_id` with the one asked for.
* Every node upsert first reads the target ids **without** a label anchor and
  refuses the whole batch if any id is held by another `entity_id` or another
  workspace (or by a vertex LightRAG did not write).
* Two ids that collide inside one request are refused before any I/O.

All three raise `HydraDBIdentityCollisionError`. Nothing is remapped
automatically: with 63 bits a collision is not expected in practice, and a
silent remap would make the mapping stateful.

The relationship id HydraDB's batched `MERGE` requires is derived the same way
from the stored `(low, high)` vertex pair.

### Workspace label

A workspace of ASCII letters, digits and underscores (up to 64 characters)
becomes `LightRAG_ws_<workspace>`. Any other name becomes
`LightRAG_wh_<32 hex digits of SHA-256>`, because HydraDB takes no label
parameter and the label is therefore part of the query text.

### Undirected edges on a directed store

HydraDB rejects undirected patterns. Each relation is stored once, from the
endpoint with the lower vertex id to the higher one, so `(A, B)` and `(B, A)`
address the same relationship. Adjacency and degree run one outbound and one
inbound query and add them; a self-loop is taken from the outbound side only.

## Query shapes

Every statement is one the HydraDB dialect accepts. The ones that are easy to
get wrong:

| Operation | Shape | Why this shape |
|---|---|---|
| node upsert | `UNWIND $rows AS row MERGE (n {id: row.vertex}) SET n:<label>, n.entity_id = …` | the only form that creates an edgeless node; exactly one `SET` label is mandatory |
| edge upsert | `UNWIND $rows AS row MATCH (s:<label> {id: row.s}), (d:<label> {id: row.d}) MERGE (s)-[r:T {id: row.rid}]->(d) SET r.data = row.data` | the only batch form that writes relationship properties; skips a row whose endpoint is missing |
| edge read | `MATCH (a:<label>)-[r:T]->(b) WHERE a.id IN $sources AND b.id IN $targets RETURN a.id, b.id, r.data` | the two lists select a cross product, filtered client-side |
| node delete | `UNWIND $rows AS row MATCH (n {id: row.vertex}) DETACH DELETE n` | batch node patterns cannot carry a label, so ids are resolved through the label first |
| scan | `MATCH (n:<label>) RETURN …` with `page_size` | every `MATCH` needs an anchor; the label is it |

Requests stay inside the server's admission limits: 500 rows and 512 KiB per
write batch (limits: 1024 items, 1 MiB body), 1000 ids per `IN` list (limit
10 000), pages of at most 4096 rows.

Paging resends the whole request with `cursor` and `query_id`. A HydraDB cursor
is consumed by each fetch, so a failed page is raised, never retried.

The bookmark returned by the storage instance's last write is sent with its
later reads, so a read observes that write on any node of a cluster.

## What is not supported, and what is emulated

* **Attribute merge is read-then-write.** An upsert reads the stored JSON
  object, merges the new attributes over it and writes it back. HydraDB is
  auto-commit only, so two concurrent upserts of the *same* node or edge can
  lose one writer's attributes. LightRAG's keyed entity/relation locks cover
  this inside one deployment.
* **Attributes are not individually queryable in HydraDB.** They are one JSON
  string; only `entity_id` and `workspace` are native properties.
* **`search_labels` is a client-side scan.** HydraDB rejects `CONTAINS` and
  `ENDS WITH`, so the workspace's labels are paged and filtered in Python.
* **`get_popular_labels` and the `*` graph view scan the relation set.**
  Degrees come from two grouped aggregations and are sorted client-side to get
  the contract's label tie-break; HydraDB's `algo.degree` breaks ties on the
  vertex id instead.
* **`get_knowledge_graph` from a start label** is a client-side breadth-first
  search, one batched expansion per level, bounded by `max_depth` and cut at
  `max_nodes`. HydraDB's variable-length patterns revisit vertices and cannot
  return the traversed relationships, so they are not used.
* **No `*_WORKSPACE` override and no `config.ini` section.**
* **One row larger than HydraDB's request-body limit is refused by the server**
  and surfaces as `HydraDBError`.
* **Query budgets.** HydraDB runs queries under scan and result budgets. The
  adapter cannot tell a result cut by a budget from a complete one; size the
  node's budgets for whole-workspace scans if those views are used.

## Testing

Offline tests in `tests/kg/hydradb_impl/test_hydradb_storage.py` drive the
adapter against a scripted HTTP session. Against a disposable live node:

```bash
export HYDRADB_URL=http://127.0.0.1:18443 HYDRADB_AUTH_TOKEN=... HYDRADB_NAMESPACE=local
./scripts/test.sh tests/kg/hydradb_impl --run-integration
LIGHTRAG_GRAPH_STORAGE=HydraDBGraphStorage \
  ./scripts/test.sh tests/kg/test_graph_storage.py --run-integration
```
