# Graph Statistics (`lightrag-graph-stats`)

`lightrag-graph-stats` prints a JSON report on the shape and health of one
workspace's knowledge graph: its size, entity types, degree distribution and
top hubs, connected components, and integrity findings. It reads the graph
storage only, writes nothing, and needs no LLM or embedding configuration.

Use it to:

- see whether a graph is one connected body or many fragments,
- find the hubs that dominate local retrieval,
- count isolated entities and entities without provenance,
- check a graph after a bulk delete, an entity merge or a backend migration
  (`--fail-on-integrity` makes it usable as a CI or post-migration gate).

## Usage

```bash
# Default workspace, backend from LIGHTRAG_GRAPH_STORAGE (else NetworkXStorage)
lightrag-graph-stats

# A named workspace on Neo4j, top 20 entries per list
lightrag-graph-stats --graph-storage Neo4JStorage --workspace space1 --top 20

# Exit with code 3 if a dangling edge or self-loop is found
lightrag-graph-stats --fail-on-integrity
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--workspace` | `WORKSPACE`, normalized as by the server | Exact workspace name; `""` is the default workspace. |
| `--graph-storage` | `LIGHTRAG_GRAPH_STORAGE`, else `NetworkXStorage` | Graph storage class. Its connection settings come from the environment / `.env`, as for the server. |
| `--batch-size` | `500` | Labels or edges per storage call. |
| `--top` | `10` | Entries in each top-N list (entity types, hubs, component sizes). |
| `--fail-on-integrity` | off | Exit `3` when `integrity_ok` is false. |

Exit codes: `0` report printed, `1` the storage could not be opened, `2` the
backend was refused (see below), `3` integrity check failed with
`--fail-on-integrity`.

From Python:

```python
from lightrag.tools.graph_stats import collect_graph_stats

report = await collect_graph_stats(rag.chunk_entity_relation_graph, top=20)
print(report.as_dict())
```

## The report

```json
{
  "graph_storage": "NetworkXStorage",
  "workspace": "space1",
  "nodes": 8,
  "edges": 6,
  "edge_rows": 6,
  "consistent": true,
  "integrity_ok": true,
  "entity_types": {"distinct": 3, "top": [{"type": "organization", "count": 3}], "other": 4},
  "degree": {
    "min": 0, "max": 4, "mean": 1.5, "median": 1, "p90": 4, "p99": 4,
    "isolated": 1, "isolated_examples": ["z"],
    "top_hubs": [{"entity": "hub", "degree": 4}]
  },
  "components": {
    "count": 3, "largest": 5, "largest_share": 0.625, "singletons": 1,
    "size_distribution": [{"size": 5, "components": 1}, {"size": 2, "components": 1}]
  },
  "integrity": {
    "dangling_edges": {"count": 0, "examples": []},
    "self_loops": {"count": 0, "examples": []},
    "nodes_missing": {"entity_type": {"count": 1, "examples": ["z"]}, "...": {}},
    "edges_missing": {"description": {"count": 0, "examples": []}, "...": {}}
  }
}
```

| Field | Meaning |
| --- | --- |
| `nodes` | Entities read from the graph. |
| `edges` | Distinct undirected pairs. `A->B` and `B->A` count once. |
| `edge_rows` | Rows returned by the backend, before deduplication. |
| `entity_types` | Count per non-blank `entity_type`, top N by count then name; `other` sums the rest. |
| `degree` | Distribution over all nodes. Percentiles use the nearest-rank method. `top_hubs` ties break on the entity name (code-point order). |
| `components` | Connected components, isolated nodes included as size-1 components (`singletons`). |
| `integrity.dangling_edges` | Edges with an endpoint that is not a node. |
| `integrity.self_loops` | Edges whose two endpoints are the same entity. |
| `integrity.nodes_missing` / `edges_missing` | Rows whose `entity_type`, `description` or `source_id` (edges: `description`, `source_id`) is absent or blank. |
| `consistent` | False when an entity listed at the start was gone when its properties were read (`vanished_nodes`). |
| `integrity_ok` | False when there is a dangling edge or a self-loop. |
| `duplicate_labels_skipped` | Present only when the backend listed one label twice. |

Every example list holds at most 20 entries; the `count` beside it is exact.

Degrees and components use only distinct pairs whose two endpoints are nodes.
A self-loop or dangling edge is reported under `integrity` and adds no degree,
so a hub's degree here can differ from the backend's own `node_degree` when
the graph has such edges.

## How it reads the graph

The tool uses the bounded-iteration API (`iter_labels`, `get_nodes_batch`,
`iter_edges`) that every built-in graph backend implements, in three passes:

1. Drain `iter_labels` into a private temporary SQLite file, so the backend's
   label cursor is closed before any node is read.
2. Read node properties with `get_nodes_batch`, one batch at a time.
3. Stream `iter_edges`, deduplicating pairs in the same SQLite file, and feed
   each new pair into degree counters and a union-find.

Labels and pairs stay on disk. Python memory grows by three machine integers
per node (degree, union-find parent and size), not by the label strings. The
SQLite file is deleted when the run ends.

A backend without `iter_labels` / `iter_edges` is refused with exit code `2`.
There is no fallback to `get_all_nodes`, which would load the whole graph
into memory.

The passes are not one snapshot. While writers run, entities can vanish
between passes (`vanished_nodes`) and edges can point at entities created or
deleted meanwhile (`dangling_edges`). Stop the server or pause ingestion for
exact figures. A dangling edge seen on an idle graph is a real defect.
