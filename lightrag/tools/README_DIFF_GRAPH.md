# Comparing Graph Exports

`lightrag-diff-graph` compares two `graph.jsonl` files written by
`lightrag-export-graph` ([README_EXPORT_GRAPH.md](README_EXPORT_GRAPH.md))
and reports which entities (nodes) and relations
(edges) were added, removed or changed between them. Use it to see:

- what inserting or deleting a document changed in the graph;
- how a re-index with another LLM, extraction prompt, `ENTITY_TYPES` or
  chunker changed the graph, and in which properties;
- whether a migration, a restore or a merge kept the graph as it was.

It reads the two files only. It needs no storage, LLM or embedding
configuration, so it can run on a machine that cannot reach the database.

## Usage

```bash
lightrag-export-graph --output ./before
# ... insert a document, re-index, migrate ...
lightrag-export-graph --output ./after

# Summary as JSON on stdout
lightrag-diff-graph ./before/graph.jsonl ./after/graph.jsonl

# Leave out a property that every re-index rewrites,
# and write every change to a file
lightrag-diff-graph before.jsonl after.jsonl \
  --ignore-field created_at --output changes.jsonl

# Verify a migration or restore when either export comes from MongoDB or OpenSearch
lightrag-diff-graph before.jsonl after.jsonl \
  --ignore-field created_at --ignore-backend-fields
```

| Option | Default | Meaning |
|---|---|---|
| `old`, `new` | required | the earlier and the later `graph.jsonl` |
| `--output` | none | write every change to this file as JSON lines |
| `--ignore-field` | none | property to leave out of the comparison; repeat for more |
| `--ignore-backend-fields` | off | leave out the properties MongoDB and OpenSearch add to their own records (`_id`, `source_ids` on nodes; plus `source_node_id`, `target_node_id`, `edge_lo`, `edge_hi`, `endpoints` on edges) |
| `--overwrite` | off | replace an existing `--output` file |

The exit code follows `diff(1)`, so the tool can gate a script or a CI job:

| Code | Meaning |
|---|---|
| `0` | the graphs are the same |
| `1` | the graphs differ |
| `2` | refused: a malformed or non-UTF-8 input, an existing `--output` without `--overwrite`, or a failure of the temporary SQLite file (a full disk) |

The summary is printed on stdout; errors go to stderr, so stdout always
parses. On a stdout that is not UTF-8 (a Windows code-page pipe), non-ASCII
text is written as `\uXXXX` escapes, which parse to the same JSON.

From Python:

```python
from lightrag.tools.diff_graph import diff_graph

report = diff_graph("before.jsonl", "after.jsonl", ignore_fields=["created_at"])
print(report.identical, report.nodes, report.edges)
```

## How records are matched

- A **node** is matched by its `id`.
- An **edge** is matched by its unordered endpoint pair. The graph is
  undirected, so `A -> B` in one file and `B -> A` in the other is the same
  relation.
- `source_id` and `file_path` hold `<SEP>`-joined lists. They are compared as
  sets of their parts, so a different order or a repeated part is not a
  change. A `<SEP>` string equals only another `<SEP>` string, never a JSON
  list or object of the same parts: the type changed, and code that splits
  the string would break.
- Every other property is compared by value. A property present on one side
  only is a change. Numbers compare by value, at any depth inside a list or
  object property too, because backends do not agree on their
  representation: an integer equals the float that holds it exactly (`1` and
  `1.0`), and `-0.0` equals `0`. A boolean is not a number. Everything else
  is compared exactly as JSON, including a property's type.
- `MongoGraphStorage` and `OpenSearchGraphStorage` add properties of their
  own to every record they store, and their exports carry them: `_id` and
  `source_ids` on nodes and edges, and on edges also `source_node_id`,
  `target_node_id`, `edge_lo`, `edge_hi` (MongoDB) and `endpoints`
  (OpenSearch). By default they are compared like any other property, so an
  export of one of these backends differs in every record from an export of
  another backend, and a MongoDB export differs in every edge from the same
  graph re-imported into MongoDB, which gives each edge a new `_id`. Pass
  `--ignore-backend-fields` when either file comes from one of these
  backends: it leaves out exactly the properties `lightrag-import-graph`
  drops on import, the node ones on nodes and the edge ones on edges. A node
  property that only shares a name with an edge one (`endpoints`) is still
  compared.
- Several rows for the same node id, or for the same endpoint pair, in one
  file are all kept. The exporter writes such rows when the backend stores
  both directions of an edge. The extra rows are counted under `duplicates`,
  and the record is compared as the multiset of all its rows: their file
  order does not matter, and a change in any one of them is a change. Which
  direction a row was stored in is not compared.

Line order does not matter.

## Summary

```json
{
  "identical": false,
  "old": {"path": "before.jsonl", "graph_storage": "Neo4JStorage", "workspace": "base", "exported_at": "..."},
  "new": {"path": "after.jsonl", "graph_storage": "Neo4JStorage", "workspace": "base", "exported_at": "..."},
  "ignored_fields": ["created_at"],
  "nodes": {"old": 1200, "new": 1243, "added": 51, "removed": 8, "changed": 97, "unchanged": 1095},
  "edges": {"old": 2210, "new": 2302, "added": 104, "removed": 12, "changed": 66, "unchanged": 2132},
  "changed_fields": {
    "nodes": {"description": 91, "source_id": 40, "entity_type": 3},
    "edges": {"description": 60, "weight": 22}
  },
  "duplicates": {"old": {"nodes": 0, "edges": 0}, "new": {"nodes": 0, "edges": 0}},
  "by_file": [
    {"file_path": "report.pdf", "nodes_added": 49, "nodes_changed": 31, "edges_added": 101}
  ],
  "files_with_changes": 7,
  "examples": {
    "nodes": {"added": ["..."], "removed": ["..."], "changed": ["..."]},
    "edges": {"added": [["A", "B"]], "removed": [], "changed": []}
  },
  "output": "changes.jsonl"
}
```

- `unchanged` counts the records found in both files with the same
  properties.
- `changed_fields` counts, for each property, the changed records in which it
  changed. It shows at a glance whether a re-index only rewrote descriptions
  or also changed entity types.
- `by_file` lists the 20 source files with the most changes.
  `files_with_changes` counts all distinct files with changes. Each record
  counts once for each file named in its old or new `file_path`.
  Both summaries skip blank paths, `unknown_source`, `no-file-path` and the
  marker at the end of a truncated list (`...truncated...(KEEP Old)`,
  `...truncated...(FIFO)` or `...truncated...(KEEP 100/151)`, even with a
  custom placeholder word). These values remain in the properties used to
  compare the graphs and report individual changes.
- `examples` lists up to 20 node ids or edge pairs for each kind of change.
  Use `--output` for all of them.

## Output file

`--output` writes one header line, then one line per change: nodes first,
then edges; in each, removed, added, then changed records.

```json
{"type": "header", "format": "lightrag-graph-diff", "version": 1, "old": {...}, "new": {...}, "ignored_fields": []}
{"type": "node", "change": "removed", "id": "Carol", "properties": {...}}
{"type": "node", "change": "added", "id": "Dave", "properties": {...}}
{"type": "node", "change": "changed", "id": "Alice", "fields": ["description"], "old": {"description": "an engineer"}, "new": {"description": "a manager"}}
{"type": "edge", "change": "added", "source": "Alice", "target": "Dave", "properties": {...}}
{"type": "edge", "change": "changed", "source": "Alice", "target": "Bob", "fields": ["weight"], "old": {"weight": 1.0}, "new": {"weight": 2.0}}
```

- Added and removed records carry all their stored properties.
- Changed records carry only the changed properties, with their stored (not
  normalized) values. A property missing on one side is missing from that
  side's object.
- An edge is written with the endpoints as stored in the file it comes from
  (the new file for a changed edge).
- A record with several rows on a side (see `duplicates`) is written with
  every row in full, in file order, because which row changed is not
  defined: `properties` is the list of rows and `rows` their count for an
  added or removed record; `old` and `new` are the lists of rows and
  `rows` is `{"old": n, "new": m}` for a changed one. `fields` still names
  the properties whose values differ over the rows.

The file is written under a temporary name next to it and renamed when the
diff is complete, so a failed run never leaves a partial file. An existing
file is refused unless `--overwrite` is given, and without it the file is
never replaced: if another run publishes the same output first, this run is
refused and that file kept. On a filesystem without hard links the last check
and the rename are two steps, so two runs started at once can still race.

## Input rules

Both files must start with the header the exporter writes, with
`"format": "lightrag-graph"` and `"version": 1`. The diff is refused, with
the file name and line number, and nothing is written, when:

- a line is not UTF-8 text or not valid JSON (blank lines are skipped),
  including the non-standard `NaN` / `Infinity` constants, a lone surrogate
  escape such as `"\ud800"`, and nesting deeper than Python's recursion limit;
- a record is not a `node` or an `edge`, or a second header appears;
- a node id or an edge endpoint is not a string, or `properties` is not an
  object;
- a file is empty.

Edges whose endpoint is missing from the file's nodes are compared like any
other edge. This tool does not check the graph; it compares two files.

## Memory

Each file is streamed into a private temporary SQLite file (in
`tempfile.gettempdir()`, removed when the run ends), and the diff is computed
with indexed joins. Neither graph is held in memory, so two exports of a large
graph can be compared on a small machine. The temporary file holds both
graphs, so it needs about as much disk as the two inputs together, plus their
normalized form. While a file's rows are grouped by node id and endpoint
pair, they are held twice, so the peak is about one input more.

Only the per-file counters of `by_file` grow in memory, with the number of
distinct source files that changed.

## Scope

The tool compares graph exports only: entity and relation vectors, chunks,
documents and the LLM cache are not part of `graph.jsonl`. It reads the
`jsonl` format only, because the `csv` and `graphml` exports are not lossless.
