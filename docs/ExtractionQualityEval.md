# Offline Knowledge Graph Extraction Quality Evaluation

`python -m lightrag.evaluation.extraction_quality` scores one or more exported
LightRAG knowledge graphs (`graph.jsonl` produced by `lightrag-export-graph`)
against a hand-labelled gold set of entities and undirected relations.

It runs completely offline without calling an LLM, embedding service, API
server, or storage backend, and requires no optional dependencies.

## Quick Start

1. Export one or more workspaces with `lightrag-export-graph`:

```bash
lightrag-export-graph --format jsonl --output ./exports/baseline
lightrag-export-graph --format jsonl --output ./exports/candidate
```

2. Score a single graph against a gold file:

```bash
python -m lightrag.evaluation.extraction_quality \
    --gold ./gold.json \
    ./exports/baseline/graph.jsonl
```

3. Run an A/B comparison across multiple graphs and enforce CI thresholds:

```bash
python -m lightrag.evaluation.extraction_quality \
    --gold ./gold.json \
    baseline=./exports/baseline/graph.jsonl \
    candidate=./exports/candidate/graph.jsonl \
    --min entities.f1=0.70 \
    --min relations.f1=0.60
```

Add `--json` for machine-readable output.

## Gold File Schema

A gold file is a UTF-8 JSON object with:

- `entities` (required): list of expected entities. Each item is either a
  string (entity name) or an object with:
  - `name` (required, non-empty string): canonical entity name.
  - `type` (optional string): expected `entity_type`.
  - `aliases` (optional list of strings): alternative names that resolve to
    this gold entity.
- `relations` (optional, default `[]`): list of undirected relations. Each item
  is either `{"source": "...", "target": "..."}` or a 2-element list
  `["...", "..."]`. Endpoints may use canonical names or declared aliases.
- `files` (optional): non-empty list of document paths or basenames used to
  scope scoring when the exported graph contains additional documents.

Example:

```json
{
  "files": ["battle_of_the_marne.txt"],
  "entities": [
    {
      "name": "Joseph Joffre",
      "type": "person",
      "aliases": ["General Joffre", "Joffre"]
    },
    {
      "name": "France",
      "type": "location"
    },
    {
      "name": "Marne River",
      "type": "location"
    }
  ],
  "relations": [
    {"source": "Joseph Joffre", "target": "France"},
    {"source": "Joseph Joffre", "target": "Marne River"}
  ]
}
```

## Normalization and Matching

By default (`--match normalized`), entity names, aliases, and entity types are
matched after:

1. Unicode NFKC normalization,
2. Unicode dash/hyphen folding (`-`, en-dash, em-dash, minus sign, etc. -> `-`),
3. Unicode apostrophe folding to ASCII `'` and stripping of decorative quotes
   and balanced outer single quotes,
4. `str.casefold()`,
5. whitespace collapsing and stripping.

Pass `--match exact` to disable normalization and require exact string matches.

### Duplicate Nodes

When multiple exported nodes resolve to the same gold entity (for example both
`Joseph Joffre` and `Joffre`, or case/dash variants), the gold entity is counted
once toward recall and the extra nodes are counted as **duplicate nodes**.
Duplicate nodes stay in the extracted-node denominator, so they lower entity
precision, and are listed in `duplicate_groups` keyed by the canonical gold
entity.

### Undirected Relations Through Entity Mapping

Exported edges are treated as undirected (`A -- B` equals `B -- A`) and their
endpoints are resolved through the matched entity mapping before comparison. As
a result, an edge attached to a duplicate node or alias variant still counts
toward relation recall when its endpoints resolve to a gold entity pair.

## Metrics and Diagnostics

For each graph, the report computes:

- **Entities**: `precision`, `recall`, `f1`, `matched`, `extracted`, `gold`,
  `duplicate_nodes`, `duplicate_groups`, `spurious`, `missed`.
- **Entity Types**: `type_accuracy` (`type_correct / type_evaluated`), measured
  over matched gold entities that specify a gold `type`. When duplicate nodes
  match one gold entity, all matching nodes must agree with the expected type.
- **Relations**: `precision`, `recall`, `f1`, `matched`, `extracted`, `gold`,
  `spurious`, `missed`.
- **Diagnostics**:
  - `missed_entities` and `spurious_entities`
  - `duplicate_groups`
  - `type_mismatches`
  - `near_misses`: spelling near misses between missed gold entities (and
    aliases) and spurious exported nodes using `difflib.SequenceMatcher` (for
    example `Jofre` vs `Joffre`), controlled by `--near-miss-threshold`
    (default `0.75`)
  - `missed_relations` and `spurious_relations`

## Document Scoping

Pass `--file PATH` (repeatable) or set `files` in the gold JSON to evaluate a
small gold set against a larger workspace export. Command-line `--file`
overrides `files` in the gold file.

Matching checks `<SEP>`-delimited `file_path` entries on exported nodes and
edges (ignoring LightRAG truncation placeholders and `unknown_source`). A bare
filename matches any path with that basename; a path with directories matches
an exact normalized path or path suffix.

## Multi-Graph A/B Comparison

Passing multiple graphs compares every subsequent graph against the first
(baseline). Each graph can be labelled with `LABEL=PATH` or given as a plain
path.

For each candidate graph, the report includes:

- **Per-metric deltas** (`comparison_vs_baseline.deltas`) for entity precision,
  recall, F1, type accuracy, duplicate node count, and relation precision,
  recall, F1.
- **Per-item regressions** (`comparison_vs_baseline.regressions`):
  - `missed_entities`: gold entities matched in baseline and missed in candidate
  - `broken_entity_types`: gold entities matched in both runs whose type was
    correct in baseline and wrong in candidate
  - `missed_relations`: gold relations matched in baseline and missed in
    candidate
  - `new_duplicate_groups`: gold entities that had no duplicates in baseline
    and gained duplicate nodes in candidate
- **Per-item improvements** (`comparison_vs_baseline.improvements`):
  - `gained_entities`
  - `fixed_entity_types`
  - `gained_relations`
  - `resolved_duplicate_groups`

Listing item-level regressions prevents aggregate metric gains from hiding
individual entities or relations that broke.

## CLI Options and Exit Codes

| Option | Default | Description |
|---|---|---|
| `--gold`, `-g` | required | Path to the gold JSON file |
| `[LABEL=]GRAPH_JSONL ...` | required | One or more `graph.jsonl` files |
| `--match` | `normalized` | `normalized` or `exact` |
| `--file` | gold `files` | Restrict scoring to matching document paths (repeatable) |
| `--min` | none | Gate threshold `METRIC=VALUE` in `[0.0, 1.0]` (repeatable) |
| `--near-miss-threshold` | `0.75` | Minimum similarity ratio for `near_misses` |
| `--json` | off | Print JSON report on stdout |

Supported `--min` metrics: `entities.precision`, `entities.recall`,
`entities.f1`, `entities.type_accuracy`, `relations.precision`,
`relations.recall`, `relations.f1`.

Exit codes:

- `0`: scoring completed and all `--min` gates passed
- `1`: scoring completed and at least one `--min` gate failed
- `2`: invalid CLI arguments, unreadable file, or malformed gold / `graph.jsonl` input
