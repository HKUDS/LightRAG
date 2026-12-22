# Graph Storage Migration

Offline tool for moving an already-extracted entity-relation graph from one
graph storage backend to another without re-indexing the source documents.
Supported pairs:

| Source | Target | Typical reason |
| --- | --- | --- |
| `PGGraphStorage` (Apache AGE) | `PGTableGraphStorage` | `PGGraphStorage` is deprecated |
| `NetworkXStorage` | `Neo4JStorage` | Moving a file-based setup to a graph database |
| `Neo4JStorage` | `NetworkXStorage` | The reverse, for example to inspect or archive a graph locally |

Changing `LIGHTRAG_GRAPH_STORAGE` normally means the previously extracted
graph is simply not visible to the new backend, so the documents have to be
re-processed — an LLM-cost-bearing operation for a graph that already exists.
This tool copies the graph itself, through the public storage API only
(`get_all_nodes` / `get_all_edges` to read, `upsert_nodes_batch` /
`upsert_edges_batch` to write, `remove_nodes` / `remove_edges` to undo). It
issues no raw SQL, so canonicalization, endpoint handling and identity rules
stay in the already-tested storage layer.

Only the graph moves. Vector and KV storages are untouched, and because the
migrated graph keeps the same entity and relation identities, existing vector
data stays valid — nothing is re-embedded and nothing is re-extracted. The LLM
cache is a separate concern with its own tool (see
[README_MIGRATE_LLM_CACHE.md](README_MIGRATE_LLM_CACHE.md)).

Re-indexing remains the general guidance for changing storage backends. This
tool is an advanced path for the pairs above.

## Before you run it

**Stop every LightRAG writer first — the tool cannot check this for you.**
It reads the source graph, writes it to the target, and then verifies the
result. A concurrent writer mutating either side inside that window
invalidates the comparison, and the tool can neither detect a live writer nor
lock the backends. Every other precondition below is enforced; this one is
purely operational, and it is the assumption the whole design rests on. The
same requirement applies to `rebuild_vdb`.

**The target graph slice must be empty.** The migration is defined as
populating an empty slice; that invariant is also what makes its failure
handling exact (see below). A non-empty target is refused before anything is
written.

Both backends read the usual `POSTGRES_USER`, `POSTGRES_PASSWORD`,
`POSTGRES_DATABASE`, `POSTGRES_HOST` and `POSTGRES_PORT` variables. The tool
loads them from `.env` in the **current directory** without overriding
variables already set in the shell, so run it from the directory the server
is started from, with the same environment, or it may connect to a different
database or workspace than the server uses.

In a Docker Compose deployment, run it in a one-off container of the
`lightrag` service, which gets the server's mounted `.env` and the service's
`environment:` block:

```bash
docker compose -f docker-compose.final.yml run --rm --no-deps lightrag \
  python -m lightrag.tools.migrate_graph_storage
```

[DockerDeployment.md](../../docs/DockerDeployment.md#migrate-from-pggraphstorage-to-pgtablegraphstorage)
has the whole Compose procedure, from the backup to the image switch.

The tool only reads its configuration and never writes it: the server keeps
using whatever `LIGHTRAG_GRAPH_STORAGE` says until you change it yourself —
see [Switching the server to the new backend](#switching-the-server-to-the-new-backend).

## Usage

```bash
# Dry run (default): reads and checks everything, migrates nothing.
python -m lightrag.tools.migrate_graph_storage

# Perform the migration.
python -m lightrag.tools.migrate_graph_storage --apply

# NetworkX -> Neo4j (dry run first, then --apply).
python -m lightrag.tools.migrate_graph_storage \
  --source-backend NetworkXStorage --target-backend Neo4JStorage
```

The backends take their settings the way the server does: `POSTGRES_*` and
`NEO4J_*` connection variables, and `WORKING_DIR` for the folder that holds a
NetworkX graph file.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--apply` | off | Perform the migration. Without it no graph data is written (see the schema caveat below). |
| `--workspace` | `WORKSPACE` env | Workspace to migrate, on both sides. The `WORKSPACE` default is sanitized as the server does (`my-project` becomes `my_project`); an explicit value is used exactly as written. |
| `--source-workspace` | `--workspace` | Workspace on the source side. Naming either side lets the two sides differ. |
| `--target-workspace` | `--workspace` | Workspace on the target side. |
| `--force-empty-target` | off | **Dangerous.** `drop()` the whole non-empty target graph slice before migrating, instead of refusing. |
| `--source-backend` | `PGGraphStorage` | Source graph storage class name. |
| `--target-backend` | `PGTableGraphStorage` | Target graph storage class name. |

`--source-backend` / `--target-backend` are an extension seam, not an open
door: only the allow-listed pairs above run. Any other pair is rejected before
a backend is even constructed.

The dry run performs the same enumeration and the same refusal checks as the
real run, so it predicts what `--apply` will do. With `--force-empty-target`
it reports that the apply run *would* drop the pre-existing slice, but never
drops anything itself.

**A dry run migrates nothing, but it is not read-only, and its blast radius is
not limited to one workspace.** Both backends have to be initialized before
their contents can be inspected, and `initialize()` is not a passive step. Two
different scopes are involved:

- *Scoped to the workspace being migrated:* `_normalize_legacy_edges`
  **deletes and re-inserts edge rows** (reversed duplicates, legacy
  orderings) for this workspace and namespace only; the AGE side creates the
  graph and its indexes.
- *Table-wide, across every workspace and namespace:* the schema migration in
  `PGTableGraphStorage`'s DDL. On a table whose primary key predates the
  `namespace` column it **DELETEs duplicate rows** from `lightrag_graph_nodes`
  and `lightrag_graph_edges` (keeping the most recently updated row per key)
  before rebuilding the primary keys, and when the endpoint foreign keys are
  absent it then **DELETEs every orphan edge** — an edge whose endpoint node
  is missing — from the whole table. That sweep cannot be narrowed: as
  `pgtable_impl` puts it, "the sweep is table-wide because the FK is a global
  composite constraint and cannot be validated per workspace." Both paths are
  one-time (first install, or the first run after the namespace-PK upgrade)
  and are skipped once the constraints exist, but the run that performs them
  touches rows belonging to workspaces `--workspace` never named.

On the other backends a dry run creates less: `Neo4JStorage` creates its
`entity_id` indexes for the workspace, and `NetworkXStorage` creates the
workspace folder under `WORKING_DIR` (but no graph file).

So a dry run against one PostgreSQL workspace can still modify others, on a legacy
schema. What it never does is migrate data or copy anything between backends —
that is the guarantee, and it is narrower than "writes nothing". Take a backup
of both tables before the first run against a pre-`namespace` schema.

**`--workspace` is cross-checked, not trusted.** The PostgreSQL backends
resolve their workspace as `POSTGRES_WORKSPACE` env > `config.ini`
`[postgres] workspace` > the value passed in > `"default"`, and `Neo4JStorage`
lets a non-blank `NEO4J_WORKSPACE` replace the value passed in, so the
environment or a checked-in config file can outrank the flag. The tool refuses
such an override before opening any connection, compares what was requested
against what the backends actually resolved to, refuses when they differ, and
reports the resolved workspace — the slice a destructive run acted on is never
left implicit. The default workspace has a different name on each backend
(`""` on NetworkX, `"base"` on Neo4j), and the two count as the same
workspace.

**Different workspaces on each side.** With `--workspace` alone, the source and
target must resolve to the same workspace. When the two deployments name it
differently, name each side instead: `--source-workspace` and
`--target-workspace` default to `--workspace`, and naming either one lets the
sides differ. Each side gets the same protection as `--workspace`: an
environment or `config.ini` override is refused before any connection, and each
backend must resolve to the workspace named for it. A side left empty (neither
its own flag nor `--workspace`, whose default is the `WORKSPACE` environment
variable, names a workspace) means that backend's default workspace (`""` on
NetworkX, `"base"` on Neo4j, `"default"` on PostgreSQL): with the sides allowed
to differ, nothing else would stop an environment override from moving it, and
`--force-empty-target` would then drop a target the run never named. The
report shows both (`source_workspace` and `workspace`, the target's). For
example, a NetworkX test graph on the default workspace into an existing Neo4j
deployment that already runs with `NEO4J_WORKSPACE=prod`:

```bash
python -m lightrag.tools.migrate_graph_storage \
  --source-backend NetworkXStorage --target-backend Neo4JStorage \
  --source-workspace "" --target-workspace prod
```

Use this only when the **graph's** workspace is named differently, as
`NEO4J_WORKSPACE` does: it moves the Neo4j graph to another workspace while the
chunks, vectors and document status stay on `WORKSPACE`. `POSTGRES_WORKSPACE`
gives no such separation: it moves every PostgreSQL storage (KV, vector,
document status and graph) at once, so a graph migrated into another PostgreSQL
workspace is served next to chunks and vectors that are still in the old one
unless those are moved too. The tool moves the graph alone, so the target
server must still reach the chunks and vectors the graph was built from.
Moving a graph into a different project's workspace leaves its entities
pointing at chunks that workspace does not hold: queries find the entities but
none of their source text, and the run still reports `verified`, because only
the graph is compared.

`NEO4J_WORKSPACE`, `POSTGRES_WORKSPACE` and the other per-storage workspace
variables are deprecated: they exist only to keep legacy data reachable, and
the server warns at startup while one is in effect. Name the workspace the
target deployment already serves. Never set, change or clear one of them to
reach a migrated graph; migrate into the server's own workspace instead.

Exit code is 0 on success and non-zero on any failure.

## The report

Both modes print a dict to stdout, following the convention of the other
tools:

```python
{
    "mode": "dry-run",
    "source_backend": "PGGraphStorage",
    "target_backend": "PGTableGraphStorage",
    "workspace": "default",
    "source_workspace": "default",
    "nodes": 8123,
    "edges": 41022,
    "verified": False,
    "compensated": False,
    "target_non_empty": False,
    "would_drop_target_slice": False,
    "written_node_count": 8123,
    "written_edge_count": 41022,
}
```

`workspace` is the workspace the target resolved to and `source_workspace` the
source's; they differ only in a run that named the sides separately.
`mode` is `dry-run` or `apply`. `verified` is true only when the post-write
comparison passed. The destructive-consequence field is mode-symmetric:
`would_drop_target_slice` in a dry run, `dropped_target_slice` in an apply run
— so the preview cannot look clean while hiding that `--force-empty-target`
will destroy the existing slice.

`nodes` / `edges` in a dry run also double as a sizing signal for the apply
run: both modes hold the whole graph in memory (see **It does not stream**
below), so a dry run against the real source is the cheapest way to gauge how
much memory the real run will need.

## Switching the server to the new backend

The tool copies the graph; it does not reconfigure anything. It never edits
`.env`, the shell environment or a compose file, so after a successful run the
server still selects the source backend and would keep reading and writing the
old graph. Switch it yourself, with every LightRAG writer still stopped. The
steps below are written for the PostgreSQL pair; for NetworkX and Neo4j, set
`LIGHTRAG_GRAPH_STORAGE` to the target backend in step 2, keep the `NEO4J_*`
variables and `WORKING_DIR` in step 3, and skip the AGE clean-up:

1. Run `--apply` and confirm the run succeeded: exit code 0, `verified: True`
   and no `error` key in the report. Do not switch after a failed run.
2. Set `LIGHTRAG_GRAPH_STORAGE=PGTableGraphStorage` wherever the server takes
   it from: `.env`, and any shell export or compose `environment:` entry,
   which outrank `.env`. With the setup wizard, choose `PGTableGraphStorage`
   in `make env-storage` instead of editing by hand.
3. Leave `WORKSPACE` / `POSTGRES_WORKSPACE` and the `POSTGRES_*` connection
   variables as they were for the migration, so the server opens the slice
   that was written (the `workspace` field of the report). After a run with
   `--target-workspace`, that workspace must be the one the server's graph
   storage already resolves to, for example through a `NEO4J_WORKSPACE=prod`
   the deployment already runs with, while its other storages keep the
   workspace the source used. Do not set or change a workspace override to
   reach the migrated graph (they are deprecated, see *Different workspaces on
   each side*): run the migration again into the workspace the server serves.
   Otherwise the server opens another slice, which is empty or holds a
   different graph.
4. Start the server and spot-check the graph, for example in the WebUI graph
   view or with a `local` query.

The source graph is only read, never modified or deleted, so the AGE data
stays where it was. Rolling back means setting `LIGHTRAG_GRAPH_STORAGE` back
to `PGGraphStorage` — but anything written after the switch exists only in
the new tables, so roll back before the server ingests new documents.

Once you no longer need the AGE graph, remove it yourself, **before** moving
off the AGE-enabled PostgreSQL image. PostgreSQL still starts on an image
without AGE while the graph is in the database, but the graph tables use
AGE's column type, so every later `pg_dump` of the database fails with
`could not access file "age"`. The commands, and the recovery for an image
that was already switched, are in
[DockerDeployment.md](../../docs/DockerDeployment.md#migrate-from-pggraphstorage-to-pgtablegraphstorage).

## What makes it refuse

Every check below runs *before* the first write, and each one aborts the run
rather than migrating a graph it cannot faithfully reproduce:

- the storage pair is not allow-listed;
- the target graph slice is not empty (unless `--force-empty-target`);
- a node has no usable identity — `id` or `entity_id` missing, not a string,
  or the two disagreeing. Both backends can legitimately produce such a row: a
  vertex created with no properties is legal in AGE and enumerates as
  `{"id": None}`, and NetworkX creates an edge's unknown endpoint as an
  attribute-less node;
- the source graph has no nodes. An empty source is almost always the wrong
  one: a `NetworkXStorage` whose GraphML file is not under `WORKING_DIR` (the
  tool run from another directory, or a mistyped `WORKING_DIR` or
  `--workspace`) loads an empty graph, and a Neo4j pointed at another database
  or workspace enumerates nothing. Migrating it has no use, and under
  `--force-empty-target` it would drop the target, write nothing and still
  verify. Check `WORKING_DIR`, the workspace and the connection settings;
- the same node id appears more than once, **whether or not the payloads
  match**. The target keeps one row per id, so two physical source vertices
  become one node and the graph's node count changes;
- `a→b` and `b→a` both exist, **whether or not the payloads match**. The
  target stores one row per canonical pair, and AGE computes degree by
  counting relationship rows — so collapsing an identical reciprocal preserves
  every property while changing degree and traversal. LightRAG's own write
  path matches edges undirected, so it does not create reciprocals: finding
  one means the source violates the invariant this tool assumes;
- a payload contains a value PostgreSQL `jsonb` cannot store faithfully:
  `NaN`, `Infinity` and `-Infinity` (which `agtype` represents and `jsonb`
  rejects outright), or `-0.0` (which `jsonb` accepts but normalises to `0.0`,
  and this tool's comparison treats signed zeros as different — so the write
  would succeed and then fail its own verification). The general rule: if the
  target cannot round-trip a value, refuse before the destructive step rather
  than discover it after the point of no return. This check runs for every
  target, not only PostgreSQL: none of these values survives verification on
  the other targets either (`NaN` never compares equal), so refusing early is
  the same outcome without the write and the compensation;
- more than one directed row *reaches the tool* for the same ordered pair — a
  violation of the invariant that makes the canonical merge lossless. Note the
  limit of this backstop: AGE enumerates edges with `SELECT DISTINCT source,
  target, properties`, so byte-identical parallel relationships are already
  collapsed to one row before the tool sees them. It can therefore only catch
  parallels whose payloads *differ*. **This is the one cardinality gap the tool
  cannot close**: byte-identical same-direction parallels are invisible to it,
  and collapsing them changes degree without losing any property. Everything
  else that would change cardinality — reciprocals, duplicate ids — is refused
  outright.

Verification after the write re-runs the source-side checks and compares node
ids, canonical edges and properties. It is driven from the source because the
target has already canonicalized and therefore cannot reveal what was lost.
Property comparison is type-strict: `1`, `1.0`, `True` and `"1"` are four
different values, and `-0.0` differs from `0.0` — all are distinguishable
downstream.

**What `verified` claims — and what it cannot.** The tool only ever sees what
the source's `get_all_nodes` / `get_all_edges` return, so its claim is scoped
to that enumerated view: **every node and edge the enumerator returned came
across with its identity, its payload, and its count intact.** Within that
view nothing silently collapses — reciprocals and duplicate ids are refused
before the write rather than merged and blessed.

`verified` does **not** prove that the physical AGE graph was reproduced. Two
things are already lost or hidden before this tool is handed a row:

- **Physical multiplicity.** AGE enumerates with `SELECT DISTINCT source,
  target, properties`, so two byte-identical relationships between the same
  ordered pair arrive as one row. AGE's own degree counts relationship rows, so
  such a source has degree 2 where the target will have 1 — and `verified` will
  still be true, because both sides match the one row the enumerator showed.
  Reading raw multiplicity would mean going around the storage API, which this
  tool deliberately does not do.
- **Payload keys named `id`, `source` or `target`.** `PGGraphStorage`'s
  enumerator overwrites them with identity values when flattening each row, so
  a business property under one of those names is gone upstream and no
  comparison here can notice.

If exact physical fidelity matters for your graph, check for duplicate
relationships directly in the AGE tables before migrating.

## If a write fails

A target that keeps the graph in memory (`NetworkXStorage`) writes its file
only on commit, so the tool commits before it verifies. A commit the backend
declines (another process changed the file) fails the run like any write
error. The compensation below is committed only when the run's own commit had
succeeded: after a declined commit nothing of the run is on disk, and the
reloaded file belongs to the other writer.

The tool removes exactly what the run wrote — the migrated node ids plus every
edge endpoint, since the target auto-creates missing endpoints without
reporting them — using `remove_edges` first and then `remove_nodes` to respect
the foreign key. It never uses `drop()` for this; whole-slice deletion is
reachable only through `--force-empty-target`. The written set is computed
before the first write, so a failure at any point still has the complete set,
and removing it is exact precisely because the slice started empty.

`--force-empty-target` has an irreducible window. Every source check runs
before the drop, so a malformed source cannot cost you the slice — but nothing
proves the *write* will succeed. If the migration fails after the drop, the
compensation removes what this run wrote and the target ends up empty: the
pre-existing data is gone and the new data never landed. That is the bargain
the flag asks for; take a backup before using it.

A failed `drop()` under `--force-empty-target` aborts the run rather than
proceeding: the backend reports that failure by returning an error status
instead of raising, so an unchecked call would let the migration write into,
and later compensate against, rows it does not own.

Compensation is not atomic. There is no transaction spanning two backends, so
a crash during compensation can leave the target partially populated. Two
things make that recoverable: re-running the tool refuses a non-empty target
rather than compounding the mess, and if compensation itself fails the report
carries the full `written_node_ids` and `written_edge_keys` so the remaining
rows can be removed by hand.

## What this tool does not do

- **It does not migrate any other pair.** Adding one means allow-listing it,
  registering the backend's workspace precheck in `PRECONDITION_HOOKS`, and
  adding a `COMPENSATION_HOOKS` entry if undoing its writes differs from
  `remove_edges`, `remove_nodes` and a commit (none of the current targets
  does, so that table is still empty).
- **It does not merge into a populated target.** Empty-target is a
  precondition, not a convenience.
- **It does not run in a single transaction.** Two backends, no shared
  transaction; the failure handling above is the substitute.
- **It does not stream.** The storage API enumerates whole graphs, so a run
  holds the source graph, the derived write plan and — during verification —
  the target graph in memory at the same time. Peak memory grows with the
  graph, roughly 2x its decoded size, and no setting bounds it: the fail-closed
  checks (duplicate ids, reciprocals, parallel pairs) are global properties
  that need the whole-graph view. For a very large graph, run the tool on a
  host sized accordingly, or migrate workspace by workspace. Running out of
  memory *inside* the process (`MemoryError`) is handled like any other
  failure — compensation removes what the run wrote — but a kernel OOM kill
  terminates the process outright: nothing compensates, the report never
  prints, and under `--force-empty-target` it lands after the drop. Size the
  host before reaching for that flag.
- **It does not protect you from a live writer.** See the preconditions.
- **It does not disambiguate workspaces that share an AGE graph.** AGE derives
  its graph name by replacing every non-alphanumeric character with `_`, so
  `team-a` and `team_a` name the same AGE graph while PGTable keeps them as
  distinct workspaces. Check which graph a workspace actually resolves to
  before migrating one whose name contains punctuation.
- **It does not move vectors, KV data or document status.**
- **It does not change your configuration.** `LIGHTRAG_GRAPH_STORAGE` must be
  switched by hand after the run; see
  [Switching the server to the new backend](#switching-the-server-to-the-new-backend).
- **It does not delete the source graph.** The AGE graph is left in place
  after a successful run; removing it is up to you.
