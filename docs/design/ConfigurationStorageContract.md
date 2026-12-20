# Configuration storage contract

Status: **implemented.** This is the contract the code keeps. It is not a
plan: every rule below is enforced by the code named next to it and pinned by
the *Acceptance scenarios* at the end.

| | |
| --- | --- |
| code | `lightrag/config_store.py`, `lightrag/config_anchor.py`, `lightrag/config_shards.py`, `lightrag/kg/anchor_lock.py`, `lightrag/kg/working_dir_lock.py`, `LightRAG.initialize_storages()` / `finalize_storages()`, the `config` namespace branch in each admitted KV backend |
| tools | `lightrag-rebuild-vdb`, `lightrag-clear-storage`, `lightrag-migrate-config`, and the setup wizard (`make env-storage`, `make env-validate`) |
| tests | `tests/config_store/`, beside each backend under `tests/kg/<backend>_impl/`, `tests/tools/`, `tests/workspace/test_anchor_lock.py`, `tests/setup/test_config_anchor.py` |
| read with | `VectorSpaceProvenance.md` (the verdict rules and the blind spots the baselines close), `ServerInstanceContract.md` (several servers on one host) and `ConfigurationStorageDesign.md` (the design overview: why the parts are shaped this way, where the implementation departs from the original plan, known gaps) |

Read this before touching any of:
- `lightrag/config_store.py`, `lightrag/config_anchor.py`, `lightrag/config_shards.py` or `lightrag/kg/anchor_lock.py`;
- `LightRAG.initialize_storages` / `finalize_storages`;
- the `config` KV namespace on any backend;
- `config_storage`, or where the JSON configuration snapshots live;
- the baseline writes in `lightrag-rebuild-vdb`, the configuration cleanup in `/documents/clear` and `lightrag-clear-storage`, or `lightrag-migrate-config`.

Also read it before adding a key or moving a setting out of an environment variable.

## Rules at a glance

Each rule is expanded in the section named after it.

1. **One namespace, its own category.** The KV namespace `config` holds the
   server's settings and every workspace's. It is selected by
   `config_storage` / `LIGHTRAG_CONFIG_STORAGE`, which admits `JsonKVStorage`,
   `MongoKVStorage`, `PGKVStorage` and `OpenSearchKVStorage`. Anything else
   is refused at construction, by name, Redis and every vector storage
   included. Unset, it follows `kv_storage`, except Redis defaults to JSON. *(The category.)*
2. **No setting addresses the container.** Its name is written in code: a
   fixed table, collection or index, or for JSON one snapshot per workspace
   at the fixed path `<working_dir>/<workspace>/kv_workspace_config.json`
   (the empty workspace: `<working_dir>/kv_workspace_config.json`). No
   setting moves it. `create_configuration_storage()` is the single way in,
   and no `*_WORKSPACE` variable reaches it. *(The container, JSON
   configuration shards.)*
3. **Keys are scoped and never reparsed.** Named workspaces use
   `<workspace>/<suffix>`, the empty workspace uses `$default/<suffix>`, and
   metadata uses `$meta/<suffix>`. Workspace names starting with `$` are
   reserved. Only business rows carry their real `workspace`; metadata is
   classified by its registered key. Every suffix is declared in
   `CONFIG_KEY_REGISTRY` before anything writes it. *(Keys, Key registry.)*
4. **Reads are strict.** A read that could not complete is a failure, never
   "absent". *(Reads are strict.)*
5. **The container has an identity and each deployment an anchor.**
   `$meta/storage_identity` holds a UUID.
   `<working_dir>/config_storage_anchor.json` records `{backend,
   storage_uuid}`, plus the registered `members` for JSON. Every start
   checks both before reading any baseline. Deleting the anchor, with every
   writer stopped, is the sanctioned rebind. *(The anchor and the container
   identity.)*
6. **Startup has a fixed order.** Steps 0a–0c come before step 1 and are not
   sticky. Steps 1 to 9 are sticky, cancellation included.
   - Only the precheck of records that exist runs before the vector
     storages initialize.
   - `INITIALIZED` means the resources exist and must be released; it does
     not mean the checks passed.
   - A failure before `INITIALIZED` rolls back everything it opened.
   - No backend acquires a process-wide resource in its constructor.

   *(Startup sequence.)*
7. **A missing baseline is established only on evidence.** That evidence is
   a positive probe or a confirmed-empty container. The claim runs under a
   keyed lock, with a strict flush and a strict read-back inside it. A flush
   that left anything buffered is a failed flush. A probe that could not run
   writes nothing. *(Establishing a baseline, Claiming a baseline atomically.)*
8. **Data first, configuration last.** A rebuild records a target's baseline
   only after that target is durable and verified. A drop deletes the records
   only after every data storage dropped. *(Rebuild, Workspace drop.)*
9. **Exclusion is per process tree, per host.** A JSON configuration claims
   its workspace's snapshot exclusively. The anchor lock is shared by
   starters and exclusive only for the migration. The bind lock serializes a
   first bind, and a JSON member registration, across the servers that share
   one `working_dir`. Nothing here spans hosts. *(One server at a time, What
   the lock does and does not span.)*
10. **The baselines never suppress the other two checks.** They are ANDed
    with the coverage gate and the per-container markers. *(What the
    category does not retire.)*
11. **JSON is one group of per-workspace snapshots.** Every snapshot of one
    `working_dir` carries the anchor's UUID and an owner row naming its
    workspace. A start registers its workspace once, under the bind lock; a
    registered member's snapshot is never re-created in place; a migration
    moves the whole group or nothing. *(JSON configuration shards.)*

## Why the configuration storage exists

Two needs meet in one place.

- **Configuration must be reachable independently of the active workspace.**
  Every business storage is bound to one workspace, which is right for
  knowledge-base data and wrong for the server's own settings. The server
  reads those before any workspace is open.
- **A container name is an assertion, not a record.** Milvus, Qdrant and
  PostgreSQL name their vector containers `{folded_model}_{dim}d` from the
  *current* configuration (`_generate_collection_suffix()`), so a container
  name can never disagree with that configuration and proves nothing about
  what the vectors inside were written in. Closing the blind spots that
  `VectorSpaceProvenance.md` lists needs the adopted embedding space to be
  **recorded**, per workspace and per target, outside the vector containers.

## The container

| | |
| --- | --- |
| KV namespace | `config` |
| selected by | `config_storage` / `LIGHTRAG_CONFIG_STORAGE` — its own category |
| `JsonKVStorage` | one snapshot per workspace: `<working_dir>/<workspace>/kv_workspace_config.json` (`CONFIG_JSON_FILE_NAME`), `<working_dir>/kv_workspace_config.json` for the empty workspace; see *JSON configuration shards* |
| `PGKVStorage` | table `LIGHTRAG_CONFIG (workspace, id, value JSONB, create_time, update_time)`, partition constant `_lightrag_config` |
| `MongoKVStorage` | collection `_lightrag_config_config` |
| `OpenSearchKVStorage` | index `x_lightrag_config_config` (the backend's sanitizer prepends `x`) |
| identity | row `$meta/storage_identity`, `value = {"uuid": <UUIDv4>}` |
| anchor | `<working_dir>/config_storage_anchor.json`, fixed, for every backend, and resolved to an absolute path once at construction |

**It is a KV namespace on purpose.** KV container names carry no model
suffix, so a record kept here does not move when the embedding model changes.
That is the property the vector container name lacks, and it is why this
record can serve as evidence where the name cannot.

**One fixed container holds every row**: the server's own and every
workspace's. Configuration does not follow the knowledge base it configures.
The JSON backend is the one exception in layout, not in meaning: its
container is the group of per-workspace snapshots under one identity.

**No workspace addresses it.**
- Every name in the table is written in code. The four backends branch on
  the `config` namespace, which nothing else is ever opened on and which no
  caller can ask for.
- `CONFIG_CONTAINER_TAG` is the constant the names are composed from. It is
  not a workspace, nothing validates it as one, and no `*_WORKSPACE` variable
  reaches it.
- `create_configuration_storage()` is the single way in. After construction
  it refuses a backend that re-bound the container elsewhere.
- A tenant may legally be called `_lightrag_config`. On each backend that is a
  different file, table, collection or index, so nothing is shared. The
  only names a workspace may not take are the five deployment-wide files
  directly under `working_dir` (*JSON configuration shards*).

**The PostgreSQL `workspace` column is a partition constant, not a
workspace.** The table keeps the `(workspace, id)` primary key every other
table has, and writes the container tag into it. The workspace a row is about
lives in the payload, and in `id`.

**The JSON file name is fixed.** It is named for its workspace-local role,
not derived from the namespace, and it differs from every business snapshot
name (`kv_store_*.json`, the graph and vector files), so a snapshot and a
workspace's data sit side by side without colliding.

### The category, and the four it admits

| backend | note |
| --- | --- |
| `JsonKVStorage` | the only file-backed member; see *One server at a time on a file-backed configuration* |
| `PGKVStorage` | fixed table |
| `MongoKVStorage` | fixed collection |
| `OpenSearchKVStorage` | fixed index |

- **Refused by name, at construction.** `resolve_configuration_storage()`
  refuses any other selection in `LightRAG.__post_init__`, so it never fails
  later on a missing method.
- **No vector storage may serve here.** Its container name derives from the
  embedding configuration, which is exactly what the baselines must be
  independent of. Configuration also has to be readable before any vector
  storage initializes.
- **`RedisKVStorage` is excluded.** Redis is being retired from business
  storage, and the configuration path must not be what keeps it alive.
- **Unset follows `kv_storage`, except Redis defaults to JSON.** Existing
  admitted backends keep their container. Redis business KV selects
  `JsonKVStorage` with a warning, so upgrading does not require a new setting.
  Explicit Redis configuration and unknown backends are still refused.
  This is a configuration default, never a fallback after a connection failure.
  Old Redis configuration rows are not migrated, and missing baselines still
  require evidence. Persist `WORKING_DIR`, where the JSON snapshots live; the
  per-workspace claim still applies, so servers sharing `WORKING_DIR` must
  serve different workspaces. Anchor type and UUID checks are unchanged; an
  anchor never silently overrides the runtime selection.
- **One resolver for every caller.** `configuration_selection_from_env()`
  resolves `(config_storage, config_dir)` -- `config_dir` being the derived
  JSON snapshot directory of the given workspace, `""` for a database -- for
  `LightRAG`, the Gunicorn master and the maintenance tools alike. A second
  reading of the environment would claim or open a different container than
  the workers do. The Gunicorn master gets the **parsed, normalized**
  workspace from `run_with_gunicorn` (`resolved_workspace()`), for the same
  reason it gets the parsed working directory.
  The rebuild tool follows the server normalization for `WORKSPACE` by default;
  an explicit `--workspace` instead selects an exact, validated SDK workspace
  name (including the empty workspace), consistently for every storage and claim.

### JSON configuration shards

`lightrag/config_shards.py`, the JSON branch of `bind_configuration_identity`
and `verify_configuration_identity`, and `JsonShardGroup` in
`lightrag/tools/migrate_config.py`.

| artifact | path |
| --- | --- |
| anchor | `<working_dir>/config_storage_anchor.json` |
| anchor lock, bind lock | `<working_dir>/.lightrag_anchor.lock`, `<working_dir>/.lightrag_anchor_bind.lock` |
| snapshot of workspace `w` | `<working_dir>/w/kv_workspace_config.json` |
| snapshot of the empty workspace | `<working_dir>/kv_workspace_config.json` |
| lifetime claim | `.lightrag_storage.lock` beside each snapshot |

- **Derived, never chosen.** `json_config_dir(working_dir, workspace)` is the
  only rule. `working_dir` resolves against the process CWD; `workspace` is
  the final one the server normalizes or the SDK validates. No
  `*_WORKSPACE` override and no setting moves a snapshot; there is no
  configuration-directory setting or constructor argument. A snapshot sits
  beside its workspace's business files: a subdirectory would add no
  isolation.
- **Five reserved names.** `validate_config_workspace` refuses a workspace
  named `kv_workspace_config.json`, `config_storage_anchor.json`,
  `.lightrag_storage.lock`, `.lightrag_anchor.lock` or
  `.lightrag_anchor_bind.lock`, in `LightRAG.__post_init__` before any
  directory exists, whenever a configured storage -- the configuration
  storage included -- keeps a workspace directory under `working_dir`
  (`validate_deployment_workspace`): such a workspace directory would
  collide with a root-level file. A deployment entirely on database
  backends creates no workspace directory and is held to
  `validate_workspace` alone (path traversal, the `$` prefix). So are their
  filesystem aliases -- another
  letter case or Unicode normalization (macOS, Windows; Unicode canonical
  caseless matching, `caseless_alias`) or trailing dots and spaces (which
  Windows strips). A name of only dots and spaces is refused too: Windows
  strips it to `working_dir` itself, the empty workspace's directory. So is
  a drive-qualified name (second character `:`, as `ntpath` reads it), which
  Windows joins outside `working_dir`; refused on every platform so a
  deployment stays portable. The setup wizard cannot decode escapes, so it
  applies the same rule by mapping the only thirteen non-ASCII characters
  whose case fold is ASCII (`_ASCII_FOLDING_NON_ASCII`, pinned by a test to
  `caseless_alias` and to `setup.sh`) before folding ASCII case. The same check applies to anchor members,
  discovered snapshot locations and migration source scopes. Names are never
  rewritten. `_lightrag_config` is an ordinary workspace.
- **One group per `working_dir`.** Every snapshot carries the normal
  identity row with the anchor's UUID, its own workspace's registered rows,
  and a server-scope owner row `$meta/json_shard` =
  `{"workspace": w}`. `inspect_shard_rows` validates a snapshot before any
  baseline is read: the owner must equal the workspace its location names
  (`""` at the root, the child's exact name below it -- or, where a
  decomposing filesystem lists the child in another Unicode normalization,
  the owner's stored spelling when it resolves to that same directory and
  is not listed itself; nothing is renormalized), checked first so a
  copied or moved snapshot is named as such; any other workspace's row, an
  unregistered key or a foreign server-scope row refuses. Classification is
  by key; the content of a registered per-workspace row is judged by that
  row's own reader (a start refuses a malformed baseline when it reads it,
  and the clear tool still deletes one by key). Neither the UUID nor the
  owner proves freshness or baseline correctness.
- **In-process bookkeeping is per physical file.** A JSON configuration
  storage keeps `workspace == CONFIG_CONTAINER_TAG` (the category requires
  it) but keys its shared-namespace bookkeeping (init claim, namespace lock,
  update flags, cleanup) by the snapshot's real path, so several workspaces'
  snapshots can be open in one process tree without aliasing.
- **The only server-scope setting is the identity.** A future mutable
  server-scope key needs a sharing or split policy before it is introduced;
  it must not be replicated into divergent snapshots as if they were a
  shared database. A migration into JSON refuses server-scope rows other
  than the identity.

**Decision: the anchor keeps the member list.** `members` is the
authoritative set of registered snapshots. Its purpose is complete-group
migration: JSON-to-database refuses if even one registered member is
missing, while that inventory survives. It also tells a lost registered
snapshot from a new workspace.
*Alternative considered:* an immutable anchor, snapshots copying its UUID,
and migration discovering them by scanning. That removes the anchor rewrite
at startup, registration serialization and two resumable residues; a lost
snapshot would only need fresh EMPTY/PROBE evidence. *Why not:* discovery
cannot tell a never-created snapshot from a deleted one, so a migration
could report success while omitting an inactive workspace; business
directories are not an inventory of configuration members; an
operator-supplied inventory only moves the obligation.
*Cost accepted:* a first use appends to the anchor under the bind lock, so a
normal start may now replace the anchor -- membership append only; its
backend and UUID change only through the offline migration or a
stopped-writer deletion and rebind.

**Startup (the JSON branch of step 1b):**

```
anchor lists this workspace -> verify: snapshot holds identity == anchor UUID
                               and owner == workspace; otherwise refuse
                               (member_missing / shard_invalid / uuid_mismatch)
otherwise, under the bind lock, re-read the anchor:
  no anchor  -> scan the surviving snapshots (below)
                  none: new UUID; publish {uuid, members: []} no-clobber FIRST
                  consistent: adopt their UUID; publish their owners as members
                  conflicting UUIDs / invalid / unreadable: refuse
  not a member -> its snapshot must be empty, or exactly identity + owner
                  of this group (an interrupted registration, reused);
                  application rows or a foreign UUID/owner refuse, untouched
               -> write identity + owner, strict flush, read back -- a reused
                  pair is flushed too, and rewritten unless the FILE already
                  holds it: the rows may be only in the shared memory of a
                  worker whose flush failed or was cancelled
               -> the file on disk must hold identity + owner
               -> append the workspace to the re-read anchor (atomic replace),
                  read back; unreadable read-back = indeterminate
then the baseline precheck and the rest of the start, as for every backend
```

| interruption / condition | residue and recovery |
| --- | --- |
| group anchor published, first snapshot not written | empty membership is valid; the retry reuses the UUID and registers |
| snapshot metadata durable, member append not published | the retry validates the metadata-only snapshot and appends |
| registered, baselines not yet established | the existing evidence gates run again; registration is not model evidence |
| registered snapshot missing or corrupt | refused; restore the complete snapshot. Never re-created in place |
| anchor missing, consistent snapshots survive | adopted, members rebuilt from them, bytes unchanged, WARNING |
| anchor missing, the selected database identity survives | adopted; retained JSON sources are not scanned |
| publish or fsync reports failure after a possible replace | read back: committed, unchanged, or indeterminate -- never a false rollback |

**Rebinding after the anchor is deleted.** With every server and maintenance
writer stopped, deleting the anchor remains the sanctioned rebind; no recovery
command exists or is needed. A JSON candidate adopts the surviving
consistent snapshots; a database candidate adopts the selected container's
identity and never scans JSON paths. The warning names the backend, the
UUID, the anchor path and the discovered members, and says the previous
binding and historical member list could not be verified. *Residue:* a
snapshot lost before the deletion is not listed and not recovered -- its
records were already gone. If it reappears, the migration's extra-snapshot
check catches it. Consistent retained JSON sources adopted after a JSON-to-
database migration may be stale; the rebind never claims to synchronize
them. Conflicts, unreadable files and invalid metadata still refuse.

**The scan is bounded.** `discover_shards` probes the root snapshot and one
file in each direct child directory. A child that is a symlink to a
directory is followed for that one probe, because the running storage
follows it too: a workspace registered through a symlinked directory is
discovered by a rebind and a migration alike. It never recurses (a link back
to `working_dir` is probed once, not walked) and never reads a business
file. Something present that is not a regular file,
a read or permission error, or a snapshot under a child name that is not a
legal workspace refuses by path. One permission error is not a refusal: a
child directory the server's user may not search (`lost+found` on a mounted
volume, a directory another service owns) is skipped with a WARNING. That
user can neither have written a snapshot there nor serve one, and refusing
would stop every first start on such a volume. **Accepted residue:** a
workspace directory whose permissions were broken after it registered is
left out of a rebind's member list; once access is restored its next start
refuses the unregistered snapshot (`shard_invalid`), whose recovery is the
rebind. The snapshot file itself is never
followed: every save is an atomic replace, so the first flush would turn a
symlinked snapshot into a regular file and leave its target stale. The JSON
configuration storage applies the same check to its own snapshot before it
opens it (a FIFO there would block the read forever), and a start and a
maintenance tool's verification (`verify_configuration_identity`) repeat it,
so neither serves or flushes a file a rebind or migration then refuses.
One physical directory holds one workspace: a snapshot reachable under two
names (a child symlinked to a sibling or to `working_dir`) refuses
discovery, naming both, and a start or tool check whose own directory is
one physical directory with `working_dir` or another direct child refuses
before anything is written (`check_snapshot_location`), since the scan
would otherwise find its snapshot under the other name and refuse it for
its owner. Directories without a snapshot are not members.

**Locking.** Registration is a read-modify-write of the member list, so it
runs under the exclusive bind lock (a held lock is waited for, up to its
timeout, never bypassed). Every other way the lock cannot be taken -- on
POSIX any `flock` error but `EWOULDBLOCK` (`ENOLCK` on NFS without lockd,
`EOPNOTSUPP`, an I/O error), and on every platform a lock file that cannot
be opened -- makes the bind lock **fail open with a warning**, so a single
JSON server (the unset-Redis default included) still starts on such a
volume; serialize first starts there. No errno list tells "unsupported"
apart reliably across NFS and SMB, so the rule is "identified contention is
never bypassed", not "only unsupported locking fails open". Windows' `msvcrt.locking` cannot tell "unsupported" from
"held", so every failure there reads as contention and a genuinely
unsupported filesystem times out and refuses, even for one instance. *Residue
of failing open:* two concurrent appends can lose a member even though both
report success. The next start of that workspace refuses its unregistered
snapshot (it holds rows), and a JSON-to-database migration refuses on the
extra snapshot; *recovery:* stop every instance, back up and delete the
anchor, start again. If both the member entry and its snapshot vanish, no
scan can tell; neither can one detect an old anchor restored with matching
old data. Offline operations keep requiring `--assume-exclusive` where their
exclusive lock cannot be enforced.

**Maintenance tools never register.** The rebuild and clear tools derive
one workspace's snapshot, verify owner, UUID and membership, and refuse an
unanchored or unregistered JSON workspace with `member_unregistered` and the
advice to start the server once, stop it and rerun -- or, for a name the
server would rewrite (an exact SDK name `--workspace` selects), to register
it with a library start, since the server can never register it. Registration comes
before the embedding checks, so a later model or probe refusal does not stop
a rebuild. A registered but damaged snapshot needs restoring, not that
advice. Database backends keep their unanchored behavior.

**The migration moves the whole group** (*Offline migration*).

### The setup wizard

The wizard applies the same rules, so it never approves an `.env` that the
server then refuses:

- **`make env-storage`**
  - uses the runtime default (JSON for Redis) and asks before moving an
    existing configuration container or repairing an invalid selection;
  - pins `LIGHTRAG_CONFIG_STORAGE` to a readable anchor's backend without a
    configuration-backend prompt, including when the business KV changes;
  - collects the chosen backend's connection settings;
  - rechecks the anchor after the runtime target is settled, since switching
    between host and Compose also switches the directory the next server
    reads; if that adds a database backend, it collects its connection and
    Docker settings, then checks the final runtime again;
  - reports the final anchor before writing.
- **`make env-validate`**
  - refuses an unadmitted configuration backend, whether it is set
    explicitly or inherited;
  - refuses a backend type the readable anchor does not bind;
  - only warns about an anchor its narrow parser cannot confirm, since the
    server reads that one strictly and says why.
- **"Readable" means what the server's parser accepts.** The whole file
  must be one JSON object with exactly the three members (five for
  `JsonKVStorage`: plus `"layout": "json_shards"` and the `members` string
  array) and nothing around it, and a repeated key keeps its last value, as
  in Python's `json`. A per-field match would pass a file with an extra
  member, which the server refuses, and could read another backend out of a
  repeated key. Member names are compared literally, so each must have the
  one spelling the server writes: a raw non-ASCII byte, a `\u` escape of an
  ASCII character or one with an upper-case hex digit is unreadable. Then a
  path separator, `.`/`..`, a reserved root name or its case (ASCII, or one
  of the thirteen escapes whose fold is ASCII) / trailing dot or space
  alias, or a repeat is unreadable -- exactly as the server
  refuses them.
- **An empty host `WORKING_DIR=` is the server's start directory**, as
  `os.path.abspath("")` makes it; only an unset key gets `./rag_storage`.
- **A host `WORKING_DIR` using `${...}` is not resolved.** The server's
  python-dotenv expands it; a second expansion here would be a second answer
  to drift from the first. Both flows warn that the anchor was not checked.
- **The wizard reads the `.env` it writes: plain `KEY=value` lines.** Other
  python-dotenv forms that only a hand edit produces are neither parsed nor
  flagged: `export KEY=`, quoted or bare keys, spaces around `=`, inline
  comments, backslash escapes, multi-line quoted values, a key bound twice
  in different forms, Unicode whitespace, a lone CR as a line ending.
  Modelling dotenv's grammar in bash would be a second parser to drift from
  the server's. A hand-edited `.env` is the operator's to keep consistent:
  at worst the check runs on the plain value, and the server still refuses
  a mismatched anchor at startup with nothing written. Regeneration
  rewrites the keys the wizard manages as plain `KEY=value`. What the wizard
  writes itself it reads as dotenv does, including a doubled backslash in a
  single-quoted value, which dotenv decodes to one.
- **`.env` is the wizard's only source of values.** It is a static `.env`
  tool: the shell it runs in says nothing about the environment a server
  will start from, so exported variables are never consulted, even though a
  host server loads `.env` with `override=False`. An exported value that
  contradicts `.env` is the operator's to reconcile.
- **The path is normalized lexically before the lookup**, as the server's
  `os.path.abspath` does: `./missing/../actual` is `./actual`.
- **A lookup that finds nothing is absence only below a searchable
  directory.** An ancestor that cannot be searched or is not a directory
  makes the server's `open()` fail and refuse, so the wizard reports that
  anchor as unreadable, never absent. So does a symlink that does not
  resolve: it may be a loop (`ELOOP`) as well as dangling. The anchor file
  itself being a symlink is unreadable too, as the server refuses it.
- **The migration command the wizard recommends names `WORKING_DIR`**
  whenever the anchor's directory is not the one the tool resolves from the
  host `.env`, as for every Compose deployment.
- **`make env-base` and `make env-server`** run the same admitted check
  before writing. They ask for a backend only when the file would otherwise
  be unstartable, and leave a sound `.env` byte-identical. They can switch
  between host and Compose too, so they report the anchor the same way once
  their runtime target is settled.
- **The wizard never moves the container as a side effect.**
  A readable anchor fixes the selected backend, including when `.env` names
  another backend. Without one, `select_config_storage` computes *where the
  records are* once from the previous `.env`: an explicit selection survives,
  and a changed KV backend prompts with the previous backend as its default.
- **The wizard reads the anchor and never writes, moves or deletes it.** It
  reads it at the `WORKING_DIR` the server will use on this host, which is
  `./data/rag_storage` for the compose runtime.
- **Database choices collected during a runtime switch survive that run.**
  If a provisional anchor adds a database and the operator chooses Docker,
  the final runtime may select another configuration backend. The unused
  database service, connection settings and deployment marker remain in the
  confirmation summary and output. This is an accepted extra service, not a
  configuration migration: automatically removing it and reversing the
  runtime switch can select the original anchor again. On the next
  `make env-storage`, requirements are computed from the saved runtime;
  unused deployment markers and wizard-managed services are removed when
  Compose is regenerated. Connection values remain available as defaults.
- **Operator edits to the compose file are kept, not interpreted.**
  Regeneration preserves what an operator adds to the lightrag service,
  such as another mount or an `environment:` entry like
  `LIGHTRAG_KV_STORAGE` (which then outranks `.env`). The wizard does not
  read any of it; following arbitrary edits would make it a second Compose
  implementation. Keeping such an edit consistent with the anchor is the
  operator's responsibility, and a finding that the wizard misjudges an
  edited compose file is outside its scope.

### `*_WORKSPACE` is legacy compatibility, and baselines do not follow it

A baseline is keyed by the workspace the **caller** named. Each backend
applies its own `*_WORKSPACE` override inside its constructor, below the
layer that computes that key. An override therefore deliberately collapses
distinct logical workspaces onto one physical container, and the record and
the container it describes can sit under different names.

The key is not re-scoped by the effective workspace. The overrides exist to
keep legacy data reachable, and they are meant to be invisible above the
storage layer. Keying records by them would build them into the record format
and bless the unsupported act of using one to *move* data.

So the rule is announced, not enforced. `warn_about_workspace_overrides()`
runs once per server start, from `lightrag_server.main` and the Gunicorn
master's `on_starting`, and names every override in effect. Recovery if one
was used to move data: point it back, or rebuild the moved target with
`lightrag-rebuild-vdb`. The configuration container itself is never affected,
because no override applies to a name written in code.

### What discriminates two deployments on one server

The container's name is the same for everyone, so two deployments pointed at
one PostgreSQL, MongoDB or OpenSearch share its table, collection or index.
The **row key's scope**, the business workspace the row is about, keeps their
records apart, and different deployments are required to use different
business workspaces (`ServerInstanceContract.md`). Two deployments that share
a backend **and** a workspace name overwrite each other's baselines. That is
the unsupported case listed under *Accepted residues*.

**The container identity is not a deployment id.** The UUID identifies the
whole container and is never a row discriminator. It lives inside the
container and travels with it (a dump/restore keeps it). A start without an
anchor adopts the UUID the container already has, and an ordinary redeploy
that keeps `WORKING_DIR` and the container passes unchanged. Two deployments
sharing one container correctly share its identity. The deployment id this
section rejects is in *Rejected alternatives*.

### One server at a time on a file-backed configuration

`JsonKVStorage` shares its in-memory copy only inside one process tree and
publishes by rewriting the whole file. Two process trees on one snapshot
would each rewrite the file over the other. An overwritten baseline reads
back as **absent**: the recorded decision is lost, and a new one needs fresh
evidence. The shared identity may survive the overwrite, so the anchor alone
cannot detect lost workspace rows. The in-process guard (*One file per
namespace per process tree* in `FileBackedSnapshotContract.md`) cannot see
another process tree.

So a JSON configuration storage **claims its workspace's snapshot
directory** for the life of its process tree (`acquire_working_dir_lock` on
`json_config_dir(working_dir, workspace)`), and a second process tree on the
same workspace is refused with `WorkingDirectoryInUseError`. A claim locks
its own file, not a subtree: servers on different workspaces claim
different files and run side by side, and the empty workspace's root claim
does not block them. That also newly **detects** two JSON-configured servers
on the same workspace and `working_dir` where the OS lock works.

- **It is an OS lock, not a PID file.** The kernel releases it when the
  holder dies, so nothing stale is left to reap.
- **`fork` shares it.** The Gunicorn master takes it in `on_starting`, before
  forking. The workers inherit it and count themselves in. The master
  resolves the directory with `configuration_selection_from_env()`, fed the
  **parsed** working directory and workspace: neither is written back to the
  environment, so `run_with_gunicorn` hands the parsed values to the config
  module, and `resolved_working_dir()` / `resolved_workspace()` prefer them.
- **It fails open.** Where the filesystem cannot lock (NFSv3 without lockd,
  SMB/CIFS), it logs a warning and proceeds.
- **Only a file-backed configuration storage claims.** A server-backed one
  claims nothing.
- **`lightrag-rebuild-vdb` and `lightrag-clear-storage` take the claim too.**
  Each is a second process tree by construction.

Three lock files make separate statements. The two anchor locks sit
directly in `<working_dir>`; the claim sits beside each JSON snapshot (for
the empty workspace, also directly in `<working_dir>`):

| file | mode | taken by | purpose |
| --- | --- | --- | --- |
| `.lightrag_storage.lock` | exclusive | a JSON configuration storage's process tree | one server per JSON workspace snapshot |
| `.lightrag_anchor.lock` | **shared** for every starter, **exclusive** for `lightrag-migrate-config` | server, Gunicorn master before fork, SDK, rebuild and clear tools; the migration | no migration while anything runs on this `working_dir` |
| `.lightrag_anchor_bind.lock` | exclusive, polled, bounded wait | a start that finds **no** anchor, or a JSON start whose workspace is not a member | one first bind, and one member append, at a time across the servers sharing this `working_dir` |

The order is: the anchor lock, the snapshot claim, then the bind lock inside
step 1b. Where locking is unavailable (a filesystem without locks, a
read-only directory, or Windows, whose `msvcrt.locking` has no shared mode),
the shared anchor lock and the claim fail open with a warning; the bind lock
fails open on everything but identified contention, and on Windows treats
every locking failure as contention (*JSON configuration shards*). The
migration refuses unless the operator passes `--assume-exclusive`.

#### The claim goes back last, and only after the teardown

Releasing the claim while this process still holds shared-namespace holds or
unflushed writes would let the next server rewrite the same file. So
`finalize_storages()`:

- keeps the queue drains interruptible, and absorbs a cancellation there;
- runs the storage teardown as a shielded task, drained to completion;
- releases the snapshot claim, then the anchor lock, in a `finally`,
  after that task;
- re-raises the absorbed cancellation.

The startup rollback shields each release. It drains every release that a
cancellation detached before it hands the claim back, because
`asyncio.shield` keeps a release alive but does not finish it.

## Keys

```
<workspace>/<suffix>          a named workspace's setting
$default/<suffix>             the empty workspace's setting
$meta/<suffix>                internal metadata
```

- **The separator is `/`, never `.`.** `validate_workspace()` forbids `/`
  and a leading `$`. Normal names such as `meta`, `default` and
  `_lightrag_server` are legal and cannot collide with reserved key prefixes.
- **Empty stays empty in data.** `$default` encodes only the key prefix;
  business rows retain `workspace: ""`, and the shard owner retains
  `value.workspace: ""`. Physical backend workspace and path rules do not change.
- **Keys are never reparsed.** Registered metadata keys identify metadata.
  Business rows carry the actual workspace for migration routing.
- **Metadata requires `SERVER_SCOPE`.** The sentinel object addresses
  registered metadata suffixes. A business workspace cannot request them.
- **OpenSearch's lossy sanitization cannot reach the container.** For the
  `config` namespace, `_resolve_workspace` consults no workspace at all.
  `_build_index_name` refuses, before a client opens, any *other* namespace
  whose index name would normalize onto the container's.

## Row shape

Business configuration rows have this shape:

```json
{
  "schema_version": 1,
  "workspace": "<actual workspace, including the empty string>",
  "updated_at": "<iso8601>",
  "updated_by": "<component that wrote it>",
  "value": { }
}
```

The `$meta/storage_identity` and `$meta/json_shard` rows have the same audit,
version and value fields but **no outer `workspace` field**. Identity contains
`value: {"uuid": ...}`; shard ownership contains `value: {"workspace": ...}`.
Readers reject an outer workspace on either metadata row. Workspace clear
still deletes only registered business keys, never metadata.

This replaces the unreleased dev format directly: there are no old-key
aliases, fallback reads or automatic rewrites of the previous envelopes.

`schema_version` is per key, not global. A reader requires an integer equal
to the key's registered version before it interprets `value`. A missing,
unsupported or wrongly typed version (booleans included) is an unreadable
record: it raises `ConfigurationStorageError`, and is never treated as absent
or replaced at startup.

## Key registry

`CONFIG_KEY_REGISTRY` is the complete list of keys. Every entry declares its
suffix, scope, schema and `schema_version`, readers, writers and `sensitive`
flag. `make_config_row` refuses an unregistered suffix. Nothing enforces the
`readers` / `writers` tuples, so a new caller declares itself there before it
touches a row, and `tests/config_store/test_config_store.py` pins the lists.

| suffix | scope | readers | writers |
| --- | --- | --- | --- |
| `storage_identity` | server | startup, rebuild tool, clear tool, migration | startup (bind), migration (into its target) |
| `json_shard` | server, JSON snapshots only | startup, rebuild tool, clear tool, migration | startup (registration), migration (into a JSON target); never copied out of JSON |
| `embedding/entities`, `embedding/relationships`, `embedding/chunks` | workspace | startup, rebuild tool, clear tool, migration | startup (claim), rebuild tool (record), `/documents/clear` and clear tool (delete), migration (copy) |
| `legacy_chunk_ownership` | workspace | purge, shared-chunk repair, migration | purge, shared-chunk repair, both workspace clears, migration |
| `corpus_version` | workspace | queries, migration | insert pipeline, document deletion, admin graph writes, `ainsert_custom_chunks`, shared-chunk repair, rebuild tool, forward-index rebuild tool, `/documents/clear` and clear tool (rewrite), migration (copy) |

No key is `sensitive` yet. What that flag must *do* is an open item (*Not
implemented yet*).

## The anchor and the container identity

When `LIGHTRAG_CONFIG_STORAGE` is unset, the configuration backend is
re-resolved from `kv_storage` on every start (JSON for Redis). Without an anchor, a changed KV
selection would silently move the container. The recorded baselines would be
replaced by fresh probe verdicts, and records that probing cannot re-derive
would be lost. The anchor turns that drift into a refusal.

**It has two pieces.**

- **The identity.** `$meta/storage_identity`, registered with
  `SERVER_SCOPE`, holds `{"uuid": <UUIDv4>}` and identifies the whole
  container. Every workspace in the container shares it.
  - It is generated once, by `new_storage_uuid()` (`uuid.uuid4()`, drawn from
    the OS CSPRNG), and only when the row is confirmed absent.
  - It is never overwritten once valid.
  - A workspace clear, a rebuild and row maintenance never touch it:
    `delete_workspace_configuration` deletes only registered per-workspace
    suffixes.
- **The anchor.** `<working_dir>/config_storage_anchor.json`
  (`lightrag/config_anchor.py`) holds exactly `schema_version` (integer
  `1`), `backend` and `storage_uuid`; a `JsonKVStorage` anchor adds
  `layout: "json_shards"` and `members`. It holds no host, port, path,
  credential or connection string. Its path depends only on `working_dir`:
  it lives directly under it, outside every workspace, the empty one
  included.

A UUID is used rather than only the backend type because a type-only anchor
catches KV drift and nothing else. The UUID also catches a same-type change:
another database or an empty one, a snapshot from another deployment, or a
restore from a backup older than the identity.

### What is compared

| change | result |
| --- | --- |
| IP, port, DNS or credentials change; type and UUID unchanged | passes; a connection failure still fails normally |
| same backend type, different UUID | refused |
| anchor present, container UUID missing | refused; no UUID is created |
| backend type changed, even with the UUID copied over | refused |
| a JSON snapshot copied from another deployment | refused by the UUID (and by the owner when copied under another workspace name) |
| identity matches, an embedding baseline does not | refused by the baselines, unchanged |
| anchor deleted by the operator | the no-anchor branch: adopt the container's UUID, or create one |

The UUID identifies a logical container. It is not a credential and does not
prove that a database is unique or complete: a clone or an old backup carries
the same UUID. Clone, rollback and tamper detection are out of scope.

### Reads and writes

- **The anchor is read strictly.** Its structure, the exact `schema_version`,
  an admitted backend, a canonical UUID and, for JSON, the layout and a list
  of distinct legal member names are all validated; a database anchor
  carrying `layout` or `members` is refused. Only "file does not exist" is
  the no-anchor branch. A permission error, a directory in its place, a
  truncated or corrupt file or an unknown version refuses
  (`ConfigurationIdentityError`, cause `anchor_unreadable`), and so does
  anything that is not a regular file -- checked with `lstat` before the
  open, so a FIFO cannot block it. A symlink (valid or dangling) is refused
  because every publish is an atomic replace of the path: it would swap the
  link for a private regular file and leave its target with the old member
  list. Persist the anchor by persisting `working_dir`, not the one file.
- **The identity row is read strictly.** A backend error, a wrong schema
  version or scope, or a non-canonical UUID is an error, never absent.
- **The identity is written through `flush_configuration_storage`**, with a
  strict read-back. A write still retained in OpenSearch's process-local
  buffer is therefore a failure (*A flush that retained anything is a failed
  flush here*).
- **The anchor is written durably, in two modes.** Both write a temp file in
  the same directory, `fsync` it, publish it, and then `fsync` the directory
  where the platform can. Every failure raises with a definite message; none
  is reported as success.
  - The **bind** publishes no-clobber: `link` then `unlink` on POSIX,
    `rename` on Windows. Where hard links are unavailable it claims the name
    with `O_CREAT | O_EXCL` and then replaces that empty claim with the temp
    file, so it rests on no lock (the bind lock fails open, and the keyed
    lock sees one process tree). The residue: until the replace lands, the
    anchor is an empty file that every reader refuses as unreadable. A crash
    in that window leaves the empty file for the operator to delete, which
    is the sanctioned rebind.
  - The **migration** publishes by atomic replace, and so does a JSON start
    appending its workspace to the member list -- under the bind lock, from
    an anchor re-read inside it. Nothing else replaces an anchor; a normal
    start never changes its backend or UUID and never deletes one.
- **`WORKING_DIR` must persist,** whichever backends are selected, and the
  anchor belongs in backup and restore. An ephemeral `WORKING_DIR` loses the
  anchor on every restart and makes the check vacuous, which is why the
  no-anchor bind logs at WARNING. A read-only `WORKING_DIR` fails the first
  bind loudly.

### Startup: steps 0a–0c and 1b

```
0a. take the shared anchor lock                            (not sticky)
0b. strict-read the anchor
0c. anchor present and the candidate backend type differs
      -> refuse before the configuration storage initializes
    (then the JSON snapshot claim)
1.  initialize the configuration storage
1b. under keyed lock "configuration_identity"             (sticky; rolled
      re-read the anchor                                     back like step 2)
      anchored:     identity equal -> continue
                    missing / different / invalid / error -> refuse
      not anchored: take the bind lock, re-read the anchor
                      (another server may have bound: verify against it)
                    identity present -> adopt it
                    confirmed absent -> create it: upsert, strict flush,
                                        strict read-back, compare
                    publish the anchor {candidate backend, uuid}, no-clobber
                    WARNING: container, uuid, adopted or created
      JSON:         see *JSON configuration shards* (membership, rebind)
2-9. see *Startup sequence*
```

- **Steps 0a–0c open nothing**, so a failure there is ordinary, not sticky,
  and hands the lock back (*Where stickiness starts*).
- **The Gunicorn master runs 0a–0c in `on_starting`** before forking, so a
  type mismatch refuses the master rather than every worker. Workers run
  0b–1b themselves.
- **The anchor is published as soon as the identity is confirmed**, before
  any business storage initializes. It records the binding, not whether any
  baseline is recorded.
- **The keyed lock serializes the workers of one master.** The bind lock
  serializes a first bind, and a JSON member registration, across the
  servers sharing a `working_dir`: those servers all bind the same
  container-wide row or member list, and the keyed lock cannot see them. A
  registered start never takes the bind lock, so running servers never
  serialize on it.

**Why there is no `pending` state.** The identity is written first and the
anchor second, so every interruption heals by adoption:

| interrupted after | next start | outcome |
| --- | --- | --- |
| identity durable, anchor not published | no anchor, identity present → adopt | heals |
| anchor publish failed | start fails loudly; the retry adopts the durable identity | heals |
| any of steps 2–9 | anchor and identity already consistent | the sticky-failure rules |

### Refusals, and the rebind

**Deleting `config_storage_anchor.json`, with every server and maintenance
writer on this `working_dir` stopped, is the sanctioned rebind.** The next
start binds to whatever container the current configuration selects -- for
JSON, the surviving consistent snapshots, whose owners become the members --
and logs a WARNING naming the container, the UUID and, for JSON, the
discovered members. For that one start, drift detection is off and
protection falls back to the baselines, the coverage gate and the
per-container markers. A JSON rebind cannot list a snapshot that was lost
before the deletion; conflicting snapshot UUIDs, unreadable files and
invalid metadata still refuse.

It is the recovery for a container intentionally emptied or replaced, for a
backup older than its identity, for a JSON member lost by an unprotected
concurrent append, and for a JSON member whose snapshot is gone for good (a
workspace directory removed on purpose): the rebuilt member list leaves it
out, and its next start registers it anew. Back the anchor up first where possible. Never delete it
while servers run: running processes do not re-read it, and a respawned
Gunicorn worker would rebind.

Every refusal names the expected and actual backend type and UUID, and the
anchor's path, and hides credentials. The advice depends on the cause:

| refusal | first advice | deleting the anchor |
| --- | --- | --- |
| container UUID missing | if the container was intentionally emptied, replaced or restored from an old backup, delete the anchor (path given) | primary recovery |
| backend type differs | set `LIGHTRAG_CONFIG_STORAGE` to the anchored backend explicitly, or run `lightrag-migrate-config` | listed last, marked as abandoning every record in the old container |
| same type, different UUID | check that the connection settings point at the intended database | listed last, same warning |
| JSON: registered snapshot missing or without identity/owner (`member_missing`) | restore the complete snapshot from backup | the recovery when the snapshot cannot be restored or the workspace's directory was removed on purpose: nothing re-creates a lost snapshot in place, but the rebind lists only the snapshots that survive, so the workspace's next start registers it anew, without its baselines. A snapshot that still holds records but lost its identity or owner row must first be backed up and moved out of `WORKING_DIR`: the rebind refuses it (`shard_invalid`) |
| JSON: unregistered snapshot holding records (`shard_invalid`) | a lost registration or a copied/restored file: stop every instance, back up and delete the anchor, start again | primary recovery for a lost registration |
| JSON: a snapshot whose UUID is not the group's (`uuid_mismatch`) | restore the workspace's snapshot from this deployment's backup; if its records are disposable, move the snapshot out of `WORKING_DIR` (a registered member: then also back up and delete the anchor, so the member list is rebuilt without it) and the next start registers the workspace anew | alone, does not help while the snapshots disagree -- the rebind refuses them; it is the recovery only when EVERY snapshot carries the other UUID, i.e. the anchor is the stale side |

### Maintenance tools

`lightrag-rebuild-vdb` and `lightrag-clear-storage`:
- take the shared anchor lock;
- resolve the backend through the same selection code as a start;
- refuse a backend-type mismatch before anything opens;
- **verify** the identity (`verify_configuration_identity`) after the
  configuration storage opens and before any data storage does.

They never create or rewrite the anchor, the identity or a JSON member. With
no anchor and a database backend they say that nothing was verified, and
proceed. With JSON, the workspace must be a registered member: an unanchored
or unregistered workspace refuses (`member_unregistered`) with the advice to
start the server once, stop it and rerun the tool.

### Offline migration: `lightrag-migrate-config`

`lightrag/tools/migrate_config.py`; the operator guide is
`lightrag/tools/README_MIGRATE_CONFIG.md`.

- **It moves the container across backend types only.** A same-type move is
  the backend's own dump/restore (for JSON, copying the whole `working_dir`):
  the identity travels with the data, and "same type, same UUID" passes.
- **A JSON side is the whole group** (`JsonShardGroup`), never the invoking
  workspace's snapshot alone. As a source, the anchor's members and the
  non-empty snapshots on disk must agree in both directions -- a missing
  member or an extra snapshot, a metadata-only one included, refuses before
  the target is opened -- and every member must carry the anchored UUID and
  its owner. A group with no member (a database container that held only its
  identity, or a first start stopped before registering) is still valid and
  migrates with the anchor's UUID. Owner rows are layout metadata: hidden from the copy, never
  written to a database. A row is server-scoped by its key (a registered
  server-global key), never by its `workspace` field, so a tenant named
  `_lightrag_server` migrates like any other workspace; a metadata row
  refuses a JSON target. A non-empty snapshot without an identity or owner
  row is damaged and refuses on either side, as it does at a start and a
  rebind: automatic recovery is limited to consistent state. As a target,
  the source's workspaces and every
  snapshot already on disk are validated before any write, and only the
  existing snapshots are claimed then; the directories of the snapshots the
  copy creates are claimed once the target was classified as empty or as
  this migration's, so a refused target creates none -- a
  source row whose key is not a registered key of its own scope refuses
  there, since a snapshot written with it would fail verification and could
  not be converged by the next run, and so do distinct workspaces that differ
  only in letter case, Unicode normalization or trailing dots/spaces, which a
  case- or normalization-insensitive filesystem would store in one directory
  (Unicode canonical caseless matching, `caseless_alias`, over the whole
  planned set before any directory exists), and so does a planned workspace
  whose directory is one physical directory (same device and inode) with
  any other existing child directory or with `WORKING_DIR` itself -- through
  a symlink or a case-insensitive spelling, with or without a snapshot in
  it, since the next discovery would find the snapshot through that name
  too, and the directory claim is reentrant by realpath, so nothing later
  would stop both opening one snapshot; a
  same-UUID snapshot (a retained source of an earlier JSON-to-database
  migration) is this migration's to converge, anything foreign refuses. A
  snapshot whose workspace has no rows left in the source keeps identity and
  owner only and stays a member, so it never becomes an unregistered stale
  snapshot. The committed JSON anchor lists every snapshot that holds rows.
- **The report says the whole container moves.** Every run (and, before the
  interactive confirmation, a read-only preview) lists every workspace to be
  migrated, stating that it is not only the invoking server's `WORKSPACE`;
  a JSON target also lists each snapshot's fate and flags workspaces with no
  directory under `working_dir` as possibly another deployment's, copied as
  stale. The scope itself is deliberately not narrowed: omitting a sibling
  instance's workspace would lose its recorded baselines when the anchor
  switches.
- **It keeps the UUID.** The backend type already tells the source and the
  target apart.
- **It resolves both sides' connections from separate env files.** Two
  backends of different types read disjoint variables. The tool refuses
  conflicting values for a variable either backend reads, and refuses an env
  file that names a different `WORKING_DIR`. It never writes an env file or
  logs a credential.

```
1. take the anchor lock EXCLUSIVELY; strict-read the anchor
     no anchor, target unadmitted, or target type == anchored -> refuse
2. open the source as the anchored type; its identity must equal the anchor's
   enumerate it; a malformed row is refused and listed
3. classify the target
     empty                         -> claim it
     identity == the anchor's UUID -> an earlier attempt's residue: resume
     anything else                 -> refuse; no overwrite, no merge
4. write the target's identity (same UUID) FIRST: the ownership marker
5. copy every row, paged, key and envelope verbatim; delete and flush the
   target rows the source does not hold or holds differently BEFORE upserting,
   so a merging upsert keeps no stale field
6. strict flush; compare every row with the source, backend metadata excluded
7. replace the anchor {target type, same UUID} atomically   <- COMMIT
```

- **`--dry-run`** takes the lock shared, runs steps 1–3 and writes no row.
  Opening the target at step 3 is an ordinary backend `initialize()`, which
  provisions a missing container as any start on that backend would; a JSON
  target opens only the snapshots that already exist. The identity is the
  first **row** the migration writes, not the first byte on the target.
- **Before step 7 the anchor is unchanged**, and a re-run resumes, converging
  the target onto the *current* source. A source lost during the copy is such
  a failure too, never a raw backend error. So is a claim whose identity
  write errored: the server may have committed the marker before the client
  saw the error, so it is never reported as a refusal, and the re-run's
  classification finds the marker. The rule is general: from the claim on
  (steps 5–6), nothing is reported as a refusal. A source row that turned
  bad after step 2, or a target identity that reads back malformed during
  verification, fails the attempt, and the re-run refuses by name.
- **"Well-formed" means the fields a reader interprets:** an integer
  `schema_version`, a string `workspace` and a mapping `value`. The
  diagnostic `updated_at` / `updated_by` are copied verbatim and verified by
  digest; they are never grounds to refuse. A backend's typed corruption
  (`CorruptStorageRecordError`) is one damaged row, refused by name, not a
  store failure.
- **The tool gives back its JSON snapshot claims before the anchor lock,**
  the order every starter uses. A storage whose `initialize()` fails is
  finalized before the failure is reported.
- **The anchor read under the lock must be the one the command started
  from.** The command chose which connection settings are the source's from
  the anchor it read before the lock. If another migration moved the anchor
  in between, the run is refused before anything opens.
- **A source that cannot be read at step 2 is a refusal,** never a
  resumable failure. Nothing is claimed yet: restore or reconnect the source.
- **A target refuses any source row carrying a field it reserves,** before
  the claim: `id` on PostgreSQL (returned as the key on every read) and
  `__mirrored_id` on OpenSearch (written as the key and dropped from every
  read). Such a field could neither be read back nor told apart from the
  backend's own value on a later migration out of it.
- **A replace that reports failure is re-checked against the file,** so a
  directory `fsync` failing after the replace landed is reported as switched.
  When the anchor then cannot be read back, the outcome is reported as
  **indeterminate**, neither switched nor unchanged, and the operator
  inspects the anchor before starting anything.
- **The target's connection settings must be persisted.** What
  `--target-env` supplied exists only in the tool's process. The success
  message lists those settings by name, never by value; without them the
  server opens a different target container and is refused.
- **No source row is ever written or deleted.**
- **Only a key mirror is metadata.** A row's `_id` and backend timestamps
  are the backend's own on every backend. `id` is dropped only for rows read
  from `PGKVStorage`, the one admitted backend that returns the key as both
  `id` and `_id`. No admitted backend yields `__mirrored_id`: OpenSearch
  writes it and drops it from every read. Any other field, including an `id`
  equal to its key or a row's own `__mirrored_id`, is envelope content: it is
  copied and verified, never silently dropped from both sides.
- **A malformed row in this migration's own target is deleted, not
  refused.** A row the target enumerates but that is not a well-formed
  configuration row is removed with the stale rows in step 5: the target
  holds this identity, so the row is an earlier attempt's residue, it could
  never verify, and the source stays authoritative. On a JSON target this
  covers a registered row whose content is damaged: the snapshot validation
  before the claim judges keys and owners, not row content.
- **A damaged record in this migration's own target is not converged
  automatically.** The enumeration dies at that record, so there is no
  complete listing to converge from. The refusal says the target is this
  migration's residue, and that removing the row, or discarding the target
  container, is safe.

## Legacy chunk ownership

`<workspace>/legacy_chunk_ownership` (schema 1) records a completed manifest-ownership check, or the temporary ownership list (`[{"chunk_id": "...", "doc_ids": ["...", "..."]}]`) and retirement set of an interrupted offline repair. Chunk IDs are values so additional chunks do not create OpenSearch mapping fields. A clean online scan and a completed offline repair write `{"phase":"verified"}`. A partial scan never authorizes verification. The offline repair publishes its plan before touching business data, then writes verification after retirement. Both clear paths remove the record after dropping the workspace data; configuration migration copies it with the rest of the workspace. The repair also advances the corpus version after its data changes. The operator procedure and replay rules are in [PurgeRecoveryContract.md](PurgeRecoveryContract.md#upgraded-manifests-that-share-a-chunk).

## Corpus version: the answer cache's invalidation token

`<workspace>/corpus_version` holds `{"token": "<uuid4 hex>"}`. The query-answer
cache folds the token into its key, so an answer computed against an older
corpus is unreachable rather than cleared. What that buys, the residues it
leaves and the operations that do not move it yet are in
[PurgeRecoveryContract.md](PurgeRecoveryContract.md#query-answer-cache-and-the-corpus-version);
this section states the record's own rules.

- **The token is random, not a counter.** A KV storage has no atomic
  increment, and a version only has to differ from every earlier one of the
  same workspace. Two writers racing both leave a token no earlier answer was
  cached under, so there is no read-modify-write and no lock. For the same
  reason `write_corpus_version` reads back *a* token, not *its* token: a
  concurrent writer's token moved the version just as well, and the writer
  that lost the race must not report a failure.
- **An absent row is the empty token**, the version of a workspace that has
  not changed since the record was introduced. **The row is rewritten, never
  deleted**: deleting it would return the workspace to the empty token and
  make every answer cached before the first write reachable again.
  `delete_workspace_configuration` leaves it alone and both clear callers
  write a new token instead.
- **Readers:** `kg_query` / `naive_query`, once per request and before
  retrieval (`_answer_cache_with_corpus_version`). A read that fails or a row
  that does not parse bypasses the answer cache for that request and logs a
  warning; it is never taken for the empty token. A request that does not use
  the answer cache (`conversation_history`, a context or prompt preview,
  `enable_llm_cache` off) does not read it. Migration copies the row
  verbatim.
- **Writers** all go through `advance_corpus_version`, after their data is
  committed (for a deletion that means after its final flush, not at the
  point it decides its result) and once per operation: the insert pipeline at the end of a run
  that handed at least one document to processing, whatever the documents'
  final status; a standalone `adelete_by_doc_id`; `background_delete_documents`
  once per batch (the per-document calls it issues skip theirs, marked by
  `CORPUS_VERSION_WRITE_OWNED_BY_BATCH`; a direct call that only joined the
  active batch is not counted by it and writes its own); every
  admin graph write at the exit of `_admin_write_gate`, on each of its three
  paths and before a deferred pipeline run is driven; `ainsert_custom_chunks`
  once it has started writing, after its flush, and the scan's rollback of a
  failed one (`arollback_failed_custom_chunk_patches`) once per sweep that
  attempted a rollback, since the staged chunks were retrievable until then;
  `lightrag-rebuild-vdb` once
  per rebuild it started, a failed or interrupted one included (its target is
  dropped before it is re-embedded) and never for a consistency check;
  `lightrag-rebuild-chunk-kg-refs` once per applied run that wrote a row, a
  failed one included, and never for a dry run; and
  both clear paths, whether or not every drop landed. A deletion or an
  admin write that **failed** after it could have changed data counts; the
  exits that delete nothing (not found, not allowed, the recovery-anchor
  refusal, a refused or cancelled admin write) do not.
- **The token never passes through a per-process write buffer.**
  `OpenSearchKVStorage` buffers `upsert` and answers a strict read from that
  buffer, so a buffered token would be a version one worker sees and no
  other does, and a delayed, retried or cancelled flush could publish it
  over a newer one. `write_corpus_version` therefore uses the storage's
  `upsert_unbuffered` where it exists (a direct, single-row write that
  returns only once the row is stored and leaves nothing to replay) and
  `upsert` plus `flush_configuration_storage` everywhere else. Guarding
  reads, cleaning up cancelled writes and serializing writers around the
  buffer were tried first and each opened the next gap; do not reintroduce
  a buffered path for this record.
- **Failure:** a failed write is logged at ERROR and added to the pipeline
  history when one exists, naming `DELETE /documents/query_cache` as the
  remedy. It does not change the operation's own outcome.
- **Downgrade:** a JSON snapshot that holds this row is refused
  (`shard_invalid`, an unregistered key) by a version that does not register
  the key. Remove the row from the workspace's snapshot before starting an
  older version on it. Database backends ignore a row they do not read.
  Removing the row returns the workspace to the empty token, under which
  answers cached before its first corpus change are keyed; clear the query
  cache (`DELETE /documents/query_cache`) when upgrading again.

## Embedding baselines: one per vector target

```
<workspace>/embedding/entities
<workspace>/embedding/relationships
<workspace>/embedding/chunks
```

`value` is `{model, dim, origin}`. The model is stored **unfolded**
(`declared_model_name()`), as the per-container marker stores it.

There are three records, not one per workspace, because
`lightrag-rebuild-vdb` rebuilds the three targets as three separate steps
against three containers. After an interrupted or partial rebuild they
legitimately sit in different spaces, and a single record could not describe
that.

### What the record means

> **The embedding space adopted as this target's active baseline.**

It is not "the space these vectors were written in", which the store cannot
know for a container it never probed. `origin` records how the claim was
established. It is **diagnostic only and never enters a verdict**:

| `origin` | established by |
| --- | --- |
| `probe` | the homogeneous cosine probe reproduced stored vectors under this model |
| `empty` | the source and the index were both empty |
| `rebuild` | a successful `lightrag-rebuild-vdb` of this target |

### Verdicts

Each target is compared on its own against the configured embedding
function:

| record | verdict |
| --- | --- |
| present, `model` or `dim` differs | **refuse to start**, naming the target and both spaces, and pointing at `lightrag-rebuild-vdb` |
| present, equal | proceed |
| confirmed absent | a bootstrap target, established after the storages are up |
| unreadable | startup failure (*Reads are strict*) |

When several targets mismatch, one refusal names **all** of them
(`EmbeddingBaselineMismatchError`). The dimension is compared only when both
sides declare one.

### Establishing a baseline: every target on its own evidence

Each target's probe samples from that target's own source:

| target | sample |
| --- | --- |
| `entities` | the graph's most-connected labels (`get_popular_labels`), mapped to entity vector ids |
| `relationships` | the first batch of `iter_edges`, mapped to **both** candidate relation vector ids (`make_relation_vdb_ids`: canonical, then the legacy reverse order) |
| `chunks` | the first page of `text_chunks.iter_rows()`: one bounded round trip, and the row id is the chunk vector id |

- **The source verdict comes from a read that raises when it fails.**
  "Empty" becomes a durable write, so an outage must never read as empty.
  `BaseKVStorage.is_empty()` swallows errors on the server backends, so the
  chunk source is read through the first page of `iter_rows()` instead. A KV
  backend without enumeration answers "unknown", and nothing is recorded on
  it.
- **Only a target with a baseline to establish pays for that read.** The
  strict read, the probe and the container's own `is_empty()` are all keyed
  on `baseline_targets`, the targets the precheck found absent.
- **A verdict is about one container only.** Nothing is recorded, and no
  marker adopted, on a sibling's verdict.

Per target:

| source empty | source populated |
| --- | --- |
| Record `origin=empty` only if that target's vector container is also confirmed empty. If vectors survive behind an empty source, or either read failed: leave absent, warn, and point at the rebuild. | Run that target's probe. Negative: **refuse**, and write nothing. Positive: record `origin=probe`. Could not run (embedder down, unreadable, nothing to sample): leave absent and retry on the next start. |

## Startup sequence

`LightRAG.initialize_storages()`:

```
0a-0c. the anchor lock, the anchor, the backend-type check; the JSON snapshot claim
1.  initialize the configuration storage
1b. verify the container's identity against the anchor, or bind it
    (JSON: verify the member, or rebind and register it)
2.  strict-read this workspace's three baselines
3.  PRECHECK the records that exist:
      any mismatch -> refuse; no vector storage is initialized
      absent       -> remember as a bootstrap target
4.  initialize the business storages (KV, graph, doc status, three vector)
5.  mark INITIALIZED
6.  the coverage gate and the entity adoption probe
7.  establish the baselines remembered in step 3
8.  flush the configuration storage (through flush_configuration_storage)
9.  return
```

- **Only step 3 must precede step 4.** That order puts the mismatch refusal
  ahead of the legacy-container migration that Milvus, Qdrant and PostgreSQL
  run inside `initialize()`.
- **When a record is absent, step 4 runs before anything has judged the
  data.** That migration may therefore copy rows first. This is an accepted
  residue.
- **The precheck cannot cover everything.** The adoption probe reads
  `entities_vdb`, so it can only run after step 4.

### `INITIALIZED` means the resources are up, not that the service may serve

| | meaning |
| --- | --- |
| `INITIALIZED` | the resources exist, and `finalize_storages()` must release them |
| a successful return from `initialize_storages()` | the checks passed, and the instance may serve |

`finalize_storages()` releases nothing unless the status is `INITIALIZED`,
so step 5 sits before the checks that can refuse. The configuration storage
is an ordinary member of the teardown list: initialized first, finalized
last, exactly once.

### Cleanup before `INITIALIZED` exists

Steps 1 to 4 run while the status is still `CREATED`, so any failure there
releases, in `_release_after_early_failure`, everything that was started:

- every storage the loop **started** is tracked, in order;
- on failure, each is finalized in reverse order: the one that raised (it
  may have allocated), then those that succeeded, then the configuration
  storage;
- a teardown failure is logged and never replaces the original exception;
- a storage the loop never reached is left alone.

#### Construction takes nothing

**No backend acquires a process-wide resource in its constructor.** A
storage the loop never reached is therefore holding nothing. This is
load-bearing and easy to break: a constructor has no teardown path, and a
refusal in `LightRAG.__post_init__` leaves nothing to call
`finalize_storages()` on. A backend must take pools and clients in
`initialize()`. The configuration storage is still constructed as the last
statement of `__post_init__` that can raise, and a new check in
`__post_init__` goes above it.

### Where stickiness starts

- **Steps 1 to 9, 1b included, are sticky.** Any failure there, before or
  after `INITIALIZED`, is retained (`_retain_startup_failure`) and re-raised
  by every later call. Otherwise a retry would early-return on the status as
  ready, or re-run steps against storages a rollback closed. **A new
  instance is the retry.**
- **The preamble is not sticky.** It opens nothing and moves no status, so a
  failure there is ordinary and the next call re-runs every step. The
  preamble is: binding the event loop, the default workspace,
  `pipeline_status`, the anchor steps 0a–0c, and the directory claim.
- **Cancellation is a failure too.** `BaseException` is retained, and an
  interruption that cannot itself be re-raised later is retained as a
  `RuntimeError` naming it.

## Claiming a baseline atomically

`claim_embedding_baseline` runs under a keyed lock per `(workspace, target)`:

```python
async with get_storage_keyed_lock(key, namespace="configuration_embedding_claim"):
    row = await read_config_row_strict(config, key)
    if row is None:
        await config.upsert({key: candidate})
        await flush_configuration_storage(config, ...)   # INSIDE the lock
        row = await read_config_row_strict(config, key)
    validate(row)                                       # against THIS process's config
```

The flush completes inside the lock, because `OpenSearchKVStorage.upsert`
buffers in process memory until it is flushed. The strict read-back
validates what is **actually stored** against this process's configuration,
so a record another worker got in first with is judged, not assumed.

### A flush that retained anything is a failed flush here

`flush_configuration_storage()` is the only flush configuration code uses:
for the claims, the identity, the rebuild record, the drop, the migration and
step 8. It **asks the buffer, not the return value**:

- Nothing is retained (`has_pending_index_ops(include_deletes=True)` is
  false): the write landed, and the strict read-back confirms it. This holds
  even when the flush **raised** `ReferencesIntactFlushError`, because the
  bulk landed and only the refresh after it failed. Treating that as a
  failure would report a durable write as one that did not happen.
- Something is retained: the buffer is dropped, so what the caller reports is
  what is true, and `ConfigurationStorageError` is raised. OpenSearch keeps
  per-item retryable failures (408, 429, 5xx) buffered and returns normally,
  and its strict read would confirm them from the buffer.
- A backend that cannot be asked keeps the conservative reading of its own
  raise. A backend without a buffer answers "nothing retained" and pays
  nothing.

### What the lock does and does not span

| scope | shared |
| --- | --- |
| coroutines in one process | yes |
| workers forked from one Gunicorn master | yes |
| two independent masters, containers, hosts, or SDK processes | **no** |

A read-back does not extend that boundary: two masters can each read absent,
each write, and each read back their own write. So concurrent initialization
of **one workspace** by separate process trees is **unsupported, not a
handled residue**. Instances on different workspaces claim different keys and
never contend (`ServerInstanceContract.md`). The container-wide identity is
serialized across servers on one `working_dir` by the bind lock. A first bind
from different working directories or hosts against one container is
unsupported: each reads the identity as absent and writes its own, the later
write stays, and the other deployment's anchor names a UUID the container no
longer has. It starts, and is refused with `uuid_mismatch` at its next
restart. *Recovery:* delete that deployment's anchor; the container is the
intended one and the rebind adopts its identity. *Prevention:* start one
deployment first. Closing it needs an insert-if-absent write on every
admitted backend, which the KV interface does not have.

## Reads are strict

```
confirmed absent  -> bootstrap (or, for the identity, adopt/create)
read failure      -> startup failure
present, differs  -> refusal
present, equal    -> proceed
```

- **Every decision read goes through `read_config_row_strict`.** It uses
  `get_by_id_strict()`, and checks the backend's
  `supports_strict_point_reads` ClassVar, whose default on `BaseKVStorage` is
  `False`.
- **A deliberately emptied store refuses while an anchor exists.** Its
  identity is gone, so step 1b stops the start before any baseline is read.
  Deleting the anchor is the recovery.
- **A fetched record that is not a row raises
  `ConfigurationRecordMalformedError`**, a subclass of
  `ConfigurationStorageError`, so everything that must stop still stops.
  `lightrag-clear-storage` alone may go on: it shows such a record as
  UNREADABLE and drops the workspace, because deletion is by key and never
  reads the value. `JsonKVStorage` raises `CorruptStorageRecordError` for a
  non-mapping payload, so that case is typed rather than read as an outage.
- **Strictness survives the layer below the read.** The JSON backend loads
  its file once per process tree under `namespace_init_claim`. A load that
  fails, cancellation included, hands the claim back, so the next instance
  reads the file again rather than an empty namespace.

## Rebuild: one target at a time, configuration last

Per target:

```
rebuild the target's vectors
-> flush the vector storage
-> verify: nothing retained (has_pending_index_ops(include_deletes=True))
-> record THAT target's baseline (record_embedding_baseline)
-> flush the configuration storage
-> clear the workspace out of that target's other-model containers
```

- A rebuild of `entities` updates `embedding/entities` and nothing else.
- **A returning flush is not the verification.** A retained operation left
  by the last flush, or an answer that could not be read, fails the rebuild:
  the baseline would otherwise claim an incomplete index, and neither the
  precheck nor the coverage gate would catch it. `OpenSearchVectorDBStorage`
  implements `has_pending_index_ops` for that reason.
- A failed rebuild advances nothing. A rebuild whose baseline record fails
  makes the **tool exit non-zero**; the stale record keeps refusing, and a
  re-run converges.
- **Other models' containers are cleared last, and only then.** Until the
  record moves, the previous model's container is what a failed rebuild
  falls back to. Afterwards the server refuses that model, so the container
  is a leftover. A failure of this step is reported and does not fail the
  rebuild: nothing was deleted from the configuration, and the next rebuild
  or workspace clear sweeps again.
- The tool bypasses the mismatch refusal only for the targets it rebuilds.
  Its sources (the graph and `text_chunks`) open through the strict path.

## Workspace drop: data first, configuration last

```
drop every data storage of the workspace
-> confirm every drop succeeded
-> delete the three baseline records (delete_workspace_configuration)
-> flush, and strict-read that every one is gone
```

| residue | consequence |
| --- | --- |
| data gone, configuration remains | a workspace recreated under the same name may be refused until the rows are cleaned. **Accepted** (loud, recoverable) |
| configuration gone, data remains | the recorded decision is lost while the vectors it describes survive; a new one needs fresh evidence, and a decision probing cannot re-derive (a rebuild) is gone. **Never acceptable** |

- If **any** drop fails, all three records stay. A partial drop never
  deletes the records "for the parts that dropped".
- **A vector storage's drop covers every embedding model's container**
  (`BaseVectorStorage.drop_all_models()`), and a container of another model
  that could not be cleared is a failed drop like any other. Its vectors are
  exactly what a start with no record would adopt. See *Workspace clear and
  sibling model containers* in `docs/design/VectorSpaceProvenance.md`.
- **A cancelled drop is a drop that did not happen.** The drop results are
  classified on `BaseException`, because `asyncio.gather(...,
  return_exceptions=True)` returns a `CancelledError` *object*.
- The two callers are `/documents/clear` and `lightrag-clear-storage`.
  `/documents/clear` counts its opt-in LLM-cache drop as a data drop.
  `lightrag-clear-storage` never drops the cache.
- The identity row is never deleted by either caller. The corpus version row
  is also kept: both callers rewrite it to a fresh token instead, because
  deleting it would make answers cached before the first write reachable
  again.

## Enumeration, and what the inventory really costs

`BaseKVStorage.iter_rows(page_size=...)` is the enumeration surface. All five
KV backends implement it, and four of them can serve as the configuration
storage.

- **It is paged or streaming,** never "load every row".
- **It raises when the container cannot be read,** and never ends the stream
  early. A missing index or a closed connection must not read as an empty
  listing. `OpenSearchKVStorage` refuses in the same index-missing states
  its strict point read refuses in.
- **Metadata is identified by its registered key.** Business scope comes
  from the row's real `workspace`, never by reparsing the key.
  `iter_configuration_rows` reports `workspace: null` for metadata rows.
- **A page is a best-effort snapshot, not a set.** Redis `SCAN` may repeat a
  key. The chunk sampler keeps distinct ids and spends its budget on rows
  examined.

**Startup reads at most the first page**, and only for a target whose
baseline is absent. `JsonKVStorage` snapshots its key list before the first
page, so the cost is paid once, not on every start. On Redis, proving
emptiness walks the keyspace, but so does the `is_empty()` it replaces.

## What the category does not retire

- **The working-directory claim stays.** Two servers on one `working_dir`
  and one **workspace** still overwrite each other's file-backed business
  data. On different workspaces they share only the configuration container
  (`ServerInstanceContract.md`). The claim follows the JSON configuration
  snapshot, so it is per workspace.
- **The baselines answer one question: identity** — is the configured space
  the one adopted for this target? Two mechanisms answer different questions
  and stay:
  - **coverage** (`BaseVectorStorage.is_empty()` and the source/index
    pairing): does the index cover the data it indexes?
  - **the per-container markers,** which travel with the data and catch a
    container copied in from elsewhere.

  All three are ANDed, and a baseline **never suppresses** a refusal from
  either of the others. Every refusal names the invariant that failed, the
  target, and the command that fixes it.

## Standing obligations

- **The store never holds what is needed to reach the store.** The backend
  selection and its connection settings stay in the environment.
- **Secrets need a policy before the first secret goes in.** The registry's
  `sensitive` flag exists. What it does is undecided: refuse to echo, encrypt
  at rest, or refuse storage entirely. It must be decided before any key is
  marked sensitive.
- **Every new caller of a key declares itself** in the registry's `readers`
  / `writers`.

## Accepted residues

Each is a decision with a recovery path (*Consistency without transactions*
in `AGENTS.md`).

- **A legacy-container copy is made before any judgement.** With records
  absent, the Milvus, Qdrant and PostgreSQL legacy migration inside
  `initialize()` may copy rows into a `{model}_{dim}d` container before the
  probe runs. The copy is never served if the probe refuses. *Recovery:*
  `lightrag-rebuild-vdb`.
- **An orphan configuration row remains after a failed drop cleanup.** It
  outlives its workspace. *Recovery:* a maintenance pass that deletes rows
  whose scope names a workspace with no data.
- **Without an anchor, a replaced or cleared store loses every baseline.**
  With an anchor, step 1b refuses. Without one, reads confirm absent and the
  start re-establishes baselines only where fresh evidence allows; this is
  announced by `warn_about_unrecorded_baselines()`,
  not enforced, because it is indistinguishable from a first start. Even
  then, nothing is adopted on the configured model alone.
- **The no-anchor boundary.** A deleted anchor, a replaced volume and an
  ephemeral `WORKING_DIR` all look like a first start and bind to whatever
  is selected, with a WARNING. *Recovery when unintended:* restore the
  anchor, or point the configuration back and delete the anchor the wrong
  start wrote.
- **An orphan identity row can remain after an interrupted bind.** If the
  configuration is repointed between the identity write and the anchor
  publish, the first container keeps an identity no anchor names. A later
  bind adopts it, and an anchored start against it refuses. Harmless in both
  directions.
- **The migration's ownership marker cannot tell its own residue from an
  older copy of the same identity.** It does not need to: both belong to
  this identity, and step 5 converges either. A target shared with another
  deployment is out of scope.
- **Either side may have been provisioned** by its `initialize()`: the
  source (even one the identity check then refuses as the wrong container)
  and a target that is refused or only dry-run. That means an empty table or
  index created, or an existing container's schema and container marker
  brought to this version, as any start of this version against it would.
  No row is ever written or deleted on the source, nor on the target before
  the verdict. A non-mutating probe per backend would remove this, at the
  cost of a second open path in every admitted backend. That cost is not
  worth it for a container that only a LightRAG configuration storage uses.
- **Two deployments sharing one backend AND one workspace name overwrite
  each other's baselines.** This is unsupported. *Recovery:* give them
  different workspaces, and rebuild.
- **The JSON backend publishes its whole snapshot on flush,** one file per
  workspace. This is accepted under the "file-backed storages are for
  small-scale testing" limit.
- **Every workspace's configuration is colocated in one container** (for
  JSON: one group under one identity). Configuration is server-owned, so
  combining it is the correct semantics.
- **JSON registration residues.** An empty-member anchor, and a metadata-only
  snapshot whose append did not land, are both resumed by the next start.
  *Recovery:* none needed.
- **Two database first binds at once where the bind lock fails open.** The
  identity row is an upsert and only the anchor publish is no-clobber, so a
  start that created an identity can overwrite the winner's before losing
  the anchor race. The loser is refused and names both identities; the
  winner keeps serving under an anchor the container no longer matches, and
  every later start refuses with `uuid_mismatch`. *Recovery:* stop every
  instance, back up and delete the anchor, start one server (it adopts the
  identity the container holds). A JSON first bind publishes its anchor
  before writing any snapshot, so its loser has written nothing.
- **A lost JSON member append where the bind lock fails open.** Detected by
  the next start of that workspace and by the migration's extra-snapshot
  check; *recovery:* stop every instance, back up and delete the anchor,
  start again. A member whose entry and snapshot both vanish is not
  detectable.
- **A JSON rebind lists only surviving snapshots.** A snapshot lost before the
  anchor was deleted is not recovered, and retained JSON sources adopted
  after a JSON-to-database migration may be stale. *Recovery:* restore from
  backup; the rebind never claims completeness or synchronization.

## Rejected alternatives

Each of these has been decided. Reopening one needs evidence that its
reason no longer holds.

| alternative | why not |
| --- | --- |
| a reserved workspace name for the container (`_lightrag_config` as a tenant name) | a reserved name must be defended everywhere a name can be chosen (case-insensitively for OpenSearch, and at every `*_WORKSPACE` override). A container nobody can address by workspace needs no defence |
| a deployment id as a row discriminator | an operator-set id can be copied into a clone, and a derived id moves when the container does; either way records read as absent after a redeploy |
| keying baselines by the effective (`*_WORKSPACE`) workspace | it would bake a legacy override into the record format, and bless using one to move data |
| an operator-selected JSON configuration directory (a setting or constructor argument) | a second way to defeat the fixed layout; separate directories with independent identities fail the shared anchor, and copied identities are not a supported group |
| one aggregate JSON file for every workspace on a shared `working_dir` | two servers would rewrite one file; per-workspace snapshots let the per-workspace claim protect each |
| discovering JSON members by scanning instead of recording them | a scan cannot tell a never-created snapshot from a deleted one, so a migration could silently omit an inactive workspace (*JSON configuration shards*) |
| a `--recover-anchor` command or operator completeness confirmation | deletion already destroyed the historical inventory; a command cannot prove an unknown set complete, and the rebind from consistent survivors needs none |
| moving `INITIALIZED` ahead of the storage loop, or an `INITIALIZING` status | teardown would call `finalize()` on storages that never initialized, which no backend contract offers |
| a retry on the same instance after a step 1–9 failure | not every `finalize()` can be undone (OpenSearch flushes its buffer before its client guard); a new instance is the retry |
| a type-only anchor | it catches KV drift only; same-type container changes need the UUID |
| a `pending` anchor state or a bind journal | identity-first, anchor-second ordering heals every crash by adoption |
| a fresh UUID on migration | the backend type already discriminates; a second identity would only be one more thing to verify |
| a same-type migration tool | native dump/restore keeps the UUID. The PostgreSQL, MongoDB and OpenSearch client managers are process-wide singletons reading `os.environ`, so two containers of one type cannot be open in one process |
| an exclusive anchor lock for every starter | it would refuse starters that coexist today; only the migration needs exclusion |
| a `rebind` command | deleting the anchor covers it; one is added only if misuse shows up |
| a distributed lock or create-if-absent/CAS in each backend, for concurrent initialization across hosts | a project of its own, not required by the supported deployment shape |

## Not implemented yet

- **The metadata pair `$meta/embedding.current` /
  `.previous`, and the startup inventory** naming which workspaces still
  need a rebuild, both built on `iter_rows()`. The pair must stay
  **diagnostic and never gate**: it flaps when differently configured
  servers start one after another, while a per-target baseline moves only on
  a successful rebuild.
- **Moving environment settings into the store, key by key**, each one
  declared in the registry and subject to *Standing obligations*.
- **A display-name → UUID mapping for workspaces.** It would reduce the
  drop residue to orphan rows. The name-reuse obligation remains, because
  `LightRAG(workspace=...)` is a library call too.
- **The secrets policy.**

## Acceptance scenarios

Each scenario is a regression test. Test docstrings cite these numbers, so
the numbering is stable: new scenarios are appended, and none is renumbered.

1. All three records match → normal startup.
2. `entities` mismatches → refused **before** any vector storage initializes.
3. `relationships` mismatches → refused, naming `relationships`.
4. `chunks` mismatches → refused, naming `chunks`.
5. Several targets mismatch → one refusal listing all of them.
6. Legacy workspace, first start: each probe succeeds on its own sample and
   each target records `origin=probe`; a target whose probe could not run
   stays absent while the other two are recorded.
7. Entity probe returns negative → refused, and **no** record is written.
8. Rebuilding `chunks` alone updates only `embedding/chunks`.
9. Rebuild succeeds, the configuration write fails → the tool exits non-zero
   and the next startup still refuses.
10. On OpenSearch, the claim flushes and strict-reads back before releasing
    the keyed lock; a retained retryable failure fails the claim, the rebuild
    record and the drop.
11. Two workers of one Gunicorn master claim concurrently → exactly one
    baseline.
12. A tenant called `_lightrag_config` starts normally and shares no file,
    table, collection or index with the container; with JSON it runs beside
    the empty workspace.
13. Any workspace storage fails to drop → all three records are kept.
14. Every drop succeeds → the three records are deleted, and a workspace of
    the same name can be recreated and started.
15. A configuration read fails at transport level → startup fails; it is not
    treated as absent.
16. The inventory pages through configuration rows on each of the five KV
    backends.
17. A strict read fails at step 2 → the configuration storage is fully
    finalized and no other storage was initialized.
18. The coverage gate or the entity probe refuses → `finalize_storages()`
    releases the configuration storage **and** every business storage.
19. A claim, read-back or configuration flush fails → a second
    `initialize_storages()` fails again instead of early-returning.
20. A normal shutdown finalizes the configuration storage together with the
    others, exactly once.
21. Concurrent claims are covered only for workers of one Gunicorn master;
    nothing asserts anything about two independent masters on one workspace.
22. A deployment whose baselines are recorded has every one read by the next
    start, unchanged; a mismatching model still refuses.
23. A configuration backend outside the four is refused at construction by
    name — a vector storage class, or explicitly selected `RedisKVStorage`.
    Unset configuration with Redis business KV selects JSON with a warning.
24. A start with no baseline on record announces the container it looked in;
    a start with records, or missing only some, stays quiet.
25. Two deployments sharing one container hold disjoint rows, per backend,
    with keys that differ by scope.
26. The single-server claim is taken on the workspace's JSON snapshot
    directory, not on `working_dir`, and only when the configuration storage
    is file-backed.
27. A storage in step 4 raises (first, middle, last member of the loop): the
    configuration storage, the storage that raised and every storage before
    it are released exactly once; storages never reached are untouched; the
    original exception propagates.
28. A first start with no anchor creates the identity, then the anchor, on
    each of the three database backends; on JSON it publishes the group
    anchor first, then registers the workspace. Redis business KV with unset
    configuration uses JSON and the same anchor checks.
29. A database container with configuration rows but no identity binds by
    creating it; every baseline row is read unchanged. A JSON snapshot of an
    unregistered workspace that holds rows refuses, untouched.
30. An anchor naming another backend type is refused at step 0c: nothing
    initialized, nothing written, the anchor untouched, and not sticky; an
    explicit `LIGHTRAG_CONFIG_STORAGE` naming the anchored backend passes.
31. Same type and UUID passes; a different UUID, a missing UUID, an invalid
    row or a read error each refuse and create nothing.
32. A no-anchor bind whose identity read fails at transport level creates
    neither a UUID nor an anchor; a JSON rebind that meets an unreadable or
    conflicting snapshot publishes nothing.
33. A Gunicorn master refuses a type mismatch before forking.
34. The anchor, its locks and every JSON snapshot are at their fixed paths;
    no setting or constructor argument moves them.
35. An anchor that cannot be read is never absent; a failed write, publish or
    directory fsync is loud; a start never changes an anchor's backend or
    UUID (a JSON start only appends its workspace to the members).
36. A crash or cancellation between the identity write and the anchor
    publish heals by adoption; on JSON an empty-member anchor and a
    metadata-only snapshot resume; a 1b failure is sticky and releases every
    resource and the anchor lock.
37. Concurrent binds in one process tree create exactly one identity and
    publish the anchor once; two process trees on one `working_dir` binding
    at once do too (one creates, the other waits on the bind lock and
    verifies), and two JSON workspaces registering at once both end up
    members; a registered start never waits on the bind lock; a bind lock
    held past its timeout refuses with nothing written, and on Windows every
    `msvcrt` failure is contention, never fail-open.
38. Deleting the anchor rebinds with a WARNING naming the container and the
    UUID; a JSON rebind re-enrolls every surviving consistent snapshot with
    its bytes unchanged, and refuses conflicting UUIDs or unreadable
    snapshots; each refusal carries its per-cause advice.
39. Starters share the anchor lock; an exclusive hold refuses them and any
    starter refuses the exclusive hold; on a filesystem that cannot lock,
    starters warn and proceed and the exclusive hold needs
    `--assume-exclusive`.
40. A workspace clear never deletes the identity; the rebuild and clear tools
    refuse on an identity or type mismatch before any data storage opens,
    and never create an anchor.
41. The identity's strict read, flush and read-back run on all four
    backends, and an OpenSearch write still retained in the buffer binds
    nothing.
42. A migration copies every workspace's rows and the server-scope rows,
    keeps the UUID and the source, and moves the anchor last; each refusal
    (same-type or unadmitted target, no anchor, a source that is not the
    anchored container, a malformed row, a foreign or non-empty target)
    writes nothing.
43. A pagination, write, flush or verification failure, or a failed anchor
    replace whose anchor reads back, leaves the anchor on the source; the
    re-run resumes and converges a target whose source changed between
    attempts.
44. The migration is refused while any starter holds the anchor lock, and
    without `--assume-exclusive` where locking is unavailable; conflicting
    env files and a different `WORKING_DIR` are refused.
45. The wizard calls an anchor readable only when the server's parser accepts
    it, reads the backend a repeated key leaves to the server, reports on the
    directory of the runtime target any of its flows is switching to, reads
    an empty `WORKING_DIR` as the start directory, and warns instead of
    guessing for a `WORKING_DIR` that uses `${...}`; a path it cannot search
    is unreadable, not absent; a Compose deployment's migration advice
    names its `./data/rag_storage`; operator edits to the compose file are
    kept by regeneration and not interpreted, and so are hand-written dotenv
    forms other than `KEY=value`. `lightrag-migrate-config`
    resolves an empty
    `WORKING_DIR` as the start directory, as the server does.
46. With a readable anchor, `make env-storage` writes its backend explicitly
    without asking for a configuration backend, even when KV changes or an
    explicit selection disagrees. If the runtime changes, the final runtime's
    anchor decides; an anchor in the old runtime is not carried into an
    unanchored new runtime. A database first required by the final selection
    is collected and included in the generated Compose services.
47. JSON snapshots live at `<working_dir>/<workspace>/kv_workspace_config.json`
    (the root for the empty workspace), each with the group's identity and
    its own owner; two workspaces in one process tree keep separate
    snapshots; each of the five reserved root names is refused before any
    directory exists.
48. A registered JSON member whose snapshot is missing refuses and is never
    re-created; a snapshot copied under another workspace name refuses by
    its owner.
49. The rebuild and clear tools refuse an unanchored or unregistered JSON
    workspace with the first-start advice, and never register one.
50. A JSON-to-database migration refuses a missing member and an
    unregistered snapshot (metadata-only included) before any target write,
    and never copies the owner rows; a database-to-JSON migration registers
    every workspace, converges same-UUID retained snapshots, keeps a cleared
    workspace as a metadata-only member, refuses a foreign snapshot before
    any write, and a dry run creates no snapshot.


51. `$meta` metadata has no outer workspace; `$default` business rows retain
    the empty workspace and round-trip through whole-group migration.
52. SDK, server normalization, backend overrides and maintenance tools refuse
    workspace names starting with `$`; JSON anchor member validation and the
    setup wizard refuse them too. Ordinary `meta`, `default` and
    `_lightrag_server` names remain distinct from metadata and the empty workspace.

## History

Built by [#4006](https://github.com/HKUDS/LightRAG/issues/4006) (the
facility), [#4020](https://github.com/HKUDS/LightRAG/issues/4020) (its own
category, fixed containers) and
[#4059](https://github.com/HKUDS/LightRAG/issues/4059) (identity, anchor and
migration). It builds on the embedding-space work of
[#3978](https://github.com/HKUDS/LightRAG/issues/3978). Per-workspace JSON
snapshots with a shared anchor at the `working_dir` root replaced the single
`_lightrag_config/kv_server_config.json` file and its directory setting
before either shipped in a release.

This file replaces `docs/design/ConfigurationStorage.md`, the design guide
written before implementation. Everything that guide asked for is either
implemented and stated above, or listed under *Not implemented yet*.
