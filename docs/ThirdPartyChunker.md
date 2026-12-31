# Third-party chunkers

An installed package can publish a legacy six-argument chunker without modifying LightRAG. The Server discovers registrations at startup and injects one selected callback. This implements [#3868](https://github.com/HKUDS/LightRAG/issues/3868); it also supports an explicit context-aware callback contract. It does not add `C(name=...)`, identity enforcement, multiple active chunkers, or a transform hook for F/R/V/P.

## Publish an import-cheap registration

In your package's `pyproject.toml`:

```toml
[project.entry-points."lightrag.chunkers"]
acme = "acme_chunker.plugin:register"
```

Keep both the package `__init__.py` and registration module free of implementation imports:

```python
# acme_chunker/plugin.py
from lightrag.chunker.registry import ChunkerSpec, register_chunker

def register():
    register_chunker(ChunkerSpec(
        name="acme",
        impl="acme_chunker.implementation:chunk",
        version="1",
        description="Organization-specific document splitting",
        executor_safe=False,
        accepts_context=False,
    ))
```

The zero-argument function may register multiple specs. LightRAG stores their metadata without importing implementations; only the selected `impl` is resolved. Plugin registration is trusted installed Python code, not a sandbox: authors must not eagerly import implementations, perform network work, or initialize process/thread resources there.

Names must match `[a-z0-9][a-z0-9_-]{0,63}`. Reserved names are `fixed_token`, `recursive_character`, `semantic_vector`, `paragraph_semantic`, and `f/r/v/p/c`. `version` is an opaque string for diagnostics, not compatibility enforcement. A one-line description is required. Optional spec fields can be extended without changing the entry-point contract.

Discovery is once per process; Gunicorn preload resolves before forking, and workers inherit the same registration/selection snapshot. Keep implementation imports preload-safe too: allocate loop-bound/network resources inside the invocation, not at import. Restart the deployment after installing/updating packages or changing selection. Registration order is deterministic by distribution and entry-point origin. A duplicate logs both origins at ERROR; a selected duplicate fails startup, while an unselected duplicate retains the last registration. A failing provider is skipped with its origin logged, and its partial registrations are discarded; selection of a name it failed to provide then fails as unknown.

## Implement the existing callback contract

```python
def chunk(tokenizer, content, split_by_character, split_by_character_only,
          chunk_overlap_token_size, chunk_token_size):
    # Return your algorithm's ordered list of dictionaries, each containing
    # tokens (int), content (str), and chunk_order_index (int).
    ...
```

Both synchronous and async callbacks are supported, and receive exactly these six positional arguments (no private `_emit_source_span` keyword). Default invocation is on the event loop, including synchronous factories returning awaitables. Exceptions fail the document rather than selecting a different algorithm. Existing downstream chunk validation and embedding-size handling still apply; custom text is not eligible for source-span sidecar backfill.

An optional string `chunk_id` is local to the document, even if it already starts with the document ID. Use the document's `chunks_list` for the actual storage keys. For example, `report` / `2025-Q1` and `report-2025` / `Q1` now get distinct keys. Existing records keep their keys until reprocessing. See [shared keys after an upgrade](design/PurgeRecoveryContract.md#upgraded-manifests-that-share-a-chunk) for recovery.

For CPU-bound, synchronous, thread-safe code, set `executor_safe=True` to use LightRAG's existing bounded chunking executor. Such code must not need the running event loop or return awaitables. An async function/async callable object with that flag is rejected at startup. Leave it false for loop-dependent implementations, or offload explicitly inside an async callback. The declaration is an author promise, not a sandbox or a proof of thread safety.

That executor is a **single-worker** pool shared with the built-in strategies, so the flag buys the event loop back, not parallelism: a slow plugin queues ahead of every other document's chunking instead of blocking the loop. Prefer it anyway for CPU-bound code, but do not read it as extra parallel capacity.

## Receive document context

Legacy callbacks receive exactly six positional arguments. A callback that needs
document metadata must opt in explicitly; LightRAG never retries a callback
after a `TypeError` to guess its signature.

For a constructor-supplied callback, use the marker decorator:

```python
from lightrag.chunker import ChunkingContext, accepts_chunking_context

@accepts_chunking_context
def chunk(tokenizer, content, split_by_character, split_by_character_only,
          chunk_overlap_token_size, chunk_token_size, *, context: ChunkingContext):
    # context.doc_id, context.file_path, context.sidecar_location,
    # context.parse_format, context.parse_engine and context.process_options
    # describe the document being chunked.
    ...
```

To opt in a method of one chunker instance, mark the bound method and pass
the returned callable as `chunking_func`:
`chunking_func=accepts_chunking_context(my_chunker.chunk)`. A bound method
cannot carry the marker, so the decorator returns a wrapper for that binding
only; other instances of the class stay on the six-argument call.

`sidecar_location` is the durable URI for the parser sidecar directory, or
`None` when the document has none: an absent, empty or `unknown_source`
location arrives as `None`, and any other value, a non-local scheme such as
`s3://` included, is passed through verbatim. Resolve it with
`resolve_sidecar_location` rather than casting the URI to `pathlib.Path`:

```python
from lightrag.chunker import resolve_sidecar_location

sidecar_dir = resolve_sidecar_location(context.sidecar_location)
```

It returns `None` when there is no known sidecar, and for a local `file://` URI
the same `Path` the pipeline itself reads, without checking that the directory
still exists. The returned path is always absolute on the platform running
LightRAG. On Windows both drive forms resolve to the drive path: the standard
`file:///C:/...` that LightRAG writes today, and the percent-encoded form older
Windows rows still carry (`file://C%3A%5C...`). Any other scheme, a bare path,
or a `file://` URI naming a remote host raises `ValueError` instead of being
reinterpreted as a local path, and so does a local URI whose path is empty or
relative, or, on Windows, relative to a drive (`C:tmp`) or a network (UNC)
path such as `file:////server/share/` — each would otherwise resolve to some
other directory. A location written on another platform raises too: a drive
path read on Linux would be relative there, and a POSIX path read on Windows
would take its drive from the current directory. On POSIX a backslash or a
colon in a directory name is an ordinary character and resolves unchanged.
A chunker must cope with `None` — raw inserts have no sidecar — and decides
for itself whether a location it cannot resolve is fatal.

Two more fields need care. `parse_engine` is the persisted value verbatim, or
`None`; an engine configured with parameters carries them, for example
`mineru(language=en)`, so treat it as opaque rather than comparing it with `==`
against a bare engine name. `file_path` is the logical display/citation name,
and is the literal `unknown_source` when LightRAG has no usable name.

For an entry-point plugin, set `accepts_context=True` on `ChunkerSpec` and
accept the same keyword-only `context` argument. The six legacy arguments and
the context are passed exactly once; the context is immutable for the duration
of the call. Built-in F/R/V/P chunkers and the `C` fallback to fixed-token
never receive a context, because no custom code runs there.

## Select in the Server

Install the package into the same environment as LightRAG, then set:

```dotenv
CUSTOM_CHUNKER=acme
```

Or use `lightrag-server --custom-chunker acme` / `lightrag-gunicorn --custom-chunker acme` (CLI wins over `.env`). The value is a bare registered name. Python import paths, file paths and code are not configuration values; HTTP payloads cannot select an implementation either.

Startup fails for an unknown/ambiguous selection, import or attribute errors, a non-callable implementation, or an introspectable callable that cannot accept six positional arguments. Native callables without an inspectable signature remain allowed; their output/runtime contract still applies.

The selected callback is injected as `LightRAG(chunking_func=...)`, so it serves **both explicit C and no-selector inserts** instance-wide. The consequence operators miss: a no-selector insert that used to run the built-in fixed-token chunker now runs the plugin, so it records `chunk_method=legacy_chunking_func` and — like any constructor-supplied callback — is no longer eligible for source-span sidecar backfill. Selecting a chunker changes default ingestion, not just `C`. F/R/V/P continue to select built-ins and retain the existing bypass diagnostic. Use `chunking.strategy="custom"` in text APIs or `C` in filename/routing hints for explicit selection. Unset means no constructor override: caller-present C remains 422, and persisted/background C still warns and uses exact fixed-token fallback. Merely installing a plugin does not select it.

## SDK embedding

```python
from lightrag import LightRAG
from lightrag.chunker.plugins import load_and_resolve_chunker

callback = load_and_resolve_chunker("acme")
rag = LightRAG(chunking_func=callback)  # Add your normal storage/LLM config.
# await rag.initialize_storages() before inserting; finalize when finished.
```

SDK users may also call `register_chunker(spec, origin="my-application")` directly. An unset resolution returns `None`: omit the constructor argument in that case, rather than passing `chunking_func=None`.

For discovery without selection, call `load_third_party_chunkers()`, then use `selectable_chunker_names()` (what `CUSTOM_CHUNKER` may be set to) or `resolve_chunker(name)` from the registry. `registered_chunker_names()` returns everything a provider registered, duplicated names included, and is what the startup summary lists; a duplicated name is registered but unselectable. This discovery-only API logs failures without claiming that a selection has been validated.

## Diagnostics and reprocessing

One startup INFO line lists registered names, versions, descriptions, origins and the selection, explicitly noting the no-selector impact. Discovery failures are ERRORs and do not break an unrelated valid selection. Each Server failure line includes the outcome after selection validation: the named selected chunker remains available for C/no-selector inserts, startup aborted because selection failed, or the unset configuration preserves existing C admission/fallback behavior. A successful startup validation does not guarantee a plugin's later runtime/output correctness.

`doc_status.metadata.custom_chunker` stores the most recent attempted identity as `{"name": "acme", "version": "1", "authoritative": false}` separately from `chunk_opts`. The existing `chunk_method` strings are unchanged. An attempt without a registered callback records null name/version when replacing a previous observation. Only attempts that actually consult the callback (`C` and no-selector) write the field: an explicit `F`/`R`/`V`/`P` attempt never reaches `chunking_func`, so it leaves the previous observation in place rather than blanking it — read the field together with `chunk_method`, which says what ran.

This observation survives reset only for comparison. A persisted document whose recorded name/version differs from the current configuration emits one drift WARNING per processing attempt, then runs with the **current** callback (or normal warned fallback if it was removed). This covers **both** `C` and no-selector documents — every attempt that consults the callback. No-selector is in fact where it matters most: there `chunk_method` stays `legacy_chunking_func` whether the built-in or a plugin ran, and no fallback warning exists, so the drift line is the only signal that a document's chunking changed between attempts. The fallback warning is separate and keeps its existing per-document/per-attempt cadence. No identity/version string gates processing or chooses a callback. Unchanged identity strings cannot establish unchanged implementation; manage package versions and deployment reproducibility separately. Changing configuration does not automatically reprocess already-processed documents.
