# LightRAG REST Client & CLI (`lightrag`)

`lightrag` is a thin, zero-extra-dependency Python REST client (`lightrag_cli`) and JSON-emitting CLI for a running `lightrag-server` instance.

## Design Notes

- **One server per workspace:** Per [ServerInstanceContract.md](design/ServerInstanceContract.md), each `lightrag-server` instance serves a single workspace. Target a specific workspace by pointing `--url` (or `LIGHTRAG_URL`) at the corresponding server instance.
- **Authentication:** Pass the server's API key via `--api-key` or `LIGHTRAG_API_KEY` (sent as `X-API-Key`). Static JWTs expire after `TOKEN_EXPIRE_HOURS` and are intentionally not used as long-lived client credentials. Note that `lightrag-server` accepts `X-API-Key` only when `LIGHTRAG_API_KEY` is configured on the server; an instance protected solely by `AUTH_ACCOUNTS` cannot be used from the CLI until `LIGHTRAG_API_KEY` is also set (a client-side login flow is not planned).
- **Client-only isolation:** `lightrag_cli` depends only on the Python standard library and `aiohttp` and never imports the `lightrag` package or FastAPI. It is published on its own as `lightrag-cli` (source: `lightrag-cli/` in this repository), so the CLI installs without the server stack. `lightrag-hku` depends on the `lightrag-cli` release with its own version number, so a server installation also has the `lightrag` command (see RFC [#4947](https://github.com/HKUDS/LightRAG/issues/4947)).
- **MCP hosts without a shell** (such as Claude Desktop) use the optional stdio adapter `lightrag-mcp` from the `lightrag-cli[mcp]` extra, a thin layer over this client: see [MCPServer.md](MCPServer.md).
- **Composable JSON output and exit codes:** Every command writes one JSON document to `stdout` and errors to `stderr`, making it easy to pipe into `jq`, scripts, CI jobs, or shell-capable coding agents. The destructive commands `documents delete` and `documents clear` require `--yes` (see [Deleting documents](#deleting-documents)).
  - `0` — Success.
  - `1` — Upstream API or connection error, or partial failure during multi-file `documents upload` (for multi-file uploads, every file's outcome—including `track_id`s of succeeded uploads and `error` messages of failed ones—is printed to `stdout` so callers know which files to retry).
  - `1` is also returned when the server answers HTTP 200 but refuses or only partly performs a deletion (`documents delete` / `documents clear`, see below), and when a `--wait` ends on a failure: `documents status --wait` when any tracked document failed, `pipeline --wait` when the pipeline reports a recovery fence (`recovery.required`).
  - `2` — Local configuration or input validation error rejected before any request is sent (for multi-file uploads, each path must be a regular file that can be opened for reading before the first upload begins).
  - `3` — A `--wait` gave up at `--wait-timeout`. The last state is still printed on `stdout`, so a caller can tell how far it got.

## Installation

```bash
# The CLI alone: aiohttp is its only dependency
pip install lightrag-cli

# Already there with the server: lightrag-hku depends on lightrag-cli
pip install "lightrag-hku[api]"
```

In a checkout, `uv sync` installs `lightrag-cli/` as a workspace member, editable. With pip, name it next to the server: `pip install -e ./lightrag-cli -e ".[api]"`. Otherwise pip looks for the pinned `lightrag-cli` release on PyPI.

## CLI Usage

```bash
export LIGHTRAG_URL="http://127.0.0.1:9621"
export LIGHTRAG_API_KEY="your-api-key"

# Server versions, models, storages, document counts, and pipeline state
lightrag status

# Pipeline progress, with the last 20 history messages
lightrag pipeline --history 20

# Synthesized answer with references
lightrag query "How does LightRAG build the knowledge graph?" --mode mix --top-k 20

# Raw entities, relationships, chunks, and references (/query/data)
lightrag retrieve "graph indexing" --mode hybrid --chunk-top-k 8

# Knowledge graph exploration
lightrag graph search "LightRAG" --limit 10
lightrag graph subgraph "LightRAG" --max-depth 2 --max-nodes 50

# Document listing, tracking, text insertion, and local file uploads
lightrag documents list --page 1 --page-size 20 --status processed --status failed
lightrag documents insert-text "Architecture notes..." --file-source notes.md
cat notes.md | lightrag documents insert-text - --file-source notes.md
lightrag documents upload ./docs/paper.pdf
lightrag documents status "<track_id>"

# Plan a folder mirror, then upload only the files the workspace lacks
lightrag documents sync ./docs --dry-run
lightrag documents sync ./docs --wait

# Block until an upload is processed (exit 1 if a document failed, 3 on timeout)
track=$(lightrag documents upload ./docs/paper.pdf | jq -r '.track_id')
lightrag documents status "$track" --wait --interval 5 --wait-timeout 1800

# Block until the pipeline is idle
lightrag pipeline --wait

# Failed documents with their error messages, and the accepted file types
lightrag documents failed --page-size 50
lightrag documents types
```

`lightrag query` accepts `--response-type` and `--user-prompt` to guide the
generated answer (`response_type` and `user_prompt` on `LightRAGClient.query()`).
To inspect raw retrieval results, use `lightrag retrieve`. It accepts
`--max-entity-tokens` and `--max-relation-tokens` to limit the entity and relation
parts of the retrieved context (`max_entity_tokens` and `max_relation_tokens` on
`LightRAGClient.retrieve()`).

Both commands accept repeatable `--hl-keyword` and `--ll-keyword` options
(`hl_keywords` and `ll_keywords` on the Python methods). Each supplied
keyword, response type, and user prompt must contain a non-whitespace
character. The client sends these values verbatim, including surrounding
whitespace, so a `query` call can reuse the answer cached for an identical
REST request.

### Compact views and `--full`

`status`, `pipeline`, `documents status` and `documents failed` print a compact view by default and the server's raw response with `--full`:

- `status` — `server` (status, `core_version`, `api_version`, `client_version`, `auth_mode`, `authenticated`, `workspace`), `models` (`binding/model` for the LLM, the embedding and, when enabled, the reranker), `storage`, `documents` (counts per status) and `pipeline`. `/health` returns the server's configuration only to authenticated callers; without it `authenticated` is `false` and `models`, `storage` and `workspace` are `null`.
- `pipeline` — `busy`, the job name and start, `progress` (`cur_batch`, `batchs`, `docs`), `latest_message`, the fields that refuse or delay an enqueue (`scanning`, `scanning_exclusive`, `destructive_busy`, `pending_enqueues`, `cancellation_requested`) and `recovery`. The history (up to 1000 messages on the server) is left out unless `--history N` asks for its last N messages.
- `documents status` — the per-status `status_summary`, `finished`, and the failed documents with `error_msg`; document content is left out.
- `documents failed` — the total number of failed documents and one page of them (`--page`, `--page-size`, 10 to 200) with `error_msg`.

`--compact` is independent: it only prints the JSON on one line.

### Waiting with `--wait`

`documents status --wait` and `pipeline --wait` poll every `--interval` seconds (default 5) and print a progress line per poll on `stderr`; `stdout` gets only the final state. `--wait-timeout` bounds the whole wait, a request still in flight at the deadline included (default: no limit); the global `--timeout` is the per-request HTTP timeout. When the wait times out, `stdout` gets the last state observed, or `null` if no poll answered in time. `--interval` and `--wait-timeout` require `--wait` and accept only finite positive seconds. Invalid use exits with code 2.

- `documents status --wait` returns when the track has documents and none is `pending`, `parsing`, `analyzing` or `processing`. A track with no documents yet counts as unfinished, because an upload is enqueued in the background after the request returns.
- `pipeline --wait` returns when it sees the pipeline idle (not `busy`, not `scanning`, not `destructive_busy`, no `pending_enqueues`) on two consecutive polls, so the short idle gap between an enqueue and the start of processing does not end it. The confirming poll comes 2 seconds after the first idle one (or after `--interval`, if shorter), so an idle pipeline answers in about 2 seconds. It returns at once with exit 1 when the server reports a recovery fence, which needs an operator.

`documents insert-text` requires `--file-source`: the server rejects text without a source label, which becomes the document's file path. Text piped through `-` is read as UTF-8 regardless of the locale.

You can also invoke the CLI via `python -m lightrag_cli`. `lightrag --version` prints the client version (`lightrag-cli X.Y.Z`); it is released in lockstep with `lightrag-hku`, so it matches the server's `core_version` (shown by `lightrag status`) when both come from the same release. Every request carries `User-Agent: lightrag-cli/X.Y.Z`.

### Syncing a local folder

`lightrag documents sync <dir> [--dry-run] [--wait [--interval SECONDS] [--wait-timeout SECONDS]]` mirrors a local folder into the server's workspace add-only; it never updates or deletes documents.

1. Walk `<dir>` recursively, skipping hidden entries. Files whose suffix is not in the server's `supported_extensions` (from `documents types`) are listed as `unsupported`. Suffixes are compared case-insensitively, matching the server's upload gate.
2. Read every document name in the workspace by paging `/documents/paginated`.
3. Plan by basename:
   - `new` — no server document has that basename. These are uploaded.
   - `present` — the server already holds that basename. Skipped, with no upload request sent.
   - `conflicts` — two or more local files share a basename in different subfolders **and** the server does not already hold that basename (`{"name": ..., "files": [...]}`). None of them is uploaded and all are reported. When the server already holds the name, the files are simply `present` instead.
   - `server_only` — names the server holds that the folder does not. Reported only, never deleted.
4. `--dry-run` prints the plan and sends no writes.
5. Otherwise upload the `new` files with the same per-item reporting as `documents upload` (`response` or `error` for each file, exit `1` if any failed). The server remains the authority for conflicts it detects, such as a parser-hinted name `a.[mineru].pdf` when `a.pdf` already exists.
6. `--wait` polls each successful upload's track until it is finished (using `--interval` and `--wait-timeout` as on `documents status --wait`) and sets the compact `track` view on that result entry. Exit `1` if any upload or document failed, `3` on timeout.

The local directory is validated (exists and is a directory) before any request is sent, so exit `2` still means nothing was sent. The output is one JSON document with `directory`, `dry_run`, `plan` (`new`, `present`, `conflicts`, `unsupported`, `server_only`) and `results`. `results` is empty with `--dry-run`. A failed upload entry has `error` instead of `response` and no `track`. With `--wait`, every successful upload entry has a `track`: the compact view when polled, or `null` when a timeout stopped polling before it was observed.

Updating a changed file and deleting `server_only` documents are out of scope: the plan lists both so a user can act on them with `documents delete … --yes`. The MCP adapter is unchanged.

### Deleting documents

```bash
# Delete documents by ID (from `documents list`); the deletion runs in the background
lightrag documents delete doc-1a2b doc-3c4d --yes
lightrag pipeline --wait && lightrag pipeline --history 20

# Delete every document of the server's workspace
lightrag documents clear --yes
```

- **`--yes` is required.** Without it the command exits `2` and sends nothing; there is no interactive prompt.
- `documents delete <doc_id>... [--delete-file] [--delete-llm-cache]` calls `DELETE /documents/delete_document`. `--delete-file` also removes the source file from the server's input directory; `--delete-llm-cache` also removes the documents' cached LLM extraction results (other documents that shared a cached result are re-extracted later).
- `documents clear [--delete-parsed-files] [--clear-llm-cache]` calls `DELETE /documents`: it removes every document, the knowledge graph and the files in the server's input directory. Parsed artifacts (`__parsed__`) are kept unless `--delete-parsed-files` is given, so re-adding the same files does not parse them again. The LLM response cache is kept unless `--clear-llm-cache` is given, and even then only when every storage was dropped (`success`).
- **A refusal exits `1`.** Both endpoints answer HTTP 200 with a `status`. Only `deletion_started` (delete) and `success` (clear) exit `0`; `busy`, `not_allowed`, `partial_success` and `fail` exit `1`. The whole response is printed either way, and its `message` says what happened.
- **A deletion is asynchronous.** `deletion_started` means a background job started, not that it finished. It holds the pipeline from the moment it is accepted, so `lightrag pipeline --wait` returns once it is over; its outcome per document is in the pipeline history (`lightrag pipeline --history N`), and a deleted document no longer appears in `documents list`. It can still fail, retryably, while it rebuilds the entities and relations other documents also support.
- **A clear is synchronous and has no time limit.** It can take long on a large workspace, so neither the default timeout nor `LIGHTRAG_TIMEOUT` applies to it; only an explicit `--timeout` does. If that limit expires, or a write is cut off by any timeout, the error says that the outcome is unknown: the server keeps going after the client gives up, so check with `lightrag status`.

## Python Client Usage

```python
import asyncio
from lightrag_cli import LightRAGClient, LightRAGClientConfig


async def main() -> None:
    config = LightRAGClientConfig(
        base_url="http://127.0.0.1:9621",
        api_key="your-api-key",
    )
    async with LightRAGClient(config) as client:
        data = await client.retrieve("graph indexing", mode="mix", top_k=15)
        print(data["status"])


asyncio.run(main())
```

## Configuration

CLI flags override environment variables.

The base URL can include a path prefix. Omit query and fragment delimiters
(`?` and `#`), even when the component is empty.

| CLI Flag | Environment Variable | Default | Description |
|---|---|---|---|
| `--url` | `LIGHTRAG_URL` | `http://127.0.0.1:9621` | Base URL of `lightrag-server` (supports `API_PREFIX`) |
| `--api-key` | `LIGHTRAG_API_KEY` | unset | Sent as `X-API-Key` |
| `--timeout` | `LIGHTRAG_TIMEOUT` | `120` | Upstream HTTP timeout in seconds |
| `--compact` | — | `false` | Emit single-line compact JSON on `stdout` |
