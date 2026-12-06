# LightRAG REST Client & CLI (`lightrag`)

`lightrag` is a thin, zero-extra-dependency Python REST client (`lightrag_cli`) and JSON-emitting CLI for a running `lightrag-server` instance.

## Design Notes

- **One server per workspace:** Per [ServerInstanceContract.md](design/ServerInstanceContract.md), each `lightrag-server` instance serves a single workspace. Target a specific workspace by pointing `--url` (or `LIGHTRAG_URL`) at the corresponding server instance.
- **Authentication:** Pass the server's API key via `--api-key` or `LIGHTRAG_API_KEY` (sent as `X-API-Key`). Static JWTs expire after `TOKEN_EXPIRE_HOURS` and are intentionally not used as long-lived client credentials. Note that `lightrag-server` accepts `X-API-Key` only when `LIGHTRAG_API_KEY` is configured on the server; an instance protected solely by `AUTH_ACCOUNTS` cannot be used from the CLI until `LIGHTRAG_API_KEY` is also set (a client-side login flow is not planned).
- **Client-only isolation:** `lightrag_cli` depends only on the Python standard library and `aiohttp` and never imports the `lightrag` package or FastAPI. It is currently shipped inside `lightrag-hku`; it is planned to be published on its own as `lightrag-cli`, so the CLI can be installed without the server stack (see RFC [#4947](https://github.com/HKUDS/LightRAG/issues/4947)).
- **Composable JSON output and exit codes:** Every command writes one JSON document to `stdout` and errors to `stderr`, making it easy to pipe into `jq`, scripts, CI jobs, or shell-capable coding agents. Destructive operations (`delete`, `clear`) are intentionally omitted.
  - `0` — Success.
  - `1` — Upstream API or connection error, or partial failure during multi-file `documents upload` (for multi-file uploads, every file's outcome—including `track_id`s of succeeded uploads and `error` messages of failed ones—is printed to `stdout` so callers know which files to retry).
  - `2` — Local configuration or input validation error rejected before any request is sent (for multi-file uploads, all paths are validated locally before the first upload begins).

## CLI Usage

```bash
export LIGHTRAG_URL="http://127.0.0.1:9621"
export LIGHTRAG_API_KEY="your-api-key"

# Server health, document counts, and pipeline state
lightrag status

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
```

`documents insert-text` requires `--file-source`: the server rejects text without a source label, which becomes the document's file path. Text piped through `-` is read as UTF-8 regardless of the locale.

You can also invoke the CLI via `python -m lightrag_cli`. `lightrag --version` prints the client version (`lightrag-cli X.Y.Z`); it is released in lockstep with `lightrag-hku`, so it matches the server's `core_version` (shown by `lightrag status`) when both come from the same release. Every request carries `User-Agent: lightrag-cli/X.Y.Z`.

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

| CLI Flag | Environment Variable | Default | Description |
|---|---|---|---|
| `--url` | `LIGHTRAG_URL` | `http://127.0.0.1:9621` | Base URL of `lightrag-server` (supports `API_PREFIX`) |
| `--api-key` | `LIGHTRAG_API_KEY` | unset | Sent as `X-API-Key` |
| `--timeout` | `LIGHTRAG_TIMEOUT` | `120` | Upstream HTTP timeout in seconds |
| `--compact` | — | `false` | Emit single-line compact JSON on `stdout` |
