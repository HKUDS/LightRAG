# LightRAG REST Client & CLI (`lightrag`)

`lightrag` is a thin, zero-extra-dependency Python REST client (`lightrag.client`) and JSON-emitting CLI for a running `lightrag-server` instance.

## Design Notes

- **One server per workspace:** Per [ServerInstanceContract.md](design/ServerInstanceContract.md), each `lightrag-server` instance serves a single workspace. Target a specific workspace by pointing `--url` (or `LIGHTRAG_URL`) at the corresponding server instance.
- **Authentication:** Pass the server's API key via `--api-key` or `LIGHTRAG_API_KEY` (sent as `X-API-Key`). Static JWTs expire after `TOKEN_EXPIRE_HOURS` and are intentionally not used as long-lived client credentials.
- **Client-only isolation:** `lightrag.client` depends only on the Python standard library and `aiohttp` and never imports `lightrag.api` or FastAPI at runtime.
- **Composable JSON output:** Every command writes JSON to `stdout` and errors to `stderr`, making it easy to pipe into `jq`, scripts, CI jobs, or shell-capable coding agents. Destructive operations (`delete`, `clear`) are intentionally omitted.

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

You can also invoke the CLI via `python -m lightrag.client`.

## Python Client Usage

```python
import asyncio
from lightrag.client import LightRAGClient, LightRAGClientConfig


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
