# LightRAG MCP Server (`lightrag-mcp`)

`lightrag-mcp` is an optional local `stdio` [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) adapter built on the official `mcp` Python SDK over `lightrag_cli`. It serves MCP hosts that do not have a shell (such as Claude Desktop). For shell-capable agents, scripts, and CI, use the [`lightrag` CLI](ClientCLI.md) instead.

## Installation

Install `lightrag-cli` with the optional `mcp` extra. It adds the official `mcp` SDK and that SDK's own dependencies (`pydantic`, `starlette`, `uvicorn`, `jsonschema` and others) to `aiohttp`, and still installs without the `lightrag-hku` server stack:

```bash
pip install 'lightrag-cli[mcp]'
```

## Quick Start (Claude Desktop)

1. Start `lightrag-server` (one server instance per workspace; configure `LIGHTRAG_API_KEY` if authentication is enabled).
2. Register `lightrag-mcp` in your MCP host configuration:

```json
{
  "mcpServers": {
    "lightrag": {
      "command": "lightrag-mcp",
      "args": ["--url", "http://127.0.0.1:9621"],
      "env": {
        "LIGHTRAG_API_KEY": "your-api-key"
      }
    }
  }
}
```

Write tools (`lightrag_documents_insert_text`, `lightrag_documents_upload`) are **disabled by default**. Pass `--allow-write` (or set `LIGHTRAG_MCP_ALLOW_WRITE=true`) to enable them. Destructive operations (`delete`, `clear`) are intentionally never exposed over MCP.

> **Before enabling writes:** `lightrag_documents_upload` takes a path on the machine that runs `lightrag-mcp` and sends that file to the server. With `--allow-write`, the model can therefore upload any file the adapter's user account can read, and the file's content then becomes retrievable through queries. Enable writes only for a host and a server you trust with those files. A relative path is resolved against the adapter's working directory, which the MCP host chooses, so pass absolute paths.

## Tools

All tools delegate directly to `lightrag_cli.LightRAGClient` and mirror the CLI command surface:

| Tool | Write? | Purpose |
|---|---|---|
| `lightrag_status` | No | Server health, document status counts, and pipeline summary (`full=true` for raw output) |
| `lightrag_pipeline` | No | Indexing pipeline state. Set `history` to a positive integer for the last N messages. Omit it or pass `0` to leave history out of the compact view. Use `full=true` for the raw response. |
| `lightrag_query` | No | Synthesized answer with references (`mix`, `local`, `global`, `hybrid`, `naive`, `bypass`) |
| `lightrag_retrieve` | No | Raw entities, relationships, chunks, and references via `/query/data` |
| `lightrag_graph_search` | No | Fuzzy-search canonical entity labels |
| `lightrag_graph_subgraph` | No | Fetch a connected subgraph around an entity label |
| `lightrag_documents_list` | No | Paginated document listing with status filters and sorting |
| `lightrag_documents_status` | No | Track ingestion status by `track_id` |
| `lightrag_documents_failed` | No | List failed documents and their error messages |
| `lightrag_documents_types` | No | List file extensions accepted by the server |
| `lightrag_documents_insert_text` | Yes (`--allow-write`) | Enqueue text with a required `file_source` for indexing |
| `lightrag_documents_upload` | Yes (`--allow-write`) | Upload a local file via `POST /documents/upload` |

### Search selected documents

Use `lightrag_documents_list` to find processed document IDs. Both
`lightrag_query` and `lightrag_retrieve` accept the same filter, for example
`{"query": "What changed?", "mode": "naive", "doc_ids": ["doc-a", "doc-b"]}`.
Omit `doc_ids` to search all documents. An empty list or a filter in another
mode is an error. Use a [matching server version](ClientCLI.md#search-selected-documents)
that supports `doc_ids`. Older servers may ignore the filter. It narrows
retrieval and does not enforce access control.

## Configuration

`lightrag-mcp` uses the same connection settings as the `lightrag` CLI. CLI flags override environment variables.

| CLI Flag | Environment Variable | Default | Description |
|---|---|---|---|
| `--url` | `LIGHTRAG_URL` | `http://127.0.0.1:9621` | Base URL of `lightrag-server` (supports `API_PREFIX`) |
| `--api-key` | `LIGHTRAG_API_KEY` | unset | Sent as `X-API-Key` |
| `--timeout` | `LIGHTRAG_TIMEOUT` | `120` | Upstream HTTP timeout in seconds |
| `--allow-write` / `--no-allow-write` | `LIGHTRAG_MCP_ALLOW_WRITE` | `false` | Opt in to write tools (`insert_text`, `upload`) |
| `--version` | — | — | Print `lightrag-mcp` version and exit |
