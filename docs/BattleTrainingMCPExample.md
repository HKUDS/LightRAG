# Battle Training Streamable HTTP MCP Example

`examples/lightrag_battle_training_mcp_demo.py` demonstrates how to consume a remote **Streamable HTTP** [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) endpoint (`https://api.battle.training/mcp`) with fail-closed security boundaries and ingest live public arena documentation into a LightRAG knowledge graph.

## Security Model

- **Strict HTTPS endpoint validation (`validate_mcp_url`)**: allows only public `https://` DNS hostnames by default and rejects whitespace, control characters, backslashes, embedded credentials, fragments, raw IPv4/IPv6/mapped-IPv6/ambiguous numeric IPv4 literals, and local/internal hostnames (`localhost`, `*.local`, `*.internal`). Loopback `http://` endpoints require explicit `--allow-insecure-local` for local testing.
- **Hardened HTTP transport (`build_streamable_http_client`)**: constructs an explicit `httpx2.AsyncClient` (on `mcp>=2.0`) or `httpx.AsyncClient` (on `mcp<2.0`) with `verify=True`, `follow_redirects=False`, explicit connect/read/write/pool timeouts, and `trust_env=False` by default (pass `--trust-env` if your environment routes outbound HTTPS through a proxy).
- **Least-privilege tool partitioning (`classify_arena_tools`, `SafeBattleTrainingSession`)**:
  - **12 public read-only tools** enabled by default (no API key required): `get_started`, `controller_api`, `get_starter`, `get_starter_sub`, `get_rules`, `get_bot`, `get_ladder`, `list_matches`, `get_match`, `list_ladders`, `get_cup`, `get_live`.
  - **`whoami`** enabled only when `BATTLE_TRAINING_API_KEY` is configured via `Authorization: Bearer`.
  - **7 non-financial write tools** (`create_account`, `create_bot`, `set_bot_x`, `set_operator_x`, `upload_version`, `enrol_ladder`, `scrimmage`) gated behind both `--enable-write-tools` and `BATTLE_TRAINING_API_KEY`.
  - **`set_payout_wallet`** and any unrecognized remote tool names are **permanently excluded**.
  - Inline `key` schema properties are stripped from tool definitions and refused at runtime so credentials only travel via the `Authorization: Bearer` header.
- **Local JS controller preflight & SHA-256 upload gate (`validate_controller_source`, `ControllerUploadGate`)**: strips JS comments, strings, and template literals before verifying the 262,144-byte size limit, required `tick(...)` handler, absence of forbidden host/sandbox-escape APIs, and Season 3 Armor `terrainSpeed` guidance, and requires a validated SHA-256 digest before `upload_version`.

## Keyless Live Probe (No API Keys Required)

```bash
python examples/lightrag_battle_training_mcp_demo.py --probe --validate-starter armor
```

Supported theaters for `--validate-starter` and `--theater`: `armor`, `sub`, `air`, `space`.

## Ingest Live Arena Docs into LightRAG

```bash
export OPENAI_API_KEY="your-openai-key"
python examples/lightrag_battle_training_mcp_demo.py \
  --ingest \
  --theater armor \
  --mode hybrid \
  --working-dir ./battle_training_rag_storage \
  --question "What tick() API inputs and tactical rules apply to the armor theater?"
```

The ingestion pipeline fetches public read-only MCP documents (`get_started`, `get_rules`, `controller_api`, `get_starter` / `get_starter_sub`, and `list_ladders`), tags each document with its `battle.training/mcp/...` provenance path, initializes LightRAG storages (`initialize_storages`), indexes with `ainsert(..., file_paths=...)`, queries with `aquery`, and always cleans up in `finally` (`finalize_storages`).

## Offline Tests

```bash
python -m pytest tests/examples/test_battle_training_mcp_demo.py -v
```
