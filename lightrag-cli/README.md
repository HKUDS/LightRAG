# lightrag-cli

`lightrag-cli` is the REST client (`lightrag_cli`) and the `lightrag` command for a running [LightRAG](https://github.com/HKUDS/LightRAG) server. It depends only on `aiohttp`, so it installs without the LightRAG server stack:

```bash
pip install lightrag-cli

export LIGHTRAG_URL="http://127.0.0.1:9621"
export LIGHTRAG_API_KEY="your-api-key"
lightrag status
lightrag query "How does LightRAG build the knowledge graph?" --mode mix
```

Every command prints one JSON document on stdout. `lightrag-hku` depends on this package, so a server installation already has the `lightrag` command. Both are released together with the same version number.

Full documentation: [docs/ClientCLI.md](https://github.com/HKUDS/LightRAG/blob/main/docs/ClientCLI.md). For shell-less MCP hosts (such as Claude Desktop), install the optional stdio adapter with `pip install 'lightrag-cli[mcp]'` (see [docs/MCPServer.md](https://github.com/HKUDS/LightRAG/blob/main/docs/MCPServer.md)).
