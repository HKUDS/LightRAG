"""Local stdio Model Context Protocol (MCP) adapter over ``lightrag_cli``.

Built on the official ``mcp`` Python SDK (optional extra ``lightrag-cli[mcp]``).
Every tool delegates directly to ``lightrag_cli.LightRAGClient`` and
``lightrag_cli.views`` with no duplicate REST or validation logic. Write tools
are disabled by default (opt in with ``--allow-write``) and destructive tools
are never exposed.
"""

# No ``from __future__ import annotations``: the SDK reads a parameter's
# ``Annotated`` description with ``inspect.signature(eval_str=True)``, which
# cannot resolve ``Field`` (imported lazily in ``create_mcp_server``) from a
# string annotation.

import argparse
from contextlib import asynccontextmanager
import os
import sys
from typing import Annotated, Any, Awaitable, Literal, Mapping, Sequence

from lightrag_cli._version import __version__
from lightrag_cli.cli import resolve_client_config
from lightrag_cli.client import (
    DEFAULT_SERVER_URL,
    DEFAULT_TIMEOUT_SECONDS,
    LightRAGAPIError,
    LightRAGClient,
    LightRAGClientConfig,
    LightRAGConfigError,
    LightRAGConnectionError,
    LightRAGValidationError,
)
from lightrag_cli.views import failed_view, pipeline_view, status_view, track_view

_TRUTHY = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSY = frozenset({"0", "false", "f", "no", "n", "off", ""})

QueryMode = Literal["local", "global", "hybrid", "naive", "mix", "bypass"]
RetrieveMode = Literal["local", "global", "hybrid", "naive", "mix"]
DocStatusValue = Literal[
    "pending",
    "parsing",
    "analyzing",
    "processing",
    "processed",
    "failed",
    "deleting",
]
SortField = Literal["created_at", "updated_at", "id", "file_path"]
SortDirection = Literal["asc", "desc"]

SERVER_INSTRUCTIONS = (
    "LightRAG exposes a graph-augmented knowledge base over a running "
    "lightrag-server instance (one server per workspace). "
    "Use 'lightrag_retrieve' (/query/data) to fetch raw entities, "
    "relationships, chunks, and source references when you want to synthesize "
    "the answer yourself; use 'lightrag_query' for a server-synthesized "
    "answer. Default to mode='mix' for general questions, 'local' for "
    "specific entities, and 'global' for high-level themes."
)

# Descriptions for the parameters a model misreads from their names alone: in
# an agent evaluation it asked for page_size=3 (the server accepts 10-200), set
# top_k when it meant chunks, and put "bullet points" into user_prompt instead
# of response_type. Each restates the server's own request-field docs.
_TOP_K = (
    "Knowledge-graph items to retrieve: entities in 'local' mode, "
    "relationships in 'global' mode (1-1000)."
)
_CHUNK_TOP_K = (
    "Text chunks to retrieve from vector search and keep after reranking (1-1000)."
)
_PAGE_SIZE = "Documents per page, 10-200 (default 20)."


def _omit_none(**kwargs: Any) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if value is not None}


def _parse_bool_env(name: str, raw: str | None) -> bool:
    if raw is None:
        return False
    lowered = raw.strip().lower()
    if lowered in _TRUTHY:
        return True
    if lowered in _FALSY:
        return False
    raise LightRAGConfigError(f"Invalid boolean value for {name}: {raw!r}")


def _import_mcp() -> tuple[Any, Any, Any]:
    try:
        from mcp import types
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError as exc:
        raise LightRAGConfigError(
            "lightrag-mcp requires the optional 'mcp' extra: "
            "install with `pip install 'lightrag-cli[mcp]'`"
        ) from exc
    return MCPServer, ToolError, types


def create_mcp_server(
    config: LightRAGClientConfig,
    *,
    allow_write: bool = False,
    client: LightRAGClient | None = None,
) -> Any:
    """Create a configured ``mcp.server.mcpserver.MCPServer`` over ``lightrag_cli``."""
    MCPServer, ToolError, types = _import_mcp()
    # pydantic ships with the mcp SDK; imported here, like mcp itself, so this
    # module still imports where the extra is not installed.
    from pydantic import Field

    active_client: LightRAGClient | None = client

    @asynccontextmanager
    async def _lifespan(_server: Any):
        nonlocal active_client
        if client is not None:
            active_client = client
            yield
            return
        async with LightRAGClient(config) as managed:
            active_client = managed
            try:
                yield
            finally:
                active_client = None

    def _get_client() -> LightRAGClient:
        if active_client is None:
            raise ToolError("LightRAG client is not initialized")
        return active_client

    async def _run_call(coro: Awaitable[Any]) -> Any:
        try:
            return await coro
        except (
            LightRAGValidationError,
            LightRAGAPIError,
            LightRAGConnectionError,
        ) as exc:
            raise ToolError(str(exc)) from exc

    server = MCPServer(
        name="lightrag-mcp",
        version=__version__,
        instructions=SERVER_INSTRUCTIONS,
        lifespan=_lifespan,
    )

    read_only = types.ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    query_annotations = types.ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )
    write_annotations = types.ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    )

    @server.tool(
        name="lightrag_status",
        title="Get LightRAG Server Status",
        description=(
            "Return server health, document status counts, and indexing "
            "pipeline state (compact summary by default; pass full=true for "
            "raw responses)."
        ),
        annotations=read_only,
    )
    async def lightrag_status(full: bool = False) -> dict[str, Any]:
        raw = await _run_call(_get_client().status())
        if full:
            return raw
        return status_view(
            raw["health"],
            raw["status_counts"],
            raw["pipeline"],
            client_version=__version__,
        )

    @server.tool(
        name="lightrag_pipeline",
        title="Get Indexing Pipeline Status",
        description=(
            "Return the indexing pipeline state (busy flags, batch progress). "
            "Pass a positive history count for the last N history messages "
            "(0 or omitted leaves them out, a negative count is rejected), "
            "or full=true for the raw response."
        ),
        annotations=read_only,
    )
    async def lightrag_pipeline(
        history: int | None = None,
        full: bool = False,
    ) -> dict[str, Any]:
        if history is not None and history < 0:
            raise ToolError("history must be non-negative")
        raw = await _run_call(_get_client().get_pipeline_status())
        if full:
            return raw
        return pipeline_view(raw, history=history)

    @server.tool(
        name="lightrag_query",
        title="Query LightRAG Knowledge Base",
        description=(
            "Query LightRAG and return a synthesized answer with references. "
            "Modes: 'mix' (default, graph + vector chunks), 'local' (specific "
            "entities), 'global' (high-level themes), 'hybrid' (local + global "
            "graph), 'naive' (vector chunks only), 'bypass' (direct LLM). "
            "Prefer 'lightrag_retrieve' when you want raw evidence."
        ),
        annotations=query_annotations,
    )
    async def lightrag_query(
        query: str,
        mode: QueryMode | None = None,
        top_k: Annotated[int | None, Field(description=_TOP_K)] = None,
        chunk_top_k: Annotated[int | None, Field(description=_CHUNK_TOP_K)] = None,
        response_type: Annotated[
            str | None,
            Field(
                description=(
                    "Answer format, such as 'Multiple Paragraphs', "
                    "'Single Paragraph' or 'Bullet Points'."
                )
            ),
        ] = None,
        hl_keywords: list[str] | None = None,
        ll_keywords: list[str] | None = None,
        user_prompt: str | None = None,
        enable_rerank: bool | None = None,
        include_references: bool | None = None,
        include_chunk_content: bool | None = None,
        max_total_tokens: int | None = None,
    ) -> dict[str, Any]:
        kwargs = _omit_none(
            mode=mode,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
            response_type=response_type,
            hl_keywords=hl_keywords,
            ll_keywords=ll_keywords,
            user_prompt=user_prompt,
            enable_rerank=enable_rerank,
            include_references=include_references,
            include_chunk_content=include_chunk_content,
            max_total_tokens=max_total_tokens,
        )
        return await _run_call(_get_client().query(query, **kwargs))

    @server.tool(
        name="lightrag_retrieve",
        title="Retrieve Structured Knowledge Graph Context",
        description=(
            "Retrieve raw entities, relationships, text chunks, and source "
            "references via /query/data without invoking LightRAG's answering "
            "LLM."
        ),
        annotations=read_only,
    )
    async def lightrag_retrieve(
        query: str,
        mode: RetrieveMode | None = None,
        top_k: Annotated[int | None, Field(description=_TOP_K)] = None,
        chunk_top_k: Annotated[int | None, Field(description=_CHUNK_TOP_K)] = None,
        hl_keywords: list[str] | None = None,
        ll_keywords: list[str] | None = None,
        enable_rerank: bool | None = None,
        max_entity_tokens: int | None = None,
        max_relation_tokens: int | None = None,
        max_total_tokens: int | None = None,
    ) -> dict[str, Any]:
        kwargs = _omit_none(
            mode=mode,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
            hl_keywords=hl_keywords,
            ll_keywords=ll_keywords,
            enable_rerank=enable_rerank,
            max_entity_tokens=max_entity_tokens,
            max_relation_tokens=max_relation_tokens,
            max_total_tokens=max_total_tokens,
        )
        return await _run_call(_get_client().retrieve(query, **kwargs))

    @server.tool(
        name="lightrag_graph_search",
        title="Search Knowledge Graph Entity Labels",
        description=(
            "Fuzzy-search entity labels in the knowledge graph to find "
            "canonical names before calling 'lightrag_graph_subgraph'."
        ),
        annotations=read_only,
    )
    async def lightrag_graph_search(
        query: str,
        limit: int | None = None,
    ) -> dict[str, Any]:
        kwargs = _omit_none(limit=limit)
        labels = await _run_call(_get_client().search_graph_labels(query, **kwargs))
        return {"query": query.strip(), "count": len(labels), "labels": labels}

    @server.tool(
        name="lightrag_graph_subgraph",
        title="Inspect Knowledge Graph Subgraph",
        description=(
            "Fetch a connected subgraph (nodes and edges) starting from an "
            "entity label."
        ),
        annotations=read_only,
    )
    async def lightrag_graph_subgraph(
        label: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
    ) -> dict[str, Any]:
        kwargs = _omit_none(max_depth=max_depth, max_nodes=max_nodes)
        return await _run_call(_get_client().get_knowledge_graph(label, **kwargs))

    @server.tool(
        name="lightrag_documents_list",
        title="List Indexed Documents",
        description="List documents with pagination, status filters, and sorting.",
        annotations=read_only,
    )
    async def lightrag_documents_list(
        page: int | None = None,
        page_size: Annotated[int | None, Field(description=_PAGE_SIZE)] = None,
        status_filters: list[DocStatusValue] | None = None,
        sort_field: SortField | None = None,
        sort_direction: SortDirection | None = None,
    ) -> dict[str, Any]:
        kwargs = _omit_none(
            page=page,
            page_size=page_size,
            status_filters=status_filters,
            sort_field=sort_field,
            sort_direction=sort_direction,
        )
        return await _run_call(_get_client().list_documents(**kwargs))

    @server.tool(
        name="lightrag_documents_status",
        title="Track Document Ingestion Status",
        description=(
            "Check the ingestion status of documents associated with a "
            "track_id (compact view by default; pass full=true for raw output)."
        ),
        annotations=read_only,
    )
    async def lightrag_documents_status(
        track_id: str,
        full: bool = False,
    ) -> dict[str, Any]:
        raw = await _run_call(_get_client().get_track_status(track_id))
        return raw if full else track_view(raw)

    @server.tool(
        name="lightrag_documents_failed",
        title="List Failed Documents",
        description=(
            "List documents whose indexing failed, with their error messages."
        ),
        annotations=read_only,
    )
    async def lightrag_documents_failed(
        page: int | None = None,
        page_size: Annotated[int | None, Field(description=_PAGE_SIZE)] = None,
        full: bool = False,
    ) -> dict[str, Any]:
        kwargs = _omit_none(page=page, page_size=page_size)
        raw = await _run_call(
            _get_client().list_documents(status_filters=["failed"], **kwargs)
        )
        return raw if full else failed_view(raw)

    @server.tool(
        name="lightrag_documents_types",
        title="List Supported Upload File Types",
        description="Return the file extensions accepted by the server for upload.",
        annotations=read_only,
    )
    async def lightrag_documents_types() -> dict[str, Any]:
        return await _run_call(_get_client().get_supported_file_types())

    if allow_write:

        @server.tool(
            name="lightrag_documents_insert_text",
            title="Insert Text into LightRAG",
            description=(
                "Enqueue text with a required file_source label for "
                "asynchronous indexing and return a track_id."
            ),
            annotations=write_annotations,
        )
        async def lightrag_documents_insert_text(
            text: str,
            file_source: str,
        ) -> dict[str, Any]:
            return await _run_call(
                _get_client().insert_text(text, file_source=file_source)
            )

        @server.tool(
            name="lightrag_documents_upload",
            title="Upload a Local File into LightRAG",
            description=(
                "Upload a local file via multipart POST /documents/upload for "
                "asynchronous indexing and return a track_id."
            ),
            annotations=write_annotations,
        )
        async def lightrag_documents_upload(file_path: str) -> dict[str, Any]:
            return await _run_call(_get_client().upload_file(file_path))

    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lightrag-mcp",
        description=(
            "Local stdio Model Context Protocol (MCP) server bridging MCP "
            "hosts to a running lightrag-server instance (one server per "
            "workspace). Write tools are disabled by default."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--url",
        default=None,
        help=(
            f"Base URL of lightrag-server (env: LIGHTRAG_URL, "
            f"default: {DEFAULT_SERVER_URL})"
        ),
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="X-API-Key header value (env: LIGHTRAG_API_KEY)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            f"HTTP request timeout in seconds (env: LIGHTRAG_TIMEOUT, "
            f"default: {int(DEFAULT_TIMEOUT_SECONDS)})"
        ),
    )
    parser.add_argument(
        "--allow-write",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable write tools (insert_text, upload) "
            "(env: LIGHTRAG_MCP_ALLOW_WRITE, default: false)"
        ),
    )
    return parser


def resolve_mcp_settings(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[LightRAGClientConfig, bool]:
    """Parse CLI flags and environment variables into ``(client_config, allow_write)``."""
    environ = os.environ if env is None else env
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    config = resolve_client_config(args, env=environ)
    allow_write = (
        args.allow_write
        if args.allow_write is not None
        else _parse_bool_env(
            "LIGHTRAG_MCP_ALLOW_WRITE", environ.get("LIGHTRAG_MCP_ALLOW_WRITE")
        )
    )
    return config, allow_write


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int:
    """Entry point for the ``lightrag-mcp`` console script."""
    try:
        config, allow_write = resolve_mcp_settings(argv, env=env)
        server = create_mcp_server(config, allow_write=allow_write)
    except LightRAGConfigError as exc:
        print(f"lightrag-mcp error: {exc}", file=sys.stderr)
        return 2

    try:
        server.run(transport="stdio")
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
