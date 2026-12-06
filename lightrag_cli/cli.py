"""JSON-emitting CLI for ``lightrag-server`` (console script ``lightrag``).

All command outputs are printed as one JSON document on ``stdout``; errors go
to ``stderr`` with non-zero exit codes (``2`` for configuration or input
validation errors before any request is sent, ``1`` for upstream API or
connection errors, including partial multi-file upload failures).
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
import os
import sys
from typing import Any, Mapping, Sequence, TextIO

from lightrag_cli._version import __version__
from lightrag_cli.client import (
    DEFAULT_SERVER_URL,
    DEFAULT_TIMEOUT_SECONDS,
    DOC_STATUSES,
    QUERY_MODES,
    RETRIEVE_MODES,
    SORT_DIRECTIONS,
    SORT_FIELDS,
    LightRAGAPIError,
    LightRAGClient,
    LightRAGClientConfig,
    LightRAGConfigError,
    LightRAGConnectionError,
    LightRAGValidationError,
    validate_upload_path,
)


@dataclass(frozen=True)
class DispatchOutcome:
    """Result payload and process exit code produced by a CLI command."""

    payload: Any
    exit_code: int = 0


def _omit_none(**kwargs: Any) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def _parse_float_env(name: str, raw: str | None, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise LightRAGConfigError(f"Invalid number for {name}: {raw!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lightrag",
        description=(
            "JSON CLI for querying and managing a running lightrag-server "
            "instance. Each server instance serves one workspace; select a "
            "workspace by pointing --url at the corresponding instance."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"lightrag-cli {__version__}",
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
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of indented JSON",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # status
    subparsers.add_parser(
        "status",
        help="Show server health, document status counts, and pipeline state",
    )

    # query
    p_query = subparsers.add_parser(
        "query",
        help="Query LightRAG and return a synthesized answer with references",
    )
    p_query.add_argument("query", help="Question to answer")
    p_query.add_argument(
        "--mode", choices=QUERY_MODES, default=None, help="Retrieval mode"
    )
    p_query.add_argument("--top-k", type=int, default=None)
    p_query.add_argument("--chunk-top-k", type=int, default=None)
    p_query.add_argument("--response-type", default=None)
    p_query.add_argument(
        "--hl-keyword",
        dest="hl_keywords",
        action="append",
        default=None,
        help="High-level keyword (repeatable)",
    )
    p_query.add_argument(
        "--ll-keyword",
        dest="ll_keywords",
        action="append",
        default=None,
        help="Low-level entity keyword (repeatable)",
    )
    p_query.add_argument("--user-prompt", default=None)
    p_query.add_argument(
        "--enable-rerank", action=argparse.BooleanOptionalAction, default=None
    )
    p_query.add_argument(
        "--include-references", action=argparse.BooleanOptionalAction, default=None
    )
    p_query.add_argument(
        "--include-chunk-content", action=argparse.BooleanOptionalAction, default=None
    )
    p_query.add_argument("--max-total-tokens", type=int, default=None)

    # retrieve (/query/data)
    p_ret = subparsers.add_parser(
        "retrieve",
        help="Retrieve raw entities, relationships, chunks, and references (/query/data)",
    )
    p_ret.add_argument("query", help="Retrieval query")
    p_ret.add_argument(
        "--mode", choices=RETRIEVE_MODES, default=None, help="Retrieval mode"
    )
    p_ret.add_argument("--top-k", type=int, default=None)
    p_ret.add_argument("--chunk-top-k", type=int, default=None)
    p_ret.add_argument(
        "--hl-keyword", dest="hl_keywords", action="append", default=None
    )
    p_ret.add_argument(
        "--ll-keyword", dest="ll_keywords", action="append", default=None
    )
    p_ret.add_argument(
        "--enable-rerank", action=argparse.BooleanOptionalAction, default=None
    )
    p_ret.add_argument("--max-entity-tokens", type=int, default=None)
    p_ret.add_argument("--max-relation-tokens", type=int, default=None)
    p_ret.add_argument("--max-total-tokens", type=int, default=None)

    # graph
    p_graph = subparsers.add_parser("graph", help="Inspect the knowledge graph")
    graph_sub = p_graph.add_subparsers(dest="graph_command", required=True)

    p_gsearch = graph_sub.add_parser(
        "search", help="Fuzzy-search entity labels in the knowledge graph"
    )
    p_gsearch.add_argument("query", help="Partial or full entity label")
    p_gsearch.add_argument("--limit", type=int, default=None)

    p_gsub = graph_sub.add_parser(
        "subgraph", help="Fetch a connected subgraph around an entity label"
    )
    p_gsub.add_argument("label", help="Starting entity label")
    p_gsub.add_argument("--max-depth", type=int, default=None)
    p_gsub.add_argument("--max-nodes", type=int, default=None)

    # documents
    p_docs = subparsers.add_parser(
        "documents", help="List, track, insert, or upload documents"
    )
    docs_sub = p_docs.add_subparsers(dest="documents_command", required=True)

    p_dlist = docs_sub.add_parser("list", help="List indexed documents")
    p_dlist.add_argument("--page", type=int, default=None)
    p_dlist.add_argument("--page-size", type=int, default=None)
    p_dlist.add_argument(
        "--status",
        dest="status_filters",
        action="append",
        choices=DOC_STATUSES,
        default=None,
        help="Filter by document status (repeatable)",
    )
    p_dlist.add_argument("--sort-field", choices=SORT_FIELDS, default=None)
    p_dlist.add_argument("--sort-direction", choices=SORT_DIRECTIONS, default=None)

    p_dstatus = docs_sub.add_parser("status", help="Track ingestion status by track_id")
    p_dstatus.add_argument("track_id", help="Tracking ID returned by insert/upload")

    p_dtext = docs_sub.add_parser(
        "insert-text",
        help="Insert text for asynchronous indexing (pass '-' to read stdin)",
    )
    p_dtext.add_argument(
        "text",
        help="Text content to index, or '-' to read UTF-8 text from stdin",
    )
    p_dtext.add_argument(
        "--file-source",
        required=True,
        help="Source label recorded as the document's file path (server requires it)",
    )

    p_dupload = docs_sub.add_parser(
        "upload", help="Upload one or more local files for asynchronous indexing"
    )
    p_dupload.add_argument(
        "files", nargs="+", help="Local file path(s) to upload to /documents/upload"
    )

    return parser


def resolve_client_config(
    args: argparse.Namespace,
    env: Mapping[str, str] | None = None,
) -> LightRAGClientConfig:
    """Resolve CLI flags and environment variables into ``LightRAGClientConfig``."""
    environ = os.environ if env is None else env
    base_url = args.url or environ.get("LIGHTRAG_URL") or DEFAULT_SERVER_URL
    api_key = (
        args.api_key if args.api_key is not None else environ.get("LIGHTRAG_API_KEY")
    )
    timeout = (
        args.timeout
        if args.timeout is not None
        else _parse_float_env(
            "LIGHTRAG_TIMEOUT",
            environ.get("LIGHTRAG_TIMEOUT"),
            DEFAULT_TIMEOUT_SECONDS,
        )
    )
    return LightRAGClientConfig(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=timeout,
    )


async def dispatch_command(
    client: LightRAGClient,
    args: argparse.Namespace,
    *,
    stdin: TextIO | None = None,
) -> DispatchOutcome:
    """Execute the parsed CLI subcommand against ``client``."""
    cmd = args.command
    if cmd == "status":
        return DispatchOutcome(await client.status())

    if cmd == "query":
        kwargs = _omit_none(
            mode=args.mode,
            top_k=args.top_k,
            chunk_top_k=args.chunk_top_k,
            response_type=args.response_type,
            hl_keywords=args.hl_keywords,
            ll_keywords=args.ll_keywords,
            user_prompt=args.user_prompt,
            enable_rerank=args.enable_rerank,
            include_references=args.include_references,
            include_chunk_content=args.include_chunk_content,
            max_total_tokens=args.max_total_tokens,
        )
        return DispatchOutcome(await client.query(args.query, **kwargs))

    if cmd == "retrieve":
        kwargs = _omit_none(
            mode=args.mode,
            top_k=args.top_k,
            chunk_top_k=args.chunk_top_k,
            hl_keywords=args.hl_keywords,
            ll_keywords=args.ll_keywords,
            enable_rerank=args.enable_rerank,
            max_entity_tokens=args.max_entity_tokens,
            max_relation_tokens=args.max_relation_tokens,
            max_total_tokens=args.max_total_tokens,
        )
        return DispatchOutcome(await client.retrieve(args.query, **kwargs))

    if cmd == "graph":
        if args.graph_command == "search":
            kwargs = _omit_none(limit=args.limit)
            labels = await client.search_graph_labels(args.query, **kwargs)
            return DispatchOutcome(
                {"query": args.query.strip(), "count": len(labels), "labels": labels}
            )
        if args.graph_command == "subgraph":
            kwargs = _omit_none(
                max_depth=args.max_depth,
                max_nodes=args.max_nodes,
            )
            return DispatchOutcome(
                await client.get_knowledge_graph(args.label, **kwargs)
            )

    if cmd == "documents":
        sub = args.documents_command
        if sub == "list":
            kwargs = _omit_none(
                page=args.page,
                page_size=args.page_size,
                status_filters=args.status_filters,
                sort_field=args.sort_field,
                sort_direction=args.sort_direction,
            )
            return DispatchOutcome(await client.list_documents(**kwargs))
        if sub == "status":
            return DispatchOutcome(await client.get_track_status(args.track_id))
        if sub == "insert-text":
            text = (
                _read_stdin_text(stdin or sys.stdin) if args.text == "-" else args.text
            )
            return DispatchOutcome(
                await client.insert_text(text, file_source=args.file_source)
            )
        if sub == "upload":
            # Validate every local file before sending the first request.
            paths = [validate_upload_path(p) for p in args.files]
            if len(paths) == 1:
                return DispatchOutcome(await client.upload_file(paths[0]))
            results: list[dict[str, Any]] = []
            had_error = False
            for raw_path, path in zip(args.files, paths):
                try:
                    response = await client.upload_file(path)
                except (
                    LightRAGAPIError,
                    LightRAGConnectionError,
                    # A file that became unreadable or vanished after the
                    # pre-flight check: earlier files are already sent.
                    LightRAGValidationError,
                ) as exc:
                    had_error = True
                    results.append({"file": raw_path, "error": str(exc)})
                else:
                    results.append({"file": raw_path, "response": response})
            return DispatchOutcome(
                payload={"results": results},
                exit_code=1 if had_error else 0,
            )

    raise LightRAGValidationError(f"Unsupported command: {cmd}")


def _read_stdin_text(stream: TextIO) -> str:
    """Read piped text as UTF-8, whatever the locale's stdin encoding.

    A leading BOM is dropped. Invalid UTF-8 is rejected before anything is
    sent rather than indexed as mojibake.
    """
    raw = getattr(stream, "buffer", None)
    if raw is None:  # an in-memory text stream: already decoded
        return stream.read()
    try:
        return raw.read().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise LightRAGValidationError(f"stdin is not valid UTF-8: {exc}") from exc


def _emit_json(payload: Any, *, compact: bool) -> None:
    """Print ``payload`` as one JSON document, whatever ``stdout``'s encoding.

    Non-ASCII text is kept readable where ``stdout`` can encode it; elsewhere
    (a cp1252 or ASCII pipe) it is ASCII-escaped, which is still the same JSON,
    so a completed write is never lost to a ``UnicodeEncodeError``.
    """
    dump_kwargs: dict[str, Any] = (
        {"separators": (",", ":")} if compact else {"indent": 2}
    )
    text = json.dumps(payload, ensure_ascii=False, **dump_kwargs)
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
    except (UnicodeEncodeError, LookupError):
        text = json.dumps(payload, ensure_ascii=True, **dump_kwargs)
    print(text)


async def _run(
    config: LightRAGClientConfig, args: argparse.Namespace
) -> DispatchOutcome:
    async with LightRAGClient(config) as client:
        return await dispatch_command(client, args)


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int:
    """Entry point for the ``lightrag`` console script."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        config = resolve_client_config(args, env=env)
        outcome = asyncio.run(_run(config, args))
    except (LightRAGConfigError, LightRAGValidationError) as exc:
        print(f"lightrag error: {exc}", file=sys.stderr)
        return 2
    except (LightRAGAPIError, LightRAGConnectionError) as exc:
        print(f"lightrag error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

    _emit_json(outcome.payload, compact=args.compact)
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
