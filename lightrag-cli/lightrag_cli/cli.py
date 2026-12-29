"""JSON-emitting CLI for ``lightrag-server`` (console script ``lightrag``).

All command outputs are printed as one JSON document on ``stdout``; errors go
to ``stderr`` with non-zero exit codes (``2`` for configuration or input
validation errors before any request is sent, ``1`` for upstream API or
connection errors, including partial multi-file upload failures).
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
from dataclasses import dataclass
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence, TextIO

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
    open_upload_file,
    validate_upload_path,
)
from lightrag_cli import views

# A ``--wait`` that ran out of time; the last state observed is still printed.
EXIT_WAIT_TIMEOUT = 3
DEFAULT_WAIT_INTERVAL_SECONDS = 5.0
# Delay before the poll that confirms an idle pipeline (capped by --interval).
IDLE_CONFIRM_SECONDS = 2.0
# Server maximum for /documents/paginated, used to read the whole workspace.
_SYNC_PAGE_SIZE = 200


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
    p_status = subparsers.add_parser(
        "status",
        help="Summarize server version, models, storage, document counts and pipeline",
    )
    _add_full_flag(p_status)

    # pipeline
    p_pipe = subparsers.add_parser(
        "pipeline",
        help="Show what the indexing pipeline is doing and what blocks an enqueue",
    )
    p_pipe.add_argument(
        "--history",
        type=int,
        default=None,
        metavar="N",
        help="Include the last N pipeline history messages",
    )
    _add_full_flag(p_pipe)
    _add_wait_flags(p_pipe, "until the pipeline is idle (exit 1 if it is fenced)")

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
    _add_full_flag(p_dstatus)
    _add_wait_flags(
        p_dstatus, "until every document is processed or failed (exit 1 if any failed)"
    )

    p_dfailed = docs_sub.add_parser(
        "failed", help="List failed documents with their error messages"
    )
    p_dfailed.add_argument("--page", type=int, default=None)
    p_dfailed.add_argument("--page-size", type=int, default=None)
    _add_full_flag(p_dfailed)

    docs_sub.add_parser(
        "types", help="Show the file types and parser engines the server accepts"
    )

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

    p_dsync = docs_sub.add_parser(
        "sync",
        help=(
            "Upload local files whose basename the workspace does not hold yet "
            "(add-only, never deletes)"
        ),
    )
    p_dsync.add_argument(
        "directory", help="Local directory to mirror into the workspace"
    )
    p_dsync.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sync plan without uploading anything",
    )
    _add_wait_flags(
        p_dsync,
        "until every uploaded document is processed or failed (exit 1 if any failed)",
    )

    p_ddelete = docs_sub.add_parser(
        "delete",
        help="Delete documents and everything indexed from them (asynchronous)",
    )
    p_ddelete.add_argument("doc_ids", nargs="+", metavar="doc_id")
    p_ddelete.add_argument(
        "--delete-file",
        action="store_true",
        help="Also delete the source file in the server's input directory",
    )
    p_ddelete.add_argument(
        "--delete-llm-cache",
        action="store_true",
        help="Also delete the documents' cached LLM extraction results",
    )
    _add_yes_flag(p_ddelete)

    p_dclear = docs_sub.add_parser(
        "clear",
        help=(
            "Delete every document, the knowledge graph and the input files of "
            "the server's workspace (synchronous)"
        ),
    )
    p_dclear.add_argument(
        "--delete-parsed-files",
        action="store_true",
        help="Also delete parsed artifacts (kept by default for re-adding files)",
    )
    p_dclear.add_argument(
        "--clear-llm-cache",
        action="store_true",
        help="Also drop the whole LLM response cache (only when every storage drop succeeds)",
    )
    _add_yes_flag(p_dclear)

    return parser


def _add_yes_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Required: confirm the deletion (there is no interactive prompt)",
    )


def _require_yes(args: argparse.Namespace) -> None:
    if not args.yes:
        raise LightRAGValidationError(
            f"documents {args.documents_command} deletes data and needs --yes; "
            "nothing was sent"
        )


def _add_full_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print the server's raw response instead of the compact view",
    )


def _add_wait_flags(parser: argparse.ArgumentParser, what: str) -> None:
    parser.add_argument("--wait", action="store_true", help=f"Poll {what}")
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        metavar="SECONDS",
        help=f"Seconds between polls (default {DEFAULT_WAIT_INTERVAL_SECONDS:g})",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=f"Give up after this many seconds with exit {EXIT_WAIT_TIMEOUT} "
        "(default: no limit)",
    )


def resolve_client_config(
    args: argparse.Namespace,
    env: Mapping[str, str] | None = None,
) -> LightRAGClientConfig:
    """Resolve CLI flags and environment variables into ``LightRAGClientConfig``."""
    environ = os.environ if env is None else env
    # An explicit --url, even an empty one (``--url "$UNSET"``), wins and is
    # validated: falling back would send writes to a server nobody named.
    base_url = (
        args.url
        if args.url is not None
        else environ.get("LIGHTRAG_URL") or DEFAULT_SERVER_URL
    )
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


Sleep = Callable[[float], Awaitable[Any]]
Clock = Callable[[], float]


@dataclass(frozen=True)
class _WaitPlan:
    interval: float
    deadline: float | None


def _wait_plan(args: argparse.Namespace, clock: Clock) -> _WaitPlan | None:
    """Validate the wait flags before anything is sent; ``None`` = no wait."""
    if not getattr(args, "wait", False):
        if args.interval is not None or args.wait_timeout is not None:
            raise LightRAGValidationError("--interval and --wait-timeout need --wait")
        return None
    interval = DEFAULT_WAIT_INTERVAL_SECONDS if args.interval is None else args.interval
    if not math.isfinite(interval) or interval <= 0:
        raise LightRAGValidationError("--interval must be a finite positive number")
    timeout = args.wait_timeout
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise LightRAGValidationError("--wait-timeout must be a finite positive number")
    deadline = None if timeout is None else clock() + timeout
    return _WaitPlan(interval=interval, deadline=deadline)


_WAIT_EXPIRED = object()


async def _fetch_within(
    plan: _WaitPlan, clock: Clock, fetch: Callable[[], Awaitable[Any]]
) -> Any:
    """Run one poll, cut short at the wait deadline (``_WAIT_EXPIRED``)."""
    if plan.deadline is None:
        return await fetch()
    remaining = plan.deadline - clock()
    if remaining <= 0:
        return _WAIT_EXPIRED
    try:
        return await asyncio.wait_for(fetch(), remaining)
    except asyncio.TimeoutError:
        return _WAIT_EXPIRED


def _wait_expired(stderr: TextIO, payload: Any) -> DispatchOutcome:
    _progress(stderr, "gave up waiting (--wait-timeout)")
    return DispatchOutcome(payload, exit_code=EXIT_WAIT_TIMEOUT)


def _progress(stream: TextIO, line: str) -> None:
    print(f"lightrag: {line}", file=stream, flush=True)


def _pipeline_line(raw: Mapping[str, Any]) -> str:
    if views.pipeline_is_idle(raw):
        return "pipeline idle"
    gates = [k for k in ("scanning", "destructive_busy") if raw.get(k)] + (
        ["pending_enqueues"] if (raw.get("pending_enqueues") or 0) > 0 else []
    )
    batch = f"batch {raw.get('cur_batch')}/{raw.get('batchs')}"
    extra = f" [{', '.join(gates)}]" if gates else ""
    return (
        f"pipeline busy: {raw.get('job_name')} {batch}{extra}: "
        f"{raw.get('latest_message') or ''}"
    ).rstrip(": ")


def _track_line(raw: Mapping[str, Any]) -> str:
    summary = raw.get("status_summary") or {}
    counts = (
        ", ".join(f"{k} {v}" for k, v in sorted(summary.items())) or "no documents yet"
    )
    return f"track {raw.get('track_id')}: {counts}"


async def _pipeline_command(
    client: LightRAGClient,
    args: argparse.Namespace,
    plan: _WaitPlan | None,
    *,
    stderr: TextIO,
    sleep: Sleep,
    clock: Clock,
) -> DispatchOutcome:
    def render(raw: Mapping[str, Any]) -> Any:
        return raw if args.full else views.pipeline_view(raw, history=args.history)

    if plan is None:
        return DispatchOutcome(render(await client.get_pipeline_status()))
    fetch = lambda: client.get_pipeline_status()  # noqa: E731
    raw = await _fetch_within(plan, clock, fetch)
    if raw is _WAIT_EXPIRED:
        # Nothing was observed before the deadline: there is no state to show.
        return _wait_expired(stderr, None)
    idle_seen = False
    while True:
        _progress(stderr, _pipeline_line(raw))
        if views.pipeline_is_fenced(raw):
            _progress(stderr, "workspace is fenced pending recovery; not waiting")
            return DispatchOutcome(render(raw), exit_code=1)
        if views.pipeline_is_idle(raw):
            # An enqueue can leave the pipeline idle for a moment before
            # processing starts: idle must hold on two consecutive polls. The
            # confirming poll comes after a short fixed delay, not a full
            # --interval, so an idle pipeline answers in about two seconds.
            if idle_seen:
                return DispatchOutcome(render(raw))
            idle_seen = True
        else:
            idle_seen = False
        delay = min(plan.interval, IDLE_CONFIRM_SECONDS) if idle_seen else plan.interval
        if plan.deadline is not None and clock() + delay > plan.deadline:
            return _wait_expired(stderr, render(raw))
        await sleep(delay)
        latest = await _fetch_within(plan, clock, fetch)
        if latest is _WAIT_EXPIRED:
            return _wait_expired(stderr, render(raw))
        raw = latest


async def _poll_track_until_done(
    client: LightRAGClient,
    track_id: str,
    plan: _WaitPlan,
    *,
    stderr: TextIO,
    sleep: Sleep,
    clock: Clock,
) -> tuple[bool, Any]:
    """Poll one track; returns ``(timed_out, last_raw_state)``."""
    fetch = lambda: client.get_track_status(track_id)  # noqa: E731
    raw = await _fetch_within(plan, clock, fetch)
    if raw is _WAIT_EXPIRED:
        return True, None
    while True:
        _progress(stderr, _track_line(raw))
        if views.track_is_finished(raw):
            return False, raw
        if plan.deadline is not None and clock() + plan.interval > plan.deadline:
            return True, raw
        await sleep(plan.interval)
        latest = await _fetch_within(plan, clock, fetch)
        if latest is _WAIT_EXPIRED:
            return True, raw
        raw = latest


async def _track_command(
    client: LightRAGClient,
    args: argparse.Namespace,
    plan: _WaitPlan | None,
    *,
    stderr: TextIO,
    sleep: Sleep,
    clock: Clock,
) -> DispatchOutcome:
    def render(raw: Mapping[str, Any]) -> Any:
        return raw if args.full else views.track_view(raw)

    if plan is None:
        return DispatchOutcome(render(await client.get_track_status(args.track_id)))
    timed_out, raw = await _poll_track_until_done(
        client, args.track_id, plan, stderr=stderr, sleep=sleep, clock=clock
    )
    if timed_out:
        return _wait_expired(stderr, None if raw is None else render(raw))
    failed = views.track_has_failures(raw)
    return DispatchOutcome(render(raw), exit_code=1 if failed else 0)


def _validate_sync_directory(directory: str) -> Path:
    path = Path(directory)
    try:
        exists = path.exists()
        is_dir = exists and path.is_dir()
    except OSError as exc:
        raise LightRAGValidationError(f"Cannot access {path}: {exc}") from exc
    if not exists:
        raise LightRAGValidationError(f"Directory not found: {path}")
    if not is_dir:
        raise LightRAGValidationError(f"Path is not a directory: {path}")
    return path


def _walk_visible_files(directory: str) -> list[tuple[str, str]]:
    """Return sorted ``(path, basename)`` pairs, skipping hidden entries."""

    def fail(error: OSError) -> None:
        raise LightRAGValidationError(f"Cannot scan {directory}: {error}") from error

    files: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(directory, onerror=fail):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for filename in filenames:
            if filename.startswith("."):
                continue
            full_path = os.path.join(dirpath, filename)
            if os.path.isfile(full_path):
                files.append((full_path, filename))
    return sorted(files)


async def _fetch_document_names(client: LightRAGClient) -> set[str]:
    names: set[str] = set()
    page = 1
    while True:
        raw = await client.list_documents(
            page=page,
            page_size=_SYNC_PAGE_SIZE,
            sort_field="file_path",
            sort_direction="asc",
        )
        documents = raw.get("documents") or []
        for document in documents:
            if isinstance(document, Mapping):
                file_path = document.get("file_path")
                if isinstance(file_path, str) and file_path.strip():
                    names.add(os.path.basename(file_path))
        if not documents:
            break
        pagination = raw.get("pagination") or {}
        if not isinstance(pagination, Mapping) or not pagination.get("has_next"):
            break
        page += 1
    return names


def _build_sync_plan(
    files: list[tuple[str, str]],
    supported_extensions: set[str],
    server_names: set[str],
) -> dict[str, Any]:
    by_name: dict[str, list[str]] = {}
    unsupported: list[str] = []
    for full_path, name in files:
        if Path(name).suffix.lower() in supported_extensions:
            by_name.setdefault(name, []).append(full_path)
        else:
            unsupported.append(full_path)

    new: list[str] = []
    present: list[str] = []
    conflicts: list[dict[str, Any]] = []
    for name in sorted(by_name):
        paths = sorted(by_name[name])
        if name in server_names:
            present.extend(paths)
        elif len(paths) > 1:
            conflicts.append({"name": name, "files": paths})
        else:
            new.append(paths[0])
    local_names = {name for _, name in files}
    return {
        "new": sorted(new),
        "present": sorted(present),
        "conflicts": conflicts,
        "unsupported": sorted(unsupported),
        "server_only": sorted(server_names - local_names),
    }


async def _sync_command(
    client: LightRAGClient,
    args: argparse.Namespace,
    wait_plan: _WaitPlan | None,
    *,
    stderr: TextIO,
    sleep: Sleep,
    clock: Clock,
) -> DispatchOutcome:
    directory = args.directory
    _validate_sync_directory(directory)
    files = _walk_visible_files(directory)
    types = await client.get_supported_file_types()
    # The server lowercases the suffix at upload time (parser_suffix), so the
    # advertised allowlist is compared case-insensitively here.
    extensions = {
        ext.lower()
        for ext in (types.get("supported_extensions") or [])
        if isinstance(ext, str)
    }
    server_names = await _fetch_document_names(client)
    payload: dict[str, Any] = {
        "directory": directory,
        "dry_run": bool(args.dry_run),
        "plan": _build_sync_plan(files, extensions, server_names),
        "results": [],
    }
    if args.dry_run:
        return DispatchOutcome(payload)

    results: list[dict[str, Any]] = []
    had_error = False
    for file_path in payload["plan"]["new"]:
        try:
            response = await client.upload_file(Path(file_path))
        except (
            LightRAGAPIError,
            LightRAGConnectionError,
            # A file that vanished or became unreadable after the local scan.
            LightRAGValidationError,
        ) as exc:
            had_error = True
            results.append({"file": file_path, "error": str(exc)})
        else:
            results.append({"file": file_path, "response": response})
    payload["results"] = results

    if wait_plan is not None:
        timed_out = False
        successful = [entry for entry in results if "response" in entry]
        # Every successful upload promises a track field under --wait, even
        # when an earlier timeout stops the remaining tracks from being polled.
        for entry in successful:
            entry["track"] = None
        for entry in successful:
            response = entry["response"]
            track_id = (
                response.get("track_id") if isinstance(response, Mapping) else None
            )
            if not isinstance(track_id, str) or not track_id.strip():
                entry["track_error"] = "upload response has no track_id"
                had_error = True
                continue
            timed_out, raw = await _poll_track_until_done(
                client, track_id, wait_plan, stderr=stderr, sleep=sleep, clock=clock
            )
            entry["track"] = None if raw is None else views.track_view(raw)
            if timed_out:
                _progress(stderr, "gave up waiting (--wait-timeout)")
                break
            if views.track_has_failures(raw):
                had_error = True
        if timed_out:
            return DispatchOutcome(payload, exit_code=EXIT_WAIT_TIMEOUT)
    return DispatchOutcome(payload, exit_code=1 if had_error else 0)


async def dispatch_command(
    client: LightRAGClient,
    args: argparse.Namespace,
    *,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    sleep: Sleep = asyncio.sleep,
    clock: Clock = time.monotonic,
) -> DispatchOutcome:
    """Execute the parsed CLI subcommand against ``client``."""
    cmd = args.command
    err = stderr or sys.stderr
    if cmd == "status":
        raw = await client.status()
        if args.full:
            return DispatchOutcome(raw)
        return DispatchOutcome(
            views.status_view(
                raw["health"],
                raw["status_counts"],
                raw["pipeline"],
                client_version=__version__,
            )
        )

    if cmd == "pipeline":
        if args.history is not None and args.history < 1:
            raise LightRAGValidationError("--history must be >= 1")
        plan = _wait_plan(args, clock)
        return await _pipeline_command(
            client, args, plan, stderr=err, sleep=sleep, clock=clock
        )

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
            plan = _wait_plan(args, clock)
            return await _track_command(
                client, args, plan, stderr=err, sleep=sleep, clock=clock
            )
        if sub == "failed":
            kwargs = _omit_none(page=args.page, page_size=args.page_size)
            raw = await client.list_documents(status_filters=["failed"], **kwargs)
            return DispatchOutcome(raw if args.full else views.failed_view(raw))
        if sub == "types":
            return DispatchOutcome(await client.get_supported_file_types())
        if sub == "insert-text":
            text = (
                _read_stdin_text(stdin or sys.stdin) if args.text == "-" else args.text
            )
            return DispatchOutcome(
                await client.insert_text(text, file_source=args.file_source)
            )
        if sub == "upload":
            paths = [validate_upload_path(p) for p in args.files]
            if len(paths) == 1:
                return DispatchOutcome(await client.upload_file(paths[0]))
            # Check readability before any request without keeping the batch open.
            for path in paths:
                open_upload_file(path).close()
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
        if sub == "sync":
            wait_plan = _wait_plan(args, clock)
            if args.dry_run and wait_plan is not None:
                raise LightRAGValidationError("--wait cannot be used with --dry-run")
            return await _sync_command(
                client, args, wait_plan, stderr=err, sleep=sleep, clock=clock
            )
        if sub == "delete":
            _require_yes(args)
            raw = await client.delete_documents(
                args.doc_ids,
                delete_file=args.delete_file,
                delete_llm_cache=args.delete_llm_cache,
            )
            # HTTP 200 also carries a refusal (busy, not_allowed).
            started = raw.get("status") == "deletion_started"
            return DispatchOutcome(raw, exit_code=0 if started else 1)
        if sub == "clear":
            _require_yes(args)
            raw = await client.clear_documents(
                delete_parsed_files=args.delete_parsed_files,
                clear_llm_cache=args.clear_llm_cache,
                # Only an explicit --timeout limits a clear: LIGHTRAG_TIMEOUT
                # and the default are for ordinary requests.
                timeout_seconds=args.timeout,
            )
            done = raw.get("status") == "success"
            return DispatchOutcome(raw, exit_code=0 if done else 1)

    raise LightRAGValidationError(f"Unsupported command: {cmd}")


def _read_stdin_text(stream: TextIO | None) -> str:
    """Read piped text as UTF-8, whatever the locale's stdin encoding.

    A leading BOM is dropped. Invalid UTF-8 is rejected before anything is
    sent rather than indexed as mojibake.
    """
    if stream is None:
        raise LightRAGValidationError(
            "stdin is unavailable for documents insert-text -"
        )
    raw = getattr(stream, "buffer", None)
    if raw is None:  # an in-memory text stream: already decoded
        return stream.read()
    try:
        return raw.read().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise LightRAGValidationError(f"stdin is not valid UTF-8: {exc}") from exc


def _emit_json(payload: Any, *, compact: bool) -> None:
    """Print ``payload`` as one JSON document, whatever ``stdout``'s encoding.

    Non-ASCII text is kept readable when ``stdout`` is UTF-8; on any other
    encoding (a cp1252 or ASCII pipe) it is ASCII-escaped, which is still the
    same JSON: the output stays valid UTF-8 for a JSON consumer, and a
    completed write is never lost to a ``UnicodeEncodeError``.
    """
    dump_kwargs: dict[str, Any] = (
        {"separators": (",", ":")} if compact else {"indent": 2}
    )
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        utf8 = codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        utf8 = False
    print(json.dumps(payload, ensure_ascii=not utf8, **dump_kwargs))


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
