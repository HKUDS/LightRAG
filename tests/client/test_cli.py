"""Offline tests for ``lightrag_cli.cli`` argument parsing, dispatch, and output."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

import lightrag_cli
from lightrag_cli import views
from lightrag_cli.cli import (
    _emit_json,
    build_parser,
    dispatch_command,
    main,
    resolve_client_config,
)
from lightrag_cli.client import (
    LightRAGAPIError,
    LightRAGConfigError,
    LightRAGValidationError,
)

pytestmark = pytest.mark.offline


# A poll state that never answers (a server stuck on the request).
_HANG: Any = {"hang": True}


class _RecordingClient:
    """Stub client recording exact method name and kwargs for CLI dispatch tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.upload_errors: dict[str, Exception] = {}
        # Successive poll answers for the --wait tests (the last one repeats).
        self.pipeline_states: list[dict[str, Any]] = [{"busy": False}]
        self.track_states: list[dict[str, Any]] = []
        self.track_states_by_id: dict[str, list[dict[str, Any]]] = {}
        self.delete_response: dict[str, Any] = {"status": "deletion_started"}
        self.clear_response: dict[str, Any] = {"status": "success"}
        self.supported_extensions: list[str] = [".pdf"]
        self.document_pages: list[dict[str, Any]] = []

    async def status(self) -> dict[str, Any]:
        self.calls.append(("status", (), {}))
        return {
            "health": {"status": "healthy", "core_version": "1.0.0"},
            "status_counts": {"status_counts": {"processed": 3}},
            "pipeline": {"busy": False, "job_name": "idle job"},
        }

    async def get_pipeline_status(self) -> dict[str, Any]:
        self.calls.append(("get_pipeline_status", (), {}))
        state = self.pipeline_states
        current = state.pop(0) if len(state) > 1 else state[0]
        if current is _HANG:
            await asyncio.Event().wait()
        return current

    async def get_supported_file_types(self) -> dict[str, Any]:
        self.calls.append(("get_supported_file_types", (), {}))
        return {"supported_extensions": list(self.supported_extensions), "engines": {}}

    async def query(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("query", (query,), kwargs))
        return {"response": "ok"}

    async def retrieve(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("retrieve", (query,), kwargs))
        return {"status": "success"}

    async def search_graph_labels(self, query: str, **kwargs: Any) -> list[str]:
        self.calls.append(("search_graph_labels", (query,), kwargs))
        return ["LightRAG"]

    async def get_knowledge_graph(self, label: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_knowledge_graph", (label,), kwargs))
        return {"nodes": [], "edges": []}

    async def list_documents(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("list_documents", (), kwargs))
        if self.document_pages:
            page = kwargs.get("page", 1)
            if 1 <= page <= len(self.document_pages):
                return self.document_pages[page - 1]
            return {"documents": [], "pagination": {"has_next": False}}
        return {
            "documents": [{"id": "d1", "status": "failed", "error_msg": "boom"}],
            "pagination": {"total_count": 7},
        }

    async def get_track_status(self, track_id: str) -> dict[str, Any]:
        self.calls.append(("get_track_status", (track_id,), {}))
        states = self.track_states_by_id.get(track_id, self.track_states)
        if not states:
            return {"track_id": track_id, "status_summary": {"processed": 1}}
        state = states
        current = state.pop(0) if len(state) > 1 else state[0]
        if current is _HANG:
            await asyncio.Event().wait()
        return current

    async def insert_text(self, text: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("insert_text", (text,), kwargs))
        return {"status": "success", "track_id": "t-1"}

    async def delete_documents(self, doc_ids: list[str], **kwargs: Any) -> Any:
        self.calls.append(("delete_documents", (list(doc_ids),), kwargs))
        return self.delete_response

    async def clear_documents(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("clear_documents", (), kwargs))
        return self.clear_response

    async def upload_file(self, path: Path) -> dict[str, Any]:
        self.calls.append(("upload_file", (path,), {}))
        if path.name in self.upload_errors:
            raise self.upload_errors[path.name]
        return {"status": "success", "track_id": f"up-{path.name}"}


@pytest.mark.parametrize(
    "argv,expected_method,expected_args,expected_kwargs",
    [
        (["status"], "status", (), {}),
        (["query", "What is LightRAG?"], "query", ("What is LightRAG?",), {}),
        (
            [
                "query",
                "Deep dive",
                "--mode",
                "global",
                "--top-k",
                "12",
                "--chunk-top-k",
                "6",
                "--response-type",
                "Single Paragraph",
                "--hl-keyword",
                "theme1",
                "--ll-keyword",
                "entity1",
                "--user-prompt",
                "Be brief",
                "--no-enable-rerank",
                "--no-include-references",
                "--include-chunk-content",
                "--max-total-tokens",
                "3000",
            ],
            "query",
            ("Deep dive",),
            {
                "mode": "global",
                "top_k": 12,
                "chunk_top_k": 6,
                "response_type": "Single Paragraph",
                "hl_keywords": ["theme1"],
                "ll_keywords": ["entity1"],
                "user_prompt": "Be brief",
                "enable_rerank": False,
                "include_references": False,
                "include_chunk_content": True,
                "max_total_tokens": 3000,
            },
        ),
        (
            [
                "retrieve",
                "graph",
                "--mode",
                "hybrid",
                "--top-k",
                "8",
                "--max-entity-tokens",
                "900",
                "--max-relation-tokens",
                "1100",
                "--max-total-tokens",
                "3500",
            ],
            "retrieve",
            ("graph",),
            {
                "mode": "hybrid",
                "top_k": 8,
                "max_entity_tokens": 900,
                "max_relation_tokens": 1100,
                "max_total_tokens": 3500,
            },
        ),
        (
            ["graph", "search", "Light", "--limit", "15"],
            "search_graph_labels",
            ("Light",),
            {"limit": 15},
        ),
        (
            ["graph", "subgraph", "LightRAG", "--max-depth", "3", "--max-nodes", "50"],
            "get_knowledge_graph",
            ("LightRAG",),
            {"max_depth": 3, "max_nodes": 50},
        ),
        (["documents", "list"], "list_documents", (), {}),
        (
            [
                "documents",
                "list",
                "--page",
                "2",
                "--page-size",
                "25",
                "--status",
                "parsing",
                "--status",
                "failed",
                "--sort-field",
                "created_at",
                "--sort-direction",
                "asc",
            ],
            "list_documents",
            (),
            {
                "page": 2,
                "page_size": 25,
                "status_filters": ["parsing", "failed"],
                "sort_field": "created_at",
                "sort_direction": "asc",
            },
        ),
        (
            ["documents", "status", "trk-42"],
            "get_track_status",
            ("trk-42",),
            {},
        ),
        (
            ["documents", "insert-text", "hello", "--file-source", "doc.txt"],
            "insert_text",
            ("hello",),
            {"file_source": "doc.txt"},
        ),
        (["pipeline"], "get_pipeline_status", (), {}),
        (["documents", "types"], "get_supported_file_types", (), {}),
        (
            ["documents", "failed"],
            "list_documents",
            (),
            {"status_filters": ["failed"]},
        ),
        (
            ["documents", "failed", "--page", "3", "--page-size", "15"],
            "list_documents",
            (),
            {"status_filters": ["failed"], "page": 3, "page_size": 15},
        ),
        (
            ["documents", "delete", "d1", "d2", "--yes"],
            "delete_documents",
            (["d1", "d2"],),
            {"delete_file": False, "delete_llm_cache": False},
        ),
        (
            ["documents", "delete", "d1", "--yes", "--delete-file"],
            "delete_documents",
            (["d1"],),
            {"delete_file": True, "delete_llm_cache": False},
        ),
        # A clear has no time limit unless --timeout is given on the command
        # line (LIGHTRAG_TIMEOUT is for ordinary requests).
        (
            ["documents", "clear", "--yes", "--clear-llm-cache"],
            "clear_documents",
            (),
            {
                "delete_parsed_files": False,
                "clear_llm_cache": True,
                "timeout_seconds": None,
            },
        ),
        (
            ["--timeout", "30", "documents", "clear", "--yes", "--delete-parsed-files"],
            "clear_documents",
            (),
            {
                "delete_parsed_files": True,
                "clear_llm_cache": False,
                "timeout_seconds": 30.0,
            },
        ),
    ],
)
async def test_cli_dispatch_forwards_exact_arguments(
    argv: list[str],
    expected_method: str,
    expected_args: tuple[Any, ...],
    expected_kwargs: dict[str, Any],
):
    parser = build_parser()
    args = parser.parse_args(argv)
    fake = _RecordingClient()
    outcome = await dispatch_command(fake, args)  # type: ignore[arg-type]
    assert outcome.exit_code == 0
    assert fake.calls == [(expected_method, expected_args, expected_kwargs)]


@pytest.mark.parametrize(
    "argv,view",
    [
        (
            ["status"],
            lambda raw: views.status_view(
                raw["health"],
                raw["status_counts"],
                raw["pipeline"],
                client_version=lightrag_cli.__version__,
            ),
        ),
        (
            ["pipeline", "--history", "1"],
            lambda raw: views.pipeline_view(raw, history=1),
        ),
        (["documents", "status", "t-9"], views.track_view),
        (["documents", "failed"], views.failed_view),
    ],
)
async def test_cli_status_commands_print_compact_view_or_raw_with_full(argv, view):
    parser = build_parser()
    fake = _RecordingClient()
    fake.pipeline_states = [{"busy": True, "history_messages": ["a", "b"]}]
    compact = await dispatch_command(fake, parser.parse_args(argv))  # type: ignore[arg-type]
    full = await dispatch_command(fake, parser.parse_args([*argv, "--full"]))  # type: ignore[arg-type]
    assert compact.payload == view(full.payload)
    assert compact.payload != full.payload


def _busy(job: str = "job") -> dict[str, Any]:
    return {"busy": True, "job_name": job, "cur_batch": 1, "batchs": 2}


_IDLE: dict[str, Any] = {"busy": False, "scanning": False, "pending_enqueues": 0}
_FENCED: dict[str, Any] = {**_busy(), "recovery_required": True}


def _track(**summary: int) -> dict[str, Any]:
    return {"track_id": "t-1", "status_summary": summary, "documents": []}


@pytest.mark.parametrize(
    "argv,states,expected_exit,expected_sleeps",
    [
        # Idle must hold on two consecutive polls: the idle blip between two
        # busy states does not end the wait. The confirming poll follows a
        # fixed 2 s delay instead of the 3 s interval.
        (["pipeline"], [_busy(), _IDLE, _busy(), _IDLE, _IDLE], 0, [3, 2, 3, 2]),
        # An interval shorter than the confirm delay is kept.
        (["pipeline", "--interval", "1"], [_IDLE], 0, [1]),
        # A fence does not clear by itself: stop at once with exit 1.
        (["pipeline"], [_busy(), _FENCED, _IDLE], 1, [3]),
        # Polls at t=0, 3; the next would land past the 5 s timeout.
        (["pipeline", "--wait-timeout", "5"], [_busy()], 3, [3]),
        # The 2 s confirm still fits where a full interval would not:
        # polls at t=0 (busy), 3 (idle), 5 (idle) within a 5.5 s timeout.
        (["pipeline", "--wait-timeout", "5.5"], [_busy(), _IDLE], 0, [3, 2]),
        # An empty track (enqueue still in flight) is not finished.
        (
            ["documents", "status", "t-1"],
            [_track(), _track(processing=2), _track(processed=2)],
            0,
            [3, 3],
        ),
        (["documents", "status", "t-1"], [_track(processed=1, failed=1)], 1, []),
        (
            ["documents", "status", "t-1", "--wait-timeout", "5"],
            [_track(parsing=1)],
            3,
            [3],
        ),
    ],
)
async def test_cli_wait_polls_until_done_failed_or_timeout(
    argv, states, expected_exit, expected_sleeps
):
    fake = _RecordingClient()
    if argv[0] == "pipeline":
        fake.pipeline_states = list(states)
    else:
        fake.track_states = list(states)
    now = [0.0]
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    err = io.StringIO()
    interval = [] if "--interval" in argv else ["--interval", "3"]
    args = build_parser().parse_args([*argv, "--wait", *interval])
    outcome = await dispatch_command(
        fake,  # type: ignore[arg-type]
        args,
        stderr=err,
        sleep=fake_sleep,
        clock=lambda: now[0],
    )
    assert outcome.exit_code == expected_exit
    assert slept == expected_sleeps
    expected_polls = len(expected_sleeps) + 1
    assert len(fake.calls) == expected_polls
    # One progress line per poll goes to stderr (stdout gets only the result).
    reported = [
        line
        for line in err.getvalue().splitlines()
        if line.startswith(("lightrag: pipeline", "lightrag: track"))
    ]
    assert len(reported) == expected_polls


@pytest.mark.parametrize(
    "argv,states,expected",
    [
        # A request in flight at the deadline is cut short; the last observed
        # state is printed. The interval leaves 10 ms of budget for poll two.
        (
            ["pipeline", "--wait-timeout", "5", "--interval", "4.99"],
            [_busy("first"), _HANG],
            lambda payload: payload["job_name"] == "first",
        ),
        # Nothing observed before the deadline: no state to print.
        (
            ["documents", "status", "t-1", "--wait-timeout", "0.01"],
            [_HANG],
            lambda payload: payload is None,
        ),
    ],
)
async def test_cli_wait_timeout_bounds_a_hanging_poll(argv, states, expected):
    fake = _RecordingClient()
    if argv[0] == "pipeline":
        fake.pipeline_states = list(states)
    else:
        fake.track_states = list(states)
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    outcome = await asyncio.wait_for(
        dispatch_command(
            fake,  # type: ignore[arg-type]
            build_parser().parse_args([*argv, "--wait"]),
            stderr=io.StringIO(),
            sleep=fake_sleep,
            clock=lambda: now[0],
        ),
        timeout=5,
    )
    assert outcome.exit_code == 3
    assert len(fake.calls) == len(states)
    assert expected(outcome.payload)


@pytest.mark.parametrize(
    "argv,attr,status",
    [
        (["documents", "delete", "d1", "--yes"], "delete_response", "busy"),
        (["documents", "delete", "d1", "--yes"], "delete_response", "not_allowed"),
        (["documents", "clear", "--yes"], "clear_response", "busy"),
        (["documents", "clear", "--yes"], "clear_response", "partial_success"),
        (["documents", "clear", "--yes"], "clear_response", "fail"),
    ],
)
async def test_cli_destructive_refusal_in_http_200_exits_1(argv, attr, status):
    fake = _RecordingClient()
    response = {"status": status, "message": "server explains why"}
    setattr(fake, attr, response)
    outcome = await dispatch_command(fake, build_parser().parse_args(argv))  # type: ignore[arg-type]
    assert outcome.exit_code == 1
    # The whole answer is still printed: the message says what to do next.
    assert outcome.payload == response


@pytest.mark.parametrize(
    "argv,match",
    [
        (["pipeline", "--interval", "2"], "need --wait"),
        (["pipeline", "--wait-timeout", "2"], "need --wait"),
        (["pipeline", "--wait", "--interval", "0"], "--interval"),
        (["pipeline", "--wait", "--interval", "inf"], "--interval"),
        (
            ["documents", "status", "t", "--wait", "--wait-timeout", "-1"],
            "--wait-timeout",
        ),
        (
            ["documents", "status", "t", "--wait", "--wait-timeout", "1e999"],
            "--wait-timeout",
        ),
        (["pipeline", "--history", "0"], "--history"),
        (["documents", "delete", "d1", "--delete-file"], "needs --yes"),
        (["documents", "clear"], "needs --yes"),
    ],
)
async def test_cli_wait_and_history_flags_are_checked_before_sending(argv, match):
    fake = _RecordingClient()
    # Stop immediately if a validation regression lets a pipeline poll through.
    fake.pipeline_states = [_FENCED]
    with pytest.raises(LightRAGValidationError, match=match):
        await dispatch_command(fake, build_parser().parse_args(argv))  # type: ignore[arg-type]
    assert fake.calls == []


async def test_cli_insert_text_stdin_and_multi_file_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    parser = build_parser()
    fake = _RecordingClient()

    stdin_args = parser.parse_args(
        ["documents", "insert-text", "-", "--file-source", "piped.md"]
    )
    # Piped bytes are UTF-8 (BOM dropped) even when the locale says cp1252.
    piped = io.TextIOWrapper(
        io.BytesIO("\ufeffpiped 内容".encode("utf-8")), encoding="cp1252"
    )
    stdin_outcome = await dispatch_command(fake, stdin_args, stdin=piped)  # type: ignore[arg-type]
    assert stdin_outcome.exit_code == 0
    assert fake.calls[-1] == (
        "insert_text",
        ("piped 内容",),
        {"file_source": "piped.md"},
    )
    fake.calls.clear()
    bad_stdin = io.TextIOWrapper(io.BytesIO(b"\xff\xfe"), encoding="cp1252")
    with pytest.raises(LightRAGValidationError, match="not valid UTF-8"):
        await dispatch_command(fake, stdin_args, stdin=bad_stdin)  # type: ignore[arg-type]
    assert fake.calls == []

    # Python leaves sys.stdin unset when the invoking shell closes fd 0.
    with monkeypatch.context() as stdin_context:
        stdin_context.setattr("sys.stdin", None)
        with pytest.raises(LightRAGValidationError, match="stdin is unavailable"):
            await dispatch_command(fake, stdin_args)  # type: ignore[arg-type]
    assert fake.calls == []

    file_a = tmp_path / "a.pdf"
    file_b = tmp_path / "b.md"
    file_a.write_bytes(b"alpha")
    file_b.write_bytes(b"beta")

    # Pre-flight validation must reject missing files before sending any upload.
    fake.calls.clear()
    missing_args = parser.parse_args(
        ["documents", "upload", str(file_a), str(tmp_path / "missing.md")]
    )
    with pytest.raises(LightRAGValidationError, match="File not found"):
        await dispatch_command(fake, missing_args)  # type: ignore[arg-type]
    assert fake.calls == []

    multi_args = parser.parse_args(["documents", "upload", str(file_a), str(file_b)])
    original_open = Path.open
    denied_paths = []

    def deny_second_file(path, *args, **kwargs):
        if path == file_b:
            denied_paths.append(path)
            raise PermissionError("Permission denied")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", deny_second_file)
        with pytest.raises(LightRAGValidationError, match=r"Cannot open file .*b\.md"):
            await dispatch_command(fake, multi_args)  # type: ignore[arg-type]
    assert denied_paths == [file_b]
    assert fake.calls == []

    single_args = parser.parse_args(["documents", "upload", str(file_a)])
    single_outcome = await dispatch_command(fake, single_args)  # type: ignore[arg-type]
    assert single_outcome.exit_code == 0
    assert single_outcome.payload == {"status": "success", "track_id": "up-a.pdf"}

    multi_outcome = await dispatch_command(fake, multi_args)  # type: ignore[arg-type]
    assert multi_outcome.exit_code == 0
    assert multi_outcome.payload == {
        "results": [
            {
                "file": str(file_a),
                "response": {"status": "success", "track_id": "up-a.pdf"},
            },
            {
                "file": str(file_b),
                "response": {"status": "success", "track_id": "up-b.md"},
            },
        ]
    }

    # Partial failure preserves succeeded track_id and reports non-zero exit
    # code, for a server error and for a local error met after the pre-flight
    # check (a file that became unreadable), and the upload goes on past both.
    file_c = tmp_path / "c.txt"
    file_d = tmp_path / "d.txt"
    file_c.write_bytes(b"gamma")
    file_d.write_bytes(b"delta")
    fake.upload_errors["b.md"] = LightRAGAPIError(
        500, "backend exploded", "/documents/upload"
    )
    fake.upload_errors["c.txt"] = LightRAGValidationError(
        "Cannot open file c.txt: permission denied"
    )
    partial_args = parser.parse_args(
        ["documents", "upload", str(file_a), str(file_b), str(file_c), str(file_d)]
    )
    partial_outcome = await dispatch_command(fake, partial_args)  # type: ignore[arg-type]
    assert partial_outcome.exit_code == 1
    results = partial_outcome.payload["results"]
    assert [r["file"] for r in results] == [
        str(file_a),
        str(file_b),
        str(file_c),
        str(file_d),
    ]
    assert results[0]["response"] == {"status": "success", "track_id": "up-a.pdf"}
    assert "backend exploded" in results[1]["error"]
    assert "permission denied" in results[2]["error"]
    assert results[3]["response"] == {"status": "success", "track_id": "up-d.txt"}


async def test_cli_documents_sync_dry_run_plans_all_categories_without_uploads(
    tmp_path: Path,
):
    root = tmp_path / "kb"
    (root / "sub").mkdir(parents=True)
    (root / "a").mkdir()
    (root / "b").mkdir()
    (root / ".hidden_dir").mkdir()
    new_pdf = root / "new.pdf"
    new_md = root / "sub" / "also_new.md"
    present_pdf = root / "present.pdf"
    dup_a = root / "a" / "dup.pdf"
    dup_b = root / "b" / "dup.pdf"
    unsupported = root / "notes.bin"
    for path in (
        new_pdf,
        new_md,
        present_pdf,
        dup_a,
        dup_b,
        unsupported,
        root / ".hidden.pdf",
        root / ".hidden_dir" / "inside.pdf",
    ):
        path.write_bytes(b"data")

    fake = _RecordingClient()
    fake.supported_extensions = [".md", ".pdf"]
    fake.document_pages = [
        {
            "documents": [
                {"file_path": "present.pdf"},
                {"file_path": "gone.pdf"},
            ],
            "pagination": {"page": 1, "has_next": True},
        },
        {
            "documents": [{"file_path": "server2.pdf"}],
            "pagination": {"page": 2, "has_next": False},
        },
    ]
    args = build_parser().parse_args(["documents", "sync", str(root), "--dry-run"])
    outcome = await dispatch_command(fake, args)  # type: ignore[arg-type]

    assert outcome.exit_code == 0
    assert outcome.payload == {
        "directory": str(root),
        "dry_run": True,
        "plan": {
            "new": [str(new_pdf), str(new_md)],
            "present": [str(present_pdf)],
            "conflicts": [{"name": "dup.pdf", "files": [str(dup_a), str(dup_b)]}],
            "unsupported": [str(unsupported)],
            "server_only": ["gone.pdf", "server2.pdf"],
        },
        "results": [],
    }
    assert [call[0] for call in fake.calls] == [
        "get_supported_file_types",
        "list_documents",
        "list_documents",
    ]
    assert [call[2] for call in fake.calls[1:]] == [
        {
            "page": 1,
            "page_size": 200,
            "sort_field": "file_path",
            "sort_direction": "asc",
        },
        {
            "page": 2,
            "page_size": 200,
            "sort_field": "file_path",
            "sort_direction": "asc",
        },
    ]


async def test_cli_documents_sync_uploads_only_new_and_reports_failures(tmp_path: Path):
    root = tmp_path / "kb"
    (root / "sub").mkdir(parents=True)
    (root / "a").mkdir()
    (root / "b").mkdir()
    present = root / "present.pdf"
    new1 = root / "new1.pdf"
    bad = root / "sub" / "bad.pdf"
    dup_a = root / "a" / "dup.pdf"
    dup_b = root / "b" / "dup.pdf"
    for path in (present, new1, bad, dup_a, dup_b):
        path.write_bytes(b"data")

    fake = _RecordingClient()
    fake.document_pages = [
        {
            "documents": [{"file_path": "present.pdf"}],
            "pagination": {"page": 1, "has_next": False},
        }
    ]
    fake.upload_errors["bad.pdf"] = LightRAGAPIError(
        409, "already exists", "/documents/upload"
    )
    args = build_parser().parse_args(["documents", "sync", str(root)])
    outcome = await dispatch_command(fake, args)  # type: ignore[arg-type]

    assert outcome.exit_code == 1
    assert outcome.payload["plan"]["new"] == [str(new1), str(bad)]
    assert outcome.payload["plan"]["present"] == [str(present)]
    assert outcome.payload["plan"]["conflicts"] == [
        {"name": "dup.pdf", "files": [str(dup_a), str(dup_b)]}
    ]
    results = outcome.payload["results"]
    assert [entry["file"] for entry in results] == [str(new1), str(bad)]
    assert results[0] == {
        "file": str(new1),
        "response": {"status": "success", "track_id": "up-new1.pdf"},
    }
    assert results[1]["file"] == str(bad)
    assert "already exists" in results[1]["error"]
    assert "response" not in results[1]
    uploaded = [call[1][0].name for call in fake.calls if call[0] == "upload_file"]
    assert uploaded == ["new1.pdf", "bad.pdf"]


@pytest.mark.parametrize(
    "documents,wait_flags,expected_exit,expected_finished,expected_sleeps",
    [
        (
            [{"id": "d1", "file_path": "a.pdf", "status": "processed"}],
            [],
            0,
            True,
            [],
        ),
        (
            [
                {
                    "id": "d1",
                    "file_path": "a.pdf",
                    "status": "failed",
                    "error_msg": "boom",
                }
            ],
            [],
            1,
            True,
            [],
        ),
        (
            [{"id": "d1", "file_path": "a.pdf", "status": "processing"}],
            ["--wait-timeout", "5", "--interval", "3"],
            3,
            False,
            [3],
        ),
    ],
)
async def test_cli_documents_sync_wait_polls_track_until_finished_or_timeout(
    tmp_path: Path,
    documents: list[dict[str, Any]],
    wait_flags: list[str],
    expected_exit: int,
    expected_finished: bool,
    expected_sleeps: list[float],
):
    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.pdf").write_bytes(b"a")
    summary: dict[str, int] = {}
    for doc in documents:
        status = doc["status"]
        summary[status] = summary.get(status, 0) + 1
    raw = {
        "track_id": "up-a.pdf",
        "status_summary": summary,
        "documents": documents,
    }
    fake = _RecordingClient()
    fake.document_pages = [{"documents": [], "pagination": {"has_next": False}}]
    fake.track_states_by_id["up-a.pdf"] = [raw]
    now = [0.0]
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    err = io.StringIO()
    args = build_parser().parse_args(
        ["documents", "sync", str(root), "--wait", *wait_flags]
    )
    outcome = await dispatch_command(
        fake,  # type: ignore[arg-type]
        args,
        stderr=err,
        sleep=fake_sleep,
        clock=lambda: now[0],
    )

    assert outcome.exit_code == expected_exit
    assert slept == expected_sleeps
    result = outcome.payload["results"][0]
    assert result["response"] == {"status": "success", "track_id": "up-a.pdf"}
    assert result["track"] == views.track_view(raw)
    assert result["track"]["finished"] is expected_finished
    polls = [call for call in fake.calls if call[0] == "get_track_status"]
    assert len(polls) == len(expected_sleeps) + 1
    assert all(call[1] == ("up-a.pdf",) for call in polls)
    assert "lightrag: track up-a.pdf:" in err.getvalue()
    if expected_exit == 3:
        assert "gave up waiting" in err.getvalue()
    else:
        assert "gave up waiting" not in err.getvalue()


async def test_cli_documents_sync_wait_polls_every_upload_track(tmp_path: Path):
    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.pdf").write_bytes(b"a")
    (root / "b.pdf").write_bytes(b"b")
    raw_a = {
        "track_id": "up-a.pdf",
        "status_summary": {"processed": 1},
        "documents": [{"id": "d1", "file_path": "a.pdf", "status": "processed"}],
    }
    raw_b = {
        "track_id": "up-b.pdf",
        "status_summary": {"processed": 1},
        "documents": [{"id": "d2", "file_path": "b.pdf", "status": "processed"}],
    }
    fake = _RecordingClient()
    fake.document_pages = [{"documents": [], "pagination": {"has_next": False}}]
    fake.track_states_by_id["up-a.pdf"] = [raw_a]
    fake.track_states_by_id["up-b.pdf"] = [raw_b]
    args = build_parser().parse_args(["documents", "sync", str(root), "--wait"])
    outcome = await dispatch_command(
        fake,  # type: ignore[arg-type]
        args,
        stderr=io.StringIO(),
    )

    assert outcome.exit_code == 0
    assert [entry["track"] for entry in outcome.payload["results"]] == [
        views.track_view(raw_a),
        views.track_view(raw_b),
    ]
    polls = [call[1] for call in fake.calls if call[0] == "get_track_status"]
    assert polls == [("up-a.pdf",), ("up-b.pdf",)]


@pytest.mark.parametrize("extension", [".pdf", ".PDF"])
async def test_cli_documents_sync_extension_filter_is_case_insensitive(
    tmp_path: Path, extension: str
):
    root = tmp_path / "kb"
    root.mkdir()
    report = root / "REPORT.PDF"
    report.write_bytes(b"data")
    fake = _RecordingClient()
    fake.supported_extensions = [extension]
    fake.document_pages = [{"documents": [], "pagination": {"has_next": False}}]
    args = build_parser().parse_args(["documents", "sync", str(root), "--dry-run"])
    outcome = await dispatch_command(fake, args)  # type: ignore[arg-type]

    assert outcome.exit_code == 0
    assert outcome.payload["plan"]["new"] == [str(report)]
    assert outcome.payload["plan"]["unsupported"] == []


async def test_cli_documents_sync_wait_timeout_keeps_track_field_on_all_uploads(
    tmp_path: Path,
):
    root = tmp_path / "kb"
    root.mkdir()
    (root / "a.pdf").write_bytes(b"a")
    (root / "b.pdf").write_bytes(b"b")
    busy = {
        "track_id": "up-a.pdf",
        "status_summary": {"processing": 1},
        "documents": [{"id": "d1", "file_path": "a.pdf", "status": "processing"}],
    }
    fake = _RecordingClient()
    fake.document_pages = [{"documents": [], "pagination": {"has_next": False}}]
    fake.track_states_by_id["up-a.pdf"] = [busy]
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    args = build_parser().parse_args(
        [
            "documents",
            "sync",
            str(root),
            "--wait",
            "--wait-timeout",
            "5",
            "--interval",
            "3",
        ]
    )
    outcome = await dispatch_command(
        fake,  # type: ignore[arg-type]
        args,
        stderr=io.StringIO(),
        sleep=fake_sleep,
        clock=lambda: now[0],
    )

    assert outcome.exit_code == 3
    results = outcome.payload["results"]
    assert [entry["file"] for entry in results] == [
        str(root / "a.pdf"),
        str(root / "b.pdf"),
    ]
    assert results[0]["track"] == views.track_view(busy)
    assert results[0]["track"]["finished"] is False
    assert results[1]["track"] is None
    polls = [call[1] for call in fake.calls if call[0] == "get_track_status"]
    assert polls == [("up-a.pdf",), ("up-a.pdf",)]


async def test_cli_documents_sync_duplicate_basename_present_when_server_holds_it(
    tmp_path: Path,
):
    root = tmp_path / "kb"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    dup_a = root / "a" / "dup.pdf"
    dup_b = root / "b" / "dup.pdf"
    dup_a.write_bytes(b"a")
    dup_b.write_bytes(b"b")
    fake = _RecordingClient()
    fake.document_pages = [
        {"documents": [{"file_path": "dup.pdf"}], "pagination": {"has_next": False}}
    ]
    args = build_parser().parse_args(["documents", "sync", str(root)])
    outcome = await dispatch_command(fake, args)  # type: ignore[arg-type]

    assert outcome.exit_code == 0
    assert outcome.payload["plan"]["present"] == [str(dup_a), str(dup_b)]
    assert outcome.payload["plan"]["conflicts"] == []
    assert outcome.payload["plan"]["new"] == []
    assert outcome.payload["results"] == []
    assert [call for call in fake.calls if call[0] == "upload_file"] == []


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_main_documents_sync_rejects_bad_directory_exit_2_before_network(
    tmp_path: Path, kind: str, capsys: pytest.CaptureFixture[str]
):
    target = tmp_path / ("missing" if kind == "missing" else "a.txt")
    if kind == "file":
        target.write_bytes(b"x")
    code = main(["documents", "sync", str(target)], env={})
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "lightrag error:" in captured.err
    expected = "Directory not found" if kind == "missing" else "not a directory"
    assert expected in captured.err


@pytest.mark.parametrize(
    "argv_tail,match",
    [
        (["--interval", "2"], "need --wait"),
        (["--wait-timeout", "2"], "need --wait"),
        (["--wait", "--dry-run"], "--wait"),
        (["--wait", "--interval", "0"], "--interval"),
    ],
)
async def test_cli_documents_sync_wait_and_dry_run_flags_checked_before_sending(
    tmp_path: Path, argv_tail: list[str], match: str
):
    root = tmp_path / "kb"
    root.mkdir()
    fake = _RecordingClient()
    args = build_parser().parse_args(["documents", "sync", str(root), *argv_tail])
    with pytest.raises(LightRAGValidationError, match=match):
        await dispatch_command(fake, args)  # type: ignore[arg-type]
    assert fake.calls == []


async def test_main_documents_sync_prints_one_json_document_without_uploads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    root = tmp_path / "kb"
    root.mkdir()
    (root / "new.pdf").write_bytes(b"new")
    (root / "present.pdf").write_bytes(b"present")
    upload_calls: list[str] = []

    async def handle_types(_request: web.Request) -> web.Response:
        return web.json_response({"supported_extensions": [".pdf"], "engines": {}})

    async def handle_paginated(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "documents": [{"id": "d1", "file_path": "present.pdf"}],
                "pagination": {
                    "page": 1,
                    "page_size": 200,
                    "total_count": 1,
                    "total_pages": 1,
                    "has_next": False,
                    "has_prev": False,
                },
                "status_counts": {"processed": 1},
            }
        )

    async def handle_upload(_request: web.Request) -> web.Response:
        upload_calls.append("upload")
        return web.json_response({"status": "success", "track_id": "t-1"})

    app = web.Application()
    app.router.add_get("/documents/supported_file_types", handle_types)
    app.router.add_post("/documents/paginated", handle_paginated)
    app.router.add_post("/documents/upload", handle_upload)

    async with TestServer(app) as server:
        url = f"http://{server.host}:{server.port}"
        code = await asyncio.to_thread(
            main,
            [
                "--url",
                url,
                "--compact",
                "documents",
                "sync",
                str(root),
                "--dry-run",
            ],
            env={},
        )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    assert len(captured.out.splitlines()) == 1
    payload = json.loads(captured.out)
    assert payload == {
        "directory": str(root),
        "dry_run": True,
        "plan": {
            "new": [str(root / "new.pdf")],
            "present": [str(root / "present.pdf")],
            "conflicts": [],
            "unsupported": [],
            "server_only": [],
        },
        "results": [],
    }
    assert upload_calls == []


async def test_main_documents_sync_upload_failure_exits_1_and_prints_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    root = tmp_path / "kb"
    root.mkdir()
    (root / "new.pdf").write_bytes(b"new")

    async def handle_types(_request: web.Request) -> web.Response:
        return web.json_response({"supported_extensions": [".pdf"], "engines": {}})

    async def handle_paginated(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "documents": [],
                "pagination": {"page": 1, "has_next": False},
                "status_counts": {},
            }
        )

    async def handle_upload(_request: web.Request) -> web.Response:
        return web.json_response(
            {"detail": "Document storage already contains new.pdf"}, status=409
        )

    app = web.Application()
    app.router.add_get("/documents/supported_file_types", handle_types)
    app.router.add_post("/documents/paginated", handle_paginated)
    app.router.add_post("/documents/upload", handle_upload)

    async with TestServer(app) as server:
        url = f"http://{server.host}:{server.port}"
        code = await asyncio.to_thread(
            main,
            ["--url", url, "--compact", "documents", "sync", str(root)],
            env={},
        )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["plan"]["new"] == [str(root / "new.pdf")]
    assert len(payload["results"]) == 1
    assert payload["results"][0]["file"] == str(root / "new.pdf")
    assert "Document storage already contains new.pdf" in payload["results"][0]["error"]
    assert "response" not in payload["results"][0]


def test_resolve_client_config_precedence_and_errors():
    parser = build_parser()
    env = {
        "LIGHTRAG_URL": "http://env-host:9621",
        "LIGHTRAG_API_KEY": "env-key",
        "LIGHTRAG_TIMEOUT": "35",
    }
    cfg = resolve_client_config(parser.parse_args(["status"]), env=env)
    assert cfg.base_url == "http://env-host:9621"
    assert cfg.api_key == "env-key"
    assert cfg.timeout_seconds == 35.0

    overridden = resolve_client_config(
        parser.parse_args(
            [
                "--url",
                "https://cli:8443/rag/",
                "--api-key",
                "cli-key",
                "--timeout",
                "10",
                "status",
            ]
        ),
        env=env,
    )
    assert overridden.base_url == "https://cli:8443/rag"
    assert overridden.api_key == "cli-key"
    assert overridden.timeout_seconds == 10.0

    # An explicitly empty --url is rejected, not replaced by LIGHTRAG_URL.
    with pytest.raises(LightRAGConfigError, match="base_url"):
        resolve_client_config(parser.parse_args(["--url", "", "status"]), env=env)

    with pytest.raises(LightRAGConfigError, match="LIGHTRAG_TIMEOUT"):
        resolve_client_config(
            parser.parse_args(["status"]), env={"LIGHTRAG_TIMEOUT": "not-a-number"}
        )


@pytest.mark.parametrize(
    "encoding,expected",
    [
        ("utf-8", '{"labels":["café 报告"]}'),
        # cp1252 can encode "é" but not the CJK: both are escaped, so the
        # bytes stay valid UTF-8 for a JSON consumer reading the pipe.
        ("cp1252", '{"labels":["caf\\u00e9 \\u62a5\\u544a"]}'),
    ],
)
def test_emit_json_survives_a_narrow_stdout_encoding(monkeypatch, encoding, expected):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    monkeypatch.setattr("sys.stdout", stream)
    _emit_json({"labels": ["café 报告"]}, compact=True)
    stream.flush()
    out = raw.getvalue().decode("utf-8")
    assert out == expected + "\n"
    assert json.loads(out) == {"labels": ["café 报告"]}


async def test_main_end_to_end_compact_json_and_api_error(capsys):
    async def handle_labels(_request: web.Request) -> web.Response:
        return web.json_response(["Alpha", "Beta"])

    async def handle_fail(_request: web.Request) -> web.Response:
        return web.json_response({"detail": "Unauthorized"}, status=401)

    app = web.Application()
    app.router.add_get("/graph/label/search", handle_labels)
    app.router.add_get("/health", handle_fail)

    async with TestServer(app) as server:
        url = f"http://{server.host}:{server.port}"

        ok_code = await asyncio.to_thread(
            main, ["--url", url, "--compact", "graph", "search", "Al"], env={}
        )
        ok_out = capsys.readouterr()
        assert ok_code == 0
        assert ok_out.err == ""
        assert "\n" not in ok_out.out.strip()
        assert json.loads(ok_out.out) == {
            "query": "Al",
            "count": 2,
            "labels": ["Alpha", "Beta"],
        }

        err_code = await asyncio.to_thread(main, ["--url", url, "status"], env={})
        err_out = capsys.readouterr()
        assert err_code == 1
        assert err_out.out == ""
        assert "Unauthorized" in err_out.err

    with pytest.raises(SystemExit) as version_exit:
        main(["--version"], env={})
    assert version_exit.value.code == 0
    assert capsys.readouterr().out == f"lightrag-cli {lightrag_cli.__version__}\n"

    # The server rejects text without a source: the flag is required.
    with pytest.raises(SystemExit) as missing_source:
        main(["documents", "insert-text", "hello"], env={})
    assert missing_source.value.code == 2
    assert "--file-source" in capsys.readouterr().err

    # Config / input validation error -> exit 2, stderr message, empty stdout.
    bad_code = main(["--url", "ftp://bad", "status"], env={})
    bad_out = capsys.readouterr()
    assert bad_code == 2
    assert bad_out.out == ""
    assert "lightrag error:" in bad_out.err
