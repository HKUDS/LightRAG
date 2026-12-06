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


class _RecordingClient:
    """Stub client recording exact method name and kwargs for CLI dispatch tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.upload_errors: dict[str, Exception] = {}

    async def status(self) -> dict[str, Any]:
        self.calls.append(("status", (), {}))
        return {"health": {"status": "healthy"}}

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
        return {"documents": []}

    async def get_track_status(self, track_id: str) -> dict[str, Any]:
        self.calls.append(("get_track_status", (track_id,), {}))
        return {"track_id": track_id}

    async def insert_text(self, text: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("insert_text", (text,), kwargs))
        return {"status": "success", "track_id": "t-1"}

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


async def test_cli_insert_text_stdin_and_multi_file_upload(tmp_path: Path):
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

    single_args = parser.parse_args(["documents", "upload", str(file_a)])
    single_outcome = await dispatch_command(fake, single_args)  # type: ignore[arg-type]
    assert single_outcome.exit_code == 0
    assert single_outcome.payload == {"status": "success", "track_id": "up-a.pdf"}

    multi_args = parser.parse_args(["documents", "upload", str(file_a), str(file_b)])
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

    with pytest.raises(LightRAGConfigError, match="LIGHTRAG_TIMEOUT"):
        resolve_client_config(
            parser.parse_args(["status"]), env={"LIGHTRAG_TIMEOUT": "not-a-number"}
        )


@pytest.mark.parametrize(
    "encoding,expected",
    [
        ("utf-8", '{"labels":["报告"]}'),
        ("cp1252", '{"labels":["\\u62a5\\u544a"]}'),
    ],
)
def test_emit_json_survives_a_narrow_stdout_encoding(monkeypatch, encoding, expected):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding=encoding, newline="\n")
    monkeypatch.setattr("sys.stdout", stream)
    _emit_json({"labels": ["报告"]}, compact=True)
    stream.flush()
    out = raw.getvalue().decode(encoding)
    assert out == expected + "\n"
    assert json.loads(out) == {"labels": ["报告"]}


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
