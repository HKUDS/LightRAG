"""Offline tests for ``lightrag_cli.client`` against an in-process HTTP server."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

import lightrag_cli
from lightrag_cli.client import (
    LightRAGAPIError,
    LightRAGClient,
    LightRAGClientConfig,
    LightRAGConfigError,
    LightRAGConnectionError,
    LightRAGValidationError,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"base_url": ""}, "non-empty"),
        ({"base_url": "ftp://localhost:9621"}, "http or https"),
        ({"base_url": "http://"}, "host"),
        ({"base_url": "http://user:pass@localhost:9621"}, "credentials"),
        ({"base_url": "http://localhost:9621?a=1"}, "query string"),
        ({"base_url": "http://localhost:9621/api?"}, "query string"),
        ({"base_url": "http://localhost:9621/api#"}, "fragment"),
        ({"base_url": "http://localhost:9621/has space"}, "whitespace"),
        ({"base_url": "http://[::1"}, "not a valid URL"),
        ({"base_url": "http://localhost:99999"}, "not a valid URL"),
        ({"timeout_seconds": 0}, "finite positive"),
        ({"timeout_seconds": -3}, "finite positive"),
        ({"timeout_seconds": float("nan")}, "finite positive"),
        ({"timeout_seconds": True}, "finite positive"),
        ({"api_key": 123}, "string"),
    ],
)
def test_client_config_rejects_invalid_values(kwargs: dict[str, Any], match: str):
    with pytest.raises(LightRAGConfigError, match=match):
        LightRAGClientConfig(**kwargs)


def test_client_config_normalizes_and_hides_api_key():
    cfg = LightRAGClientConfig(
        base_url="http://127.0.0.1:9621/prefix%3F%23/",
        api_key="  secret-key-xyz  ",
        timeout_seconds=45,
    )
    assert cfg.base_url == "http://127.0.0.1:9621/prefix%3F%23"
    assert cfg.api_key == "secret-key-xyz"
    assert cfg.timeout_seconds == 45.0
    assert "secret-key-xyz" not in repr(cfg)


@pytest.mark.parametrize(
    "method_name,call_args,call_kwargs,expected_http,expected_path,expected_query,expected_body",
    [
        (
            "query",
            ("What is LightRAG?",),
            {},
            "POST",
            "/api/query",
            {},
            {"query": "What is LightRAG?", "mode": "mix"},
        ),
        (
            "query",
            ("Explain the chart",),
            {"mode": "naive", "doc_ids": (" doc-a ", "doc-b")},
            "POST",
            "/api/query",
            {},
            {
                "query": "Explain the chart",
                "mode": "naive",
                "doc_ids": [" doc-a ", "doc-b"],
            },
        ),
        (
            "query",
            ("Explain graph indexing",),
            {
                "mode": "local",
                "top_k": 17,
                "chunk_top_k": 9,
                "response_type": "  Bullet Points\n",
                "hl_keywords": [" indexing"],
                "ll_keywords": ["LightRAG\t"],
                "user_prompt": "  Be concise  ",
                "enable_rerank": False,
                "include_references": False,
                "include_chunk_content": True,
                "max_total_tokens": 4096,
            },
            "POST",
            "/api/query",
            {},
            {
                "query": "Explain graph indexing",
                "mode": "local",
                "top_k": 17,
                "chunk_top_k": 9,
                "response_type": "  Bullet Points\n",
                "hl_keywords": [" indexing"],
                "ll_keywords": ["LightRAG\t"],
                "user_prompt": "  Be concise  ",
                "enable_rerank": False,
                "include_references": False,
                "include_chunk_content": True,
                "max_total_tokens": 4096,
            },
        ),
        (
            "retrieve",
            ("graph context",),
            {},
            "POST",
            "/api/query/data",
            {},
            {"query": "graph context", "mode": "mix"},
        ),
        (
            "retrieve",
            ("Cite sources",),
            # The REST limit applies before deduplication. Exactly 1,000 IDs fit.
            {"mode": "naive", "doc_ids": ["报告/2026,12", "doc#1"] * 500},
            "POST",
            "/api/query/data",
            {},
            {
                "query": "Cite sources",
                "mode": "naive",
                "doc_ids": ["报告/2026,12", "doc#1"] * 500,
            },
        ),
        (
            "retrieve",
            ("graph context",),
            {
                "mode": "hybrid",
                "top_k": 13,
                "chunk_top_k": 7,
                "hl_keywords": ["RAG "],
                "ll_keywords": ["Neo4j"],
                "enable_rerank": True,
                "max_entity_tokens": 1200,
                "max_relation_tokens": 1500,
                "max_total_tokens": 5000,
            },
            "POST",
            "/api/query/data",
            {},
            {
                "query": "graph context",
                "mode": "hybrid",
                "top_k": 13,
                "chunk_top_k": 7,
                "hl_keywords": ["RAG "],
                "ll_keywords": ["Neo4j"],
                "enable_rerank": True,
                "max_entity_tokens": 1200,
                "max_relation_tokens": 1500,
                "max_total_tokens": 5000,
            },
        ),
        (
            "search_graph_labels",
            ("Light",),
            {},
            "GET",
            "/api/graph/label/search",
            {"q": "Light", "limit": "20"},
            None,
        ),
        (
            "search_graph_labels",
            ("Light",),
            {"limit": 7},
            "GET",
            "/api/graph/label/search",
            {"q": "Light", "limit": "7"},
            None,
        ),
        (
            "get_supported_file_types",
            (),
            {},
            "GET",
            "/api/documents/supported_file_types",
            {},
            None,
        ),
        (
            "get_knowledge_graph",
            ("LightRAG",),
            {},
            "GET",
            "/api/graphs",
            {"label": "LightRAG", "max_depth": "2", "max_nodes": "100"},
            None,
        ),
        (
            "get_knowledge_graph",
            ("LightRAG",),
            {"max_depth": 12, "max_nodes": 5000},
            "GET",
            "/api/graphs",
            {"label": "LightRAG", "max_depth": "12", "max_nodes": "5000"},
            None,
        ),
        (
            "list_documents",
            (),
            {},
            "POST",
            "/api/documents/paginated",
            {},
            {
                "page": 1,
                "page_size": 20,
                "sort_field": "updated_at",
                "sort_direction": "desc",
            },
        ),
        (
            "list_documents",
            (),
            {
                "page": 3,
                "page_size": 35,
                "status_filters": ["parsing", "analyzing", "deleting"],
                "sort_field": "file_path",
                "sort_direction": "asc",
            },
            "POST",
            "/api/documents/paginated",
            {},
            {
                "page": 3,
                "page_size": 35,
                "status_filters": ["parsing", "analyzing", "deleting"],
                "sort_field": "file_path",
                "sort_direction": "asc",
            },
        ),
        (
            "insert_text",
            ("Hello knowledge base",),
            {"file_source": "notes.md"},
            "POST",
            "/api/documents/text",
            {},
            {"text": "Hello knowledge base", "file_source": "notes.md"},
        ),
        (
            "delete_documents",
            (["receipt-17", " receipt-17 "],),
            {"delete_llm_cache": True},
            "DELETE",
            "/api/documents/delete_document",
            {},
            {
                "doc_ids": ["receipt-17", " receipt-17 "],
                "delete_file": False,
                "delete_llm_cache": True,
            },
        ),
        (
            "delete_documents",
            (["doc-3"],),
            {"delete_file": True},
            "DELETE",
            "/api/documents/delete_document",
            {},
            {"doc_ids": ["doc-3"], "delete_file": True, "delete_llm_cache": False},
        ),
        ("clear_documents", (), {}, "DELETE", "/api/documents", {}, None),
        (
            "clear_documents",
            (),
            {"delete_parsed_files": True},
            "DELETE",
            "/api/documents",
            {"delete_parsed_files": "true"},
            None,
        ),
    ],
)
async def test_client_forwards_exact_payloads_and_headers(
    method_name: str,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    expected_http: str,
    expected_path: str,
    expected_query: dict[str, str],
    expected_body: dict[str, Any] | None,
):
    recorded: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else None
        recorded.append(
            {
                "method": request.method,
                "path": request.path,
                "query": dict(request.query),
                "body": body,
                "api_key": request.headers.get("X-API-Key"),
                "workspace": request.headers.get("LIGHTRAG-WORKSPACE"),
                "user_agent": request.headers.get("User-Agent"),
            }
        )
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_route("*", "/api/{tail:.*}", handler)

    async with TestServer(app) as server:
        cfg = LightRAGClientConfig(
            base_url=f"http://{server.host}:{server.port}/api",
            api_key="key-789",
        )
        async with LightRAGClient(cfg) as client:
            fn = getattr(client, method_name)
            assert await fn(*call_args, **call_kwargs) == {"ok": True}

    assert len(recorded) == 1
    req = recorded[0]
    assert req["method"] == expected_http
    assert req["path"] == expected_path
    assert req["query"] == expected_query
    assert req["body"] == expected_body
    assert req["api_key"] == "key-789"
    assert req["workspace"] is None
    assert req["user_agent"] == f"lightrag-cli/{lightrag_cli.__version__}"


async def test_client_upload_file_track_status_and_status_aggregation(tmp_path: Path):
    # A space, a parser hint and non-ASCII: the server takes the multipart
    # filename verbatim (no percent-decoding), so it must arrive unquoted.
    sample = tmp_path / "notes [native] 报告.md"
    sample.write_bytes(b"# LightRAG\nGraph retrieval notes.\n")

    uploaded: list[dict[str, Any]] = []
    track_calls: list[dict[str, Any]] = []

    async def handle_upload(request: web.Request) -> web.Response:
        reader = await request.multipart()
        field = await reader.next()
        assert field is not None
        uploaded.append(
            {
                "name": field.name,
                "filename": field.filename,
                "disposition": field.headers["Content-Disposition"],
                "data": await field.read(),
                "api_key": request.headers.get("X-API-Key"),
            }
        )
        return web.json_response(
            {"status": "success", "message": "queued", "track_id": "up-1"}
        )

    async def handle_track(request: web.Request) -> web.Response:
        track_calls.append({"raw_path": request.raw_path, "query": dict(request.query)})
        return web.json_response({"track_id": request.match_info["track_id"]})

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "healthy"})

    async def handle_counts(_request: web.Request) -> web.Response:
        return web.json_response({"status_counts": {"processed": 4, "parsing": 1}})

    async def handle_pipeline(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "busy": True,
                "job_name": "indexing",
                "docs": 5,
                "cur_batch": 1,
                "batchs": 2,
                "latest_message": "parsing",
                "history_messages": ["kept"],
            }
        )

    app = web.Application()
    app.router.add_post("/documents/upload", handle_upload)
    app.router.add_get("/documents/track_status/{track_id:.*}", handle_track)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/documents/status_counts", handle_counts)
    app.router.add_get("/documents/pipeline_status", handle_pipeline)

    async with TestServer(app) as server:
        cfg = LightRAGClientConfig(
            base_url=f"http://{server.host}:{server.port}",
            api_key="upload-key",
        )
        async with LightRAGClient(cfg) as client:
            resp = await client.upload_file(sample)
            assert resp == {
                "status": "success",
                "message": "queued",
                "track_id": "up-1",
            }

            track = await client.get_track_status("job/1 2?x=3")
            assert track["track_id"] == "job/1 2?x=3"

            # The three responses come back unchanged; summarizing them is
            # the job of lightrag_cli.views.
            summary = await client.status()
            assert summary == {
                "health": {"status": "healthy"},
                "status_counts": {"status_counts": {"processed": 4, "parsing": 1}},
                "pipeline": {
                    "busy": True,
                    "job_name": "indexing",
                    "docs": 5,
                    "cur_batch": 1,
                    "batchs": 2,
                    "latest_message": "parsing",
                    "history_messages": ["kept"],
                },
            }

    assert uploaded == [
        {
            "name": "file",
            "filename": "notes [native] 报告.md",
            "disposition": 'form-data; name="file"; filename="notes [native] 报告.md"',
            "data": b"# LightRAG\nGraph retrieval notes.\n",
            "api_key": "upload-key",
        }
    ]
    assert "job%2F1%202%3F" in track_calls[0]["raw_path"]
    assert track_calls[0]["query"] == {}


@pytest.mark.parametrize(
    "method_name,call_args,call_kwargs,match",
    [
        ("query", ("   ",), {}, "'query'"),
        ("query", ("hi",), {"mode": "bogus"}, "'mode'"),
        ("query", ("hi",), {"top_k": True}, "'top_k'"),
        ("query", ("hi",), {"doc_ids": ["doc-a"]}, "naive"),
        ("retrieve", ("hi",), {"mode": "hybrid", "doc_ids": ["doc-a"]}, "naive"),
        ("query", ("hi",), {"mode": "naive", "doc_ids": []}, "doc_ids"),
        ("retrieve", ("hi",), {"mode": "naive", "doc_ids": "doc-a"}, "doc_ids"),
        ("query", ("hi",), {"mode": "naive", "doc_ids": ["a", " "]}, "doc_ids"),
        ("retrieve", ("hi",), {"mode": "naive", "doc_ids": ["d"] * 1001}, "1000"),
        ("query", ("Explain indexing",), {"response_type": " \t\n"}, "'response_type'"),
        ("retrieve", ("hi",), {"mode": "bypass"}, "'mode'"),
        ("search_graph_labels", ("a",), {"limit": "20"}, "'limit'"),
        ("get_knowledge_graph", ("a",), {"max_depth": False}, "'max_depth'"),
        ("list_documents", (), {"page_size": True}, "'page_size'"),
        ("list_documents", (), {"status_filters": ["preprocessed"]}, "status_filters"),
        ("list_documents", (), {"sort_field": "bad"}, "'sort_field'"),
        ("insert_text", ("",), {"file_source": "a.md"}, "'text'"),
        ("insert_text", ("hi",), {"file_source": " "}, "'file_source'"),
        ("delete_documents", ([],), {}, "doc_ids"),
        ("delete_documents", ("doc-1",), {}, "doc_ids"),
        ("delete_documents", (["doc-1", " "],), {}, "'doc_id'"),
        ("delete_documents", (["doc-1"],), {"delete_file": "false"}, "'delete_file'"),
        (
            "delete_documents",
            (["doc-1"],),
            {"delete_llm_cache": 1},
            "'delete_llm_cache'",
        ),
        (
            "clear_documents",
            (),
            {"delete_parsed_files": "false"},
            "'delete_parsed_files'",
        ),
        ("clear_documents", (), {"clear_llm_cache": None}, "'clear_llm_cache'"),
        ("clear_documents", (), {"timeout_seconds": 0}, "timeout_seconds"),
    ],
)
async def test_client_validation_fails_before_http_request(
    method_name: str,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    match: str,
):
    called: list[str] = []

    class _NeverSession:
        closed = False

        def request(self, *args: Any, **kwargs: Any) -> Any:
            called.append("request")
            raise AssertionError("HTTP session must not be invoked on invalid input")

    client = LightRAGClient(LightRAGClientConfig(), session=_NeverSession())  # type: ignore[arg-type]
    with pytest.raises(LightRAGValidationError, match=match):
        await getattr(client, method_name)(*call_args, **call_kwargs)
    assert called == []


async def test_upload_file_rejects_missing_directory_or_unreadable_path(
    tmp_path: Path, monkeypatch
):
    client = LightRAGClient(LightRAGClientConfig())
    with pytest.raises(LightRAGValidationError, match="File not found"):
        await client.upload_file(tmp_path / "missing.pdf")
    with pytest.raises(LightRAGValidationError, match="regular file"):
        await client.upload_file(tmp_path)

    # An existing file that cannot be opened is a local input error, not an
    # OSError traceback (chmod is not used: it does not bind root).
    locked = tmp_path / "locked.pdf"
    locked.write_bytes(b"x")

    def _deny(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "open", _deny)
    with pytest.raises(LightRAGValidationError, match="Cannot open file"):
        await client.upload_file(locked)

    # Before Python 3.13, Path.exists() raises PermissionError under an
    # unreadable directory instead of returning False.
    monkeypatch.setattr(Path, "exists", _deny)
    with pytest.raises(LightRAGValidationError, match="Cannot access"):
        await client.upload_file(locked)


async def test_status_failure_drains_other_requests(monkeypatch):
    client = LightRAGClient(LightRAGClientConfig())
    ready = asyncio.Event()
    release = asyncio.Event()
    pending: set[str] = set()

    async def request(method, path):
        if path == "/health":
            await ready.wait()
            raise LightRAGAPIError(503, "maintenance", path)
        pending.add(path)
        if len(pending) == 2:
            ready.set()
        try:
            await release.wait()
        finally:
            pending.remove(path)

    monkeypatch.setattr(client, "_request", request)
    try:
        async with asyncio.timeout(5):
            with pytest.raises(LightRAGAPIError, match="maintenance"):
                await client.status()
        assert not pending
    finally:
        release.set()


async def test_client_maps_http_and_timeout_errors_and_respects_external_session():
    async def handle_401(_request: web.Request) -> web.Response:
        return web.json_response({"detail": "Invalid API Key"}, status=401)

    async def handle_422(_request: web.Request) -> web.Response:
        return web.json_response(
            {"detail": [{"loc": ["body", "query"], "msg": "Field required"}]},
            status=422,
        )

    async def handle_bad_json(_request: web.Request) -> web.Response:
        return web.Response(text="not-json", status=200, content_type="text/plain")

    async def handle_empty(_request: web.Request) -> web.Response:
        return web.Response(status=200)

    async def handle_bad_gateway(_request: web.Request) -> web.Response:
        return web.Response(status=502, body=b"upstream: caf\xe9")

    app = web.Application()
    app.router.add_get("/health", handle_401)
    app.router.add_post("/query", handle_422)
    app.router.add_post("/query/data", handle_empty)
    app.router.add_get("/documents/status_counts", handle_bad_json)
    app.router.add_get("/documents/pipeline_status", handle_bad_gateway)

    async with TestServer(app) as server:
        cfg = LightRAGClientConfig(
            base_url=f"http://{server.host}:{server.port}",
            api_key="super-secret-key",
        )
        async with LightRAGClient(cfg) as client:
            with pytest.raises(LightRAGAPIError) as exc_401:
                await client.health()
            assert exc_401.value.status == 401
            assert "Invalid API Key" in exc_401.value.detail
            assert "super-secret-key" not in str(exc_401.value)

            with pytest.raises(LightRAGAPIError, match="body.query: Field required"):
                await client.query("hello")

            with pytest.raises(LightRAGAPIError, match="expected JSON.*empty") as empty:
                await client.retrieve("hello")
            assert empty.value.status == 200
            assert empty.value.path == "/query/data"

            with pytest.raises(LightRAGAPIError) as gateway:
                await client.get_pipeline_status()
            assert gateway.value.status == 502
            assert gateway.value.path == "/documents/pipeline_status"
            assert gateway.value.detail == "upstream: caf\ufffd"

        async with aiohttp.ClientSession(raise_for_status=True) as external_session:
            async with LightRAGClient(cfg, session=external_session) as client:
                with pytest.raises(LightRAGAPIError) as exc_422:
                    await client.query("hello")
                assert exc_422.value.status == 422
                assert exc_422.value.path == "/query"
                assert exc_422.value.detail == "body.query: Field required"
            assert not external_session.closed
            with pytest.raises(aiohttp.ClientResponseError, match="401"):
                await external_session.get(server.make_url("/health"))

        checked_statuses: list[int] = []

        async def record_status(response: aiohttp.ClientResponse) -> None:
            checked_statuses.append(response.status)

        async with aiohttp.ClientSession(raise_for_status=record_status) as session:
            async with LightRAGClient(cfg, session=session) as client:
                with pytest.raises(LightRAGAPIError, match="expected JSON"):
                    await client.get_status_counts()
            assert checked_statuses == [200]

    limits: list[float | None] = []

    class _TimeoutSession:
        closed = False

        def request(self, *args: Any, **kwargs: Any) -> Any:
            limits.append(kwargs["timeout"].total)
            raise asyncio.TimeoutError

    timeout_client = LightRAGClient(
        LightRAGClientConfig(timeout_seconds=7),
        session=_TimeoutSession(),  # type: ignore[arg-type]
    )
    with pytest.raises(LightRAGConnectionError, match="timed out after 7s") as read:
        await timeout_client.get_pipeline_status()
    assert "outcome is unknown" not in str(read.value)
    # A write that timed out may still be running on the server.
    with pytest.raises(LightRAGConnectionError, match="outcome is unknown"):
        await timeout_client.delete_documents(["doc-1"])
    # A clear has no limit unless the caller sets one; the config's does not apply.
    with pytest.raises(LightRAGConnectionError, match="timed out;"):
        await timeout_client.clear_documents()
    with pytest.raises(LightRAGConnectionError, match="after 30s"):
        await timeout_client.clear_documents(timeout_seconds=30)
    assert limits == [7.0, 7.0, None, 30]
