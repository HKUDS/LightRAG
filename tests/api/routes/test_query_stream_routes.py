"""
Verify the /query and /query/stream endpoint response types.

Ensures:
  - /query  → application/json  (no streaming, backward-compatible)
  - /query/stream → application/x-ndjson
"""

import asyncio
import json
import sys
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


pytestmark = pytest.mark.offline

_ENV_VARS_TO_ISOLATE = (
    "LLM_BINDING",
    "EMBEDDING_BINDING",
    "LLM_BINDING_HOST",
    "LLM_BINDING_API_KEY",
    "LLM_MODEL",
    "EMBEDDING_BINDING_HOST",
    "EMBEDDING_BINDING_API_KEY",
    "EMBEDDING_MODEL",
    "LIGHTRAG_API_PREFIX",
    "LIGHTRAG_KV_STORAGE",
    "LIGHTRAG_VECTOR_STORAGE",
    "LIGHTRAG_GRAPH_STORAGE",
    "LIGHTRAG_DOC_STATUS_STORAGE",
    "AUTH_ACCOUNTS",
    "TOKEN_SECRET",
    "WHITELIST_PATHS",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    for var in _ENV_VARS_TO_ISOLATE:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_BINDING", "ollama")
    monkeypatch.setenv("EMBEDDING_BINDING", "ollama")
    # Part of the minimal viable server config since create_app began
    # refusing to start without a named embedding model. The ollama
    # binding's own default, so no EMBEDDING_DIM is implied.
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3:latest")
    monkeypatch.setenv("AUTH_ACCOUNTS", "")
    monkeypatch.setenv("TOKEN_SECRET", "")
    monkeypatch.setenv("LIGHTRAG_API_KEY", "")

    # auth.py/utils_api.py derive module-level state from .env at import time.
    # If another test imported them first, make this route test explicitly open.
    auth_module = sys.modules.get("lightrag.api.auth")
    if auth_module is not None:
        monkeypatch.setattr(auth_module.auth_handler, "accounts", {}, raising=False)
    utils_api_module = sys.modules.get("lightrag.api.utils_api")
    if utils_api_module is not None:
        monkeypatch.setattr(utils_api_module, "auth_configured", False, raising=False)


def _build_client():
    original_argv = sys.argv.copy()
    try:
        sys.argv = ["lightrag-server"]
        from lightrag.api.config import parse_args
        from lightrag.api.lightrag_server import create_app

        args = parse_args()
        with patch("lightrag.api.lightrag_server.LightRAG") as mock_rag:
            mock_rag.return_value = MagicMock()
            return TestClient(create_app(args))
    finally:
        sys.argv = original_argv


class TestQueryRouteJsonOnly:
    """The /query endpoint must stay JSON-only to preserve backward compatibility."""

    def test_openapi_spec_declares_json_response(self):
        client = _build_client()
        response = client.get("/openapi.json")
        assert response.status_code == 200
        spec = response.json()

        paths = spec.get("paths", {})
        query_path = paths.get("/query", {})
        assert query_path, "/query must be in OpenAPI paths"

        post_op = query_path.get("post", {})
        responses = post_op.get("responses", {})
        ok_resp = responses.get("200", {})
        content = ok_resp.get("content", {})

        # The /query endpoint must declare application/json — NOT ndjson
        assert "application/json" in content, (
            "/query must declare application/json in OpenAPI spec"
        )
        assert "application/x-ndjson" not in content, (
            "/query must NOT declare application/x-ndjson — streaming belongs to /query/stream"
        )


class TestQueryDataOpenAPI:
    """The structured query schema must document optional date enrichment."""

    def test_chunk_schema_exposes_document_date_without_internal_linkage(self):
        client = _build_client()
        response = client.get("/openapi.json")
        assert response.status_code == 200

        content = response.json()["paths"]["/query/data"]["post"]["responses"]["200"][
            "content"
        ]["application/json"]
        chunk_schema = content["schema"]["properties"]["data"]["properties"]["chunks"][
            "items"
        ]
        properties = chunk_schema["properties"]

        assert properties["document_date"]["type"] == "string"
        assert "YYYY-MM-DD" in properties["document_date"]["description"]
        assert "document_date" not in chunk_schema.get("required", [])
        assert "full_doc_id" not in properties

        example_chunk = content["examples"]["naive_mode"]["value"]["data"]["chunks"][0]
        assert example_chunk["document_date"] == "2018-10-01"
        assert "full_doc_id" not in example_chunk


class TestQueryStreamRoute:
    """The /query/stream endpoint must serve application/x-ndjson."""

    def test_openapi_spec_declares_ndjson_response(self):
        client = _build_client()
        response = client.get("/openapi.json")
        assert response.status_code == 200
        spec = response.json()

        paths = spec.get("paths", {})
        stream_path = paths.get("/query/stream", {})
        assert stream_path, "/query/stream must be in OpenAPI paths"

        post_op = stream_path.get("post", {})
        responses = post_op.get("responses", {})
        ok_resp = responses.get("200", {})
        content = ok_resp.get("content", {})

        # The /query/stream endpoint must declare application/x-ndjson
        assert "application/x-ndjson" in content, (
            "/query/stream must declare application/x-ndjson in OpenAPI spec"
        )


class TestQueryStreamResponseContentType:
    """When the mock LLM returns a non-streaming result, /query/stream must
    still set the correct Content-Type header."""

    def test_stream_response_has_ndjson_content_type(self):
        """Even without a real LLM, the streaming response must carry the
        correct media type header."""

        original_argv = sys.argv.copy()
        try:
            sys.argv = ["lightrag-server"]
            from lightrag.api.config import parse_args
            from lightrag.api.lightrag_server import create_app

            args = parse_args()

            mock_rag = MagicMock()
            mock_result = {
                "llm_response": {
                    "is_streaming": False,
                    "content": "test response",
                },
                "data": {"references": []},
            }
            # Return a coroutine
            mock_rag.aquery_llm = MagicMock()

            async def _fake_aquery(*a, **kw):
                return mock_result

            mock_rag.aquery_llm.side_effect = _fake_aquery

            with patch("lightrag.api.lightrag_server.LightRAG", return_value=mock_rag):
                app = create_app(args)

            client = TestClient(app)
            response = client.post(
                "/query/stream",
                json={
                    "query": "test",
                    "mode": "mix",
                    "include_references": True,
                },
            )
            content_type = response.headers.get("content-type", "")
            assert "application/x-ndjson" in content_type, (
                f"/query/stream must return application/x-ndjson, got: {content_type}"
            )
        finally:
            sys.argv = original_argv


class TestQueryStreamProtocolOrder:
    """Verify NDJSON line ordering: references must be the first line when
    include_progress is False (default); progress lines may precede references
    only when include_progress=True."""

    @staticmethod
    def _build_client_with_mock(query_error: Exception | None = None):
        original_argv = sys.argv.copy()
        sys.argv = ["lightrag-server"]
        from lightrag.api.config import parse_args
        from lightrag.api.lightrag_server import create_app

        args = parse_args()

        mock_rag = MagicMock()
        mock_result = {
            "llm_response": {
                "is_streaming": False,
                "content": "test response",
            },
            "data": {"references": [{"reference_id": "1", "file_path": "/doc.pdf"}]},
        }

        async def _fake_aquery(*a, **kw):
            # If a progress_callback was passed, simulate one event.
            cb = kw.get("progress_callback")
            if cb:
                await cb("extracting_keywords")
            if query_error:
                raise query_error
            return mock_result

        mock_rag.aquery_llm = MagicMock(side_effect=_fake_aquery)

        with patch("lightrag.api.lightrag_server.LightRAG", return_value=mock_rag):
            app = create_app(args)

        client = TestClient(app)
        return client, original_argv

    @staticmethod
    def _parse_ndjson(body: str) -> list[dict]:
        lines = []
        for line in body.strip().split("\n"):
            line = line.strip()
            if line:
                lines.append(json.loads(line))
        return lines

    def test_references_first_without_progress(self):
        """Default (include_progress=False): references must be the first line."""
        client, original_argv = self._build_client_with_mock()
        try:
            response = client.post(
                "/query/stream",
                json={
                    "query": "test",
                    "mode": "mix",
                    "include_references": True,
                },
            )
            assert response.status_code == 200
            lines = self._parse_ndjson(response.text)
            assert len(lines) > 0
            # First line must be references, NOT progress
            assert "references" in lines[0], (
                f"Default stream must start with references, got: {lines[0]}"
            )
            # No progress lines should appear
            assert not any("progress" in item for item in lines), (
                "Default stream must not contain progress lines"
            )
            assert not any("response_time" in item for item in lines), (
                "Default stream must not contain timing metadata"
            )
        finally:
            sys.argv = original_argv

    def test_progress_precedes_references_when_opted_in(self):
        """include_progress=True: progress lines appear before references."""
        client, original_argv = self._build_client_with_mock()
        try:
            response = client.post(
                "/query/stream",
                json={
                    "query": "test",
                    "mode": "mix",
                    "include_references": True,
                    "include_progress": True,
                },
            )
            assert response.status_code == 200
            lines = self._parse_ndjson(response.text)
            assert len(lines) >= 2
            # First line should be a progress event
            assert "progress" in lines[0], (
                f"include_progress stream should start with progress, got: {lines[0]}"
            )
            # A references line must exist after progress
            ref_lines = [item for item in lines if "references" in item]
            assert len(ref_lines) > 0, "references line must be present"
            # The first progress line must come before the first references line
            first_progress_idx = next(
                i for i, item in enumerate(lines) if "progress" in item
            )
            first_ref_idx = next(
                i for i, item in enumerate(lines) if "references" in item
            )
            assert first_progress_idx < first_ref_idx, (
                "progress must precede references when include_progress=True"
            )
            assert "response_time" in lines[-1], (
                "include_progress stream must end with timing metadata"
            )
        finally:
            sys.argv = original_argv

    def test_progress_query_failure_emits_structured_error(self):
        """A background query failure must end with a valid NDJSON error line."""
        client, original_argv = self._build_client_with_mock(
            RuntimeError("query failed")
        )
        try:
            response = client.post(
                "/query/stream",
                json={
                    "query": "test",
                    "mode": "mix",
                    "include_progress": True,
                },
            )
            assert response.status_code == 200
            lines = self._parse_ndjson(response.text)
            assert set(lines[-1]) == {"error"}
            assert lines[-1]["error"].startswith("Internal server error (error_id: ")
            assert "query failed" not in response.text
            assert not any("response_time" in item for item in lines)
        finally:
            sys.argv = original_argv

    @pytest.mark.asyncio
    async def test_disconnect_awaits_background_query_cancellation(self):
        """Closing the response generator must finish query-task cleanup."""
        from lightrag.api.routers.query_routes import QueryRequest, create_query_routes

        cleanup_complete = asyncio.Event()

        class HangingRag:
            async def aquery_llm(self, *args, **kwargs):
                callback = kwargs["progress_callback"]
                await callback("extracting_keywords")
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    cleanup_complete.set()

        router = create_query_routes(HangingRag())
        endpoint = next(
            route.endpoint for route in router.routes if route.path == "/query/stream"
        )
        response = await endpoint(
            QueryRequest(query="test", mode="mix", include_progress=True)
        )
        iterator = response.body_iterator

        first_line = await anext(iterator)
        assert json.loads(first_line) == {"progress": "extracting_keywords"}

        await iterator.aclose()
        assert cleanup_complete.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("include_progress", [False, True])
    @pytest.mark.parametrize(
        "disconnect_mode",
        [
            "aclose",
            "asgi_23_backpressure",
            "asgi_23_upstream_wait",
            "asgi_24_body_oserror",
            "asgi_24_start_oserror",
            "normal_complete",
        ],
    )
    async def test_disconnect_closes_upstream_llm_stream(
        self, include_progress, disconnect_mode
    ):
        """Disconnecting mid-stream, or completing, closes the upstream exactly once."""
        from fastapi import FastAPI
        from starlette.requests import ClientDisconnect
        from lightrag.api.routers.query_routes import QueryRequest, create_query_routes

        # Set only once the upstream's async finally ran to its end, so a
        # cleanup aborted by a re-delivered cancellation stays visible.
        cleanup_completed = asyncio.Event()
        waiting_for_next = asyncio.Event()
        query_cancelled = asyncio.Event()
        close_count = 0

        class _SingleCloseStream:
            def __init__(self, gen):
                self._gen = gen

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await self._gen.__anext__()

            async def aclose(self):
                nonlocal close_count
                close_count += 1
                if close_count > 1:
                    raise RuntimeError("upstream stream closed more than once")
                await self._gen.aclose()

        async def _upstream_gen():
            try:
                yield "chunk-1"
                if disconnect_mode == "asgi_23_upstream_wait":
                    waiting_for_next.set()
                    await asyncio.Event().wait()
                yield "chunk-2"
            finally:
                # Yield control to verify async cleanup finishes even under
                # Starlette's level-triggered anyio cancel scope.
                await asyncio.sleep(0)
                cleanup_completed.set()

        upstream_stream = _SingleCloseStream(_upstream_gen())

        class _StreamingRag:
            async def aquery_llm(self, *args, **kwargs):
                callback = kwargs.get("progress_callback")
                if callback:
                    await callback("extracting_keywords")
                    if disconnect_mode == "asgi_24_start_oserror":
                        try:
                            await asyncio.Event().wait()
                        except asyncio.CancelledError:
                            query_cancelled.set()
                            raise
                return {
                    "data": {
                        "references": [{"reference_id": "1", "file_path": "/a.md"}]
                    },
                    "llm_response": {
                        "is_streaming": True,
                        "response_iterator": upstream_stream,
                    },
                }

        router = create_query_routes(_StreamingRag())

        if disconnect_mode == "aclose":
            endpoint = next(
                route.endpoint
                for route in router.routes
                if route.path == "/query/stream"
            )
            response = await endpoint(
                QueryRequest(
                    query="test",
                    mode="mix",
                    include_references=True,
                    include_progress=include_progress,
                )
            )
            iterator = response.body_iterator
            lines = [
                json.loads(await anext(iterator))
                for _ in range(3 if include_progress else 2)
            ]
            assert lines[-1] == {"response": "chunk-1"}
            await iterator.aclose()
            assert close_count == 1
            # The producer task is torn down by aclose(), not left to the GC.
            assert [t for t in asyncio.all_tasks() if not t.done()] == [
                asyncio.current_task()
            ]
        else:
            app = FastAPI()
            app.include_router(router)
            body = json.dumps(
                {
                    "query": "test",
                    "mode": "mix",
                    "include_references": True,
                    "include_progress": include_progress,
                }
            ).encode()
            disconnected = asyncio.Event()
            received: list[bytes] = []
            body_sent = False
            stall_at = 3 if include_progress else 2
            is_asgi_24 = disconnect_mode.startswith("asgi_24_") or (
                disconnect_mode == "normal_complete"
            )

            async def receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                if disconnect_mode == "asgi_23_upstream_wait":
                    await waiting_for_next.wait()
                    return {"type": "http.disconnect"}
                await disconnected.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if (
                    disconnect_mode == "asgi_24_start_oserror"
                    and message["type"] == "http.response.start"
                ):
                    # Let the background query_task start so we verify an
                    # already-running query is cancelled on header write failure.
                    await asyncio.sleep(0)
                    raise OSError("client disconnected before response start")
                if message["type"] == "http.response.body" and message.get("body"):
                    received.append(message["body"])
                    if len(received) == stall_at:
                        if disconnect_mode == "asgi_24_body_oserror":
                            raise OSError("client disconnected during body write")
                        if disconnect_mode == "asgi_23_backpressure":
                            disconnected.set()
                            await asyncio.Event().wait()

            scope = {
                "type": "http",
                "asgi": {
                    "version": "3.0",
                    "spec_version": "2.4" if is_asgi_24 else "2.3",
                },
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/query/stream",
                "raw_path": b"/query/stream",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }
            if is_asgi_24 and disconnect_mode != "normal_complete":
                with pytest.raises(ClientDisconnect):
                    await app(scope, receive, send)
            else:
                await app(scope, receive, send)

            if disconnect_mode == "asgi_24_start_oserror" and include_progress:
                assert query_cancelled.is_set()
                assert close_count == 0
                return

            if disconnect_mode == "normal_complete":
                assert {"response": "chunk-2"} in [json.loads(b) for b in received]
            elif disconnect_mode != "asgi_24_start_oserror":
                assert json.loads(received[-1]) == {"response": "chunk-1"}
            assert close_count == 1

        if disconnect_mode != "asgi_24_start_oserror":  # the body never started
            assert cleanup_completed.is_set()

    @pytest.mark.asyncio
    async def test_progress_disconnect_closes_unconsumed_response_iterator(self):
        """If query_task finishes before progress draining ends, disconnect closes it once."""
        from lightrag.api.routers.query_routes import QueryRequest, create_query_routes

        query_returned = asyncio.Event()

        class _ClosableStream:
            def __init__(self, chunks=None):
                self._chunks = list(chunks or [])
                self.next_calls = 0
                self.close_count = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                self.next_calls += 1
                if not self._chunks:
                    raise StopAsyncIteration
                return self._chunks.pop(0)

            async def aclose(self):
                await asyncio.sleep(0)
                self.close_count += 1
                if self.close_count > 1:
                    raise RuntimeError("stream closed more than once")

        unconsumed_stream = _ClosableStream(["should-not-be-read"])

        class _FastRag:
            def __init__(self, stream):
                self._stream = stream

            async def aquery_llm(self, *args, **kwargs):
                if kwargs.get("progress_callback"):
                    await kwargs["progress_callback"]("extracting_keywords")
                query_returned.set()
                return {
                    "data": {"references": []},
                    "llm_response": {
                        "is_streaming": True,
                        "response_iterator": self._stream,
                    },
                }

        router = create_query_routes(_FastRag(unconsumed_stream))
        endpoint = next(
            route.endpoint for route in router.routes if route.path == "/query/stream"
        )
        response = await endpoint(
            QueryRequest(query="test", mode="mix", include_progress=True)
        )
        iterator = response.body_iterator
        first_line = json.loads(await anext(iterator))
        assert first_line == {"progress": "extracting_keywords"}
        # Ensure background query_task has already resolved before client disconnects.
        await query_returned.wait()
        await asyncio.sleep(0)

        await iterator.aclose()
        assert unconsumed_stream.next_calls == 0
        assert unconsumed_stream.close_count == 1
