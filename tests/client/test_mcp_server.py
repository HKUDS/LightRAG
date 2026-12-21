"""Offline tests for ``lightrag_cli.mcp_server`` (official ``mcp`` SDK adapter)."""

from __future__ import annotations

import builtins
import json
from typing import Any

from mcp import Client
import pytest

from lightrag_cli.client import (
    LightRAGAPIError,
    LightRAGClientConfig,
    LightRAGConfigError,
    LightRAGConnectionError,
    LightRAGValidationError,
)
from lightrag_cli._version import __version__
from lightrag_cli.mcp_server import (
    create_mcp_server,
    main,
    resolve_mcp_settings,
)
from lightrag_cli.views import failed_view, pipeline_view, status_view, track_view

pytestmark = pytest.mark.offline

_READ_ONLY_TOOLS = {
    "lightrag_status",
    "lightrag_pipeline",
    "lightrag_query",
    "lightrag_retrieve",
    "lightrag_graph_search",
    "lightrag_graph_subgraph",
    "lightrag_documents_list",
    "lightrag_documents_status",
    "lightrag_documents_failed",
    "lightrag_documents_types",
}
_WRITE_TOOLS = {
    "lightrag_documents_insert_text",
    "lightrag_documents_upload",
}

# What the stub client answers. The compact views are tested in test_views.py;
# here they are the oracle for "the tool applied the view" against "the tool
# returned the raw response", so every raw payload differs from its view.
_STATUS_RAW = {
    "health": {"status": "healthy", "core_version": "1.5.9"},
    "status_counts": {"status_counts": {"processed": 3}},
    "pipeline": {"busy": False, "job_name": "", "docs": 0},
}
_PIPELINE_RAW = {
    "busy": False,
    "job_name": "indexing",
    "docs": 2,
    "cur_batch": 1,
    "batchs": 1,
    "latest_message": "done",
    "history_messages": ["m1", "m2", "m3"],
}
_QUERY_RAW = {"response": "synthesized"}
_RETRIEVE_RAW = {"status": "success", "data": {"entities": []}}
_LABELS = ["LightRAG", "KnowledgeGraph"]
_DOCUMENTS_RAW = {
    "documents": [
        {
            "id": "doc-1",
            "file_path": "bad.pdf",
            "status": "failed",
            "error_msg": "parse error",
        }
    ],
    "pagination": {"page": 1, "total_count": 1},
}
_TRACK_RAW = {
    "track_id": "trk-1",
    "total_count": 1,
    "status_summary": {"processed": 1},
    "documents": [{"id": "doc-1", "file_path": "a.md", "status": "processed"}],
}
_TYPES_RAW = {"supported_extensions": [".pdf", ".md"]}
_INSERT_RAW = {"status": "success", "track_id": "trk-text"}
_UPLOAD_RAW = {"status": "success", "track_id": "trk-upload"}


class _RecordingClient:
    """In-memory LightRAGClient stub recording exact calls and optional errors."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.errors: dict[str, Exception] = {}

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))
        if name in self.errors:
            raise self.errors[name]

    async def status(self) -> dict[str, Any]:
        self._record("status")
        return _STATUS_RAW

    async def get_pipeline_status(self) -> dict[str, Any]:
        self._record("get_pipeline_status")
        return _PIPELINE_RAW

    async def query(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self._record("query", query, **kwargs)
        return _QUERY_RAW

    async def retrieve(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self._record("retrieve", query, **kwargs)
        return _RETRIEVE_RAW

    async def search_graph_labels(self, query: str, **kwargs: Any) -> list[str]:
        self._record("search_graph_labels", query, **kwargs)
        return _LABELS

    async def get_knowledge_graph(self, label: str, **kwargs: Any) -> dict[str, Any]:
        self._record("get_knowledge_graph", label, **kwargs)
        return {"nodes": [{"id": label}], "edges": []}

    async def list_documents(self, **kwargs: Any) -> dict[str, Any]:
        self._record("list_documents", **kwargs)
        return _DOCUMENTS_RAW

    async def get_track_status(self, track_id: str) -> dict[str, Any]:
        self._record("get_track_status", track_id)
        return {**_TRACK_RAW, "track_id": track_id}

    async def get_supported_file_types(self) -> dict[str, Any]:
        self._record("get_supported_file_types")
        return _TYPES_RAW

    async def insert_text(self, text: str, *, file_source: str) -> dict[str, Any]:
        self._record("insert_text", text, file_source=file_source)
        return _INSERT_RAW

    async def upload_file(self, file_path: str) -> dict[str, Any]:
        self._record("upload_file", file_path)
        return _UPLOAD_RAW


async def test_write_tools_disabled_by_default_and_never_exposes_destructive_tools():
    fake = _RecordingClient()
    ro_server = create_mcp_server(
        LightRAGClientConfig(), allow_write=False, client=fake
    )
    async with Client(ro_server) as session:
        listed = await session.list_tools()
        names = {tool.name for tool in listed.tools}
        assert names == _READ_ONLY_TOOLS

        blocked = await session.call_tool(
            "lightrag_documents_insert_text",
            {"text": "hi", "file_source": "a.md"},
        )
        assert blocked.is_error is True
        assert fake.calls == []

    rw_server = create_mcp_server(LightRAGClientConfig(), allow_write=True, client=fake)
    async with Client(rw_server) as session:
        listed_rw = await session.list_tools()
        # The exact set also proves no destructive tool exists, opted in or not.
        assert {tool.name for tool in listed_rw.tools} == (
            _READ_ONLY_TOOLS | _WRITE_TOOLS
        )
        # A host decides from readOnlyHint whether a call needs confirmation.
        assert {
            tool.name for tool in listed_rw.tools if tool.annotations.read_only_hint
        } == _READ_ONLY_TOOLS
        # The arguments a model misreads from their names alone carry a
        # description in the schema a host without a shell relies on.
        described = {
            (tool.name, arg)
            for tool in listed_rw.tools
            for arg, spec in tool.input_schema["properties"].items()
            if spec.get("description")
        }
        assert described >= {
            ("lightrag_query", "top_k"),
            ("lightrag_query", "chunk_top_k"),
            ("lightrag_query", "response_type"),
            ("lightrag_retrieve", "top_k"),
            ("lightrag_retrieve", "chunk_top_k"),
            ("lightrag_documents_list", "page_size"),
            ("lightrag_documents_failed", "page_size"),
        }


@pytest.mark.parametrize(
    "tool_name,arguments,expected_method,expected_args,expected_kwargs,expected_output",
    [
        (
            "lightrag_status",
            {},
            "status",
            (),
            {},
            status_view(
                _STATUS_RAW["health"],
                _STATUS_RAW["status_counts"],
                _STATUS_RAW["pipeline"],
                client_version=__version__,
            ),
        ),
        ("lightrag_status", {"full": True}, "status", (), {}, _STATUS_RAW),
        (
            "lightrag_pipeline",
            {"history": 2},
            "get_pipeline_status",
            (),
            {},
            pipeline_view(_PIPELINE_RAW, history=2),
        ),
        (
            "lightrag_pipeline",
            {"history": 0},
            "get_pipeline_status",
            (),
            {},
            pipeline_view(_PIPELINE_RAW),
        ),
        (
            "lightrag_pipeline",
            {"full": True},
            "get_pipeline_status",
            (),
            {},
            _PIPELINE_RAW,
        ),
        (
            "lightrag_query",
            {"query": "What is LightRAG?"},
            "query",
            ("What is LightRAG?",),
            {},
            _QUERY_RAW,
        ),
        (
            "lightrag_query",
            {
                "query": "Deep dive",
                "mode": "local",
                "top_k": 15,
                "chunk_top_k": 8,
                "response_type": "Bullet Points",
                "hl_keywords": ["theme"],
                "ll_keywords": ["entity"],
                "user_prompt": "Be concise",
                "enable_rerank": False,
                "include_references": False,
                "include_chunk_content": True,
                "max_total_tokens": 4096,
            },
            "query",
            ("Deep dive",),
            {
                "mode": "local",
                "top_k": 15,
                "chunk_top_k": 8,
                "response_type": "Bullet Points",
                "hl_keywords": ["theme"],
                "ll_keywords": ["entity"],
                "user_prompt": "Be concise",
                "enable_rerank": False,
                "include_references": False,
                "include_chunk_content": True,
                "max_total_tokens": 4096,
            },
            _QUERY_RAW,
        ),
        (
            "lightrag_retrieve",
            {"query": "graph"},
            "retrieve",
            ("graph",),
            {},
            _RETRIEVE_RAW,
        ),
        (
            "lightrag_retrieve",
            {
                "query": "graph",
                "mode": "hybrid",
                "top_k": 10,
                "chunk_top_k": 5,
                "hl_keywords": ["RAG"],
                "ll_keywords": ["Neo4j"],
                "enable_rerank": True,
                "max_entity_tokens": 900,
                "max_relation_tokens": 1100,
                "max_total_tokens": 3500,
            },
            "retrieve",
            ("graph",),
            {
                "mode": "hybrid",
                "top_k": 10,
                "chunk_top_k": 5,
                "hl_keywords": ["RAG"],
                "ll_keywords": ["Neo4j"],
                "enable_rerank": True,
                "max_entity_tokens": 900,
                "max_relation_tokens": 1100,
                "max_total_tokens": 3500,
            },
            _RETRIEVE_RAW,
        ),
        (
            "lightrag_graph_search",
            {"query": " Light "},
            "search_graph_labels",
            (" Light ",),
            {},
            {"query": "Light", "count": 2, "labels": _LABELS},
        ),
        (
            "lightrag_graph_search",
            {"query": "Light", "limit": 7},
            "search_graph_labels",
            ("Light",),
            {"limit": 7},
            {"query": "Light", "count": 2, "labels": _LABELS},
        ),
        (
            "lightrag_graph_subgraph",
            {"label": "LightRAG"},
            "get_knowledge_graph",
            ("LightRAG",),
            {},
            {"nodes": [{"id": "LightRAG"}], "edges": []},
        ),
        (
            "lightrag_graph_subgraph",
            {"label": "LightRAG", "max_depth": 3, "max_nodes": 50},
            "get_knowledge_graph",
            ("LightRAG",),
            {"max_depth": 3, "max_nodes": 50},
            {"nodes": [{"id": "LightRAG"}], "edges": []},
        ),
        ("lightrag_documents_list", {}, "list_documents", (), {}, _DOCUMENTS_RAW),
        (
            "lightrag_documents_list",
            {
                "page": 2,
                "page_size": 25,
                "status_filters": ["parsing", "failed"],
                "sort_field": "file_path",
                "sort_direction": "asc",
            },
            "list_documents",
            (),
            {
                "page": 2,
                "page_size": 25,
                "status_filters": ["parsing", "failed"],
                "sort_field": "file_path",
                "sort_direction": "asc",
            },
            _DOCUMENTS_RAW,
        ),
        (
            "lightrag_documents_status",
            {"track_id": "trk-1"},
            "get_track_status",
            ("trk-1",),
            {},
            track_view(_TRACK_RAW),
        ),
        (
            "lightrag_documents_status",
            {"track_id": "trk-1", "full": True},
            "get_track_status",
            ("trk-1",),
            {},
            _TRACK_RAW,
        ),
        (
            "lightrag_documents_failed",
            {"page": 2, "page_size": 15},
            "list_documents",
            (),
            {"status_filters": ["failed"], "page": 2, "page_size": 15},
            failed_view(_DOCUMENTS_RAW),
        ),
        (
            "lightrag_documents_failed",
            {"full": True},
            "list_documents",
            (),
            {"status_filters": ["failed"]},
            _DOCUMENTS_RAW,
        ),
        (
            "lightrag_documents_types",
            {},
            "get_supported_file_types",
            (),
            {},
            _TYPES_RAW,
        ),
        (
            "lightrag_documents_insert_text",
            {"text": "notes", "file_source": "memo.md"},
            "insert_text",
            ("notes",),
            {"file_source": "memo.md"},
            _INSERT_RAW,
        ),
        (
            "lightrag_documents_upload",
            {"file_path": "/tmp/paper.pdf"},
            "upload_file",
            ("/tmp/paper.pdf",),
            {},
            _UPLOAD_RAW,
        ),
    ],
)
async def test_mcp_tools_forward_exact_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    expected_method: str,
    expected_args: tuple[Any, ...],
    expected_kwargs: dict[str, Any],
    expected_output: dict[str, Any],
):
    fake = _RecordingClient()
    server = create_mcp_server(LightRAGClientConfig(), allow_write=True, client=fake)
    async with Client(server) as session:
        result = await session.call_tool(tool_name, arguments)
        assert result.is_error is False
        assert json.loads(result.content[0].text) == expected_output
    assert fake.calls == [(expected_method, expected_args, expected_kwargs)]


@pytest.mark.parametrize(
    "exc,expected_text",
    [
        (LightRAGValidationError("'query' must be a non-empty string"), "non-empty"),
        (LightRAGAPIError(503, "LLM offline", "/query"), "LLM offline"),
        (LightRAGConnectionError("connection refused"), "connection refused"),
    ],
)
async def test_client_errors_surface_as_mcp_tool_errors(
    exc: Exception, expected_text: str
):
    fake = _RecordingClient()
    fake.errors["query"] = exc
    server = create_mcp_server(LightRAGClientConfig(), allow_write=False, client=fake)
    async with Client(server) as session:
        result = await session.call_tool("lightrag_query", {"query": "hello"})
        assert result.is_error is True
        assert expected_text in result.content[0].text


async def test_pipeline_tool_rejects_negative_history_without_request():
    fake = _RecordingClient()
    server = create_mcp_server(LightRAGClientConfig(), client=fake)
    async with Client(server) as session:
        result = await session.call_tool("lightrag_pipeline", {"history": -1})
        assert result.is_error is True
        assert "history must be non-negative" in result.content[0].text
    assert fake.calls == []


def test_resolve_mcp_settings():
    env = {
        "LIGHTRAG_URL": "http://env-host:9621",
        "LIGHTRAG_API_KEY": "env-key",
        "LIGHTRAG_TIMEOUT": "45",
        "LIGHTRAG_MCP_ALLOW_WRITE": "true",
    }
    cfg, allow_write = resolve_mcp_settings([], env=env)
    assert cfg.base_url == "http://env-host:9621"
    assert cfg.api_key == "env-key"
    assert cfg.timeout_seconds == 45.0
    assert allow_write is True

    cfg2, allow_write2 = resolve_mcp_settings(
        ["--url", "https://cli:8443/rag/", "--no-allow-write"], env=env
    )
    assert cfg2.base_url == "https://cli:8443/rag"
    assert allow_write2 is False

    # Explicit empty --url must be rejected rather than falling back.
    with pytest.raises(LightRAGConfigError, match="non-empty"):
        resolve_mcp_settings(["--url", ""], env=env)

    with pytest.raises(LightRAGConfigError, match="LIGHTRAG_MCP_ALLOW_WRITE"):
        resolve_mcp_settings([], env={"LIGHTRAG_MCP_ALLOW_WRITE": "maybe"})


def test_missing_mcp_extra_exits_2_with_install_hint(monkeypatch, capsys):
    real_import = builtins.__import__

    def _block_mcp(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "mcp" or name.startswith("mcp."):
            raise ImportError("No module named 'mcp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_mcp)
    assert main([], env={}) == 2
    assert "lightrag-cli[mcp]" in capsys.readouterr().err
