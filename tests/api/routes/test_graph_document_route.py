"""GET /graph/document: the subgraph one document contributed."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.types import DocumentGraph, KnowledgeGraphNode

# Importing routers loads ``lightrag.api.config`` which parses ``sys.argv``.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_graph_routes = importlib.import_module("lightrag.api.routers.graph_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

_API_KEY = "test-key"
_HEADERS = {"X-API-Key": _API_KEY}


def _client(result):
    rag = SimpleNamespace(
        workspace="", aget_document_graph=AsyncMock(return_value=result)
    )
    app = FastAPI()
    app.include_router(_graph_routes.create_graph_routes(rag, api_key=_API_KEY))
    return TestClient(app), rag


def test_document_graph_route_returns_the_document_graph():
    graph = DocumentGraph(
        doc_id="doc-1",
        nodes=[KnowledgeGraphNode(id="Alpha", labels=["Alpha"], properties={})],
        exclusive_entities=["Alpha"],
        exclusive_relations=[],
        missing_entities=["Gone"],
    )
    client, rag = _client(graph)

    response = client.get(
        "/graph/document", params={"doc_id": "doc-1", "max_nodes": 7}, headers=_HEADERS
    )

    assert response.status_code == 200
    body = response.json()
    assert body["doc_id"] == "doc-1"
    assert [node["id"] for node in body["nodes"]] == ["Alpha"]
    assert body["exclusive_entities"] == ["Alpha"]
    assert body["missing_entities"] == ["Gone"]
    rag.aget_document_graph.assert_awaited_once_with("doc-1", max_nodes=7)


@pytest.mark.parametrize(
    ("params", "headers", "status"),
    [
        pytest.param({"doc_id": "doc-404"}, _HEADERS, 404, id="unknown_document"),
        pytest.param({}, _HEADERS, 422, id="doc_id_required"),
        pytest.param({"doc_id": "doc-1"}, {}, 403, id="auth_required"),
    ],
)
def test_document_graph_route_refusals(params, headers, status):
    client, rag = _client(None)

    response = client.get("/graph/document", params=params, headers=headers)

    assert response.status_code == status
    if status != 404:
        rag.aget_document_graph.assert_not_awaited()
