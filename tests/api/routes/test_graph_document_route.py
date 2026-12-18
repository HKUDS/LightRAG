"""GET /graph/document: what one document contributed, by name."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.exceptions import DocumentGraphTooLargeError
from lightrag.types import DocumentGraph

# Importing routers loads ``lightrag.api.config`` which parses ``sys.argv``.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_graph_routes = importlib.import_module("lightrag.api.routers.graph_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

_API_KEY = "test-key"
_HEADERS = {"X-API-Key": _API_KEY}


def _client(result=None, error=None):
    rag = SimpleNamespace(
        workspace="",
        aget_document_graph=AsyncMock(return_value=result, side_effect=error),
    )
    app = FastAPI()
    app.include_router(_graph_routes.create_graph_routes(rag, api_key=_API_KEY))
    return TestClient(app), rag


def test_document_graph_route_returns_the_document_graph():
    graph = DocumentGraph(
        doc_id="doc-1",
        exclusive_entities=["Alpha"],
        shared_entities=["Beta"],
        exclusive_relations=[],
        shared_relations=[["Alpha", "Beta"]],
        missing_entities=["Gone"],
    )
    client, rag = _client(graph)

    response = client.get(
        "/graph/document", params={"doc_id": "doc-1"}, headers=_HEADERS
    )

    assert response.status_code == 200
    body = response.json()
    assert body["doc_id"] == "doc-1"
    assert body["exclusive_entities"] == ["Alpha"]
    assert body["shared_entities"] == ["Beta"]
    assert body["shared_relations"] == [["Alpha", "Beta"]]
    assert body["missing_entities"] == ["Gone"]
    rag.aget_document_graph.assert_awaited_once_with("doc-1")


@pytest.mark.parametrize(
    ("params", "headers", "error", "status"),
    [
        pytest.param({"doc_id": "doc-404"}, _HEADERS, None, 404, id="unknown_document"),
        pytest.param({}, _HEADERS, None, 422, id="doc_id_required"),
        pytest.param({"doc_id": "doc-1"}, {}, None, 403, id="auth_required"),
        pytest.param(
            {"doc_id": "doc-1"},
            _HEADERS,
            DocumentGraphTooLargeError(70_000, 40_000, 100_000),
            413,
            id="over_the_bound",
        ),
    ],
)
def test_document_graph_route_refusals(params, headers, error, status):
    client, rag = _client(error=error)

    response = client.get("/graph/document", params=params, headers=headers)

    assert response.status_code == status
    if status in (422, 403):
        rag.aget_document_graph.assert_not_awaited()
    if status == 413:
        detail = response.json()["detail"]
        assert (detail["entity_count"], detail["relation_count"]) == (70_000, 40_000)
        assert detail["limit"] == 100_000
