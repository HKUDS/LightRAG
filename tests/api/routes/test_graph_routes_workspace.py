"""Workspace resolution for the graph routes.

``create_graph_routes`` resolves the LightRAG instance per request from the
``LIGHTRAG-WORKSPACE`` header through the Wave 1 workspace registry
(``lightrag.api.workspace_registry``): no header or a blank one means the
default workspace, an unknown-but-legal workspace is lazily auto-created
(never a 404/400 on a data endpoint) and cached, an illegal name is
fail-closed (400, never silently rewritten), and a factory call without a
registry keeps the single-workplace behavior of every existing caller.
"""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Importing routers loads ``lightrag.api.config`` which parses ``sys.argv`` via
# argparse. Stash argv so pytest's CLI flags don't trip the parser.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_graph_routes = __import__(
    "lightrag.api.routers.graph_routes", fromlist=["create_graph_routes"]
)
sys.argv = _original_argv

create_graph_routes = _graph_routes.create_graph_routes

pytestmark = pytest.mark.offline

_API_KEY = "fixture-key"
_HEADERS = {"X-API-Key": _API_KEY}


def _make_mock_rag(workspace: str = "") -> SimpleNamespace:
    rag = SimpleNamespace(
        workspace=workspace,
        get_graph_labels=AsyncMock(return_value=["PERSON"]),
        acreate_entity=AsyncMock(return_value={"entity_name": "Alice"}),
    )
    rag.chunk_entity_relation_graph = SimpleNamespace(
        search_labels=AsyncMock(return_value=[])
    )
    return rag


def _build_registry(default_rag=None):
    """A registry whose factories record every build; returns (registry, built).

    ``default_rag`` seeds an initial workspace entry (keyed by its own
    ``workspace``, adopted like the server's lifespan does); ``built``
    records every lazily built rag.
    """
    from lightrag.api.workspace_registry import WorkspaceEntry, WorkspaceRegistry

    built = []

    async def rag_factory(workspace):
        rag = _make_mock_rag(workspace)
        built.append(rag)
        return rag

    def doc_manager_factory(workspace):
        return SimpleNamespace(workspace=workspace)

    default_workspace = getattr(default_rag, "workspace", "default")
    initial_entries = (
        {
            default_workspace: WorkspaceEntry(
                rag=default_rag,
                doc_manager=SimpleNamespace(workspace=default_workspace),
            )
        }
        if default_rag is not None
        else None
    )
    registry = WorkspaceRegistry(
        rag_factory=rag_factory,
        doc_manager_factory=doc_manager_factory,
        initial_entries=initial_entries,
    )
    return registry, built


def _build_client(rag, workspace_registry=None) -> TestClient:
    app = FastAPI()
    app.include_router(
        create_graph_routes(
            rag, api_key=_API_KEY, workspace_registry=workspace_registry
        )
    )
    return TestClient(app)


def test_no_header_is_served_by_the_injected_rag(monkeypatch):
    """No header means the default workspace: its adopted entry serves."""
    rag = _make_mock_rag()
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", AsyncMock())

    response = client.get("/graph/label/list", headers=_HEADERS)

    assert response.status_code == 200, response.text
    rag.get_graph_labels.assert_awaited_once()
    assert built == [], "the adopted entry must not be rebuilt"


def test_blank_header_is_served_by_the_injected_rag(monkeypatch):
    """A blank header is the default workspace, not a build trigger."""
    rag = _make_mock_rag()
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", AsyncMock())

    response = client.get(
        "/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "   "}
    )

    assert response.status_code == 200, response.text
    rag.get_graph_labels.assert_awaited_once()
    assert built == []


def test_header_naming_the_default_workspace_is_served_by_the_injected_rag(monkeypatch):
    rag = _make_mock_rag(workspace="default")
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", AsyncMock())

    response = client.get(
        "/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "default"}
    )

    assert response.status_code == 200, response.text
    rag.get_graph_labels.assert_awaited_once()
    assert built == [], "the default workspace must serve its adopted rag"


@pytest.mark.parametrize(
    "header",
    ["team b!x", "../etc", "a/b", "..", "$team"],
)
def test_an_illegal_workspace_header_is_refused_400(monkeypatch, header):
    """An illegal name is fail-closed: 400, never silently rewritten."""
    rag = _make_mock_rag()
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", AsyncMock())

    response = client.get(
        "/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": header}
    )

    assert response.status_code == 400, response.text
    assert built == [], "a refused name must never build a workspace"


def test_another_workspace_is_served_by_a_lazily_built_instance(monkeypatch):
    """An unknown-but-legal workspace is auto-created on first use."""
    rag = _make_mock_rag(workspace="default")
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    guard = AsyncMock()
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", guard)

    response = client.post(
        "/graph/entity/create",
        json={"entity_name": "Alice", "entity_data": {"description": "x"}},
        headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "team_alpha"},
    )

    assert response.status_code == 200, response.text
    assert built[0].workspace == "team_alpha"
    built[0].acreate_entity.assert_awaited_once()
    rag.acreate_entity.assert_not_awaited()
    # The guard runs against the resolved instance, not the injected one.
    guard.assert_awaited_once_with(built[0])


def test_a_lazily_built_instance_is_cached(monkeypatch):
    """A workspace is built once and reused on later requests."""
    rag = _make_mock_rag(workspace="default")
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", AsyncMock())

    first = client.get(
        "/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "team_b"}
    )
    second = client.get(
        "/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "team_b"}
    )

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert len(built) == 1
    assert built[0].get_graph_labels.await_count == 2
    assert registry.list_workspaces() == ["default", "team_b"]


def test_workspaces_are_isolated_per_workspace(monkeypatch):
    """Two workspaces served in one app never share a rag instance."""
    rag = _make_mock_rag(workspace="default")
    registry, built = _build_registry(default_rag=rag)
    client = _build_client(rag, registry)
    monkeypatch.setattr(_graph_routes, "check_pipeline_busy_or_raise", AsyncMock())

    client.get("/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "team1"})
    client.get("/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "team2"})

    assert built[0].workspace == "team1"
    assert built[1].workspace == "team2"
    assert built[0] is not built[1]
    rag.get_graph_labels.assert_not_awaited()


def test_a_factory_without_a_registry_keeps_single_rag_behavior(monkeypatch):
    """A factory call without a registry resolves every request to the rag."""
    rag = _make_mock_rag()
    client = _build_client(rag)

    response = client.get(
        "/graph/label/list", headers={**_HEADERS, "LIGHTRAG-WORKSPACE": "any_workspace"}
    )

    assert response.status_code == 200, response.text
    rag.get_graph_labels.assert_awaited_once()
