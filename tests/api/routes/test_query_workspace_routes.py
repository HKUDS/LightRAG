"""Query routes resolve the LIGHTRAG-WORKSPACE header per request.

Covers the workspace-aware refactor of ``create_query_routes``: the rag is
no longer a factory closure but a FastAPI dependency reading the header on
every request, resolved through the Wave 1 workspace registry
(``lightrag.api.workspace_registry``) — fail-closed 400 on an illegal name,
lazy auto-creation of an unknown-but-legal workspace (never a 404/400 on
data endpoints), and the factory's single rag when no registry is wired.
"""

import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from unittest.mock import AsyncMock

pytestmark = pytest.mark.offline


class RecordingRAG:
    """One identity per workspace so tests can tell which rag served a call."""

    def __init__(self, label: str):
        self.workspace = label
        self.label = label
        self.served = []
        self.finalize_storages = AsyncMock()

    async def aquery_llm(self, query, param=None, **kwargs):
        self.served.append("aquery_llm")
        return {"llm_response": {"content": f"answer from {self.label}"}}

    async def aquery_data(self, query, param=None, **kwargs):
        self.served.append("aquery_data")
        return {
            "status": "success",
            "message": f"served by {self.label}",
            "data": {"entities": [], "chunks": [], "status": f"served by {self.label}"},
            "metadata": {},
        }


def _build_registry(default_rag=None, initial=None):
    """A registry whose factories record every build; returns (registry, built).

    ``default_rag`` seeds the default workspace's entry when given — the
    server's lifespan adopts the instance ``create_app`` built the same way.
    """
    from lightrag.api.workspace_registry import WorkspaceEntry, WorkspaceRegistry

    built = []

    async def rag_factory(workspace):
        rag = RecordingRAG(workspace)
        built.append(rag)
        return rag

    def doc_manager_factory(workspace):
        return SimpleNamespace(workspace=workspace)

    initial_entries = (
        {"default": WorkspaceEntry(rag=default_rag, doc_manager=SimpleNamespace(workspace="default"))}
        if default_rag is not None
        else initial
    )
    registry = WorkspaceRegistry(
        rag_factory=rag_factory,
        doc_manager_factory=doc_manager_factory,
        initial_entries=initial_entries,
    )
    return registry, built


@pytest.fixture
def apps(monkeypatch):
    """Isolate auth-derived module state and defer the router import until a
    test runs (module-level import would parse server args against pytest's
    argv during collection)."""
    original_argv = sys.argv.copy()
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    monkeypatch.setattr("lightrag.api.utils_api.auth_configured", False)
    monkeypatch.delenv("LIGHTRAG_API_KEY", raising=False)
    try:
        from lightrag.api.routers.query_routes import create_query_routes

        yield create_query_routes
    finally:
        monkeypatch.setattr(sys, "argv", original_argv)


def _build_app(create_query_routes, registry, default_rag):
    app = FastAPI()
    app.include_router(
        create_query_routes(default_rag, None, 60, workspace_registry=registry)
    )
    return app


def _post(client, path, workspace=None):
    headers = {"LIGHTRAG-WORKSPACE": workspace} if workspace else {}
    return client.post(path, json={"query": "test query"}, headers=headers)


async def test_default_rag_served_without_header(apps):
    create_query_routes = apps
    """No header means the default workspace: its adopted entry serves."""
    default = RecordingRAG("default")
    registry, built = _build_registry(default_rag=default)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_build_app(create_query_routes, registry, default)),
        base_url="http://lightrag.test",
    ) as client:
        response = await _post(client, "/query")
    assert response.status_code == 200
    assert default.served == ["aquery_llm"]
    assert built == [], "the adopted entry must not be rebuilt"


async def test_unknown_legal_workspace_lazily_created_and_cached(apps):
    create_query_routes = apps
    """An unknown-but-legal workspace is auto-created once and reused after."""
    default = RecordingRAG("default")
    registry, built = _build_registry(default_rag=default)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_build_app(create_query_routes, registry, default)),
        base_url="http://lightrag.test",
    ) as client:
        first = await _post(client, "/query", "team_alpha")
        second = await _post(client, "/query", "team_alpha")
        third = await _post(client, "/query/data", "team_beta")

    assert first.status_code == second.status_code == third.status_code == 200
    assert [rag.workspace for rag in built] == ["team_alpha", "team_beta"]
    assert built[0].served == ["aquery_llm", "aquery_llm"]
    assert built[1].served == ["aquery_data"]
    assert default.served == [], "the default rag must not serve another workspace"
    assert registry.list_workspaces() == ["default", "team_alpha", "team_beta"]


async def test_illegal_workspace_header_is_refused_400(apps):
    create_query_routes = apps
    """An illegal name is fail-closed: 400, never silently rewritten."""
    default = RecordingRAG("default")
    registry, built = _build_registry(default_rag=default)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_build_app(create_query_routes, registry, default)),
        base_url="http://lightrag.test",
    ) as client:
        responses = []
        for bad in ("team b!x", "../etc", "a/b"):
            responses.append(await _post(client, "/query", bad))

    assert all(r.status_code == 400 for r in responses)
    assert built == [], "a refused name must never build a workspace"


async def test_factory_without_registry_keeps_single_rag_behavior(apps):
    create_query_routes = apps
    """A factory call without a registry resolves every request to the rag."""
    rag = RecordingRAG("only")
    app = FastAPI()
    app.include_router(create_query_routes(rag))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://lightrag.test"
    ) as client:
        response = await _post(client, "/query", "any_workspace")

    assert response.status_code == 200
    assert rag.served == ["aquery_llm"], "no registry must fall back to the rag"


async def test_workspaces_are_isolated_per_workspace(apps):
    create_query_routes = apps
    """Two workspaces served in one app never share a rag instance."""
    default = RecordingRAG("default")
    registry, built = _build_registry(default_rag=default)
    app = _build_app(create_query_routes, registry, default)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://lightrag.test"
    ) as client:
        await _post(client, "/query", "team_alpha")
        await _post(client, "/query", "team_beta")

    assert built[0] is not built[1]
    assert default.served == []
