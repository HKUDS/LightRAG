"""Contract smoke tests for ``lightrag.api.workspace_registry``.

Pins the frozen multi-workspace contract (Wave 1):

- a missing ``LIGHTRAG-WORKSPACE`` header resolves to the default workspace;
- an illegal name is refused fail-closed (``InvalidWorkspaceError``, mapped
  to 400 by the API layer);
- a legal but never-created workspace auto-creates transparently, with the
  rag and its doc_manager bound 1:1 under one key;
- concurrent ``get_or_create`` for one workspace yields ONE instance
  (thundering-herd protection, the single-instance invariant);
- DELETE of an unknown workspace is a 404-shaped ``WorkspaceNotFoundError``;
- the LRU cap evicts least-recently-used entries, refusing busy pipelines.

Wave 1 leaves the routers untouched (per-request resolution lands in
Wave 2), so the API-layer mapping is exercised through ``workspace_rejection``
on a tiny app rather than through the real routers.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from lightrag.api import workspace_registry as registry_module
from lightrag.api.workspace_registry import (
    WORKSPACE_HEADER,
    InvalidWorkspaceError,
    WorkspaceBusyError,
    WorkspaceEntry,
    WorkspaceNotFoundError,
    WorkspaceRegistry,
    resolve_workspace,
    validate_workspace_name,
    workspace_rejection,
)

pytestmark = pytest.mark.offline


def _build_registry(**kwargs):
    """A registry whose rag/doc_manager factories record every build.

    Returns ``(registry, built_rags, built_doc_managers)`` so tests can count
    constructions — the observable outcome of the single-instance invariant.
    """

    built_rags = []
    built_doc_managers = []

    async def rag_factory(workspace):
        rag = SimpleNamespace(
            workspace=workspace,
            finalize_storages=AsyncMock(),
            initialize_storages=AsyncMock(),
            check_and_migrate_data=AsyncMock(),
        )
        built_rags.append(rag)
        return rag

    def doc_manager_factory(workspace):
        doc_manager = SimpleNamespace(workspace=workspace)
        built_doc_managers.append(doc_manager)
        return doc_manager

    registry = WorkspaceRegistry(
        rag_factory=rag_factory,
        doc_manager_factory=doc_manager_factory,
        **kwargs,
    )
    return registry, built_rags, built_doc_managers


class TestHeaderResolution:
    """Contract 1+2: missing header → default; illegal name → fail-closed."""

    def test_missing_header_resolves_to_default(self):
        assert resolve_workspace(None, "default_ws") == "default_ws"

    def test_blank_header_resolves_to_default(self):
        assert resolve_workspace("", "default_ws") == "default_ws"
        assert resolve_workspace("   ", "default_ws") == "default_ws"

    def test_present_header_wins(self):
        assert resolve_workspace("tenant_a", "default_ws") == "tenant_a"
        assert resolve_workspace(" tenant_a ", "default_ws") == "tenant_a"

    @pytest.mark.parametrize(
        "header",
        [
            "../etc",
            "a/b",
            "..",
            ".",
            "$internal",
            "tenant-a",
            "tenant a",
            "v1.0",
            "工作区",
        ],
    )
    def test_illegal_names_are_refused_fail_closed(self, header):
        with pytest.raises(InvalidWorkspaceError):
            resolve_workspace(header, "default_ws")

    def test_illegal_name_error_is_value_error(self):
        with pytest.raises(ValueError):
            validate_workspace_name("../etc")

    @pytest.mark.parametrize(
        "name", ["ws", "ws_1", "W9", "tenant_a_v2", "a" * 64]
    )
    def test_legal_names_pass_unchanged(self, name):
        assert validate_workspace_name(name) == name

    def test_registry_also_validates_names_on_read(self):
        registry, _, _ = _build_registry()
        with pytest.raises(InvalidWorkspaceError):
            registry.get("../etc")

    def test_rejection_maps_to_400(self):
        app = FastAPI()

        @app.get("/data")
        async def data(request: Request):
            try:
                workspace = resolve_workspace(
                    request.headers.get(WORKSPACE_HEADER), "default_ws"
                )
            except InvalidWorkspaceError as exc:
                raise workspace_rejection(exc) from exc
            return {"workspace": workspace}

        client = TestClient(app)
        ok = client.get("/data")
        assert ok.status_code == 200
        assert ok.json() == {"workspace": "default_ws"}
        bad = client.get("/data", headers={WORKSPACE_HEADER: "tenant-a"})
        assert bad.status_code == 400
        assert "tenant-a" in bad.json()["detail"]

    def test_workspace_header_is_the_documented_name(self):
        assert WORKSPACE_HEADER == "LIGHTRAG-WORKSPACE"


class TestLazyAutoCreation:
    """Contract 3: a legal, never-created workspace builds transparently."""

    async def test_get_or_create_builds_once_and_binds_1_to_1(self):
        registry, built_rags, built_doc_managers = _build_registry()

        first = await registry.get_or_create("tenant_a")
        second = await registry.get_or_create("tenant_a")

        assert second.rag is first.rag
        assert second.doc_manager is first.doc_manager
        assert len(built_rags) == 1
        assert len(built_doc_managers) == 1
        # the bound pair serves ONE workspace, on both sides
        assert first.rag.workspace == "tenant_a"
        assert first.doc_manager.workspace == "tenant_a"

    async def test_distinct_workspaces_get_distinct_instances(self):
        registry, built_rags, _ = _build_registry()

        a = await registry.get_or_create("tenant_a")
        b = await registry.get_or_create("tenant_b")

        assert a.rag is not b.rag
        assert a.doc_manager is not b.doc_manager
        assert len(built_rags) == 2

    async def test_thundering_herd_yields_one_instance(self):
        registry, built_rags, _ = _build_registry()

        entries = await asyncio.gather(
            *[registry.get_or_create("herd") for _ in range(8)]
        )

        assert len({id(entry.rag) for entry in entries}) == 1
        assert len(built_rags) == 1

    async def test_get_miss_returns_none(self):
        registry, _, _ = _build_registry()
        assert registry.get("never_seen") is None

    async def test_get_hit_returns_cached_entry(self):
        registry, built_rags, _ = _build_registry()
        created = await registry.get_or_create("tenant_a")
        assert registry.get("tenant_a") is created
        assert len(built_rags) == 1

    async def test_create_preheat_is_idempotent(self):
        registry, built_rags, _ = _build_registry()

        await registry.create("tenant_a")
        again = await registry.create("tenant_a")

        assert again.rag is registry.get("tenant_a").rag
        assert len(built_rags) == 1

    async def test_initial_entries_are_adopted_not_rebuilt(self):
        seeded_rag = SimpleNamespace(
            workspace="default_ws",
            finalize_storages=AsyncMock(),
        )
        seeded_manager = SimpleNamespace(workspace="default_ws")
        registry, built_rags, _ = _build_registry(
            initial_entries={
                "default_ws": WorkspaceEntry(rag=seeded_rag, doc_manager=seeded_manager)
            }
        )

        entry = await registry.get_or_create("default_ws")

        assert entry.rag is seeded_rag
        assert entry.doc_manager is seeded_manager
        assert built_rags == []


class TestRemoval:
    """Contract 4: DELETE unknown → 404-shaped error; busy → refused."""

    async def test_remove_unknown_workspace_raises(self):
        registry, _, _ = _build_registry()

        with pytest.raises(WorkspaceNotFoundError):
            await registry.remove("never_seen")
        assert isinstance(WorkspaceNotFoundError("x"), KeyError)

    async def test_remove_finalizes_then_drops(self, monkeypatch):
        monkeypatch.setattr(
            registry_module, "pipeline_is_busy", AsyncMock(return_value=False)
        )
        registry, built_rags, _ = _build_registry()
        entry = await registry.get_or_create("tenant_a")

        removed = await registry.remove("tenant_a")

        assert removed is entry
        entry.rag.finalize_storages.assert_awaited_once()
        assert registry.get("tenant_a") is None
        # the dropped workspace rebuilds on demand, as a fresh instance
        rebuilt = await registry.get_or_create("tenant_a")
        assert rebuilt.rag is not entry.rag
        assert len(built_rags) == 2

    async def test_remove_busy_workspace_is_refused(self, monkeypatch):
        monkeypatch.setattr(
            registry_module, "pipeline_is_busy", AsyncMock(return_value=True)
        )
        registry, _, _ = _build_registry()
        entry = await registry.get_or_create("tenant_a")

        with pytest.raises(WorkspaceBusyError):
            await registry.remove("tenant_a")

        entry.rag.finalize_storages.assert_not_awaited()
        assert registry.get("tenant_a") is entry


class TestLruCap:
    """Contract: ``max_workspaces`` evicts least-recently-used, never busy."""

    async def test_cap_evicts_least_recently_used(self, monkeypatch):
        monkeypatch.setattr(
            registry_module, "pipeline_is_busy", AsyncMock(return_value=False)
        )
        registry, built_rags, _ = _build_registry(max_workspaces=2)

        await registry.get_or_create("ws_a")
        await registry.get_or_create("ws_b")
        await registry.get_or_create("ws_c")

        assert registry.get("ws_a") is None
        assert registry.get("ws_b") is not None
        assert registry.get("ws_c") is not None
        assert registry.list_workspaces() == ["ws_b", "ws_c"]
        assert len(built_rags) == 3

    async def test_touch_updates_eviction_order(self, monkeypatch):
        monkeypatch.setattr(
            registry_module, "pipeline_is_busy", AsyncMock(return_value=False)
        )
        registry, built_rags, _ = _build_registry(max_workspaces=2)

        await registry.get_or_create("ws_a")
        await registry.get_or_create("ws_b")
        registry.get("ws_a")  # touch: ws_a becomes most recently used
        await registry.get_or_create("ws_c")

        assert registry.get("ws_a") is not None
        assert registry.get("ws_b") is None
        assert len(built_rags) == 3

    async def test_busy_entry_is_not_evicted(self, monkeypatch):
        async def busy_probe(workspace):
            return workspace == "ws_a"

        monkeypatch.setattr(registry_module, "pipeline_is_busy", busy_probe)
        registry, _, _ = _build_registry(max_workspaces=2)

        await registry.get_or_create("ws_a")
        await registry.get_or_create("ws_b")
        await registry.get_or_create("ws_c")

        assert registry.get("ws_a") is not None
        assert "ws_a" in registry.list_workspaces()

    async def test_cap_below_one_is_unbounded(self):
        registry, built_rags, _ = _build_registry(max_workspaces=0)

        for name in ("ws_a", "ws_b", "ws_c"):
            await registry.get_or_create(name)

        assert registry.list_workspaces() == ["ws_a", "ws_b", "ws_c"]
        assert len(built_rags) == 3

    async def test_unbounded_registry_never_evicts(self):
        registry, built_rags, _ = _build_registry()

        for name in ("ws_a", "ws_b", "ws_c"):
            await registry.get_or_create(name)

        assert registry.list_workspaces() == ["ws_a", "ws_b", "ws_c"]
        assert len(built_rags) == 3


class TestRegistryShape:
    """The registry's public surface stays small and predictable."""

    def test_list_workspaces_on_empty_registry(self):
        registry, _, _ = _build_registry()
        assert registry.list_workspaces() == []
