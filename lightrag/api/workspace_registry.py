# lightrag/api/workspace_registry.py
"""Per-workspace instance registry for the LightRAG API server.

One process serves several workspaces: every workspace gets exactly one
``LightRAG`` instance and one ``DocumentManager``, bound into a single
``WorkspaceEntry`` so the two can never drift into separate key spaces.
Instances are created lazily — a request naming a legal but never-used
workspace auto-creates it, transparently — and reclaimed through the LRU
cap (``max_workspaces``).

Request-facing contract (frozen for the multi-workspace work):

- the ``LIGHTRAG-WORKSPACE`` header names the target workspace; a missing
  header falls back to the server's default workspace (``args.workspace``);
- a name the workspace rules reject is refused with 400, fail-closed
  (``InvalidWorkspaceError`` raised here, mapped by the API layer) — a
  tenant-supplied name is never silently rewritten, because a rewrite could
  scatter one caller's data across two workspaces;
- an unknown workspace on a data endpoint auto-creates (``get_or_create``);
- DELETE of an unknown workspace is 404 (``WorkspaceNotFoundError``);
- every response that varies by workspace carries ``Vary:
  LIGHTRAG-WORKSPACE`` (precedent: the supported-file-types endpoint in
  ``document_routes``).

Hard invariant: one ``LightRAG`` instance per workspace per process — the
precondition of the per-storage extract-cache fence documented on
``lightrag.utils.get_extract_cache_fence``. One ``asyncio.Lock`` serializes
creation, and the double check inside the critical section means the second
concurrent caller for a workspace finds the entry the first built, so two
instances can never exist.

The registry is constructed in the server's lifespan (per worker, matching
gunicorn ``preload_app=True``: the app is preloaded in the master, the
lifespan runs in every worker). Entries built before the registry existed —
the default workspace's instance, built in ``create_app`` because route
registration needs a concrete rag — arrive via ``initial_entries`` and are
adopted, never rebuilt.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import TYPE_CHECKING, Awaitable, Callable, NamedTuple

from fastapi import HTTPException

from lightrag.utils import logger, normalize_server_workspace, validate_workspace

if TYPE_CHECKING:  # pragma: no cover - typing only; keeps the import light
    from lightrag import LightRAG
    from lightrag.api.routers.document_routes import DocumentManager

WORKSPACE_HEADER = "LIGHTRAG-WORKSPACE"
"""The request header naming the target workspace; responses that vary by
workspace carry ``Vary: LIGHTRAG-WORKSPACE`` so caches never reuse one
workspace's response for another."""


class InvalidWorkspaceError(ValueError):
    """A workspace name taken from a request header is not a legal name.

    Subclasses ``ValueError`` so existing catches keep working; the API layer
    maps it to 400. Fail-closed on purpose: silently serving a rewritten name
    could scatter one caller's data across two workspaces.
    """


class WorkspaceNotFoundError(KeyError):
    """No registry entry for the workspace — DELETE of an unknown one (404)."""


class WorkspaceBusyError(RuntimeError):
    """The workspace's pipeline is busy, so it cannot be removed or evicted."""


def validate_workspace_name(workspace: str) -> str:
    """Fail-closed validation of a workspace name taken from a request header.

    Reuses the two rules that already exist rather than inventing a third:
    the name must pass ``lightrag.utils.validate_workspace`` (no path
    separators, no ``.``/``..``, no leading ``$``) and must survive
    ``normalize_server_workspace`` unchanged (only ``[A-Za-z0-9_]`` — the rule
    ``env.example`` documents). A name either rule would rewrite or reject is
    refused here instead of being sanitized.

    Args:
        workspace: The workspace name to validate.

    Returns:
        The name unchanged when it is legal.

    Raises:
        InvalidWorkspaceError: The name is not a legal workspace name.
    """
    try:
        validate_workspace(workspace)
    except ValueError as exc:
        raise InvalidWorkspaceError(str(exc)) from exc
    if normalize_server_workspace(workspace) != workspace:
        raise InvalidWorkspaceError(
            f"Invalid workspace name {workspace!r}: only alphanumeric "
            "characters and underscores are allowed"
        )
    return workspace


def resolve_workspace(header_value: str | None, default: str) -> str:
    """The workspace a request targets: the header when present, else the default.

    A missing or blank header falls back to ``default`` (the server's
    ``args.workspace``); a present one must be a legal workspace name.

    Args:
        header_value: The ``LIGHTRAG-WORKSPACE`` request header value.
        default: The server's default workspace.

    Returns:
        The effective workspace name.

    Raises:
        InvalidWorkspaceError: The header names a workspace the server
            cannot serve — the API layer maps this to 400.
    """
    if header_value is None or not header_value.strip():
        return default
    return validate_workspace_name(header_value.strip())


def workspace_rejection(exc: InvalidWorkspaceError) -> HTTPException:
    """Map a rejected workspace name to the 400 the fail-closed contract requires."""
    return HTTPException(status_code=400, detail=str(exc))


async def pipeline_is_busy(workspace: str) -> bool:
    """Whether the workspace's document pipeline currently holds ``busy``.

    Best-effort snapshot read of the workspace's ``pipeline_status`` shared
    dict — the same signal ``check_pipeline_busy_or_raise`` gates admin
    writes on. Used to refuse removal/eviction of a workspace mid-ingestion.

    Args:
        workspace: The workspace to probe.

    Returns:
        True when the pipeline is busy for the workspace.
    """
    # Imported here, not at module level: shared storage is only live once the
    # server has initialized storages, and this probe runs exactly then.
    from lightrag.kg.shared_storage import get_namespace_data

    pipeline_status = await get_namespace_data("pipeline_status", workspace=workspace)
    return bool(pipeline_status.get("busy"))


class WorkspaceEntry(NamedTuple):
    """One workspace's bound pair: the rag instance and its document manager.

    One key space, not two: the rag and the doc_manager a workspace serves
    are created together and never rebound, so a caller can never end up
    serving one workspace's documents with another workspace's rag.
    """

    rag: LightRAG
    doc_manager: DocumentManager


class WorkspaceRegistry:
    """One LightRAG instance and one DocumentManager per workspace, per process.

    Entries are created lazily (``get_or_create``) and capped LRU
    (``max_workspaces``, ``None`` = unbounded). Creation is serialized by one
    ``asyncio.Lock`` with a double check inside the critical section, so
    concurrent requests for one workspace can never build two instances.

    Args:
        rag_factory: Builds a workspace's LightRAG; may await.
        doc_manager_factory: Builds the workspace's DocumentManager; sync.
        max_workspaces: LRU cap on live entries; ``None`` unbounded. A cap of
            less than 1 is treated as unbounded.
        initial_entries: Entries built before the registry existed (the
            default workspace's instance from ``create_app``); adopted, never
            rebuilt, so the single-instance invariant holds.
    """

    def __init__(
        self,
        rag_factory: Callable[[str], Awaitable[LightRAG]],
        doc_manager_factory: Callable[[str], DocumentManager],
        max_workspaces: int | None = None,
        initial_entries: dict[str, WorkspaceEntry] | None = None,
    ) -> None:
        if max_workspaces is not None and max_workspaces < 1:
            logger.warning(
                "Registry cap %s is not a positive count; serving an unbounded registry",
                max_workspaces,
            )
            max_workspaces = None
        self._rag_factory = rag_factory
        self._doc_manager_factory = doc_manager_factory
        self._max_workspaces = max_workspaces
        self._entries: OrderedDict[str, WorkspaceEntry] = OrderedDict(
            (workspace, entry) for workspace, entry in (initial_entries or {}).items()
        )
        self._lock = asyncio.Lock()

    async def get_or_create(self, workspace: str) -> WorkspaceEntry:
        """Return the workspace's entry, building it on first use.

        A legal but never-seen workspace is created transparently here — the
        lazy auto-creation the data endpoints rely on. Concurrent callers for
        one workspace serialize on the registry lock, and the second one
        finds the entry the first built, so exactly one instance ever
        exists.

        Args:
            workspace: The workspace to resolve; validated fail-closed.

        Returns:
            The workspace's entry.

        Raises:
            InvalidWorkspaceError: The workspace name is not legal.
        """
        validate_workspace_name(workspace)
        async with self._lock:
            entry = self._entries.get(workspace)
            if entry is not None:
                self._entries.move_to_end(workspace)
                return entry
            rag = await self._rag_factory(workspace)
            doc_manager = self._doc_manager_factory(workspace)
            entry = WorkspaceEntry(rag=rag, doc_manager=doc_manager)
            self._entries[workspace] = entry
            await self._evict_lru_locked()
            return entry

    async def create(self, workspace: str) -> WorkspaceEntry:
        """Preheat a workspace: build its entry if absent, return it either way.

        Idempotent, so a preheat line can be called repeatedly.

        Raises:
            InvalidWorkspaceError: The workspace name is not legal.
        """
        return await self.get_or_create(workspace)

    def get(self, workspace: str) -> WorkspaceEntry | None:
        """The workspace's entry from the cache, or None when it has none.

        A synchronous cache read: callers must not build an instance as a
        side effect of reading.

        Raises:
            InvalidWorkspaceError: The workspace name is not legal.
        """
        validate_workspace_name(workspace)
        entry = self._entries.get(workspace)
        if entry is not None:
            self._entries.move_to_end(workspace)
        return entry

    def list_workspaces(self) -> list[str]:
        """Every workspace with a live entry, least-recently-used first."""
        return list(self._entries)

    async def remove(self, workspace: str) -> WorkspaceEntry:
        """Drop a workspace: refuse while its pipeline is busy, else finalize and forget.

        An unknown workspace raises ``WorkspaceNotFoundError`` (the API layer
        maps it to 404). A busy pipeline raises ``WorkspaceBusyError`` — the
        entry stays cached and the instance keeps serving. Otherwise the rag's
        storages are finalized first and the entry is dropped only after that
        succeeds, so a failed finalize leaves the workspace retryable. The
        whole removal holds the registry lock: two concurrent DELETEs for one
        workspace cannot double-finalize the same storages.

        Args:
            workspace: The workspace to remove; validated fail-closed.

        Returns:
            The removed entry.

        Raises:
            InvalidWorkspaceError: The workspace name is not legal.
            WorkspaceNotFoundError: The registry has no entry for the workspace.
            WorkspaceBusyError: The workspace's pipeline is busy.
        """
        validate_workspace_name(workspace)
        async with self._lock:
            entry = self._entries.get(workspace)
            if entry is None:
                raise WorkspaceNotFoundError(workspace)
            if await pipeline_is_busy(workspace):
                raise WorkspaceBusyError(
                    f"workspace {workspace!r} cannot be removed while its pipeline is busy"
                )
            await entry.rag.finalize_storages()
            del self._entries[workspace]
        return entry

    async def _evict_lru_locked(self) -> None:
        """Evict least-recently-used entries past the cap, under the lock.

        A busy workspace is never evicted: the cap is best-effort, the
        single-instance invariant is not. Finalizing under the lock also
        guarantees no new instance for an evicted workspace can be built
        while its storages are shutting down.
        """
        while (
            self._max_workspaces is not None
            and len(self._entries) > self._max_workspaces
        ):
            workspace, entry = next(iter(self._entries.items()))
            if await pipeline_is_busy(workspace):
                logger.warning(
                    "Workspace %s is busy; keeping it past the LRU cap", workspace
                )
                break
            await entry.rag.finalize_storages()
            del self._entries[workspace]
            logger.info(
                "Workspace %s evicted (LRU cap %d)",
                workspace,
                self._max_workspaces,
            )
