"""
This module contains all graph-related routes for the LightRAG API.
"""

from typing import Optional, Dict, Any
import traceback
from fastapi import APIRouter, Depends, Query, HTTPException, Request
from fastapi import params  # noqa: F401 — isinstance target for direct-call fallback
from pydantic import BaseModel, Field, field_validator, model_validator

from lightrag.api.workspace_registry import (
    WORKSPACE_HEADER,
    InvalidWorkspaceError,
    WorkspaceRegistry,
    resolve_workspace,
    workspace_rejection,
)
from lightrag.base import DeletionResult
from lightrag.exceptions import (
    AdminWriteHoldExceededError,
    DocumentGraphTooLargeError,
    PipelineReservationConflictError,
)
from lightrag.utils import logger
from lightrag.utils_graph import resolve_entity_name_for_lookup
from ..utils_api import get_combined_auth_dependency, internal_server_error
from .document_routes import check_pipeline_busy_or_raise


def _gate_refusal_to_http(exc: PipelineReservationConflictError) -> HTTPException:
    """Map a core-level admin-write gate refusal to the HTTP status it means.

    ``LightRAG._admin_write_gate`` raises
    ``AdminWriteGateRefusedError`` -- a ``PipelineReservationConflictError`` --
    when an admin write cannot proceed: another admin write held the workspace
    admin lock past its acquire timeout, or the pipeline holds ``busy`` /
    ``scanning``. Both are bounded windows the client should retry (409), told
    apart by the stable leading phrase of the ``detail`` text
    (``ADMIN_WRITE_LOCK_BUSY_PREFIX`` vs ``ADMIN_WRITE_PIPELINE_BUSY_PREFIX`` in
    ``lightrag.exceptions``); a workspace fenced for recovery is 503, as in
    ``check_pipeline_busy_or_raise``. The message is the gate's own wording,
    which names no internal paths or hosts.
    """
    return HTTPException(
        status_code=503 if exc.recovery_required else 409, detail=str(exc)
    )


def _hold_exceeded_to_http(
    exc: AdminWriteHoldExceededError, context: str
) -> HTTPException:
    """Map the admin-write hold ceiling's expiry to an ACTIONABLE HTTP 500.

    ``AdminWriteHoldExceededError`` is a ``TimeoutError``, so it is not a
    ``PipelineReservationConflictError`` and the generic ``except Exception``
    below would otherwise route it through ``internal_server_error`` -- whose
    body is a generic message plus a correlation id, by design. That would drop
    the one thing the caller has to act on: whether the storage commit was
    allowed to finish, and that the object must be re-read before the edit is
    retried. A client does not read server logs, so a blind retry into "entity
    already exists" or a re-applied edit is exactly what it would do next.

    500, not 503 or 504: the operation failed loud, and a
    retry-suggesting status is the wrong signal for a write that may already be
    durable.

    Exposing the message is safe and is not the CWE-209 case
    ``internal_server_error`` guards: this text is entirely self-authored --
    the operation name, the ceiling in seconds, the environment variable that
    sets it, and what to do next -- and names no host, path, credential or
    query. The 400 and 409 paths in this module already pass self-authored
    messages through the same way. The full exception is still logged
    server-side by the caller.
    """
    logger.error(f"Admin-write hold ceiling exceeded {context}: {exc}")
    return HTTPException(status_code=500, detail=str(exc))


def _failed_deletion_status(result: DeletionResult) -> int:
    """HTTP status for a ``fail`` deletion: 400 when it was refused on its
    arguments (the helper says so through ``status_code``), else 500."""
    return 400 if result.status_code == 400 else 500


def _require_nonempty_entity_name(entity_name: str) -> str:
    """Strip and reject blank names so create/update match delete routes."""
    if not entity_name or not entity_name.strip():
        raise ValueError("Entity name cannot be empty")
    return entity_name.strip()


class EntityUpdateRequest(BaseModel):
    entity_name: str
    updated_data: Dict[str, Any]
    allow_rename: bool = False
    allow_merge: bool = False

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)

    @model_validator(mode="after")
    def validate_rename_target_name(self) -> "EntityUpdateRequest":
        # Rename payloads put the new name in updated_data["entity_name"].
        if "entity_name" not in self.updated_data:
            return self
        new_name = self.updated_data["entity_name"]
        if not isinstance(new_name, str):
            raise ValueError("Entity name cannot be empty")
        self.updated_data["entity_name"] = _require_nonempty_entity_name(new_name)
        return self


class RelationUpdateRequest(BaseModel):
    source_id: str
    target_id: str
    updated_data: Dict[str, Any]

    @field_validator("source_id", "target_id", mode="after")
    @classmethod
    def validate_endpoint_names(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class EntityMergeRequest(BaseModel):
    entities_to_change: list[str] = Field(
        ...,
        description="List of entity names to be merged and deleted. These are typically duplicate or misspelled entities.",
        min_length=1,
        examples=[["Elon Msk", "Ellon Musk"]],
    )
    entity_to_change_into: str = Field(
        ...,
        description="Target entity name that will receive all relationships from the source entities. An existing entity is preserved and merged; a missing target is created.",
        min_length=1,
        examples=["Elon Musk"],
    )

    @field_validator("entities_to_change", mode="after")
    @classmethod
    def validate_entities_to_change(cls, entities: list[str]) -> list[str]:
        return [_require_nonempty_entity_name(name) for name in entities]

    @field_validator("entity_to_change_into", mode="after")
    @classmethod
    def validate_entity_to_change_into(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class EntityCreateRequest(BaseModel):
    entity_name: str = Field(
        ...,
        description="Unique name for the new entity",
        min_length=1,
        examples=["Tesla"],
    )
    entity_data: Dict[str, Any] = Field(
        ...,
        description="Dictionary containing entity properties. Common fields include 'description' and 'entity_type'.",
        examples=[
            {
                "description": "Electric vehicle manufacturer",
                "entity_type": "ORGANIZATION",
            }
        ],
    )

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class DeleteEntityRequest(BaseModel):
    entity_name: str = Field(..., description="The name of the entity to delete.")

    @field_validator("entity_name", mode="after")
    @classmethod
    def validate_entity_name(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class DeleteRelationRequest(BaseModel):
    source_entity: str = Field(..., description="The name of the source entity.")
    target_entity: str = Field(..., description="The name of the target entity.")

    @field_validator("source_entity", "target_entity", mode="after")
    @classmethod
    def validate_entity_names(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


class RelationCreateRequest(BaseModel):
    source_entity: str = Field(
        ...,
        description="Name of the source entity. This entity must already exist in the knowledge graph.",
        min_length=1,
        examples=["Elon Musk"],
    )
    target_entity: str = Field(
        ...,
        description="Name of the target entity. This entity must already exist in the knowledge graph.",
        min_length=1,
        examples=["Tesla"],
    )
    relation_data: Dict[str, Any] = Field(
        ...,
        description=(
            "Relationship properties. Weight is the distinct-source evidence "
            "floor plus an optional boost and cannot be below the number of "
            "distinct real source_id values. Omit source_id for a source-less "
            "non-negative fractional weight."
        ),
        examples=[
            {
                "description": "Elon Musk is the CEO of Tesla",
                "keywords": "CEO, founder",
                "weight": 1.0,
            }
        ],
    )

    @field_validator("source_entity", "target_entity", mode="after")
    @classmethod
    def validate_entity_names(cls, entity_name: str) -> str:
        return _require_nonempty_entity_name(entity_name)


def create_graph_routes(
    rag,
    api_key: Optional[str] = None,
    workspace_registry: Optional[WorkspaceRegistry] = None,
):
    """Register the graph routes, resolving the request's workspace per request.

    The factory keeps its historical call shape
    (``create_graph_routes(rag, api_key=...)``): with a registry wired, a
    request carrying no ``LIGHTRAG-WORKSPACE`` header -- or naming the server's
    default workspace -- is served by the registry's adopted entry for it;
    a request naming another legal workspace is served by an instance the
    registry's ``get_or_create`` builds lazily and caches, so no data endpoint
    ever answers 404/400 merely because that workspace has not been used
    before (Wave 0 workspace contract). Without a registry the injected
    ``rag`` serves every request: the previous single-workspace behavior.

    ``workspace_registry`` is the ``WorkspaceRegistry`` the server's lifespan
    constructs and mounts on ``app.state``; passed explicitly it wins, else
    ``app.state.registry`` is read per request. A factory without a registry
    keeps its previous single-rag behavior.
    """
    # Fresh router per call. A module-level instance would accumulate
    # duplicate routes when the factory is invoked more than once in the
    # same process (e.g. across tests), which triggers FastAPI's
    # "Duplicate Operation ID" warnings.
    router = APIRouter(tags=["graph"])

    combined_auth = get_combined_auth_dependency(api_key)

    async def resolve_graph_workspace_rag(request: Request) -> Any:
        """Resolve this request's rag for its workspace, once.

        A handler parameter dependency, so it runs after auth (the route's
        decorator dependencies resolve before the handler's own parameters)
        and before any handler-body await — the ingress and namespace handles
        a workspace's rag needs are never lazily resolved inside a lock
        critical section.

        The workspace is resolved fail-closed: a header naming an illegal
        workspace is a 400, a missing or blank header falls back to the
        factory rag's workspace. The registry — passed in via
        ``workspace_registry`` or read from ``app.state``, where the server's
        lifespan constructs it — supplies the workspace's rag through
        ``get_or_create``: a legal but never-seen workspace is created
        transparently (the data endpoints' lazy auto-create; an unknown one
        is never a 404). Without a registry the factory rag serves every
        request: the previous single-workspace behavior, unchanged.
        """
        try:
            workspace = resolve_workspace(
                request.headers.get(WORKSPACE_HEADER), getattr(rag, "workspace", "")
            )
        except InvalidWorkspaceError as exc:
            raise workspace_rejection(exc) from exc
        registry = workspace_registry or getattr(request.app.state, "registry", None)
        if registry is None:
            resolved_rag: Any = rag
        else:
            try:
                resolved_rag = (await registry.get_or_create(workspace)).rag
            except ValueError as exc:
                # The registry re-validates the name fail-closed; its
                # InvalidWorkspaceError (a ValueError) maps to the same 400
                # resolve_workspace's rejection takes.
                raise workspace_rejection(exc) from exc
        return resolved_rag

    def _adopt_graph_workspace_rag(resolved: Any) -> Any:
        """Normalize a handler's ``workspace_rag`` parameter.

        Through FastAPI the parameter is the resolved rag. A DIRECT call of
        the endpoint function (test rigs resolve no dependencies) leaves the
        ``Depends`` default in place, and that call is served the factory
        rag — the single-workspace behavior.
        """
        if isinstance(resolved, params.Depends):
            return rag
        return resolved

    @router.get("/graph/label/list", dependencies=[Depends(combined_auth)])
    async def get_graph_labels(
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Get all graph labels

        Returns:
            List[str]: List of graph labels
        """
        try:
            return await rag.get_graph_labels()
        except Exception as e:
            logger.error(f"Error getting graph labels: {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/label/popular", dependencies=[Depends(combined_auth)])
    async def get_popular_labels(
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
        limit: int = Query(
            300, description="Maximum number of popular labels to return", ge=1, le=1000
        ),
    ):
        """
        Get popular labels by node degree (most connected entities)

        Args:
            limit (int): Maximum number of labels to return (default: 300, max: 1000)

        Returns:
            List[str]: List of popular labels sorted by degree (highest first)
        """
        rag = _adopt_graph_workspace_rag(workspace_rag)
        try:
            return await rag.chunk_entity_relation_graph.get_popular_labels(limit)
        except Exception as e:
            logger.error(f"Error getting popular labels: {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/label/search", dependencies=[Depends(combined_auth)])
    async def search_labels(
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
        q: str = Query(..., description="Search query string"),
        limit: int = Query(
            50, description="Maximum number of search results to return", ge=1, le=100
        ),
    ):
        """
        Search labels with fuzzy matching

        Args:
            q (str): Search query string
            limit (int): Maximum number of results to return (default: 50, max: 100)

        Returns:
            List[str]: List of matching labels sorted by relevance
        """
        rag = _adopt_graph_workspace_rag(workspace_rag)
        try:
            return await rag.chunk_entity_relation_graph.search_labels(q, limit)
        except Exception as e:
            logger.error(f"Error searching labels with query '{q}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graphs", dependencies=[Depends(combined_auth)])
    async def get_knowledge_graph(
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
        label: str = Query(..., description="Label to get knowledge graph for"),
        max_depth: int = Query(3, description="Maximum depth of graph", ge=1),
        max_nodes: int = Query(1000, description="Maximum nodes to return", ge=1),
    ):
        """
        Retrieve a connected subgraph of nodes where the label includes the specified label.
        When reducing the number of nodes, the prioritization criteria are as follows:
            1. Hops(path) to the staring node take precedence
            2. Followed by the degree of the nodes

        Args:
            label (str): Label of the starting node
            max_depth (int, optional): Maximum depth of the subgraph,Defaults to 3
            max_nodes: Maxiumu nodes to return

        Returns:
            Dict[str, List[str]]: Knowledge graph for label
        """
        rag = _adopt_graph_workspace_rag(workspace_rag)
        try:
            # Log the label parameter to check for leading spaces
            logger.debug(
                f"get_knowledge_graph called with label: '{label}' (length: {len(label)}, repr: {repr(label)})"
            )

            # Same resolution as the write paths: a spelling POST
            # /graph/entity/create accepted must address the stored node here
            # too, not return an empty subgraph.
            resolved_label = await resolve_entity_name_for_lookup(
                rag.chunk_entity_relation_graph, label
            )
            # "*" selects the whole graph and is not an entity name: only the
            # caller's own "*" may select it, never a spelling that merely
            # normalizes to it (" * ", '"*"', a full-width asterisk).
            if resolved_label == "*" and label != "*":
                resolved_label = label
            return await rag.get_knowledge_graph(
                node_label=resolved_label,
                max_depth=max_depth,
                max_nodes=max_nodes,
            )
        except Exception as e:
            logger.error(f"Error getting knowledge graph for label '{label}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.get("/graph/document", dependencies=[Depends(combined_auth)])
    async def get_document_graph(
        doc_id: str = Query(..., min_length=1, description="Document id"),
    ):
        """
        List the entities and relations one document contributed, by name.

        Read-only point-in-time snapshot. ``exclusive_*`` are the objects
        deleting the document removes, ``shared_*`` the ones it keeps, and
        ``missing_*`` names the document recorded that are no longer in the
        graph; the three are disjoint. ``removed_with_endpoint_relations``
        lists the edges the document's rows do not name that deletion removes
        with an exclusive endpoint. ``exclusive_*`` / ``shared_*`` /
        ``removed_with_endpoint_relations`` are null when the document has no
        chunk list. ``anchors_found`` is false when
        the document has no extraction rows yet.

        Args:
            doc_id (str): Document id

        Returns:
            DocumentGraph. 404 for an unknown doc_id; 413 when the document
            names more objects than one response may list.
        """
        try:
            result = await rag.aget_document_graph(doc_id)
        except DocumentGraphTooLargeError as e:
            raise HTTPException(
                status_code=413,
                detail={
                    "message": str(e),
                    "entity_count": e.entity_count,
                    "relation_count": e.relation_count,
                    "limit": e.limit,
                },
            ) from e
        except Exception as e:
            logger.error(f"Error getting document graph for '{doc_id}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)
        if result is None:
            raise HTTPException(
                status_code=404, detail=f"Document '{doc_id}' not found"
            )
        return result

    @router.get("/graph/entity/exists", dependencies=[Depends(combined_auth)])
    async def check_entity_exists(
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
        name: str = Query(..., description="Entity name to check"),
    ):
        """
        Check if an entity with the given name exists in the knowledge graph

        Args:
            name (str): Name of the entity to check

        Returns:
            Dict[str, bool]: Dictionary with 'exists' key indicating if entity exists
        """
        rag = _adopt_graph_workspace_rag(workspace_rag)
        try:
            # Same resolution as the write paths, so a name POST /graph/entity/create
            # accepted reports as existing.
            resolved = await resolve_entity_name_for_lookup(
                rag.chunk_entity_relation_graph, name
            )
            exists = await rag.chunk_entity_relation_graph.has_node(resolved)
            return {"exists": exists}
        except Exception as e:
            logger.error(f"Error checking entity existence for '{name}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/entity/edit", dependencies=[Depends(combined_auth)])
    async def update_entity(
        request: EntityUpdateRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Update an entity's properties in the knowledge graph

        This endpoint allows updating entity properties, including renaming entities.
        When renaming to an existing entity name, the behavior depends on allow_merge:

        Args:
            request (EntityUpdateRequest): Request containing:
                - entity_name (str): Name of the entity to update
                - updated_data (Dict[str, Any]): Properties to update. Only
                  entity_name (rename target), entity_type, description,
                  source_id and file_path are accepted, each as a string; any
                  other key or a non-string value is rejected with 400.
                - allow_rename (bool): Whether to allow entity renaming (default: False)
                - allow_merge (bool): Whether to merge into existing entity when renaming
                                     causes name conflict (default: False)

        Returns:
            Dict with the following structure:
            {
                "status": "success",
                "message": "Entity updated successfully" | "Entity merged successfully into 'target_name'",
                "data": {
                    "entity_name": str,        # Final entity name
                    "description": str,        # Entity description
                    "entity_type": str,        # Entity type
                    "source_id": str,         # Source chunk IDs
                    ...                       # Other entity properties
                },
                "operation_summary": {
                    "merged": bool,           # Whether entity was merged into another
                    "merge_status": str,      # "success" | "failed" | "not_attempted"
                    "merge_error": str | None, # Error message if merge failed
                    "operation_status": str,  # "success" | "partial_success" | "failure"
                    "target_entity": str | None, # Target entity name if renaming/merging
                    "final_entity": str,      # Final entity name after operation
                    "renamed": bool           # Whether entity was renamed
                }
            }

        operation_status values explained:
            - "success": All operations completed successfully
                * For simple updates: entity properties updated
                * For renames: entity renamed successfully
                * For merges: non-name updates applied AND merge completed

            - "partial_success": Update succeeded but merge failed
                * Non-name property updates were applied successfully
                * Merge operation failed (entity not merged)
                * Original entity still exists with updated properties
                * Use merge_error for failure details

            - "failure": Operation failed completely
                * If merge_status == "failed": Merge attempted but both update and merge failed
                * If merge_status == "not_attempted": Regular update failed
                * No changes were applied to the entity

        merge_status values explained:
            - "success": Entity successfully merged into target entity
            - "failed": Merge operation was attempted but failed
            - "not_attempted": No merge was attempted (normal update/rename)

        Behavior when renaming to an existing entity:
            - If allow_merge=False: Raises ValueError with 400 status (default behavior)
            - If allow_merge=True: Automatically merges the source entity into the existing target entity,
                                  preserving all relationships and applying non-name updates first

        Example Request (simple update):
            POST /graph/entity/edit
            {
                "entity_name": "Tesla",
                "updated_data": {"description": "Updated description"},
                "allow_rename": false,
                "allow_merge": false
            }

        Example Response (simple update success):
            {
                "status": "success",
                "message": "Entity updated successfully",
                "data": { ... },
                "operation_summary": {
                    "merged": false,
                    "merge_status": "not_attempted",
                    "merge_error": null,
                    "operation_status": "success",
                    "target_entity": null,
                    "final_entity": "Tesla",
                    "renamed": false
                }
            }

        Example Request (rename with auto-merge):
            POST /graph/entity/edit
            {
                "entity_name": "Elon Msk",
                "updated_data": {
                    "entity_name": "Elon Musk",
                    "description": "Corrected description"
                },
                "allow_rename": true,
                "allow_merge": true
            }

        Example Response (merge success):
            {
                "status": "success",
                "message": "Entity merged successfully into 'Elon Musk'",
                "data": { ... },
                "operation_summary": {
                    "merged": true,
                    "merge_status": "success",
                    "merge_error": null,
                    "operation_status": "success",
                    "target_entity": "Elon Musk",
                    "final_entity": "Elon Musk",
                    "renamed": true
                }
            }

        Example Response (partial success - update succeeded but merge failed):
            {
                "status": "success",
                "message": "Entity updated successfully",
                "data": { ... },  # Data reflects updated "Elon Msk" entity
                "operation_summary": {
                    "merged": false,
                    "merge_status": "failed",
                    "merge_error": "Target entity locked by another operation",
                    "operation_status": "partial_success",
                    "target_entity": "Elon Musk",
                    "final_entity": "Elon Msk",  # Original entity still exists
                    "renamed": true
                }
            }
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.aedit_entity(
                entity_name=request.entity_name,
                updated_data=request.updated_data,
                allow_rename=request.allow_rename,
                allow_merge=request.allow_merge,
            )

            # Extract operation_summary from result, with fallback for backward compatibility
            operation_summary = result.get(
                "operation_summary",
                {
                    "merged": False,
                    "merge_status": "not_attempted",
                    "merge_error": None,
                    "operation_status": "success",
                    "target_entity": None,
                    "final_entity": request.updated_data.get(
                        "entity_name", request.entity_name
                    ),
                    "renamed": request.updated_data.get(
                        "entity_name", request.entity_name
                    )
                    != request.entity_name,
                },
            )

            # Separate entity data from operation_summary for clean response
            entity_data = dict(result)
            entity_data.pop("operation_summary", None)

            # Generate appropriate response message based on merge status
            response_message = (
                f"Entity merged successfully into '{operation_summary['final_entity']}'"
                if operation_summary.get("merged")
                else "Entity updated successfully"
            )
            return {
                "status": "success",
                "message": response_message,
                "data": entity_data,
                "operation_summary": operation_summary,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded, f"updating entity '{request.entity_name}'"
            )
        except ValueError as ve:
            logger.error(
                f"Validation error updating entity '{request.entity_name}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(f"Error updating entity '{request.entity_name}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/relation/edit", dependencies=[Depends(combined_auth)])
    async def update_relation(
        request: RelationUpdateRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """Update a relation's properties in the knowledge graph

        Args:
            request (RelationUpdateRequest): Request containing source ID,
                target ID and updated data. Only description, keywords,
                source_id and file_path (strings) and weight (number) are
                accepted in updated_data; any other key or a value of the wrong
                shape is rejected with 400. The complete updated relation must
                keep weight at or above its distinct-source evidence count;
                set source_id to an empty string in the same edit before
                assigning a smaller fractional weight.

        Returns:
            Dict: Updated relation information
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.aedit_relation(
                source_entity=request.source_id,
                target_entity=request.target_id,
                updated_data=request.updated_data,
            )
            return {
                "status": "success",
                "message": "Relation updated successfully",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"updating relation between '{request.source_id}' and "
                    f"'{request.target_id}'"
                ),
            )
        except ValueError as ve:
            logger.error(
                f"Validation error updating relation between '{request.source_id}' and '{request.target_id}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(
                f"Error updating relation between '{request.source_id}' and '{request.target_id}': {str(e)}"
            )
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/entity/create", dependencies=[Depends(combined_auth)])
    async def create_entity(
        request: EntityCreateRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Create a new entity in the knowledge graph

        This endpoint creates a new entity node in the knowledge graph with the specified
        properties. The system automatically generates vector embeddings for the entity
        to enable semantic search and retrieval.

        Request Body:
            entity_name (str): Unique name identifier for the entity
            entity_data (dict): Entity properties including:
                - description (str): Textual description of the entity
                - entity_type (str): Category/type of the entity (e.g., PERSON, ORGANIZATION, LOCATION)
                - source_id (str): Related chunk_id from which the description originates
                - Additional custom properties as needed

        Response Schema:
            {
                "status": "success",
                "message": "Entity 'Tesla' created successfully",
                "data": {
                    "entity_name": "Tesla",
                    "description": "Electric vehicle manufacturer",
                    "entity_type": "ORGANIZATION",
                    "source_id": "chunk-123<SEP>chunk-456"
                    ... (other entity properties)
                }
            }

        HTTP Status Codes:
            200: Entity created successfully
            400: Invalid request (e.g., missing required fields, duplicate entity)
            500: Internal server error

        Example Request:
            POST /graph/entity/create
            {
                "entity_name": "Tesla",
                "entity_data": {
                    "description": "Electric vehicle manufacturer",
                    "entity_type": "ORGANIZATION"
                }
            }
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            # Use the proper acreate_entity method which handles:
            # - Graph lock for concurrency
            # - Vector embedding creation in entities_vdb
            # - Metadata population and defaults
            # - Index consistency via _edit_entity_done
            result = await rag.acreate_entity(
                entity_name=request.entity_name,
                entity_data=request.entity_data,
            )
            created_entity_name = result.get("entity_name", request.entity_name)

            return {
                "status": "success",
                "message": f"Entity '{created_entity_name}' created successfully",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded, f"creating entity '{request.entity_name}'"
            )
        except ValueError as ve:
            logger.error(
                f"Validation error creating entity '{request.entity_name}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(f"Error creating entity '{request.entity_name}': {str(e)}")
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/relation/create", dependencies=[Depends(combined_auth)])
    async def create_relation(
        request: RelationCreateRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Create a new relationship between two entities in the knowledge graph

        This endpoint establishes an undirected relationship between two existing entities.
        The provided source/target order is accepted for convenience, but the backend
        stored edge is undirected and may be returned with the entities swapped.
        Both entities must already exist in the knowledge graph. The system automatically
        generates vector embeddings for the relationship to enable semantic search and graph traversal.

        Prerequisites:
            - Both source_entity and target_entity must exist in the knowledge graph
            - Use /graph/entity/create to create entities first if they don't exist

        Request Body:
            source_entity (str): Name of the source entity (relationship origin)
            target_entity (str): Name of the target entity (relationship destination)
            relation_data (dict): Relationship properties including:
                - description (str): Textual description of the relationship
                - keywords (str): Comma-separated keywords describing the relationship type
                - source_id (str): Distinct evidence chunk IDs separated by <SEP>;
                  omit for a source-less relation
                - weight (float): Evidence-count floor plus an optional importance
                  boost (default: 1.0); must be non-negative and no smaller than
                  the number of distinct real source IDs
                - Additional custom properties as needed

        Response Schema:
            {
                "status": "success",
                "message": "Relation created successfully between 'Elon Musk' and 'Tesla'",
                "data": {
                    "src_id": "Elon Musk",
                    "tgt_id": "Tesla",
                    "description": "Elon Musk is the CEO of Tesla",
                    "keywords": "CEO, founder",
                    "source_id": "chunk-123<SEP>chunk-456",
                    "weight": 2.0,
                    ... (other relationship properties)
                }
            }

        HTTP Status Codes:
            200: Relationship created successfully
            400: Invalid request (e.g., missing entities, invalid data, duplicate relationship)
            500: Internal server error

        Example Request:
            POST /graph/relation/create
            {
                "source_entity": "Elon Musk",
                "target_entity": "Tesla",
                "relation_data": {
                    "description": "Elon Musk is the CEO of Tesla",
                    "keywords": "CEO, founder",
                    "source_id": "chunk-123",
                    "weight": 1.0
                }
            }
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            # Use the proper acreate_relation method which handles:
            # - Graph lock for concurrency
            # - Entity existence validation
            # - Duplicate relation checks
            # - Vector embedding creation in relationships_vdb
            # - Index consistency via _edit_relation_done
            result = await rag.acreate_relation(
                source_entity=request.source_entity,
                target_entity=request.target_entity,
                relation_data=request.relation_data,
            )

            return {
                "status": "success",
                "message": f"Relation created successfully between '{request.source_entity}' and '{request.target_entity}'",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"creating relation between '{request.source_entity}' and "
                    f"'{request.target_entity}'"
                ),
            )
        except ValueError as ve:
            logger.error(
                f"Validation error creating relation between '{request.source_entity}' and '{request.target_entity}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(
                f"Error creating relation between '{request.source_entity}' and '{request.target_entity}': {str(e)}"
            )
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.post("/graph/entities/merge", dependencies=[Depends(combined_auth)])
    async def merge_entities(
        request: EntityMergeRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Merge multiple entities into a single entity, preserving all relationships

        This endpoint consolidates duplicate or misspelled entities while preserving the entire
        graph structure. It's particularly useful for cleaning up knowledge graphs after document
        processing or correcting entity name variations.

        What the Merge Operation Does:
            1. Deletes the specified source entities from the knowledge graph
            2. Transfers all relationships from source entities to the target entity
            3. Intelligently merges duplicate relationships (if multiple sources have the same relationship)
            4. Updates vector embeddings for accurate retrieval and search
            5. Preserves the complete graph structure and connectivity
            6. Maintains relationship properties and metadata

        Use Cases:
            - Fixing spelling errors in entity names (e.g., "Elon Msk" -> "Elon Musk")
            - Consolidating duplicate entities discovered after document processing
            - Merging name variations (e.g., "NY", "New York", "New York City")
            - Cleaning up the knowledge graph for better query performance
            - Standardizing entity names across the knowledge base

        Request Body:
            entities_to_change (list[str]): List of entity names to be merged and deleted
            entity_to_change_into (str): Target entity that will receive all relationships

        Response Schema:
            {
                "status": "success",
                "message": "Successfully merged 2 entities into 'Elon Musk'",
                "data": {
                    "merged_entity": "Elon Musk",
                    "deleted_entities": ["Elon Msk", "Ellon Musk"],
                    "relationships_transferred": 15,
                    ... (merge operation details)
                }
            }

        HTTP Status Codes:
            200: Entities merged successfully
            400: Invalid request (e.g., empty entity list, source entity doesn't exist,
                 or a name is empty after normalization)
            500: Internal server error

        Example Request:
            POST /graph/entities/merge
            {
                "entities_to_change": ["Elon Msk", "Ellon Musk"],
                "entity_to_change_into": "Elon Musk"
            }

        Note:
            - The target entity may already exist or may be a new canonical name
            - Source entities will be permanently deleted after the merge
            - This operation cannot be undone, so verify entity names before merging
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.amerge_entities(
                source_entities=request.entities_to_change,
                target_entity=request.entity_to_change_into,
            )
            merged_entity_name = result.get(
                "entity_name", request.entity_to_change_into
            )
            return {
                "status": "success",
                "message": f"Successfully merged {len(request.entities_to_change)} entities into '{merged_entity_name}'",
                "data": result,
            }
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"merging entities {request.entities_to_change} into "
                    f"'{request.entity_to_change_into}'"
                ),
            )
        except ValueError as ve:
            logger.error(
                f"Validation error merging entities {request.entities_to_change} into '{request.entity_to_change_into}': {str(ve)}"
            )
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(
                f"Error merging entities {request.entities_to_change} into '{request.entity_to_change_into}': {str(e)}"
            )
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.delete(
        "/graph/entity/delete",
        response_model=DeletionResult,
        dependencies=[Depends(combined_auth)],
    )
    async def delete_entity(
        request: DeleteEntityRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Delete an entity and all its relationships from the knowledge graph.

        Args:
            request (DeleteEntityRequest): The request body containing the entity name.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.

        Raises:
            HTTPException: If the entity is not found (404), an entity name
                cannot address any entity (400), or an error occurs (500).
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.adelete_by_entity(entity_name=request.entity_name)
            if result.status == "not_found":
                raise HTTPException(status_code=404, detail=result.message)
            if result.status == "fail":
                raise HTTPException(
                    status_code=_failed_deletion_status(result), detail=result.message
                )
            # Set doc_id to empty string since this is an entity operation, not document
            result.doc_id = ""
            return result
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded, f"deleting entity '{request.entity_name}'"
            )
        except Exception as e:
            error_msg = f"Error deleting entity '{request.entity_name}': {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    @router.delete(
        "/graph/relation/delete",
        response_model=DeletionResult,
        dependencies=[Depends(combined_auth)],
    )
    async def delete_relation(
        request: DeleteRelationRequest,
        workspace_rag: Any = Depends(resolve_graph_workspace_rag),
    ):
        rag = _adopt_graph_workspace_rag(workspace_rag)
        """
        Delete a relationship between two entities from the knowledge graph.

        Args:
            request (DeleteRelationRequest): The request body containing the source and target entity names.

        Returns:
            DeletionResult: An object containing the outcome of the deletion process.

        Raises:
            HTTPException: If the relation is not found (404), an entity name
                cannot address any entity (400), or an error occurs (500).
        """
        try:
            await check_pipeline_busy_or_raise(rag)
            result = await rag.adelete_by_relation(
                source_entity=request.source_entity,
                target_entity=request.target_entity,
            )
            if result.status == "not_found":
                raise HTTPException(status_code=404, detail=result.message)
            if result.status == "fail":
                raise HTTPException(
                    status_code=_failed_deletion_status(result), detail=result.message
                )
            # Set doc_id to empty string since this is a relation operation, not document
            result.doc_id = ""
            return result
        except HTTPException:
            raise
        except PipelineReservationConflictError as gate_refusal:
            raise _gate_refusal_to_http(gate_refusal)
        except AdminWriteHoldExceededError as hold_exceeded:
            raise _hold_exceeded_to_http(
                hold_exceeded,
                (
                    f"deleting relation from '{request.source_entity}' to "
                    f"'{request.target_entity}'"
                ),
            )
        except Exception as e:
            error_msg = f"Error deleting relation from '{request.source_entity}' to '{request.target_entity}': {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            raise internal_server_error(e)

    return router
