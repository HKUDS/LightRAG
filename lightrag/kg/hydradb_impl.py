"""HydraDB graph storage for LightRAG, over the HydraDB HTTPS query API.

Read docs/design/HydraDBGraphStorage.md before changing a query: every Cypher
shape in this module is one HydraDB's dialect accepts, and most of the obvious
alternatives are rejected by the server.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, final

import aiohttp
from dotenv import load_dotenv

from ..base import BaseGraphStorage
from ..constants import DEFAULT_MAX_GRAPH_NODES
from ..kg.shared_storage import get_data_init_lock
from ..types import KnowledgeGraph, KnowledgeGraphEdge, KnowledgeGraphNode
from ..utils import get_env_value, logger, validate_workspace

# use the .env that is inside the current folder
load_dotenv(dotenv_path=".env", override=False)

MAX_GRAPH_NODES = get_env_value("MAX_GRAPH_NODES", DEFAULT_MAX_GRAPH_NODES, int)

# HydraDB vertex and relationship ids are non-negative signed 64-bit integers.
_ID_MASK = (1 << 63) - 1

# Server limits, each enforced by HydraDB admission control: 1024 items per
# UNWIND batch, 4096 rows per page, 10000 values per IN list, 1 MiB per request
# body. The values below stay inside them with room for the request envelope.
_WRITE_BATCH_ITEMS = 500
_WRITE_BATCH_BYTES = 512 * 1024
_READ_BATCH_IDS = 1000
_PAGE_SIZE = 1024
_MAX_PAGE_SIZE = 4096

_RELATIONSHIP_TYPE = "LIGHTRAG_RELATES"
_PLAIN_WORKSPACE = re.compile(r"[A-Za-z0-9_]{1,64}")
_EDGE_DEFAULTS: dict[str, Any] = {
    "weight": 1.0,
    "source_id": None,
    "description": None,
    "keywords": None,
}


class HydraDBError(RuntimeError):
    """HydraDB refused a request or answered with something undecodable.

    ``code`` is HydraDB's error code (``invalid_request``,
    ``resource_exhausted``, ...) when the server sent one, else ``None``.
    """

    def __init__(
        self, message: str, *, status: int | None = None, code: str | None = None
    ):
        super().__init__(message)
        self.status = status
        self.code = code


class HydraDBIdentityCollisionError(HydraDBError):
    """Two different identities hash to one numeric HydraDB id.

    Raised instead of reading or overwriting the other identity's data. The
    write that detects it is refused before anything is sent.
    """


def hydradb_vertex_id(workspace: str, entity_id: str) -> int:
    """The HydraDB vertex id of ``entity_id`` in ``workspace``.

    Deterministic across processes and releases: the first 63 bits of
    SHA-256 over the UTF-8 workspace, a NUL byte, and the UTF-8 entity id.
    HydraDB ids are global to a graph, not scoped by label, so the workspace
    is part of the hashed identity.
    """
    digest = hashlib.sha256(
        workspace.encode("utf-8") + b"\x00" + entity_id.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") & _ID_MASK


def hydradb_relationship_id(source_vertex: int, target_vertex: int) -> int:
    """The HydraDB relationship id of the stored edge ``source -> target``."""
    digest = hashlib.sha256(f"{source_vertex}>{target_vertex}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") & _ID_MASK


def hydradb_workspace_label(workspace: str) -> str:
    """The node label that holds ``workspace``.

    A workspace made only of ASCII letters, digits and underscores is kept
    readable; any other name is replaced by a digest, because the label is
    interpolated into Cypher text and HydraDB takes no label parameters. The
    two prefixes differ, so the mapping stays one-to-one.
    """
    if _PLAIN_WORKSPACE.fullmatch(workspace):
        return f"LightRAG_ws_{workspace}"
    digest = hashlib.sha256(workspace.encode("utf-8")).hexdigest()[:32]
    return f"LightRAG_wh_{digest}"


def decode_hydradb_cell(cell: Any) -> Any:
    """Decode one typed result cell, refusing a type this module does not know.

    A null cell carries no ``value`` key. ``vertex_id`` and ``integer`` must
    hold a real ``int``: a ``bool`` or a float there is a protocol error, not
    a number to coerce.
    """
    if not isinstance(cell, dict) or "type" not in cell:
        raise HydraDBError(f"HydraDB result cell is not a typed value: {cell!r}")
    cell_type = cell["type"]
    if cell_type == "null":
        return None
    if "value" not in cell:
        raise HydraDBError(f"HydraDB {cell_type} cell has no value")
    value = cell["value"]
    if cell_type in ("vertex_id", "integer"):
        if isinstance(value, bool) or not isinstance(value, int):
            raise HydraDBError(f"HydraDB {cell_type} cell holds {value!r}")
        return value
    if cell_type == "string":
        if not isinstance(value, str):
            raise HydraDBError(f"HydraDB string cell holds {value!r}")
        return value
    if cell_type == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HydraDBError(f"HydraDB float cell holds {value!r}")
        return float(value)
    if cell_type == "boolean":
        if not isinstance(value, bool):
            raise HydraDBError(f"HydraDB boolean cell holds {value!r}")
        return value
    raise HydraDBError(f"Unsupported HydraDB result cell type: {cell_type!r}")


def _chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _write_batches(rows: list[dict[str, Any]]) -> Iterable[list[dict[str, Any]]]:
    """Split rows so each request respects the item and body-size limits."""
    batch: list[dict[str, Any]] = []
    size = 0
    for row in rows:
        row_size = len(json.dumps(row, ensure_ascii=False).encode("utf-8"))
        if batch and (
            len(batch) >= _WRITE_BATCH_ITEMS or size + row_size > _WRITE_BATCH_BYTES
        ):
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += row_size
    if batch:
        yield batch


def _load_properties(raw: Any, what: str) -> dict[str, Any]:
    if not isinstance(raw, str):
        raise HydraDBError(f"HydraDB {what} has no LightRAG property document")
    try:
        properties = json.loads(raw)
    except ValueError as e:
        raise HydraDBError(f"HydraDB {what} property document is not JSON") from e
    if not isinstance(properties, dict):
        raise HydraDBError(f"HydraDB {what} property document is not an object")
    return properties


@final
@dataclass
class HydraDBGraphStorage(BaseGraphStorage):
    """Graph storage on HydraDB. See docs/design/HydraDBGraphStorage.md.

    Rules a caller or maintainer will otherwise be caught by:

    * An entity's vertex id is a hash, so two identities can collide. Every
      read and write checks the stored identity and raises
      ``HydraDBIdentityCollisionError`` rather than answer for the wrong one.
    * An upsert merges new attributes over the stored ones by reading first.
      HydraDB has no transactions, so two concurrent upserts of ONE node or
      edge can lose one writer's attributes.
    * ``search_labels``, ``get_popular_labels`` and the ``*`` graph view scan
      the workspace client-side: HydraDB has no substring predicate and no
      label-ordered degree ranking.
    """

    def __init__(self, namespace, global_config, embedding_func, workspace=None):
        if not workspace or not str(workspace).strip():
            workspace = "base"
        super().__init__(
            namespace=namespace,
            workspace=workspace,
            global_config=global_config,
            embedding_func=embedding_func,
        )
        validate_workspace(self.workspace)
        self._label = hydradb_workspace_label(self.workspace)
        self._session: aiohttp.ClientSession | None = None
        self._url = ""
        self._cell_id = ""
        self._bookmark: str | None = None

    # ------------------------------------------------------------------ transport

    async def initialize(self):
        async with get_data_init_lock():
            if self._session is not None:
                return
            base_url = os.environ.get("HYDRADB_URL", "").strip().rstrip("/")
            if not base_url:
                raise ValueError("HYDRADB_URL is required for HydraDBGraphStorage")
            graph_id = os.environ.get("HYDRADB_GRAPH_ID", "").strip() or "default"
            headers = {
                "Content-Type": "application/json",
                "X-Graph-Namespace": os.environ.get("HYDRADB_NAMESPACE", "").strip()
                or "default",
            }
            token = os.environ.get("HYDRADB_AUTH_TOKEN", "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
            self._cell_id = os.environ.get("HYDRADB_CELL_ID", "").strip() or "cell-0"
            self._url = f"{base_url}/v1/graphs/{graph_id}/query"
            timeout = get_env_value("HYDRADB_TIMEOUT", 60.0, float)
            self._session = aiohttp.ClientSession(
                headers=headers, timeout=aiohttp.ClientTimeout(total=timeout)
            )
            try:
                await self._rows(f"MATCH (n:{self._label}) RETURN count(*)")
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Failed to connect to HydraDB at {base_url}: {e}"
                )
                await self.finalize()
                raise
            logger.info(
                f"[{self.workspace}] Connected to HydraDB at {base_url} "
                f"(graph {graph_id}, label {self._label})"
            )

    async def finalize(self):
        session, self._session = self._session, None
        if session is not None:
            await session.close()

    async def index_done_callback(self) -> None:
        # HydraDB commits every request on its own.
        pass

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError(
                "HydraDB session is not initialized. Call 'await initialize()' first."
            )
        try:
            async with self._session.post(self._url, json=body) as response:
                status = response.status
                text = await response.text()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise HydraDBError(f"HydraDB request failed: {e!r}") from e
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
            error = payload["error"]
            raise HydraDBError(
                f"HydraDB error {error.get('code')}: {error.get('message')}",
                status=status,
                code=error.get("code"),
            )
        if (
            status != 200
            or not isinstance(payload, dict)
            or not isinstance(payload.get("rows"), list)
        ):
            raise HydraDBError(
                f"Unexpected HydraDB response (HTTP {status}): {text[:200]}",
                status=status,
            )
        return payload

    async def _pages(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
        page_size: int = _PAGE_SIZE,
    ) -> AsyncIterator[list[list[Any]]]:
        """Yield decoded result pages until the server-held cursor is drained.

        The whole request is resent for each page with ``cursor`` and
        ``query_id`` added, as HydraDB requires. A page fetch consumes its
        page, so a failure mid-scan is raised, never retried.
        """
        body: dict[str, Any] = {
            "cell_id": self._cell_id,
            "query": query,
            "page_size": page_size,
        }
        if parameters:
            body["parameters"] = parameters
        if self._bookmark:
            body["bookmark"] = self._bookmark
        while True:
            payload = await self._post(body)
            yield [[decode_hydradb_cell(c) for c in row] for row in payload["rows"]]
            cursor = payload.get("next_cursor")
            if cursor is None:
                return
            body["cursor"] = cursor
            body["query_id"] = payload.get("query_id")

    async def _rows(
        self, query: str, parameters: dict[str, Any] | None = None
    ) -> list[list[Any]]:
        rows: list[list[Any]] = []
        async for page in self._pages(query, parameters):
            rows.extend(page)
        return rows

    async def _write(self, query: str, parameters: dict[str, Any]) -> None:
        """Run a mutation and keep its bookmark so later reads observe it."""
        body = {"cell_id": self._cell_id, "query": query, "parameters": parameters}
        payload = await self._post(body)
        bookmark = payload.get("bookmark")
        if isinstance(bookmark, str) and bookmark:
            self._bookmark = bookmark

    # ------------------------------------------------------------------ identity

    def _vid(self, entity_id: str) -> int:
        return hydradb_vertex_id(self.workspace, entity_id)

    def _vertex_ids(self, entity_ids: Iterable[str]) -> dict[int, str]:
        """Map vertex id -> entity id, refusing two requested ids that collide."""
        by_vertex: dict[int, str] = {}
        for entity_id in entity_ids:
            vertex = self._vid(entity_id)
            other = by_vertex.setdefault(vertex, entity_id)
            if other != entity_id:
                raise HydraDBIdentityCollisionError(
                    f"[{self.workspace}] Entities {other!r} and {entity_id!r} map "
                    f"to the same HydraDB vertex id {vertex}"
                )
        return by_vertex

    def _check_identity(self, vertex: int, expected: str, stored: Any) -> None:
        if stored != expected:
            raise HydraDBIdentityCollisionError(
                f"[{self.workspace}] HydraDB vertex {vertex} holds entity "
                f"{stored!r}, not {expected!r}"
            )

    def _stored_pair(self, source: str, target: str) -> tuple[int, int]:
        """The single stored direction of the undirected edge: low id -> high id."""
        a, b = self._vid(source), self._vid(target)
        return (a, b) if a <= b else (b, a)

    async def _fetch_nodes(self, entity_ids: Iterable[str]) -> dict[str, dict]:
        """Property documents of the requested entities that exist."""
        by_vertex = self._vertex_ids(entity_ids)
        found: dict[str, dict] = {}
        query = (
            f"MATCH (n:{self._label}) WHERE n.id IN $ids "
            "RETURN n.id, n.entity_id, n.data"
        )
        for ids in _chunks(list(by_vertex), _READ_BATCH_IDS):
            for vertex, stored, raw in await self._rows(query, {"ids": list(ids)}):
                entity_id = by_vertex[vertex]
                self._check_identity(vertex, entity_id, stored)
                found[entity_id] = _load_properties(raw, f"vertex {vertex}")
        return found

    # --------------------------------------------------------------------- nodes

    async def has_node(self, node_id: str) -> bool:
        return node_id in await self._fetch_nodes([node_id])

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        return set(await self._fetch_nodes(node_ids))

    async def get_node(self, node_id: str) -> dict[str, str] | None:
        return (await self._fetch_nodes([node_id])).get(node_id)

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        return await self._fetch_nodes(node_ids)

    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        await self.upsert_nodes_batch([(node_id, node_data)])

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        if not nodes:
            return
        merged: dict[str, dict] = {}
        for entity_id, data in nodes:
            merged.setdefault(entity_id, {}).update(data)
        by_vertex = self._vertex_ids(merged)

        # Ids are global to the graph, so the preflight is NOT label-anchored:
        # it must see a vertex another workspace or application already owns.
        preflight = (
            "MATCH (n) WHERE n.id IN $ids RETURN n.id, n.entity_id, n.workspace, n.data"
        )
        for ids in _chunks(list(by_vertex), _READ_BATCH_IDS):
            rows = await self._rows(preflight, {"ids": list(ids)})
            for vertex, stored, workspace, raw in rows:
                entity_id = by_vertex[vertex]
                if workspace != self.workspace:
                    raise HydraDBIdentityCollisionError(
                        f"[{self.workspace}] HydraDB vertex {vertex} for entity "
                        f"{entity_id!r} is already used outside this workspace"
                    )
                self._check_identity(vertex, entity_id, stored)
                merged[entity_id] = {
                    **_load_properties(raw, f"vertex {vertex}"),
                    **merged[entity_id],
                }

        rows = [
            {
                "vertex": vertex,
                "entity_id": entity_id,
                "workspace": self.workspace,
                "data": json.dumps(merged[entity_id], ensure_ascii=False),
            }
            for vertex, entity_id in by_vertex.items()
        ]
        query = (
            "UNWIND $rows AS row MERGE (n {id: row.vertex}) "
            f"SET n:{self._label}, n.entity_id = row.entity_id, "
            "n.workspace = row.workspace, n.data = row.data"
        )
        for batch in _write_batches(rows):
            await self._write(query, {"rows": batch})

    async def delete_node(self, node_id: str) -> None:
        await self.remove_nodes([node_id])

    async def remove_nodes(self, nodes: list[str]):
        # Resolve through the label first so a colliding vertex of another
        # owner is never deleted: the batched delete itself is id-only.
        existing = await self._fetch_nodes(nodes)
        rows = [{"vertex": self._vid(entity_id)} for entity_id in existing]
        query = "UNWIND $rows AS row MATCH (n {id: row.vertex}) DETACH DELETE n"
        for batch in _write_batches(rows):
            await self._write(query, {"rows": batch})

    # --------------------------------------------------------------------- edges

    async def _fetch_edges(
        self, pairs: Iterable[tuple[str, str]]
    ) -> dict[tuple[int, int], dict]:
        """Property documents of the requested edges that exist, by stored pair."""
        return await self._fetch_edges_by_pair(
            [self._stored_pair(src, tgt) for src, tgt in pairs]
        )

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        return bool(await self._fetch_edges([(source_node_id, target_node_id)]))

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        pair = (source_node_id, target_node_id)
        return (await self.get_edges_batch([{"src": pair[0], "tgt": pair[1]}])).get(
            pair
        )

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], dict]:
        requested = [(pair["src"], pair["tgt"]) for pair in pairs]
        found = await self._fetch_edges(requested)
        result: dict[tuple[str, str], dict] = {}
        for src, tgt in requested:
            properties = found.get(self._stored_pair(src, tgt))
            if properties is not None:
                result[(src, tgt)] = {**_EDGE_DEFAULTS, **properties}
        return result

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        await self.upsert_edges_batch([(source_node_id, target_node_id, edge_data)])

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        if not edges:
            return
        merged: dict[tuple[int, int], dict] = {}
        for src, tgt, data in edges:
            merged.setdefault(self._stored_pair(src, tgt), {}).update(data)
        self._vertex_ids(name for src, tgt, _ in edges for name in (src, tgt))

        relationship_ids: dict[int, tuple[int, int]] = {}
        for pair in merged:
            relationship = hydradb_relationship_id(*pair)
            other = relationship_ids.setdefault(relationship, pair)
            if other != pair:
                raise HydraDBIdentityCollisionError(
                    f"[{self.workspace}] Edges {other} and {pair} map to the "
                    f"same HydraDB relationship id {relationship}"
                )

        stored = await self._fetch_edges_by_pair(list(merged))
        rows = [
            {
                "s": pair[0],
                "d": pair[1],
                "rid": relationship,
                "data": json.dumps(
                    {**stored.get(pair, {}), **merged[pair]}, ensure_ascii=False
                ),
            }
            for relationship, pair in relationship_ids.items()
        ]
        # Both endpoints are matched under the workspace label, so an edge
        # whose endpoint is missing is skipped, as on the other Cypher stores.
        query = (
            f"UNWIND $rows AS row MATCH (s:{self._label} {{id: row.s}}), "
            f"(d:{self._label} {{id: row.d}}) "
            f"MERGE (s)-[r:{_RELATIONSHIP_TYPE} {{id: row.rid}}]->(d) "
            "SET r.data = row.data"
        )
        for batch in _write_batches(rows):
            await self._write(query, {"rows": batch})

    async def _fetch_edges_by_pair(
        self, pairs: list[tuple[int, int]]
    ) -> dict[tuple[int, int], dict]:
        wanted = set(pairs)
        found: dict[tuple[int, int], dict] = {}
        # Two IN lists select the cross product of their members, so the rows
        # are filtered back down to the pairs that were asked for.
        query = (
            f"MATCH (a:{self._label})-[r:{_RELATIONSHIP_TYPE}]->(b) "
            "WHERE a.id IN $sources AND b.id IN $targets RETURN a.id, b.id, r.data"
        )
        for chunk in _chunks(sorted(wanted), _READ_BATCH_IDS):
            parameters = {
                "sources": sorted({s for s, _ in chunk}),
                "targets": sorted({t for _, t in chunk}),
            }
            for source, target, raw in await self._rows(query, parameters):
                if (source, target) in wanted:
                    found[(source, target)] = _load_properties(
                        raw, f"edge {source}->{target}"
                    )
        return found

    async def remove_edges(self, edges: list[tuple[str, str]]):
        # Only edges found under this workspace's label are deleted; the
        # batched delete itself is id-only.
        existing = await self._fetch_edges(edges)
        rows = [{"s": source, "d": target} for source, target in existing]
        query = (
            "UNWIND $rows AS row "
            f"MATCH (a {{id: row.s}})-[r:{_RELATIONSHIP_TYPE}]->(b {{id: row.d}}) "
            "DELETE r"
        )
        for batch in _write_batches(rows):
            await self._write(query, {"rows": batch})

    # ----------------------------------------------------------------- adjacency

    async def _incident_edges(
        self, vertices: Sequence[int]
    ) -> dict[int, list[tuple[str, str]]]:
        """Edges touching each vertex, as (vertex's entity, other entity).

        HydraDB patterns are directed, so each vertex is expanded outbound and
        inbound. A self-loop matches both and is kept from the outbound pass
        only.
        """
        incident: dict[int, list[tuple[str, str]]] = {v: [] for v in vertices}
        outbound = (
            f"MATCH (a:{self._label})-[r:{_RELATIONSHIP_TYPE}]->(b) "
            "WHERE a.id IN $ids RETURN a.id, b.id, a.entity_id, b.entity_id"
        )
        inbound = (
            f"MATCH (a)-[r:{_RELATIONSHIP_TYPE}]->(b:{self._label}) "
            "WHERE b.id IN $ids RETURN a.id, b.id, a.entity_id, b.entity_id"
        )
        for ids in _chunks(list(incident), _READ_BATCH_IDS):
            parameters = {"ids": list(ids)}
            for source, _, src_name, tgt_name in await self._rows(outbound, parameters):
                incident[source].append((src_name, tgt_name))
            for source, target, src_name, tgt_name in await self._rows(
                inbound, parameters
            ):
                if source != target:
                    incident[target].append((tgt_name, src_name))
        return incident

    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        if not await self.has_node(source_node_id):
            return None
        vertex = self._vid(source_node_id)
        return (await self._incident_edges([vertex]))[vertex]

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        by_vertex = self._vertex_ids(node_ids)
        incident = await self._incident_edges(list(by_vertex))
        return {by_vertex[vertex]: edges for vertex, edges in incident.items()}

    async def _degrees(self, vertices: Sequence[int]) -> dict[int, int]:
        degrees = dict.fromkeys(vertices, 0)
        outbound = (
            f"MATCH (a:{self._label})-[r:{_RELATIONSHIP_TYPE}]->(b) "
            "WHERE a.id IN $ids RETURN a.id, count(*)"
        )
        inbound = (
            f"MATCH (a)-[r:{_RELATIONSHIP_TYPE}]->(b:{self._label}) "
            "WHERE b.id IN $ids RETURN b.id, count(*)"
        )
        for ids in _chunks(list(degrees), _READ_BATCH_IDS):
            for query in (outbound, inbound):
                for vertex, count in await self._rows(query, {"ids": list(ids)}):
                    degrees[vertex] += count
        return degrees

    async def node_degree(self, node_id: str) -> int:
        return (await self.node_degrees_batch([node_id]))[node_id]

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        by_vertex = self._vertex_ids(node_ids)
        degrees = await self._degrees(list(by_vertex))
        return {by_vertex[vertex]: degree for vertex, degree in degrees.items()}

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        return (await self.edge_degrees_batch([(src_id, tgt_id)]))[(src_id, tgt_id)]

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        degrees = await self.node_degrees_batch(
            list({name for pair in edge_pairs for name in pair})
        )
        return {(src, tgt): degrees[src] + degrees[tgt] for src, tgt in edge_pairs}

    # ------------------------------------------------------------- whole graph

    async def iter_labels(self, batch_size: int) -> AsyncIterator[list[str]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        query = f"MATCH (n:{self._label}) RETURN n.entity_id"
        async for page in self._pages(query, page_size=min(batch_size, _MAX_PAGE_SIZE)):
            if page:
                yield [row[0] for row in page]

    async def get_all_labels(self) -> list[str]:
        labels: list[str] = []
        async for batch in self.iter_labels(_PAGE_SIZE):
            labels.extend(batch)
        return sorted(labels)

    async def get_all_nodes(self) -> list[dict]:
        query = f"MATCH (n:{self._label}) RETURN n.id, n.entity_id, n.data"
        nodes = []
        for vertex, entity_id, raw in await self._rows(query):
            node = _load_properties(raw, f"vertex {vertex}")
            node["id"] = entity_id
            nodes.append(node)
        return nodes

    async def iter_edges(self, batch_size: int) -> AsyncIterator[list[dict]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        # One stored direction per edge, so a directed scan lists each once.
        query = (
            f"MATCH (a:{self._label})-[r:{_RELATIONSHIP_TYPE}]->(b) "
            "RETURN a.entity_id, b.entity_id, r.data"
        )
        async for page in self._pages(query, page_size=min(batch_size, _MAX_PAGE_SIZE)):
            if page:
                yield [
                    {
                        **_load_properties(raw, f"edge {source!r}->{target!r}"),
                        "source": source,
                        "target": target,
                    }
                    for source, target, raw in page
                ]

    async def get_all_edges(self) -> list[dict]:
        edges: list[dict] = []
        async for batch in self.iter_edges(_PAGE_SIZE):
            edges.extend(batch)
        return edges

    async def _ranked_labels(self, limit: int) -> tuple[list[str], int]:
        """The ``limit`` best labels by (degree desc, label asc), and the node count.

        Connected entities are ranked first from two grouped edge scans; the
        isolated ones are read only when those come up short.
        """
        degrees: dict[str, int] = {}
        for query in (
            f"MATCH (a:{self._label})-[r:{_RELATIONSHIP_TYPE}]->(b) "
            "RETURN a.entity_id, count(*)",
            f"MATCH (a)-[r:{_RELATIONSHIP_TYPE}]->(b:{self._label}) "
            "RETURN b.entity_id, count(*)",
        ):
            for label, count in await self._rows(query):
                degrees[label] = degrees.get(label, 0) + count
        total = (await self._rows(f"MATCH (n:{self._label}) RETURN count(*)"))[0][0]
        ranked = sorted(degrees, key=lambda label: (-degrees[label], label))[:limit]
        if len(ranked) < limit and total > len(degrees):
            isolated = [
                label for label in await self.get_all_labels() if label not in degrees
            ]
            ranked.extend(isolated[: limit - len(ranked)])
        return ranked, total

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        if limit <= 0:
            return []
        return (await self._ranked_labels(limit))[0]

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        needle = query.lower().strip()
        if not needle or limit <= 0:
            return []

        def score(label: str) -> int:
            lowered = label.lower()
            if lowered == needle:
                return 1000
            if lowered.startswith(needle):
                return 500
            return 100 - len(label)

        matches: list[str] = []
        async for batch in self.iter_labels(_PAGE_SIZE):
            matches.extend(label for label in batch if needle in label.lower())
        matches.sort(key=lambda label: (-score(label), label))
        return matches[:limit]

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int | None = None,
    ) -> KnowledgeGraph:
        if max_nodes is None:
            max_nodes = self.global_config.get("max_graph_nodes", MAX_GRAPH_NODES)
        else:
            max_nodes = min(max_nodes, self.global_config.get("max_graph_nodes", 1000))
        result = KnowledgeGraph()
        if max_nodes <= 0:
            return result

        if node_label == "*":
            kept, total = await self._ranked_labels(max_nodes)
            result.is_truncated = total > len(kept)
        else:
            if not await self.has_node(node_label):
                return result
            # Breadth-first, one batched expansion per level, bounded by
            # max_depth and cut as soon as max_nodes is reached.
            kept = [node_label]
            seen = {node_label}
            frontier = [node_label]
            for _ in range(max(max_depth, 0)):
                if not frontier or result.is_truncated:
                    break
                neighbours: list[str] = []
                edges_by_node = await self.get_nodes_edges_batch(frontier)
                for node in frontier:
                    for source, target in edges_by_node[node]:
                        other = target if source == node else source
                        if other not in seen:
                            seen.add(other)
                            neighbours.append(other)
                room = max_nodes - len(kept)
                if len(neighbours) > room:
                    result.is_truncated = True
                    neighbours = neighbours[:room]
                kept.extend(neighbours)
                frontier = neighbours

        nodes = await self._fetch_nodes(kept)
        kept_set = set(nodes)
        for label in kept:
            if label in nodes:
                result.nodes.append(
                    KnowledgeGraphNode(
                        id=label, labels=[label], properties=nodes[label]
                    )
                )
        by_vertex = self._vertex_ids(kept_set)
        query = (
            f"MATCH (a:{self._label})-[r:{_RELATIONSHIP_TYPE}]->(b) "
            "WHERE a.id IN $ids RETURN a.entity_id, b.entity_id, r.data"
        )
        for ids in _chunks(list(by_vertex), _READ_BATCH_IDS):
            for source, target, raw in await self._rows(query, {"ids": list(ids)}):
                if target in kept_set:
                    result.edges.append(
                        KnowledgeGraphEdge(
                            id=f"{source}-{target}",
                            type="DIRECTED",
                            source=source,
                            target=target,
                            properties=_load_properties(
                                raw, f"edge {source!r}->{target!r}"
                            ),
                        )
                    )
        logger.info(
            f"[{self.workspace}] Subgraph query successful | Node count: "
            f"{len(result.nodes)} | Edge count: {len(result.edges)}"
        )
        return result

    async def drop(self) -> dict[str, str]:
        """Delete every node and edge of this workspace."""
        try:
            await self._write(f"MATCH (n:{self._label}) DETACH DELETE n", {})
            count = f"MATCH (n:{self._label}) RETURN count(*)"
            remaining = (await self._rows(count))[0][0]
            if remaining:
                raise HydraDBError(f"{remaining} nodes remain after the drop")
            logger.info(f"[{self.workspace}] Dropped HydraDB label {self._label}")
            return {"status": "success", "message": "workspace data dropped"}
        except Exception as e:
            logger.error(f"[{self.workspace}] Error dropping HydraDB workspace: {e}")
            return {"status": "error", "message": str(e)}
