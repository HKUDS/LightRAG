import os
import asyncio
import random
from dataclasses import dataclass
from typing import final
import configparser

from ..utils import logger, get_env_value, validate_workspace
from ..base import BaseGraphStorage
from ..constants import DEFAULT_MAX_GRAPH_NODES
from ..exceptions import GraphEntityIdNotUniqueError
from ..types import KnowledgeGraph, KnowledgeGraphNode, KnowledgeGraphEdge
from ..kg.shared_storage import get_data_init_lock
import pipmaster as pm

if not pm.is_installed("neo4j"):
    pm.install("neo4j")
from neo4j import (
    AsyncGraphDatabase,
    AsyncManagedTransaction,
)
from neo4j.exceptions import ClientError, TransientError, ResultFailedError

from dotenv import load_dotenv

# use the .env that is inside the current folder
load_dotenv(dotenv_path=".env", override=False)

# Read through get_env_value like ``LightRAG.max_graph_nodes``: this runs at
# import time, so the same knob that only costs a default there would raise
# ValueError out of the storage module import here.
MAX_GRAPH_NODES = get_env_value("MAX_GRAPH_NODES", DEFAULT_MAX_GRAPH_NODES, int)

config = configparser.ConfigParser()
config.read("config.ini", "utf-8")


def _lost_merge_race(error: BaseException, raw_label: str) -> bool:
    """True when a commit was refused by this workspace's ``entity_id`` constraint.

    Two transactions that ``MERGE`` one new entity at the same time both
    create it, and the later commit is refused. Running the ``MERGE`` again
    finds the vertex the other transaction created, so the write is retried
    like a transient conflict. Memgraph reports it as a ``ClientError`` with
    its generic code; only the message tells it apart, and it names the
    constraint. A violation of any other constraint is permanent and must not
    be retried.
    """
    return f"unique constraint violation on :{raw_label}(entity_id)" in str(error)


@final
@dataclass
class MemgraphStorage(BaseGraphStorage):
    def __init__(self, namespace, global_config, embedding_func, workspace=None):
        # Priority: 1) MEMGRAPH_WORKSPACE env 2) user arg 3) default 'base'
        memgraph_workspace = os.environ.get("MEMGRAPH_WORKSPACE")
        original_workspace = workspace  # Save original value for logging
        if memgraph_workspace and memgraph_workspace.strip():
            workspace = memgraph_workspace

        if not workspace or not str(workspace).strip():
            workspace = "base"

        super().__init__(
            namespace=namespace,
            workspace=workspace,
            global_config=global_config,
            embedding_func=embedding_func,
        )
        validate_workspace(self.workspace)

        # Log after super().__init__() to ensure self.workspace is initialized
        if memgraph_workspace and memgraph_workspace.strip():
            logger.info(
                f"Using MEMGRAPH_WORKSPACE environment variable: '{memgraph_workspace}' (overriding '{original_workspace}/{namespace}')"
            )

        self._driver = None

    def _get_raw_workspace_label(self) -> str:
        """Return the actual Memgraph label name for this workspace (no escaping).

        This is the un-escaped label as it is stored on nodes. It is safe to
        bind as a query parameter, where the driver handles the value without
        string interpolation and therefore without any risk of Cypher
        injection. It must NOT be interpolated directly into a query string.
        """
        workspace = self.workspace.strip()
        return workspace if workspace else "base"

    def _get_workspace_label(self) -> str:
        """Return sanitized workspace label safe for use as a backtick-quoted identifier in Cypher queries.

        Escapes backticks by doubling them to prevent Cypher injection
        via the LIGHTRAG-WORKSPACE header, while preserving a 1-to-1 mapping
        for all other characters. The returned value is intended to be used
        inside backticks (for example, MATCH (n:`{label}`)) and is not
        validated as a standalone unquoted identifier.

        For string-literal contexts, do NOT interpolate this value; bind
        ``_get_raw_workspace_label()`` as a query parameter instead.
        """
        return self._get_raw_workspace_label().replace("`", "``")

    async def initialize(self):
        async with get_data_init_lock():
            URI = os.environ.get(
                "MEMGRAPH_URI",
                config.get("memgraph", "uri", fallback="bolt://localhost:7687"),
            )
            USERNAME = os.environ.get(
                "MEMGRAPH_USERNAME", config.get("memgraph", "username", fallback="")
            )
            PASSWORD = os.environ.get(
                "MEMGRAPH_PASSWORD", config.get("memgraph", "password", fallback="")
            )
            DATABASE = os.environ.get(
                "MEMGRAPH_DATABASE",
                config.get("memgraph", "database", fallback="memgraph"),
            )

            self._driver = AsyncGraphDatabase.driver(
                URI,
                auth=(USERNAME, PASSWORD),
            )
            self._DATABASE = DATABASE
            try:
                async with self._driver.session(database=DATABASE) as session:
                    # Create index for base nodes on entity_id if it doesn't exist
                    try:
                        workspace_label = self._get_workspace_label()
                        await session.run(
                            f"""CREATE INDEX ON :`{workspace_label}`(entity_id)"""
                        )
                        logger.info(
                            f"[{self.workspace}] Created index on :{workspace_label}(entity_id) in Memgraph."
                        )
                    except Exception as e:
                        # Index may already exist, which is not an error
                        logger.warning(
                            f"[{self.workspace}] Index creation on :{workspace_label}(entity_id) may have failed or already exists: {e}"
                        )
                    await self._ensure_entity_id_unique(session, workspace_label)
                    await session.run("RETURN 1")
                    logger.info(f"[{self.workspace}] Connected to Memgraph at {URI}")
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Failed to connect to Memgraph at {URI}: {e}"
                )
                raise

    async def _ensure_entity_id_unique(self, session, workspace_label: str) -> None:
        """Hold a uniqueness constraint on ``entity_id`` for this workspace.

        The reads assume one vertex per ``entity_id``, and without the
        constraint two transactions that ``MERGE`` one new entity at the same
        time each create it. The constraint does not replace the index; both
        are kept.

        - Creating it again is a no-op, so this runs on every start.
        - Raises ``GraphEntityIdNotUniqueError`` when the workspace already
          holds duplicates; Memgraph then leaves it as it was. Never catch it
          to continue: the reads would answer wrongly.
        - Any other failure is raised too. A start without the constraint is
          not a degraded start, it is an unguarded one.
        """
        try:
            result = await session.run(
                f"CREATE CONSTRAINT ON (n:`{workspace_label}`) "
                "ASSERT n.entity_id IS UNIQUE"
            )
            await result.consume()
        except ClientError:
            # Memgraph reports a violated constraint with its generic code, so
            # ask the data whether that is what happened.
            # A sample and a count, so the duplicated ids are never collected
            # into one list; the grouping itself still holds every distinct id.
            duplicated = f"""
                MATCH (n:`{workspace_label}`)
                WHERE n.entity_id IS NOT NULL
                WITH n.entity_id AS entity_id, count(*) AS vertices
                WHERE vertices > 1
            """
            result = await session.run(
                duplicated + "RETURN entity_id ORDER BY entity_id LIMIT 10"
            )
            sample = [row["entity_id"] for row in await result.data()]
            await result.consume()
            if not sample:
                raise
            result = await session.run(duplicated + "RETURN count(*) AS total")
            total = (await result.data())[0]["total"]
            await result.consume()
            raise GraphEntityIdNotUniqueError(
                storage="MemgraphStorage",
                workspace_label=workspace_label,
                total=total,
                sample=sample,
            ) from None
        logger.info(
            f"[{self.workspace}] Ensured uniqueness constraint on "
            f":{workspace_label}(entity_id) in Memgraph."
        )

    async def finalize(self):
        if self._driver is not None:
            await self._driver.close()
            self._driver = None

    async def __aexit__(self, exc_type, exc, tb):
        await self.finalize()

    async def index_done_callback(self):
        # Memgraph handles persistence automatically
        pass

    async def has_node(self, node_id: str) -> bool:
        """
        Check if a node exists in the graph.

        Args:
            node_id: The ID of the node to check.

        Returns:
            bool: True if the node exists, False otherwise.

        Raises:
            Exception: If there is an error checking the node existence.
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            result = None
            try:
                workspace_label = self._get_workspace_label()
                query = f"MATCH (n:`{workspace_label}` {{entity_id: $entity_id}}) RETURN count(n) > 0 AS node_exists"
                result = await session.run(query, entity_id=node_id)
                single_result = await result.single()
                await result.consume()  # Ensure result is fully consumed
                return (
                    single_result["node_exists"] if single_result is not None else False
                )
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error checking node existence for {node_id}: {str(e)}"
                )
                if result is not None:
                    await (
                        result.consume()
                    )  # Ensure the result is consumed even on error
                raise

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """
        Check if an edge exists between two nodes in the graph.

        Args:
            source_node_id: The ID of the source node.
            target_node_id: The ID of the target node.

        Returns:
            bool: True if the edge exists, False otherwise.

        Raises:
            Exception: If there is an error checking the edge existence.
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            result = None
            try:
                workspace_label = self._get_workspace_label()
                # Expand from the end with fewer relationships, as get_edge
                # does: a single path pattern expands from its first node, so
                # a hub as source would walk every relationship of the hub.
                query = f"""
                MATCH (a:`{workspace_label}` {{entity_id: $source_entity_id}}),
                      (b:`{workspace_label}` {{entity_id: $target_entity_id}})
                WITH CASE WHEN degree(a) <= degree(b) THEN a ELSE b END AS lo,
                     CASE WHEN degree(a) <= degree(b) THEN b ELSE a END AS hi
                MATCH (lo)-[r]-(hi)
                RETURN COUNT(r) > 0 AS edgeExists
                """
                result = await session.run(
                    query,
                    source_entity_id=source_node_id,
                    target_entity_id=target_node_id,
                )  # type: ignore
                single_result = await result.single()
                await result.consume()  # Ensure result is fully consumed
                return (
                    single_result["edgeExists"] if single_result is not None else False
                )
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error checking edge existence between {source_node_id} and {target_node_id}: {str(e)}"
                )
                if result is not None:
                    await (
                        result.consume()
                    )  # Ensure the result is consumed even on error
                raise

    async def get_node(self, node_id: str) -> dict[str, str] | None:
        """Get node by its label identifier, return only node properties

        Args:
            node_id: The node label to look up

        Returns:
            dict: Node properties if found
            None: If node not found

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            try:
                workspace_label = self._get_workspace_label()
                query = (
                    f"MATCH (n:`{workspace_label}` {{entity_id: $entity_id}}) RETURN n"
                )
                result = await session.run(query, entity_id=node_id)
                try:
                    records = await result.fetch(
                        2
                    )  # Get 2 records for duplication check

                    if len(records) > 1:
                        logger.warning(
                            f"[{self.workspace}] Multiple nodes found with label '{node_id}'. Using first node."
                        )
                    if records:
                        node = records[0]["n"]
                        node_dict = dict(node)
                        # Remove workspace label from labels list if it exists
                        if "labels" in node_dict:
                            node_dict["labels"] = [
                                label
                                for label in node_dict["labels"]
                                if label != workspace_label
                            ]
                        return node_dict
                    return None
                finally:
                    await result.consume()  # Ensure result is fully consumed
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error getting node for {node_id}: {str(e)}"
                )
                raise

    async def node_degree(self, node_id: str) -> int:
        """Get the degree (number of relationships) of a node with the given label.
        If multiple nodes have the same label, returns the degree of the first node.
        If no node is found, returns 0.

        Args:
            node_id: The label of the node

        Returns:
            int: The number of relationships the node has, or 0 if no node found

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            try:
                workspace_label = self._get_workspace_label()
                query = f"""
                    MATCH (n:`{workspace_label}` {{entity_id: $entity_id}})
                    OPTIONAL MATCH (n)-[r]-()
                    RETURN COUNT(r) AS degree
                """
                result = await session.run(query, entity_id=node_id)
                try:
                    record = await result.single()

                    if not record:
                        logger.warning(
                            f"[{self.workspace}] No node found with label '{node_id}'"
                        )
                        return 0

                    degree = record["degree"]
                    return degree
                finally:
                    await result.consume()  # Ensure result is fully consumed
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error getting node degree for {node_id}: {str(e)}"
                )
                raise

    async def get_all_labels(self) -> list[str]:
        """
        Get all existing node labels(entity names) in the database
        Returns:
            ["Person", "Company", ...]  # Alphabetically sorted label list

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            result = None
            try:
                workspace_label = self._get_workspace_label()
                query = f"""
                MATCH (n:`{workspace_label}`)
                WHERE n.entity_id IS NOT NULL
                RETURN DISTINCT n.entity_id AS label
                ORDER BY label
                """
                result = await session.run(query)
                labels = []
                async for record in result:
                    labels.append(record["label"])
                await result.consume()
                return labels
            except Exception as e:
                logger.error(f"[{self.workspace}] Error getting all labels: {str(e)}")
                if result is not None:
                    await (
                        result.consume()
                    )  # Ensure the result is consumed even on error
                raise

    async def iter_labels(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            result = await session.run(
                f"""
                MATCH (n:`{workspace_label}`)
                WHERE n.entity_id IS NOT NULL
                RETURN DISTINCT n.entity_id AS label
                ORDER BY label
                """
            )
            batch: list[str] = []
            try:
                async for record in result:
                    batch.append(record["label"])
                    if len(batch) == batch_size:
                        yield batch
                        batch = []
                if batch:
                    yield batch
            finally:
                await result.consume()

    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        """Retrieves all edges (relationships) for a particular node identified by its label.

        Args:
            source_node_id: Label of the node to get edges for

        Returns:
            list[tuple[str, str]]: List of (source_label, target_label) tuples representing edges
            None: If the node does not exist. An existing node with no relations
                returns ``[]`` — the BaseGraphStorage contract, as implemented by
                NetworkXStorage. A query error is neither value: it propagates.

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                results = None
                try:
                    workspace_label = self._get_workspace_label()
                    query = f"""MATCH (n:`{workspace_label}` {{entity_id: $entity_id}})
                            OPTIONAL MATCH (n)-[r]-(connected:`{workspace_label}`)
                            WHERE connected.entity_id IS NOT NULL
                            RETURN n.entity_id AS node_entity_id,
                                   connected.entity_id AS connected_entity_id,
                                   startNode(r).entity_id AS start_entity_id"""
                    results = await session.run(query, entity_id=source_node_id)

                    edges = []
                    # Any row at all means the anchor MATCH bound n, i.e. the
                    # node exists: an isolated node still yields exactly one row
                    # (via OPTIONAL MATCH) carrying a NULL connected_entity_id.
                    # Zero rows is the only "no such node" signal, and it must
                    # not be reported as an empty edge list.
                    node_matched = False
                    async for record in results:
                        node_matched = True
                        node_entity_id = record["node_entity_id"]
                        connected_entity_id = record["connected_entity_id"]
                        start_entity_id = record["start_entity_id"]

                        if not node_entity_id or not connected_entity_id:
                            continue

                        # Preserve the original edge direction via startNode(r)
                        if start_entity_id == node_entity_id:
                            edges.append((node_entity_id, connected_entity_id))
                        else:
                            edges.append((connected_entity_id, node_entity_id))

                    await results.consume()  # Ensure results are consumed
                    return edges if node_matched else None
                except Exception as e:
                    logger.error(
                        f"[{self.workspace}] Error getting edges for node {source_node_id}: {str(e)}"
                    )
                    if results is not None:
                        await (
                            results.consume()
                        )  # Ensure results are consumed even on error
                    raise
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error in get_node_edges for {source_node_id}: {str(e)}"
            )
            raise

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        """Get edge properties between two nodes.

        Args:
            source_node_id: Label of the source node
            target_node_id: Label of the target node

        Returns:
            dict: Edge properties if found, default properties if not found or on error

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            result = None
            try:
                workspace_label = self._get_workspace_label()
                # Expand from the end with fewer relationships, as
                # get_edges_batch does. Memgraph returns a node's
                # relationships in no fixed order, so with several edges
                # between the pair the one with the lowest id is taken, here
                # and in get_edges_batch, whichever way the pair is asked.
                query = f"""
                MATCH (start:`{workspace_label}` {{entity_id: $source_entity_id}}),
                      (end:`{workspace_label}` {{entity_id: $target_entity_id}})
                WITH CASE WHEN degree(start) <= degree(end) THEN start ELSE end END AS lo,
                     CASE WHEN degree(start) <= degree(end) THEN end ELSE start END AS hi
                MATCH (lo)-[r]-(hi)
                RETURN properties(r) as edge_properties
                ORDER BY id(r)
                """
                result = await session.run(
                    query,
                    source_entity_id=source_node_id,
                    target_entity_id=target_node_id,
                )
                records = await result.fetch(2)
                await result.consume()
                if records:
                    edge_result = dict(records[0]["edge_properties"])
                    for key, default_value in {
                        "weight": 1.0,
                        "source_id": None,
                        "description": None,
                        "keywords": None,
                    }.items():
                        if key not in edge_result:
                            edge_result[key] = default_value
                            logger.warning(
                                f"[{self.workspace}] Edge between {source_node_id} and {target_node_id} is missing property: {key}. Using default value: {default_value}"
                            )
                    return edge_result
                return None
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error getting edge between {source_node_id} and {target_node_id}: {str(e)}"
                )
                if result is not None:
                    await (
                        result.consume()
                    )  # Ensure the result is consumed even on error
                raise

    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        """
        Upsert a node in the Memgraph database with manual transaction-level retry logic for transient errors.

        Args:
            node_id: The unique identifier for the node (used as label)
            node_data: Dictionary of node properties
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        properties = node_data
        if "entity_id" not in properties:
            raise ValueError(
                "Memgraph: node properties must contain an 'entity_id' field"
            )

        # Manual transaction-level retry following official Memgraph documentation
        max_retries = 100
        initial_wait_time = 0.2
        backoff_factor = 1.1
        jitter_factor = 0.1

        for attempt in range(max_retries):
            try:
                logger.debug(
                    f"[{self.workspace}] Attempting node upsert, attempt {attempt + 1}/{max_retries}"
                )
                async with self._driver.session(database=self._DATABASE) as session:
                    workspace_label = self._get_workspace_label()

                    async def execute_upsert(tx: AsyncManagedTransaction):
                        query = f"""
                        MERGE (n:`{workspace_label}` {{entity_id: $entity_id}})
                        SET n += $properties
                        """
                        result = await tx.run(
                            query, entity_id=node_id, properties=properties
                        )
                        await result.consume()  # Ensure result is fully consumed

                    await session.execute_write(execute_upsert)
                    break  # Success - exit retry loop

            except (TransientError, ResultFailedError, ClientError) as e:
                # Check if the root cause is a TransientError
                root_cause = e
                while hasattr(root_cause, "__cause__") and root_cause.__cause__:
                    root_cause = root_cause.__cause__

                # Check if this is a transient error that should be retried
                is_transient = (
                    isinstance(root_cause, TransientError)
                    or isinstance(e, TransientError)
                    or "TransientError" in str(e)
                    or "Cannot resolve conflicting transactions" in str(e)
                    or _lost_merge_race(e, self._get_raw_workspace_label())
                )

                if is_transient:
                    if attempt < max_retries - 1:
                        # Calculate wait time with exponential backoff and jitter
                        jitter = random.uniform(0, jitter_factor) * initial_wait_time
                        wait_time = (
                            initial_wait_time * (backoff_factor**attempt) + jitter
                        )
                        logger.warning(
                            f"[{self.workspace}] Node upsert failed. Attempt #{attempt + 1} retrying in {wait_time:.3f} seconds... Error: {str(e)}"
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(
                            f"[{self.workspace}] Memgraph transient error during node upsert after {max_retries} retries: {str(e)}"
                        )
                        raise
                else:
                    # Non-transient error, don't retry
                    logger.error(
                        f"[{self.workspace}] Non-transient error during node upsert: {str(e)}"
                    )
                    raise
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Unexpected error during node upsert: {str(e)}"
                )
                raise

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        """
        Upsert an edge and its properties between two nodes identified by their labels with manual transaction-level retry logic for transient errors.
        Ensures both source and target nodes exist and are unique before creating the edge.
        Uses entity_id property to uniquely identify nodes.

        Args:
            source_node_id (str): Label of the source node (used as identifier)
            target_node_id (str): Label of the target node (used as identifier)
            edge_data (dict): Dictionary of properties to set on the edge

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )

        edge_properties = edge_data

        # Manual transaction-level retry following official Memgraph documentation
        max_retries = 100
        initial_wait_time = 0.2
        backoff_factor = 1.1
        jitter_factor = 0.1

        for attempt in range(max_retries):
            try:
                logger.debug(
                    f"[{self.workspace}] Attempting edge upsert, attempt {attempt + 1}/{max_retries}"
                )
                async with self._driver.session(database=self._DATABASE) as session:

                    async def execute_upsert(tx: AsyncManagedTransaction):
                        workspace_label = self._get_workspace_label()
                        query = f"""
                        MATCH (source:`{workspace_label}` {{entity_id: $source_entity_id}})
                        WITH source
                        MATCH (target:`{workspace_label}` {{entity_id: $target_entity_id}})
                        MERGE (source)-[r:DIRECTED]-(target)
                        SET r += $properties
                        RETURN r, source, target
                        """
                        result = await tx.run(
                            query,
                            source_entity_id=source_node_id,
                            target_entity_id=target_node_id,
                            properties=edge_properties,
                        )
                        try:
                            await result.fetch(2)
                        finally:
                            await result.consume()  # Ensure result is consumed

                    await session.execute_write(execute_upsert)
                    break  # Success - exit retry loop

            except (TransientError, ResultFailedError) as e:
                # Check if the root cause is a TransientError
                root_cause = e
                while hasattr(root_cause, "__cause__") and root_cause.__cause__:
                    root_cause = root_cause.__cause__

                # Check if this is a transient error that should be retried
                is_transient = (
                    isinstance(root_cause, TransientError)
                    or isinstance(e, TransientError)
                    or "TransientError" in str(e)
                    or "Cannot resolve conflicting transactions" in str(e)
                )

                if is_transient:
                    if attempt < max_retries - 1:
                        # Calculate wait time with exponential backoff and jitter
                        jitter = random.uniform(0, jitter_factor) * initial_wait_time
                        wait_time = (
                            initial_wait_time * (backoff_factor**attempt) + jitter
                        )
                        logger.warning(
                            f"[{self.workspace}] Edge upsert failed. Attempt #{attempt + 1} retrying in {wait_time:.3f} seconds... Error: {str(e)}"
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(
                            f"[{self.workspace}] Memgraph transient error during edge upsert after {max_retries} retries: {str(e)}"
                        )
                        raise
                else:
                    # Non-transient error, don't retry
                    logger.error(
                        f"[{self.workspace}] Non-transient error during edge upsert: {str(e)}"
                    )
                    raise
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Unexpected error during edge upsert: {str(e)}"
                )
                raise

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        """Batch insert/update multiple nodes using a single UNWIND Cypher query.

        Uses the same transient-error retry logic as upsert_node().

        Args:
            nodes: List of (node_id, node_data) tuples.
        """
        if not nodes:
            return
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        nodes_data = []
        for node_id, node_data in nodes:
            if "entity_id" not in node_data:
                raise ValueError(
                    "Memgraph: node properties must contain an 'entity_id' field"
                )
            nodes_data.append({"entity_id": node_id, "props": node_data})

        max_retries = 100
        initial_wait_time = 0.2
        backoff_factor = 1.1
        jitter_factor = 0.1

        for attempt in range(max_retries):
            try:
                async with self._driver.session(database=self._DATABASE) as session:

                    async def execute_batch(tx: AsyncManagedTransaction):
                        query = f"""
                        UNWIND $nodes AS row
                        MERGE (n:`{workspace_label}` {{entity_id: row.entity_id}})
                        SET n += row.props
                        """
                        result = await tx.run(query, nodes=nodes_data)
                        await result.consume()

                    await session.execute_write(execute_batch)
                    break
            except (TransientError, ResultFailedError, ClientError) as e:
                root_cause = e
                while hasattr(root_cause, "__cause__") and root_cause.__cause__:
                    root_cause = root_cause.__cause__
                is_transient = (
                    isinstance(root_cause, TransientError)
                    or isinstance(e, TransientError)
                    or "TransientError" in str(e)
                    or "Cannot resolve conflicting transactions" in str(e)
                    or _lost_merge_race(e, self._get_raw_workspace_label())
                )
                if is_transient:
                    if attempt < max_retries - 1:
                        jitter = random.uniform(0, jitter_factor) * initial_wait_time
                        wait_time = (
                            initial_wait_time * (backoff_factor**attempt) + jitter
                        )
                        logger.warning(
                            f"[{self.workspace}] Batch node upsert failed. Attempt #{attempt + 1} retrying in {wait_time:.3f}s... Error: {str(e)}"
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(
                            f"[{self.workspace}] Memgraph transient error during batch node upsert after {max_retries} retries: {str(e)}"
                        )
                        raise
                else:
                    logger.error(
                        f"[{self.workspace}] Non-transient error during batch node upsert: {str(e)}"
                    )
                    raise
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Unexpected error during batch node upsert: {str(e)}"
                )
                raise

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """Check existence of multiple nodes in a single UNWIND query.

        Args:
            node_ids: List of node IDs to check.

        Returns:
            Set of node_ids that exist in the graph.
        """
        if not node_ids:
            return set()
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                query = f"""
                UNWIND $ids AS id
                MATCH (n:`{workspace_label}` {{entity_id: id}})
                RETURN collect(n.entity_id) AS ids
                """
                result = await session.run(query, ids=node_ids)
                record = await result.single()
                await result.consume()
                return set(record["ids"]) if record else set()
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error during batch node existence check: {str(e)}"
            )
            raise

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        """Fetch several nodes in one UNWIND query.

        Same result per id as :meth:`get_node` (the workspace label removed
        from ``labels``, the first node kept on a duplicate); a missing id is
        left out.
        """
        if not node_ids:
            return {}
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                # One record for the whole batch, as in get_edges_batch.
                # properties(n) is what dict(n) gave.
                query = f"""
                UNWIND $ids AS id
                MATCH (n:`{workspace_label}` {{entity_id: id}})
                RETURN collect([id, properties(n)]) AS rows
                """
                result = await session.run(query, ids=list(dict.fromkeys(node_ids)))
                record = await result.single()
                await result.consume()
        except Exception as e:
            logger.error(f"[{self.workspace}] Error batch-getting nodes: {str(e)}")
            raise
        nodes: dict[str, dict] = {}
        for entity_id, properties in record["rows"] if record else []:
            if entity_id in nodes:
                logger.warning(
                    f"[{self.workspace}] Multiple nodes found with label "
                    f"'{entity_id}'. Using first node."
                )
                continue
            node_dict = dict(properties)
            if "labels" in node_dict:
                node_dict["labels"] = [
                    label for label in node_dict["labels"] if label != workspace_label
                ]
            nodes[entity_id] = node_dict
        return nodes

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], dict]:
        """Fetch several edges in one UNWIND query.

        Same result per pair as :meth:`get_edge`: keyed by the pair as
        requested, direction-independent, the edge with the lowest id kept
        when several join the pair, and missing core properties filled with
        the same defaults. An absent edge is left out.
        """
        if not pairs:
            return {}
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                # Both ends are found by index first and the expand starts at
                # the end with fewer relationships. Matching the path in one
                # pattern expands from start, so a pair whose start is a hub
                # walks every relationship of the hub. Memgraph returns a
                # node's relationships in no fixed order, so the rows are
                # sorted by edge id: with several edges between a pair the
                # lowest id is kept, as in get_edge. The whole batch comes
                # back as one record, which saves the driver decoding one
                # record per row; collect() keeps the sorted order.
                query = f"""
                UNWIND $pairs AS pair
                MATCH (start:`{workspace_label}` {{entity_id: pair.src}}),
                      (end:`{workspace_label}` {{entity_id: pair.tgt}})
                WITH pair,
                     CASE WHEN degree(start) <= degree(end) THEN start ELSE end END AS lo,
                     CASE WHEN degree(start) <= degree(end) THEN end ELSE start END AS hi
                MATCH (lo)-[r]-(hi)
                WITH pair, r ORDER BY id(r)
                RETURN collect([pair.src, pair.tgt, properties(r)]) AS rows
                """
                result = await session.run(
                    query,
                    pairs=[{"src": p["src"], "tgt": p["tgt"]} for p in pairs],
                )
                record = await result.single()
                await result.consume()
        except Exception as e:
            logger.error(f"[{self.workspace}] Error batch-getting edges: {str(e)}")
            raise
        rows = record["rows"] if record is not None else None
        edges: dict[tuple[str, str], dict] = {}
        for src, tgt, edge_properties in rows or []:
            key = (src, tgt)
            if key in edges:
                continue
            edge_result = dict(edge_properties)
            for prop, default_value in {
                "weight": 1.0,
                "source_id": None,
                "description": None,
                "keywords": None,
            }.items():
                if prop not in edge_result:
                    edge_result[prop] = default_value
                    logger.warning(
                        f"[{self.workspace}] Edge between {key[0]} and {key[1]} "
                        f"is missing property: {prop}. Using default value: "
                        f"{default_value}"
                    )
            edges[key] = edge_result
        return edges

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        """Degrees of several nodes in one UNWIND query.

        Same count per id as :meth:`node_degree`: every vertex carrying the
        ``entity_id`` is summed, a self-loop counts once, and an id with no
        node or no edge gets ``0``.
        """
        if not node_ids:
            return {}
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        # A repeated id would be unwound twice and counted twice.
        unique_ids = list(dict.fromkeys(node_ids))
        degrees = {node_id: 0 for node_id in unique_ids}
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                query = f"""
                UNWIND $node_ids AS id
                MATCH (n:`{workspace_label}` {{entity_id: id}})
                OPTIONAL MATCH (n)-[r]-()
                WITH id, count(r) AS degree
                RETURN collect([id, degree]) AS rows
                """
                result = await session.run(query, node_ids=unique_ids)
                record = await result.single()
                await result.consume()
                for entity_id, degree in record["rows"] if record else []:
                    degrees[entity_id] = degree
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error batch-getting node degrees: {str(e)}"
            )
            raise
        return degrees

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        """Sum both endpoint degrees per pair from ONE :meth:`node_degrees_batch`.

        The inherited default is two awaited ``node_degree`` round trips per pair.
        """
        if not edge_pairs:
            return {}
        degrees = await self.node_degrees_batch(
            list({node_id for pair in edge_pairs for node_id in pair})
        )
        return {(src, tgt): degrees[src] + degrees[tgt] for src, tgt in edge_pairs}

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        """Edges of several nodes in one UNWIND query.

        Same edges per id as :meth:`get_node_edges`, in their stored direction.
        An id with no node gets ``[]``, as the inherited default answers.

        Keep the seed in its own MATCH: written as one pattern, Memgraph starts
        from the neighbour's ``entity_id`` index and scans every node per seed.
        """
        if not node_ids:
            return {}
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        # A repeated id would be unwound twice and list every edge twice.
        unique_ids = list(dict.fromkeys(node_ids))
        edges: dict[str, list[tuple[str, str]]] = {nid: [] for nid in unique_ids}
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                query = f"""
                UNWIND $node_ids AS id
                MATCH (n:`{workspace_label}` {{entity_id: id}})
                OPTIONAL MATCH (n)-[r]-(connected:`{workspace_label}`)
                WHERE connected.entity_id IS NOT NULL
                WITH id,
                     collect(CASE WHEN connected IS NULL THEN null
                             ELSE [connected.entity_id, startNode(r).entity_id]
                             END) AS incident
                RETURN collect([id, incident]) AS rows
                """
                result = await session.run(query, node_ids=unique_ids)
                record = await result.single()
                await result.consume()
                for queried_id, incident in record["rows"] if record else []:
                    for connected_id, start_id in incident:
                        if connected_id is None:
                            continue
                        # Keep the stored direction, as get_node_edges does.
                        if start_id == queried_id:
                            edges[queried_id].append((queried_id, connected_id))
                        else:
                            edges[queried_id].append((connected_id, queried_id))
        except Exception as e:
            logger.error(f"[{self.workspace}] Error batch-getting node edges: {str(e)}")
            raise
        return edges

    async def get_ranked_edges_batch(
        self, node_ids: list[str], limit: int | None
    ) -> tuple[list[tuple[str, str, int]], int]:
        """Rank and cut in one query; only the kept rows come back.

        Client memory is bounded by ``limit``, and the inherited default's one
        round trip per seed and two per edge are gone. Edges and degrees count
        like :meth:`get_node_edges` and :meth:`node_degree`, by ``entity_id``:
        nothing makes it unique here, and vertices sharing one are one entity.
        The seed keeps its own MATCH, as in :meth:`get_nodes_edges_batch`.
        """
        if not node_ids:
            return [], 0
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        try:
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                query = f"""
                UNWIND $node_ids AS id
                MATCH (n:`{workspace_label}` {{entity_id: id}})
                OPTIONAL MATCH (n)-[]-(m:`{workspace_label}`)
                WHERE m.entity_id IS NOT NULL
                WITH n, m WHERE m IS NOT NULL
                WITH DISTINCT
                    CASE WHEN n.entity_id <= m.entity_id
                         THEN n.entity_id ELSE m.entity_id END AS src,
                    CASE WHEN n.entity_id <= m.entity_id
                         THEN m.entity_id ELSE n.entity_id END AS tgt
                WITH src, tgt,
                     count {{ (:`{workspace_label}` {{entity_id: src}})--() }}
                     + count {{ (:`{workspace_label}` {{entity_id: tgt}})--() }} AS rank
                ORDER BY rank DESC, src ASC, tgt ASC
                WITH collect([src, tgt, rank]) AS edges
                RETURN size(edges) AS total,
                       CASE WHEN $limit IS NULL THEN edges ELSE edges[..$limit] END AS kept
                """
                result = await session.run(query, node_ids=node_ids, limit=limit)
                record = await result.single()
                await result.consume()
        except Exception as e:
            logger.error(f"[{self.workspace}] Error batch-ranking edges: {str(e)}")
            raise
        if record is None:
            return [], 0
        # Re-sort each pair in Python: the query compares strings its own way.
        kept = [(*sorted((src, tgt)), rank) for src, tgt, rank in record["kept"]]
        return kept, record["total"]

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """Batch insert/update multiple edges using a single UNWIND Cypher query.

        Uses the same transient-error retry logic as upsert_edge().

        Args:
            edges: List of (source_node_id, target_node_id, edge_data) tuples.
        """
        if not edges:
            return
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        edges_data = [
            {"src": src, "tgt": tgt, "props": edge_data}
            for src, tgt, edge_data in edges
        ]

        max_retries = 100
        initial_wait_time = 0.2
        backoff_factor = 1.1
        jitter_factor = 0.1

        for attempt in range(max_retries):
            try:
                async with self._driver.session(database=self._DATABASE) as session:

                    async def execute_batch(tx: AsyncManagedTransaction):
                        query = f"""
                        UNWIND $edges AS row
                        MATCH (source:`{workspace_label}` {{entity_id: row.src}})
                        WITH source, row
                        MATCH (target:`{workspace_label}` {{entity_id: row.tgt}})
                        MERGE (source)-[r:DIRECTED]-(target)
                        SET r += row.props
                        RETURN r
                        """
                        result = await tx.run(query, edges=edges_data)
                        await result.consume()

                    await session.execute_write(execute_batch)
                    break
            except (TransientError, ResultFailedError) as e:
                root_cause = e
                while hasattr(root_cause, "__cause__") and root_cause.__cause__:
                    root_cause = root_cause.__cause__
                is_transient = (
                    isinstance(root_cause, TransientError)
                    or isinstance(e, TransientError)
                    or "TransientError" in str(e)
                    or "Cannot resolve conflicting transactions" in str(e)
                )
                if is_transient:
                    if attempt < max_retries - 1:
                        jitter = random.uniform(0, jitter_factor) * initial_wait_time
                        wait_time = (
                            initial_wait_time * (backoff_factor**attempt) + jitter
                        )
                        logger.warning(
                            f"[{self.workspace}] Batch edge upsert failed. Attempt #{attempt + 1} retrying in {wait_time:.3f}s... Error: {str(e)}"
                        )
                        await asyncio.sleep(wait_time)
                    else:
                        logger.error(
                            f"[{self.workspace}] Memgraph transient error during batch edge upsert after {max_retries} retries: {str(e)}"
                        )
                        raise
                else:
                    logger.error(
                        f"[{self.workspace}] Non-transient error during batch edge upsert: {str(e)}"
                    )
                    raise
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Unexpected error during batch edge upsert: {str(e)}"
                )
                raise

    async def delete_node(self, node_id: str) -> None:
        """Delete a node with the specified label

        Args:
            node_id: The label of the node to delete

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )

        async def _do_delete(tx: AsyncManagedTransaction):
            workspace_label = self._get_workspace_label()
            query = f"""
            MATCH (n:`{workspace_label}` {{entity_id: $entity_id}})
            DETACH DELETE n
            """
            result = await tx.run(query, entity_id=node_id)
            logger.debug(f"[{self.workspace}] Deleted node with label {node_id}")
            await result.consume()

        try:
            async with self._driver.session(database=self._DATABASE) as session:
                await session.execute_write(_do_delete)
        except Exception as e:
            logger.error(f"[{self.workspace}] Error during node deletion: {str(e)}")
            raise

    async def remove_nodes(self, nodes: list[str]):
        """Delete multiple nodes

        Args:
            nodes: List of node labels to be deleted
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        for node in nodes:
            await self.delete_node(node)

    async def remove_edges(self, edges: list[tuple[str, str]]):
        """Delete multiple edges

        Args:
            edges: List of edges to be deleted, each edge is a (source, target) tuple

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        for source, target in edges:

            async def _do_delete_edge(tx: AsyncManagedTransaction):
                workspace_label = self._get_workspace_label()
                query = f"""
                MATCH (source:`{workspace_label}` {{entity_id: $source_entity_id}})-[r]-(target:`{workspace_label}` {{entity_id: $target_entity_id}})
                DELETE r
                """
                result = await tx.run(
                    query, source_entity_id=source, target_entity_id=target
                )
                logger.debug(
                    f"[{self.workspace}] Deleted edge from '{source}' to '{target}'"
                )
                await result.consume()  # Ensure result is fully consumed

            try:
                async with self._driver.session(database=self._DATABASE) as session:
                    await session.execute_write(_do_delete_edge)
            except Exception as e:
                logger.error(f"[{self.workspace}] Error during edge deletion: {str(e)}")
                raise

    async def drop(self) -> dict[str, str]:
        """Drop all data from the current workspace and clean up resources

        This method will delete all nodes and relationships in the Memgraph database.

        Returns:
            dict[str, str]: Operation status and message
            - On success: {"status": "success", "message": "data dropped"}
            - On failure: {"status": "error", "message": "<error details>"}

        Raises:
            Exception: If there is an error executing the query
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        try:
            async with self._driver.session(database=self._DATABASE) as session:
                workspace_label = self._get_workspace_label()
                query = f"MATCH (n:`{workspace_label}`) DETACH DELETE n"
                result = await session.run(query)
                await result.consume()
                logger.info(
                    f"[{self.workspace}] Dropped workspace {workspace_label} from Memgraph database {self._DATABASE}"
                )
                return {"status": "success", "message": "workspace data dropped"}
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error dropping workspace {workspace_label} from Memgraph database {self._DATABASE}: {e}"
            )
            return {"status": "error", "message": str(e)}

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """Get the total degree (sum of relationships) of two nodes.

        Args:
            src_id: Label of the source node
            tgt_id: Label of the target node

        Returns:
            int: Sum of the degrees of both nodes
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        src_degree = await self.node_degree(src_id)
        trg_degree = await self.node_degree(tgt_id)

        # Convert None to 0 for addition
        src_degree = 0 if src_degree is None else src_degree
        trg_degree = 0 if trg_degree is None else trg_degree

        degrees = int(src_degree) + int(trg_degree)
        return degrees

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int = None,
    ) -> KnowledgeGraph:
        """
        Retrieve a connected subgraph of nodes where the label includes the specified `node_label`.

        Args:
            node_label: Label of the starting node, * means all nodes
            max_depth: Maximum depth of the subgraph, Defaults to 3
            max_nodes: Maximum nodes to return by BFS, Defaults to 1000

        Returns:
            KnowledgeGraph object containing nodes and edges, with an is_truncated flag
            indicating whether the graph was truncated due to max_nodes limit
        """
        # Get max_nodes from global_config if not provided
        if max_nodes is None:
            max_nodes = self.global_config.get("max_graph_nodes", 1000)
        else:
            # Limit max_nodes to not exceed global_config max_graph_nodes
            max_nodes = min(max_nodes, self.global_config.get("max_graph_nodes", 1000))

        workspace_label = self._get_workspace_label()
        result = KnowledgeGraph()
        seen_nodes = set()
        seen_edges = set()

        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            try:
                if node_label == "*":
                    # First check total node count to determine if graph is truncated
                    count_query = (
                        f"MATCH (n:`{workspace_label}`) RETURN count(n) as total"
                    )
                    count_result = None
                    try:
                        count_result = await session.run(count_query)
                        count_record = await count_result.single()

                        if count_record and count_record["total"] > max_nodes:
                            result.is_truncated = True
                            logger.info(
                                f"Graph truncated: {count_record['total']} nodes found, limited to {max_nodes}"
                            )
                    finally:
                        if count_result:
                            await count_result.consume()

                    # Run main query to get nodes with highest degree.
                    # Degree descending, then entity_id ascending: the tie-break
                    # is the BaseGraphStorage contract, and without it the
                    # LIMIT cut an unordered band of equal-degree entities, so
                    # the same graph returned different nodes run to run.
                    main_query = f"""
                    MATCH (n:`{workspace_label}`)
                    OPTIONAL MATCH (n)-[r]-()
                    WITH n, COALESCE(count(r), 0) AS degree
                    ORDER BY degree DESC, n.entity_id ASC
                    LIMIT $max_nodes
                    WITH collect({{node: n}}) AS filtered_nodes
                    UNWIND filtered_nodes AS node_info
                    WITH collect(node_info.node) AS kept_nodes, filtered_nodes
                    OPTIONAL MATCH (a)-[r]-(b)
                    WHERE a IN kept_nodes AND b IN kept_nodes
                    RETURN filtered_nodes AS node_info,
                        collect(DISTINCT r) AS relationships
                    """
                    result_set = None
                    try:
                        result_set = await session.run(
                            main_query,
                            {"max_nodes": max_nodes},
                        )
                        record = await result_set.single()
                    finally:
                        if result_set:
                            await result_set.consume()

                else:
                    # Run subgraph query for specific node_label
                    subgraph_query = f"""
                    MATCH (start:`{workspace_label}`)
                    WHERE start.entity_id = $entity_id

                    OPTIONAL MATCH path = (start)-[*BFS 0..{max_depth}]-(end:`{workspace_label}`)
                    WHERE path IS NULL OR ALL(n IN nodes(path) WHERE $workspace_label IN labels(n))
                    WITH start, collect(DISTINCT end) AS discovered_nodes
                    WITH start, [node IN discovered_nodes WHERE node IS NOT NULL AND node <> start] AS other_nodes
                    WITH
                    CASE
                        WHEN 1 + size(other_nodes) <= $max_nodes THEN [start] + other_nodes
                        ELSE [start] + other_nodes[0..$max_other_nodes]
                    END AS limited_nodes,
                    1 + size(other_nodes) > $max_nodes AS is_truncated

                    UNWIND limited_nodes AS n
                    OPTIONAL MATCH (n)-[r]-(m)
                    WHERE m IN limited_nodes
                    WITH limited_nodes, collect(DISTINCT r) AS relationships, is_truncated

                    RETURN
                    [node IN limited_nodes | {{node: node}}] AS node_info,
                    [rel IN relationships WHERE rel IS NOT NULL] AS relationships,
                    is_truncated
                    """

                    result_set = None
                    try:
                        result_set = await session.run(
                            subgraph_query,
                            {
                                "entity_id": node_label,
                                "max_nodes": max_nodes,
                                "max_other_nodes": max(max_nodes - 1, 0),
                                "workspace_label": self._get_raw_workspace_label(),
                            },
                        )
                        record = await result_set.single()

                        # If no record found, return empty KnowledgeGraph
                        if not record:
                            logger.debug(
                                f"[{self.workspace}] No nodes found for entity_id: {node_label}"
                            )
                            return result

                        # Check if the result was truncated
                        if record.get("is_truncated"):
                            result.is_truncated = True
                            logger.info(
                                f"[{self.workspace}] Graph truncated: breadth-first search limited to {max_nodes} nodes"
                            )

                    finally:
                        if result_set:
                            await result_set.consume()

                if record:
                    for node_info in record["node_info"]:
                        node = node_info["node"]
                        node_id = node.id
                        if node_id not in seen_nodes:
                            result.nodes.append(
                                KnowledgeGraphNode(
                                    id=f"{node_id}",
                                    labels=[node.get("entity_id")],
                                    properties=dict(node),
                                )
                            )
                            seen_nodes.add(node_id)

                    for rel in record["relationships"]:
                        edge_id = rel.id
                        if edge_id not in seen_edges:
                            start = rel.start_node
                            end = rel.end_node
                            result.edges.append(
                                KnowledgeGraphEdge(
                                    id=f"{edge_id}",
                                    type=rel.type,
                                    source=f"{start.id}",
                                    target=f"{end.id}",
                                    properties=dict(rel),
                                )
                            )
                            seen_edges.add(edge_id)

                    logger.info(
                        f"[{self.workspace}] Subgraph query successful | Node count: {len(result.nodes)} | Edge count: {len(result.edges)}"
                    )

            except Exception as e:
                logger.warning(
                    f"[{self.workspace}] Memgraph error during subgraph query: {str(e)}"
                )

        return result

    async def get_all_nodes(self) -> list[dict]:
        """Get all nodes in the graph.

        Returns:
            A list of all nodes, where each node is a dictionary of its properties
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            query = f"""
            MATCH (n:`{workspace_label}`)
            RETURN n
            """
            result = await session.run(query)
            nodes = []
            async for record in result:
                node = record["n"]
                node_dict = dict(node)
                # Add node id (entity_id) to the dictionary for easier access
                node_dict["id"] = node_dict.get("entity_id")
                nodes.append(node_dict)
            await result.consume()
            return nodes

    async def get_all_edges(self) -> list[dict]:
        """Get all edges in the graph.

        Returns:
            A list of all edges, where each edge is a dictionary of its properties
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            # `-[r]-` is undirected with both endpoints free, so the pattern
            # matcher yields one row per orientation of every relationship --
            # {a:X, b:Y} and {a:Y, b:X}. Every edge is created through an
            # undirected MERGE (see upsert_edge), which still gives the
            # relationship exactly one physical direction in storage, so a
            # DIRECTED match (`-[r]->`) returns it exactly once with no
            # DISTINCT and no client-side dedup set -- unlike id(r)-based
            # dedup, this stays O(1) client memory regardless of graph size,
            # which iter_edges' batch/yield contract requires.
            query = f"""
            MATCH (a:`{workspace_label}`)-[r]->(b:`{workspace_label}`)
            RETURN a.entity_id AS source, b.entity_id AS target, properties(r) AS properties
            """
            result = await session.run(query)
            edges = []
            async for record in result:
                edge_properties = record["properties"]
                edge_properties["source"] = record["source"]
                edge_properties["target"] = record["target"]
                edges.append(edge_properties)
            await result.consume()
            return edges

    async def iter_nodes(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            result = await session.run(
                f"""
                MATCH (n:`{workspace_label}`)
                RETURN properties(n) AS properties
                """
            )
            batch: list[dict] = []
            try:
                async for record in result:
                    node = dict(record["properties"])
                    node["id"] = node.get("entity_id")
                    batch.append(node)
                    if len(batch) == batch_size:
                        yield batch
                        batch = []
                if batch:
                    yield batch
            finally:
                await result.consume()

    async def iter_edges(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )
        workspace_label = self._get_workspace_label()
        async with self._driver.session(
            database=self._DATABASE, default_access_mode="READ"
        ) as session:
            # Same undirected-double-count trap as get_all_edges, same fix:
            # a DIRECTED match returns each relationship exactly once with
            # no client-side dedup set, keeping this generator's memory use
            # bounded by batch_size regardless of graph size.
            result = await session.run(
                f"""
                MATCH (a:`{workspace_label}`)-[r]->(b:`{workspace_label}`)
                RETURN a.entity_id AS source, b.entity_id AS target,
                       properties(r) AS properties
                """
            )
            batch: list[dict] = []
            try:
                async for record in result:
                    edge = dict(record["properties"])
                    edge["source"] = record["source"]
                    edge["target"] = record["target"]
                    batch.append(edge)
                    if len(batch) == batch_size:
                        yield batch
                        batch = []
                if batch:
                    yield batch
            finally:
                await result.consume()

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """Get popular labels by node degree (most connected entities)

        Args:
            limit: Maximum number of labels(entity names) to return

        Returns:
            List of labels(entity names) sorted by degree (highest first)
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )

        result = None
        try:
            workspace_label = self._get_workspace_label()
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                query = f"""
                MATCH (n:`{workspace_label}`)
                WHERE n.entity_id IS NOT NULL
                OPTIONAL MATCH (n)-[r]-()
                WITH n.entity_id AS label, count(r) AS degree
                ORDER BY degree DESC, label ASC
                LIMIT {limit}
                RETURN label
                """
                result = await session.run(query)
                labels = []
                async for record in result:
                    labels.append(record["label"])
                await result.consume()

                logger.debug(
                    f"[{self.workspace}] Retrieved {len(labels)} popular labels (limit: {limit})"
                )
                return labels
        except Exception as e:
            # Raise, never return []: an empty list here is indistinguishable
            # from "the graph has no entities". /graph/label/popular already
            # turns an exception into a 500, so swallowing it handed the WebUI a
            # 200 with an empty entity picker while the database was down.
            logger.error(f"[{self.workspace}] Error getting popular labels: {str(e)}")
            if result is not None:
                await result.consume()
            raise

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """Search labels(entity names) with fuzzy matching

        Args:
            query: Search query string
            limit: Maximum number of results to return

        Returns:
            List of matching labels(entity names) sorted by relevance
        """
        if self._driver is None:
            raise RuntimeError(
                "Memgraph driver is not initialized. Call 'await initialize()' first."
            )

        query = query.strip()
        query_lower = query.lower()

        if not query_lower:
            return []

        result = None
        try:
            workspace_label = self._get_workspace_label()
            async with self._driver.session(
                database=self._DATABASE, default_access_mode="READ"
            ) as session:
                # Memgraph's toLower() folds only ASCII letters ("ÖSTERREICH"
                # becomes "Österreich"), while str.lower() folds every letter.
                # The label is therefore also matched against the query folded
                # by toLower(): folded the same way on both sides, a label is
                # found by its own name whatever letters it holds. Case is still
                # ignored only for ASCII letters, as far as toLower() goes.
                cypher_query = f"""
                MATCH (n:`{workspace_label}`)
                WHERE n.entity_id IS NOT NULL
                WITH n.entity_id AS label, toLower(n.entity_id) AS label_lower,
                     toLower($query_text) AS query_folded
                WHERE label_lower CONTAINS $query_lower
                   OR label_lower CONTAINS query_folded
                WITH label, label_lower,
                     CASE
                         WHEN label_lower = $query_lower
                           OR label_lower = query_folded THEN 1000
                         WHEN label_lower STARTS WITH $query_lower
                           OR label_lower STARTS WITH query_folded THEN 500
                         ELSE 100 - size(label)
                     END AS score
                ORDER BY score DESC, label ASC
                LIMIT {limit}
                RETURN label
                """

                result = await session.run(
                    cypher_query, query_lower=query_lower, query_text=query
                )
                labels = []
                async for record in result:
                    labels.append(record["label"])
                await result.consume()

                logger.debug(
                    f"[{self.workspace}] Search query '{query}' returned {len(labels)} results (limit: {limit})"
                )
                return labels
        except Exception as e:
            # Same reasoning as get_popular_labels: "no match" and "the query
            # failed" must not share a return value.
            logger.error(f"[{self.workspace}] Error searching labels: {str(e)}")
            if result is not None:
                await result.consume()
            raise
