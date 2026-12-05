"""Storage data migration helpers for :class:`LightRAG`.

Mixed into LightRAG. Server startup calls ``check_and_migrate_data`` after
``initialize_storages`` to upgrade legacy data layouts; SDK explicit creation
also checks chunk tracking before writing its first new row:

- Backfill ``full_entities`` / ``full_relations`` from doc_status history and
  each object's chunk tracking (graph ``source_id`` only when tracking is
  absent) when those KV stores are empty (entity-relation migration).
- Rebuild ``entity_chunks`` / ``relation_chunks`` indexes by walking nodes/
  edges in the graph storage when they are empty
  (chunk-tracking migration).
"""

from __future__ import annotations

from lightrag.base import DocStatus
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.exceptions import StorageCapabilityError
from lightrag.kg.shared_storage import get_data_init_lock
from lightrag.utils import has_chunk_tracking_row, logger, make_relation_chunk_key
from lightrag.utils_pipeline import (
    LEGACY_CHUNK_ID,
    chunk_owners_from_manifests,
    read_chunk_ownership_rows,
    stored_custom_kg_owner,
)


async def _migration_chunk_ids(
    storage, key: str, graph_sources: str | None
) -> list[str]:
    """Read authoritative tracking before the graph's capped provenance view.

    A present empty tracking row is authoritative too. A read failure must
    abort before any recovery anchors are written; trusting a best-effort miss
    could persist incomplete anchors that later authorize an incomplete purge.
    Older deployments with no tracking namespace keep the legacy fallback.
    """
    if storage is not None:
        if not getattr(storage, "supports_strict_point_reads", False):
            raise StorageCapabilityError(
                "Legacy recovery-anchor migration requires strict chunk-tracking reads"
            )
        row = await storage.get_by_id_strict(key)
        if has_chunk_tracking_row(row):
            return row["chunk_ids"]
    return (graph_sources or "").split(GRAPH_FIELD_SEP)


class _StorageMigrationMixin:
    """Mixin that owns one-shot data migrations on :class:`LightRAG`.

    Mixed into LightRAG only. Relies on attributes that the main class
    initializes in ``__post_init__`` (``doc_status``, ``full_entities``,
    ``full_relations``, ``chunk_entity_relation_graph``, ``entity_chunks``,
    ``relation_chunks``).
    """

    async def check_and_migrate_data(self):
        """Check if data migration is needed and perform migration if necessary"""
        async with get_data_init_lock():
            try:
                # Check if migration is needed:
                # 1. chunk_entity_relation_graph has entities and relations (count > 0)
                # 2. full_entities and full_relations are empty

                # Get all entity labels from graph
                all_entity_labels = (
                    await self.chunk_entity_relation_graph.get_all_labels()
                )

                if not all_entity_labels:
                    logger.debug("No entities found in graph, skipping migration check")
                    return

                try:
                    # Initialize chunk tracking storage after migration
                    await self._migrate_chunk_tracking_storage()
                except Exception as e:
                    logger.error(f"Error during chunk_tracking migration: {e}")
                    raise e

                # Check if full_entities and full_relations are empty
                # Get all processed documents to check their entity/relation data
                try:
                    # strict=True: this mapping is the ONLY input that decides
                    # which documents get recovery anchors written. A row that
                    # cannot be parsed must abort the migration, not be skipped
                    # — a partial mapping writes anchors for its siblings, after
                    # which the "anchors already exist" check above short-
                    # circuits every later startup, so the omitted document
                    # never gets anchors and every purge of it fails closed
                    # (409) for good. See the purge recovery contract.
                    processed_docs = await self.doc_status.get_docs_by_statuses(
                        [DocStatus.PROCESSED], strict=True
                    )

                    if not processed_docs:
                        logger.debug("No processed documents found, skipping migration")
                        return

                    # Check first few documents to see if they have full_entities/full_relations data
                    migration_needed = True
                    checked_count = 0
                    max_check = min(5, len(processed_docs))  # Check up to 5 documents

                    for doc_id in list(processed_docs.keys())[:max_check]:
                        checked_count += 1
                        entity_data = await self.full_entities.get_by_id(doc_id)
                        relation_data = await self.full_relations.get_by_id(doc_id)

                        if entity_data or relation_data:
                            migration_needed = False
                            break

                    if not migration_needed:
                        logger.debug(
                            "Full entities/relations data already exists, no migration needed"
                        )
                        return

                    logger.info(
                        f"Data migration needed: found {len(all_entity_labels)} entities in graph but no full_entities/full_relations data"
                    )

                    # Perform migration
                    await self._migrate_entity_relation_data(processed_docs)

                except Exception as e:
                    logger.error(f"Error during migration check: {e}")
                    raise e

            except Exception as e:
                logger.error(f"Error in data migration check: {e}")
                raise e

    async def _migrate_entity_relation_data(self, processed_docs: dict):
        """Backfill the per-document recovery anchors from existing KG data.

        Rules:

        * The chunk list of each entity / relation comes from its
          ``entity_chunks`` / ``relation_chunks`` row, read strictly; a present
          row wins even when empty. Graph ``source_id`` is a capped view and is
          used only when the row is confirmed absent. Anchors built from it
          would under-name a document's objects and let a later purge leave
          them behind, see "Chunk tracking authority" in
          docs/design/PurgeRecoveryContract.md.
        * Every read happens before the first anchor write, so a failed or
          unsupported strict read aborts with nothing written.
        * Reads are one point read per node and edge, issued serially. This
          one-shot migration accepts that cost; batch it with bounded
          concurrency if large-graph upgrades show slow startups.
        """
        logger.info(f"Starting data migration for {len(processed_docs)} documents")

        # Legacy content hashes can appear in several document manifests.
        chunk_owners = chunk_owners_from_manifests(processed_docs)
        legacy = [cid for cid in chunk_owners if LEGACY_CHUNK_ID.fullmatch(cid)]
        if legacy:
            documents = await self.doc_status.get_docs_by_statuses(
                list(DocStatus), strict=True
            )
            claims = chunk_owners_from_manifests(documents, set(legacy))
        for start in range(0, len(legacy), 500):
            batch = legacy[start : start + 500]
            rows = await read_chunk_ownership_rows(self.text_chunks, batch, set(batch))
            for cid, row in zip(batch, rows, strict=True):
                owner = stored_custom_kg_owner(row, claims.get(cid, set()), documents)
                if owner is not None:
                    chunk_owners[cid] = {owner} if owner in processed_docs else set()

        # Initialize document entity and relation mappings
        doc_entities = {}  # doc_id -> set of entity_names
        doc_relations = {}  # doc_id -> set of relation_pairs (as tuples)

        # Get all nodes and edges from graph
        all_nodes = await self.chunk_entity_relation_graph.get_all_nodes()
        all_edges = await self.chunk_entity_relation_graph.get_all_edges()

        # Process all nodes once
        for node in all_nodes:
            entity_id = node.get("entity_id") or node.get("id")
            if not entity_id:
                continue
            source_ids = await _migration_chunk_ids(
                self.entity_chunks, entity_id, node.get("source_id")
            )
            for chunk_id in source_ids:
                for doc_id in chunk_owners.get(chunk_id, ()):
                    doc_entities.setdefault(doc_id, set()).add(entity_id)

        # Process all edges once
        for edge in all_edges:
            src = edge.get("source")
            tgt = edge.get("target")
            if not src or not tgt:
                continue
            source_ids = await _migration_chunk_ids(
                self.relation_chunks,
                make_relation_chunk_key(src, tgt),
                edge.get("source_id"),
            )
            for chunk_id in source_ids:
                for doc_id in chunk_owners.get(chunk_id, ()):
                    doc_relations.setdefault(doc_id, set()).add(
                        tuple(sorted((src, tgt)))
                    )

        # Store the results in full_entities and full_relations
        migration_count = 0

        # Store entities
        if doc_entities:
            entities_data = {}
            for doc_id, entity_set in doc_entities.items():
                entities_data[doc_id] = {
                    "entity_names": list(entity_set),
                    "count": len(entity_set),
                }
            await self.full_entities.upsert(entities_data)

        # Store relations
        if doc_relations:
            relations_data = {}
            for doc_id, relation_set in doc_relations.items():
                # Convert tuples back to lists
                relations_data[doc_id] = {
                    "relation_pairs": [list(pair) for pair in relation_set],
                    "count": len(relation_set),
                }
            await self.full_relations.upsert(relations_data)

        migration_count = len(
            set(list(doc_entities.keys()) + list(doc_relations.keys()))
        )

        # Persist the migrated data
        await self.full_entities.index_done_callback()
        await self.full_relations.index_done_callback()

        logger.info(
            f"Data migration completed: migrated {migration_count} documents with entities/relations"
        )

    async def _migrate_chunk_tracking_before_creation(self) -> None:
        """Seed legacy tracking before a new row can suppress empty-store migration.

        SDK callers do not run the server's startup migrations. Use the same
        migration lock and propagate failures before any creation write. This
        checks only chunk tracking, not document-anchor migrations, and leaves
        existing non-empty namespaces (including authoritative empty rows) alone.
        A successful check is cached per instance, including when a namespace
        stays empty. Failed checks remain retryable; each worker checks once.
        """
        if self._chunk_tracking_migration_checked:
            return
        async with get_data_init_lock():
            # Another creation on this instance may have completed the check
            # while this caller waited for the shared initialization lock.
            if self._chunk_tracking_migration_checked:
                return
            await self._migrate_chunk_tracking_storage()
            self._chunk_tracking_migration_checked = True

    async def _migrate_chunk_tracking_storage(self) -> None:
        """Ensure entity/relation chunk tracking KV stores exist and are seeded."""

        if not self.entity_chunks or not self.relation_chunks:
            return

        need_entity_migration = False
        need_relation_migration = False

        try:
            need_entity_migration = await self.entity_chunks.is_empty()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error(f"Failed to check entity chunks storage: {exc}")
            raise exc

        try:
            need_relation_migration = await self.relation_chunks.is_empty()
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error(f"Failed to check relation chunks storage: {exc}")
            raise exc

        if not need_entity_migration and not need_relation_migration:
            return

        BATCH_SIZE = 500  # Process 500 records per batch

        if need_entity_migration:
            try:
                nodes = await self.chunk_entity_relation_graph.get_all_nodes()
            except Exception as exc:
                # Complete-or-raise, matching _migrate_entity_relation_data:
                # degrading to an empty list would record a "completed"
                # backfill built from nothing, and chunk-tracking would then
                # silently miss every entity until manually repaired.
                logger.error(f"Failed to fetch nodes for chunk migration: {exc}")
                raise

            logger.info(f"Starting chunk_tracking data migration: {len(nodes)} nodes")

            # Process nodes in batches
            total_nodes = len(nodes)
            total_batches = (total_nodes + BATCH_SIZE - 1) // BATCH_SIZE
            total_migrated = 0

            for batch_idx in range(total_batches):
                start_idx = batch_idx * BATCH_SIZE
                end_idx = min((batch_idx + 1) * BATCH_SIZE, total_nodes)
                batch_nodes = nodes[start_idx:end_idx]

                upsert_payload: dict[str, dict[str, object]] = {}
                for node in batch_nodes:
                    entity_id = node.get("entity_id") or node.get("id")
                    if not entity_id:
                        continue

                    raw_source = node.get("source_id") or ""
                    chunk_ids = [
                        chunk_id
                        for chunk_id in raw_source.split(GRAPH_FIELD_SEP)
                        if chunk_id
                    ]
                    if not chunk_ids:
                        continue

                    upsert_payload[entity_id] = {
                        "chunk_ids": chunk_ids,
                        "count": len(chunk_ids),
                    }

                if upsert_payload:
                    await self.entity_chunks.upsert(upsert_payload)
                    total_migrated += len(upsert_payload)
                    logger.info(
                        f"Processed entity batch {batch_idx + 1}/{total_batches}: {len(upsert_payload)} records (total: {total_migrated}/{total_nodes})"
                    )

            if total_migrated > 0:
                # Persist entity_chunks data to disk
                await self.entity_chunks.index_done_callback()
                logger.info(
                    f"Entity chunk_tracking migration completed: {total_migrated} records persisted"
                )

        if need_relation_migration:
            try:
                edges = await self.chunk_entity_relation_graph.get_all_edges()
            except Exception as exc:
                # Same contract as the nodes read above.
                logger.error(f"Failed to fetch edges for chunk migration: {exc}")
                raise

            logger.info(f"Starting chunk_tracking data migration: {len(edges)} edges")

            # Process edges in batches
            total_edges = len(edges)
            total_batches = (total_edges + BATCH_SIZE - 1) // BATCH_SIZE
            total_migrated = 0

            for batch_idx in range(total_batches):
                start_idx = batch_idx * BATCH_SIZE
                end_idx = min((batch_idx + 1) * BATCH_SIZE, total_edges)
                batch_edges = edges[start_idx:end_idx]

                upsert_payload: dict[str, dict[str, object]] = {}
                for edge in batch_edges:
                    src = edge.get("source") or edge.get("src_id") or edge.get("src")
                    tgt = edge.get("target") or edge.get("tgt_id") or edge.get("tgt")
                    if not src or not tgt:
                        continue

                    raw_source = edge.get("source_id") or ""
                    chunk_ids = [
                        chunk_id
                        for chunk_id in raw_source.split(GRAPH_FIELD_SEP)
                        if chunk_id
                    ]
                    if not chunk_ids:
                        continue

                    storage_key = make_relation_chunk_key(src, tgt)
                    upsert_payload[storage_key] = {
                        "chunk_ids": chunk_ids,
                        "count": len(chunk_ids),
                    }

                if upsert_payload:
                    await self.relation_chunks.upsert(upsert_payload)
                    total_migrated += len(upsert_payload)
                    logger.info(
                        f"Processed relation batch {batch_idx + 1}/{total_batches}: {len(upsert_payload)} records (total: {total_migrated}/{total_edges})"
                    )

            if total_migrated > 0:
                # Persist relation_chunks data to disk
                await self.relation_chunks.index_done_callback()
                logger.info(
                    f"Relation chunk_tracking migration completed: {total_migrated} records persisted"
                )
