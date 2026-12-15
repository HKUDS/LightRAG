"""Split historical chunks shared by document manifests. Stop all workspace writers first."""

import argparse
import asyncio
import os
from collections import defaultdict
from dataclasses import replace

import numpy as np

from lightrag.config_store import write_corpus_version
from lightrag.constants import (
    DEFAULT_WORKING_DIR,
    GRAPH_FIELD_SEP,
    KG_PURGE_METADATA_KEY,
)
from lightrag.legacy_chunks import (
    VERIFIED,
    read_ownership,
    record_ownership,
    scan_manifests,
)
from lightrag.utils import (
    EmbeddingFunc,
    apply_source_ids_limit,
    compute_mdhash_id,
    get_env_value,
    has_chunk_tracking_row,
    make_relation_chunk_key,
    make_relation_vdb_ids,
    normalize_server_workspace,
)
from lightrag.utils_graph import apply_relation_weight_floor
from lightrag.utils_pipeline import (
    doc_status_custom_chunk_patch,
    doc_status_field,
)

WRITER = "repair_shared_chunks"


def _new_id(doc, old):
    return compute_mdhash_id(f"{len(doc)}:{doc}:{old}", prefix="split-chunk-")


async def _copy_vector(rag, store, old, rows):
    vectors = await store.get_vectors_by_ids([old])
    if old not in vectors:
        raise ValueError(
            f"Missing vector {old}. Restore the workspace backup and rerun repair."
        )
    vector = np.asarray(vectors[old], dtype=np.float32)
    content = next(iter(rows.values()))["content"]

    async def replay(texts, **kwargs):
        if any(text != content for text in texts):
            raise ValueError(
                f"Unexpected pending embedding during offline copy of {old}"
            )
        return np.repeat(vector[None, :], len(texts), axis=0)

    # The public upsert computes embeddings at flush. This tool owns the
    # offline instance and supplies the stored embedding for this one input.
    original = store.embedding_func
    store.embedding_func = replace(original, func=replay)
    try:
        await store.upsert(rows)
        await rag._flush_storages([store])
        if await store.has_pending_index_ops():
            raise RuntimeError(f"Vector write still pending after copying {old}")
        copied = await store.get_vectors_by_ids(list(rows))
        for key in rows:
            if key not in copied or not np.allclose(
                copied[key], vector, rtol=1e-3, atol=1e-5
            ):
                raise RuntimeError(f"Stored embedding did not round-trip for {key}")
    finally:
        store.embedding_func = original


async def _replacements(rag, owners, *, fresh):
    replacements = {}
    for old, doc_ids in owners.items():
        source = await rag.text_chunks.get_by_id_strict(old)
        if not source or not isinstance(source.get("content"), str):
            raise ValueError(
                f"Missing text for {old}. Restore a pre-deletion workspace backup."
            )
        keys = [_new_id(doc, old) for doc in doc_ids]
        if fresh:
            occupied = set()
            if getattr(rag.chunks_vdb, "persists_vectors", True):
                if old not in await rag.chunks_vdb.get_vectors_by_ids([old]):
                    raise ValueError(
                        f"Missing vector {old}. Restore the pre-deletion workspace backup."
                    )
                rows = await rag.chunks_vdb.get_by_ids_strict(keys)
                occupied = {
                    key for key, row in zip(keys, rows, strict=True) if row is not None
                }
            for key in keys:
                if (
                    key in occupied
                    or await rag.text_chunks.get_by_id_strict(key) is not None
                ):
                    raise ValueError(
                        f"Destination {key} already exists. Inspect it before repair."
                    )
        if "source_id" in source or source.get("full_doc_id") not in doc_ids:
            # A direct importer can own the physical row without a manifest.
            # Leave that row and its graph references in place.
            keys = [old, *keys]
        replacements[old] = keys
    return replacements


async def _write_copies(rag, docs, owners, updates):
    # The legacy row's index is exact for the owner that wrote it last. The
    # others take their manifest position, which v1.4.16 compacted when a
    # document repeated a paragraph. The updated manifests also describe
    # positions after a partial switch.
    positions = {
        doc: {chunk: index for index, chunk in enumerate(fields["chunks_list"])}
        for doc, fields in updates.items()
    }
    for old, doc_ids in owners.items():
        source = await rag.text_chunks.get_by_id_strict(old)
        rows = {}
        for doc in doc_ids:
            destination = _new_id(doc, old)
            order = positions[doc][destination]
            if source.get("full_doc_id") == doc and isinstance(
                source.get("chunk_order_index"), int
            ):
                order = source["chunk_order_index"]
            row = dict(
                source,
                chunk_order_index=order,
                full_doc_id=doc,
                file_path=doc_status_field(docs[doc], "file_path"),
            )
            # Some backends return their own storage ID in the payload.
            for key in ("_id", "__id__", "id", "source_id"):
                row.pop(key, None)
            rows[destination] = row
        await rag.text_chunks.upsert(rows)
        await rag._flush_storages([rag.text_chunks])
        if await rag.text_chunks.has_retained_writes():
            raise RuntimeError("Text copy still buffered after flush")
        for key, row in rows.items():
            stored = await rag.text_chunks.get_by_id_strict(key)
            if not stored or any(
                stored.get(f) != row.get(f)
                for f in (
                    "full_doc_id",
                    "content",
                    "llm_cache_list",
                    "chunk_order_index",
                )
            ):
                raise RuntimeError(f"Text copy {key} did not persist")
        await _copy_chunk_kg_refs(rag, old, list(rows))
        if getattr(rag.chunks_vdb, "persists_vectors", True):
            await _copy_vector(rag, rag.chunks_vdb, old, rows)


async def _copy_chunk_kg_refs(rag, old, keys):
    """Give every copy the shared chunk's forward-index row, if it has one.

    The copies hold the same text, so they name the same objects. A chunk
    without a row (indexed before the forward index existed) leaves its
    copies without one too, for the forward-index rebuild tool to fill.
    """
    source = await rag.chunk_kg_refs.get_by_id_strict(old)
    if source is None:
        return
    fields = ("entity_names", "relation_pairs")
    row = {
        "entity_names": list(source.get("entity_names") or []),
        "relation_pairs": [list(p) for p in source.get("relation_pairs") or []],
    }
    # A fresh dict per key: a backend's upsert may add bookkeeping to it.
    await rag.chunk_kg_refs.upsert({key: dict(row) for key in keys})
    await rag._flush_storages([rag.chunk_kg_refs])
    if await rag.chunk_kg_refs.has_retained_writes():
        raise RuntimeError("Forward-index copy still buffered after flush")
    for key in keys:
        stored = await rag.chunk_kg_refs.get_by_id_strict(key)
        if not stored or any(stored.get(f) != row[f] for f in fields):
            raise RuntimeError(f"Forward-index copy {key} did not persist")


def _expand(ids, replacements):
    return list(
        dict.fromkeys(new for old in ids for new in replacements.get(old, [old]))
    )


async def _rewrite_vector(rag, store, names, source):
    edge = len(names) == 2
    keys = (
        make_relation_vdb_ids(*names)
        if edge
        else [compute_mdhash_id(names[0], prefix="ent-")]
    )
    rows = await store.get_by_ids_strict(keys)
    for key, row in zip(keys, rows, strict=True):
        if row is None:
            continue
        provenance = row.get("source_id")
        if edge:
            # Concatenating endpoints can produce the same key for unrelated pairs.
            if "src_id" in row or "tgt_id" in row:
                endpoints = (row.get("src_id"), row.get("tgt_id"))
            else:
                # PostgreSQL's persisted shape uses source_id for the first endpoint.
                endpoints = (row.get("source_id"), row.get("target_id"))
                provenance = GRAPH_FIELD_SEP.join(row.get("chunk_ids") or [])
            if not all(isinstance(name, str) and name for name in endpoints):
                raise ValueError(f"Cannot identify endpoints of relation vector {key}")
            if tuple(sorted(endpoints)) != names:
                continue
            identity = {"src_id": endpoints[0], "tgt_id": endpoints[1]}
        else:
            identity = {"entity_name": names[0]}
        if provenance != source:
            payload = dict(
                identity,
                source_id=source,
                file_path=row.get("file_path"),
                content=row["content"],
            )
            await _copy_vector(rag, store, key, {key: payload})


async def _rewrite_graph(rag, replacements, updates, owners):
    manifest_owners = defaultdict(set)
    for doc, fields in updates.items():
        for key in fields["chunks_list"]:
            manifest_owners[key].add(doc)
    for old, claims in owners.items():
        manifest_owners[old].update(claims)
    affected_ids = set(replacements) | {
        key for keys in replacements.values() for key in keys
    }
    anchors = {doc: (set(), set()) for doc in updates}
    graph = rag.chunk_entity_relation_graph
    pending = []

    async def stage_object(names, record, tracker, key, tracked):
        edge = len(names) == 2
        # A batch miss alone does not guarantee absence on every KV backend.
        if tracked is None:
            tracked = await tracker.get_by_id_strict(key)
        if tracked is not None and not has_chunk_tracking_row(tracked):
            raise ValueError(f"Invalid chunk tracking row {key}")
        visible = (record.get("source_id") or "").split(GRAPH_FIELD_SEP)
        tracked_ids = (
            tracked["chunk_ids"] if tracked is not None else [c for c in visible if c]
        )
        for chunk in tracked_ids:
            for doc in manifest_owners.get(chunk, ()):
                anchors[doc][int(edge)].add(names if edge else names[0])
        if affected_ids.isdisjoint(visible) and affected_ids.isdisjoint(tracked_ids):
            return
        ids = _expand(tracked_ids, replacements)
        await tracker.upsert({key: {"chunk_ids": ids, "count": len(ids)}})
        source = GRAPH_FIELD_SEP.join(
            apply_source_ids_limit(
                ids,
                rag.max_source_ids_per_relation
                if edge
                else rag.max_source_ids_per_entity,
                rag.source_ids_limit_method,
            )
        )
        pending.append((names, {**record, "source_id": source}))

    # Some backends iterate a live graph. Stage only affected objects and
    # publish their complete tracking before writing capped graph sources.
    # Release scan cursors before requesting a second backend connection.
    label_batches = [list(labels) async for labels in graph.iter_labels(500)]
    for labels in label_batches:
        nodes = await graph.get_nodes_batch(labels)
        tracking = await rag.entity_chunks.get_by_ids(labels)
        for name, tracked in zip(labels, tracking, strict=True):
            if name not in nodes:
                raise RuntimeError(f"Graph scan lost node {name}")
            await stage_object((name,), nodes[name], rag.entity_chunks, name, tracked)
    edge_batches = [
        [tuple(sorted((e["source"], e["target"]))) for e in batch]
        async for batch in graph.iter_edges(500)
    ]
    for pairs in edge_batches:
        edges = await graph.get_edges_batch([{"src": s, "tgt": t} for s, t in pairs])
        keys = [make_relation_chunk_key(*pair) for pair in pairs]
        tracking = await rag.relation_chunks.get_by_ids(keys)
        for pair, key, tracked in zip(pairs, keys, tracking, strict=True):
            if pair not in edges:
                raise RuntimeError(f"Graph scan lost edge {pair[0]}, {pair[1]}")
            await stage_object(pair, edges[pair], rag.relation_chunks, key, tracked)

    await rag._flush_storages([rag.entity_chunks, rag.relation_chunks])
    for tracker in (rag.entity_chunks, rag.relation_chunks):
        if await tracker.has_retained_writes():
            raise RuntimeError(f"Repair writes still pending in {tracker.namespace}")
    for names, record in pending:
        edge = len(names) == 2
        source = record["source_id"]
        store = rag.relationships_vdb if edge else rag.entities_vdb
        if getattr(store, "persists_vectors", True):
            await _rewrite_vector(rag, store, names, source)
        if edge:
            record["weight"] = apply_relation_weight_floor(
                record.get("weight", 1), source
            )
            await graph.upsert_edge(*names, record)
        else:
            await graph.upsert_node(names[0], record)
    await rag._flush_storages([graph])
    # The complete walk includes each affected document's private chunks.
    # Union existing anchors too: legacy rows may name candidates that are
    # no longer visible in the current graph.
    for doc, (names, pairs) in anchors.items():
        for store, field, values in (
            (rag.full_entities, "entity_names", names),
            (rag.full_relations, "relation_pairs", pairs),
        ):
            old = await store.get_by_id_strict(doc)
            if old is not None:
                previous = old[field]
                if not isinstance(previous, list):
                    raise ValueError(f"Invalid {field} anchor on {doc}")
                values.update(
                    tuple(v) if field == "relation_pairs" else v for v in previous
                )
            items = sorted(values)
            if field == "relation_pairs":
                items = [list(pair) for pair in items]
            await store.upsert({doc: {field: items, "count": len(items)}})
    await rag._flush_storages([rag.full_entities, rag.full_relations])
    for store in (rag.full_entities, rag.full_relations):
        if await store.has_retained_writes():
            raise RuntimeError(f"Repair writes still pending in {store.namespace}")


def _manifest_updates(docs, owners):
    by_doc = defaultdict(dict)
    for old, claims in owners.items():
        for doc in claims:
            by_doc[doc][old] = _new_id(doc, old)
    updates = {}
    for doc, keys in by_doc.items():
        status = docs[doc]
        ids = doc_status_field(status, "chunks_list")
        if doc_status_custom_chunk_patch(status):
            raise ValueError(
                f"Document {doc} has a staged patch. Restore the pre-patch backup before repair."
            )
        if not all(old in ids or new in ids for old, new in keys.items()):
            raise ValueError(
                f"Manifest changed during offline repair: {doc}. Restore the backup."
            )
        if KG_PURGE_METADATA_KEY in (doc_status_field(status, "metadata") or {}):
            # A prepared purge may already have committed graph deletions.
            raise ValueError(
                f"Document {doc} has a purge journal. Restore a consistent pre-purge backup before repair."
            )
        updates[doc] = {"chunks_list": [keys.get(old, old) for old in ids]}
    return updates


async def repair_shared_chunks(rag, *, apply=False):
    """Run with all workspace writers stopped until apply (or its retry) succeeds."""
    state = await read_ownership(rag)
    if state == VERIFIED:
        return {}
    docs, claims = await scan_manifests(rag)
    owners = (
        {entry["chunk_id"]: entry["doc_ids"] for entry in state["owners"]}
        if state
        else {key: sorted(docs) for key, docs in claims.items() if len(docs) > 1}
    )
    if not owners:
        if apply and docs:
            await record_ownership(rag, VERIFIED, WRITER)
        return {}
    if state and any(
        doc_ids - set(owners.get(key, ()))
        for key, doc_ids in claims.items()
        if key in owners or len(doc_ids) > 1
    ):
        raise ValueError(
            "Workspace manifests changed after repair began. Restore the offline backup."
        )
    updates = _manifest_updates(docs, owners)
    if state is None or state["phase"] == "copy":
        replacements = await _replacements(rag, owners, fresh=state is None)
        if not apply:
            return owners
        plan = [{"chunk_id": old, "doc_ids": docs} for old, docs in owners.items()]
        if not state:
            await record_ownership(rag, {"phase": "copy", "owners": plan}, WRITER)
        await _write_copies(rag, docs, owners, updates)
        await _rewrite_graph(rag, replacements, updates, owners)
        for doc, fields in updates.items():
            await rag.doc_status.update_doc_status_fields(doc, fields)
        await rag._flush_storages([rag.doc_status])
        state = {
            "phase": "retire",
            "owners": plan,
            "delete": [old for old, keys in replacements.items() if old not in keys],
        }
        await record_ownership(rag, state, WRITER)
    if apply:
        if state["phase"] != "retire":
            raise RuntimeError("Old chunks require a durable retirement checkpoint")
        obsolete = state["delete"]
        for doc, fields in updates.items():
            stored = await rag.doc_status.get_by_id_strict(doc)
            if stored is None or any(stored.get(k) != v for k, v in fields.items()):
                raise RuntimeError(f"Re-keyed manifest did not persist: {doc}")
        if obsolete:
            stores = [rag.text_chunks, rag.chunk_kg_refs]
            if getattr(rag.chunks_vdb, "persists_vectors", True):
                stores.insert(0, rag.chunks_vdb)
            for store in stores:
                await store.delete(obsolete)
            await rag._flush_storages(stores)
            for store in stores:
                if await store.has_pending_index_ops(include_deletes=True):
                    raise RuntimeError(
                        f"Old chunk deletion still pending in {store.namespace}"
                    )
            if getattr(rag.chunks_vdb, "persists_vectors", True):
                if any(
                    row is not None
                    for row in await rag.chunks_vdb.get_by_ids_strict(obsolete)
                ):
                    raise RuntimeError("Old chunk vectors still exist after retirement")
            for old in obsolete:
                if await rag.text_chunks.get_by_id_strict(old) is not None:
                    raise RuntimeError(f"Old chunk {old} still exists after retirement")
        await write_corpus_version(
            rag.configuration_storage, rag.workspace, updated_by=WRITER
        )
        await record_ownership(rag, VERIFIED, WRITER)
    return owners


async def _run(apply):
    from lightrag import LightRAG

    async def no_model(*args, **kwargs):
        raise RuntimeError(
            "Offline repair requires initialized embedding baselines. Start the upgraded workspace with its real model first."
        )

    from lightrag.kg.factory import get_storage_class

    vector_storage = os.getenv("LIGHTRAG_VECTOR_STORAGE", "NanoVectorDBStorage")
    embedding = None
    if getattr(get_storage_class(vector_storage), "persists_vectors", True):
        dim = get_env_value("EMBEDDING_DIM", None, int, special_none=True)
        if dim is None:
            # Resolve provider defaults exactly as a server using the same .env.
            from lightrag.api.config import initialize_config, parse_args

            args = parse_args([])
            initialize_config(args)
            from lightrag.api.lightrag_server import create_embedding_function_from_args

            configured = create_embedding_function_from_args(args)
            if not configured.embedding_dim:
                raise ValueError(
                    "Cannot resolve the workspace embedding dimension. Install its binding or supply its original EMBEDDING_DIM."
                )
            embedding = replace(configured, func=no_model)
        else:
            embedding = EmbeddingFunc(
                embedding_dim=dim,
                model_name=get_env_value("EMBEDDING_MODEL", None, special_none=True),
                func=no_model,
            )

    rag = LightRAG(
        working_dir=os.getenv("WORKING_DIR", DEFAULT_WORKING_DIR),
        # The server sanitizes WORKSPACE; a raw name would open another namespace.
        workspace=normalize_server_workspace(os.getenv("WORKSPACE", "")) or "",
        kv_storage=os.getenv("LIGHTRAG_KV_STORAGE", "JsonKVStorage"),
        doc_status_storage=os.getenv(
            "LIGHTRAG_DOC_STATUS_STORAGE", "JsonDocStatusStorage"
        ),
        graph_storage=os.getenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"),
        vector_storage=vector_storage,
        llm_model_func=no_model,
        embedding_func=embedding,
    )
    await rag.initialize_storages()
    try:
        if not apply:
            state = await read_ownership(rag)
            if state and state != VERIFIED:
                print(
                    f"Repair in progress ({state['phase']} phase). Resume with --apply."
                )
                return
        owners = await repair_shared_chunks(rag, apply=apply)
        for key, docs in owners.items():
            print(f"{key}: {', '.join(docs)}")
        print(f"{len(owners)} shared chunk(s) {'repaired' if apply else 'found'}")
    finally:
        await rag.finalize_storages()


def main():
    from dotenv import load_dotenv

    load_dotenv(".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Apply or resume the repair"
    )
    asyncio.run(_run(parser.parse_args().apply))


if __name__ == "__main__":
    main()
