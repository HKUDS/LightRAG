"""Offline repair of shared legacy chunks and deletion of their owners."""

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.constants import (
    CUSTOM_CHUNK_PATCH_METADATA_KEY,
    GRAPH_FIELD_SEP,
    KG_PURGE_PHASE_PREPARED,
)
from lightrag.legacy_chunks import (
    REPAIR_TOOL,
    VERIFIED,
    guard_legacy_purge,
    read_ownership,
)
from lightrag.tools.repair_shared_chunks import _new_id, _run, repair_shared_chunks
from lightrag.utils import (
    EmbeddingFunc,
    Tokenizer,
    compute_mdhash_id,
    make_relation_chunk_key,
    make_relation_vdb_ids,
)
from lightrag.utils_pipeline import make_kg_purge_operation_id
from tests._graph_lifecycle import _Characters, _no_llm

pytestmark = pytest.mark.offline


async def _seed_shared_legacy_chunks(rag, *, custom_owner=False, source_marker=True):
    """Model the upgraded manifests A=[Y,X], B=[X] and their physical rows."""
    shared = compute_mdhash_id("shared paragraph", prefix="chunk-")
    private = compute_mdhash_id("private paragraph", prefix="chunk-")
    cache_id = "default:extract:legacy"
    shared_row = {
        "content": "shared paragraph",
        "full_doc_id": "A",
        "file_path": "A.txt",
        "tokens": 2,
        # A repeated paragraph earlier in A left a gap below the manifest position.
        "chunk_order_index": 2,
        "llm_cache_list": [cache_id],
    }
    await rag.llm_response_cache.upsert(
        {
            cache_id: {
                "cache_type": "extract",
                "original_prompt": "extract legacy evidence",
                "return": "entity<|#|>Atlas<|#|>company<|#|>Curated Atlas\n<|COMPLETE|>",
            }
        }
    )
    if custom_owner:
        # A direct KG import before the fix overwrote X at the same physical key.
        shared_row["full_doc_id"] = "C"
        if source_marker:
            shared_row["source_id"] = "curated-source"
    chunks = {
        shared: shared_row,
        private: {
            "content": "private paragraph",
            "full_doc_id": "A",
            "tokens": 2,
            "file_path": "A.txt",
            "chunk_order_index": 0,
        },
    }
    await rag.text_chunks.upsert(chunks)
    await rag.chunks_vdb.upsert(chunks)
    await rag.acreate_entity(
        "Atlas",
        {
            "source_id": shared,
            "description": "Curated Atlas" if custom_owner else "Atlas",
        },
    )
    await rag.acreate_entity(
        "Borealis", {"source_id": shared, "description": "Borealis"}
    )
    await rag.acreate_relation(
        "Atlas", "Borealis", {"source_id": shared, "description": "Alliance"}
    )
    for doc_id, manifest in (("A", [private, shared]), ("B", [shared])):
        await rag.doc_status.upsert(
            {
                doc_id: {
                    "status": DocStatus.PROCESSED,
                    "content_summary": doc_id,
                    "content_length": sum(
                        len(chunks[key]["content"]) for key in manifest
                    ),
                    "file_path": f"{doc_id}.txt",
                    "created_at": "2026-01-01T00:00:00",
                    "updated_at": "2026-01-01T00:00:00",
                    "chunks_count": len(manifest),
                    "chunks_list": manifest,
                }
            }
        )
        await rag.full_entities.upsert(
            {doc_id: {"entity_names": ["Atlas"], "count": 1}}
        )
        await rag.full_relations.upsert({doc_id: {"relation_pairs": [], "count": 0}})
    return shared, private


@pytest.mark.asyncio
async def test_repair_shared_legacy_chunk_and_delete_each_owner(
    creation_rag, monkeypatch
):
    rag = creation_rag

    async def by_content(texts, **kwargs):
        # Unequal per-text vectors: copying the wrong source must not match.
        return np.array([[len(t), sum(map(ord, t)) % 101, *[1.0] * 6] for t in texts])

    monkeypatch.setattr(rag.chunks_vdb.embedding_func, "func", by_content)
    shared, private = await _seed_shared_legacy_chunks(rag)
    await rag.full_entities.upsert({"B": {"entity_names": ["Archived"], "count": 1}})
    # A forward-index row (written by the rebuild tool before the repair).
    refs = {
        "entity_names": ["Atlas", "Borealis"],
        "relation_pairs": [["Atlas", "Borealis"]],
    }
    await rag.chunk_kg_refs.upsert({shared: dict(refs)})
    cache_id = "default:extract:legacy"
    await rag._insert_done()
    original = await rag.chunks_vdb.get_vectors_by_ids([shared, private])
    assert original[shared] != pytest.approx(original[private])
    refused = await rag.adelete_by_doc_id("A")
    assert refused.status_code == 409 and "repair_shared_chunks" in refused.message
    assert await repair_shared_chunks(rag) == {shared: ["A", "B"]}
    assert await read_ownership(rag) is None
    for store in (rag.text_chunks, rag.chunks_vdb):
        assert await store.get_by_id(shared)
        assert await store.get_by_id(private)
    assert (await rag.chunk_entity_relation_graph.get_node("Atlas"))[
        "source_id"
    ] == shared
    # Interrupt between durable manifest switches, when rescanning would see
    # a single owner and miss the unfinished migration.
    update = rag.doc_status.update_doc_status_fields

    async def interrupt(doc, fields, **kwargs):
        if doc == "B":
            raise OSError("interrupted manifest switch")
        await update(doc, fields, **kwargs)

    provider_calls = []

    async def provider(texts, **kwargs):
        provider_calls.append(texts)
        raise AssertionError("Repair must copy the stored vector")

    with monkeypatch.context() as offline:
        offline.setattr(rag.chunks_vdb.embedding_func, "func", provider)
        with monkeypatch.context() as patch:
            patch.setattr(rag.doc_status, "update_doc_status_fields", interrupt)
            with pytest.raises(OSError, match="interrupted manifest switch"):
                await repair_shared_chunks(rag, apply=True)
        plan = [{"chunk_id": shared, "doc_ids": ["A", "B"]}]
        assert await read_ownership(rag) == {"phase": "copy", "owners": plan}
        assert shared not in (await rag.doc_status.get_by_id("A"))["chunks_list"]
        assert (await rag.doc_status.get_by_id("B"))["chunks_list"] == [shared]

        refused = await rag.adelete_by_doc_id("B")
        assert refused.status_code == 409
        assert (
            "Resume the offline repair" in refused.message
            and "--apply" in refused.message
        )
        assert (await rag.doc_status.get_by_id("B"))["chunks_list"] == [shared]
        for store in (rag.text_chunks, rag.chunks_vdb):
            assert await store.get_by_id(shared)

        # Cut retirement after the old vector is gone but before the old text
        # disappears. Resume must no longer need the old embedding.
        async def interrupt_retirement(ids):
            assert ids == [shared]
            await rag._flush_storages([rag.chunks_vdb])
            raise OSError("interrupted old chunk retirement")

        with monkeypatch.context() as patch:
            patch.setattr(rag.text_chunks, "delete", interrupt_retirement)
            with pytest.raises(OSError, match="interrupted old chunk retirement"):
                await repair_shared_chunks(rag, apply=True)
        assert await read_ownership(rag) == {
            "phase": "retire",
            "owners": plan,
            "delete": [shared],
        }
        assert await rag.chunks_vdb.get_by_id(shared) is None
        assert await rag.text_chunks.get_by_id(shared) is not None
        await repair_shared_chunks(rag, apply=True)
    assert provider_calls == []
    assert await read_ownership(rag) == VERIFIED
    assert await repair_shared_chunks(rag, apply=True) == {}
    (b,) = (await rag.doc_status.get_by_id("B"))["chunks_list"]
    y, a = (await rag.doc_status.get_by_id("A"))["chunks_list"]
    assert (await rag.text_chunks.get_by_id(a))["chunk_order_index"] == 2
    assert (await rag.text_chunks.get_by_id(b))["chunk_order_index"] == 0
    assert (await rag.chunk_entity_relation_graph.get_edge("Atlas", "Borealis"))[
        "weight"
    ] == 2.0
    assert set((await rag.full_entities.get_by_id("B"))["entity_names"]) == {
        "Archived",
        "Atlas",
        "Borealis",
    }
    assert y == private and len({a, b, shared}) == 3
    assert set((await rag.entity_chunks.get_by_id("Atlas"))["chunk_ids"]) == {a, b}
    assert await rag.text_chunks.get_by_id(shared) is None
    assert await rag.chunks_vdb.get_by_id(shared) is None
    # Each copy names the shared chunk's objects; the old row is retired.
    copied = await rag.chunk_kg_refs.get_by_ids([a, b, shared])
    assert [{k: r[k] for k in refs} if r else r for r in copied] == [refs, refs, None]
    result = await rag.adelete_by_doc_id("A")
    assert result.status_code == 200, result.message
    assert await rag.chunk_kg_refs.get_by_id(a) is None
    row = await rag.text_chunks.get_by_id(b)
    assert row["full_doc_id"] == "B" and row["llm_cache_list"] == [cache_id]
    assert await rag.llm_response_cache.get_by_id(cache_id)
    assert (await rag.chunks_vdb.get_vectors_by_ids([b]))[b] == pytest.approx(
        original[shared]
    )
    assert (await rag.chunk_entity_relation_graph.get_node("Atlas"))["source_id"] == b
    assert (await rag.chunk_entity_relation_graph.get_edge("Atlas", "Borealis"))[
        "source_id"
    ] == b
    relation = await rag.relation_chunks.get_by_id(
        make_relation_chunk_key("Atlas", "Borealis")
    )
    assert relation["chunk_ids"] == [b]
    result = await rag.adelete_by_doc_id("B", delete_llm_cache=True)
    assert result.status_code == 200, result.message
    for store in (rag.text_chunks, rag.chunks_vdb):
        assert await store.get_by_id(b) is None
    assert await rag.chunk_entity_relation_graph.get_node("Atlas") is None
    assert await rag.chunk_entity_relation_graph.get_edge("Atlas", "Borealis") is None
    assert await rag.llm_response_cache.get_by_id(cache_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("other_claim", [None, "manifest", "staged"])
async def test_clean_legacy_workspace_certified_once(
    creation_rag, monkeypatch, other_claim, lightrag_log_records
):
    rag = creation_rag
    shared, private = await _seed_shared_legacy_chunks(rag)
    await rag.doc_status.update_doc_status_fields("A", {"chunks_list": [private]})
    if other_claim:
        third = await rag.doc_status.get_by_id("A")
        third["chunks_list"] = [private] if other_claim == "manifest" else []
        if other_claim == "staged":
            third["metadata"] = {
                CUSTOM_CHUNK_PATCH_METADATA_KEY: {"chunk_ids": [private]}
            }
        await rag.doc_status.upsert({"C": third})
    calls = []
    original = rag.doc_status.get_docs_by_statuses

    async def counted(*args, **kwargs):
        calls.append(kwargs)
        return await original(*args, **kwargs)

    monkeypatch.setattr(rag.doc_status, "get_docs_by_statuses", counted)

    await guard_legacy_purge(rag, "B", ["B-chunk-001"])
    assert calls == [] and await read_ownership(rag) is None
    await guard_legacy_purge(rag, "B", [shared])
    if other_claim:
        assert await read_ownership(rag) is None
        assert any(
            record.levelname == "WARNING" and REPAIR_TOOL in record.getMessage()
            for record in lightrag_log_records
        )
    else:
        assert await read_ownership(rag) == VERIFIED
    result = await rag.adelete_by_doc_id("B")
    assert result.status_code == 200, result.message
    assert calls == [{"strict": True}] * (2 if other_claim else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True], ids=["preview", "apply"])
async def test_offline_repair_refuses_started_purge(creation_rag, apply):
    rag = creation_rag
    shared, _ = await _seed_shared_legacy_chunks(rag, custom_owner=True)
    await rag._insert_done()
    await rag._write_kg_purge_phase(
        "B",
        KG_PURGE_PHASE_PREPARED,
        operation_id=make_kg_purge_operation_id("B", [shared]),
        chunk_count=1,
        stamp_deleting=True,
    )
    graph = rag.chunk_entity_relation_graph
    await graph.delete_node("Atlas")
    await rag._flush_storages([graph])
    before = await rag.doc_status.get_by_id_strict("B")
    with pytest.raises(ValueError, match="consistent pre-purge backup"):
        await repair_shared_chunks(rag, apply=apply)
    assert await read_ownership(rag) is None
    assert await rag.doc_status.get_by_id_strict("B") == before
    assert await rag.text_chunks.get_by_id_strict(_new_id("A", shared)) is None
    assert await graph.get_node("Atlas") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source_marker", [True, False])
async def test_offline_repair_preserves_custom_owner(creation_rag, source_marker):
    rag = creation_rag
    shared, _ = await _seed_shared_legacy_chunks(
        rag, custom_owner=True, source_marker=source_marker
    )
    await rag._insert_done()
    await repair_shared_chunks(rag, apply=True)
    for doc in ("B", "A"):
        result = await rag.adelete_by_doc_id(doc)
        assert result.status_code == 200, result.message
    assert (await rag.text_chunks.get_by_id(shared))["full_doc_id"] == "C"
    assert (await rag.chunks_vdb.get_by_id(shared))["full_doc_id"] == "C"
    assert (await rag.chunk_entity_relation_graph.get_node("Atlas"))[
        "source_id"
    ] == shared


def test_split_chunk_id_fits_milvus_primary_key():
    doc = compute_mdhash_id("standard owner", prefix="doc-")
    shared = compute_mdhash_id("shared chunk", prefix="chunk-")
    key = _new_id(doc, shared)
    assert len(key.encode()) <= 64
    assert key == _new_id(doc, shared)
    assert key != _new_id(doc, compute_mdhash_id("another chunk", prefix="chunk-"))
    assert key != _new_id(compute_mdhash_id("other owner", prefix="doc-"), shared)


@pytest.mark.asyncio
@pytest.mark.parametrize("postgres_shape", [False, True], ids=["native", "postgres"])
async def test_offline_repair_checks_relation_vector_endpoints(
    creation_rag, monkeypatch, postgres_shape
):
    rag = creation_rag
    shared, _ = await _seed_shared_legacy_chunks(rag)
    for label in ("A", "BC", "B", "CA"):
        await rag.acreate_entity(label, {"description": label})
    await rag.acreate_relation(
        "A", "BC", {"source_id": shared, "description": "affected"}
    )
    await rag.acreate_relation(
        "B", "CA", {"source_id": "private", "description": "unrelated"}
    )
    await rag._insert_done()
    affected, collision = make_relation_vdb_ids("A", "BC")
    assert collision == make_relation_vdb_ids("B", "CA")[0]
    vectors = rag.relationships_vdb
    before = await vectors.get_by_id(collision)
    assert (before["src_id"], before["tgt_id"]) == ("B", "CA")
    embedding = (await vectors.get_vectors_by_ids([collision]))[collision]
    if postgres_shape:
        read = vectors.get_by_ids_strict

        async def persisted(keys):
            rows = await read(keys)
            for row in rows:
                if row is not None:
                    row["chunk_ids"] = row["source_id"].split(GRAPH_FIELD_SEP)
                    row["source_id"] = row.pop("src_id")
                    row["target_id"] = row.pop("tgt_id")
            return rows

        monkeypatch.setattr(vectors, "get_by_ids_strict", persisted)
    await repair_shared_chunks(rag, apply=True)
    after = await vectors.get_by_id(collision)
    assert after == before
    assert (await vectors.get_vectors_by_ids([collision]))[collision] == pytest.approx(
        embedding
    )
    row = await vectors.get_by_id(affected)
    assert row["source_id"].split(GRAPH_FIELD_SEP) == [
        _new_id("A", shared),
        _new_id("B", shared),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["NoopVectorDBStorage", "NanoVectorDBStorage"])
async def test_offline_repair_cli_without_embedding_dim(
    tmp_path, monkeypatch, backend, capsys
):
    import lightrag
    from lightrag.llm.openai import openai_embed

    # The server sanitizes this name to "off_line"; the tool must open the same.
    monkeypatch.setenv("WORKSPACE", "off-line")
    monkeypatch.setenv("WORKING_DIR", str(tmp_path))
    monkeypatch.setenv("LIGHTRAG_VECTOR_STORAGE", backend)
    monkeypatch.setenv("EMBEDDING_BINDING", "openai")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    dim = openai_embed.embedding_dim

    async def embed(texts):
        return np.repeat(np.linspace(0.25, 1.0, dim)[None, :], len(texts), axis=0)

    def build(**kwargs):
        return LightRAG(tokenizer=Tokenizer("characters", _Characters()), **kwargs)

    monkeypatch.setattr(lightrag, "LightRAG", build)
    options = dict(
        working_dir=str(tmp_path),
        workspace="off_line",
        vector_storage=backend,
        embedding_func=None
        if backend == "NoopVectorDBStorage"
        else EmbeddingFunc(embedding_dim=dim, func=embed),
        llm_model_func=_no_llm,
    )
    seed = build(**options)
    await seed.initialize_storages()
    try:
        shared, _ = await _seed_shared_legacy_chunks(seed)
        await seed._insert_done()
        original = await seed.chunks_vdb.get_vectors_by_ids([shared])
        if backend == "NoopVectorDBStorage":

            async def interrupt(ids):
                raise OSError("interrupted retirement")

            with monkeypatch.context() as patch:
                patch.setattr(seed.text_chunks, "delete", interrupt)
                with pytest.raises(OSError, match="interrupted retirement"):
                    await repair_shared_chunks(seed, apply=True)
    finally:
        await seed.finalize_storages()

    # Use the actual CLI configuration and reopen the file-backed workspace.
    if backend == "NoopVectorDBStorage":
        await _run(False)
        assert (
            "Repair in progress (retire phase). Resume with --apply."
            in capsys.readouterr().out
        )
    await _run(True)
    rag = build(**options)
    await rag.initialize_storages()
    try:
        assert await read_ownership(rag) == VERIFIED
        assert await rag.text_chunks.get_by_id(shared) is None
        (b,) = (await rag.doc_status.get_by_id("B"))["chunks_list"]
        # A shared chunk without a forward row leaves its copies without one
        # (not an empty row, which would claim it extracted nothing).
        assert await rag.chunk_kg_refs.get_by_id(b) is None
        assert (await rag.adelete_by_doc_id("A")).status_code == 200
        assert (await rag.text_chunks.get_by_id(b))["full_doc_id"] == "B"
        assert (await rag.chunk_entity_relation_graph.get_node("Atlas"))[
            "source_id"
        ] == b
        if backend == "NanoVectorDBStorage":
            assert (await rag.chunks_vdb.get_vectors_by_ids([b]))[b] == pytest.approx(
                original[shared]
            )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault", "message"),
    [("buffered", "still buffered after flush"), ("lost", "did not persist")],
)
async def test_forward_index_copy_must_land_before_retirement(
    creation_rag, monkeypatch, fault, message
):
    """A forward-index copy the flush did not land stops the repair before the
    shared chunk is retired. The successful copy is pinned by
    ``test_repair_shared_legacy_chunk_and_delete_each_owner``."""
    rag = creation_rag
    shared, _ = await _seed_shared_legacy_chunks(rag)
    await rag.chunk_kg_refs.upsert(
        {shared: {"entity_names": ["Atlas"], "relation_pairs": []}}
    )
    await rag._insert_done()

    async def buffered():
        return True

    async def lost(data):
        return None

    if fault == "buffered":
        monkeypatch.setattr(rag.chunk_kg_refs, "has_retained_writes", buffered)
    else:
        monkeypatch.setattr(rag.chunk_kg_refs, "upsert", lost)
    with pytest.raises(RuntimeError, match=f"Forward-index copy .*{message}"):
        await repair_shared_chunks(rag, apply=True)
    assert await rag.text_chunks.get_by_id_strict(shared)
    assert await rag.chunk_kg_refs.get_by_id_strict(shared)
