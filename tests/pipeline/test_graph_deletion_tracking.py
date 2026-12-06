"""Manual graph deletion must remove persisted provenance before a new generation."""

import json
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG, utils_graph
from lightrag.legacy_chunks import VERIFIED, guard_legacy_purge, read_ownership
from lightrag.tools.repair_shared_chunks import _new_id, _run, repair_shared_chunks
from lightrag.base import DocStatus
from lightrag.constants import GRAPH_FIELD_SEP, KG_PURGE_PHASE_PREPARED
from lightrag.utils import (
    EmbeddingFunc,
    Tokenizer,
    compute_mdhash_id,
    make_relation_chunk_key,
    make_relation_vdb_ids,
)
from lightrag.utils_pipeline import make_kg_purge_operation_id

pytestmark = pytest.mark.offline


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


async def _no_llm(*args, **kwargs):
    raise AssertionError("This lifecycle fixture must not call an LLM")


async def _extract(chunks, *args, **kwargs):
    results = []
    for chunk_id, payload in chunks.items():
        entities = {
            name: [
                {
                    "entity_name": name,
                    "entity_type": "company",
                    "description": f"{name} company",
                    "source_id": chunk_id,
                    "file_path": payload["file_path"],
                    "timestamp": 1,
                }
            ]
            for name in ("Atlas", "Borealis")
        }
        relations = {
            ("Atlas", "Borealis"): [
                {
                    "src_id": "Atlas",
                    "tgt_id": "Borealis",
                    "weight": 1.0,
                    "description": "Atlas cooperates with Borealis",
                    "keywords": "cooperates",
                    "source_id": chunk_id,
                    "file_path": payload["file_path"],
                    "timestamp": 1,
                }
            ]
        }
        results.append((entities, relations))
    return results


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["sdk", "rest"])
@pytest.mark.parametrize("kind", ["entity", "relation", "relation-reversed"])
async def test_delete_removes_tracking_before_reinsert(
    tmp_path, monkeypatch, kind, entrypoint
):
    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"tracking_{uuid4().hex}",
        llm_model_func=_no_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    rag._process_extract_entities = _extract
    try:
        await rag.ainsert(
            "Atlas and Borealis: old harbor", ids=["old"], file_paths=["old.txt"]
        )
        old_chunk = (await rag.doc_status.get_by_id("old"))["chunks_list"][0]
        relation_key = make_relation_chunk_key("Atlas", "Borealis")
        assert (await rag.relation_chunks.get_by_id(relation_key))["chunk_ids"] == [
            old_chunk
        ]
        names = (
            ("Borealis", "Atlas")
            if kind.endswith("reversed")
            else ("Atlas", "Borealis")
        )
        if entrypoint == "rest":
            # Router imports parse argv; do not hand them pytest's options.
            monkeypatch.setattr(sys, "argv", [sys.argv[0]])
            from fastapi import FastAPI
            from httpx import ASGITransport, AsyncClient
            from lightrag.api.routers.graph_routes import create_graph_routes

            app = FastAPI()
            app.include_router(create_graph_routes(rag, api_key="fixture-key"))
            resource = "entity" if kind == "entity" else "relation"
            payload = (
                {"entity_name": "Atlas"}
                if kind == "entity"
                else {"source_entity": names[0], "target_entity": names[1]}
            )
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.request(
                    "DELETE",
                    f"/graph/{resource}/delete",
                    json=payload,
                    headers={"X-API-Key": "fixture-key"},
                )
            assert response.status_code == 200, response.text
            assert response.json()["status"] == "success"
        else:
            result = (
                await rag.adelete_by_entity("Atlas")
                if kind == "entity"
                else await rag.adelete_by_relation(*names)
            )
            assert result.status == "success"
        assert await rag.relation_chunks.get_by_id(relation_key) is None
        assert relation_key not in json.loads(
            Path(rag.relation_chunks._file_name).read_text()
        )
        if kind == "entity":
            assert await rag.entity_chunks.get_by_id("Atlas") is None
            assert "Atlas" not in json.loads(
                Path(rag.entity_chunks._file_name).read_text()
            )
        # Unrelated entity provenance must survive both deletion paths.
        assert (await rag.entity_chunks.get_by_id("Borealis"))["chunk_ids"] == [
            old_chunk
        ]

        await rag.ainsert(
            "Atlas and Borealis: new mountain", ids=["new"], file_paths=["new.txt"]
        )
        new_chunk = (await rag.doc_status.get_by_id("new"))["chunks_list"][0]
        edge = await rag.chunk_entity_relation_graph.get_edge("Atlas", "Borealis")
        assert edge["source_id"].split(GRAPH_FIELD_SEP) == [new_chunk]
        assert (await rag.relation_chunks.get_by_id(relation_key))["chunk_ids"] == [
            new_chunk
        ]
        if kind == "entity":
            node = await rag.chunk_entity_relation_graph.get_node("Atlas")
            assert node["source_id"].split(GRAPH_FIELD_SEP) == [new_chunk]
            assert (await rag.entity_chunks.get_by_id("Atlas"))["chunk_ids"] == [
                new_chunk
            ]
    finally:
        await rag.finalize_storages()


@pytest.fixture
async def creation_rag(tmp_path):
    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"creation_{uuid4().hex}",
        llm_model_func=_no_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    rag._process_extract_entities = _extract
    try:
        yield rag
    finally:
        await rag.finalize_storages()


async def _seed_shared_legacy_chunks(rag, *, custom_owner=False):
    """Model the upgraded manifests A=[X,Y], B=[X] and their physical rows."""
    shared = compute_mdhash_id("shared paragraph", prefix="chunk-")
    private = compute_mdhash_id("private paragraph", prefix="chunk-")
    cache_id = "default:extract:legacy"
    shared_row = {
        "content": "shared paragraph",
        "full_doc_id": "A",
        "llm_cache_list": [cache_id],
    }
    await rag.llm_response_cache.upsert(
        {
            cache_id: {
                "cache_type": "extract",
                "return": "entity<|#|>Atlas<|#|>company<|#|>Curated Atlas\n<|COMPLETE|>",
            }
        }
    )
    if custom_owner:
        # A direct KG import before the fix overwrote X at the same physical key.
        shared_row.update(full_doc_id="C", source_id="curated-source")
    chunks = {
        shared: shared_row,
        private: {"content": "private paragraph", "full_doc_id": "A"},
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
    for doc_id, manifest in (("A", [shared, private]), ("B", [shared])):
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
    shared, private = await _seed_shared_legacy_chunks(rag)
    cache_id = "default:extract:legacy"
    await rag._insert_done()
    original = await rag.chunks_vdb.get_vectors_by_ids([shared])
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
    a, y = (await rag.doc_status.get_by_id("A"))["chunks_list"]
    assert y == private and len({a, b, shared}) == 3
    assert set((await rag.entity_chunks.get_by_id("Atlas"))["chunk_ids"]) == {a, b}
    assert await rag.text_chunks.get_by_id(shared) is None
    assert await rag.chunks_vdb.get_by_id(shared) is None
    result = await rag.adelete_by_doc_id("A")
    assert result.status_code == 200, result.message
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
async def test_clean_legacy_workspace_certified_once(creation_rag, monkeypatch):
    rag = creation_rag
    shared, _ = await _seed_shared_legacy_chunks(rag)
    await rag.doc_status.update_doc_status_fields("A", {"chunks_list": []})
    calls = []
    original = rag.doc_status.get_docs_by_statuses

    async def counted(*args, **kwargs):
        calls.append(kwargs)
        return await original(*args, **kwargs)

    monkeypatch.setattr(rag.doc_status, "get_docs_by_statuses", counted)

    await guard_legacy_purge(rag, "B", ["B-chunk-001"])
    assert calls == [] and await read_ownership(rag) is None
    await guard_legacy_purge(rag, "B", [shared])
    assert await read_ownership(rag) == VERIFIED
    result = await rag.adelete_by_doc_id("B")
    assert result.status_code == 200, result.message
    assert calls == [{"strict": True}]


@pytest.mark.asyncio
async def test_offline_repair_refuses_started_purge(creation_rag):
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
    for apply in (False, True):
        with pytest.raises(ValueError, match="consistent pre-purge backup"):
            await repair_shared_chunks(rag, apply=apply)
    assert await read_ownership(rag) is None
    assert await rag.doc_status.get_by_id_strict("B") == before
    assert await rag.text_chunks.get_by_id_strict(_new_id("A", shared)) is None
    assert await graph.get_node("Atlas") is None


@pytest.mark.asyncio
async def test_offline_repair_preserves_custom_owner(creation_rag):
    rag = creation_rag
    shared, _ = await _seed_shared_legacy_chunks(rag, custom_owner=True)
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
async def test_offline_repair_cli_without_embedding_dim(tmp_path, monkeypatch, backend):
    import lightrag

    from lightrag.llm.openai import openai_embed

    monkeypatch.setenv("WORKSPACE", "offline")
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
        workspace="offline",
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
    finally:
        await seed.finalize_storages()

    # Use the actual CLI configuration and reopen the file-backed workspace.
    await _run(True)
    rag = build(**options)
    await rag.initialize_storages()
    try:
        assert await read_ownership(rag) == VERIFIED
        assert await rag.text_chunks.get_by_id(shared) is None
        (b,) = (await rag.doc_status.get_by_id("B"))["chunks_list"]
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


_MIXED_SOURCE_ID = GRAPH_FIELD_SEP.join(
    ["manual_creation", "chunk-new", "UNKNOWN", "", "chunk-new", "chunk-2"]
)


def _orphan_evidence_cases():
    """Both branches (no real source, real sources) on every kind and entry
    point; the other source-less spellings only on one of them, since every
    path filters them through the same real-source-ID normalization."""
    cases = []
    for kind in ("entity", "relation"):
        for entrypoint in ("sdk", "helper"):
            cases.append(
                pytest.param(kind, entrypoint, None, [], id=f"none-{kind}-{entrypoint}")
            )
            cases.append(
                pytest.param(
                    kind,
                    entrypoint,
                    _MIXED_SOURCE_ID,
                    ["chunk-new", "chunk-2"],
                    id=f"mixed-{kind}-{entrypoint}",
                )
            )
    for spelling in ("", "manual_creation", "UNKNOWN"):
        cases.append(
            pytest.param(
                "entity", "sdk", spelling, [], id=f"{spelling or 'empty'}-entity-sdk"
            )
        )
    return cases


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "entrypoint", "source_id", "expected"), _orphan_evidence_cases()
)
async def test_explicit_creation_replaces_orphan_evidence(
    creation_rag, monkeypatch, kind, source_id, expected, entrypoint
):
    rag = creation_rag
    await rag.ainsert("Atlas and Borealis: old harbor", ids=["old"])
    tracking = rag.entity_chunks if kind == "entity" else rag.relation_chunks
    key = "Atlas" if kind == "entity" else make_relation_chunk_key("Atlas", "Borealis")
    old_row = await tracking.get_by_id(key)
    assert old_row["chunk_ids"]

    # Real JSON storage: a failed cleanup leaves durable orphan evidence after
    # graph deletion. Explicit creation must replace it, even without sources.
    async def fail_cleanup(ids):
        raise OSError("injected tracking cleanup failure")

    with monkeypatch.context() as patch:
        patch.setattr(tracking, "delete", fail_cleanup)
        result = (
            await rag.adelete_by_entity("Atlas")
            if kind == "entity"
            else await rag.adelete_by_relation("Atlas", "Borealis")
        )
    assert result.status == "fail"
    assert (
        json.loads(Path(tracking._file_name).read_text())[key]["chunk_ids"]
        == old_row["chunk_ids"]
    )

    data = {"description": "Manually recreated"}
    if source_id is not None:
        data["source_id"] = source_id
    if kind == "entity":
        if entrypoint == "sdk":
            await rag.acreate_entity("Atlas", data)
        else:
            await utils_graph.acreate_entity(
                rag.chunk_entity_relation_graph,
                rag.entities_vdb,
                rag.relationships_vdb,
                "Atlas",
                data,
                entity_chunks_storage=rag.entity_chunks,
            )
    else:
        data["weight"] = max(1, len(expected))
        if entrypoint == "sdk":
            await rag.acreate_relation("Atlas", "Borealis", data)
        else:
            await utils_graph.acreate_relation(
                rag.chunk_entity_relation_graph,
                rag.entities_vdb,
                rag.relationships_vdb,
                "Atlas",
                "Borealis",
                data,
                relation_chunks_storage=rag.relation_chunks,
            )

    row = await tracking.get_by_id(key)
    assert row["chunk_ids"] == expected
    assert row["count"] == len(expected)
    persisted = json.loads(Path(tracking._file_name).read_text())[key]
    assert persisted["chunk_ids"] == expected
    assert persisted["count"] == len(expected)


@pytest.mark.asyncio
async def test_manual_entity_then_document_is_deleted_without_rebuild(
    creation_rag, monkeypatch
):
    rag = creation_rag
    await rag.acreate_entity("Atlas", {"description": "Atlas company"})
    row = await rag.entity_chunks.get_by_id("Atlas")
    assert row["chunk_ids"] == []
    assert row["count"] == 0

    await rag.ainsert("Atlas and Borealis: new mountain", ids=["new"])
    chunk = (await rag.doc_status.get_by_id("new"))["chunks_list"][0]
    assert (await rag.entity_chunks.get_by_id("Atlas"))["chunk_ids"] == [chunk]
    assert "Atlas" in (await rag.full_entities.get_by_id("new"))["entity_names"]

    async def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("The document owns all evidence; delete outright")

    monkeypatch.setattr(
        "lightrag.lightrag.rebuild_knowledge_from_chunks", unexpected_rebuild
    )
    result = await rag.adelete_by_doc_id("new")
    assert result.status == "success", result.message
    assert not await rag.chunk_entity_relation_graph.has_node("Atlas")
    assert await rag.entity_chunks.get_by_id("Atlas") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["entity", "relation"])
@pytest.mark.parametrize("fail_migration", [False, True])
async def test_sdk_creation_migrates_legacy_tracking_first(
    creation_rag, monkeypatch, kind, fail_migration
):
    rag = creation_rag
    graph = rag.chunk_entity_relation_graph
    # Model an upgraded working directory: graph provenance exists on disk,
    # but neither tracking namespace has been seeded yet. The entity VECTORS
    # are seeded alongside the nodes because every real writer produces both --
    # a graph entity with no vector and no document behind it is the shape the
    # startup gate reads as "this workspace lost its vectors", so a fixture
    # that omitted them would be modelling a state the product never reaches.
    for name in ("LegacyA", "LegacyB"):
        await graph.upsert_node(
            name,
            {"entity_id": name, "description": name, "source_id": "legacy-chunk"},
        )
        await rag.entities_vdb.upsert(
            {
                compute_mdhash_id(name, prefix="ent-"): {
                    "entity_name": name,
                    "source_id": "legacy-chunk",
                    "content": name,
                }
            }
        )
    await graph.upsert_edge(
        "LegacyA",
        "LegacyB",
        {"description": "legacy", "source_id": "legacy-chunk", "weight": 1.0},
    )
    # ...and the relation vector alongside the edge, for the same reason: every
    # real edge writer (merge_nodes_and_edges, acreate_relation,
    # ainsert_custom_kg) writes both, so an edge with no relation vector is the
    # shape the startup gate reads as a lost vector store.
    await rag.relationships_vdb.upsert(
        {
            compute_mdhash_id("LegacyA" + "LegacyB", prefix="rel-"): {
                "src_id": "LegacyA",
                "tgt_id": "LegacyB",
                "source_id": "legacy-chunk",
                "content": "legacy",
            }
        }
    )
    await graph.index_done_callback()
    await rag.entities_vdb.index_done_callback()
    await rag.relationships_vdb.index_done_callback()
    assert await rag.entity_chunks.is_empty()
    assert await rag.relation_chunks.is_empty()

    async def create():
        if kind == "entity":
            await rag.acreate_entity("Manual", {"description": "manual"})
        else:
            await rag.acreate_relation(
                "LegacyA", "ManualTarget", {"description": "manual"}
            )

    if kind == "relation":
        await graph.upsert_node(
            "ManualTarget",
            {"entity_id": "ManualTarget", "description": "target", "source_id": ""},
        )
        await rag.entities_vdb.upsert(
            {
                compute_mdhash_id("ManualTarget", prefix="ent-"): {
                    "entity_name": "ManualTarget",
                    "source_id": "",
                    "content": "ManualTarget",
                }
            }
        )
        await graph.index_done_callback()

    if fail_migration:

        async def fail_read():
            raise OSError("legacy graph read unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(graph, "get_all_nodes", fail_read)
            with pytest.raises(OSError, match="legacy graph read unavailable"):
                await create()
        assert not await graph.has_node("Manual")
        assert not await graph.has_edge("LegacyA", "ManualTarget")
        assert await rag.entity_chunks.is_empty()
        assert await rag.relation_chunks.is_empty()

    await create()
    # Reopening the stores and invoking the same migration as server startup
    # must preserve both historical provenance and the new authoritative empty row.
    await rag.finalize_storages()
    reopened = LightRAG(
        working_dir=rag.working_dir,
        workspace=rag.workspace,
        llm_model_func=_no_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
    )
    await reopened.initialize_storages()
    try:
        await reopened.check_and_migrate_data()
        for name in ("LegacyA", "LegacyB"):
            assert (await reopened.entity_chunks.get_by_id(name))["chunk_ids"] == [
                "legacy-chunk"
            ]
        key = make_relation_chunk_key("LegacyA", "LegacyB")
        assert (await reopened.relation_chunks.get_by_id(key))["chunk_ids"] == [
            "legacy-chunk"
        ]
        tracking = (
            reopened.entity_chunks if kind == "entity" else reopened.relation_chunks
        )
        new_key = (
            "Manual"
            if kind == "entity"
            else make_relation_chunk_key("LegacyA", "ManualTarget")
        )
        row = await tracking.get_by_id(new_key)
        assert row["chunk_ids"] == []
        assert row["count"] == 0
        persisted = json.loads(Path(tracking._file_name).read_text())
        assert persisted[new_key]["chunk_ids"] == []
    finally:
        await reopened.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["entity", "relation"])
async def test_invalid_sdk_creation_does_not_start_migration(
    creation_rag, monkeypatch, kind
):
    rag = creation_rag
    for name in ("LegacyA", "LegacyB"):
        await rag.chunk_entity_relation_graph.upsert_node(
            name, {"entity_id": name, "description": name, "source_id": "legacy-chunk"}
        )

    async def unexpected_migration():
        raise AssertionError("Invalid input must be rejected before migration writes")

    monkeypatch.setattr(
        rag, "_migrate_chunk_tracking_before_creation", unexpected_migration
    )
    with pytest.raises(ValueError):
        if kind == "entity":
            await rag.acreate_entity(
                "Manual", {"description": "manual", "source_id": []}
            )
        else:
            await rag.acreate_relation(
                "LegacyA", "LegacyB", {"description": "manual", "weight": -1}
            )
    assert await rag.entity_chunks.is_empty()
    assert await rag.relation_chunks.is_empty()


@pytest.mark.asyncio
async def test_creation_skips_migration_lock_after_success(creation_rag, monkeypatch):
    rag = creation_rag
    await rag.acreate_entity("First", {"description": "first"})
    # No relations were created: is_empty() cannot prove this namespace has
    # already been checked, even though another full graph scan is unnecessary.
    assert await rag.relation_chunks.is_empty()

    def unexpected_lock():
        raise AssertionError("A successful migration check must bypass the lock")

    monkeypatch.setattr(
        "lightrag.storage_migrations.get_data_init_lock", unexpected_lock
    )
    await rag.acreate_entity("Second", {"description": "second"})
    await rag.acreate_relation("First", "Second", {"description": "manual"})
    assert await rag.chunk_entity_relation_graph.has_edge("First", "Second")


@pytest.mark.asyncio
async def test_concurrent_creation_migration_checks_run_once(creation_rag, monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager
    from lightrag import storage_migrations

    rag = creation_rag
    original_lock = storage_migrations.get_data_init_lock
    first_migrating = asyncio.Event()
    second_waiting = asyncio.Event()
    finish_migration = asyncio.Event()
    acquisitions = 0
    migrations = 0

    @asynccontextmanager
    async def observed_lock():
        nonlocal acquisitions
        acquisitions += 1
        if acquisitions == 2:
            second_waiting.set()
        async with original_lock():
            yield

    async def blocked_migration():
        nonlocal migrations
        migrations += 1
        first_migrating.set()
        await finish_migration.wait()

    monkeypatch.setattr(storage_migrations, "get_data_init_lock", observed_lock)
    monkeypatch.setattr(rag, "_migrate_chunk_tracking_storage", blocked_migration)
    first = asyncio.create_task(rag._migrate_chunk_tracking_before_creation())
    second = None
    try:
        await asyncio.wait_for(first_migrating.wait(), timeout=5)
        second = asyncio.create_task(rag._migrate_chunk_tracking_before_creation())
        await asyncio.wait_for(second_waiting.wait(), timeout=5)
        finish_migration.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
        assert migrations == 1
    finally:
        for task in (first, second):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *(task for task in (first, second) if task is not None),
            return_exceptions=True,
        )
