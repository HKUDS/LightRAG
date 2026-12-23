"""End-to-end fail-closed deletion over real JSON/NetworkX storages (issue #3400).

Reproduces the differential scenario from the issue report: ingest a document,
delete its two recovery anchor rows (simulating pre-#3416 data or an
``ainsert_custom_kg`` document, both of which are documented to have none), then
try to delete or reprocess it.

Before this change, that deleted the chunks and reported success while the
entities and relations stayed in the graph — permanently unattributable, because
the reverse lookup runs graph ``source_id`` -> ``text_chunks`` -> ``full_doc_id``
and the chunks were just removed. ``audit_kg_integrity`` could then only report
them as unrecoverable orphans.

The suite asserts the operator-visible loop is now closed:

    refuse (409, nothing deleted) -> audit_kg_integrity(apply=True) -> retry works
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import numpy as np
import pytest

import lightrag.lightrag as lightrag_module
import lightrag.pipeline as pipeline_module
from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.config_store import (
    CORPUS_VERSION_WRITE_OWNED_BY_BATCH,
    read_corpus_version,
)
from lightrag.kg import shared_storage
from lightrag.constants import (
    GRAPH_FIELD_SEP,
    KG_PURGE_METADATA_KEY,
    KG_PURGE_PHASE_COMPLETED,
    KG_WRITE_STATE_GRAPH_MUTATION_STARTED,
    KG_WRITE_STATE_METADATA_KEY,
    KG_WRITE_STATE_PRE_GRAPH,
)
from lightrag.tools.kg_integrity_repair import _union_ids, audit_kg_integrity
from lightrag.utils import (
    EmbeddingFunc,
    Tokenizer,
    compute_mdhash_id,
    make_relation_chunk_key,
)

from .conftest import request_failed_retry

pytestmark = pytest.mark.offline


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _dummy_embedding(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


async def _dummy_llm(*args, **kwargs) -> str:
    return "ok"


def _deterministic_chunking(
    tokenizer,
    content: str,
    split_by_character,
    split_by_character_only: bool,
    chunk_overlap_token_size: int,
    chunk_token_size: int,
) -> list[dict]:
    return [{"tokens": 1, "content": f"{content}::chunk1", "chunk_order_index": 0}]


def _wire_fake_extraction(rag: LightRAG, *, entity_only: bool = False) -> None:
    """Extract ALICE alone or an ALICE--ACME relation for each chunk."""

    async def fake_extract(chunks, *args, **kwargs):
        results = []
        for chunk_id in chunks:
            nodes = {
                name: [
                    {
                        "entity_name": name,
                        "entity_type": "person",
                        "description": f"{name} description",
                        "source_id": chunk_id,
                        "file_path": "d.txt",
                        "timestamp": 1,
                    }
                ]
                for name in ("ALICE", "ACME")
            }
            edges = {
                ("ACME", "ALICE"): [
                    {
                        "src_id": "ACME",
                        "tgt_id": "ALICE",
                        "description": "works at",
                        "keywords": "employment",
                        "weight": 1.0,
                        "source_id": chunk_id,
                        "file_path": "d.txt",
                        "timestamp": 1,
                    }
                ]
            }
            results.append(
                ({"ALICE": nodes["ALICE"]}, {}) if entity_only else (nodes, edges)
            )
        return results

    rag._process_extract_entities = fake_extract


async def _build_rag(tmp_path, workspace: str) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=workspace,
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        chunking_func=_deterministic_chunking,
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    _wire_fake_extraction(rag)
    return rag


async def _corpus_version(rag: LightRAG) -> str:
    """The token the query-answer cache keys on, read as a query reads it."""
    return await read_corpus_version(rag.configuration_storage, rag.workspace)


async def _ingest(
    rag: LightRAG,
    file_path: str = "d.txt",
    content: str = "alice works at acme",
) -> str:
    doc_id = compute_mdhash_id(file_path, prefix="doc-")
    await rag.apipeline_enqueue_documents(content, ids=[doc_id], file_paths=[file_path])
    await rag.apipeline_process_enqueue_documents()
    row = await rag.doc_status.get_by_id(doc_id)
    status = row.get("status")
    status_text = status.value if isinstance(status, DocStatus) else str(status)
    assert status_text == DocStatus.PROCESSED.value, row
    return doc_id


async def _ingest_skip_kg(rag: LightRAG, file_path: str = "nokg.txt") -> str:
    """Ingest with ``process_options='!'`` — extraction and merge are skipped.

    This is a supported mode, and it is the case that produces a document with
    legitimately NO anchor rows: merge never runs, so Phase 0 never writes them.
    """
    doc_id = compute_mdhash_id(file_path, prefix="doc-")
    await rag.apipeline_enqueue_documents(
        "text with no kg", ids=[doc_id], file_paths=[file_path], process_options="!"
    )
    await rag.apipeline_process_enqueue_documents()
    row = await rag.doc_status.get_by_id(doc_id)
    status = row.get("status")
    status_text = status.value if isinstance(status, DocStatus) else str(status)
    assert status_text == DocStatus.PROCESSED.value, row
    assert row["metadata"]["skip_kg"] is True
    assert await rag.full_entities.get_by_id(doc_id) is None
    assert await rag.full_relations.get_by_id(doc_id) is None
    return doc_id


async def _strip_write_state(rag: LightRAG, doc_id: str) -> None:
    """Simulate a document written before the ``kg_write_state`` marker existed."""
    row = await rag.doc_status.get_by_id(doc_id)
    metadata = dict(row.get("metadata") or {})
    metadata.pop(KG_WRITE_STATE_METADATA_KEY, None)
    await rag.doc_status.update_doc_status_fields(doc_id, {"metadata": metadata})
    await rag.doc_status.index_done_callback()


async def _drop_anchors(rag: LightRAG, doc_id: str) -> None:
    """Simulate the pre-#3416 / ainsert_custom_kg state: no recovery anchors."""
    await rag.full_entities.delete([doc_id])
    await rag.full_relations.delete([doc_id])
    await rag.full_entities.index_done_callback()
    await rag.full_relations.index_done_callback()
    assert await rag.full_entities.get_by_id(doc_id) is None
    assert await rag.full_relations.get_by_id(doc_id) is None


async def _kg_snapshot(rag: LightRAG, chunk_ids: list[str]) -> dict:
    return {
        "alice": await rag.chunk_entity_relation_graph.get_node("ALICE"),
        "acme": await rag.chunk_entity_relation_graph.get_node("ACME"),
        "edge": await rag.chunk_entity_relation_graph.get_edge("ACME", "ALICE"),
        "chunks": await rag.text_chunks.get_by_ids(chunk_ids),
        "entity_tracking": await rag.entity_chunks.get_by_id("ALICE"),
    }


async def _chunk_ids(rag: LightRAG, doc_id: str) -> list[str]:
    row = await rag.doc_status.get_by_id(doc_id)
    return list(row.get("chunks_list") or [])


@pytest.mark.asyncio
async def test_delete_refuses_and_preserves_everything_when_anchors_lost(tmp_path):
    """The core scenario: refuse with 409 and leave the document untouched."""
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        # A run that found nothing to process changed nothing: no version.
        await rag.apipeline_process_enqueue_documents()
        assert await _corpus_version(rag) == ""
        doc_id = await _ingest(rag)
        # The insert run moved the corpus version, so answers cached before
        # it are no longer looked up.
        version_after_ingest = await _corpus_version(rag)
        assert version_after_ingest != ""
        chunk_ids = await _chunk_ids(rag, doc_id)
        assert chunk_ids
        await _drop_anchors(rag, doc_id)
        before = await _kg_snapshot(rag, chunk_ids)
        assert before["alice"] is not None and before["edge"] is not None

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "fail"
        assert result.status_code == 409
        assert "recovery anchor row(s) missing" in result.message
        assert "audit_kg_integrity" in result.message

        # Nothing at all was deleted, so cached answers stay valid.
        assert await _corpus_version(rag) == version_after_ingest
        assert await _kg_snapshot(rag, chunk_ids) == before
        assert await rag.full_docs.get_by_id(doc_id) is not None
        row = await rag.doc_status.get_by_id(doc_id)
        assert row is not None
        assert row["metadata"]["deletion_failure_stage"] == "validate_recovery_anchors"
        # Refused on a precondition, so no purge was ever journaled.
        assert KG_PURGE_METADATA_KEY not in row["metadata"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entity_only", [False, True], ids=["missing-both", "v1.5.4-entity-only"]
)
async def test_audit_repair_unblocks_the_refused_delete(tmp_path, entity_only):
    """The documented remedy must actually close the loop.

    This is the whole point of failing closed rather than proceeding: while the
    chunks survive, ``audit_kg_integrity`` can still rebuild the anchors from
    their provenance. Deleting first destroys that option forever.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        if entity_only:
            _wire_fake_extraction(rag, entity_only=True)
        doc_id = await _ingest(rag)
        if entity_only:
            # v1.5.4 wrote only the populated entity anchor.
            await rag.full_relations.delete([doc_id])
            await _strip_write_state(rag, doc_id)
            await rag.check_and_migrate_data()
            preview = await audit_kg_integrity(rag)
            assert preview["missing_relation_anchors"] == {doc_id: []}
            assert await rag.full_relations.get_by_id(doc_id) is None
        else:
            await _drop_anchors(rag, doc_id)

        assert (await rag.adelete_by_doc_id(doc_id)).status_code == 409

        # The report is the DIAGNOSIS (what was missing); repaired_docs is what
        # apply=True actually rebuilt from the surviving chunk provenance.
        report = await audit_kg_integrity(rag, apply=True)
        if entity_only:
            assert report["missing_entity_anchors"] == {}
            assert (await rag.full_entities.get_by_id(doc_id))["entity_names"] == [
                "ALICE"
            ]
            assert (await rag.full_relations.get_by_id(doc_id))["relation_pairs"] == []
            assert (await audit_kg_integrity(rag, apply=True))["repaired_docs"] == []
        else:
            assert doc_id in report["missing_entity_anchors"]
        assert doc_id in report["repaired_docs"]
        assert await rag.full_entities.get_by_id(doc_id) is not None
        assert await rag.full_relations.get_by_id(doc_id) is not None

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
        assert await rag.full_docs.get_by_id(doc_id) is None
        # And the KG is clean: no orphans left behind by the deletion.
        final_report = await audit_kg_integrity(rag)
        assert final_report["orphan_entities"] == []
        assert final_report["orphan_relations"] == []
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is None
        assert await rag.chunk_entity_relation_graph.get_edge("ACME", "ALICE") is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_delete_without_anchors_used_to_orphan_the_graph(tmp_path):
    """Differential guard for the exact regression in the issue report.

    Pins the two facts that together made the old behaviour unrecoverable: the
    graph objects survive a purge that skipped them, and their chunks do not.
    If a future change reintroduces the permissive path, this fails.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunk_ids = await _chunk_ids(rag, doc_id)
        await _drop_anchors(rag, doc_id)

        result = await rag.adelete_by_doc_id(doc_id)
        assert result.status == "fail"

        # The chunks are what make the survivors attributable — they must still
        # be here, and the audit must still see the graph as anchored-repairable
        # rather than orphaned.
        assert all(
            chunk is not None for chunk in await rag.text_chunks.get_by_ids(chunk_ids)
        )
        report = await audit_kg_integrity(rag)
        assert report["orphan_entities"] == []
        assert report["orphan_relations"] == []
        assert set(report["missing_entity_anchors"]) == {doc_id}
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_chunkless_document_with_populated_anchors_is_refused(tmp_path):
    """The second route to the same orphan state.

    A document with an empty ``chunks_list`` used to skip the graph entirely and
    report success, and removing its ``doc_status`` row is what destroyed the
    provenance of everything its anchors named.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunk_ids = await _chunk_ids(rag, doc_id)
        # Anchors intact, but the document no longer claims any chunks.
        await rag.doc_status.update_doc_status_fields(
            doc_id, {"chunks_list": [], "chunks_count": 0}
        )
        await rag.doc_status.index_done_callback()

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "fail"
        assert result.status_code == 409
        assert "no chunks to attribute them to" in result.message
        assert await rag.doc_status.get_by_id(doc_id) is not None
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is not None
        assert all(
            chunk is not None for chunk in await rag.text_chunks.get_by_ids(chunk_ids)
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_chunkless_stub_with_empty_anchors_still_deletes(tmp_path):
    """Fail-closed must not block genuinely empty rows.

    A PROCESSED document that extracted nothing has both anchor rows present and
    empty — a valid proof — so it deletes, and its anchor rows go with it rather
    than being left keyed to a document that no longer exists.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunk_ids = await _chunk_ids(rag, doc_id)
        # First delete the KG contributions the normal way, leaving an empty
        # but PRESENT pair of anchors and no chunks.
        await rag.text_chunks.delete(chunk_ids)
        await rag.chunks_vdb.delete(chunk_ids)
        await rag.full_entities.upsert({doc_id: {"entity_names": [], "count": 0}})
        await rag.full_relations.upsert({doc_id: {"relation_pairs": [], "count": 0}})
        await rag.doc_status.update_doc_status_fields(
            doc_id, {"chunks_list": [], "chunks_count": 0}
        )
        for store in (
            rag.text_chunks,
            rag.chunks_vdb,
            rag.full_entities,
            rag.full_relations,
            rag.doc_status,
        ):
            await store.index_done_callback()

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
        assert await rag.full_entities.get_by_id(doc_id) is None
        assert await rag.full_relations.get_by_id(doc_id) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_delete_repairs_graph_before_removing_chunks(tmp_path):
    """Safe destructive ordering, asserted through the public delete API.

    The inline implementation this replaced deleted the chunks first, so a
    failure in between left graph objects pointing at chunks that were gone.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunk_ids = await _chunk_ids(rag, doc_id)
        order: list[str] = []

        original_remove_nodes = rag.chunk_entity_relation_graph.remove_nodes
        original_chunk_delete = rag.text_chunks.delete

        async def spy_remove_nodes(names):
            order.append("graph.remove_nodes")
            return await original_remove_nodes(names)

        async def spy_chunk_delete(ids):
            order.append("text_chunks.delete")
            return await original_chunk_delete(ids)

        original_insert_done = rag._insert_done
        original_config_upsert = rag.configuration_storage.upsert

        async def spy_insert_done(*args, **kwargs):
            result = await original_insert_done(*args, **kwargs)
            order.append("flush")
            return result

        async def spy_config_upsert(data):
            order.append("corpus_version")
            return await original_config_upsert(data)

        rag.chunk_entity_relation_graph.remove_nodes = spy_remove_nodes
        rag.text_chunks.delete = spy_chunk_delete
        rag._insert_done = spy_insert_done
        rag.configuration_storage.upsert = spy_config_upsert
        version_before_delete = await _corpus_version(rag)

        assert (await rag.adelete_by_doc_id(doc_id)).status == "success"

        assert await _corpus_version(rag) not in ("", version_before_delete)
        assert order.index("graph.remove_nodes") < order.index("text_chunks.delete")
        # The version moves AFTER the deletion's last flush: a query reading
        # the new token earlier would cache an answer built from the snapshot
        # the flush is about to replace, under the token later queries use.
        assert order[-2:] == ["flush", "corpus_version"]
        assert all(
            chunk is None for chunk in await rag.text_chunks.get_by_ids(chunk_ids)
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize("issued_by_the_batch", [True, False])
async def test_a_deletion_inside_a_batch_leaves_the_version_write_to_the_batch(
    tmp_path, issued_by_the_batch
):
    """``background_delete_documents`` moves the corpus version once per batch,
    so a deletion it issued must not write one per document. A direct call
    that merely joined the active batch is not counted by it (the batch may
    delete nothing at all), so that one moves the version itself."""
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        version_before_delete = await _corpus_version(rag)
        status = await shared_storage.get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        status.update(
            {"busy": True, "busy_owner": "batch", "job_name": "Deleting 1 Documents"}
        )
        owned = CORPUS_VERSION_WRITE_OWNED_BY_BATCH.set(issued_by_the_batch)
        try:
            result = await rag.adelete_by_doc_id(doc_id)
        finally:
            CORPUS_VERSION_WRITE_OWNED_BY_BATCH.reset(owned)
            status.update({"busy": False, "busy_owner": None})

        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
        moved = await _corpus_version(rag) != version_before_delete
        assert moved is not issued_by_the_batch
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_finalization_failure_retries_without_tripping_fail_closed(tmp_path):
    """The deadlock the journal exists to prevent, end to end.

    Purge deletes the anchors LAST, so a failure in the caller's post-purge
    finalization leaves a document with no anchors and no chunks. Without the
    ``completed`` journal the retry would then see "anchors missing" and refuse
    forever — the document would be permanently undeletable.

    The LLM-cache step is the right failure point to exercise: it runs after the
    purge but while ``doc_status`` is still intact, so the retry genuinely
    re-enters the purge rather than short-circuiting on a missing record.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        # Deterministic fake extraction never populates the LLM cache, so seed a
        # chunk-referenced entry to give the cache step something to fail on.
        chunk_ids = await _chunk_ids(rag, doc_id)
        cache_id = "llm-cache-dfc"
        await rag.llm_response_cache.upsert({cache_id: {"return": "cached"}})
        chunk_row = await rag.text_chunks.get_by_id(chunk_ids[0])
        await rag.text_chunks.upsert(
            {chunk_ids[0]: {**chunk_row, "llm_cache_list": [cache_id]}}
        )
        await rag.llm_response_cache.index_done_callback()
        await rag.text_chunks.index_done_callback()

        original_delete = rag.llm_response_cache.delete
        calls = {"n": 0}

        async def fail_first(ids):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("llm cache delete boom")
            return await original_delete(ids)

        rag.llm_response_cache.delete = fail_first
        version_before_delete = await _corpus_version(rag)

        first = await rag.adelete_by_doc_id(doc_id, delete_llm_cache=True)
        assert first.status == "fail"
        assert "llm cache delete boom" in first.message
        # The deletion failed AFTER it removed the chunks and rewrote the
        # graph, so answers cached before it must not be served either.
        assert await _corpus_version(rag) not in ("", version_before_delete)
        # The purge itself completed: anchors gone, chunks gone, and the journal
        # records that this is why — not that they were never there.
        assert await rag.full_entities.get_by_id(doc_id) is None
        assert await rag.full_relations.get_by_id(doc_id) is None
        row = await rag.doc_status.get_by_id(doc_id)
        assert row is not None
        assert (
            row["metadata"][KG_PURGE_METADATA_KEY]["phase"] == KG_PURGE_PHASE_COMPLETED
        )

        second = await rag.adelete_by_doc_id(doc_id, delete_llm_cache=True)

        assert second.status == "success", second.message
        assert second.status_code != 409
        assert await rag.doc_status.get_by_id(doc_id) is None
        assert await rag.full_docs.get_by_id(doc_id) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_reprocess_refuses_when_anchors_lost(tmp_path):
    """The resume purge is the third caller, and fails closed the same way.

    Re-processing a document whose content is already extracted purges the
    previous run's chunks and KG contributions first. With the anchors gone that
    purge cannot account for the graph, so the document must fail rather than
    silently shed its old contributions.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunk_ids = await _chunk_ids(rag, doc_id)
        await _drop_anchors(rag, doc_id)

        # Send it back through the pipeline as a resume.
        await rag.doc_status.update_doc_status_fields(
            doc_id, {"status": DocStatus.PENDING}
        )
        await rag.doc_status.index_done_callback()
        await rag.apipeline_process_enqueue_documents()

        row = await rag.doc_status.get_by_id(doc_id)
        status = row.get("status")
        status_text = status.value if isinstance(status, DocStatus) else str(status)
        assert status_text == DocStatus.FAILED.value
        assert "recovery anchor" in (row.get("error_msg") or "")
        # The previous run's data is intact and still repairable.
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is not None
        assert all(
            chunk is not None for chunk in await rag.text_chunks.get_by_ids(chunk_ids)
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "legacy", [False, True], ids=["with_marker", "legacy_no_marker"]
)
async def test_pending_document_deletes_directly_without_a_scan(tmp_path, legacy):
    """Deleting a queued document must not require a scan, an audit, or a run.

    A new PENDING row carries ``kg_write_state=pre_graph`` from enqueue. One
    that was already queued when this change was deployed has no marker at all,
    and is covered instead by the empty-scope rule: with no chunks and no
    populated anchors, the delete removes nothing that carries attribution, so
    there is no damage for a proof to guard against.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = compute_mdhash_id("p.txt", prefix="doc-")
        await rag.apipeline_enqueue_documents(
            "pending body", ids=[doc_id], file_paths=["p.txt"]
        )
        if legacy:
            await _strip_write_state(rag, doc_id)

        row = await rag.doc_status.get_by_id(doc_id)
        assert row["status"] == DocStatus.PENDING
        assert not row.get("chunks_list")

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
        assert await rag.full_docs.get_by_id(doc_id) is None
    finally:
        await rag.finalize_storages()


def _wire_empty_extraction(rag: LightRAG, per_chunk: bool) -> None:
    """Extraction runs normally but yields nothing — no entities, no relations.

    Distinct from ``skip_kg``: the merge IS called here, so Phase 0 runs and
    writes both anchor rows (empty). ``per_chunk`` picks between the two shapes
    a driver can return — one empty result per chunk, or no results at all.
    """

    async def fake_extract(chunks, *args, **kwargs):
        return [({}, {}) for _ in chunks] if per_chunk else []

    rag._process_extract_entities = fake_extract


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "per_chunk", [True, False], ids=["per_chunk_empty", "no_results"]
)
async def test_zero_entity_extraction_deletes_normally(tmp_path, per_chunk):
    """A document the extractor found nothing in deletes like any other.

    This is the case the whole fix turns on. Extraction ran, so merge ran, so
    Phase 0 wrote both anchor rows — holding empty lists. Row PRESENCE is the
    proof; the emptiness of the lists is a fact about the document, not a
    missing anchor. Conflating the two is precisely the defect: the old code
    resolved both to ``[]`` and could not tell "extracted nothing" from
    "anchors lost", so it skipped graph cleanup for both.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        _wire_empty_extraction(rag, per_chunk)
        doc_id = compute_mdhash_id("e.txt", prefix="doc-")
        await rag.apipeline_enqueue_documents(
            "nothing extractable here", ids=[doc_id], file_paths=["e.txt"]
        )
        await rag.apipeline_process_enqueue_documents()

        row = await rag.doc_status.get_by_id(doc_id)
        assert row["status"] == DocStatus.PROCESSED
        chunk_ids = list(row.get("chunks_list") or [])
        assert chunk_ids, "the document still has chunks for naive/mix retrieval"
        # Both rows present and empty, and the merge did run.
        assert (await rag.full_entities.get_by_id(doc_id))["entity_names"] == []
        assert (await rag.full_relations.get_by_id(doc_id))["relation_pairs"] == []
        refs = await rag.chunk_kg_refs.get_by_ids(chunk_ids)
        assert [(r["entity_names"], r["relation_pairs"]) for r in refs] == [
            ([], [])
        ] * len(chunk_ids)
        assert row["metadata"][KG_WRITE_STATE_METADATA_KEY] == (
            KG_WRITE_STATE_GRAPH_MUTATION_STARTED
        )

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
        assert await rag.full_docs.get_by_id(doc_id) is None
        assert all(
            chunk is None for chunk in await rag.text_chunks.get_by_ids(chunk_ids)
        )
        assert await rag.full_entities.get_by_id(doc_id) is None
        assert await rag.full_relations.get_by_id(doc_id) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_legacy_zero_entity_document_is_recoverable_via_audit(tmp_path):
    """The same document from before the anchors existed.

    It has chunks, so the empty-scope rule does not reach it, and no marker, so
    it fails closed — correctly, because nothing in the hot path can tell it
    apart from a document whose anchors were lost. The audit settles it the
    same way it settles ``skip_kg``: the completed graph scan proves it owns
    nothing.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        _wire_empty_extraction(rag, per_chunk=True)
        doc_id = compute_mdhash_id("e.txt", prefix="doc-")
        await rag.apipeline_enqueue_documents(
            "nothing extractable here", ids=[doc_id], file_paths=["e.txt"]
        )
        await rag.apipeline_process_enqueue_documents()
        await _drop_anchors(rag, doc_id)
        await _strip_write_state(rag, doc_id)

        assert (await rag.adelete_by_doc_id(doc_id)).status_code == 409

        report = await audit_kg_integrity(rag, apply=True)
        assert report["anchorless_docs"] == [doc_id]

        result = await rag.adelete_by_doc_id(doc_id)
        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_skip_kg_document_deletes_without_anchors(tmp_path):
    """``skip_kg`` produces a document with legitimately NO anchor rows.

    Extraction and merge are skipped entirely, so Phase 0 never runs. The
    enqueue-time ``kg_write_state=pre_graph`` marker is what carries the proof
    instead — and it must survive to PROCESSED, which is why the PROCESSED
    transition retires only the purge journal and not the marker.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest_skip_kg(rag)
        row = await rag.doc_status.get_by_id(doc_id)
        assert row["metadata"][KG_WRITE_STATE_METADATA_KEY] == KG_WRITE_STATE_PRE_GRAPH
        chunk_ids = await _chunk_ids(rag, doc_id)
        assert chunk_ids, "skip_kg still produces chunks for naive/mix retrieval"
        # Empty forward-index rows, as for a chunk that extracted nothing.
        assert [
            (row["entity_names"], row["relation_pairs"])
            for row in await rag.chunk_kg_refs.get_by_ids(chunk_ids)
        ] == [([], [])] * len(chunk_ids)

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
        assert all(
            chunk is None for chunk in await rag.text_chunks.get_by_ids(chunk_ids)
        )
        assert await rag.chunk_kg_refs.get_by_ids(chunk_ids) == [None] * len(chunk_ids)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_legacy_skip_kg_document_is_recoverable_via_audit(tmp_path):
    """A ``skip_kg`` document predating the marker must not be undeletable.

    It has no anchors (merge never ran) and no marker (it did not exist yet),
    so it fails closed — correctly, since nothing in the hot path can tell it
    apart from a document whose anchors were lost. The audit is the one place
    that CAN: it enumerates the entire graph, so a document appearing nowhere
    in that scan is proven to own nothing, and empty anchor rows are simply the
    truth about it.

    Without this, the remedy the refusal message names would be a dead end for
    this whole class of document: anchor repair has nothing to rebuild from, so
    ``repaired_docs`` would come back empty and the retry would refuse again.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest_skip_kg(rag)
        await _strip_write_state(rag, doc_id)

        refused = await rag.adelete_by_doc_id(doc_id)
        assert refused.status_code == 409

        report = await audit_kg_integrity(rag, apply=True)
        assert report["anchorless_docs"] == [doc_id]
        assert doc_id in report["repaired_docs"]
        # Present-and-empty: the normal `anchors` proof for a document that
        # contributed nothing.
        assert (await rag.full_entities.get_by_id(doc_id))["entity_names"] == []
        assert (await rag.full_relations.get_by_id(doc_id))["relation_pairs"] == []

        result = await rag.adelete_by_doc_id(doc_id)
        assert result.status == "success", result.message
        assert await rag.doc_status.get_by_id(doc_id) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_audit_never_certifies_a_document_that_owns_graph_objects(tmp_path):
    """The safety property of the anchorless certification.

    Writing empty anchors for a document that DOES own graph objects would
    manufacture a false proof and hand purge a licence to delete the chunks
    while skipping the graph — precisely the bug this work removes. Absence
    must be established from the completed scan, never assumed from a missing
    anchor row.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        contributing = await _ingest(rag)  # owns ALICE, ACME and an edge
        empty = await _ingest_skip_kg(rag)
        await _drop_anchors(rag, contributing)
        await _strip_write_state(rag, contributing)
        await _strip_write_state(rag, empty)

        report = await audit_kg_integrity(rag, apply=True)

        # Only the genuinely empty one is certified empty.
        assert report["anchorless_docs"] == [empty]
        # The contributing one is repaired with its REAL names, not blanked.
        assert set(report["missing_entity_anchors"][contributing]) == {"ALICE", "ACME"}
        assert sorted(
            (await rag.full_entities.get_by_id(contributing))["entity_names"]
        ) == ["ACME", "ALICE"]
        assert (await rag.full_relations.get_by_id(contributing))["relation_pairs"] == [
            ["ACME", "ALICE"]
        ]

        # And deleting it now really does clean the graph.
        assert (await rag.adelete_by_doc_id(contributing)).status == "success"
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_audit_reads_provenance_from_chunk_tracking_not_the_capped_source_id(
    tmp_path,
):
    """The scan must see the authoritative chunk list, not the capped view.

    ``apply_source_ids_limit`` caps a graph object's ``source_id`` at
    ``MAX_SOURCE_IDS_PER_ENTITY`` / ``_PER_RELATION`` (200 each by default),
    while ``entity_chunks`` / ``relation_chunks`` keep the full list — the
    authority order stated in the purge contract. Resolving provenance from
    ``source_id`` alone therefore loses every document whose chunks fall
    outside the window, and for one that also holds no anchor row the audit
    concluded it owned nothing: the empty rows written for it ARE the
    ``anchors`` proof, so the next purge would delete its chunks and skip the
    graph. That is the defect the anchorless certification exists to prevent,
    reintroduced through the input it reads.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        keeper = await _ingest(rag, "keeper.txt", "alice works at acme")
        capped_out = await _ingest(rag, "capped-out.txt", "acme employs alice")

        # Both documents contribute ALICE; keep only the first document's chunk
        # in the graph view, exactly as the cap would once the object exceeds
        # its limit. Tracking keeps both, which is what makes it authoritative.
        tracking = await rag.entity_chunks.get_by_id("ALICE")
        all_chunks = list(tracking["chunk_ids"])
        chunk_rows = await rag.text_chunks.get_by_ids(all_chunks)
        keeper_chunks = [
            chunk_id
            for chunk_id, row in zip(all_chunks, chunk_rows)
            if row and row.get("full_doc_id") == keeper
        ]
        assert keeper_chunks and len(keeper_chunks) < len(all_chunks), all_chunks

        node = await rag.chunk_entity_relation_graph.get_node("ALICE")
        await rag.chunk_entity_relation_graph.upsert_node(
            "ALICE", {**node, "source_id": GRAPH_FIELD_SEP.join(keeper_chunks)}
        )
        await rag.chunk_entity_relation_graph.index_done_callback()

        await _drop_anchors(rag, capped_out)
        await _strip_write_state(rag, capped_out)

        report = await audit_kg_integrity(rag, apply=True)

        # It owns ALICE, so it is never certified empty...
        assert capped_out not in report["anchorless_docs"]
        # ...and it is repaired with the real name instead.
        assert "ALICE" in report["missing_entity_anchors"][capped_out]
        assert (
            "ALICE" in (await rag.full_entities.get_by_id(capped_out))["entity_names"]
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_audit_still_resolves_provenance_when_a_tracking_row_is_absent(
    tmp_path,
):
    """Tracking is preferred, not required — the graph side must still count.

    A tracking row can be missing (legacy data, or a purge that pruned it
    while the graph ``source_id`` still lags behind). Taking the union rather
    than replacing one side with the other keeps those ids in the scan, so
    the document is still attributed and never certified empty.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag, "graph-only.txt")

        await rag.entity_chunks.delete(["ALICE", "ACME"])
        await rag.relation_chunks.delete([make_relation_chunk_key("ACME", "ALICE")])
        await rag.entity_chunks.index_done_callback()
        await rag.relation_chunks.index_done_callback()
        assert await rag.entity_chunks.get_by_id("ALICE") is None

        await _drop_anchors(rag, doc_id)
        await _strip_write_state(rag, doc_id)

        report = await audit_kg_integrity(rag, apply=True)

        assert doc_id not in report["anchorless_docs"]
        assert "ALICE" in report["missing_entity_anchors"][doc_id]
        assert [["ACME", "ALICE"]] == report["missing_relation_anchors"][doc_id]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_audit_reads_relation_provenance_from_tracking_too(tmp_path):
    """The relation side needs the same union as the entity side.

    A relation's ``source_id`` is capped by ``MAX_SOURCE_IDS_PER_RELATION``
    independently of its endpoints', so an edge can lose a document from its
    graph view while ``relation_chunks`` still names it. With the entity side
    deliberately blinded here, only the relation tracking row can attribute
    the second document — which is exactly the input a relation-side omission
    would drop.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        keeper = await _ingest(rag, "keeper.txt", "alice works at acme")
        capped_out = await _ingest(rag, "capped-out.txt", "acme employs alice")

        tracking = await rag.relation_chunks.get_by_id(
            make_relation_chunk_key("ACME", "ALICE")
        )
        all_chunks = list(tracking["chunk_ids"])
        chunk_rows = await rag.text_chunks.get_by_ids(all_chunks)
        keeper_chunks = [
            chunk_id
            for chunk_id, row in zip(all_chunks, chunk_rows)
            if row and row.get("full_doc_id") == keeper
        ]
        assert keeper_chunks and len(keeper_chunks) < len(all_chunks), all_chunks
        capped = GRAPH_FIELD_SEP.join(keeper_chunks)

        # Blind the entity side completely: drop its tracking and cap its
        # graph view, so nothing but the relation row can reach capped_out.
        await rag.entity_chunks.delete(["ALICE", "ACME"])
        await rag.entity_chunks.index_done_callback()
        for name in ("ALICE", "ACME"):
            node = await rag.chunk_entity_relation_graph.get_node(name)
            await rag.chunk_entity_relation_graph.upsert_node(
                name, {**node, "source_id": capped}
            )
        edge = await rag.chunk_entity_relation_graph.get_edge("ACME", "ALICE")
        await rag.chunk_entity_relation_graph.upsert_edge(
            "ACME", "ALICE", {**edge, "source_id": capped}
        )
        await rag.chunk_entity_relation_graph.index_done_callback()

        await _drop_anchors(rag, capped_out)
        await _strip_write_state(rag, capped_out)

        report = await audit_kg_integrity(rag, apply=True)

        assert capped_out not in report["anchorless_docs"]
        assert [["ACME", "ALICE"]] == report["missing_relation_anchors"][capped_out]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_audit_unions_tracking_with_graph_only_source_ids(tmp_path):
    """A present, non-empty tracking row does not replace the graph view.

    Resolving tracking-first-then-fallback — the rule the purge uses, because
    it must not act on stale ids — would stop here: the row exists, so the
    graph half is never read. An audit only reports, and a miss is its
    expensive error, so it takes the union. Without it, a document named
    solely by an object's ``source_id`` disappears from the scan, which is the
    same under-reporting this change exists to remove.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        tracked = await _ingest(rag, "tracked.txt", "alice works at acme")
        graph_only = await _ingest(rag, "graph-only.txt", "acme employs alice")

        # Shrink tracking to the first document while the graph keeps both:
        # a row that is present and non-empty, yet incomplete.
        row = await rag.entity_chunks.get_by_id("ALICE")
        chunk_rows = await rag.text_chunks.get_by_ids(row["chunk_ids"])
        tracked_chunks = [
            chunk_id
            for chunk_id, chunk in zip(row["chunk_ids"], chunk_rows)
            if chunk and chunk.get("full_doc_id") == tracked
        ]
        assert tracked_chunks and len(tracked_chunks) < len(row["chunk_ids"])
        await rag.entity_chunks.upsert(
            {"ALICE": {"chunk_ids": tracked_chunks, "count": len(tracked_chunks)}}
        )
        await rag.entity_chunks.index_done_callback()

        await _drop_anchors(rag, graph_only)
        await _strip_write_state(rag, graph_only)

        report = await audit_kg_integrity(rag, apply=True)

        assert graph_only not in report["anchorless_docs"]
        assert "ALICE" in report["missing_entity_anchors"][graph_only]
    finally:
        await rag.finalize_storages()


async def _seed_colliding_pairs(rag: LightRAG) -> list[tuple[str, str]]:
    """Two pairs whose ``make_relation_chunk_key`` collides, one doc each.

    Pair ``i`` is sourced only from ``collide-chunk-i`` of ``doc-collide-i``.
    """
    pairs = [
        (f"ACME{GRAPH_FIELD_SEP}CORP", "X"),
        ("ACME", f"CORP{GRAPH_FIELD_SEP}X"),
    ]
    for index, (src_name, tgt_name) in enumerate(pairs, start=1):
        chunk_id = f"collide-chunk-{index}"
        doc_id = f"doc-collide-{index}"
        await rag.text_chunks.upsert(
            {
                chunk_id: {
                    "content": "t",
                    "full_doc_id": doc_id,
                    "chunk_order_index": 0,
                }
            }
        )
        for name in (src_name, tgt_name):
            await rag.chunk_entity_relation_graph.upsert_node(
                name, {"entity_id": name, "source_id": chunk_id}
            )
        await rag.chunk_entity_relation_graph.upsert_edge(
            src_name, tgt_name, {"source_id": chunk_id, "weight": 1.0}
        )
        await rag.doc_status.upsert(
            {
                doc_id: {
                    "status": DocStatus.PROCESSED,
                    "content_summary": doc_id,
                    "content_length": 1,
                    "chunks_count": 1,
                    "created_at": "2026-01-01T00:00:00",
                    "updated_at": "2026-01-01T00:00:00",
                    "file_path": f"{doc_id}.txt",
                    "track_id": doc_id,
                }
            }
        )
    await rag.chunk_entity_relation_graph.index_done_callback()
    return pairs


@pytest.mark.asyncio
async def test_audit_keeps_every_edge_when_relation_keys_collide(tmp_path):
    """Two pairs can share one relation chunk key; neither edge may vanish.

    ``make_relation_chunk_key`` joins the sorted pair with ``GRAPH_FIELD_SEP``,
    so an entity name containing that separator makes the key ambiguous —
    ``("ACME<SEP>CORP", "X")`` and ``("ACME", "CORP<SEP>X")`` produce the same
    one. Keying the scan by that value instead of by the pair drops one edge
    from every report field at once, and a document whose only graph
    contribution is the dropped edge is then certified as owning nothing.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        await _seed_colliding_pairs(rag)

        report = await audit_kg_integrity(rag, apply=False)

        assert report["relations_total"] == 2
        assert report["anchorless_docs"] == []
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_audit_leaves_present_but_empty_anchor_rows_alone(tmp_path):
    """Row presence is the test, so an already-empty pair needs no repair."""
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest_skip_kg(rag)
        await rag.full_entities.upsert({doc_id: {"entity_names": [], "count": 0}})
        await rag.full_relations.upsert({doc_id: {"relation_pairs": [], "count": 0}})
        await rag.full_entities.index_done_callback()
        await rag.full_relations.index_done_callback()

        report = await audit_kg_integrity(rag, apply=True)

        assert report["anchorless_docs"] == []
        assert report["repaired_docs"] == []
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_resume_purge_does_not_falsely_mark_a_pre_graph_document(tmp_path):
    """The resume purge must not advance ``kg_write_state``.

    A document that failed before merge is ``pre_graph`` and owns chunks but no
    graph objects. Its resume purge is allowed precisely BY that marker, so if
    retiring the journal also stamped ``graph_mutation_started``, a second
    pre-merge failure would leave a document demanding anchors it can never
    have — neither reprocessable nor deletable. The marker is monotonic and
    only the anchor-durable hook advances it.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = compute_mdhash_id("pg.txt", prefix="doc-")
        await rag.apipeline_enqueue_documents(
            "pre graph doc", ids=[doc_id], file_paths=["pg.txt"]
        )

        # Fail during merge so chunks are written but the marker is still
        # pre_graph (Phase 0's anchor-durable hook never runs).
        async def boom(**kwargs):
            raise RuntimeError("merge boom")

        original_merge = pipeline_module.merge_nodes_and_edges
        pipeline_module.merge_nodes_and_edges = boom
        try:
            await rag.apipeline_process_enqueue_documents()
        finally:
            pipeline_module.merge_nodes_and_edges = original_merge

        row = await rag.doc_status.get_by_id(doc_id)
        assert row["metadata"][KG_WRITE_STATE_METADATA_KEY] == KG_WRITE_STATE_PRE_GRAPH
        assert await rag.full_entities.get_by_id(doc_id) is None

        # The resume purge is permitted by the marker, and must leave it alone.
        await request_failed_retry(rag)
        await rag.apipeline_process_enqueue_documents()

        row = await rag.doc_status.get_by_id(doc_id)
        assert KG_PURGE_METADATA_KEY not in row["metadata"]
        # A completed run advanced it legitimately; what must never happen is
        # the marker moving on while the anchors are still absent.
        if row["metadata"].get(KG_WRITE_STATE_METADATA_KEY) == (
            KG_WRITE_STATE_GRAPH_MUTATION_STARTED
        ):
            assert await rag.full_entities.get_by_id(doc_id) is not None
            assert await rag.full_relations.get_by_id(doc_id) is not None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_reprocess_clears_stale_chunk_list_after_purge(tmp_path):
    """A successful resume purge must persist the emptied chunk list.

    Leaving the stored ``chunks_list`` pointing at chunks the purge just deleted
    made the row advertise data that no longer existed, and a crash before the
    next write left it that way.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        first_chunks = await _chunk_ids(rag, doc_id)
        observed: dict = {}

        original_resume_purge = rag._purge_stale_extraction_if_resuming

        async def spy_resume_purge(**kwargs):
            await original_resume_purge(**kwargs)
            # Read straight after the resume purge returns and BEFORE the new
            # run writes any chunks: the reset must already be persisted, not
            # merely applied to the in-memory status object.
            row = await rag.doc_status.get_by_id(kwargs["doc_id"])
            observed["chunks_list"] = list(row.get("chunks_list") or [])
            observed["journal"] = row.get("metadata", {}).get(KG_PURGE_METADATA_KEY)

        rag._purge_stale_extraction_if_resuming = spy_resume_purge

        await rag.doc_status.update_doc_status_fields(
            doc_id, {"status": DocStatus.PENDING}
        )
        await rag.doc_status.index_done_callback()
        await rag.apipeline_process_enqueue_documents()

        assert observed["chunks_list"] == []
        # Journal retired in the same write, so it cannot collide with the next
        # purge's operation id.
        assert observed["journal"] is None
        assert first_chunks
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_resume_purge_keeps_a_concurrent_document_merge(tmp_path, monkeypatch):
    """A document merged while another one's resume purge runs stays in the graph.

    The purge rebuilds the shared entity from the chunk list it read earlier, so
    a merge landing in between was overwritten although its document ended up
    PROCESSED.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    rag.max_parallel_insert = 2
    purging, extracted = asyncio.Event(), asyncio.Event()
    merging, merged = asyncio.Event(), asyncio.Event()
    try:
        await _ingest(rag, "kept.txt", "kept")
        resumed_id = await _ingest(rag, "resumed.txt", "resumed")
        new_id = compute_mdhash_id("new.txt", prefix="doc-")

        fake_extract = rag._process_extract_entities

        async def extract(chunks, *args, **kwargs):
            if any(c["full_doc_id"] == new_id for c in chunks.values()):
                await purging.wait()
                extracted.set()
            return await fake_extract(chunks, *args, **kwargs)

        original_merge = pipeline_module.merge_nodes_and_edges

        async def merge(*args, **kwargs):
            if kwargs["doc_id"] == new_id:
                merging.set()
            await original_merge(*args, **kwargs)
            if kwargs["doc_id"] == new_id:
                merged.set()

        original_rebuild = lightrag_module.rebuild_knowledge_from_chunks

        async def rebuild(*args, **kwargs):
            purging.set()
            await extracted.wait()
            # Let the merge start if nothing keeps it out, then land in full.
            for _ in range(200):
                await asyncio.sleep(0)
            if merging.is_set():
                await merged.wait()
            return await original_rebuild(*args, **kwargs)

        rag._process_extract_entities = extract
        monkeypatch.setattr(pipeline_module, "merge_nodes_and_edges", merge)
        monkeypatch.setattr(lightrag_module, "rebuild_knowledge_from_chunks", rebuild)

        await rag.doc_status.update_doc_status_fields(
            resumed_id, {"status": DocStatus.PENDING}
        )
        await _ingest(rag, "new.txt", "new")

        assert purging.is_set()
        documents = (compute_mdhash_id("kept.txt", prefix="doc-"), resumed_id, new_id)
        expected = {c for d in documents for c in await _chunk_ids(rag, d)}
        node = await rag.chunk_entity_relation_graph.get_node("ALICE")
        edge = await rag.chunk_entity_relation_graph.get_edge("ALICE", "ACME")
        assert len(expected) == 3
        assert set(node["source_id"].split(GRAPH_FIELD_SEP)) == expected
        assert set(edge["source_id"].split(GRAPH_FIELD_SEP)) == expected
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_anchorless_certification_reads_doc_status_strictly(tmp_path):
    """The certification is a proof of absence, so its enumeration must be
    complete-or-raise.

    A best-effort read that dropped rows would silently narrow what was
    certified, and a failure swallowed into an empty list would be
    indistinguishable from "no anchorless documents exist" — the audit would
    report a certainty it does not have. So the read passes ``strict=True``
    and an enumeration failure propagates out of the audit instead of being
    absorbed.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        await _ingest_skip_kg(rag)

        seen_strict: list[bool] = []
        original = rag.doc_status.get_docs_by_statuses

        async def spy(statuses, strict=False):
            seen_strict.append(strict)
            return await original(statuses, strict=strict)

        rag.doc_status.get_docs_by_statuses = spy
        await audit_kg_integrity(rag)
        assert seen_strict == [True]

        async def broken(statuses, strict=False):
            raise RuntimeError("doc_status backend unavailable")

        rag.doc_status.get_docs_by_statuses = broken
        with pytest.raises(RuntimeError, match="doc_status backend unavailable"):
            await audit_kg_integrity(rag)
    finally:
        await rag.finalize_storages()


def _returns_none(*_args, **_kwargs):
    async def _none(*_a, **_k):
        return None

    return _none


@pytest.mark.asyncio
async def test_unreadable_doc_status_aborts_merge_before_mutation(tmp_path):
    """A masked doc_status read must abort the merge, not skip the marker.

    Some backends can present backend trouble as ``None`` on a plain point
    read (OpenSearch reads a not-ready index as a best-effort miss). If the
    ``kg_write_state`` writer treats that as "nothing to update" and returns,
    the merge proceeds and writes the graph while the STORED marker still
    says ``pre_graph`` — a false proof that later licenses a purge to skip
    graph cleanup if the anchors are lost (the exact #3400 defect). The safe
    direction is to abort: the anchors are already durable at that point.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        rag.doc_status.get_by_id_strict = _returns_none()

        doc_id = compute_mdhash_id("d.txt", prefix="doc-")
        await rag.apipeline_enqueue_documents(
            "alice works at acme", ids=[doc_id], file_paths=["d.txt"]
        )
        await rag.apipeline_process_enqueue_documents()

        row = await rag.doc_status.get_by_id(doc_id)
        status = row.get("status")
        status_text = status.value if isinstance(status, DocStatus) else str(status)
        assert status_text == DocStatus.FAILED.value, row
        # Aborted BEFORE the first mutation: nothing reached the graph.
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is None
        # The stored marker still tells the truth about that.
        assert row["metadata"][KG_WRITE_STATE_METADATA_KEY] == KG_WRITE_STATE_PRE_GRAPH
        # And the anchors were already durable when the merge aborted.
        assert await rag.full_entities.get_by_id(doc_id) is not None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_purge_read_failure_refuses_before_deleting_anything(tmp_path):
    """A doc_status read error during purge must propagate, not delete on.

    The proof resolution promises that a read failure propagates; on a
    backend with strict point reads a transport error must therefore surface
    as a refused deletion with nothing removed — never as "no journal, no
    write state" silently resolved from a failed read.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunks = (await rag.doc_status.get_by_id(doc_id))["chunks_list"]

        async def broken(*_a, **_k):
            raise RuntimeError("simulated doc_status transport error")

        rag.doc_status.get_by_id_strict = broken

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "fail"
        assert await rag.text_chunks.get_by_id(chunks[0]) is not None
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is not None
        assert await rag.full_entities.get_by_id(doc_id) is not None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_unjournalable_purge_refuses_before_deleting_anything(tmp_path):
    """If the journal cannot be anchored to the row, the purge must not run.

    A ``None`` that slips past the proof resolution (confirmed-absent is a
    legal input there) must still stop the purge at the journal write: a
    destructive purge that runs unjournaled loses the one record that lets a
    retry survive its own anchor deletion, stranding the document in a
    permanent missing-anchor refusal.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        chunks = (await rag.doc_status.get_by_id(doc_id))["chunks_list"]

        rag.doc_status.get_by_id_strict = _returns_none()

        result = await rag.adelete_by_doc_id(doc_id)

        assert result.status == "fail"
        # The refusal happened before the first destructive write.
        assert await rag.text_chunks.get_by_id(chunks[0]) is not None
        assert await rag.chunk_entity_relation_graph.get_node("ALICE") is not None
        assert await rag.full_entities.get_by_id(doc_id) is not None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_retry_state_write_never_clobbers_the_journal(tmp_path):
    """An unreadable re-read must skip the retry-state write, not fall back.

    The caller's snapshot predates the purge, so rebuilding ``metadata`` from
    it when the fresh read comes back ``None`` (a masked read failure on the
    OpenSearch-style best-effort path) erases the purge journal the row has
    since acquired — turning a retryable half-done purge into a permanent
    missing-anchor 409. Retry-state metadata is diagnostics and may go
    unrecorded; the journal is load-bearing and may not be lost.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)

        # Snapshot taken BEFORE the journal exists (what adelete holds).
        snapshot = dict(await rag.doc_status.get_by_id(doc_id))

        journal = {"operation_id": "purge-test", "phase": "anchors_pending"}
        row = await rag.doc_status.get_by_id(doc_id)
        await rag.doc_status.update_doc_status_fields(
            doc_id,
            {"metadata": {**row["metadata"], KG_PURGE_METADATA_KEY: journal}},
        )

        # Both read paths go dark; the native field update still works.
        rag.doc_status.get_by_id = _returns_none()
        rag.doc_status.get_by_id_strict = _returns_none()

        returned = await rag._update_delete_retry_state(
            doc_id,
            snapshot,
            deletion_stage="delete_llm_cache",
            doc_llm_cache_ids=[],
            error_message="boom",
            failed=True,
        )

        del rag.doc_status.get_by_id, rag.doc_status.get_by_id_strict
        stored = await rag.doc_status.get_by_id(doc_id)
        assert stored["metadata"][KG_PURGE_METADATA_KEY] == journal
        assert returned is snapshot
    finally:
        await rag.finalize_storages()


@pytest.mark.parametrize(
    ("tracked", "graph_sources", "expected"),
    [
        pytest.param(None, ["c1", "c2"], ["c1", "c2"], id="no-tracking-row"),
        pytest.param(
            ["c2", "c3"], ["c1", "c2"], ["c2", "c3", "c1"], id="union-ordered"
        ),
        pytest.param(
            [f"c1{GRAPH_FIELD_SEP}c2", " c3 ", ""],
            [],
            ["c1", "c2", "c3"],
            id="joined-split",
        ),
        pytest.param([None, 7], ["c1"], ["7", "c1"], id="non-string-coerced"),
    ],
)
def test_union_ids_never_drops_a_tracked_id(tracked, graph_sources, expected):
    """Every usable element survives: split, stripped, coerced, deduplicated."""
    assert _union_ids(tracked, graph_sources) == expected


@pytest.mark.asyncio
async def test_audit_never_shares_an_ambiguous_relation_tracking_row(tmp_path):
    """A tracking row two pairs share must not attribute one pair to the other.

    The colliding pairs share one ``relation_chunks`` row; here it names only
    the second document's chunk (the last writer replaced it). Unioning it into
    both pairs would add the first pair to the second document's anchors, and
    purging that document would then delete an edge whose own chunk is live.
    """
    rag = await _build_rag(tmp_path, f"dfc-{uuid4().hex[:8]}")
    try:
        first, second = await _seed_colliding_pairs(rag)
        shared_key = make_relation_chunk_key(*first)
        assert shared_key == make_relation_chunk_key(*second)
        await rag.relation_chunks.upsert(
            {shared_key: {"chunk_ids": ["collide-chunk-2"], "count": 1}}
        )
        await rag.relation_chunks.index_done_callback()

        report = await audit_kg_integrity(rag, apply=True)

        assert report["missing_relation_anchors"] == {
            "doc-collide-1": [sorted(first)],
            "doc-collide-2": [sorted(second)],
        }
        row = await rag.full_relations.get_by_id("doc-collide-2")
        assert [list(p) for p in row["relation_pairs"]] == [sorted(second)]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_cancelled_delete_propagates_when_the_final_flush_fails(tmp_path):
    """A cancellation must not be turned into a fail ``DeletionResult``.

    The ``finally`` flush failing while ``CancelledError`` propagates used to
    ``return`` a result from the ``finally`` block, which swallowed the
    cancellation.
    """
    rag = await _build_rag(tmp_path, f"dcs-{uuid4().hex[:8]}")
    try:
        doc_id = await _ingest(rag)
        original_insert_done = rag._insert_done
        cancelled = False
        flush_failures = 0

        async def cancelled_delete(ids):
            nonlocal cancelled
            cancelled = True
            raise asyncio.CancelledError()

        async def insert_done_failing_after_cancel(*args, **kwargs):
            # Earlier stages flush too; only the finally's flush must fail.
            nonlocal flush_failures
            if cancelled:
                flush_failures += 1
                raise RuntimeError("flush boom")
            return await original_insert_done(*args, **kwargs)

        rag.doc_status.delete = cancelled_delete
        rag._insert_done = insert_done_failing_after_cancel

        with pytest.raises(asyncio.CancelledError):
            await rag.adelete_by_doc_id(doc_id)
        assert flush_failures == 1
    finally:
        await rag.finalize_storages()
