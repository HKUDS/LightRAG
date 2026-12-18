"""``ainsert_custom_chunks`` as a journaled, recoverable operation (issue
#3400, Phase 3).

Drives the real LightRAG object (JSON storages, offline) with extraction
monkeypatched to a deterministic fake (one entity per staged chunk), covering:

- create mode: full doc_status bookkeeping + recovery anchors;
- patch mode: chunks_list and anchors are UNIONED, never overwritten;
- idempotence: repeating committed input is a no-op;
- failure: FAILED + retained journal; the pipeline refuses to touch the row;
  the same call resumes and commits;
- conflict: a different operation is rejected while a journal is active;
- deletion: staged (uncommitted) patch chunks are cleaned up by
  ``adelete_by_doc_id``.
"""

from __future__ import annotations

from dataclasses import replace
from threading import get_ident
from uuid import uuid4

import numpy as np
import pytest

import lightrag.lightrag as lightrag_module
import lightrag.operate as operate_module
from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.config_store import UPDATED_BY_CUSTOM_CHUNKS, corpus_version_key
from lightrag.chunker.token_size import chunking_by_fixed_token
from lightrag.constants import CUSTOM_CHUNK_SEPARATOR, FULL_DOCS_FORMAT_CUSTOM_CHUNKS
from lightrag.exceptions import ChunkTokenLimitExceededError
from lightrag.utils import (
    LLM_TRUNCATION_METADATA_KEY,
    EmbeddingFunc,
    Tokenizer,
    TruncatedResponse,
)
from lightrag.utils_pipeline import (
    CUSTOM_CHUNK_PATCH_METADATA_KEY,
    compute_text_content_hash,
    make_custom_chunk_id,
)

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


# 81 char-tokens: one over the 80-token embedding limit used below.
_OVER_LIMIT_CHUNK = "1" * 81


async def _build_rag(tmp_path, **overrides) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"ccpatch-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=overrides.pop("embedding_func", _embedding_func(8192)),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        max_parallel_insert=1,
        **overrides,
    )
    await rag.initialize_storages()
    return rag


def _embedding_func(max_token_size: int | None) -> EmbeddingFunc:
    return EmbeddingFunc(
        embedding_dim=8, max_token_size=max_token_size, func=_dummy_embedding
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["create", "patch"])
@pytest.mark.parametrize(
    ("chunk_token_size", "document_prefix", "over_limit_chunk"),
    [
        pytest.param(64, None, _OVER_LIMIT_CHUNK, id="64"),
        pytest.param(128, None, _OVER_LIMIT_CHUNK, id="128"),
        # 79 tokens of text fit the limit; the binding's 2-token document
        # prefix is what takes the embedding input to 81.
        pytest.param(128, "D:", "1" * 79, id="prefix"),
    ],
)
async def test_oversized_custom_chunk_rejected_before_journal(
    tmp_path, monkeypatch, mode, chunk_token_size, document_prefix, over_limit_chunk
):
    """A chunk over the embedding limit is refused before anything is written,
    whatever ``chunk_token_size`` is (below or above the chunk's size). The
    limit applies to the embedding input, document prefix included."""
    rag = await _build_rag(
        tmp_path,
        chunk_token_size=chunk_token_size,
        chunk_overlap_token_size=0,
        embedding_func=replace(_embedding_func(80), document_prefix=document_prefix),
    )
    try:
        _fake_extraction(rag, monkeypatch)
        if mode == "patch":
            await rag.ainsert_custom_chunks("base", ["alice"], doc_id="doc-1")
        before = await rag.doc_status.get_by_id("doc-1")
        full_doc_before = await rag.full_docs.get_by_id("doc-1")

        async def unexpected_extraction(*args, **kwargs):
            pytest.fail("over-limit input reached extraction")

        monkeypatch.setattr(rag, "_process_extract_entities", unexpected_extraction)
        with pytest.raises(ChunkTokenLimitExceededError) as exc:
            await rag.ainsert_custom_chunks(
                "changed", ["bob", over_limit_chunk], doc_id="doc-1"
            )

        assert exc.value.chunk_tokens == 81
        assert exc.value.chunk_token_limit == 80
        assert "embedding token limit" in str(exc.value)
        assert await rag.doc_status.get_by_id("doc-1") == before
        assert await rag.full_docs.get_by_id("doc-1") == full_doc_before
        for text in ("bob", over_limit_chunk):
            assert await rag.text_chunks.get_by_id(_chunk_id("doc-1", text)) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "embedding_limit",
    [
        None,
        0,
    ],
)
async def test_chunk_over_chunk_token_size_is_accepted(
    tmp_path, monkeypatch, embedding_limit
):
    """``chunk_token_size`` is advisory for caller chunks, as it is for the R/V
    chunkers; only a positive embedding limit bounds them."""
    rag = await _build_rag(
        tmp_path,
        chunk_token_size=64,
        chunk_overlap_token_size=0,
        embedding_func=_embedding_func(embedding_limit),
    )
    big = "alice " + "1" * 70
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", [big], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        chunk = await rag.text_chunks.get_by_id(_chunk_id("doc-1", big))
        assert chunk["content"] == big
        assert chunk["tokens"] == 76

        # The stored row replays without ChunkTokenLimitExceededError: its
        # chunk_token_size is the longest chunk's, not the workspace's 64,
        # and a patch with a longer chunk raises it.
        full_doc = await rag.full_docs.get_by_id("doc-1")
        assert full_doc["chunk_options"]["fixed_token"]["chunk_token_size"] == 76
        assert _replay_full_doc(rag, full_doc) == [big]

        bigger = "bob " + "2" * 74
        await rag.ainsert_custom_chunks("base", [bigger], doc_id="doc-1")
        full_doc = await rag.full_docs.get_by_id("doc-1")
        assert full_doc["chunk_options"]["fixed_token"]["chunk_token_size"] == 78
        assert _replay_full_doc(rag, full_doc) == [big, bigger]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_exact_limit_custom_chunk_keeps_caller_boundaries(tmp_path, monkeypatch):
    literal = "alice &lt;b&gt;"
    exact = literal.ljust(72, "x")  # Above chunk_token_size, at the limit
    full_text = "Notes: &lt;b&gt;"
    rag = await _build_rag(
        tmp_path,
        chunk_token_size=64,
        chunk_overlap_token_size=0,
        embedding_func=_embedding_func(72),
    )
    try:
        _fake_extraction(rag, monkeypatch)
        original_encode = rag.tokenizer.encode
        encoded = []
        loop_thread = get_ident()

        def recording_encode(content):
            encoded.append((content, get_ident()))
            return original_encode(content)

        monkeypatch.setattr(rag.tokenizer, "encode", recording_encode)
        risk_checked = []
        monkeypatch.setattr(
            rag.embedding_func.usage_monitor, "check_limit_risk", risk_checked.append
        )
        await rag.ainsert_custom_chunks(
            full_text, [exact, "", exact, "bob"], doc_id="doc-1"
        )
        # Each accepted chunk's embedding count goes to the at-risk check
        # first; the entity and relation payloads of the same run follow.
        assert risk_checked[:2] == [72, 3]

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        chunk = await rag.text_chunks.get_by_id(row["chunks_list"][0])
        assert chunk["content"] == exact
        # full_docs records the caller's chunks (entities left as written),
        # not full_text.
        assert (await rag.full_docs.get_by_id("doc-1"))[
            "content"
        ] == f"{exact}{CUSTOM_CHUNK_SEPARATOR}bob"
        assert row["chunks_list"] == [
            _chunk_id("doc-1", exact),
            _chunk_id("doc-1", "bob"),
        ]
        assert chunk["tokens"] == 72
        custom_encodes = [
            (text, thread) for text, thread in encoded if text in (exact, "bob")
        ]
        assert [text for text, _ in custom_encodes] == [exact, "bob"]
        assert all(thread != loop_thread for _, thread in custom_encodes)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_token_rejection_preserves_existing_recovery_journal(
    tmp_path, monkeypatch
):
    rag = await _build_rag(
        tmp_path,
        chunk_overlap_token_size=0,
        embedding_func=_embedding_func(16),
    )
    try:
        _fake_extraction(rag, monkeypatch)
        await _fail_one_merge_then_restore(monkeypatch)
        with pytest.raises(RuntimeError, match="merge boom"):
            await rag.ainsert_custom_chunks("base", ["alice xxx"], doc_id="doc-1")
        before = await rag.doc_status.get_by_id("doc-1")
        assert _journal(before) is not None

        # The limit can become stricter between a failed call and its retry.
        rag.embedding_token_limit = 8
        with pytest.raises(ChunkTokenLimitExceededError):
            await rag.ainsert_custom_chunks("base", ["alice xxx"], doc_id="doc-1")

        assert await rag.doc_status.get_by_id("doc-1") == before
    finally:
        await rag.finalize_storages()


def _fake_extraction(rag, monkeypatch):
    """Deterministic extraction: one entity per staged chunk, named after the
    chunk's first word (uppercased), attributed to the staged chunk id."""

    async def fake_extract(chunks, *args, **kwargs):
        results = []
        for chunk_id, payload in chunks.items():
            name = payload["content"].split()[0].upper()
            results.append(
                (
                    {
                        name: [
                            {
                                "entity_name": name,
                                "entity_type": "person",
                                "description": f"{name} description",
                                "source_id": chunk_id,
                                "file_path": "custom",
                                "timestamp": 1,
                            }
                        ]
                    },
                    {},
                )
            )
        return results

    monkeypatch.setattr(rag, "_process_extract_entities", fake_extract)


async def _corpus_version(rag) -> tuple[str, str] | None:
    """``(token, writer)`` of the workspace's corpus version, the record the
    query-answer cache keys on; ``None`` while nothing has changed the corpus."""
    row = await rag.configuration_storage.get_by_id_strict(
        corpus_version_key(rag.workspace)
    )
    return None if row is None else (row["value"]["token"], row["updated_by"])


def _status_text(row: dict) -> str:
    raw = row.get("status")
    return raw.value if isinstance(raw, DocStatus) else str(raw)


def _journal(row: dict) -> dict | None:
    return (row.get("metadata") or {}).get(CUSTOM_CHUNK_PATCH_METADATA_KEY)


def _chunk_id(doc_key: str, content: str) -> str:
    return make_custom_chunk_id(doc_key, content)


async def _stamp_pre_graph_without_anchors(rag: LightRAG, doc_id: str) -> None:
    """Make a document look like a ``skip_kg`` base: no anchor rows, and the
    ``pre_graph`` marker of a document that never wrote the graph."""
    await rag.full_entities.delete([doc_id])
    await rag.full_relations.delete([doc_id])
    row = await rag.doc_status.get_by_id(doc_id)
    metadata = {**(row.get("metadata") or {}), "kg_write_state": "pre_graph"}
    await rag.doc_status.upsert({doc_id: {**row, "metadata": metadata}})


def _joined(*chunks: str) -> str:
    return CUSTOM_CHUNK_SEPARATOR.join(chunks)


def _replay_full_doc(rag: LightRAG, full_doc: dict) -> list[str]:
    """Re-chunk a stored row the way the pipeline's "F" branch does: the
    row's own ``chunk_token_size`` if set, else the workspace's."""
    f_opts = dict(full_doc["chunk_options"]["fixed_token"])
    size = int(f_opts.pop("chunk_token_size", rag.chunk_token_size))
    replayed = chunking_by_fixed_token(
        rag.tokenizer, full_doc["content"], size, **f_opts
    )
    return [c["content"] for c in replayed]


@pytest.mark.offline
def test_chunk_id_doc_and_text_are_unambiguous():
    """Codex review (PR #3416): plain concatenation hashed doc_id="a" +
    chunk="bc" and doc_id="ab" + chunk="c" identically, letting two documents
    share (and clobber) one chunk row. The encoding must keep them distinct."""
    assert make_custom_chunk_id("a", "bc") != make_custom_chunk_id("ab", "c")
    # Deterministic for the same logical input.
    assert make_custom_chunk_id("a", "bc") == make_custom_chunk_id("a", "bc")


@pytest.mark.asyncio
async def test_create_mode_writes_doc_status_and_anchors(tmp_path, monkeypatch):
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks(
            "base document", ["alice is here"], doc_id="doc-1"
        )

        row = await rag.doc_status.get_by_id("doc-1")
        assert row is not None, "create mode must write a doc_status row"
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert _journal(row) is None, "journal must be cleared at commit"
        assert row["chunks_list"] == [_chunk_id("doc-1", "alice is here")]

        anchors = await rag.full_entities.get_by_id("doc-1")
        assert anchors and anchors["entity_names"] == ["ALICE"]

        # full_docs records the chunk set (not full_text) and how to split it.
        full_doc = await rag.full_docs.get_by_id("doc-1")
        assert full_doc["content"] == "alice is here"
        assert full_doc["parse_format"] == FULL_DOCS_FORMAT_CUSTOM_CHUNKS
        assert full_doc["process_options"] == "F"
        assert full_doc["chunk_options"] == {
            "fixed_token": {
                "split_by_character": CUSTOM_CHUNK_SEPARATOR,
                "split_by_character_only": True,
                # The workspace size: the chunk fits it, and a stored size
                # never falls below the configured floor.
                "chunk_token_size": rag.chunk_token_size,
            }
        }
        assert row["content_length"] == len("alice is here")
        assert row["content_hash"] == compute_text_content_hash("alice is here")
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_repeating_committed_input_is_noop(tmp_path, monkeypatch):
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        assert await _corpus_version(rag) is None
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        row_before = await rag.doc_status.get_by_id("doc-1")
        # The insert changed what a query retrieves, so answers cached before
        # it must not be served: the corpus version moved.
        version_before = await _corpus_version(rag)
        assert version_before is not None
        assert version_before[1] == UPDATED_BY_CUSTOM_CHUNKS

        # Same logical input again: committed no-op (content dedup).
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        row_after = await rag.doc_status.get_by_id("doc-1")
        # ... which changed nothing, so cached answers stay valid.
        assert await _corpus_version(rag) == version_before
        assert row_after["chunks_list"] == row_before["chunks_list"]
        assert _status_text(row_after) == DocStatus.PROCESSED.value
        assert _journal(row_after) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_drift",
    [
        "stale_row",
        "lost_chunk_row",
        "missing_anchor_row",
        "unconfirmed_anchor_miss",
        "pre_graph_base",
    ],
)
async def test_patch_unions_chunks_and_anchors(tmp_path, monkeypatch, base_drift):
    """``stale_row``: a full_docs copy a per-process buffer landed late; the
    patch rebuilds the row from the chunks, never from that content.
    ``lost_chunk_row``: a committed chunk's text_chunks row is gone, so the
    stored row may hold its only copy and is kept unchanged.
    ``missing_anchor_row``: the base full_entities row is gone; the patch must
    not rebuild it from its own candidates (a partial row would pass the
    purge proof), so deleting the document stays refused.
    ``unconfirmed_anchor_miss``: the backend's best-effort read misses a
    full_entities row that exists and its strict read cannot confirm the
    absence; the patch must fail with its journal kept and the row untouched,
    never skip the union and clear the journal.
    ``pre_graph_base``: a base that never wrote the graph has no anchor rows
    and keeps its ``pre_graph`` marker; the patch candidates are all it owns,
    so the rows are created, or a deletion would take the ``pre_graph`` proof
    and strand BOB."""
    rag = await _build_rag(tmp_path)
    try:
        if base_drift == "pre_graph_base":

            async def _extract_nothing(chunks, *args, **kwargs):
                return [({}, {}) for _ in chunks]

            monkeypatch.setattr(rag, "_process_extract_entities", _extract_nothing)
        else:
            _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        _fake_extraction(rag, monkeypatch)
        base_row = await rag.doc_status.get_by_id("doc-1")
        if base_drift == "stale_row":
            stale = await rag.full_docs.get_by_id("doc-1")
            await rag.full_docs.upsert({"doc-1": {**stale, "content": "stale"}})
        elif base_drift == "lost_chunk_row":
            await rag.text_chunks.delete([_chunk_id("doc-1", "alice is here")])
        elif base_drift == "missing_anchor_row":
            await rag.full_entities.delete(["doc-1"])
        elif base_drift == "unconfirmed_anchor_miss":
            from lightrag.exceptions import StorageControlPlaneError

            async def _best_effort_miss(doc_id):
                return None

            async def _unconfirmed(doc_id):
                raise StorageControlPlaneError("index not ready")

            with monkeypatch.context() as stale_worker:
                stale_worker.setattr(rag.full_entities, "get_by_id", _best_effort_miss)
                stale_worker.setattr(
                    rag.full_entities, "get_by_id_strict", _unconfirmed
                )
                with pytest.raises(StorageControlPlaneError, match="not ready"):
                    await rag.ainsert_custom_chunks(
                        "base", ["bob is there"], doc_id="doc-1"
                    )
            assert _journal(await rag.doc_status.get_by_id("doc-1")) is not None
            assert (await rag.full_entities.get_by_id("doc-1"))["entity_names"] == [
                "ALICE"
            ]
            # The resume below, on a worker that can read the row, commits.
        else:
            await _stamp_pre_graph_without_anchors(rag, "doc-1")
        await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert row["chunks_list"] == [
            _chunk_id("doc-1", "alice is here"),
            _chunk_id("doc-1", "bob is there"),
        ], "patch must UNION into chunks_list, preserving committed chunks"
        # The forward index is written in patch mode too (the anchors are
        # not), and a chunk that extracted nothing gets an empty row.
        refs = await rag.chunk_kg_refs.get_by_ids(row["chunks_list"])
        assert [ref["entity_names"] for ref in refs] == [
            [] if base_drift == "pre_graph_base" else ["ALICE"],
            ["BOB"],
        ]

        anchors = await rag.full_entities.get_by_id("doc-1")
        if base_drift == "pre_graph_base":
            assert anchors["entity_names"] == ["BOB"]
            assert (await rag.adelete_by_doc_id("doc-1")).status == "success"
            assert await rag.chunk_entity_relation_graph.get_node("BOB") is None
            return
        if base_drift == "missing_anchor_row":
            assert anchors is None
            assert (await rag.full_relations.get_by_id("doc-1")) is not None
            assert (await rag.adelete_by_doc_id("doc-1")).status_code == 409
            return
        assert anchors["entity_names"] == ["ALICE", "BOB"], (
            "patch must union anchors, not overwrite the base document's"
        )

        full_doc = await rag.full_docs.get_by_id("doc-1")
        if base_drift == "lost_chunk_row":
            assert full_doc["content"] == "alice is here"
            assert row["content_hash"] == base_row["content_hash"]
            return

        # full_docs holds the committed chunk set and the doc_status content
        # fields describe it.
        expected = _joined("alice is here", "bob is there")
        assert full_doc["content"] == expected
        assert full_doc["parse_format"] == FULL_DOCS_FORMAT_CUSTOM_CHUNKS
        assert row["content_length"] == len(expected)
        assert row["content_hash"] == compute_text_content_hash(expected)

        # The stored options give the caller's chunks back with the built-in
        # chunker, replayed exactly as the pipeline would.
        assert _replay_full_doc(rag, full_doc) == ["alice is here", "bob is there"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_patch_rejected_on_non_processed_document(tmp_path, monkeypatch):
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.doc_status.upsert(
            {
                "doc-1": {
                    "status": DocStatus.FAILED,
                    "content_summary": "s",
                    "content_length": 1,
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "file_path": "f",
                    "metadata": {},
                }
            }
        )
        with pytest.raises(RuntimeError, match="only PROCESSED documents"):
            await rag.ainsert_custom_chunks("base", ["alice"], doc_id="doc-1")
    finally:
        await rag.finalize_storages()


async def _fail_one_merge_then_restore(monkeypatch):
    """Make lightrag.lightrag.merge_nodes_and_edges raise once, then behave."""
    calls = {"n": 0}
    orig_merge = lightrag_module.merge_nodes_and_edges

    async def merge_boom(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("merge boom")
        return await orig_merge(**kwargs)

    monkeypatch.setattr(lightrag_module, "merge_nodes_and_edges", merge_boom)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("base_marked", [True, False], ids=["marked", "legacy"])
async def test_failed_patch_keeps_journal_pipeline_skips_and_resume_commits(
    tmp_path, monkeypatch, base_marked
):
    """``legacy``: a patch journaled before full_docs rows carried the
    custom_chunks marker still resumes (it is not re-gated) and commits
    without rewriting the unmarked full_docs row."""
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        await _fail_one_merge_then_restore(monkeypatch)
        with pytest.raises(RuntimeError, match="merge boom"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        # FAILED with the journal (and its write-ahead candidates) retained.
        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.FAILED.value
        journal = _journal(row)
        assert journal is not None, "journal must survive the failure"
        assert journal["entity_names"] == ["BOB"]
        assert journal["chunk_ids"] == [_chunk_id("doc-1", "bob is there")]
        # Committed base state is untouched.
        assert row["chunks_list"] == [_chunk_id("doc-1", "alice is here")]
        assert (await rag.full_docs.get_by_id("doc-1"))["content"] == "alice is here"

        # The ordinary pipeline must not touch (reset/reprocess) the row.
        await rag.apipeline_process_enqueue_documents()
        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.FAILED.value
        assert _journal(row) is not None

        if not base_marked:
            # The base row as an older build wrote it: no marker, full_text.
            await rag.full_docs.upsert(
                {"doc-1": {"content": "base", "file_path": row["file_path"]}}
            )

        # The same SDK call resumes and commits.
        await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")
        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert _journal(row) is None
        assert row["chunks_list"] == [
            _chunk_id("doc-1", "alice is here"),
            _chunk_id("doc-1", "bob is there"),
        ]
        anchors = await rag.full_entities.get_by_id("doc-1")
        assert anchors["entity_names"] == ["ALICE", "BOB"]
        full_doc = await rag.full_docs.get_by_id("doc-1")
        if base_marked:
            assert full_doc["content"] == _joined("alice is here", "bob is there")
        else:
            assert full_doc["content"] == "base"
            assert "parse_format" not in full_doc
            assert row["content_hash"] == compute_text_content_hash("alice is here")

        # Busy slot was released through all of it.
        from lightrag.kg.shared_storage import get_namespace_data

        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        assert pipeline_status.get("busy") is False
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_conflicting_operation_rejected_while_journal_active(
    tmp_path, monkeypatch
):
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        await _fail_one_merge_then_restore(monkeypatch)
        with pytest.raises(RuntimeError, match="merge boom"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        with pytest.raises(RuntimeError, match="unfinished custom-chunk"):
            await rag.ainsert_custom_chunks(
                "base", ["carol is elsewhere"], doc_id="doc-1"
            )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_failed_create_records_failed_doc_status(tmp_path, monkeypatch):
    """The historical gap: a failed create left chunk/vector data with NO
    doc_status row at all. Now it must leave a FAILED row with the journal."""
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await _fail_one_merge_then_restore(monkeypatch)
        with pytest.raises(RuntimeError, match="merge boom"):
            await rag.ainsert_custom_chunks(
                "fresh doc", ["alice is here"], doc_id="doc-9"
            )

        row = await rag.doc_status.get_by_id("doc-9")
        assert row is not None, "failed create must be discoverable in doc_status"
        assert _status_text(row) == DocStatus.FAILED.value
        # The failed create had already staged chunks, so it counts as a
        # corpus change as well.
        assert await _corpus_version(rag) is not None
        journal = _journal(row)
        assert journal is not None and journal["mode"] == "create"

        # Resume completes the create.
        await rag.ainsert_custom_chunks("fresh doc", ["alice is here"], doc_id="doc-9")
        row = await rag.doc_status.get_by_id("doc-9")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert _journal(row) is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_delete_covers_journal_only_graph_candidates(tmp_path, monkeypatch):
    """Codex review (PR #3416): a patch that fails AFTER the merge wrote graph
    objects — but before commit unioned the anchors — leaves candidates that
    exist only in the journal. Deleting the document must remove those graph
    objects too, not just the staged chunks; otherwise they survive as
    orphans pointing at deleted chunks."""
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        # Merge succeeds (BOB reaches graph/vdb/tracking), then the operation
        # fails before the commit union.
        orig_merge = lightrag_module.merge_nodes_and_edges
        calls = {"n": 0}

        async def merge_then_boom(**kwargs):
            result = await orig_merge(**kwargs)
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("post-merge boom")
            return result

        monkeypatch.setattr(lightrag_module, "merge_nodes_and_edges", merge_then_boom)
        with pytest.raises(RuntimeError, match="post-merge boom"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        # BOB reached the graph but is anchored ONLY in the journal.
        assert await rag.chunk_entity_relation_graph.get_node("BOB") is not None
        anchors = await rag.full_entities.get_by_id("doc-1")
        assert "BOB" not in (anchors or {}).get("entity_names", [])

        result = await rag.adelete_by_doc_id("doc-1")
        assert result.status == "success"
        assert await rag.chunk_entity_relation_graph.get_node("BOB") is None, (
            "journal-only graph candidate must be cleaned by document deletion"
        )
        assert await rag.entity_chunks.get_by_id("BOB") is None
        assert (
            await rag.text_chunks.get_by_id(_chunk_id("doc-1", "bob is there")) is None
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_delete_includes_staged_patch_chunks(tmp_path, monkeypatch):
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        await _fail_one_merge_then_restore(monkeypatch)
        staged_id = _chunk_id("doc-1", "bob is there")
        with pytest.raises(RuntimeError, match="merge boom"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")
        assert await rag.text_chunks.get_by_id(staged_id) is not None, (
            "staged chunk must be durable before merge (flushed staging)"
        )

        result = await rag.adelete_by_doc_id("doc-1")
        assert result.status == "success"
        assert await rag.text_chunks.get_by_id(staged_id) is None, (
            "deletion must clean staged (journal-only) patch chunks"
        )
        assert (
            await rag.text_chunks.get_by_id(_chunk_id("doc-1", "alice is here")) is None
        )
    finally:
        await rag.finalize_storages()


def _truncating_extraction(rag, monkeypatch, *, then_fail: bool = False):
    """Extraction that reports a token-limit truncation into the caller's tally.

    Scoped to the plumbing this covers: whether ``ainsert_custom_chunks``
    creates an operation tally, hands it to the KG stages, and stamps it onto
    the terminal transition. What makes extraction record is covered by
    tests/extraction/test_truncation_reporting.py.
    """

    async def fake_extract(chunks, *args, truncation_tally=None, **kwargs):
        assert truncation_tally is not None, (
            "ainsert_custom_chunks must hand a truncation tally to extraction"
        )
        for chunk_id in chunks:
            truncation_tally.record("initial", chunk_id)
        if then_fail:
            raise RuntimeError("extraction exploded")
        return []

    monkeypatch.setattr(rag, "_process_extract_entities", fake_extract)


@pytest.mark.asyncio
async def test_custom_chunk_commit_records_truncation(tmp_path, monkeypatch):
    """A custom-chunk operation is a document-producing path too: its
    truncations must reach durable metadata, not just transient status."""
    rag = await _build_rag(tmp_path)
    try:
        _truncating_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        summary = (row.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert summary is not None, (
            "the operation truncated but left no record on the document"
        )
        assert summary["stages"] == {"initial": 1}
        assert summary["samples"] == [_chunk_id("doc-1", "alice is here")]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_custom_chunk_failure_records_truncation(tmp_path, monkeypatch):
    """Truncation is frequently why the operation failed — keep the evidence
    on the FAILED row, alongside the retained journal."""
    rag = await _build_rag(tmp_path)
    try:
        _truncating_extraction(rag, monkeypatch, then_fail=True)
        with pytest.raises(Exception, match="extraction exploded"):
            await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.FAILED.value
        assert _journal(row) is not None, "the recovery journal must survive"
        summary = (row.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert summary is not None, (
            "the operation truncated but the failure path left no record"
        )
        assert summary["stages"] == {"initial": 1}
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_patch_truncation_merges_with_the_base_documents_record(
    tmp_path, monkeypatch
):
    """Codex review (PR #3607): a patch ADDS to the document, so its tally
    must combine with the base run's record, not overwrite it — the base
    run's truncated objects are still in the graph."""
    rag = await _build_rag(tmp_path)
    try:
        _truncating_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        summary = (row.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert summary["events"] == 2, "the patch overwrote the base run's count"
        assert summary["affected"] == 2
        assert summary["stages"] == {"initial": 2}
        assert summary["samples"] == [
            _chunk_id("doc-1", "alice is here"),
            _chunk_id("doc-1", "bob is there"),
        ]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_a_clean_patch_leaves_the_base_documents_record_standing(
    tmp_path, monkeypatch
):
    rag = await _build_rag(tmp_path)
    try:
        _truncating_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        base_summary = (
            (await rag.doc_status.get_by_id("doc-1")).get("metadata") or {}
        )[LLM_TRUNCATION_METADATA_KEY]

        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        summary = (row.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert summary == base_summary, (
            "a clean patch must not disturb the base run's truncation record"
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_rollback_drops_a_failed_patchs_truncation_from_a_clean_base(
    tmp_path, monkeypatch
):
    """Codex review (PR #3607): the rollback restore copies the FAILED row,
    whose metadata carries the dead attempt's tally — describing extractions
    the rollback just purged. A clean base must come back clean."""
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        _truncating_extraction(rag, monkeypatch, then_fail=True)
        with pytest.raises(Exception, match="extraction exploded"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")
        failed_row = await rag.doc_status.get_by_id("doc-1")
        assert LLM_TRUNCATION_METADATA_KEY in (failed_row.get("metadata") or {}), (
            "precondition: the FAILED row carries the attempt's stamp"
        )

        result = await rag.arollback_failed_custom_chunk_patches()
        assert result["rolled_back_count"] == 1

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert LLM_TRUNCATION_METADATA_KEY not in (row.get("metadata") or {}), (
            "rolled-back content must not leave a truncation record behind"
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_rollback_restores_the_base_documents_truncation_record(
    tmp_path, monkeypatch
):
    """A truncated base rolled back from a truncating patch keeps exactly its
    own record — neither blanked nor inflated by the dead attempt's counts."""
    rag = await _build_rag(tmp_path)
    try:
        _truncating_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        base_summary = (
            (await rag.doc_status.get_by_id("doc-1")).get("metadata") or {}
        )[LLM_TRUNCATION_METADATA_KEY]

        _truncating_extraction(rag, monkeypatch, then_fail=True)
        with pytest.raises(Exception, match="extraction exploded"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")
        failed_summary = (
            (await rag.doc_status.get_by_id("doc-1")).get("metadata") or {}
        )[LLM_TRUNCATION_METADATA_KEY]
        assert failed_summary["events"] == 2, (
            "precondition: the FAILED row carries base + attempt merged"
        )

        result = await rag.arollback_failed_custom_chunk_patches()
        assert result["rolled_back_count"] == 1

        row = await rag.doc_status.get_by_id("doc-1")
        summary = (row.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert summary == base_summary
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_summary_truncation_is_journaled_before_the_graph_write(
    tmp_path, monkeypatch
):
    """Codex review (PR #3607): the custom-chunk resume never purges a failed
    attempt's graph mutations, so a truncated summary that reaches the graph
    must already be journaled — a FAILED-transition stamp alone loses the
    event on a hard crash. Intercepts the graph upsert to pin the ordering:
    by the time the object carrying the truncated summary lands, the durable
    journal already names the summary stage."""
    rag = await _build_rag(tmp_path, force_llm_summary_on_merge=3)
    try:

        async def fake_extract(chunks, *args, **kwargs):
            # Three distinct descriptions force the LLM summary path.
            return [
                (
                    {
                        "ALICE": [
                            {
                                "entity_name": "ALICE",
                                "entity_type": "person",
                                "description": f"ALICE description {i}",
                                "source_id": chunk_id,
                                "file_path": "custom",
                                "timestamp": i,
                            }
                            for i in range(3)
                        ]
                    },
                    {},
                )
                for chunk_id in chunks
            ]

        monkeypatch.setattr(rag, "_process_extract_entities", fake_extract)

        async def truncated_summary_llm(*args, **kwargs):
            return TruncatedResponse("partial summary"), 0

        monkeypatch.setattr(
            operate_module, "use_llm_func_with_cache", truncated_summary_llm
        )

        captured: dict[str, object] = {}
        orig_upsert_node = rag.chunk_entity_relation_graph.upsert_node

        async def observing_upsert_node(node_id, node_data):
            if node_id == "ALICE" and "journal" not in captured:
                row = await rag.doc_status.get_by_id("doc-1")
                captured["journal"] = (_journal(row) or {}).get(
                    "operation_llm_truncation"
                )
            return await orig_upsert_node(node_id, node_data)

        monkeypatch.setattr(
            rag.chunk_entity_relation_graph, "upsert_node", observing_upsert_node
        )

        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        assert "journal" in captured, "precondition: the merge never upserted ALICE"
        durable = captured["journal"]
        assert durable is not None and "summary" in durable.get("stages", {}), (
            "the truncated summary reached the graph before the journal knew "
            "about it: a hard crash at that point would strand truncated "
            "output in the graph with no durable record"
        )

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        summary = (row.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert summary["stages"] == {"summary": 1}
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("store", "patch"),
    [
        ("entity_chunks", False),
        ("text_chunks", False),
        ("full_docs", False),
        ("full_docs", True),
        ("full_entities", True),
    ],
    ids=[
        "entity_chunks",
        "text_chunks",
        "full_docs-create",
        "full_docs-rewrite",
        "full_entities-union",
    ],
)
async def test_retained_tracking_write_fails_the_operation_and_resume_commits(
    tmp_path, monkeypatch, store, patch
):
    """A tracking write the commit kept after a transient failure would land
    after ``busy`` is released, over a newer commit: the operation fails with
    its journal kept and takes the discard path, and the same call resumes.

    ``text_chunks``: the chunk rows themselves. ``full_docs-create``: the
    row a create writes. ``full_docs-rewrite``: the row a patch rewrites
    after the commit flush, so it is reported retained only from that write
    on. ``full_entities-union``: the anchor union a patch commit (and a
    rollback keeping a merge) writes right before clearing the journal.
    """
    from lightrag.exceptions import IndexFlushError

    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        if patch:
            await rag.ainsert_custom_chunks("fresh doc", ["bob base"], doc_id="doc-7")
        storage = getattr(rag, store)
        monkeypatch.setattr(
            type(storage), "buffers_writes_per_process", True, raising=False
        )
        monkeypatch.setattr(
            lightrag_module, "_TRACKING_RETAINED_FLUSH_BACKOFF_SECONDS", 0
        )
        retained = [not patch]

        async def has_retained_writes():
            return retained[0]

        monkeypatch.setattr(storage, "has_retained_writes", has_retained_writes)
        if patch:
            orig_upsert = storage.upsert
            rewrites: list[bool] = []

            async def arming_upsert(data):
                if not rewrites:
                    rewrites.append(True)
                    retained[0] = True
                return await orig_upsert(data)

            monkeypatch.setattr(storage, "upsert", arming_upsert)
        discards: list[bool] = []
        orig_discard = rag._discard_pending_index_ops

        async def spy_discard(*args, **kwargs):
            discards.append(True)
            return await orig_discard(*args, **kwargs)

        monkeypatch.setattr(rag, "_discard_pending_index_ops", spy_discard)

        with pytest.raises(IndexFlushError, match="not made durable"):
            await rag.ainsert_custom_chunks(
                "fresh doc", ["alice is here"], doc_id="doc-7"
            )
        row = await rag.doc_status.get_by_id("doc-7")
        assert _status_text(row) == DocStatus.FAILED.value
        assert _journal(row) is not None
        assert discards == [True]

        retained[0] = False
        if store == "entity_chunks":
            # A create journaled by an older build described full_text.
            await rag.doc_status.upsert(
                {"doc-7": {**row, "content_hash": compute_text_content_hash("x")}}
            )
        await rag.ainsert_custom_chunks("fresh doc", ["alice is here"], doc_id="doc-7")
        row = await rag.doc_status.get_by_id("doc-7")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert _journal(row) is None
        if store == "entity_chunks":
            assert row["content_hash"] == compute_text_content_hash("alice is here")
        if store == "full_docs":
            assert (await rag.full_docs.get_by_id("doc-7"))["content"] == (
                _joined("bob base", "alice is here") if patch else "alice is here"
            )
    finally:
        await rag.finalize_storages()


# ---------------------------------------------------------------------------
# Self-describing custom-chunk documents (issue #3873, items 1 and 2)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("parse_format", ["raw", None])
async def test_patch_refused_for_documents_not_created_by_custom_chunks(
    tmp_path, monkeypatch, parse_format
):
    """Only full_docs rows marked custom_chunks accept a patch (#3873 item 1).

    Not a case of test_patch_rejected_on_non_processed_document: that one
    refuses on doc_status, while these documents are PROCESSED and are
    refused on their full_docs provenance.
    """
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        # Turn the base into a pipeline-ingested (or legacy, unmarked) row.
        full_doc = await rag.full_docs.get_by_id("doc-1")
        legacy = {"content": "base", "file_path": full_doc["file_path"]}
        if parse_format is not None:
            legacy["parse_format"] = parse_format
        await rag.full_docs.upsert({"doc-1": legacy})
        row_before = await rag.doc_status.get_by_id("doc-1")

        with pytest.raises(RuntimeError, match="not created by ainsert_custom_chunks"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert _journal(row) is None, "refused before any journal is written"
        assert row["chunks_list"] == row_before["chunks_list"]
        assert (
            await rag.text_chunks.get_by_id(_chunk_id("doc-1", "bob is there")) is None
        )
        assert (await rag.full_docs.get_by_id("doc-1"))["content"] == "base"

        from lightrag.kg.shared_storage import get_namespace_data

        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        assert pipeline_status.get("busy") is False
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_chunk_containing_the_separator_is_rejected():
    """Chunk text containing the reserved separator is refused at ingress,
    before the mode is resolved or any storage is touched: the instance here
    has no storages, tokenizer or configuration, so a check that ran any
    later would fail with AttributeError instead.

    Not a case of test_oversized_custom_chunk_rejected_before_journal: its
    parameters drive the token-limit check, which needs a tokenizer.
    """
    rag = LightRAG.__new__(LightRAG)
    with pytest.raises(ValueError, match="reserved separator"):
        await rag.ainsert_custom_chunks(
            "base",
            ["bob is there", f"carol{CUSTOM_CHUNK_SEPARATOR}dave"],
            doc_id="doc-1",
        )


def _fail_processed_status_once(rag, monkeypatch):
    """Fail the commit's PROCESSED write once, after full_docs was appended."""
    calls = {"n": 0}
    original = rag._upsert_custom_chunk_status

    async def failing(doc_key, status, **kwargs):
        if status == DocStatus.PROCESSED and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("commit boom")
        return await original(doc_key, status, **kwargs)

    monkeypatch.setattr(rag, "_upsert_custom_chunk_status", failing)


@pytest.mark.asyncio
async def test_commit_failure_after_full_docs_append_resumes_without_duplicates(
    tmp_path, monkeypatch
):
    """A resume after the commit's full_docs write lands rewrites, not appends.

    test_failed_patch_keeps_journal_pipeline_skips_and_resume_commits fails
    in the merge, before full_docs is written, so it cannot reach this state.
    """
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")

        _fail_processed_status_once(rag, monkeypatch)
        with pytest.raises(RuntimeError, match="commit boom"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")
        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.FAILED.value
        assert _journal(row) is not None
        expected = _joined("alice is here", "bob is there")
        assert (await rag.full_docs.get_by_id("doc-1"))["content"] == expected

        await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")
        assert (await rag.full_docs.get_by_id("doc-1"))["content"] == expected
        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert row["content_hash"] == compute_text_content_hash(expected)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize("strip_retained", [False, True], ids=["landed", "retained"])
async def test_rollback_strips_a_failed_patchs_chunks_from_full_docs(
    tmp_path, monkeypatch, strip_retained
):
    """Scan rollback removes an appended-but-uncommitted patch from full_docs.

    test_rollback_restores_exact_pre_patch_state fails in the merge, where
    full_docs was never appended to, so the strip would be a no-op there.
    ``retained``: a stripped row the flush kept buffered fails the rollback
    with the journal kept, and the next rollback finishes it.
    """
    rag = await _build_rag(tmp_path)
    try:
        _fake_extraction(rag, monkeypatch)
        await rag.ainsert_custom_chunks("base", ["alice is here"], doc_id="doc-1")
        base_row = await rag.doc_status.get_by_id("doc-1")

        _fail_processed_status_once(rag, monkeypatch)
        with pytest.raises(RuntimeError, match="commit boom"):
            await rag.ainsert_custom_chunks("base", ["bob is there"], doc_id="doc-1")

        if strip_retained:
            monkeypatch.setattr(
                type(rag.full_docs), "buffers_writes_per_process", True, raising=False
            )
            monkeypatch.setattr(
                lightrag_module, "_TRACKING_RETAINED_FLUSH_BACKOFF_SECONDS", 0
            )
            retained = [True]

            async def has_retained_writes():
                return retained[0]

            monkeypatch.setattr(
                rag.full_docs, "has_retained_writes", has_retained_writes
            )
            result = await rag.arollback_failed_custom_chunk_patches()
            assert (result["rolled_back_count"], result["failed_count"]) == (0, 1)
            assert _journal(await rag.doc_status.get_by_id("doc-1")) is not None
            retained[0] = False
            # The retry must write the row again, not trust the copy the failed
            # attempt left (in a buffer it would be served back as stripped).
            writes: list[dict] = []
            orig_upsert = rag.full_docs.upsert

            async def spy_upsert(data):
                writes.append(data)
                return await orig_upsert(data)

            monkeypatch.setattr(rag.full_docs, "upsert", spy_upsert)

        result = await rag.arollback_failed_custom_chunk_patches()
        assert result["rolled_back_count"] == 1
        if strip_retained:
            assert [list(w) for w in writes] == [["doc-1"]]

        full_doc = await rag.full_docs.get_by_id("doc-1")
        assert full_doc["content"] == "alice is here"
        assert full_doc["parse_format"] == FULL_DOCS_FORMAT_CUSTOM_CHUNKS
        assert (
            full_doc["chunk_options"]["fixed_token"]["chunk_token_size"]
            == rag.chunk_token_size
        )
        row = await rag.doc_status.get_by_id("doc-1")
        assert _status_text(row) == DocStatus.PROCESSED.value
        assert _journal(row) is None
        assert row["chunks_list"] == [_chunk_id("doc-1", "alice is here")]
        assert row["content_hash"] == base_row["content_hash"]
        assert row["content_length"] == base_row["content_length"]
    finally:
        await rag.finalize_storages()
