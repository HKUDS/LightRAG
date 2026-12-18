"""Offline tests for the pipeline's internal-abort path (PR #3187).

Two layers:

* Pure helpers — ``_cancellation_label`` / ``_raise_if_cancelled`` /
  ``_cancellation_requested`` — drive the user-cancel vs internal-error
  distinction directly.
* End-to-end — enqueue a real document and drive
  ``apipeline_process_enqueue_documents`` with a storage flush forced to fail,
  asserting the *current* semantics (not idealized ones, per review):
    - the doc that triggers the flush error is FAILED with ``str(IndexFlushError)``
      and a "Merging stage failed" status message (NOT a cancellation label);
    - the finally cleanup surfaces an actionable "Pipeline halted on internal
      storage error" message (and makes it latest_message) on the normal break
      exit path, not just the generic "stopped" line;
    - ``_discard_pending_index_ops`` is the observable internal-abort signal;
    - the post-merge / pre-PROCESSED cancellation guard prevents an in-flight
      sibling document from being mis-marked PROCESSED (deterministic injection
      via a ``merge_nodes_and_edges`` wrapper, not a parallelism race);
    - ``_process_worker`` survives an unhandled per-doc error without wedging
      ``q_process.join()``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np
import pytest

import lightrag.pipeline as pipeline_module
from lightrag import LightRAG
from lightrag.base import DocProcessingStatus, DocStatus
from lightrag.exceptions import PipelineCancelledException
from lightrag.kg.shared_storage import (
    get_namespace_data,
    get_namespace_lock,
    get_pipeline_ingress,
)
from lightrag.pipeline import _BatchRunContext
from lightrag.parser.registry import parser_specs_snapshot
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id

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
    return [
        {"tokens": 1, "content": f"{content}::chunk1", "chunk_order_index": 0},
        {"tokens": 1, "content": f"{content}::chunk2", "chunk_order_index": 1},
    ]


def _status_to_text(status: object) -> str:
    if isinstance(status, DocStatus):
        return status.value
    return str(status).replace("DocStatus.", "").lower()


async def _build_rag(tmp_path, *, max_parallel_insert: int = 1) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"abort-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        chunking_func=_deterministic_chunking,
        max_parallel_insert=max_parallel_insert,
    )
    await rag.initialize_storages()
    return rag


def _make_status_doc(doc_id: str) -> DocProcessingStatus:
    now = datetime.now(timezone.utc).isoformat()
    return DocProcessingStatus(
        content_summary=f"summary-{doc_id}",
        content_length=10,
        file_path=f"{doc_id}.txt",
        status=DocStatus.PENDING,
        created_at=now,
        updated_at=now,
        track_id=None,
        content_hash=f"hash-{doc_id}",
    )


# ===========================================================================
# Pure helpers
# ===========================================================================


@pytest.mark.asyncio
async def test_cancellation_label_internal_without_detail(tmp_path):
    rag = await _build_rag(tmp_path)
    try:
        status = {"cancellation_reason": "internal_error", "cancellation_detail": None}
        assert rag._cancellation_label(status) == (
            "Cancelled by internal error: unknown"
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_raise_if_cancelled(tmp_path):
    rag = await _build_rag(tmp_path)
    try:
        lock = asyncio.Lock()
        # Not requested -> no raise.
        await rag._raise_if_cancelled({"cancellation_requested": False}, lock)
        # Requested -> PipelineCancelledException.
        with pytest.raises(PipelineCancelledException):
            await rag._raise_if_cancelled({"cancellation_requested": True}, lock)
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_cancellation_requested_returns_bool(tmp_path):
    rag = await _build_rag(tmp_path)
    try:
        lock = asyncio.Lock()
        assert await rag._cancellation_requested({}, lock) is False
        assert (
            await rag._cancellation_requested({"cancellation_requested": True}, lock)
            is True
        )
    finally:
        await rag.finalize_storages()


# ===========================================================================
# e2e — IndexFlushError aborts the batch
# ===========================================================================


def _fail_flush(monkeypatch, storage):
    """Force a storage's index_done_callback to raise (simulating a flush
    failure) so _insert_done wraps it in IndexFlushError."""

    async def boom():
        raise RuntimeError("vdb flush boom")

    monkeypatch.setattr(storage, "index_done_callback", boom)


@pytest.mark.asyncio
async def test_index_flush_error_marks_failed_with_real_semantics(
    tmp_path, monkeypatch
):
    rag = await _build_rag(tmp_path)
    try:
        content = "internal abort document"
        file_path = "abort.txt"
        doc_id = compute_mdhash_id(file_path, prefix="doc-")
        await rag.apipeline_enqueue_documents(input=content, file_paths=file_path)

        _fail_flush(monkeypatch, rag.chunks_vdb)
        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        assert doc_status is not None
        assert _status_to_text(doc_status["status"]) == "failed"
        # The triggering doc records str(IndexFlushError) — NOT a cancel label
        # (it goes through _finalize_doc_failure's non-cancel branch).
        assert "index flush failed" in doc_status["error_msg"]
        assert "Cancelled by internal error" not in doc_status["error_msg"]

        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        history = "\n".join(pipeline_status.get("history_messages", []))
        assert "Merging stage failed in document" in history
        # The finally cleanup surfaces the actionable halt reason on the
        # normal break exit path (not just the generic "stopped" line), and
        # makes it the latest_message so it is what the user sees.
        assert "Pipeline halted on internal storage error" in history
        assert "Pipeline halted on internal storage error" in pipeline_status.get(
            "latest_message", ""
        )
        # Cancellation flags are reset by the finally block on the way out.
        assert pipeline_status.get("cancellation_requested") is False
        assert pipeline_status.get("cancellation_reason") is None
        assert pipeline_status.get("cancellation_detail") is None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_run_pipeline_batch_discards_pending_on_internal_abort(
    tmp_path, monkeypatch
):
    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(
            input="discard document", file_paths="discard.txt"
        )
        _fail_flush(monkeypatch, rag.chunks_vdb)

        discard_calls = 0
        orig_discard = rag._discard_pending_index_ops

        async def spy_discard(*, skip_enqueue_owned=True):
            nonlocal discard_calls
            discard_calls += 1
            await orig_discard(skip_enqueue_owned=skip_enqueue_owned)

        monkeypatch.setattr(rag, "_discard_pending_index_ops", spy_discard)

        await rag.apipeline_process_enqueue_documents()

        # _run_pipeline_batch discards the shared buffers once on internal abort.
        assert discard_calls >= 1
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_cascade_guard_prevents_processed_after_sibling_abort(
    tmp_path, monkeypatch
):
    """The post-merge / pre-PROCESSED guard ([pipeline.py] _raise_if_cancelled)
    bails a doc out as cancelled when a sibling already aborted — so it is NOT
    mis-marked PROCESSED and _insert_done is NOT re-run on the torn-down buffer.

    Deterministic injection: wrap merge_nodes_and_edges so the abort flag is
    flipped right after merge completes (i.e. between the two guards), then
    assert the guard fires.
    """
    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(
            input="cascade document", file_paths="cascade.txt"
        )
        doc_id = compute_mdhash_id("cascade.txt", prefix="doc-")

        orig_merge = pipeline_module.merge_nodes_and_edges

        async def merge_then_abort(**kwargs):
            result = await orig_merge(**kwargs)
            status = kwargs["pipeline_status"]
            lock = kwargs["pipeline_status_lock"]
            async with lock:
                status["cancellation_requested"] = True
                status["cancellation_reason"] = "internal_error"
                status["cancellation_detail"] = "sibling abort"
            return result

        monkeypatch.setattr(pipeline_module, "merge_nodes_and_edges", merge_then_abort)

        insert_done_calls = 0
        orig_insert_done = rag._insert_done

        async def spy_insert_done(*a, **k):
            nonlocal insert_done_calls
            insert_done_calls += 1
            await orig_insert_done(*a, **k)

        monkeypatch.setattr(rag, "_insert_done", spy_insert_done)

        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        assert _status_to_text(doc_status["status"]) == "failed"
        # The guard fired BEFORE the PROCESSED transition + _insert_done.
        assert insert_done_calls == 0

        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        history = "\n".join(pipeline_status.get("history_messages", []))
        assert "Cancelled by internal error" in history
    finally:
        await rag.finalize_storages()


# ===========================================================================
# _process_worker resilience
# ===========================================================================


async def _make_ctx(rag: LightRAG) -> tuple[_BatchRunContext, dict, Any]:
    pipeline_status = await get_namespace_data(
        "pipeline_status", workspace=rag.workspace
    )
    pipeline_status_lock = get_namespace_lock(
        "pipeline_status", workspace=rag.workspace
    )
    pipeline_status.clear()
    pipeline_status.update(
        {
            "busy": True,
            "history_messages": [],
            "latest_message": "",
            "cancellation_requested": False,
            "cancellation_reason": None,
            "cancellation_detail": None,
        }
    )
    ctx = _BatchRunContext(
        pipeline_status=pipeline_status,
        pipeline_status_lock=pipeline_status_lock,
        semaphore=asyncio.Semaphore(2),
        total_files=1,
        parse_queues={
            "native": asyncio.Queue(),
            "mineru": asyncio.Queue(),
            "docling": asyncio.Queue(),
        },
        parser_specs=parser_specs_snapshot(),
        q_analyze=asyncio.Queue(),
        q_process=asyncio.Queue(),
    )
    return ctx, pipeline_status, pipeline_status_lock


@pytest.mark.asyncio
async def test_process_worker_survives_unhandled_error(tmp_path, monkeypatch):
    rag = await _build_rag(tmp_path)
    try:
        ctx, status, _ = await _make_ctx(rag)

        async def boom(**kwargs):
            raise RuntimeError("worker boom")

        monkeypatch.setattr(rag, "process_single_document", boom)
        await ctx.q_process.put(("doc-1", _make_status_doc("doc-1"), {}))

        worker = asyncio.create_task(rag._process_worker(ctx))
        try:
            # join() returning proves the worker did NOT die — it drained the
            # item (task_done) instead of hanging the queue forever.
            await asyncio.wait_for(ctx.q_process.join(), timeout=2.0)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

        assert status["cancellation_requested"] is True
        assert status["cancellation_reason"] == "internal_error"
        assert "process worker unhandled error" in status["cancellation_detail"]
    finally:
        await rag.finalize_storages()


# ===========================================================================
# doc_status error_msg reflects the real cancel cause (internal vs user)
# ===========================================================================


@pytest.mark.asyncio
async def test_finalize_doc_failure_labels_internal_error_in_doc_status(tmp_path):
    """A doc cancelled mid-merge because of an INTERNAL-error abort must record
    'Cancelled by internal error: <detail>' in doc_status — not the generic
    'User cancelled' string hardcoded in the merge-stage cancel exception."""
    rag = await _build_rag(tmp_path)
    try:
        doc_id = "doc-internal"
        status_doc = _make_status_doc(doc_id)
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=rag.workspace
        )
        pipeline_status["history_messages"] = []
        pipeline_status["cancellation_reason"] = "internal_error"
        pipeline_status["cancellation_detail"] = "RedisKVStorage[full_docs]: boom"

        # run_owner_token stays None: this unit test drives the helper outside a
        # reservation, so the owner check is a no-op (see _still_run_owner).
        ctx = _BatchRunContext(
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            semaphore=asyncio.Semaphore(1),
            total_files=10,
            parse_queues={"native": asyncio.Queue()},
            parser_specs=parser_specs_snapshot(),
            q_analyze=asyncio.Queue(),
            q_process=asyncio.Queue(),
        )

        await rag._finalize_doc_failure(
            doc_id=doc_id,
            status_doc=status_doc,
            file_path=f"{doc_id}.txt",
            error=PipelineCancelledException("User cancelled during relation merge"),
            stage_label="merge",
            current_file_number=3,
            total_files=10,
            failed_chunks_snapshot=([], 0),
            pending_tasks=[],
            metadata_extra={},
            ctx=ctx,
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
        )

        row = await rag.doc_status.get_by_id(doc_id)
        assert _status_to_text(row["status"]) == "failed"
        error_msg = row["error_msg"]
        assert error_msg.startswith("Cancelled by internal error:")
        assert "RedisKVStorage[full_docs]: boom" in error_msg
        # Stage granularity from the raw exception is preserved.
        assert "during relation merge" in error_msg
        # The misleading user-cancel wording must be gone.
        assert not error_msg.startswith("User cancelled")
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_finalize_doc_failure_keeps_user_cancel_label(tmp_path):
    """A genuine user cancel (no internal-error reason) still reads as
    'User cancelled during <stage>' in doc_status."""
    rag = await _build_rag(tmp_path)
    try:
        doc_id = "doc-user"
        status_doc = _make_status_doc(doc_id)
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        pipeline_status_lock = get_namespace_lock(
            "pipeline_status", workspace=rag.workspace
        )
        pipeline_status["history_messages"] = []
        pipeline_status["cancellation_reason"] = None
        pipeline_status["cancellation_detail"] = None
        ctx = _BatchRunContext(
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
            semaphore=asyncio.Semaphore(1),
            total_files=10,
            parse_queues={"native": asyncio.Queue()},
            parser_specs=parser_specs_snapshot(),
            q_analyze=asyncio.Queue(),
            q_process=asyncio.Queue(),
        )

        await rag._finalize_doc_failure(
            ctx=ctx,
            doc_id=doc_id,
            status_doc=status_doc,
            file_path=f"{doc_id}.txt",
            error=PipelineCancelledException("User cancelled during relation merge"),
            stage_label="merge",
            current_file_number=1,
            total_files=2,
            failed_chunks_snapshot=([], 0),
            pending_tasks=[],
            metadata_extra={},
            pipeline_status=pipeline_status,
            pipeline_status_lock=pipeline_status_lock,
        )

        row = await rag.doc_status.get_by_id(doc_id)
        assert row["error_msg"] == "User cancelled during relation merge"
    finally:
        await rag.finalize_storages()


# ===========================================================================
# _run_pipeline_batch abnormal exit & teardown discard resilience
# ===========================================================================


@pytest.mark.asyncio
async def test_run_pipeline_batch_unexpected_exception_discards_pending_after_workers_join(
    tmp_path, monkeypatch
):
    """An unexpected exception escaping the batch body must cancel and join
    all workers first, then call ``_discard_pending_index_ops(skip_enqueue_owned=True)``
    while keeping enqueue-owned buffers intact and propagating the exception."""
    rag = await _build_rag(tmp_path)
    try:
        _ctx, pipeline_status, pipeline_status_lock = await _make_ctx(rag)
        doc_id = "doc-unexpected-error"
        status_doc = _make_status_doc(doc_id)
        await rag.full_docs.upsert(
            {doc_id: {"content": "body", "file_path": status_doc.file_path}}
        )
        await rag.doc_status.upsert(
            {
                doc_id: {
                    "status": DocStatus.PENDING.value,
                    "content_summary": status_doc.content_summary,
                    "content_length": status_doc.content_length,
                    "file_path": status_doc.file_path,
                    "created_at": status_doc.created_at,
                    "updated_at": status_doc.updated_at,
                    "track_id": "t",
                }
            }
        )
        await rag.chunks_vdb.upsert(
            {
                "chunk-pending": {
                    "content": "buffered chunk",
                    "full_doc_id": "doc-pending",
                    "file_path": "pending.txt",
                }
            }
        )
        await rag.entities_vdb.upsert(
            {
                "ent-pending": {
                    "content": "Pending\nbuffered entity",
                    "entity_name": "Pending",
                    "source_id": "chunk-pending",
                    "description": "buffered entity",
                    "entity_type": "concept",
                    "file_path": "pending.txt",
                }
            }
        )
        await rag.relationships_vdb.upsert(
            {
                "rel-pending": {
                    "src_id": "PendingA",
                    "tgt_id": "PendingB",
                    "source_id": "chunk-pending",
                    "content": "pending\tPendingA\nPendingB\nbuffered rel",
                    "keywords": "pending",
                    "description": "buffered rel",
                    "weight": 1.0,
                    "file_path": "pending.txt",
                }
            }
        )

        worker_started = asyncio.Event()
        active_workers = 0
        worker_tasks: list[asyncio.Task] = []

        for method_name in ("_parse_worker", "_analyze_worker", "_process_worker"):
            orig_worker = getattr(rag, method_name)

            def _make_worker_spy(orig):
                async def _wrapped(*args, **kwargs):
                    nonlocal active_workers
                    task = asyncio.current_task()
                    if task is not None:
                        worker_tasks.append(task)
                    active_workers += 1
                    worker_started.set()
                    try:
                        return await orig(*args, **kwargs)
                    finally:
                        active_workers -= 1

                return _wrapped

            monkeypatch.setattr(rag, method_name, _make_worker_spy(orig_worker))

        orig_get_by_id = rag.full_docs.get_by_id

        async def _wait_for_worker_then_read(key):
            await asyncio.wait_for(worker_started.wait(), timeout=15.0)
            return await orig_get_by_id(key)

        monkeypatch.setattr(rag.full_docs, "get_by_id", _wait_for_worker_then_read)

        def _boom_resolve(*args, **kwargs):
            raise RuntimeError("unexpected batch boom")

        monkeypatch.setattr(
            pipeline_module, "resolve_stored_document_parser_engine", _boom_resolve
        )

        dropped_storages: set[str] = set()
        for name in (
            "full_docs",
            "doc_status",
            "text_chunks",
            "entity_chunks",
            "relation_chunks",
            "chunks_vdb",
            "entities_vdb",
            "relationships_vdb",
        ):
            storage = getattr(rag, name)
            orig_drop = storage.drop_pending_index_ops

            def _make_drop_spy(storage_name, orig):
                async def _spy():
                    dropped_storages.add(storage_name)
                    return await orig()

                return _spy

            monkeypatch.setattr(
                storage, "drop_pending_index_ops", _make_drop_spy(name, orig_drop)
            )

        discard_calls: list[dict[str, Any]] = []
        orig_discard = rag._discard_pending_index_ops

        async def _spy_discard(*, skip_enqueue_owned: bool = True) -> None:
            discard_calls.append(
                {
                    "skip_enqueue_owned": skip_enqueue_owned,
                    "active_workers": active_workers,
                    "all_workers_done": all(t.done() for t in worker_tasks),
                    "active_run_ctx": getattr(rag, "_active_run_ctx", None),
                }
            )
            await orig_discard(skip_enqueue_owned=skip_enqueue_owned)

        monkeypatch.setattr(rag, "_discard_pending_index_ops", _spy_discard)

        with pytest.raises(RuntimeError, match="unexpected batch boom"):
            await rag._run_pipeline_batch(
                {doc_id: status_doc},
                pipeline_status=pipeline_status,
                pipeline_status_lock=pipeline_status_lock,
                ingress=await get_pipeline_ingress(rag.workspace),
            )

        assert len(worker_tasks) >= 1
        assert discard_calls == [
            {
                "skip_enqueue_owned": True,
                "active_workers": 0,
                "all_workers_done": True,
                "active_run_ctx": None,
            }
        ]
        assert "full_docs" not in dropped_storages
        assert "doc_status" not in dropped_storages
        assert {
            "text_chunks",
            "entity_chunks",
            "relation_chunks",
            "chunks_vdb",
            "entities_vdb",
            "relationships_vdb",
        } <= dropped_storages
        assert rag.chunks_vdb._pending_upserts == {}
        assert rag.entities_vdb._pending_upserts == {}
        assert rag.relationships_vdb._pending_upserts == {}
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_mode", ["unexpected_exception", "external_cancel"])
async def test_run_pipeline_batch_discard_error_logged_without_masking_original_failure(
    tmp_path, monkeypatch, lightrag_log_records, failure_mode
):
    """If ``_discard_pending_index_ops`` itself raises during batch teardown,
    the error must be logged and must not mask the original batch exception or
    external ``asyncio.CancelledError``."""
    rag = await _build_rag(tmp_path)
    try:
        _ctx, pipeline_status, pipeline_status_lock = await _make_ctx(rag)
        doc_id = f"doc-teardown-err-{failure_mode}"
        status_doc = _make_status_doc(doc_id)
        await rag.full_docs.upsert(
            {doc_id: {"content": "body", "file_path": status_doc.file_path}}
        )
        await rag.doc_status.upsert(
            {
                doc_id: {
                    "status": DocStatus.PENDING.value,
                    "content_summary": status_doc.content_summary,
                    "content_length": status_doc.content_length,
                    "file_path": status_doc.file_path,
                    "created_at": status_doc.created_at,
                    "updated_at": status_doc.updated_at,
                    "track_id": "t",
                }
            }
        )

        discard_calls: list[bool] = []

        async def _failing_discard(*, skip_enqueue_owned: bool = True) -> None:
            discard_calls.append(skip_enqueue_owned)
            raise RuntimeError("teardown discard boom")

        monkeypatch.setattr(rag, "_discard_pending_index_ops", _failing_discard)

        if failure_mode == "unexpected_exception":

            def _boom_resolve(*args, **kwargs):
                raise RuntimeError("original batch boom")

            monkeypatch.setattr(
                pipeline_module,
                "resolve_stored_document_parser_engine",
                _boom_resolve,
            )

            with pytest.raises(RuntimeError, match="original batch boom"):
                await rag._run_pipeline_batch(
                    {doc_id: status_doc},
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                    ingress=await get_pipeline_ingress(rag.workspace),
                )
        else:
            parse_started = asyncio.Event()

            class _BlockingParser:
                async def parse(self, parse_ctx):
                    parse_started.set()
                    await asyncio.Future()

            monkeypatch.setattr(
                pipeline_module, "get_parser", lambda *_a, **_k: _BlockingParser()
            )

            batch = asyncio.create_task(
                rag._run_pipeline_batch(
                    {doc_id: status_doc},
                    pipeline_status=pipeline_status,
                    pipeline_status_lock=pipeline_status_lock,
                    ingress=await get_pipeline_ingress(rag.workspace),
                )
            )
            started = asyncio.create_task(parse_started.wait())
            done, _ = await asyncio.wait(
                {started, batch}, timeout=15.0, return_when=asyncio.FIRST_COMPLETED
            )
            if started not in done:
                started.cancel()
                await asyncio.gather(started, return_exceptions=True)
                if batch in done:
                    batch.result()
                    raise AssertionError("batch finished before parser started")
                batch.cancel()
                await asyncio.gather(batch, return_exceptions=True)
                raise AssertionError("parser never started within hang guard")

            batch.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(batch, timeout=15.0)

        assert discard_calls == [True]
        error_messages = [
            rec.getMessage()
            for rec in lightrag_log_records
            if rec.levelno == logging.ERROR
        ]
        assert any(
            "Failed to discard pending index ops after pipeline batch teardown" in msg
            and "teardown discard boom" in msg
            for msg in error_messages
        ), f"Expected teardown discard error log, got: {error_messages!r}"
    finally:
        await rag.finalize_storages()
