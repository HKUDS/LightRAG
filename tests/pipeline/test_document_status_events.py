"""Document status listeners: every final status the pipeline writes is announced once.

The listener machinery is asynchronous (one queue and one worker per listener),
so these tests cooperate with the worker tasks rather than asserting inline:
``_settle`` yields until the expected events have been delivered.
"""

import asyncio
import threading
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from lightrag.base import DocProcessingStatus, DocStatus
from lightrag.document_events import (
    DOCUMENT_FAILED,
    DOCUMENT_PROCESSED,
    DocumentStatusEvent,
)
from lightrag.kg.shared_storage import get_namespace_data
from lightrag.lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id

pytestmark = pytest.mark.offline


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _embed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


async def _llm(*args, **kwargs) -> str:
    return ""


def _chunking(tokenizer, content, split_by_character, split_only, overlap, size):
    if "boom" in content:
        raise RuntimeError("chunking fail sentinel")
    return [
        {"tokens": 1, "content": f"{content}::c{i}", "chunk_order_index": i}
        for i in range(2)
    ]


@pytest.fixture
async def rag(tmp_path):
    instance = LightRAG(
        working_dir=str(tmp_path / "events"),
        workspace=f"events_{uuid4().hex[:8]}",
        llm_model_func=_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=_embed),
        tokenizer=Tokenizer("test-tokenizer", _CharTokenizer()),
        chunking_func=_chunking,
        max_parallel_insert=1,
    )
    await instance.initialize_storages()
    try:
        yield instance
    finally:
        await instance.finalize_storages()


async def _settle(predicate, iterations: int = 20000) -> None:
    """Yield cooperatively until ``predicate`` holds (no real-time sleep)."""
    for _ in range(iterations):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("expected document status events were not delivered")


async def test_pipeline_announces_processed_failed_and_duplicate_documents(rag):
    """Covers the worker PROCESSED / FAILED transitions and the enqueue-time
    duplicate record, with an async listener and a raising one."""
    events: list[DocumentStatusEvent] = []

    class _AsyncSink:
        # Holds a lock, like the server's webhook dispatcher: the listener
        # must never be deep-copied with the LightRAG configuration.
        def __init__(self):
            self.lock = threading.Lock()

        async def __call__(self, event):
            events.append(event)

    async def broken_listener(event):
        raise RuntimeError("listener sentinel")

    rag.add_document_status_listener(broken_listener)
    rag.add_document_status_listener(_AsyncSink())

    track_id = await rag.apipeline_enqueue_documents(
        input=["good document", "boom document"], file_paths=["good.txt", "bad.txt"]
    )
    await rag.apipeline_process_enqueue_documents()
    await _settle(lambda: len(events) == 2)

    good_id = compute_mdhash_id("good.txt", prefix="doc-")
    bad_id = compute_mdhash_id("bad.txt", prefix="doc-")
    by_id = {event.doc_id: event for event in events}
    assert set(by_id) == {good_id, bad_id}

    good, bad = by_id[good_id], by_id[bad_id]
    # The raising listener did not fail the document it was told about.
    assert (good.type, good.status, good.chunks_count) == (
        DOCUMENT_PROCESSED,
        "processed",
        2,
    )
    assert (bad.type, bad.status) == (DOCUMENT_FAILED, "failed")
    assert "chunking fail sentinel" in bad.error_msg
    for event, file_path in ((good, "good.txt"), (bad, "bad.txt")):
        assert event.track_id == track_id
        assert event.file_path == file_path
        assert event.workspace == rag.workspace
        stored = await rag.doc_status.get_by_id(event.doc_id)
        assert stored["status"] == event.status
        assert stored["updated_at"] == event.updated_at

    events.clear()
    await rag.apipeline_enqueue_documents(
        input="good document again", file_paths="good.txt", track_id="dup-track"
    )
    await _settle(lambda: len(events) == 1)
    dup = events[0]
    assert (dup.type, dup.track_id, dup.file_path) == (
        DOCUMENT_FAILED,
        "dup-track",
        "good.txt",
    )
    assert dup.doc_id != good_id
    assert "File name already exists" in dup.error_msg
    assert (await rag.doc_status.get_by_id(dup.doc_id))["status"] == DocStatus.FAILED


async def test_error_documents_are_announced_and_listeners_register_once(rag):
    events: list[DocumentStatusEvent] = []

    async def record(event):
        events.append(event)

    rag.add_document_status_listener(record)
    rag.add_document_status_listener(record)  # duplicate registration: no-op

    await rag.apipeline_enqueue_error_documents(
        [
            {
                "file_path": "broken.pdf",
                "error_description": "File extraction failed",
                "original_error": "bad xref table",
                "file_size": 42,
            }
        ],
        track_id="upload_track",
    )
    await _settle(lambda: len(events) == 1)

    assert (events[0].type, events[0].file_path, events[0].track_id) == (
        DOCUMENT_FAILED,
        "broken.pdf",
        "upload_track",
    )
    assert (events[0].error_msg, events[0].content_length) == ("bad xref table", 42)

    rag.remove_document_status_listener(record)
    rag.remove_document_status_listener(record)  # unknown: no-op
    await rag.apipeline_enqueue_error_documents(
        [{"file_path": "other.pdf", "original_error": "x"}], track_id="t2"
    )
    for _ in range(50):
        await asyncio.sleep(0)
    assert len(events) == 1


@pytest.mark.parametrize(
    "status, owner, expected",
    [
        (DocStatus.PROCESSED, True, ["processed"]),
        (DocStatus.PROCESSING, True, []),  # not a final status
        (DocStatus.FAILED, False, []),  # stale writer: the write is discarded
    ],
)
async def test_status_transition_announces_only_written_final_statuses(
    rag, monkeypatch, status, owner, expected
):
    events: list[DocumentStatusEvent] = []

    async def record(event):
        events.append(event)

    rag.add_document_status_listener(record)

    async def still_owner(ctx):
        return owner

    monkeypatch.setattr(rag, "_still_run_owner", still_owner)
    status_doc = DocProcessingStatus(
        content_summary="s",
        content_length=1,
        file_path="a.txt",
        status=DocStatus.PROCESSING,
        created_at="2026-12-15T00:00:00+00:00",
        updated_at="2026-12-15T00:00:00+00:00",
        track_id="track-a",
    )
    await rag._upsert_doc_status_transition(
        "doc-a", status, status_doc, "a.txt", ctx=SimpleNamespace()
    )
    for _ in range(50):
        await asyncio.sleep(0)

    assert [e.status for e in events] == expected
    stored = await rag.doc_status.get_by_id("doc-a")
    assert (stored is not None) == owner


def test_synchronous_listener_is_refused(rag):
    with pytest.raises(TypeError, match="async"):
        rag.add_document_status_listener(lambda event: None)


async def test_listener_that_never_returns_does_not_stop_the_pipeline(rag):
    started = asyncio.Event()

    async def hang(event):
        started.set()
        await asyncio.Event().wait()

    rag.add_document_status_listener(hang)

    file_paths = [f"doc{i}.txt" for i in range(4)]
    await rag.apipeline_enqueue_documents(
        input=[f"document {i}" for i in range(4)], file_paths=file_paths
    )
    # The pipeline itself must finish even though one listener never returns.
    await asyncio.wait_for(rag.apipeline_process_enqueue_documents(), timeout=30)
    await asyncio.wait_for(started.wait(), timeout=5)

    pipeline_status = await get_namespace_data(
        "pipeline_status", workspace=rag.workspace
    )
    assert pipeline_status["busy"] is False
    for path in file_paths:
        doc_id = compute_mdhash_id(path, prefix="doc-")
        assert (await rag.doc_status.get_by_id(doc_id))["status"] == DocStatus.PROCESSED

    # Bound the shutdown so the hung worker cannot hold the fixture's finalize.
    await rag._shutdown_document_status_listeners(timeout=0.1)
