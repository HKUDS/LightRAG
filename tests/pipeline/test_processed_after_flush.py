"""PROCESSED must be the commit record (issue #3400, Phase 2).

``_process_document`` historically upserted ``doc_status=PROCESSED`` (which
doc-status backends persist immediately) BEFORE ``_insert_done()`` flushed the
graph/vector/chunk stores — so a crash or flush failure in that window left a
durably-PROCESSED document whose data never hit disk.

These tests drive the real pipeline (JSON storages, offline) and assert the
reordered semantics:

- happy path: the PROCESSED upsert happens strictly AFTER the merge-stage
  data flush;
- flush failure: NO PROCESSED write ever reaches doc_status — the document
  goes straight to FAILED.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.exceptions import IndexFlushError, PendingEmbeddingError
from lightrag.utils_pipeline import is_transient_flush_failure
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
    return [{"tokens": 1, "content": f"{content}::chunk1", "chunk_order_index": 0}]


async def _build_rag(tmp_path) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"flushorder-{uuid4().hex[:8]}",
        llm_model_func=_dummy_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_dummy_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        chunking_func=_deterministic_chunking,
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    return rag


def _status_value(status: object) -> str:
    if isinstance(status, DocStatus):
        return status.value
    return str(status).replace("DocStatus.", "").lower()


@pytest.mark.asyncio
async def test_processed_upsert_happens_after_data_flush(tmp_path, monkeypatch):
    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(input="order doc", file_paths="order.txt")
        doc_id = compute_mdhash_id("order.txt", prefix="doc-")

        events: list[str] = []

        orig_insert_done = rag._insert_done

        async def spy_insert_done(*a, **k):
            events.append("insert_done")
            await orig_insert_done(*a, **k)

        monkeypatch.setattr(rag, "_insert_done", spy_insert_done)

        orig_upsert = rag.doc_status.upsert

        async def spy_upsert(data):
            for rec_id, rec in data.items():
                if rec_id == doc_id:
                    events.append(f"status:{_status_value(rec.get('status'))}")
            await orig_upsert(data)

        monkeypatch.setattr(rag.doc_status, "upsert", spy_upsert)

        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        assert _status_value(doc_status["status"]) == "processed"

        processed_idx = events.index("status:processed")
        flush_indexes = [i for i, e in enumerate(events) if e == "insert_done"]
        assert flush_indexes, f"no _insert_done recorded: {events}"
        # The merge-stage flush precedes the PROCESSED commit record.
        assert any(i < processed_idx for i in flush_indexes), (
            f"PROCESSED (at {processed_idx}) was written before any data "
            f"flush: {events}"
        )
    finally:
        await rag.finalize_storages()


def _pending(cause: BaseException, *more: BaseException) -> PendingEmbeddingError:
    """What a vector storage raises when embedding failed and its buffer is
    intact (``BaseVectorStorage._embed_pending_batches``)."""
    error = PendingEmbeddingError(f"embedding failed: {cause}", (cause, *more))
    error.__cause__ = cause
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failures, flushes_expected, message",
    [
        pytest.param(
            {"entities_vdb": lambda: RuntimeError("vdb flush boom")},
            1,
            "vdb flush boom",
            id="permanent-no-retry",
        ),
        pytest.param(
            {"entities_vdb": lambda: _pending(TimeoutError("embed timed out"))},
            4,
            "embed timed out",
            id="transient-exhausted",
        ),
        pytest.param(
            {"entities_vdb": lambda: _pending(RuntimeError("bad api key"))},
            1,
            "bad api key",
            id="embedding-permanent",
        ),
        # One batch of the same storage rejected for good: re-running the
        # flush cannot help, whichever batch failed first.
        pytest.param(
            {
                "entities_vdb": lambda: _pending(
                    TimeoutError("embed timed out"), RuntimeError("bad input")
                )
            },
            1,
            "embed timed out",
            id="embedding-mixed",
        ),
        # A timeout outside embedding (a graph save that reloaded) may have
        # dropped buffered writes: a re-run would succeed over the loss.
        pytest.param(
            {"entities_vdb": lambda: TimeoutError("save timed out")},
            1,
            "save timed out",
            id="transient-not-embedding",
        ),
        pytest.param(
            {
                "entities_vdb": lambda: _pending(TimeoutError("embed timed out")),
                "chunks_vdb": lambda: RuntimeError("bulk item rejected"),
            },
            1,
            None,
            id="sibling-permanent",
        ),
    ],
)
async def test_flush_failure_never_writes_processed(
    tmp_path, monkeypatch, failures, flushes_expected, message
):
    """With the merge-stage flush failing, doc_status must never see a
    PROCESSED write for the document — not even transiently (the old order
    durably wrote PROCESSED first and only later corrected it to FAILED). A
    barrier whose every failure is a transient embedding failure is re-flushed
    in place first, and still fails loud once the retries run out; any other
    barrier is not retried."""
    monkeypatch.setattr(
        "lightrag.lightrag._TRANSIENT_FLUSH_RETRY_DELAYS_SECONDS", (0, 0, 0)
    )
    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(input="fail doc", file_paths="fail.txt")
        doc_id = compute_mdhash_id("fail.txt", prefix="doc-")

        statuses_written: list[str] = []
        orig_upsert = rag.doc_status.upsert

        async def spy_upsert(data):
            for rec_id, rec in data.items():
                if rec_id == doc_id:
                    statuses_written.append(_status_value(rec.get("status")))
            await orig_upsert(data)

        monkeypatch.setattr(rag.doc_status, "upsert", spy_upsert)

        flushes = {name: 0 for name in failures}

        def _failing(name, make_error):
            async def flush_boom():
                flushes[name] += 1
                raise make_error()

            return flush_boom

        for name, make_error in failures.items():
            monkeypatch.setattr(
                getattr(rag, name), "index_done_callback", _failing(name, make_error)
            )

        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        assert _status_value(doc_status["status"]) == "failed"
        assert "processed" not in statuses_written, (
            f"a PROCESSED write reached doc_status despite the flush "
            f"failure: {statuses_written}"
        )
        if message is not None:
            assert message in doc_status["error_msg"]
        assert flushes == {name: flushes_expected for name in failures}
    finally:
        await rag.finalize_storages()


def _retain_tracking(monkeypatch, rag, answers: list[bool]) -> list[int]:
    """Make ``entity_chunks`` report a write its commit kept (the shape of an
    ``OpenSearchKVStorage`` 429) for as many asks as ``answers`` holds, then
    report it landed. Returns the ask counter."""
    monkeypatch.setattr(
        type(rag.entity_chunks), "buffers_writes_per_process", True, raising=False
    )
    monkeypatch.setattr("lightrag.lightrag._TRACKING_RETAINED_FLUSH_BACKOFF_SECONDS", 0)
    asks = [0]

    async def has_retained_writes():
        asks[0] += 1
        return answers.pop(0) if answers else False

    monkeypatch.setattr(rag.entity_chunks, "has_retained_writes", has_retained_writes)
    return asks


@pytest.mark.asyncio
async def test_retained_tracking_write_never_writes_processed(tmp_path, monkeypatch):
    """A tracking write the flush kept would land after ``busy`` is released,
    over a newer commit. The document must fail like a raised flush."""
    from lightrag.lightrag import _TRACKING_RETAINED_FLUSH_RETRIES

    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(input="keep doc", file_paths="keep.txt")
        doc_id = compute_mdhash_id("keep.txt", prefix="doc-")
        asks = _retain_tracking(
            monkeypatch, rag, [True] * (_TRACKING_RETAINED_FLUSH_RETRIES + 1)
        )

        statuses_written: list[str] = []
        orig_upsert = rag.doc_status.upsert

        async def spy_upsert(data):
            for rec_id, rec in data.items():
                if rec_id == doc_id:
                    statuses_written.append(_status_value(rec.get("status")))
            await orig_upsert(data)

        monkeypatch.setattr(rag.doc_status, "upsert", spy_upsert)

        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        assert _status_value(doc_status["status"]) == "failed"
        assert "processed" not in statuses_written, statuses_written
        assert "not made durable" in doc_status["error_msg"]
        assert asks[0] == _TRACKING_RETAINED_FLUSH_RETRIES + 1
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_retained_tracking_write_that_lands_on_reflush_is_processed(
    tmp_path, monkeypatch
):
    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(input="heal doc", file_paths="heal.txt")
        doc_id = compute_mdhash_id("heal.txt", prefix="doc-")
        asks = _retain_tracking(monkeypatch, rag, [True])

        flushes = [0]
        orig_flush = rag.entity_chunks.index_done_callback

        async def counting_flush():
            flushes[0] += 1
            return await orig_flush()

        monkeypatch.setattr(rag.entity_chunks, "index_done_callback", counting_flush)

        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        assert _status_value(doc_status["status"]) == "processed"
        assert asks[0] == 2  # retained, then landed after one re-flush
        assert flushes[0] >= 2  # the document's commit plus the re-flush
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [None, "before-wait", "during-wait"])
async def test_transient_flush_failure_is_reflushed_in_place(
    tmp_path, monkeypatch, cancel
):
    """A transient flush failure (a throttled embedding batch) is re-flushed
    while ``busy`` is held, so the batch is not aborted. A cancellation seen
    before or during the wait stops the retry by raising the flush failure, so
    the batch aborts as a failed flush and its shared buffers are discarded
    (a ``PipelineCancelledException`` would skip that cleanup)."""
    from lightrag.kg.shared_storage import get_namespace_data

    rag = await _build_rag(tmp_path)
    try:
        await rag.apipeline_enqueue_documents(input="heal doc", file_paths="heal.txt")
        doc_id = compute_mdhash_id("heal.txt", prefix="doc-")
        status = await get_namespace_data("pipeline_status", workspace=rag.workspace)

        def request_cancel():
            status["cancellation_requested"] = True

        class _CancelOnRead(tuple):
            """Delays whose read, between the pre-wait check and the wait,
            requests the cancellation."""

            def __getitem__(self, index):
                request_cancel()
                return super().__getitem__(index)

        monkeypatch.setattr(
            "lightrag.lightrag._TRANSIENT_FLUSH_RETRY_DELAYS_SECONDS",
            _CancelOnRead((0.01,) * 3) if cancel == "during-wait" else (0, 0, 0),
        )

        flushes = [0]
        orig_flush = rag.entities_vdb.index_done_callback

        async def flaky_flush():
            flushes[0] += 1
            if flushes[0] == 1:
                if cancel == "before-wait":
                    request_cancel()
                raise _pending(TimeoutError("embed timed out"))
            return await orig_flush()

        monkeypatch.setattr(rag.entities_vdb, "index_done_callback", flaky_flush)

        discards = [0]
        orig_discard = rag._discard_pending_index_ops

        async def spy_discard(*args, **kwargs):
            discards[0] += 1
            return await orig_discard(*args, **kwargs)

        monkeypatch.setattr(rag, "_discard_pending_index_ops", spy_discard)

        await rag.apipeline_process_enqueue_documents()

        doc_status = await rag.doc_status.get_by_id(doc_id)
        if cancel:
            assert _status_value(doc_status["status"]) == "failed"
            assert "embed timed out" in doc_status["error_msg"]
            assert flushes[0] == 1
            assert discards[0] >= 1, "a cancelled retry must still discard buffers"
        else:
            assert _status_value(doc_status["status"]) == "processed"
            assert flushes[0] == 2
            assert discards[0] == 0
    finally:
        await rag.finalize_storages()


class _StatusError(Exception):
    def __init__(self, status_code=None, *, body=None, response_status=None):
        super().__init__(f"status {status_code or response_status}")
        self.status_code = status_code
        self.body = body
        if response_status is not None:
            self.response = type("R", (), {"status_code": response_status})()


class APITimeoutError(Exception):
    """Named like the OpenAI SDK's class; matched by name, not import."""


class _SdkTimeout(APITimeoutError):
    pass


def _chained(outer: BaseException, cause: BaseException) -> BaseException:
    outer.__cause__ = cause
    return outer


@pytest.mark.parametrize(
    "error, transient",
    [
        pytest.param(TimeoutError(), True, id="timeout"),
        pytest.param(ConnectionResetError(), True, id="connection"),
        pytest.param(_SdkTimeout(), True, id="class-name-in-mro"),
        pytest.param(_StatusError(503), True, id="5xx"),
        pytest.param(_StatusError(408), True, id="408"),
        pytest.param(_StatusError(response_status=502), True, id="response-5xx"),
        pytest.param(_StatusError(429), True, id="429-throttle"),
        pytest.param(
            _StatusError(429, body={"type": "insufficient_quota"}),
            False,
            id="429-quota",
        ),
        pytest.param(_StatusError(400), False, id="400"),
        pytest.param(
            _chained(_StatusError(401), TimeoutError()), False, id="status-decides"
        ),
        pytest.param(RuntimeError("count mismatch"), False, id="unknown"),
        pytest.param(
            _chained(
                IndexFlushError("Store", "ns", RuntimeError("x")),
                _chained(RuntimeError("wrapped"), TimeoutError()),
            ),
            True,
            id="cause-chain",
        ),
    ],
)
def test_is_transient_flush_failure(error, transient):
    assert is_transient_flush_failure(error) is transient
