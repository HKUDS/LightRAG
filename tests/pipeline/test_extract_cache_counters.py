"""Per-document extraction cache hit/miss counters (update-cost observability).

A revision of a living document re-extracts only the chunks whose text drifted;
the content-addressed extraction cache serves the unchanged ones. Nothing
per-document says today how many chunks were recomputed: ``statistic_data`` is a
process-global counter, so concurrent documents cannot be told apart. These
tests pin the additive per-document accumulator that follows the
``truncation_tally`` path — the pipeline builds it, ``extract_entities`` threads
it into ``use_llm_func_with_cache``, and the terminal transition stamps
``doc_status.metadata`` — plus the workspace aggregate in ``pipeline_status``.

The counter key is per-attempt: it joins ``_DOC_STATUS_METADATA_ATTEMPT_KEYS``,
so a retry reset drops it and the new attempt rewrites it, never a sum across
attempts. ``_EXTRACTION_CACHE_KEY`` must equal
``lightrag.utils.EXTRACTION_CACHE_METADATA_KEY`` and ``_AGGREGATE_FIELD`` the
``pipeline_status`` field once implemented; on main neither exists, so each
scenario fails on the missing key / parameter / field (red-first).
"""

from __future__ import annotations

import asyncio
from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import get_namespace_data
from lightrag.utils import EmbeddingFunc, Tokenizer

from .conftest import request_failed_retry

pytestmark = pytest.mark.offline

_EXTRACTION_CACHE_KEY = "extraction_cache"
_AGGREGATE_FIELD = "extraction_cache_stats"


class _Characters:
    def encode(self, content: str) -> list[int]:
        return [ord(c) for c in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(c) for c in tokens)


async def _embed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=np.float32)


class _StubLLM:
    """Marker-driven extraction stub; records and rejects unexpected prompts.

    A cache hit never reaches the stub (the cached row answers it), so the
    stub's call log counts misses only. ``on_call`` is an optional async hook
    ``(prompt, marker, history_messages)`` used for concurrency gating and
    failure injection.
    """

    def __init__(self, markers, *, on_call=None):
        self.markers = tuple(markers)
        self.on_call = on_call
        self.unexpected: list[str] = []
        self.gleaning_calls = 0

    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        # The gleaning continue prompt embeds no chunk text; its marker rides
        # in the replayed initial-extraction history instead.
        haystack = prompt
        if history_messages:
            haystack += "\n" + "\n".join(
                m.get("content", "") for m in history_messages
            )
        marker = next((m for m in self.markers if m in haystack), None)
        if marker is None:
            self.unexpected.append(prompt[:120])
            raise AssertionError(f"unexpected LLM prompt: {prompt[:120]!r}")
        if history_messages:
            self.gleaning_calls += 1
        if self.on_call is not None:
            await self.on_call(prompt, marker, history_messages)
        return (
            f"entity<|#|>{marker}<|#|>concept<|#|>Entity {marker} in the corpus\n"
            "<|COMPLETE|>"
        )


def _new_rag(tmp_path, llm_func, **kwargs) -> LightRAG:
    kwargs.setdefault("entity_extract_max_gleaning", 0)
    kwargs.setdefault("max_parallel_insert", 1)
    return LightRAG(
        working_dir=str(tmp_path),
        workspace=f"cache-counters-{uuid4().hex[:8]}",
        llm_model_func=llm_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=8192, func=_embed
        ),
        tokenizer=Tokenizer("characters", _Characters()),
        **kwargs,
    )


async def _ingest(rag: LightRAG, doc_id: str, body: str) -> dict:
    await rag.ainsert(
        body,
        split_by_character="\n\n",
        split_by_character_only=True,
        ids=[doc_id],
        file_paths=[f"{doc_id}.txt"],
    )
    return await rag.doc_status.get_by_id(doc_id)


async def test_single_document_records_attempt_counts(tmp_path):
    """A fresh document recomputes every chunk: zero hits, one miss per chunk."""
    stub = _StubLLM(["SOLO1", "SOLO2"])
    rag = _new_rag(tmp_path, stub)
    await rag.initialize_storages()
    try:
        status = await _ingest(rag, "solo", "SOLO1 paragraph.\n\nSOLO2 paragraph.")
    finally:
        await rag.finalize_storages()

    assert status["status"] == DocStatus.PROCESSED
    assert status["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 0, "misses": 2}
    assert stub.unexpected == []


async def test_revision_hits_unchanged_and_misses_drifted(tmp_path):
    """Deleting with delete_llm_cache=False keeps the rows; re-ingesting a
    revision serves the byte-identical chunks from cache and recomputes only
    the drifted one. Unequal hit/miss counts catch cross-talk or a swap."""
    stub = _StubLLM(["P1", "P2", "P3", "P2X"])
    rag = _new_rag(tmp_path, stub)
    await rag.initialize_storages()
    try:
        v1 = await _ingest(
            rag, "rev-v1", "P1 paragraph.\n\nP2 paragraph.\n\nP3 paragraph."
        )
        assert v1["status"] == DocStatus.PROCESSED
        assert v1["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 0, "misses": 3}

        deleted = await rag.adelete_by_doc_id("rev-v1", delete_llm_cache=False)
        assert deleted.status == "success"

        v2 = await _ingest(
            rag, "rev-v2", "P1 paragraph.\n\nP2X paragraph.\n\nP3 paragraph."
        )
    finally:
        await rag.finalize_storages()

    assert v2["status"] == DocStatus.PROCESSED
    assert v2["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 2, "misses": 1}
    assert stub.unexpected == []


async def test_concurrent_documents_keep_separate_counts(tmp_path):
    """Two documents with different chunk counts overlap in extraction (the
    gate holds each document's first call until both have started). A global
    statistic delta would leak one document's calls into the other."""
    started: set[str] = set()
    both_started = asyncio.Event()
    owners = {"CA1": "a", "CA2": "a", "CB1": "b", "CB2": "b", "CB3": "b"}

    async def _gate(prompt, marker, history):
        doc = owners[marker]
        if doc not in started:
            started.add(doc)
            if len(started) == 2:
                both_started.set()
            else:
                await asyncio.wait_for(both_started.wait(), timeout=10)

    stub = _StubLLM(list(owners), on_call=_gate)
    rag = _new_rag(tmp_path, stub, max_parallel_insert=2)
    await rag.initialize_storages()
    try:
        await rag.ainsert(
            [
                "CA1 paragraph.\n\nCA2 paragraph.",
                "CB1 paragraph.\n\nCB2 paragraph.\n\nCB3 paragraph.",
            ],
            split_by_character="\n\n",
            split_by_character_only=True,
            ids=["conc-a", "conc-b"],
            file_paths=["conc-a.txt", "conc-b.txt"],
        )
        a = await rag.doc_status.get_by_id("conc-a")
        b = await rag.doc_status.get_by_id("conc-b")
    finally:
        await rag.finalize_storages()

    assert started == {"a", "b"}, "both documents must have overlapped"
    assert a["status"] == DocStatus.PROCESSED
    assert b["status"] == DocStatus.PROCESSED
    assert a["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 0, "misses": 2}
    assert b["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 0, "misses": 3}
    assert stub.unexpected == []


async def test_retry_records_only_the_latest_attempt(tmp_path):
    """Attempt 1 caches the initial extraction then fails in gleaning; the
    retry hits that cached initial and recomputes only gleaning. The final
    record is the latest attempt's, not a sum (1+3) nor the stale first (0+2)."""
    attempt = {"n": 1}

    async def _hook(prompt, marker, history):
        if history and attempt["n"] == 1:
            raise RuntimeError("gleaning boom")

    stub = _StubLLM(["RT1"], on_call=_hook)
    rag = _new_rag(tmp_path, stub, entity_extract_max_gleaning=1)
    await rag.initialize_storages()
    try:
        failed = await _ingest(rag, "retry-doc", "RT1 paragraph.")
        assert failed["status"] == DocStatus.FAILED
        assert failed["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 0, "misses": 2}

        attempt["n"] = 2
        await request_failed_retry(rag)
        await rag.apipeline_process_enqueue_documents()
        retried = await rag.doc_status.get_by_id("retry-doc")
    finally:
        await rag.finalize_storages()

    assert retried["status"] == DocStatus.PROCESSED
    assert retried["metadata"][_EXTRACTION_CACHE_KEY] == {"hits": 1, "misses": 1}
    assert stub.gleaning_calls == 2, "both attempts must have reached gleaning"
    assert stub.unexpected == []


def test_counter_key_is_per_attempt():
    """The key joins ATTEMPT_KEYS only: a transition does not carry it and a
    reset to PENDING drops it, so a retry starts from a clean slate. Seeded
    unequal counts prove the drop is the key's, not a blanking of everything."""
    from lightrag.utils_pipeline import (
        _DOC_STATUS_METADATA_ATTEMPT_KEYS,
        _DOC_STATUS_METADATA_CARRY_OVER_KEYS,
        _DOC_STATUS_METADATA_DIRECTIVE_KEYS,
        _DOC_STATUS_METADATA_OBSERVATION_KEYS,
        doc_status_reset_metadata,
        doc_status_transition_metadata,
    )

    assert _EXTRACTION_CACHE_KEY in _DOC_STATUS_METADATA_ATTEMPT_KEYS
    assert _EXTRACTION_CACHE_KEY not in _DOC_STATUS_METADATA_CARRY_OVER_KEYS
    assert _EXTRACTION_CACHE_KEY not in _DOC_STATUS_METADATA_DIRECTIVE_KEYS
    assert _EXTRACTION_CACHE_KEY not in _DOC_STATUS_METADATA_OBSERVATION_KEYS

    status_doc = {
        "metadata": {
            _EXTRACTION_CACHE_KEY: {"hits": 5, "misses": 7},
            "process_options": "F",
        }
    }
    assert _EXTRACTION_CACHE_KEY not in doc_status_transition_metadata(status_doc)
    reset = doc_status_reset_metadata(status_doc)
    assert _EXTRACTION_CACHE_KEY not in reset
    assert reset["process_options"] == "F"


async def test_workspace_aggregate_sums_document_counts(tmp_path):
    """The workspace aggregate accumulates across documents AND batches: a
    shared chunk contributes a hit, the two fresh chunks misses. Non-zero,
    unequal totals catch a misses-only or last-document-only aggregate."""
    stub = _StubLLM(["AG1", "AG2"])
    rag = _new_rag(tmp_path, stub)
    await rag.initialize_storages()
    try:
        await _ingest(rag, "agg-x", "AG1 paragraph.")
        await _ingest(rag, "agg-y", "AG1 paragraph.\n\nAG2 paragraph.")
        status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
    finally:
        await rag.finalize_storages()

    assert status[_AGGREGATE_FIELD] == {"hits": 1, "misses": 2}
    assert stub.unexpected == []
