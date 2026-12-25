"""``LightRAG.ahealth_check``: concurrent per-storage probes with a timeout.

The instance is built with ``LightRAG.__new__`` and only the attributes the
check reads, so no storage, LLM or embedding is constructed.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from lightrag import LightRAG
from lightrag.base import StorageNameSpace, StoragesStatus
from lightrag.exceptions import StorageNotInitializedError

pytestmark = pytest.mark.offline

_STORAGE_ATTRS = (
    "full_docs",
    "text_chunks",
    "full_entities",
    "full_relations",
    "entity_chunks",
    "relation_chunks",
    "chunk_kg_refs",
    "entities_vdb",
    "relationships_vdb",
    "chunks_vdb",
    "chunk_entity_relation_graph",
    "llm_response_cache",
    "doc_status",
    "configuration_storage",
)


class _Probe:
    """A storage whose ``health_check`` is scripted per test."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0
        self.client = object()

    def health_check_key(self):
        return id(self.client), None

    async def health_check(self, *, timeout):
        self.timeout = timeout
        self.calls += 1
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if self.outcome == "hang":
            await asyncio.sleep(30)
        return self.outcome


class RemoteKV(_Probe):
    pass


class RemoteVector(_Probe):
    """A second storage type on the same client."""


class LocalGraph(_Probe):
    def health_check_key(self):
        return None


def _rag(storages: dict, *, status=StoragesStatus.INITIALIZED, refusal=None):
    rag = LightRAG.__new__(LightRAG)
    rag.workspace = "ws"
    rag._storages_status = status
    rag._startup_refusal = refusal
    for attr in _STORAGE_ATTRS:
        setattr(rag, attr, storages.get(attr))
    return rag


async def test_reports_each_storage_and_runs_probes_concurrently():
    hung = RemoteKV("hang")
    failed = RemoteKV(ConnectionRefusedError("refused at db:5432"))
    sibling = RemoteVector(True)
    sibling.client = failed.client
    rag = _rag(
        {
            "full_docs": RemoteKV(True),
            "chunk_entity_relation_graph": LocalGraph(False),
            "doc_status": RemoteKV(
                StorageNotInitializedError("RemoteKV")  # multi-line message
            ),
            "chunks_vdb": hung,
            "entities_vdb": failed,
            "relationships_vdb": sibling,
        }
    )

    started = time.perf_counter()
    report = await rag.ahealth_check(timeout=0.2)
    elapsed = time.perf_counter() - started

    # One hung probe bounds the whole check, it does not serialize it.
    assert elapsed < 1.0
    assert report["ready"] is False
    assert report["storages_status"] == "initialized"
    assert "reason" not in report
    storages = report["storages"]
    # Storages that are None (not configured) are not listed.
    assert set(storages) == {
        "full_docs",
        "chunk_entity_relation_graph",
        "doc_status",
        "chunks_vdb",
        "entities_vdb",
        "relationships_vdb",
    }
    assert failed.calls == 1
    assert sibling.calls == 0
    assert failed.timeout == 0.2
    assert storages["relationships_vdb"] == {
        **storages["entities_vdb"],
        "backend": "RemoteVector",
    }
    assert storages["full_docs"]["ok"] is True
    assert storages["full_docs"]["probed"] is True
    assert storages["full_docs"]["backend"] == "RemoteKV"
    assert storages["chunk_entity_relation_graph"]["probed"] is False
    assert storages["chunk_entity_relation_graph"]["backend"] == "LocalGraph"
    assert storages["chunks_vdb"] == {
        "backend": "RemoteKV",
        "ok": False,
        "error_type": "TimeoutError",
        "error": "no answer within 0.2s",
        "latency_ms": storages["chunks_vdb"]["latency_ms"],
    }
    assert storages["entities_vdb"]["error_type"] == "ConnectionRefusedError"
    assert storages["entities_vdb"]["error"] == "refused at db:5432"
    # Only the first line of a multi-line message is reported.
    assert storages["doc_status"]["error_type"] == "StorageNotInitializedError"
    assert (
        storages["doc_status"]["error"]
        == "RemoteKV not initialized. Please ensure proper initialization:"
    )
    assert all(entry["latency_ms"] >= 0 for entry in storages.values())


async def test_ready_when_every_probe_succeeds():
    rag = _rag({"full_docs": RemoteKV(True), "chunks_vdb": LocalGraph(False)})

    report = await rag.ahealth_check()

    assert rag.chunks_vdb.calls == 0
    assert report["ready"] is True
    assert all(entry["ok"] for entry in report["storages"].values())


@pytest.mark.parametrize(
    "status, refusal, reason",
    [
        pytest.param(
            StoragesStatus.CREATED,
            None,
            "storages are created, not initialized",
            id="not-initialized",
        ),
        pytest.param(
            StoragesStatus.FINALIZED,
            None,
            "storages are finalized, not initialized",
            id="finalized",
        ),
        pytest.param(
            StoragesStatus.INITIALIZED,
            RuntimeError("embedding baseline mismatch"),
            "startup refused this instance: RuntimeError",
            id="startup-refused",
        ),
    ],
)
async def test_not_ready_without_probing(status, refusal, reason):
    probe = RemoteKV(True)
    rag = _rag({"full_docs": probe}, status=status, refusal=refusal)

    report = await rag.ahealth_check()

    assert report == {
        "ready": False,
        "storages_status": status.value,
        "storages": {},
        "reason": reason,
    }
    assert probe.calls == 0


@pytest.mark.parametrize("timeout", [0, -1.0])
async def test_rejects_non_positive_timeout(timeout):
    with pytest.raises(ValueError, match="timeout must be positive"):
        await _rag({}).ahealth_check(timeout=timeout)


async def test_base_default_reports_in_process_storage():
    class InProcess(StorageNameSpace):
        async def index_done_callback(self):
            return None

        async def drop(self):
            return {}

    storage = InProcess(namespace="ns", workspace="", global_config={})
    assert storage.health_check_key() is None
    assert await storage.health_check() is False
