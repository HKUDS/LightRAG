"""
Unit tests for OpenSearch storage implementations.

All tests use mocks — no running OpenSearch instance required.
Run with: pytest tests/kg/opensearch_impl/test_opensearch_storage.py -v
"""

import asyncio

import pytest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch
import numpy as np

pytest.importorskip(
    "opensearchpy",
    reason="opensearchpy is required for OpenSearch storage tests",
)

from opensearchpy.exceptions import (  # type: ignore
    NotFoundError,
    OpenSearchException,
    ConflictError,
    TransportError,
)
from lightrag.exceptions import (
    StorageCapabilityError,
    StorageControlPlaneError,
    VectorSpaceMismatchError,
    flush_may_have_lost_reference,
)
from lightrag.kg.opensearch_impl import (
    OpenSearchReferencesIntactError,
    OpenSearchKVStorage,
    OpenSearchDocStatusStorage,
    OpenSearchGraphStorage,
    OpenSearchVectorDBStorage,
    ClientManager,
    _sanitize_index_name,
    _verify_mirrored_id_mapping,
    _workspace_index_meta,
    WorkspaceIndexCollisionError,
    _resolve_bulk_batch_limits,
    _run_chunked_async_bulk,
    _canonical_edge_id,
    _merge_edge_payloads,
    _EDGE_ID_CANONICAL_META_FLAG,
    _OPENSEARCH_UNBOUNDED_PAYLOAD_BYTES,
    DEFAULT_OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES,
    DEFAULT_OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH,
    DEFAULT_OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH,
)
from lightrag.base import DocStatus, DocProcessingStatus

pytestmark = pytest.mark.offline


# ---------------------------------------------------------------------------
# Mock the shared storage lock so tests don't need full LightRAG init
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _mock_lock():
    yield


def _mock_lock_factory():
    return _mock_lock()


def _gone_probe() -> AsyncMock:
    """indices.get_mapping for an index that is still absent."""
    return AsyncMock(side_effect=_missing_index_error())


def _owned_probe(storage) -> AsyncMock:
    """indices.get_mapping for an index that is back and marked as ours."""
    return AsyncMock(
        return_value={
            storage._index_name: {
                "mappings": {
                    "_meta": _workspace_index_meta(
                        storage.workspace, storage.final_namespace
                    )
                }
            }
        }
    )


def _owned_probe_with_dim(storage, dimension) -> AsyncMock:
    """indices.get_mapping for our index, declaring a knn_vector dimension."""
    return AsyncMock(
        return_value={
            storage._index_name: {
                "mappings": {
                    "_meta": _workspace_index_meta(
                        storage.workspace, storage.final_namespace
                    ),
                    "properties": {
                        "vector": {"type": "knn_vector", "dimension": dimension}
                    },
                }
            }
        }
    )


def _foreign_probe(storage) -> AsyncMock:
    """indices.get_mapping for an index a DIFFERENT workspace has claimed."""
    return AsyncMock(
        return_value={
            storage._index_name: {
                "mappings": {"_meta": _workspace_index_meta("other_ws", "other_ns")}
            }
        }
    )


def _missing_index_error() -> NotFoundError:
    return NotFoundError(404, "index_not_found_exception", "no such index")


@pytest.fixture(autouse=True)
def patch_data_init_lock():
    """Patch get_data_init_lock globally so initialize() works without shared storage."""
    with patch(
        "lightrag.kg.opensearch_impl.get_data_init_lock", side_effect=_mock_lock_factory
    ):
        yield


@pytest.fixture(autouse=True)
def patch_namespace_lock():
    """Patch get_namespace_lock to return real asyncio.Lock instances.

    Returning a real Lock (not a no-op) preserves the in-process blocking
    semantics the storage relies on, so concurrent flush / read / write
    tests can observe actual serialization. Locks are cached per
    (namespace, workspace) tuple so multiple calls from the same storage
    pick up the same Lock instance.
    """
    cache: dict[tuple[str, str | None], asyncio.Lock] = {}

    def factory(namespace, workspace=None, enable_logging=False):
        key = (namespace, workspace or "")
        lock = cache.get(key)
        if lock is None:
            lock = asyncio.Lock()
            cache[key] = lock
        return lock

    with patch("lightrag.kg.opensearch_impl.get_namespace_lock", side_effect=factory):
        yield


@pytest.fixture(autouse=True)
def patch_shard_doc_supported():
    """Default tests to OpenSearch >= 3.3.0 so the __mirrored_id verification is a no-op.

    Tests covering the < 3.3.0 fallback should override this with their own patch.
    """
    with patch("lightrag.kg.opensearch_impl._shard_doc_supported", True):
        yield


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class MockEmbeddingFunc:
    """Mock embedding function that returns random vectors."""

    def __init__(self, dim=128):
        self.embedding_dim = dim
        self.max_token_size = 512
        self.model_name = "mock-embed"

    async def __call__(self, texts, **kwargs):
        return np.random.rand(len(texts), self.embedding_dim).astype(np.float32)


class CountingEmbeddingFunc(MockEmbeddingFunc):
    """Embedding test double that records calls and can fail a fixed number of times."""

    def __init__(self, dim=128, fail_times=0):
        super().__init__(dim=dim)
        self.fail_times = fail_times
        self.call_count = 0
        self.batches: list[list[str]] = []
        self.texts: list[str] = []

    async def __call__(self, texts, **kwargs):
        self.call_count += 1
        batch = list(texts)
        self.batches.append(batch)
        self.texts.extend(batch)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("embedding failed")
        return await super().__call__(texts, **kwargs)


@pytest.fixture
def global_config():
    """Standard global config fixture for all storage tests."""
    return {
        "embedding_batch_num": 10,
        "max_graph_nodes": 1000,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
    }


@pytest.fixture
def embed_func():
    """Mock embedding function fixture."""
    return MockEmbeddingFunc()


def _node_mget_side_effect(existing: set[str]):
    """Well-formed node ``mget``: echo every requested id, found iff in `existing`.

    ``has_nodes_batch`` reads items through ``_interpret_mget_item``, which
    raises on an id mismatch, an item-level error, or a short ``docs`` array —
    an ambiguous item must never be reported as a confirmed miss, because the
    edge writers turn "absent" into a placeholder node. A canned fixed-id
    response therefore no longer stands in for a real one.
    """

    async def _mget(index=None, body=None, **kwargs):
        return {
            "docs": [
                {"_id": node_id, "found": True, "_source": {"entity_id": node_id}}
                if node_id in existing
                else {"_id": node_id, "found": False}
                for node_id in body["ids"]
            ]
        }

    return _mget


def _make_client():
    """Create a fully-mocked AsyncOpenSearch client with spec validation."""
    from opensearchpy import AsyncOpenSearch

    client = AsyncMock(spec=AsyncOpenSearch)
    # indices sub-client
    client.indices = AsyncMock()
    client.indices.exists = AsyncMock(return_value=False)
    client.indices.create = AsyncMock()
    client.indices.delete = AsyncMock()
    client.indices.refresh = AsyncMock()
    client.indices.get_mapping = AsyncMock(return_value={})
    # transport for PPL
    client.transport = AsyncMock()
    client.transport.perform_request = AsyncMock(
        side_effect=Exception("PPL not available")
    )
    # document operations
    client.exists = AsyncMock(return_value=False)
    client.index = AsyncMock()
    client.delete = AsyncMock()
    client.delete_by_query = AsyncMock()
    client.get = AsyncMock(
        return_value={
            "_id": "doc1",
            "_source": {"content": "hello", "create_time": 0, "update_time": 0},
        }
    )
    client.mget = AsyncMock(
        return_value={
            "docs": [
                {"_id": "id1", "found": True, "_source": {"content": "c1"}},
                {"_id": "id2", "found": True, "_source": {"content": "c2"}},
            ]
        }
    )
    client.count = AsyncMock(return_value={"count": 5})
    client.search = AsyncMock(
        return_value={
            "hits": {"hits": [], "total": {"value": 0}},
            "aggregations": {
                "status_counts": {"buckets": []},
                "src": {"buckets": []},
                "tgt": {"buckets": []},
                "degrees": {"buckets": []},
                "source_degrees": {"ids": {"buckets": []}},
                "target_degrees": {"ids": {"buckets": []}},
            },
        }
    )
    # PIT operations
    client.create_pit = AsyncMock(return_value={"pit_id": "mock_pit_id_123"})
    client.delete_pit = AsyncMock()
    return client


def _degree_buckets(src_buckets, tgt_buckets):
    """The `endpoints` aggregation's answer for the graph a stub describes as
    separate source/target buckets: one bucket per entity holding undirected
    degree, count descending. Lets a stub state the edges once and answer
    either aggregation shape."""
    merged: dict[str, int] = {}
    for bucket in [*src_buckets, *tgt_buckets]:
        merged[bucket["key"]] = merged.get(bucket["key"], 0) + bucket["doc_count"]
    return [
        {"key": key, "doc_count": count}
        for key, count in sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def _mget_by_ids_side_effect(node_sources: dict[str, dict]):
    """Build an mget ``side_effect`` returning exactly one doc per requested
    id, keyed on ``body['ids']``.

    Realistic for both the single-id ``get_node`` start-node read and any batch
    node fetch: a shared canned multi-doc ``return_value`` would feed a
    single-id ``get_node`` the wrong (or too many) items, which the strict mget
    contract now rejects instead of silently taking ``docs[0]``.
    """

    async def _side_effect(index=None, body=None, **kwargs):
        docs = []
        for doc_id in (body or {}).get("ids", []):
            source = node_sources.get(doc_id)
            if source is None:
                docs.append({"_id": doc_id, "found": False})
            else:
                docs.append({"_id": doc_id, "found": True, "_source": dict(source)})
        return {"docs": docs}

    return _side_effect


@pytest.fixture
def mock_client():
    """Fully-mocked AsyncOpenSearch client fixture."""
    return _make_client()


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


class TestHelpers:
    """Tests for module-level helper functions (_sanitize_index_name)."""

    def test_sanitize_index_name(self):
        assert _sanitize_index_name("Hello_World") == "hello_world"
        assert _sanitize_index_name("-bad") == "x-bad"
        assert _sanitize_index_name("a.b/c") == "a_b_c"


# ---------------------------------------------------------------------------
# Bulk batching limits (mirrors mongo_impl's payload/record split)
# ---------------------------------------------------------------------------


class TestBulkBatchLimits:
    """Tests for _resolve_bulk_batch_limits and the _run_chunked_async_bulk wrapper."""

    def test_resolve_defaults(self):
        with patch.dict("os.environ", {}, clear=True):
            payload, upserts, deletes = _resolve_bulk_batch_limits()
        assert payload == DEFAULT_OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES
        assert upserts == DEFAULT_OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH
        assert deletes == DEFAULT_OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH

    def test_resolve_env_override(self):
        env = {
            "OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES": "12345",
            "OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH": "7",
            "OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH": "9",
        }
        with patch.dict("os.environ", env, clear=True):
            assert _resolve_bulk_batch_limits() == (12345, 7, 9)

    def test_resolve_non_positive_disables_and_warns(self):
        env = {
            "OPENSEARCH_UPSERT_MAX_PAYLOAD_BYTES": "0",
            "OPENSEARCH_UPSERT_MAX_RECORDS_PER_BATCH": "-1",
            "OPENSEARCH_DELETE_MAX_RECORDS_PER_BATCH": "0",
        }
        with patch.dict("os.environ", env, clear=True):
            with patch("lightrag.kg.opensearch_impl.logger") as mock_logger:
                payload, upserts, deletes = _resolve_bulk_batch_limits()
        assert (payload, upserts, deletes) == (0, -1, 0)
        # one warning per disabled dimension
        warnings = [c.args[0] for c in mock_logger.warning.call_args_list]
        assert sum("non-positive" in msg for msg in warnings) == 3

    @pytest.mark.asyncio
    async def test_run_chunked_forwards_limits(self):
        actions = [{"_op_type": "index", "_id": str(i)} for i in range(3)]
        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
        ) as mock_bulk:
            mock_bulk.return_value = (3, [])
            await _run_chunked_async_bulk(
                "client",
                actions,
                max_payload_bytes=4096,
                max_records_per_batch=2,
                log_prefix="[ws] ns:",
                what="upsert",
                refresh="wait_for",
            )
        _, kwargs = mock_bulk.call_args
        assert kwargs["chunk_size"] == 2
        assert kwargs["max_chunk_bytes"] == 4096
        assert kwargs["raise_on_error"] is False
        assert kwargs["refresh"] == "wait_for"

    @pytest.mark.asyncio
    async def test_run_chunked_non_positive_uses_sentinels(self):
        actions = [{"_op_type": "index", "_id": str(i)} for i in range(3)]
        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
        ) as mock_bulk:
            mock_bulk.return_value = (3, [])
            await _run_chunked_async_bulk(
                "client",
                actions,
                max_payload_bytes=0,
                max_records_per_batch=0,
                log_prefix="x",
                what="y",
            )
        _, kwargs = mock_bulk.call_args
        # disabled record cap -> whole list in one chunk; disabled byte cap ->
        # large finite sentinel (async_bulk needs a positive int).
        assert kwargs["chunk_size"] == len(actions)
        assert kwargs["max_chunk_bytes"] == _OPENSEARCH_UNBOUNDED_PAYLOAD_BYTES


# ---------------------------------------------------------------------------
# ClientManager
# ---------------------------------------------------------------------------


class TestClientManager:
    """Tests for ClientManager singleton pattern and reference counting."""

    @staticmethod
    def _stub_client(version: str = "3.3.0") -> AsyncMock:
        """Build an AsyncMock client with a concrete .info() payload.

        Without this stub, _detect_shard_doc_support's chained .get(...) calls
        on an AsyncMock would leak un-awaited coroutines.
        """
        client = AsyncMock()
        client.info = AsyncMock(return_value={"version": {"number": version}})
        return client

    @pytest.mark.asyncio
    async def test_singleton_and_refcount(self):
        ClientManager._instances = {"client": None, "ref_count": 0}
        with patch("lightrag.kg.opensearch_impl.AsyncOpenSearch") as mock_cls:
            inner = self._stub_client()
            mock_cls.return_value = inner
            c1 = await ClientManager.get_client()
            c2 = await ClientManager.get_client()
            assert c1 is c2
            assert ClientManager._instances["ref_count"] == 2
            await ClientManager.release_client(c1)
            assert ClientManager._instances["ref_count"] == 1
            inner.close.assert_not_awaited()
            await ClientManager.release_client(c2)
            assert ClientManager._instances["ref_count"] == 0
            assert ClientManager._instances["client"] is None
            # The connection is closed on the last release only.
            inner.close.assert_awaited_once()

    @pytest.mark.parametrize(
        ("use_ssl", "verify_certs", "config_values", "expected", "warn_keys"),
        [
            ("on", "false", {}, (True, False), set()),
            ("false", "on", {}, (False, True), set()),
            (" True ", "t", {}, (True, True), set()),
            ("ture", "true", {}, (True, True), {"OPENSEARCH_USE_SSL"}),
            ("true", "ture", {}, (True, False), {"OPENSEARCH_VERIFY_CERTS"}),
            (None, None, {"verify_certs": "on"}, (True, True), set()),
        ],
    )
    @pytest.mark.asyncio
    async def test_boolean_connection_settings(
        self,
        monkeypatch,
        lightrag_log_records,
        use_ssl,
        verify_certs,
        config_values,
        expected,
        warn_keys,
    ):
        for key, value in (
            ("OPENSEARCH_USE_SSL", use_ssl),
            ("OPENSEARCH_VERIFY_CERTS", verify_certs),
        ):
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, value)

        ClientManager._instances = {"client": None, "ref_count": 0}
        with (
            patch("lightrag.kg.opensearch_impl.config") as mock_config,
            patch("lightrag.kg.opensearch_impl.AsyncOpenSearch") as mock_cls,
        ):
            mock_config.get.side_effect = lambda _section, key, fallback: (
                config_values.get(key, fallback)
            )
            inner = self._stub_client()
            mock_cls.return_value = inner
            client = await ClientManager.get_client()
            kwargs = mock_cls.call_args.kwargs
            assert (kwargs["use_ssl"], kwargs["verify_certs"]) == expected
            await ClientManager.release_client(client)
        warned = {
            record.args[0]
            for record in lightrag_log_records
            if "is not a recognized boolean" in record.msg
        }
        assert warned == warn_keys


# ---------------------------------------------------------------------------
# _verify_mirrored_id_mapping helper
# ---------------------------------------------------------------------------


class TestMirroredIdVerification:
    """Tests for the _verify_mirrored_id_mapping fail-fast helper."""

    @pytest.mark.asyncio
    async def test_skipped_on_modern_cluster(self, mock_client):
        """On OpenSearch >= 3.3.0 the mapping check is short-circuited."""
        # _shard_doc_supported is True via autouse fixture.
        await _verify_mirrored_id_mapping(mock_client, "any_index")
        mock_client.indices.get_mapping.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_passes_when_mapping_present(self, mock_client):
        """On OpenSearch < 3.3.0 a mapping containing __mirrored_id is accepted."""
        mock_client.indices.get_mapping = AsyncMock(
            return_value={
                "my_index": {
                    "mappings": {"properties": {"__mirrored_id": {"type": "keyword"}}}
                }
            }
        )
        with patch("lightrag.kg.opensearch_impl._shard_doc_supported", False):
            await _verify_mirrored_id_mapping(mock_client, "my_index")

    @pytest.mark.asyncio
    async def test_swallows_get_mapping_error(self, mock_client):
        """Mapping-fetch failures should not block initialization."""
        mock_client.indices.get_mapping = AsyncMock(
            side_effect=OpenSearchException("transport error")
        )
        with patch("lightrag.kg.opensearch_impl._shard_doc_supported", False):
            await _verify_mirrored_id_mapping(mock_client, "my_index")


# ---------------------------------------------------------------------------
# KV Storage
# ---------------------------------------------------------------------------


class TestKVStorage:
    """Tests for OpenSearchKVStorage CRUD operations, timestamps, refresh behavior."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchKVStorage(
            namespace="text_chunks",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    async def test_initialize_fails_on_legacy_index_without_mirrored_id(
        self, global_config, embed_func, mock_client
    ):
        """On OpenSearch < 3.3.0, an existing index lacking __mirrored_id must fail-fast."""
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={
                "test_text_chunks": {
                    "mappings": {"properties": {"content": {"type": "text"}}}
                }
            }
        )
        with (
            patch.object(ClientManager, "get_client", return_value=mock_client),
            patch("lightrag.kg.opensearch_impl._shard_doc_supported", False),
        ):
            s = self._make(global_config, embed_func)
            with pytest.raises(RuntimeError, match="__mirrored_id"):
                await s.initialize()
            mock_client.indices.create.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "existing_mapping, expect_put",
        [
            pytest.param(None, False, id="created"),
            pytest.param({}, True, id="legacy_index_updated"),
            pytest.param({"date_detection": False}, False, id="already_off"),
        ],
    )
    async def test_initialize_turns_date_detection_off(
        self, global_config, embed_func, mock_client, existing_mapping, expect_put
    ):
        """Date detection would type ``entity_names`` from an entity named
        like a date: a new index is created without it, and an index created
        by an older release has it turned off in place. The server behavior
        is pinned in test_opensearch_kv_create_time_integration.py."""
        s = self._make(global_config, embed_func)
        if existing_mapping is not None:
            mock_client.indices.exists = AsyncMock(return_value=True)
            mock_client.indices.get_mapping = AsyncMock(
                return_value={
                    s._index_name: {
                        "mappings": {
                            **existing_mapping,
                            "_meta": _workspace_index_meta(
                                s.workspace, s.final_namespace
                            ),
                        }
                    }
                }
            )
        mock_client.indices.put_mapping = AsyncMock()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            await s.initialize()
        if existing_mapping is None:
            mappings = mock_client.indices.create.call_args.kwargs["body"]["mappings"]
            assert (mappings["dynamic"], mappings["date_detection"]) == (True, False)
        else:
            mock_client.indices.create.assert_not_awaited()
        # The created index is also adopted (a ``_meta`` put); count only
        # the puts that touch date detection.
        puts = [
            c.kwargs
            for c in mock_client.indices.put_mapping.await_args_list
            if "date_detection" in c.kwargs["body"]
        ]
        expected = [{"index": s._index_name, "body": {"date_detection": False}}]
        assert puts == (expected if expect_put else [])

    @pytest.mark.asyncio
    async def test_get_by_id(self, global_config, embed_func, mock_client):
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": "doc1",
                        "found": True,
                        "_source": {
                            "content": "hello",
                            "create_time": 0,
                            "update_time": 0,
                        },
                    }
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            doc = await s.get_by_id("doc1")
            assert doc is not None
            assert doc["content"] == "hello"
            assert doc["_id"] == "doc1"
            mock_client.mget.assert_awaited_once_with(
                index=s._index_name, body={"ids": ["doc1"]}
            )

    @pytest.mark.asyncio
    async def test_drop_error_marks_index_not_ready_and_next_upsert_recreates_index(
        self, global_config, embed_func, mock_client
    ):
        mock_client.indices.delete = AsyncMock(
            side_effect=OpenSearchException("drop failed")
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                with patch.object(
                    s, "_create_index_if_not_exists", new_callable=AsyncMock
                ) as mock_create:
                    result = await s.drop()
                    assert result["status"] == "error"
                    assert s._index_ready is False
                    await s.upsert({"k1": {"content": "v1"}})
                    mock_create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reads_short_circuit_after_drop(
        self, global_config, embed_func, mock_client
    ):
        """A successful drop deletes the index, discards both buffers, and
        later reads answer "absent" without a round trip."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"buffered": {"content": "x"}})
            await s.delete(["tombstoned"])
            result = await s.drop()

            assert result["status"] == "success"
            mock_client.indices.delete.assert_awaited_once()
            # A buffered write left behind would be flushed into the next
            # index; a buffered tombstone would shadow a row written later.
            assert s._pending_upserts == {}
            assert s._pending_kv_deletes == set()

            assert await s.get_by_id("doc1") is None
            assert await s.get_by_ids(["doc1", "doc2"]) == [None, None]
            assert await s.is_empty() is True

            mock_client.mget.assert_not_awaited()
            mock_client.count.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reported", ["request", "item", "item_shard_error"])
    async def test_read_missing_index_demotes_readiness(
        self, global_config, embed_func, mock_client, reported
    ):
        """``item``: an index another worker dropped is reported per mget item
        (HTTP 200), not as a request error; it must take the same branch, or
        every read on this worker raises until it restarts.
        ``item_shard_error``: only the structured type counts; a shard error
        whose reason merely mentions the string still raises."""
        if reported == "request":
            mock_client.mget = AsyncMock(side_effect=_missing_index_error())
        else:
            error = (
                {"type": "index_not_found_exception", "reason": "no such index [kv]"}
                if reported == "item"
                else {
                    "type": "no_shard_available_action_exception",
                    "reason": "[kv_index_not_found_exception_archive][0] no shard",
                }
            )
            mock_client.mget = AsyncMock(
                return_value={"docs": [{"_index": "kv", "_id": "doc1", "error": error}]}
            )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            if reported == "item_shard_error":
                with pytest.raises(RuntimeError, match="mget item error"):
                    await s.get_by_id("doc1")
                assert s._index_ready is True
                return
            assert await s.get_by_id("doc1") is None
            assert await s.get_by_id("doc1") is None
            assert s._index_ready is False
            assert mock_client.mget.await_count == 1

    @pytest.mark.asyncio
    async def test_iter_raw_docs_uses_pit_and_search_after(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            side_effect=[
                {
                    "hits": {
                        "hits": [
                            {"_id": "d1", "_source": {"content": "a"}, "sort": [1]},
                            {"_id": "d2", "_source": {"content": "b"}, "sort": [2]},
                        ]
                    }
                },
                {
                    "hits": {
                        "hits": [
                            {"_id": "d3", "_source": {"content": "c"}, "sort": [3]}
                        ]
                    }
                },
            ]
        )

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            batches = [batch async for batch in s._iter_raw_docs(batch_size=2)]

            assert [[doc["_id"] for doc in batch] for batch in batches] == [
                ["d1", "d2"],
                ["d3"],
            ]
            assert (
                "search_after"
                not in mock_client.search.await_args_list[0].kwargs["body"]
            )
            assert mock_client.search.await_args_list[1].kwargs["body"][
                "search_after"
            ] == [2]
            mock_client.create_pit.assert_awaited_once()
            mock_client.delete_pit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_iter_raw_docs_missing_index_demotes_readiness_and_raises(
        self, global_config, embed_func, mock_client
    ):
        """The scan marks the index missing and then REFUSES.

        It used to end cleanly, which made an index that vanished mid-scan
        indistinguishable from an empty namespace -- and ``iter_rows``'
        caller reads a clean end as "confirmed empty", the verdict that
        records a durable ``origin=empty`` embedding baseline.
        """
        mock_client.search = AsyncMock(side_effect=_missing_index_error())

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            batches = []
            with pytest.raises(StorageControlPlaneError, match="unexpectedly missing"):
                async for batch in s._iter_raw_docs(batch_size=2):
                    batches.append(batch)

            assert batches == []
            assert s._index_ready is False
            mock_client.create_pit.assert_awaited_once()
            mock_client.delete_pit.assert_awaited_once()


# ---------------------------------------------------------------------------
# KV storage write batching (derived from issue #2785 / PR #2822)
# ---------------------------------------------------------------------------


class TestKVStorageBatching:
    """Tests for the buffered upsert/delete + flush behaviour."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchKVStorage(
            namespace="text_chunks",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    async def test_drops_do_not_require_an_initialized_lock(
        self, global_config, embed_func
    ):
        """Both drops run before ``initialize()`` assigns ``_flush_lock``.

        They are called from best-effort cleanup paths that swallow
        exceptions, so ``async with None`` would not surface as a failure --
        it would silently leave the buffers intact.
        """
        s = self._make(global_config, embed_func)
        assert s._flush_lock is None
        s._pending_upserts["k1"] = {"content": "x"}
        s._pending_kv_deletes.add("gone")

        await s.drop_pending_upserts()
        assert not s._pending_upserts
        assert s._pending_kv_deletes == {"gone"}

        s._pending_upserts["k2"] = {"content": "y"}
        await s.drop_pending_index_ops()
        assert not s._pending_upserts
        assert not s._pending_kv_deletes

    @pytest.mark.asyncio
    async def test_drop_pending_upserts_narrows_to_the_named_cache_types(
        self, global_config, embed_func, mock_client
    ):
        """Only reference-carrying rows are quarantined, and the count is real.

        The buffer is shared by the whole process, so an untyped discard on a
        chunk-reference failure would also take the query-answer rows -- full
        LLM answers that name no chunk and that no reachability rule covers.
        A key that does not parse as a cache key is kept: it is not what the
        caller named.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert(
                {
                    "default:extract:aaa": {"return": "e1"},
                    "default:extract:bbb": {"return": "e2"},
                    "default:query:ccc": {"return": "an expensive answer"},
                    "default:keywords:ddd": {"return": "kw"},
                    "not-a-cache-key": {"return": "?"},
                }
            )
            await s.delete(["gone-1"])

            dropped = await s.drop_pending_upserts(cache_types={"extract"})

            assert dropped == 2
            assert set(s._pending_upserts) == {
                "default:query:ccc",
                "default:keywords:ddd",
                "not-a-cache-key",
            }
            assert s._pending_kv_deletes == {"gone-1"}

            # Untyped still means "everything", for a caller abandoning the
            # batch outright; deletes still survive.
            assert await s.drop_pending_upserts() == 3
            assert not s._pending_upserts
            assert s._pending_kv_deletes == {"gone-1"}

    @pytest.mark.asyncio
    async def test_delete_by_cache_types_buffers_and_never_flushes(
        self, global_config, embed_func, mock_client
    ):
        """The delete must land with the caller's ORDERED commit, not its own.

        A flush here would publish this process's whole buffer -- extract rows
        whose chunk references are not committed yet included -- outside the
        ``text_chunks`` -> ``llm_response_cache`` pair. So matching rows on the
        server and in the upsert buffer become tombstones, the buffered
        extract row stays exactly as it was, and nothing reaches the client.

        The fake scan also lands a concurrent flush of the buffered query row:
        that row is then on neither side of a scan-then-buffer read, so it is
        still deleted only because the buffer is read first.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert(
                {
                    "default:extract:buffered": {"return": "e"},
                    "mix:query:buffered": {"return": "stale answer"},
                }
            )
            await s.delete(["earlier-tombstone"])

            async def _scan_that_races_a_flush(batch_size=1000, *, with_source=True):
                assert with_source is False, "the scan must ask for ids only"
                # The concurrent flush lands now: the row leaves the buffer,
                # and the scan's frozen view predates it on the server.
                s._pending_upserts.pop("mix:query:buffered", None)
                yield [
                    {"_id": "local:query:a"},
                    {"_id": "hybrid:keywords:b"},
                    {"_id": "default:extract:c"},
                    {"_id": "not-a-cache-key"},
                ]

            s._iter_raw_docs = _scan_that_races_a_flush
            mock_client.bulk.reset_mock()

            deleted = await s.delete_by_cache_types({"query", "keywords"})

            assert deleted == 3
            assert set(s._pending_upserts) == {"default:extract:buffered"}
            assert s._pending_kv_deletes == {
                "earlier-tombstone",
                "local:query:a",
                "hybrid:keywords:b",
                "mix:query:buffered",
            }
            mock_client.bulk.assert_not_called()

    @pytest.mark.asyncio
    async def test_aclear_query_cache_fails_while_a_tombstone_is_retained(
        self, global_config, embed_func, mock_client
    ):
        """A retryable bulk failure keeps the tombstone buffered behind a
        commit that returns normally. The row is then still on the server, and
        the buffer dies with the process, so the clear must not report success
        -- and a re-run, once the server accepts the delete, finishes the job.
        """
        from lightrag import LightRAG

        class _CommittedChunks:
            async def index_done_callback(self):
                return None

        class _Rag:
            aclear_query_cache = LightRAG.aclear_query_cache
            _query_done = LightRAG._query_done
            _chunk_reference_commit_failed = False
            text_chunks = _CommittedChunks()

        server = {"mix:query:stale", "default:extract:kept"}
        rate_limited = True

        async def _bulk(client, actions, **_):
            actions = list(actions)
            if rate_limited:
                return 0, [
                    {a["_op_type"]: {"_id": a["_id"], "status": 429}} for a in actions
                ]
            server.difference_update(
                a["_id"] for a in actions if a["_op_type"] == "delete"
            )
            return len(actions), []

        async def _scan(batch_size=1000, *, with_source=True):
            yield [{"_id": doc_id} for doc_id in sorted(server)]

        with (
            patch.object(ClientManager, "get_client", return_value=mock_client),
            patch("lightrag.kg.opensearch_impl.helpers.async_bulk", side_effect=_bulk),
        ):
            s = self._make(global_config, embed_func)
            await s.initialize()
            s._iter_raw_docs = _scan
            rag = _Rag()
            rag.llm_response_cache = s

            with pytest.raises(RuntimeError, match="landed only in part"):
                await rag.aclear_query_cache()
            assert server == {"mix:query:stale", "default:extract:kept"}
            assert s._pending_kv_deletes == {"mix:query:stale"}

            rate_limited = False
            assert await rag.aclear_query_cache() == 1
            assert server == {"default:extract:kept"}
            assert not s._pending_kv_deletes

    @pytest.mark.asyncio
    async def test_has_pending_index_ops_reports_retained_upserts_only(
        self, global_config, embed_func, mock_client
    ):
        """A retained retryable upsert is visible; a retained tombstone is not.

        ``_flush_pending_kv_ops`` keeps 408/429/5xx failures buffered and
        returns normally, so a successful ``index_done_callback`` is not proof
        for a caller that is about to DROP the buffer. A retained delete
        carries no reference and must not trip the same gate.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.has_pending_index_ops() is False

            await s.upsert({"default:extract:aaa": {"return": "e1"}})
            assert await s.has_pending_index_ops() is True

            await s.drop_pending_upserts()
            assert await s.has_pending_index_ops() is False

            await s.delete(["gone-1"])
            assert await s.has_pending_index_ops() is False
            # The configuration store asks with tombstones included: a
            # buffered delete answers its strict read-back as "gone" before
            # the server agrees.
            assert await s.has_pending_index_ops(include_deletes=True) is True

    @pytest.mark.asyncio
    async def test_repeated_kv_upserts_flush_in_single_bulk_call(
        self, global_config, embed_func, mock_client
    ):
        """Many small upsert() calls collapse to one async_bulk on flush."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (5, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                for i in range(5):
                    await s.upsert({f"k{i}": {"content": f"doc {i}"}})
                mock_bulk.assert_not_awaited()
                await s.index_done_callback()
                mock_bulk.assert_awaited_once()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 5
                assert {a["_id"] for a in actions} == {f"k{i}" for i in range(5)}
                # The flush must not request a per-operation refresh.
                assert "refresh" not in mock_bulk.call_args.kwargs

    @pytest.mark.asyncio
    async def test_kv_upsert_overwrites_pending_doc_for_same_id(
        self, global_config, embed_func, mock_client
    ):
        """Upserting the same id twice keeps only the latest payload."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "first"}})
                await s.upsert({"k1": {"content": "second"}})
                await s.index_done_callback()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 1
                assert actions[0]["script"]["params"]["doc"]["content"] == "second"

    @pytest.mark.asyncio
    async def test_kv_delete_cancels_pending_upsert(
        self, global_config, embed_func, mock_client
    ):
        """A delete after a buffered upsert removes the upsert from the buffer.

        Without this, the flush would re-index the doc and silently
        resurrect a logically-deleted key.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "doomed"}})
                await s.delete(["k1"])
                assert "k1" not in s._pending_upserts
                assert "k1" in s._pending_kv_deletes
                await s.index_done_callback()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 1
                assert actions[0]["_op_type"] == "delete"

    @pytest.mark.asyncio
    async def test_kv_upsert_cancels_pending_delete(
        self, global_config, embed_func, mock_client
    ):
        """An upsert after a buffered delete removes the tombstone."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.delete(["k1"])
                await s.upsert({"k1": {"content": "resurrected"}})
                assert "k1" not in s._pending_kv_deletes
                assert "k1" in s._pending_upserts
                await s.index_done_callback()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 1
                # KV upserts flush as scripted updates (see issue #3870).
                assert actions[0]["_op_type"] == "update"

    @pytest.mark.asyncio
    async def test_kv_delete_works_when_index_not_ready(
        self, global_config, embed_func, mock_client
    ):
        """delete() must invalidate pending upserts even if the index has
        been marked missing -- otherwise the next flush would resurrect
        the logically-deleted key.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "x"}})
                s._mark_index_missing()
                await s.delete(["k1"])
                # Buffer invariants hold regardless of _index_ready.
                assert "k1" not in s._pending_upserts
                assert "k1" in s._pending_kv_deletes

    @pytest.mark.asyncio
    async def test_kv_get_by_id_reads_pending_buffer(
        self, global_config, embed_func, mock_client
    ):
        """Buffered upserts are visible to get_by_id without hitting OpenSearch."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"k1": {"content": "buffered"}})
            doc = await s.get_by_id("k1")
            assert doc is not None
            assert doc["_id"] == "k1"
            assert doc["content"] == "buffered"
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_kv_get_by_id_returns_none_for_pending_delete(
        self, global_config, embed_func, mock_client
    ):
        """A pending tombstone shadows any persisted doc, without mget RTT."""
        mock_client.mget = AsyncMock()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.delete(["k1"])
            assert await s.get_by_id("k1") is None
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_kv_get_by_ids_merges_buffer_and_mget(
        self, global_config, embed_func, mock_client
    ):
        """get_by_ids returns buffered docs and falls back to mget for the rest."""
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": "k2",
                        "found": True,
                        "_source": {"content": "from_index"},
                    },
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"k1": {"content": "buffered"}})
            docs = await s.get_by_ids(["k1", "k2"])
            assert docs[0]["content"] == "buffered"
            assert "__mirrored_id" not in docs[0]
            assert docs[1]["content"] == "from_index"
            mock_client.mget.assert_awaited_once_with(
                index=s._index_name, body={"ids": ["k2"]}
            )

    @pytest.mark.asyncio
    async def test_kv_filter_keys_excludes_buffered_upserts(
        self, global_config, embed_func, mock_client
    ):
        """Buffered upserts shadow OpenSearch: filter_keys treats them as
        existing and never queries them via mget."""
        mock_client.mget = AsyncMock(
            return_value={"docs": [{"_id": "k2", "found": False}]}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"k1": {"content": "x"}})
            missing = await s.filter_keys({"k1", "k2"})
            assert missing == {"k2"}
            # Only the unbuffered id is queried server-side.
            ((_, kwargs),) = mock_client.mget.await_args_list[0:1]
            assert kwargs["body"] == {"ids": ["k2"]}

    @pytest.mark.asyncio
    async def test_kv_filter_keys_treats_buffered_deletes_as_missing(
        self, global_config, embed_func, mock_client
    ):
        """A persisted-but-pending-delete key must be reported as missing
        AND must NOT be looked up via mget (otherwise the still-persisted
        row would be misclassified as existing)."""
        mock_client.mget = AsyncMock(
            return_value={"docs": [{"_id": "k3", "found": True}]}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.delete(["k1"])  # tombstone
            missing = await s.filter_keys({"k1", "k3"})
            assert "k1" in missing  # tombstoned key counts as missing
            assert "k3" not in missing  # exists on server
            # The tombstone id was NOT sent to mget.
            mget_kwargs = mock_client.mget.await_args_list[0].kwargs
            assert mget_kwargs["body"] == {"ids": ["k3"]}

    @pytest.mark.asyncio
    async def test_kv_is_empty_returns_false_with_pending_upsert(
        self, global_config, embed_func, mock_client
    ):
        """is_empty short-circuits to False when the buffer has pending
        upserts -- avoiding the counterintuitive "I just upserted but
        is_empty returned True" outcome."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"k1": {"content": "x"}})
            assert await s.is_empty() is False
            mock_client.count.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_kv_finalize_flushes_pending(
        self, global_config, embed_func, mock_client
    ):
        """finalize() flushes the buffer before releasing the client."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "to flush"}})
                await s.finalize()
                mock_bulk.assert_awaited_once()
                assert s.client is None

    @pytest.mark.asyncio
    async def test_kv_finalize_raises_when_retryable_buffer_remains(
        self, global_config, embed_func, mock_client
    ):
        """finalize() must surface a RuntimeError when retryable bulk
        failures left rows buffered, otherwise the upstream
        finalize_storages() call would log the storage as successfully
        finalized while writes are silently lost.

        The client is still released so we don't leak a connection on
        shutdown.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch.object(
                ClientManager, "release_client", new_callable=AsyncMock
            ) as mock_release:
                with patch(
                    "lightrag.kg.opensearch_impl.helpers.async_bulk",
                    new_callable=AsyncMock,
                ) as mock_bulk:
                    # 503 is retryable; flush keeps it in the buffer.
                    mock_bulk.return_value = (
                        0,
                        [{"index": {"_id": "k1", "status": 503, "error": "down"}}],
                    )
                    s = self._make(global_config, embed_func)
                    await s.initialize()
                    await s.upsert({"k1": {"content": "stuck"}})
                    with pytest.raises(RuntimeError, match="pending upserts"):
                        await s.finalize()
                    # Client released regardless of the failure.
                    mock_release.assert_awaited_once()
                    assert s.client is None

    @pytest.mark.asyncio
    async def test_kv_finalize_propagates_flush_exception(
        self, global_config, embed_func, mock_client
    ):
        """If async_bulk itself raises, finalize() still releases the
        client and wraps the original error in a RuntimeError that
        names the unflushed buffer counts.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch.object(
                ClientManager, "release_client", new_callable=AsyncMock
            ) as mock_release:
                with patch(
                    "lightrag.kg.opensearch_impl.helpers.async_bulk",
                    new_callable=AsyncMock,
                ) as mock_bulk:
                    mock_bulk.side_effect = OpenSearchException("connection reset")
                    s = self._make(global_config, embed_func)
                    await s.initialize()
                    await s.upsert({"k1": {"content": "stuck"}})
                    with pytest.raises(RuntimeError) as exc_info:
                        await s.finalize()
                    # Wrapped: cause is the original OpenSearchException.
                    assert isinstance(exc_info.value.__cause__, OpenSearchException)
                    mock_release.assert_awaited_once()
                    assert s.client is None

    @pytest.mark.asyncio
    async def test_kv_finalize_propagates_cancellation(
        self, global_config, embed_func, mock_client
    ):
        """asyncio.CancelledError raised during the final flush must
        propagate UN-wrapped so the shutdown sequence honours the
        cancellation signal. The client is still released (finally
        block) before the cancellation continues.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch.object(
                ClientManager, "release_client", new_callable=AsyncMock
            ) as mock_release:
                with patch(
                    "lightrag.kg.opensearch_impl.helpers.async_bulk",
                    new_callable=AsyncMock,
                ) as mock_bulk:
                    mock_bulk.side_effect = asyncio.CancelledError()
                    s = self._make(global_config, embed_func)
                    await s.initialize()
                    await s.upsert({"k1": {"content": "stuck"}})
                    with pytest.raises(asyncio.CancelledError):
                        await s.finalize()
                    # finally block still released the client.
                    mock_release.assert_awaited_once()
                    assert s.client is None

    @pytest.mark.asyncio
    async def test_kv_drop_discards_buffers_and_serialises_with_flush(
        self, global_config, embed_func, mock_client
    ):
        """drop() drops both buffers and is serialised with any in-flight
        flush so indices.delete cannot land mid-bulk."""
        flush_started = asyncio.Event()
        flush_can_finish = asyncio.Event()
        drop_delete_started = asyncio.Event()

        async def slow_bulk(client, actions, raise_on_error=False, **kwargs):
            flush_started.set()
            await flush_can_finish.wait()
            return (len(actions), [])

        async def watch_indices_delete(**kwargs):
            drop_delete_started.set()

        mock_client.indices.delete = AsyncMock(side_effect=watch_indices_delete)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch("lightrag.kg.opensearch_impl.helpers.async_bulk", new=slow_bulk):
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "x"}})
                await s.delete(["k2"])

                flush_task = asyncio.create_task(s.index_done_callback())
                await asyncio.wait_for(flush_started.wait(), 5)
                drop_task = asyncio.create_task(s.drop())
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not drop_delete_started.is_set(), (
                    "indices.delete should be blocked behind the flush lock"
                )
                assert not drop_task.done()
                flush_can_finish.set()
                await flush_task
                await drop_task
                assert drop_delete_started.is_set()
                # Even though flush flushed k1/k2, drop() then cleared the
                # buffer state (no-op here because flush already drained
                # them, but the assertion confirms drop() does not crash
                # against the now-empty buffer).
                assert s._pending_upserts == {}
                assert s._pending_kv_deletes == set()

    @pytest.mark.asyncio
    async def test_kv_failed_flush_retains_retryable(
        self, global_config, embed_func, mock_client
    ):
        """Transient (5xx) per-doc failures stay buffered for the next flush."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (
                    1,
                    [{"index": {"_id": "k2", "status": 503, "error": "down"}}],
                )
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "ok"}, "k2": {"content": "boom"}})
                await s.index_done_callback()
                assert "k1" not in s._pending_upserts
                assert "k2" in s._pending_upserts

    @pytest.mark.asyncio
    async def test_kv_failed_flush_raises_on_non_retryable(
        self, global_config, embed_func, mock_client
    ):
        """Permanent (4xx, e.g. mapping error) failures must surface as an
        error so _insert_done aborts the pipeline instead of silently marking
        the document PROCESSED. The non-retryable op is dropped from the buffer
        (it can never land — keeping it would replay-and-refail on every later
        flush and poison direct callers); the retryable op stays for retry."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (
                    0,
                    [
                        {
                            "index": {
                                "_id": "k1",
                                "status": 400,
                                "error": {
                                    "type": "mapper_parsing_exception",
                                    "reason": "bad",
                                },
                            }
                        },
                        {"index": {"_id": "k2", "status": 503, "error": "down"}},
                    ],
                )
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "x"}, "k2": {"content": "y"}})
                with pytest.raises(RuntimeError, match="failed permanently") as excinfo:
                    await s.index_done_callback()
                # Non-retryable dropped (can never land; not replayed).
                assert "k1" not in s._pending_upserts
                # Retryable kept for the next flush.
                assert "k2" in s._pending_upserts
                # The retained k2 is real, but a type describing the retention
                # rather than the flush would report safety over the reference
                # k1 just lost: a mixed flush may have lost one.
                assert flush_may_have_lost_reference(excinfo.value) is True

    @pytest.mark.asyncio
    async def test_kv_concurrent_upsert_during_flush_blocked(
        self, global_config, embed_func, mock_client
    ):
        """A concurrent upsert that lands while async_bulk is in flight is
        blocked by the namespace lock and lands in the buffer only after
        the flush completes."""
        flush_started = asyncio.Event()
        flush_can_finish = asyncio.Event()

        async def slow_bulk(client, actions, raise_on_error=False, **kwargs):
            flush_started.set()
            await flush_can_finish.wait()
            return (len(actions), [])

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch("lightrag.kg.opensearch_impl.helpers.async_bulk", new=slow_bulk):
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "first"}})

                flush_task = asyncio.create_task(s.index_done_callback())
                await asyncio.wait_for(flush_started.wait(), 5)
                concurrent_task = asyncio.create_task(
                    s.upsert({"k2": {"content": "concurrent"}})
                )
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not concurrent_task.done(), (
                    "concurrent upsert should be blocked by the flush lock"
                )
                assert "k2" not in s._pending_upserts

                flush_can_finish.set()
                await flush_task
                await concurrent_task

                # k1 flushed and cleared; k2 added after flush released.
                assert "k1" not in s._pending_upserts
                assert "k2" in s._pending_upserts

    @pytest.mark.asyncio
    async def test_flush_splits_delete_and_upsert_into_separate_phases(
        self, global_config, embed_func, mock_client
    ):
        """A mixed flush issues two async_bulk calls, each with its own cap.

        Deletes and upserts go as separate requests so the delete record-count
        cap can differ from the upsert cap (mirrors mongo_impl). The per-call
        failed lists are merged before retry classification.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                # Distinct caps so we can tell the two phases apart.
                s._max_upsert_records_per_batch = 11
                s._max_delete_records_per_batch = 22
                await s.upsert({"keep": {"content": "v"}})
                await s.delete(["gone"])
                await s.index_done_callback()

                assert mock_bulk.await_count == 2
                by_op = {}
                for call in mock_bulk.call_args_list:
                    actions = call.args[1]
                    by_op[actions[0]["_op_type"]] = call.kwargs["chunk_size"]
                assert by_op == {"delete": 22, "update": 11}


# ---------------------------------------------------------------------------
# KV refresh gating
# ---------------------------------------------------------------------------


class TestKVRefreshGating:
    """The commit-side refresh is owed, not unconditional (issue #3923).

    ``index_done_callback`` used to refresh on every call, including a commit
    of an idle namespace that published nothing of this process's. The gate
    replaces that with a debt: a flush that issues writes owes a refresh, and
    only a refresh that returned settles it. The two readers that go through
    ``search`` refresh at their own call site instead.
    """

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchKVStorage(
            namespace="text_chunks",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    async def test_an_idle_commit_does_not_refresh(
        self, global_config, embed_func, mock_client
    ):
        """The saving itself: a commit with an empty buffer is a full no-op.

        This is what makes the ordered ``text_chunks`` -> ``llm_response_cache``
        pair free on the query path, where a query-only worker never has a
        chunk operation buffered.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "v1"}})
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1

                # Nothing buffered since: no bulk, and no refresh either.
                await s.index_done_callback()
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1
                assert mock_bulk.await_count == 1

    @pytest.mark.asyncio
    async def test_a_failed_refresh_is_retried_by_the_next_idle_commit(
        self, global_config, embed_func, mock_client
    ):
        """The compensation the unconditional refresh was really providing.

        The rows are written by the time the refresh runs, so a refresh that
        raises leaves them outside every search-based reader. Gating on what
        THIS call's flush wrote would strand them: the buffer is empty on every
        later commit, so nothing would ever retry it. The debt belongs to the
        storage, and only a refresh that returned settles it.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                mock_client.indices.refresh = AsyncMock(
                    side_effect=OpenSearchException("transient refresh failure")
                )
                await s.upsert({"k1": {"content": "v1"}})
                # The flush returned before the refresh ran, so the writes are
                # durable: the raise must say no reference was lost.
                with pytest.raises(OpenSearchReferencesIntactError):
                    await s.index_done_callback()
                # The write landed; the refresh did not.
                assert mock_bulk.await_count == 1
                assert len(s._pending_upserts) == 0

                mock_client.indices.refresh = AsyncMock()
                # An IDLE commit -- nothing buffered -- must still pay the debt.
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1
                assert mock_bulk.await_count == 1

                # And once paid, it is not paid twice.
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1

    @pytest.mark.asyncio
    async def test_a_write_landing_during_a_refresh_is_refreshed_again(
        self, global_config, embed_func, mock_client
    ):
        """Sample the generation before the refresh, record it after.

        A flush that lands while the refresh is in flight may or may not be
        covered by it. Recording the live counter afterwards would retire a
        write this refresh never saw -- which is exactly what a single dirty
        bool cleared after the call would do.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()

                refresh_entered = asyncio.Event()
                release_refresh = asyncio.Event()

                async def blocking_refresh(**kwargs):
                    refresh_entered.set()
                    await release_refresh.wait()

                mock_client.indices.refresh = AsyncMock(side_effect=blocking_refresh)

                await s.upsert({"k1": {"content": "v1"}})
                commit = asyncio.create_task(s.index_done_callback())
                await asyncio.wait_for(refresh_entered.wait(), 5)

                # A second document's writes land while the refresh is running.
                await s.upsert({"k2": {"content": "v2"}})
                await s._flush_pending_kv_ops()

                release_refresh.set()
                await commit
                assert mock_client.indices.refresh.await_count == 1

                # The debt from the mid-refresh write still stands, so the next
                # commit refreshes even though nothing is buffered.
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 2

    @pytest.mark.asyncio
    async def test_a_flush_that_raised_still_owes_a_refresh(
        self, global_config, embed_func, mock_client
    ):
        """A bulk that raises may have written its earlier chunks.

        ``async_bulk`` streams, so a transport error is not evidence that
        nothing landed -- which is why the generation is bumped BEFORE the
        bulk rather than from its reported success count. Counting instead
        would owe nothing here, and the rows the bulk did write would stay
        outside every search-based reader once the aborting pipeline discards
        the buffer that would otherwise have resent them.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.side_effect = OpenSearchException("bulk died mid-stream")
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "v1"}})
                with pytest.raises(OpenSearchException):
                    await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 0

                # The pipeline aborts and drops the buffer, so nothing is left
                # to resend the rows that did land. The debt must survive that.
                await s.drop_pending_index_ops()
                mock_bulk.side_effect = None
                mock_bulk.return_value = (0, [])
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1
                assert mock_bulk.await_count == 1

    @pytest.mark.asyncio
    async def test_a_missing_index_defers_the_debt_rather_than_settling_it(
        self, global_config, embed_func, mock_client
    ):
        """A missing index is not a receipt: the debt is paid once it is back.

        ``_mark_index_missing`` is reached from a dozen call sites and most are
        read paths, which cannot know whether a streaming bulk is still
        landing rows -- so none of them may retire the commit path's
        obligation. While the index is gone nothing is refreshed at all (the
        readiness check short-circuits ahead of the debt check), and the first
        commit that finds it back pays the debt once. That single over-count
        is the one the flush's generation bump already accepts.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                mock_client.indices.refresh = AsyncMock(
                    side_effect=OpenSearchException("transient refresh failure")
                )
                await s.upsert({"k1": {"content": "v1"}})
                with pytest.raises(OpenSearchException):
                    await s.index_done_callback()

                await s.drop()
                mock_client.indices.refresh = AsyncMock()

                # Index gone: the commit refreshes nothing, but the counters
                # stay apart.
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 0

                # Index back, buffer still empty: the deferred debt is paid,
                # and paid only once.
                await s._ensure_index_ready()
                await s.index_done_callback()
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1

    @pytest.mark.asyncio
    async def test_a_read_seeing_a_missing_index_does_not_settle_the_debt(
        self, global_config, embed_func, mock_client
    ):
        """A read path cannot know what a streaming bulk is still writing.

        ``get_by_id`` releases ``_flush_lock`` before its mget, so its
        ``index_not_found`` can land while a flush's bulk is in flight -- and
        that bulk auto-creates the index and goes on writing rows. If the read
        settled the debt on the commit path's behalf, those rows would never
        be refreshed by this process: the generation was bumped before the
        bulk, and the buffer is empty on every later commit, so nothing would
        notice. Only the reader's own view is invalidated here.
        """
        mget_entered = asyncio.Event()
        release_mget = asyncio.Event()
        bulk_entered = asyncio.Event()
        release_bulk = asyncio.Event()

        async def blocking_missing_mget(**kwargs):
            mget_entered.set()
            await release_mget.wait()
            raise NotFoundError(404, "index_not_found_exception", {})

        mock_client.mget = AsyncMock(side_effect=blocking_missing_mget)

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:

                async def blocking_bulk(*args, **kwargs):
                    bulk_entered.set()
                    await release_bulk.wait()
                    return (1, [])

                mock_bulk.side_effect = blocking_bulk
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "v1"}})

                # The read is past the lock and awaiting its mget.
                read = asyncio.create_task(s.get_by_id("absent-id"))
                await asyncio.wait_for(mget_entered.wait(), 5)

                # The flush bumps the generation and its bulk starts writing.
                commit = asyncio.create_task(s.index_done_callback())
                await asyncio.wait_for(bulk_entered.wait(), 5)

                # The index goes missing under the reader mid-bulk.
                release_mget.set()
                assert await read is None
                assert s._index_ready is False

                release_bulk.set()
                await commit
                # Index unavailable: this commit refreshes nothing.
                assert mock_client.indices.refresh.await_count == 0

                # The rows the bulk wrote recreated the index, so the deferred
                # debt must still be there to pay.
                await s._ensure_index_ready()
                await s.index_done_callback()
                assert mock_client.indices.refresh.await_count == 1

    @pytest.mark.asyncio
    async def test_is_empty_refreshes_before_counting(
        self, global_config, embed_func, mock_client
    ):
        """``count`` is search-based, so the read publishes first.

        The answer decides whether ``_migrate_chunk_tracking_storage`` runs a
        migration at startup. Refreshing here is strictly stronger than the
        commit-side refresh it replaces: it publishes the index, so it covers
        writes from processes this one knows nothing about.
        """
        order: list[str] = []

        async def record_refresh(**kwargs):
            order.append("refresh")

        async def record_count(**kwargs):
            order.append("count")
            return {"count": 0}

        mock_client.indices.refresh = AsyncMock(side_effect=record_refresh)
        mock_client.count = AsyncMock(side_effect=record_count)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.is_empty() is True
            assert order == ["refresh", "count"]

    @pytest.mark.asyncio
    async def test_is_empty_survives_a_failed_refresh(
        self, global_config, embed_func, mock_client
    ):
        """Best effort: a failed refresh degrades to the pre-refresh view.

        It must never turn the read into an error -- that is what the reader
        got unconditionally before this refresh existed.
        """
        mock_client.indices.refresh = AsyncMock(
            side_effect=OpenSearchException("refresh unavailable")
        )
        mock_client.count = AsyncMock(return_value={"count": 3})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.is_empty() is False
            mock_client.count.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_is_empty_reports_empty_when_the_refresh_finds_no_index(
        self, global_config, embed_func, mock_client
    ):
        """A missing index is a confirmed-empty answer, not a count attempt."""
        mock_client.indices.refresh = AsyncMock(
            side_effect=NotFoundError(404, "index_not_found_exception", {})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.is_empty() is True
            mock_client.count.assert_not_awaited()
            assert s._index_ready is False


# ---------------------------------------------------------------------------
# Reference-loss typing of a failed commit
# ---------------------------------------------------------------------------


class TestFlushReferenceLossTyping:
    """A failed commit must say whether it could have lost a reference (#3924).

    An ``extract`` LLM-cache row is reachable only through its chunk's
    ``llm_cache_list``, so a caller that cannot tell a dropped operation from
    a retained one has to quarantine every buffered extract row in the process
    to stay safe. Inspecting the buffer afterwards does not separate them: a
    permanent bulk failure empties it exactly as a successful flush does. So
    the backend answers in the type it raises -- see *What a failed commit
    says about references* in ``docs/design/PurgeRecoveryContract.md``.
    """

    def _kv(self, global_config, embed_func, workspace="test"):
        return OpenSearchKVStorage(
            namespace="text_chunks",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    def _vector(self, global_config, embed_func, workspace="test"):
        return OpenSearchVectorDBStorage(
            namespace="entities",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
            meta_fields={"content"},
        )

    @pytest.mark.asyncio
    async def test_a_bulk_transport_failure_says_it_lost_nothing(
        self, global_config, embed_func, mock_client
    ):
        """The buffer edits come after the bulk, so every op replays."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.side_effect = OpenSearchException("bulk died mid-stream")
                s = self._kv(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "v1"}})

                with pytest.raises(OpenSearchReferencesIntactError):
                    await s.index_done_callback()

                assert "k1" in s._pending_upserts, (
                    "the raise claimed nothing was lost while the operation was "
                    "gone from the buffer"
                )

    @pytest.mark.asyncio
    async def test_a_permanent_failure_makes_no_such_claim(
        self, global_config, embed_func, mock_client
    ):
        """A permanent 4xx op is removed from the buffer before the raise."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (
                    0,
                    [
                        {
                            "index": {
                                "_id": "k1",
                                "status": 400,
                                "error": {"type": "mapper_parsing_exception"},
                            }
                        }
                    ],
                )
                s = self._kv(global_config, embed_func)
                await s.initialize()
                await s.upsert({"k1": {"content": "v1"}})

                with pytest.raises(RuntimeError) as excinfo:
                    await s.index_done_callback()

                assert not isinstance(excinfo.value, OpenSearchReferencesIntactError), (
                    "a dropped operation was reported as a reference-safe raise"
                )
                assert flush_may_have_lost_reference(excinfo.value) is True

    @pytest.mark.asyncio
    async def test_a_missing_index_on_refresh_still_makes_no_claim(
        self, global_config, embed_func, mock_client
    ):
        """The missing-index branch returns; it must not start raising."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._kv(global_config, embed_func)
                await s.initialize()
                mock_client.indices.refresh = AsyncMock(
                    side_effect=NotFoundError(404, "index_not_found_exception", {})
                )
                await s.upsert({"k1": {"content": "v1"}})

                await s.index_done_callback()

                assert s._index_ready is False

    @pytest.mark.asyncio
    async def test_the_vector_storage_answers_the_same_way(
        self, global_config, embed_func, mock_client
    ):
        """Same flush/refresh shape, same two answers.

        No caller branches on a vector commit's answer today -- the reference
        carrier is a KV namespace -- but the contract belongs to the storage
        layer rather than to one namespace.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.side_effect = OpenSearchException("bulk died mid-stream")
                s = self._vector(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "x"}})

                with pytest.raises(OpenSearchReferencesIntactError):
                    await s.index_done_callback()

                assert "v1" in s._pending_vector_docs

                mock_bulk.side_effect = None
                mock_bulk.return_value = (1, [])
                mock_client.indices.refresh = AsyncMock(
                    side_effect=OpenSearchException("transient refresh failure")
                )
                with pytest.raises(OpenSearchReferencesIntactError):
                    await s.index_done_callback()

                assert len(s._pending_vector_docs) == 0


# ---------------------------------------------------------------------------
# DocStatus Storage
# ---------------------------------------------------------------------------


class TestDocStatusStorage:
    """Tests for OpenSearchDocStatusStorage including aggregations, pagination, and data normalization."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchDocStatusStorage(
            namespace="doc_status",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "existing_mapping, expect_put",
        [
            pytest.param(None, False, id="created"),
            pytest.param({}, True, id="legacy_index_updated"),
            pytest.param({"date_detection": False}, False, id="already_off"),
        ],
    )
    async def test_initialize_turns_date_detection_off(
        self, global_config, embed_func, mock_client, existing_mapping, expect_put
    ):
        """Dynamic fields (such as content_summary) must not be typed as dates,
        while explicitly mapped created_at/updated_at remain date fields."""
        s = self._make(global_config, embed_func)
        if existing_mapping is not None:
            mock_client.indices.exists = AsyncMock(return_value=True)
            mock_client.indices.get_mapping = AsyncMock(
                return_value={
                    s._index_name: {
                        "mappings": {
                            **existing_mapping,
                            "_meta": _workspace_index_meta(
                                s.workspace, s.final_namespace
                            ),
                            "properties": {
                                "content_hash": {"type": "keyword"},
                                "__mirrored_id": {"type": "keyword"},
                                "created_at": {"type": "date"},
                                "updated_at": {"type": "date"},
                            },
                        }
                    }
                }
            )
            mock_client.count = AsyncMock(return_value={"count": 0})
        mock_client.indices.put_mapping = AsyncMock()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            await s.initialize()
        if existing_mapping is None:
            mappings = mock_client.indices.create.call_args.kwargs["body"]["mappings"]
            assert (mappings["dynamic"], mappings["date_detection"]) == (True, False)
            assert mappings["properties"]["created_at"] == {"type": "date"}
            assert mappings["properties"]["updated_at"] == {"type": "date"}
        else:
            mock_client.indices.create.assert_not_awaited()
        puts = [
            c.kwargs
            for c in mock_client.indices.put_mapping.await_args_list
            if "date_detection" in c.kwargs["body"]
        ]
        expected = [{"index": s._index_name, "body": {"date_detection": False}}]
        assert puts == (expected if expect_put else [])

    @pytest.mark.asyncio
    async def test_get_by_id(self, global_config, embed_func, mock_client):
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": "doc-abc",
                        "found": True,
                        "_source": {"status": "processed", "file_path": "/a.txt"},
                    }
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            doc = await s.get_by_id("doc-abc")
            assert doc["status"] == "processed"
            assert doc["_id"] == "doc-abc"
            mock_client.mget.assert_awaited_once_with(
                index=s._index_name, body={"ids": ["doc-abc"]}
            )

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, global_config, embed_func, mock_client):
        mock_client.mget = AsyncMock(
            return_value={"docs": [{"_id": "missing", "found": False}]}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_by_id("missing") is None
            mock_client.get.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_upsert_sets_chunks_list_default(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"d1": {"status": "pending"}})
                actions = mock_bulk.call_args[0][1]
                assert actions[0]["_source"]["chunks_list"] == []

    @pytest.mark.asyncio
    async def test_upsert_raises_on_bulk_item_failures(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (
                    0,
                    [
                        {
                            "index": {
                                "_id": "d1",
                                "status": 400,
                                "error": {
                                    "type": "mapper_parsing_exception",
                                    "reason": "bad status",
                                },
                            }
                        },
                        {"index": {"_id": "d2", "status": 503, "error": "down"}},
                    ],
                )
                s = self._make(global_config, embed_func)
                await s.initialize()
                with pytest.raises(RuntimeError) as excinfo:
                    await s.upsert(
                        {"d1": {"status": "pending"}, "d2": {"status": "pending"}}
                    )
        error_text = str(excinfo.value)
        assert "doc-status ops failed" in error_text
        assert "1 retryable" in error_text
        assert "1 non-retryable" in error_text
        assert "d1" in error_text
        assert "d2" in error_text
        assert "status=400" in error_text
        assert "bad status" in error_text

    @pytest.mark.asyncio
    async def test_get_status_counts(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 0}},
                "aggregations": {
                    "status_counts": {
                        "buckets": [
                            {"key": "processed", "doc_count": 3},
                            {"key": "pending", "doc_count": 1},
                        ]
                    }
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            counts = await s.get_status_counts()
            assert counts == {"processed": 3, "pending": 1}

    @pytest.mark.asyncio
    async def test_get_all_status_counts_includes_all(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 0}},
                "aggregations": {
                    "status_counts": {
                        "buckets": [
                            {"key": "processed", "doc_count": 5},
                            {"key": "failed", "doc_count": 2},
                        ]
                    }
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            counts = await s.get_all_status_counts()
            assert counts["all"] == 7
            assert counts["processed"] == 5

    @pytest.mark.asyncio
    async def test_get_docs_by_statuses(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "d1",
                            "_source": {
                                "status": "processed",
                                "file_path": "/a.txt",
                                "content_summary": "s",
                                "content_length": 10,
                                "chunks_count": 1,
                                "created_at": 100,
                                "updated_at": 200,
                            },
                            "sort": ["d1"],
                        },
                    ],
                    "total": {"value": 1},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.get_docs_by_statuses(
                [DocStatus.PROCESSED, DocStatus.FAILED]
            )
            assert "d1" in result
            assert isinstance(result["d1"], DocProcessingStatus)
            # Every requested status reaches the query, not just the first.
            body = mock_client.search.await_args.kwargs["body"]
            assert body["query"] == {"terms": {"status": ["processed", "failed"]}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sort_field, primary_sort",
        [
            ("updated_at", "updated_at"),
            # ``_id`` is not sortable once ``indices.id_field_data.enabled``
            # is off; the id column must sort on the mirrored keyword.
            ("id", "__mirrored_id"),
        ],
    )
    async def test_get_docs_paginated(
        self, global_config, embed_func, mock_client, sort_field, primary_sort
    ):
        """Page 1 returns results directly without search_after."""
        mock_client.count = AsyncMock(return_value={"count": 50})
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "d1",
                            "_source": {
                                "status": "processed",
                                "file_path": "/a.txt",
                                "content_summary": "s",
                                "content_length": 10,
                                "chunks_count": 1,
                                "created_at": 100,
                                "updated_at": 200,
                            },
                            "sort": [200, "d1"],
                        },
                    ],
                    "total": {"value": 50},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            docs, total = await s.get_docs_paginated(
                page=1, page_size=10, sort_field=sort_field
            )
            assert total == 50
            assert len(docs) == 1
            assert docs[0][0] == "d1"
            # Page 1: no search_after needed, single search call
            assert mock_client.search.await_count == 1
            body = mock_client.search.call_args.kwargs.get(
                "body"
            ) or mock_client.search.call_args[1].get("body", {})
            assert "search_after" not in body
            assert body["sort"][0] == {primary_sort: {"order": "desc"}}

    @pytest.mark.asyncio
    async def test_get_docs_paginated_page2_uses_search_after(
        self, global_config, embed_func, mock_client
    ):
        """Page 2 skips page 1 results via search_after."""
        mock_client.count = AsyncMock(return_value={"count": 50})
        call_count = {"n": 0}

        async def search_side_effect(*args, **kwargs):
            call_count["n"] += 1
            body = kwargs.get("body", {})
            if "search_after" not in body:
                # First call: skip batch
                return {
                    "hits": {
                        "hits": [
                            {
                                "_id": f"skip{i}",
                                "_source": {
                                    "status": "processed",
                                    "file_path": f"/{i}.txt",
                                    "content_summary": "s",
                                    "content_length": 1,
                                    "chunks_count": 1,
                                    "created_at": 100,
                                    "updated_at": 100 + i,
                                },
                                "sort": [100 + i, f"skip{i}"],
                            }
                            for i in range(10)
                        ],
                        "total": {"value": 50},
                    }
                }
            else:
                # Second call: actual page
                return {
                    "hits": {
                        "hits": [
                            {
                                "_id": "page2_doc",
                                "_source": {
                                    "status": "pending",
                                    "file_path": "/p2.txt",
                                    "content_summary": "s",
                                    "content_length": 1,
                                    "chunks_count": 1,
                                    "created_at": 200,
                                    "updated_at": 300,
                                },
                                "sort": [300, "page2_doc"],
                            }
                        ],
                        "total": {"value": 50},
                    }
                }

        mock_client.search = AsyncMock(side_effect=search_side_effect)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            docs, total = await s.get_docs_paginated(page=2, page_size=10)
            assert total == 50
            assert len(docs) == 1
            assert docs[0][0] == "page2_doc"
            # 2 search calls: 1 skip + 1 fetch
            assert mock_client.search.await_count == 2

    @pytest.mark.asyncio
    async def test_get_docs_paginated_empty_index(
        self, global_config, embed_func, mock_client
    ):
        """Empty index returns empty list with total 0."""
        mock_client.count = AsyncMock(return_value={"count": 0})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            docs, total = await s.get_docs_paginated(page=1, page_size=10)
            assert total == 0
            assert docs == []
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_docs_paginated_page_beyond_total(
        self, global_config, embed_func, mock_client
    ):
        """Requesting a page beyond total docs returns empty list."""
        mock_client.count = AsyncMock(return_value={"count": 5})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            docs, total = await s.get_docs_paginated(page=100, page_size=10)
            assert total == 5
            assert docs == []
            # Answered from the count alone: no PIT is opened to skip pages.
            mock_client.create_pit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_docs_paginated_with_status_filter(
        self, global_config, embed_func, mock_client
    ):
        """Status filter is passed as term query."""
        mock_client.count = AsyncMock(return_value={"count": 3})
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 3}},
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            docs, total = await s.get_docs_paginated(
                status_filter=DocStatus.PROCESSED, page=1, page_size=10
            )
            assert total == 3
            # Verify count query used the status filter
            count_body = mock_client.count.call_args.kwargs.get("body", {})
            assert count_body["query"] == {"term": {"status": "processed"}}

    @pytest.mark.asyncio
    async def test_get_docs_paginated_with_status_filters(
        self, global_config, embed_func, mock_client
    ):
        """Multi-status filters are passed as terms query and override status_filter."""
        mock_client.count = AsyncMock(return_value={"count": 2})
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 2}},
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            docs, total = await s.get_docs_paginated(
                status_filter=DocStatus.PROCESSED,
                status_filters=[DocStatus.PARSING, DocStatus.ANALYZING],
                page=1,
                page_size=10,
            )
            assert total == 2
            assert docs == []
            count_body = mock_client.count.call_args.kwargs.get("body", {})
            assert count_body["query"] == {
                "terms": {"status": ["analyzing", "parsing"]}
            }

    @pytest.mark.asyncio
    async def test_get_doc_by_file_path(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "d1",
                            "_source": {
                                "file_path": "/test.txt",
                                "status": "processed",
                            },
                        },
                    ],
                    "total": {"value": 1},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            doc = await s.get_doc_by_file_path("/test.txt")
            assert doc is not None
            assert doc["_id"] == "d1"

    @pytest.mark.asyncio
    async def test_get_doc_by_file_path_not_found(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 0}},
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_doc_by_file_path("/nope.txt") is None

    @pytest.mark.asyncio
    async def test_get_doc_by_file_basename_returns_tuple_on_hit(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "doc-1",
                            "_source": {
                                "file_path": "report.pdf",
                                "status": "processed",
                            },
                        },
                    ],
                    "total": {"value": 1},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.get_doc_by_file_basename("report.pdf")
            assert result is not None
            doc_id, doc = result
            assert doc_id == "doc-1"
            assert doc["file_path"] == "report.pdf"
            body = mock_client.search.call_args.kwargs.get(
                "body"
            ) or mock_client.search.call_args[1].get("body", {})
            # Primary-only lookup: duplicate markers are excluded via must_not
            # so filename dedup never matches a dup-* row.
            assert body["query"] == {
                "bool": {
                    "filter": [{"term": {"file_path": "report.pdf"}}],
                    "must_not": [{"term": {"metadata.is_duplicate": True}}],
                }
            }

    @pytest.mark.asyncio
    async def test_get_doc_by_file_basename_empty_short_circuits(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.search.reset_mock()
            assert await s.get_doc_by_file_basename("") is None
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_doc_by_file_basename_unknown_source_sentinel(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.search.reset_mock()
            assert await s.get_doc_by_file_basename("unknown_source") is None
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_doc_by_file_basename_miss_returns_none(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            return_value={"hits": {"hits": [], "total": {"value": 0}}}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_doc_by_file_basename("missing.pdf") is None

    @pytest.mark.asyncio
    async def test_get_doc_by_content_hash_empty_short_circuits(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.search.reset_mock()
            assert await s.get_doc_by_content_hash("") is None
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_ensure_content_hash_mapping_added_when_missing(
        self, global_config, embed_func, mock_client
    ):
        """Pre-existing indices without content_hash mapping should get one added."""
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={
                "test_doc_status": {
                    "mappings": {
                        "properties": {
                            "__mirrored_id": {"type": "keyword"},
                            "status": {"type": "keyword"},
                            "file_path": {"type": "keyword"},
                        }
                    }
                }
            }
        )
        mock_client.indices.put_mapping = AsyncMock()
        # Healthy tiebreaker coverage: startup audits it unconditionally for a
        # pre-existing index, and this fixture's default count (5) would read as
        # 5 docs missing the value and trigger a backfill.
        mock_client.count = AsyncMock(return_value={"count": 0})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            # Startup also stamps the workspace marker into ``_meta`` on this
            # unmarked pre-existing index, so filter for the content_hash call.
            property_bodies = [
                call.kwargs["body"]
                for call in mock_client.indices.put_mapping.await_args_list
                if "properties" in call.kwargs["body"]
            ]
            assert property_bodies == [
                {"properties": {"content_hash": {"type": "keyword"}}}
            ]

    @pytest.mark.asyncio
    async def test_ensure_content_hash_mapping_skipped_when_present(
        self, global_config, embed_func, mock_client
    ):
        """Indices that already have content_hash mapping should not be touched."""
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={
                "test_doc_status": {
                    "mappings": {
                        "properties": {
                            "__mirrored_id": {"type": "keyword"},
                            "content_hash": {"type": "keyword"},
                        }
                    }
                }
            }
        )
        mock_client.indices.put_mapping = AsyncMock()
        # See the sibling test: the unconditional coverage audit needs a healthy
        # count, or the fixture default (5) reads as 5 missing values.
        mock_client.count = AsyncMock(return_value={"count": 0})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            # Only the workspace ``_meta`` marker may be written; no mapping
            # property is added to an index that already has content_hash.
            property_calls = [
                call
                for call in mock_client.indices.put_mapping.await_args_list
                if "properties" in call.kwargs["body"]
            ]
            assert property_calls == []

    @pytest.mark.asyncio
    async def test_prepare_doc_status_data(self, global_config, embed_func):
        s = self._make(global_config, embed_func)
        raw = {"_id": "x", "status": "processed", "error": "oops"}
        data = s._prepare_doc_status_data(raw)
        assert "_id" not in data
        assert data["error_msg"] == "oops"
        assert "error" not in data
        assert data["file_path"] == "no-file-path"
        assert data["metadata"] == {}

    @pytest.mark.asyncio
    async def test_drop_error_marks_index_not_ready_and_next_upsert_recreates_index(
        self, global_config, embed_func, mock_client
    ):
        mock_client.indices.delete = AsyncMock(
            side_effect=OpenSearchException("drop failed")
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                with patch.object(
                    s, "_create_index_if_not_exists", new_callable=AsyncMock
                ) as mock_create:
                    result = await s.drop()
                    assert result["status"] == "error"
                    assert s._index_ready is False
                    await s.upsert({"d1": {"status": "pending"}})
                    mock_create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reads_short_circuit_after_drop(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.drop()

            assert await s.get_all_status_counts() == {}
            assert await s.get_docs_paginated(page=1, page_size=10) == ([], 0)
            assert await s.get_doc_by_file_path("/a.txt") is None
            assert await s.get_docs_by_statuses([DocStatus.PROCESSED]) == {}

            mock_client.count.assert_not_awaited()
            mock_client.search.assert_not_awaited()
            mock_client.create_pit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_read_missing_index_demotes_readiness(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(side_effect=_missing_index_error())
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            assert await s.get_all_status_counts() == {}
            assert await s.get_all_status_counts() == {}
            assert s._index_ready is False
            assert mock_client.search.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["get_status_counts", "get_all_status_counts"])
    async def test_status_counts_raise_on_search_failure(
        self, global_config, embed_func, mock_client, method
    ):
        # Only a missing index means "no documents". Any other failure must
        # raise: ``{}`` reads as zero documents to /documents/status_counts
        # and /metrics, which then report no failed documents and no error.
        mock_client.search = AsyncMock(
            side_effect=OpenSearchException("search_phase_execution_exception")
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            with pytest.raises(OpenSearchException, match="search_phase"):
                await getattr(s, method)()
            assert s._index_ready is True


# ---------------------------------------------------------------------------
# Graph Storage
# ---------------------------------------------------------------------------


class TestGraphStorage:
    """Tests for OpenSearchGraphStorage node/edge CRUD, batch ops, BFS, and label queries."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchGraphStorage(
            namespace="chunk_entity_relation",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "existing_mapping, expect_put",
        [
            pytest.param(None, False, id="created"),
            pytest.param({}, True, id="legacy_index_updated"),
            pytest.param({"date_detection": False}, False, id="already_off"),
        ],
    )
    async def test_initialize_turns_date_detection_off(
        self, global_config, embed_func, mock_client, existing_mapping, expect_put
    ):
        """Both node and edge graph indexes disable date_detection on creation
        and in place on pre-existing indexes."""
        s = self._make(global_config, embed_func)
        if existing_mapping is not None:
            mock_client.indices.exists = AsyncMock(return_value=True)

            async def _get_mapping(index):
                meta = _workspace_index_meta(s.workspace, s.final_namespace)
                if index == s._edges_index:
                    meta = {
                        **meta,
                        "lightrag_edge_endpoints_ready": True,
                        "lightrag_canonical_edge_id": True,
                    }
                return {
                    index: {
                        "mappings": {
                            **existing_mapping,
                            "_meta": meta,
                            "properties": {
                                "endpoints": {"type": "keyword"},
                            },
                        }
                    }
                }

            mock_client.indices.get_mapping = AsyncMock(side_effect=_get_mapping)
        mock_client.indices.put_mapping = AsyncMock()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            await s.initialize()
        if existing_mapping is None:
            assert mock_client.indices.create.await_count == 2
            for call in mock_client.indices.create.await_args_list:
                mappings = call.kwargs["body"]["mappings"]
                assert (mappings["dynamic"], mappings["date_detection"]) == (
                    True,
                    False,
                )
        else:
            mock_client.indices.create.assert_not_awaited()
        puts = [
            c.kwargs
            for c in mock_client.indices.put_mapping.await_args_list
            if "date_detection" in c.kwargs["body"]
        ]
        expected = [
            {"index": s._nodes_index, "body": {"date_detection": False}},
            {"index": s._edges_index, "body": {"date_detection": False}},
        ]
        assert puts == (expected if expect_put else [])

    @pytest.mark.asyncio
    async def test_has_edge(self, global_config, embed_func, mock_client):
        # has_edge point-checks the single canonical _id via exists().
        mock_client.exists = AsyncMock(return_value=True)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.has_edge("A", "B") is True
            mock_client.exists.assert_awaited_once_with(
                index=s._edges_index, id=_canonical_edge_id("A", "B")
            )
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_node(self, global_config, embed_func, mock_client):
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": "Alice",
                        "found": True,
                        "_source": {
                            "entity_type": "person",
                            "description": "A researcher",
                        },
                    }
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            node = await s.get_node("Alice")
            assert node["entity_type"] == "person"
            assert node["_id"] == "Alice"
            mock_client.mget.assert_awaited_once_with(
                index=s._nodes_index, body={"ids": ["Alice"]}
            )

    @pytest.mark.asyncio
    async def test_get_node_not_found(self, global_config, embed_func, mock_client):
        mock_client.mget = AsyncMock(
            return_value={"docs": [{"_id": "Nobody", "found": False}]}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_node("Nobody") is None
            mock_client.get.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_edge(self, global_config, embed_func, mock_client):
        # get_edge reads the single canonical _id via mget (translog real-time).
        canonical = _canonical_edge_id("A", "B")
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": canonical,
                        "found": True,
                        "_source": {
                            "source_node_id": "A",
                            "target_node_id": "B",
                            "weight": 1.0,
                        },
                    },
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            edge = await s.get_edge("A", "B")
            assert edge is not None
            assert edge["weight"] == 1.0
            assert edge["_id"] == canonical
            mock_client.mget.assert_awaited_once_with(
                index=s._edges_index, body={"ids": [canonical]}
            )

    @pytest.mark.asyncio
    async def test_get_node_edges(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "e1",
                            "_source": {"source_node_id": "A", "target_node_id": "B"},
                            "sort": [1],
                        },
                        {
                            "_id": "e2",
                            "_source": {"source_node_id": "C", "target_node_id": "A"},
                            "sort": [2],
                        },
                    ],
                    "total": {"value": 2},
                },
            }
        )
        # get_node_edges confirms the node exists before scanning edges (an id
        # that only appears as an edge target may have no node document), and
        # the shared fixture defaults exists() to False.
        mock_client.exists = AsyncMock(return_value=True)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            edges = await s.get_node_edges("A")
            # Both directions: an edge where the node is the TARGET counts too.
            assert edges == [("A", "B"), ("C", "A")]

    @pytest.mark.asyncio
    async def test_node_degrees_batch(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 0}},
                "aggregations": {
                    # Each degree aggregation is a `filter` wrapping the terms
                    # agg, so its buckets sit one level down under "ids".
                    "source_degrees": {
                        "ids": {"buckets": [{"key": "A", "doc_count": 2}]}
                    },
                    "target_degrees": {
                        "ids": {
                            "buckets": [
                                {"key": "A", "doc_count": 1},
                                {"key": "B", "doc_count": 3},
                            ]
                        }
                    },
                    "status_counts": {"buckets": []},
                    "src": {"buckets": []},
                    "tgt": {"buckets": []},
                    "degrees": {"buckets": []},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            degrees = await s.node_degrees_batch(["A", "B"])
            assert degrees["A"] == 3  # 2 + 1
            assert degrees["B"] == 3

    @pytest.mark.asyncio
    async def test_upsert_node(self, global_config, embed_func, mock_client):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert_node(
                "Alice", {"entity_type": "person", "source_id": "c1<SEP>c2"}
            )
            mock_client.index.assert_awaited()
            call_kwargs = mock_client.index.call_args
            assert call_kwargs.kwargs["id"] == "Alice"
            body = call_kwargs.kwargs["body"]
            assert body["source_ids"] == ["c1", "c2"]
            assert body["entity_id"] == "Alice"

    @pytest.mark.asyncio
    async def test_upsert_edge_uses_canonical_id_without_reverse_lookup(
        self, global_config, embed_func, mock_client
    ):
        """Reciprocal writes land on the same canonical _id, with no
        exists(reverse) probe and no per-write reverse-orientation delete (the
        fail-fast migration already made the index canonical)."""
        # Both endpoints already exist, so no placeholder writes.
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect({"A", "B"}))
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            await s.upsert_edge("A", "B", {"weight": "1.0"})
            await s.upsert_edge("B", "A", {"weight": "2.0"})

            # No reverse-direction existence probe against the edges index any
            # more (has_node still probes the nodes index, that's expected).
            for call in mock_client.exists.await_args_list:
                assert call.kwargs["index"] != s._edges_index
            edge_ids = [
                c.kwargs["id"]
                for c in mock_client.index.await_args_list
                if c.kwargs["index"] == s._edges_index
            ]
            assert edge_ids[0] == edge_ids[1] == _canonical_edge_id("A", "B")
            mock_client.delete.assert_not_awaited()
            # Every edge write carries both ids in `endpoints`, the field the
            # degree ranking aggregates on.
            assert [
                c.kwargs["body"]["endpoints"]
                for c in mock_client.index.await_args_list
                if c.kwargs["index"] == s._edges_index
            ] == [["A", "B"], ["B", "A"]]

    @pytest.mark.asyncio
    async def test_upsert_edges_batch_collapses_reciprocal_edges(
        self, global_config, embed_func, mock_client
    ):
        """Reciprocal edges in one batch collapse to a single canonical action,
        with no extra self-heal delete bulk."""
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect(set()))
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            bulk_calls = []

            async def capture_bulk(_client, actions, *args, **kwargs):
                bulk_calls.append(list(actions))
                return (len(bulk_calls[-1]), [])

            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk",
                new=AsyncMock(side_effect=capture_bulk),
            ):
                await s.upsert_edges_batch(
                    [
                        ("A", "B", {"weight": "1.0"}),
                        ("B", "A", {"weight": "2.0"}),
                    ]
                )

            # Only index ops against the edges index (node-placeholder bulks
            # target the nodes index — filtered out); no delete bulk.
            edge_acts = [
                a for call in bulk_calls for a in call if a["_index"] == s._edges_index
            ]
            index_actions = [a for a in edge_acts if a["_op_type"] == "index"]
            assert not [a for a in edge_acts if a["_op_type"] == "delete"]
            assert len(index_actions) == 1
            assert index_actions[0]["_id"] == _canonical_edge_id("A", "B")
            # last-write-wins within the batch
            assert index_actions[0]["_source"]["weight"] == "2.0"
            assert index_actions[0]["_source"]["endpoints"] == ["B", "A"]

            # BOTH endpoints get a placeholder node, not just the sources: a
            # target-only endpoint would carry edges with no node document.
            node_ids = sorted(
                a["_id"]
                for call in bulk_calls
                for a in call
                if a["_index"] == s._nodes_index
            )
            assert node_ids == ["A", "B"]

    @pytest.mark.asyncio
    async def test_migrate_edges_to_canonical_id_reindexes_legacy_docs(
        self, global_config, embed_func, mock_client
    ):
        """A legacy non-canonical doc is reindexed onto its canonical _id and
        the stale id is deleted; the index is flagged so it runs once."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": "edge-legacy-noncanonical",
                            "_source": {
                                "source_node_id": "A",
                                "target_node_id": "B",
                                "weight": 1.0,
                            },
                        }
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()

        bulk_calls = []

        async def capture_bulk(_client, actions, *args, **kwargs):
            bulk_calls.append(list(actions))
            return (len(bulk_calls[-1]), [])

        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk",
            new=AsyncMock(side_effect=capture_bulk),
        ):
            await s._migrate_edges_to_canonical_id_if_needed()

        canonical = _canonical_edge_id("A", "B")
        # Two phases: create bulk, then delete bulk.
        all_actions = [a for call in bulk_calls for a in call]
        create_ops = [a for a in all_actions if a["_op_type"] == "create"]
        delete_ops = [a for a in all_actions if a["_op_type"] == "delete"]
        # Insert-only create (never clobber a concurrent live canonical write).
        assert not [a for a in all_actions if a["_op_type"] == "index"]
        assert create_ops[0]["_id"] == canonical
        assert create_ops[0]["_source"]["source_node_id"] == "A"
        assert delete_ops[0]["_id"] == "edge-legacy-noncanonical"

        # Completion flag persisted via _meta.
        put_body = mock_client.indices.put_mapping.await_args.kwargs["body"]
        assert put_body["_meta"][_EDGE_ID_CANONICAL_META_FLAG] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "create_errors, delete_errors, expect_raise",
        # The clean run is pinned by
        # test_migrate_edges_to_canonical_id_reindexes_legacy_docs, a failed
        # create by test_migrate_edges_fail_fast_preserves_source_when_create_fails.
        [
            # stale source already removed by another run — benign 404.
            ([], [{"delete": {"_id": "edge-old", "status": 404}}], False),
            # delete genuinely failed — fail fast, no flag.
            ([], [{"delete": {"_id": "edge-old", "status": 500}}], True),
        ],
    )
    async def test_migrate_edges_phase_error_handling(
        self,
        global_config,
        embed_func,
        mock_client,
        create_errors,
        delete_errors,
        expect_raise,
    ):
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": "edge-old",
                            "_source": {"source_node_id": "A", "target_node_id": "B"},
                        }
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()

        # First async_bulk call is the create phase, second is the delete phase.
        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk",
            new=AsyncMock(side_effect=[(1, create_errors), (1, delete_errors)]),
        ):
            if expect_raise:
                # Fail fast: the migration raises so startup aborts, flag unset.
                with pytest.raises(RuntimeError):
                    await s._migrate_edges_to_canonical_id_if_needed()
                mock_client.indices.put_mapping.assert_not_awaited()
            else:
                await s._migrate_edges_to_canonical_id_if_needed()
                mock_client.indices.put_mapping.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_migrate_edges_fail_fast_preserves_source_when_create_fails(
        self, global_config, embed_func, mock_client
    ):
        """A non-benign create failure raises BEFORE any delete, so the source
        row survives and the unflagged retry can rebuild the edge."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": "edge-old",
                            "_source": {"source_node_id": "A", "target_node_id": "B"},
                        }
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()

        canonical = _canonical_edge_id("A", "B")
        bulk_calls = []

        async def capture_bulk(_client, actions, *args, **kwargs):
            acts = list(actions)
            bulk_calls.append(acts)
            if acts and acts[0]["_op_type"] == "create":
                return (0, [{"create": {"_id": canonical, "status": 503}}])
            return (len(acts), [])

        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk",
            new=AsyncMock(side_effect=capture_bulk),
        ):
            with pytest.raises(RuntimeError):
                await s._migrate_edges_to_canonical_id_if_needed()

        # No delete bulk was issued (raise happened first), and the index stays
        # unflagged for the next startup's retry.
        all_actions = [a for call in bulk_calls for a in call]
        assert not [a for a in all_actions if a["_op_type"] == "delete"]
        mock_client.indices.put_mapping.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_migrate_merges_reverse_payload_into_canonical_on_conflict(
        self, global_config, embed_func, mock_client
    ):
        """A reciprocal duplicate (create 409) merges the reverse doc's relation
        payload into the existing canonical before deleting the reverse — no
        evidence lost, mirroring the Mongo dedupe merge."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        canonical = _canonical_edge_id("A", "B")
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        # Scroll yields the reverse-orientation doc with its own payload.
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": "edge-reverse",
                            "_source": {
                                "source_node_id": "B",
                                "target_node_id": "A",
                                "description": "d2",
                                "keywords": "beta,gamma",
                                "weight": 2.0,
                                "source_ids": ["c2"],
                                "file_path": "f2",
                            },
                        }
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()
        # The existing canonical (forward) doc with distinct payload.
        mock_client.get = AsyncMock(
            return_value={
                "_id": canonical,
                "_seq_no": 7,
                "_primary_term": 1,
                "_source": {
                    "source_node_id": "A",
                    "target_node_id": "B",
                    "description": "d1",
                    "keywords": "alpha,beta",
                    "weight": 1.0,
                    "source_ids": ["c1"],
                    "file_path": "f1",
                },
            }
        )
        mock_client.index = AsyncMock()

        async def capture_bulk(_client, actions, *args, **kwargs):
            acts = list(actions)
            if acts and acts[0]["_op_type"] == "create":
                # canonical already exists -> 409 conflict
                return (0, [{"create": {"_id": canonical, "status": 409}}])
            return (len(acts), [])

        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk",
            new=AsyncMock(side_effect=capture_bulk),
        ):
            await s._migrate_edges_to_canonical_id_if_needed()

        # Merged write goes to the canonical id with optimistic concurrency.
        index_kwargs = mock_client.index.await_args.kwargs
        assert index_kwargs["id"] == canonical
        assert index_kwargs["if_seq_no"] == 7
        assert index_kwargs["if_primary_term"] == 1
        merged = index_kwargs["body"]
        assert merged["description"] == "d1<SEP>d2"  # both descriptions kept
        assert merged["keywords"] == "alpha,beta,gamma"  # comma set-union
        assert merged["weight"] == 3.0  # summed (1.0 + 2.0)
        assert merged["source_ids"] == ["c1", "c2"]  # provenance unioned
        assert merged["file_path"] == "f1<SEP>f2"
        # Direction fields kept from the surviving canonical doc.
        assert merged["source_node_id"] == "A"
        mock_client.indices.put_mapping.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_merge_into_canonical_retries_on_version_conflict(
        self, global_config, embed_func, mock_client
    ):
        """A concurrent write (version conflict) is not clobbered: the merge
        re-reads and retries."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.get = AsyncMock(
            return_value={
                "_id": "edge-canon",
                "_seq_no": 1,
                "_primary_term": 1,
                "_source": {"source_node_id": "A", "target_node_id": "B"},
            }
        )
        mock_client.index = AsyncMock(
            side_effect=[ConflictError(409, "version_conflict", {}), None]
        )

        await s._merge_into_canonical_edge(
            "edge-canon", [("edge-rev9", {"source_id": "c9"})]
        )

        assert mock_client.get.await_count == 2  # re-read after the conflict
        assert mock_client.index.await_count == 2
        # Folded only after the write that finally succeeds (post-conflict).
        mock_client.delete.assert_awaited_once_with(
            index=s._edges_index, id="edge-rev9"
        )

    @pytest.mark.asyncio
    async def test_merge_into_canonical_recreates_when_canonical_vanished(
        self, global_config, embed_func, mock_client
    ):
        """If the canonical doc disappears between the create-409 and the merge
        GET, recreate it from the (merged) reverse sources rather than crashing."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.get = AsyncMock(side_effect=NotFoundError(404, "not_found", {}))
        mock_client.index = AsyncMock()

        await s._merge_into_canonical_edge(
            "edge-canon",
            [
                (
                    "edge-rev1",
                    {"source_ids": ["c1"], "weight": 1.0, "source_node_id": "A"},
                ),
                ("edge-rev2", {"source_ids": ["c2"], "weight": 2.0}),
            ],
        )

        # Recreated with a plain index (no optimistic concurrency to honour —
        # there is no current version) carrying the merged reverse payload.
        kwargs = mock_client.index.await_args.kwargs
        assert kwargs["id"] == "edge-canon"
        assert "if_seq_no" not in kwargs
        body = kwargs["body"]
        assert body["source_ids"] == ["c1", "c2"]
        assert body["weight"] == 3.0  # summed across both reverse sources
        assert body["source_node_id"] == "A"  # base reverse-source fields kept
        # Both folded reverse docs are deleted so a re-scan never re-folds them.
        deleted_ids = {c.kwargs["id"] for c in mock_client.delete.await_args_list}
        assert deleted_ids == {"edge-rev1", "edge-rev2"}

    @pytest.mark.asyncio
    async def test_merge_into_canonical_aborts_after_persistent_conflicts(
        self, global_config, embed_func, mock_client
    ):
        """Persistent version conflicts abort startup (fail-safe: raised before
        any delete) rather than silently giving up."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.get = AsyncMock(
            return_value={
                "_id": "edge-canon",
                "_seq_no": 1,
                "_primary_term": 1,
                "_source": {"source_node_id": "A", "target_node_id": "B"},
            }
        )
        mock_client.index = AsyncMock(
            side_effect=ConflictError(409, "version_conflict", {})
        )

        with pytest.raises(RuntimeError, match="could not merge into edge-canon"):
            await s._merge_into_canonical_edge(
                "edge-canon", [("edge-rev9", {"source_id": "c9"})]
            )
        assert mock_client.index.await_count == 3  # bounded retries
        # The reverse doc is never deleted while its evidence is unmerged.
        mock_client.delete.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_migrate_merges_multiple_reverse_docs_into_one_canonical(
        self, global_config, embed_func, mock_client
    ):
        """When 3+ legacy docs map to one canonical pair, every 409'd reverse
        source is folded in — not just the last one (no evidence dropped)."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        canonical = _canonical_edge_id("A", "B")
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        # Two reverse-orientation docs (distinct old ids) for the same pair, each
        # with its own provenance, both non-canonical so both end up pending.
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": "edge-rev1",
                            "_source": {
                                "source_node_id": "B",
                                "target_node_id": "A",
                                "source_ids": ["c2"],
                                "weight": 2.0,
                            },
                        },
                        {
                            "_id": "edge-rev2",
                            "_source": {
                                "source_node_id": "B",
                                "target_node_id": "A",
                                "source_ids": ["c3"],
                                "weight": 3.0,
                            },
                        },
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()
        mock_client.get = AsyncMock(
            return_value={
                "_id": canonical,
                "_seq_no": 7,
                "_primary_term": 1,
                "_source": {
                    "source_node_id": "A",
                    "target_node_id": "B",
                    "source_ids": ["c1"],
                    "weight": 1.0,
                },
            }
        )
        mock_client.index = AsyncMock()

        async def capture_bulk(_client, actions, *args, **kwargs):
            acts = list(actions)
            if acts and acts[0]["_op_type"] == "create":
                # First create wins the insert; the second 409s on the same id.
                return (1, [{"create": {"_id": canonical, "status": 409}}])
            return (len(acts), [])

        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk",
            new=AsyncMock(side_effect=capture_bulk),
        ):
            await s._migrate_edges_to_canonical_id_if_needed()

        # A single merge write into the canonical folds in *both* reverse docs.
        assert mock_client.index.await_count == 1
        merged = mock_client.index.await_args.kwargs["body"]
        assert merged["source_ids"] == ["c1", "c2", "c3"]  # all provenance kept
        assert merged["weight"] == 6.0  # 1.0 + 2.0 + 3.0 summed

    @pytest.mark.asyncio
    async def test_migrate_premerges_same_canonical_docs_into_one_create(
        self, global_config, embed_func, mock_client
    ):
        """When several non-canonical docs map to a canonical that does NOT yet
        exist, the batch issues ONE pre-merged create (not one per doc). This
        avoids the intra-batch create race where one doc wins the insert and the
        rest 409, then folding the 409'd docs re-merges the create winner and
        double-counts its weight. The single create carries the summed-once
        weight and no merge-into-canonical write happens."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        canonical = _canonical_edge_id("A", "B")
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        # Two reverse-orientation docs for the same pair, both non-canonical.
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": "edge-rev1",
                            "_source": {
                                "source_node_id": "B",
                                "target_node_id": "A",
                                "source_ids": ["c2"],
                                "weight": 2.0,
                            },
                        },
                        {
                            "_id": "edge-rev2",
                            "_source": {
                                "source_node_id": "B",
                                "target_node_id": "A",
                                "source_ids": ["c3"],
                                "weight": 3.0,
                            },
                        },
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()
        mock_client.index = AsyncMock()

        created = []

        async def capture_bulk(_client, actions, *args, **kwargs):
            acts = list(actions)
            if acts and acts[0]["_op_type"] == "create":
                created.extend(acts)
                # Canonical did not pre-exist: the create succeeds (no 409).
                return (len(acts), [])
            return (len(acts), [])

        with patch(
            "lightrag.kg.opensearch_impl.helpers.async_bulk",
            new=AsyncMock(side_effect=capture_bulk),
        ):
            await s._migrate_edges_to_canonical_id_if_needed()

        # Exactly one create for the canonical, carrying the summed-once weight —
        # the create winner is never re-merged, so weight is 5.0, not 7.0.
        create_for_canon = [a for a in created if a["_id"] == canonical]
        assert len(create_for_canon) == 1
        body = create_for_canon[0]["_source"]
        assert body["weight"] == 5.0  # 2.0 + 3.0, counted once
        assert body["source_ids"] == ["c2", "c3"]
        # No fold/merge write into the canonical (no create conflicted).
        mock_client.index.assert_not_awaited()

    def test_merge_edge_payloads_sums_every_fragment_weight(self):
        """Weight is summed across every fragment (base + each duplicate), matching
        operate.py's _merge_edges_then_upsert — including reciprocal duplicates that
        share a source/chunk id, which must NOT be skipped (that undercounts)."""
        # Disjoint provenance -> weights sum.
        disjoint = _merge_edge_payloads(
            [
                {"source_ids": ["c1"], "weight": 1.0},
                {"source_ids": ["c2"], "weight": 2.0},
            ]
        )
        assert disjoint["weight"] == 3.0
        assert disjoint["source_ids"] == ["c1", "c2"]
        # Same-source reciprocal duplicate: both fragments carry separate
        # accumulated weight, so their weights still sum (the regression this
        # guards against silently dropped the duplicate's weight here).
        same_source = _merge_edge_payloads(
            [
                {"source_ids": ["c1"], "weight": 1.0},
                {"source_ids": ["c1"], "weight": 2.0},
            ]
        )
        assert same_source["weight"] == 3.0
        assert same_source["source_ids"] == ["c1"]

    @pytest.mark.asyncio
    async def test_migrate_edges_logs_progress_for_large_scan(
        self, global_config, embed_func, mock_client
    ):
        """Operators get periodic progress lines with an X/total denominator."""
        from unittest.mock import MagicMock

        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={s._edges_index: {"mappings": {}}}
        )
        mock_client.indices.put_mapping = AsyncMock()
        mock_client.count = AsyncMock(return_value={"count": 3})
        # One page of 3 already-canonical edges (nothing to migrate), then end.
        mock_client.search = AsyncMock(
            return_value={
                "_scroll_id": "s1",
                "hits": {
                    "hits": [
                        {
                            "_id": _canonical_edge_id(n, "Z"),
                            "_source": {"source_node_id": n, "target_node_id": "Z"},
                        }
                        for n in ("A", "B", "C")
                    ]
                },
            }
        )
        mock_client.scroll = AsyncMock(
            return_value={"_scroll_id": "s1", "hits": {"hits": []}}
        )
        mock_client.clear_scroll = AsyncMock()

        fake_logger = MagicMock()
        with (
            patch("lightrag.kg.opensearch_impl._EDGE_MIGRATION_PROGRESS_INTERVAL", 2),
            patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk",
                new=AsyncMock(return_value=(0, [])),
            ),
            patch("lightrag.kg.opensearch_impl.logger", fake_logger),
        ):
            await s._migrate_edges_to_canonical_id_if_needed()

        info_lines = [c.args[0] for c in fake_logger.info.call_args_list]
        progress_lines = [m for m in info_lines if "progress: scanned" in m]
        assert progress_lines and "/3" in progress_lines[0]
        # Already-canonical docs need no writes, but the scan still completes.
        assert mock_client.indices.put_mapping.await_count == 1

    @pytest.mark.asyncio
    async def test_migrate_edges_skipped_when_flag_present(
        self, global_config, embed_func, mock_client
    ):
        """Already-migrated indices skip the full scan entirely."""
        s = self._make(global_config, embed_func)
        s.client = mock_client
        mock_client.indices.exists = AsyncMock(return_value=True)
        mock_client.indices.get_mapping = AsyncMock(
            return_value={
                s._edges_index: {
                    "mappings": {"_meta": {_EDGE_ID_CANONICAL_META_FLAG: True}}
                }
            }
        )
        mock_client.indices.put_mapping = AsyncMock()
        mock_client.search = AsyncMock()

        await s._migrate_edges_to_canonical_id_if_needed()

        mock_client.search.assert_not_awaited()
        mock_client.indices.put_mapping.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reads_short_circuit_after_drop(
        self, global_config, embed_func, mock_client
    ):
        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(
            side_effect=Exception("PPL not available")
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.drop()

            graph = await s.get_knowledge_graph("A", max_depth=2)

            assert await s.get_node("A") is None
            assert await s.get_all_labels() == []
            assert await s.has_edge("A", "B") is False
            assert await s.node_degree("A") == 0
            assert len(graph.nodes) == 0
            assert len(graph.edges) == 0

            mock_client.mget.assert_not_awaited()
            mock_client.search.assert_not_awaited()
            mock_client.create_pit.assert_not_awaited()
            mock_client.count.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_read_missing_index_demotes_readiness(
        self, global_config, embed_func, mock_client
    ):
        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(
            side_effect=Exception("PPL not available")
        )
        mock_client.mget = AsyncMock(side_effect=_missing_index_error())
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            assert await s.get_node("A") is None
            assert await s.get_node("A") is None
            assert s._indices_ready is False
            assert mock_client.mget.await_count == 1

    @pytest.mark.asyncio
    async def test_delete_node(self, global_config, embed_func, mock_client):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.delete_node("Alice")
            mock_client.delete_by_query.assert_awaited_once()
            mock_client.delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_remove_nodes(self, global_config, embed_func, mock_client):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (2, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.remove_nodes(["A", "B"])
                mock_client.delete_by_query.assert_awaited_once()
                mock_bulk.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_remove_edges(self, global_config, embed_func, mock_client):
        # remove_edges bulk-deletes one canonical _id per edge; (A,B) and (B,A)
        # share a canonical _id, so they collapse to one op.
        mock_client.bulk = AsyncMock(return_value={"errors": False, "items": []})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.remove_edges([("A", "B"), ("B", "A"), ("C", "D")])
            # 2 distinct canonical edges = 2 delete actions in one bulk call
            mock_client.bulk.assert_awaited_once()
            call_body = mock_client.bulk.call_args.kwargs["body"]
            assert len(call_body) == 2
            assert {op["delete"]["_id"] for op in call_body} == {
                _canonical_edge_id("A", "B"),
                _canonical_edge_id("C", "D"),
            }

    @pytest.mark.asyncio
    async def test_get_all_labels(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    # Shard order, not label order: the result is re-sorted.
                    "hits": [
                        {"_id": "Bob", "sort": [1]},
                        {"_id": "Alice", "sort": [2]},
                    ],
                    "total": {"value": 2},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            labels = await s.get_all_labels()
            assert labels == ["Alice", "Bob"]

    @pytest.mark.asyncio
    async def test_get_popular_labels(self, global_config, embed_func, mock_client):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {"hits": [], "total": {"value": 0}},
                "aggregations": {
                    "src": {
                        "buckets": [
                            {"key": "B", "doc_count": 3},
                            {"key": "A", "doc_count": 2},
                        ]
                    },
                    "tgt": {"buckets": [{"key": "A", "doc_count": 2}]},
                    "degrees": {
                        "buckets": _degree_buckets(
                            [
                                {"key": "B", "doc_count": 3},
                                {"key": "A", "doc_count": 2},
                            ],
                            [{"key": "A", "doc_count": 2}],
                        )
                    },
                    "status_counts": {"buckets": []},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            labels = await s.get_popular_labels(limit=2)
            # Only the summed degree puts A first: 2 out + 2 in = 4 > B's 3.
            assert labels == ["A", "B"]

    @pytest.mark.asyncio
    async def test_get_knowledge_graph_all_backfills_isolated_nodes_when_truncated(
        self, global_config, embed_func, mock_client
    ):
        mock_client.count = AsyncMock(return_value={"count": 5})
        mock_client.search = AsyncMock(
            side_effect=[
                {
                    "hits": {"hits": [], "total": {"value": 1}},
                    "aggregations": {
                        "src": {"buckets": [{"key": "A", "doc_count": 1}]},
                        "tgt": {"buckets": [{"key": "B", "doc_count": 1}]},
                        "degrees": {
                            "buckets": _degree_buckets(
                                [{"key": "A", "doc_count": 1}],
                                [{"key": "B", "doc_count": 1}],
                            )
                        },
                        "status_counts": {"buckets": []},
                    },
                },
                {
                    "hits": {
                        "hits": [
                            {"_id": "A", "sort": [1]},
                            {"_id": "B", "sort": [2]},
                            {"_id": "C", "sort": [3]},
                            {"_id": "D", "sort": [4]},
                            {"_id": "E", "sort": [5]},
                        ],
                        "total": {"value": 5},
                    }
                },
                {
                    "hits": {
                        "hits": [
                            {
                                "_id": "edge-ab",
                                "_source": {
                                    "source_node_id": "A",
                                    "target_node_id": "B",
                                    "relationship": "knows",
                                },
                            }
                        ],
                        "total": {"value": 1},
                    }
                },
            ]
        )
        # Answers the ids actually requested: existence is now resolved before
        # the max_nodes cutoff, so the ranked band and the isolated top-up are
        # separate mgets and a canned fixed-id response would stand in for
        # neither.
        mock_client.mget = AsyncMock(
            side_effect=_mget_by_ids_side_effect(
                {node_id: {"entity_type": "person"} for node_id in "ABCD"}
            )
        )

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            result = await s.get_knowledge_graph("*", max_nodes=4)

            assert result.is_truncated is True
            assert [node.id for node in result.nodes] == ["A", "B", "C", "D"]
            assert len(result.edges) == 1
            assert result.edges[0].source == "A"
            assert result.edges[0].target == "B"
            assert mock_client.create_pit.await_count == 2

    @pytest.mark.asyncio
    async def test_get_knowledge_graph_all_paginates_edges_between_selected_nodes(
        self, global_config, embed_func, mock_client
    ):
        mock_client.count = AsyncMock(return_value={"count": 2})
        first_edge_page = [
            {
                "_id": f"edge-{i}",
                "_source": {
                    "source_node_id": "A",
                    "target_node_id": "B",
                    "relationship": "knows",
                },
                "sort": [i],
            }
            for i in range(10000)
        ]
        mock_client.search = AsyncMock(
            side_effect=[
                {
                    "hits": {
                        "hits": [
                            {"_id": "A"},
                            {"_id": "B"},
                        ],
                        "total": {"value": 2},
                    }
                },
                {"hits": {"hits": first_edge_page, "total": {"value": 10001}}},
                {
                    "hits": {
                        "hits": [
                            {
                                "_id": "edge-last",
                                "_source": {
                                    "source_node_id": "B",
                                    "target_node_id": "A",
                                    "relationship": "knows",
                                },
                                "sort": [10000],
                            }
                        ],
                        "total": {"value": 10001},
                    }
                },
            ]
        )
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {"_id": "A", "found": True, "_source": {"entity_type": "person"}},
                    {"_id": "B", "found": True, "_source": {"entity_type": "person"}},
                ]
            }
        )

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            result = await s.get_knowledge_graph("*", max_nodes=2)

            assert len(result.nodes) == 2
            assert len(result.edges) == 2
            assert {(edge.source, edge.target) for edge in result.edges} == {
                ("A", "B"),
                ("B", "A"),
            }
            assert mock_client.search.await_count == 3

    @pytest.mark.asyncio
    async def test_search_labels_empty_query(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.search_labels("  ") == []
            # Short-circuited before any query (the default mock would also
            # answer an empty list, so the result alone proves nothing).
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_drop_partial_error_marks_indices_not_ready_and_next_upsert_recreates_indices(
        self, global_config, embed_func, mock_client
    ):
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect(set()))
        mock_client.indices.delete = AsyncMock(
            side_effect=[None, OpenSearchException("edges drop failed")]
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with patch.object(
                s, "_create_indices_if_not_exist", new_callable=AsyncMock
            ) as mock_create:
                result = await s.drop()
                assert result["status"] == "error"
                assert "edges drop failed" in result["message"]
                assert s._indices_ready is False
                await s.upsert_edge("A", "B", {"weight": "1.0"})
                mock_create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_drop_treats_missing_graph_indices_as_success(
        self, global_config, embed_func, mock_client
    ):
        mock_client.indices.delete = AsyncMock(
            side_effect=[_missing_index_error(), _missing_index_error()]
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.drop()
            assert result["status"] == "success"
            assert s._indices_ready is False

    @pytest.mark.asyncio
    async def test_construct_graph_node(self, global_config, embed_func):
        s = self._make(global_config, embed_func)
        node = s._construct_graph_node(
            "Alice",
            {
                "entity_type": "person",
                "description": "A researcher",
                "_id": "Alice",
                "entity_id": "Alice",
            },
        )
        assert node.id == "Alice"
        assert "entity_type" in node.properties
        assert "_id" not in node.properties
        # entity_id must be preserved in properties: the WebUI reads
        # properties['entity_id'] to render the node's "Name" row and the
        # neighbour/edge-endpoint labels. Stripping it left the panel nameless.
        assert node.properties["entity_id"] == "Alice"

    @pytest.mark.asyncio
    async def test_construct_graph_edge(self, global_config, embed_func):
        s = self._make(global_config, embed_func)
        edge = s._construct_graph_edge(
            "e1",
            {
                "source_node_id": "A",
                "target_node_id": "B",
                "endpoints": ["A", "B"],
                "relationship": "knows",
                "weight": 1.0,
                "source_ids": ["c1"],
            },
        )
        assert edge.source == "A"
        assert edge.target == "B"
        assert edge.type == "knows"
        # Storage-internal fields stay out of the API and the WebUI edge panel.
        assert edge.properties == {"weight": 1.0}

    @pytest.mark.asyncio
    async def test_bfs_subgraph_start_not_found(
        self, global_config, embed_func, mock_client
    ):
        mock_client.mget = AsyncMock(
            return_value={"docs": [{"_id": "NonExistent", "found": False}]}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.get_knowledge_graph("NonExistent", max_depth=2)
            assert len(result.nodes) == 0
            assert len(result.edges) == 0


class TestGraphPPLDetection:
    """Tests for PPL graphlookup detection and server-side BFS."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchGraphStorage(
            namespace="chunk_entity_relation",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("env_value", [None, "", "ture"])
    async def test_ppl_detected_when_available(
        self, global_config, embed_func, mock_client, monkeypatch, env_value
    ):
        """When PPL endpoint responds successfully, graphlookup should be detected.

        An unset, blank or unrecognized override must keep auto-detection: a
        blank value must not read as ``False``.
        """
        if env_value is None:
            monkeypatch.delenv("OPENSEARCH_USE_PPL_GRAPHLOOKUP", raising=False)
        else:
            monkeypatch.setenv("OPENSEARCH_USE_PPL_GRAPHLOOKUP", env_value)
        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(
            return_value={"datarows": [], "schema": []}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert s._ppl_graphlookup_available is True
            mock_client.transport.perform_request.assert_awaited()

    @pytest.mark.asyncio
    async def test_ppl_not_detected_when_endpoint_fails(
        self, global_config, embed_func, mock_client
    ):
        """When PPL endpoint fails, should fall back to client-side BFS."""
        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(
            side_effect=Exception("PPL not supported")
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert s._ppl_graphlookup_available is False

    @pytest.mark.asyncio
    async def test_env_override_true(self, global_config, embed_func, mock_client):
        # A non-literal spelling: the override must go through get_env_value.
        with patch.dict("os.environ", {"OPENSEARCH_USE_PPL_GRAPHLOOKUP": " Yes "}):
            with patch.object(ClientManager, "get_client", return_value=mock_client):
                s = self._make(global_config, embed_func)
                await s.initialize()
                assert s._ppl_graphlookup_available is True
                # Should NOT have called transport.perform_request for detection
                mock_client.transport.perform_request.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_env_override_false(self, global_config, embed_func, mock_client):
        # A non-literal spelling: the override must go through get_env_value.
        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(
            return_value={"datarows": [], "schema": []}
        )
        with patch.dict("os.environ", {"OPENSEARCH_USE_PPL_GRAPHLOOKUP": "0"}):
            with patch.object(ClientManager, "get_client", return_value=mock_client):
                s = self._make(global_config, embed_func)
                await s.initialize()
                assert s._ppl_graphlookup_available is False

    @pytest.mark.asyncio
    async def test_ppl_bfs_calls_ppl_endpoint(
        self, global_config, embed_func, mock_client
    ):
        """When PPL is available, get_knowledge_graph should use PPL endpoint."""
        mock_client.transport = AsyncMock()
        # PPL response: connected_edges contains dicts with source_node_id/target_node_id
        ppl_response = {
            "schema": [
                {"name": "entity_id", "type": "string"},
                {"name": "connected_edges", "type": "struct"},
            ],
            "datarows": [
                [
                    "A",
                    [  # connected_edges array
                        {
                            "source_node_id": "A",
                            "target_node_id": "B",
                            "weight": 1.0,
                            "_depth": 0,
                        },
                        {
                            "source_node_id": "B",
                            "target_node_id": "C",
                            "weight": 0.5,
                            "_depth": 1,
                        },
                    ],
                ]
            ],
        }
        mock_client.transport.perform_request = AsyncMock(return_value=ppl_response)
        # get_node for start node verification
        mock_client.get = AsyncMock(
            return_value={
                "_id": "A",
                "_source": {"entity_type": "person", "description": "Node A"},
            }
        )
        # mget returns one doc per requested id: the single-id get_node("A")
        # start-node read AND the batch fetch of B/C both go through mget.
        mock_client.mget = AsyncMock(
            side_effect=_mget_by_ids_side_effect(
                {
                    "A": {"entity_type": "person", "description": "Node A"},
                    "B": {"entity_type": "person"},
                    "C": {"entity_type": "person"},
                }
            )
        )
        # search for final edge fetch
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "e1",
                            "_source": {
                                "source_node_id": "A",
                                "target_node_id": "B",
                                "relationship": "knows",
                            },
                        },
                        {
                            "_id": "e2",
                            "_source": {
                                "source_node_id": "B",
                                "target_node_id": "C",
                                "relationship": "knows",
                            },
                        },
                    ],
                    "total": {"value": 2},
                },
                "aggregations": {
                    "status_counts": {"buckets": []},
                    "src": {"buckets": []},
                    "tgt": {"buckets": []},
                    "degrees": {"buckets": []},
                },
            }
        )

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert s._ppl_graphlookup_available is True

            result = await s.get_knowledge_graph("A", max_depth=2)
            assert len(result.nodes) == 3
            assert len(result.edges) == 2
            # Verify PPL was called (2 for detection + 1 for actual query)
            assert mock_client.transport.perform_request.await_count == 3
            # Verify the PPL query uses nodes index as source
            actual_query = mock_client.transport.perform_request.call_args_list[2]
            ppl_query = actual_query.kwargs["body"]["query"]
            assert ppl_query.startswith(f"source = {s._nodes_index} ")

    @pytest.mark.asyncio
    async def test_ppl_bfs_falls_back_on_query_failure(
        self, global_config, embed_func, mock_client
    ):
        """If PPL query fails at runtime, should fall back to client-side BFS."""
        call_count = {"n": 0}

        async def ppl_side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] <= 2:
                # Detection calls succeed
                return {"datarows": [], "schema": []}
            # Actual query fails
            raise Exception("PPL query timeout")

        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(side_effect=ppl_side_effect)
        # A must exist, or _bfs_subgraph_ppl returns at the start-node check
        # before it ever sends the PPL query this test means to fail.
        mock_client.mget = AsyncMock(
            side_effect=_mget_by_ids_side_effect({"A": {"entity_type": "person"}})
        )

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert s._ppl_graphlookup_available is True

            result = await s.get_knowledge_graph("A", max_depth=2)
            # The traversal query was sent and failed...
            assert call_count["n"] == 3
            # ...and the client-side BFS answered instead.
            mock_client.search.assert_awaited()
            assert [node.id for node in result.nodes] == ["A"]

    @pytest.mark.asyncio
    async def test_escape_ppl(self, global_config, embed_func):
        s = self._make(global_config, embed_func)
        assert s._escape_ppl("it's") == "it\\'s"
        assert s._escape_ppl("normal") == "normal"
        assert s._escape_ppl("back\\slash") == "back\\\\slash"
        assert s._escape_ppl("both\\and'quote") == "both\\\\and\\'quote"

    @pytest.mark.asyncio
    async def test_ppl_bfs_depth_zero_returns_start_only(
        self, global_config, embed_func, mock_client
    ):
        """max_depth=0 should return only the start node without PPL query."""
        mock_client.transport = AsyncMock()
        mock_client.transport.perform_request = AsyncMock(
            return_value={"datarows": [], "schema": []}
        )
        # get_node("A") for the start node goes through single-id mget.
        mock_client.mget = AsyncMock(
            side_effect=_mget_by_ids_side_effect({"A": {"entity_type": "person"}})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert s._ppl_graphlookup_available is True
            result = await s.get_knowledge_graph("A", max_depth=0)
            assert len(result.nodes) == 1
            assert result.nodes[0].id == "A"
            assert len(result.edges) == 0
            # PPL query should NOT have been called for the actual traversal (only 2 detection calls)
            assert mock_client.transport.perform_request.await_count == 2

    @pytest.mark.asyncio
    async def test_ppl_bfs_empty_connected_edges(
        self, global_config, embed_func, mock_client
    ):
        """PPL returns no connected edges — should return only start node."""
        mock_client.transport = AsyncMock()
        ppl_response = {
            "schema": [
                {"name": "entity_id", "type": "string"},
                {"name": "connected_edges", "type": "struct"},
            ],
            "datarows": [["A", []]],
        }
        mock_client.transport.perform_request = AsyncMock(return_value=ppl_response)
        # get_node("A") for the start node goes through single-id mget.
        mock_client.mget = AsyncMock(
            side_effect=_mget_by_ids_side_effect({"A": {"entity_type": "person"}})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.get_knowledge_graph("A", max_depth=2)
            assert len(result.nodes) == 1
            assert result.nodes[0].id == "A"
            # Answered from the PPL response itself: a fallback to the
            # client-side BFS would return the same node but search edges.
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_ppl_bfs_ranks_same_depth_nodes_by_degree_then_id(
        self, global_config, embed_func, mock_client
    ):
        """A BFS level that overflows ``max_nodes`` must give up its slots by
        degree descending, then id ascending -- the BaseGraphStorage contract.

        ``_edge_rank_key`` settles which depth a node is reached at, but its
        second term is the edge weight, so same-depth nodes used to be admitted
        in the order their edges happened to sort. Here C and D are both reached
        at depth 1 and only one slot is left: the high-weight edge belongs to D,
        the higher degree to C, so the two rules disagree and the assertion
        below picks the ranking rather than the edge property.
        """
        mock_client.transport = AsyncMock()
        ppl_response = {
            "schema": [
                {"name": "entity_id", "type": "string"},
                {"name": "connected_edges", "type": "struct"},
            ],
            "datarows": [
                [
                    "A",
                    [
                        {
                            "source_node_id": "A",
                            "target_node_id": "C",
                            "weight": 1.0,
                            "_depth": 1,
                        },
                        {
                            "source_node_id": "B",
                            "target_node_id": "D",
                            "weight": 10.0,
                            "_depth": 1,
                        },
                        {
                            "source_node_id": "A",
                            "target_node_id": "B",
                            "weight": 1.0,
                            "_depth": 0,
                        },
                    ],
                ]
            ],
        }
        mock_client.transport.perform_request = AsyncMock(return_value=ppl_response)
        mock_client.mget = AsyncMock(
            side_effect=_mget_by_ids_side_effect(
                {
                    "A": {"entity_type": "person"},
                    "B": {"entity_type": "person"},
                    "C": {"entity_type": "person"},
                    "D": {"entity_type": "person"},
                }
            )
        )

        edge_hits = {
            "hits": {
                "hits": [
                    {
                        "_id": "e1",
                        "_source": {
                            "source_node_id": "A",
                            "target_node_id": "B",
                            "relationship": "knows",
                        },
                        "sort": [1],
                    },
                    {
                        "_id": "e2",
                        "_source": {
                            "source_node_id": "A",
                            "target_node_id": "C",
                            "relationship": "knows",
                        },
                        "sort": [2],
                    },
                ],
                "total": {"value": 2},
            }
        }
        # C outranks D on degree while D owns the heavier edge.
        degree_aggs = {
            "hits": {"hits": []},
            "aggregations": {
                "source_degrees": {
                    "ids": {
                        "buckets": [
                            {"key": "C", "doc_count": 5},
                            {"key": "B", "doc_count": 1},
                        ]
                    }
                },
                "target_degrees": {"ids": {"buckets": [{"key": "D", "doc_count": 1}]}},
            },
        }

        async def _search(index=None, body=None, **kwargs):
            return degree_aggs if "aggs" in (body or {}) else edge_hits

        mock_client.search = AsyncMock(side_effect=_search)

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            result = await s.get_knowledge_graph("A", max_depth=2, max_nodes=3)

            assert sorted(node.id for node in result.nodes) == ["A", "B", "C"]
            assert result.is_truncated is True
            assert {(edge.source, edge.target) for edge in result.edges} == {
                ("A", "B"),
                ("A", "C"),
            }

    @pytest.mark.asyncio
    async def test_node_degree_uses_count_api(
        self, global_config, embed_func, mock_client
    ):
        """node_degree should use the count API, not search."""
        mock_client.count = AsyncMock(return_value={"count": 7})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            degree = await s.node_degree("X")
            assert degree == 7
            # Verify count was called on the edges index
            mock_client.count.assert_awaited()
            call_kwargs = mock_client.count.call_args
            assert s._edges_index in str(call_kwargs)


# ---------------------------------------------------------------------------
# Vector Storage
# ---------------------------------------------------------------------------


class TestVectorStorage:
    """Tests for OpenSearchVectorDBStorage k-NN index, embeddings, cosine conversion, and entity deletion."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchVectorDBStorage(
            namespace="entities",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
            meta_fields={"content", "entity_name", "src_id", "tgt_id"},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "existing_mapping, expect_put",
        [
            pytest.param(None, False, id="created"),
            pytest.param({}, True, id="legacy_index_updated"),
            pytest.param({"date_detection": False}, False, id="already_off"),
        ],
    )
    async def test_initialize_turns_date_detection_off(
        self, global_config, embed_func, mock_client, existing_mapping, expect_put
    ):
        """Vector indexes disable date_detection on creation and in place on
        pre-existing indexes so dynamic metadata fields (such as source_id) are
        never coerced to dates."""
        s = self._make(global_config, embed_func)
        if existing_mapping is not None:
            mock_client.indices.exists = AsyncMock(return_value=True)
            mock_client.indices.get_mapping = AsyncMock(
                return_value={
                    s._index_name: {
                        "mappings": {
                            **existing_mapping,
                            "_meta": _workspace_index_meta(
                                s.workspace, s.final_namespace
                            ),
                            "properties": {
                                "vector": {
                                    "type": "knn_vector",
                                    "dimension": embed_func.embedding_dim,
                                },
                            },
                        }
                    }
                }
            )
        mock_client.indices.put_mapping = AsyncMock()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            await s.initialize()
        if existing_mapping is None:
            mappings = mock_client.indices.create.call_args.kwargs["body"]["mappings"]
            assert (mappings["dynamic"], mappings["date_detection"]) == (True, False)
        else:
            mock_client.indices.create.assert_not_awaited()
        puts = [
            c.kwargs
            for c in mock_client.indices.put_mapping.await_args_list
            if "date_detection" in c.kwargs["body"]
        ]
        expected = [{"index": s._index_name, "body": {"date_detection": False}}]
        assert puts == (expected if expect_put else [])

    @pytest.mark.asyncio
    async def test_cosine_threshold_required(self, embed_func):
        with pytest.raises(ValueError, match="cosine_better_than_threshold"):
            OpenSearchVectorDBStorage(
                namespace="v",
                global_config={
                    "embedding_batch_num": 10,
                    "vector_db_storage_cls_kwargs": {},
                },
                embedding_func=embed_func,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "refresh_shards,count_shards,expected",
        [
            # Unassigned replicas leave a refresh short without failing it.
            (
                {"total": 4, "successful": 2, "failed": 0},
                {"total": 2, "successful": 2, "failed": 0},
                5,
            ),
            (
                {"total": 4, "successful": 2, "failed": 0},
                {"total": 2, "successful": 1, "failed": 1},
                "partial_shard_count",
            ),
            ({"total": 4, "successful": 2, "failed": 0}, None, "partial_shard_count"),
            (
                {"total": 4, "successful": 1, "failed": 1},
                {"total": 2, "successful": 2, "failed": 0},
                "partial_refresh",
            ),
        ],
        ids=["all-shards", "failed-count-shard", "no-count-header", "failed-refresh"],
    )
    async def test_exact_count_needs_every_shard_refreshed_and_counted(
        self,
        global_config,
        embed_func,
        mock_client,
        refresh_shards,
        count_shards,
        expected,
    ):
        order: list[str] = []

        async def record_refresh(**kwargs):
            order.append("refresh")
            return {"_shards": refresh_shards}

        async def record_count(**kwargs):
            order.append("count")
            response = {"count": 5}
            if count_shards is not None:
                response["_shards"] = count_shards
            return response

        mock_client.indices.refresh = AsyncMock(side_effect=record_refresh)
        mock_client.count = AsyncMock(side_effect=record_count)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            order.clear()
            if isinstance(expected, int):
                assert await s.get_exact_count() == expected
            else:
                with pytest.raises(StorageCapabilityError, match=expected):
                    await s.get_exact_count()
            refreshed_only = expected == "partial_refresh"
            assert order == (["refresh"] if refreshed_only else ["refresh", "count"])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mget", "strict_outcome"),
        [
            (
                AsyncMock(side_effect=OpenSearchException("transport error")),
                OpenSearchException,
            ),
            (
                AsyncMock(
                    return_value={
                        "docs": [
                            {"_id": "a", "found": True, "_source": {"content": "x"}},
                            {"_id": "b", "error": {"type": "shard_failure"}},
                        ]
                    }
                ),
                RuntimeError,
            ),
            (
                AsyncMock(
                    return_value={
                        "docs": [
                            {"_id": "a", "found": True, "_source": {"content": "x"}},
                            {"_id": "b", "found": False},
                        ]
                    }
                ),
                ["a", None],
            ),
        ],
        ids=["transport-error", "item-error", "confirmed-absent"],
    )
    async def test_strict_read_returns_none_only_for_confirmed_absence(
        self, global_config, embed_func, mock_client, mget, strict_outcome
    ):
        # get_by_ids reads all three as a miss for "b"; only the last is one.
        mock_client.mget = mget
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert (await s.get_by_ids(["a", "b"]))[1] is None
            if isinstance(strict_outcome, type):
                with pytest.raises(strict_outcome) as excinfo:
                    await s.get_by_ids_strict(["a", "b"])
                # RuntimeError is not an OpenSearchException; pin the exact
                # kind so the two failure classes cannot swap unnoticed.
                assert type(excinfo.value) is strict_outcome
            else:
                rows = await s.get_by_ids_strict(["a", "b"])
                assert [row and row["id"] for row in rows] == strict_outcome

    @pytest.mark.asyncio
    async def test_initialize_creates_knn_index(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.indices.create.assert_awaited_once()
            body = mock_client.indices.create.call_args.kwargs["body"]
            assert body["settings"]["index"]["knn"] is True
            assert body["mappings"]["properties"]["vector"]["dimension"] == 128
            method = body["mappings"]["properties"]["vector"]["method"]
            # query() converts scores with 2 * score - 1, which holds only for
            # the lucene engine scoring the cosinesimil space.
            assert method["engine"] == "lucene"
            assert method["space_type"] == "cosinesimil"

    @pytest.mark.asyncio
    async def test_query_cosine_score_conversion(
        self, global_config, embed_func, mock_client
    ):
        """lucene/cosinesimil hits score as (1 + cosine_similarity) / 2, so an
        engine score of 0.85 must convert back to a raw cosine similarity of
        0.7, not be used directly."""
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "v1",
                            "_score": 0.85,
                            "_source": {"content": "match", "entity_name": "E1"},
                        },
                    ],
                    "total": {"value": 1},
                },
                "aggregations": {
                    "status_counts": {"buckets": []},
                    "src": {"buckets": []},
                    "tgt": {"buckets": []},
                    "degrees": {"buckets": []},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with patch("lightrag.kg.opensearch_impl.logger.info") as mock_log:
                results = await s.query("test", top_k=5)
            assert len(results) == 1
            assert results[0]["distance"] == pytest.approx(0.7)
            assert "cosine_range=[0.7000, 0.7000]" in mock_log.call_args.args[0]

    @pytest.mark.asyncio
    async def test_query_rejects_unconverted_score_that_would_have_passed(
        self, global_config, embed_func, mock_client
    ):
        """Regression: comparing the raw engine score against the threshold
        (instead of converting to cosine similarity first) let a weakly- or
        negatively-correlated match through. Engine score 0.3 satisfies the
        default 0.2 threshold directly, but its true cosine similarity is
        2*0.3-1 = -0.4, which must be filtered out."""
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "v1",
                            "_score": 0.3,
                            "_source": {"content": "unrelated"},
                        },
                    ],
                    "total": {"value": 1},
                },
                "aggregations": {
                    "status_counts": {"buckets": []},
                    "src": {"buckets": []},
                    "tgt": {"buckets": []},
                    "degrees": {"buckets": []},
                },
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            results = await s.query("test", top_k=5)
            assert len(results) == 0

    @pytest.mark.asyncio
    async def test_query_with_provided_embedding(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {"_id": "v1", "_score": 1.0, "_source": {"content": "exact"}},
                    ],
                    "total": {"value": 1},
                },
                "aggregations": {
                    "status_counts": {"buckets": []},
                    "src": {"buckets": []},
                    "tgt": {"buckets": []},
                    "degrees": {"buckets": []},
                },
            }
        )
        embed_func = CountingEmbeddingFunc()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            vec = np.random.rand(128).astype(np.float32)
            results = await s.query("test", top_k=5, query_embedding=vec)
            assert len(results) == 1
            assert results[0]["distance"] == 1.0
            # The caller's vector is searched as given, never re-embedded.
            assert embed_func.call_count == 0
            body = mock_client.search.call_args.kwargs["body"]
            assert body["query"]["knn"]["vector"]["vector"] == vec.tolist()

    @pytest.mark.asyncio
    async def test_get_vectors_by_ids(self, global_config, embed_func, mock_client):
        vec = [0.1] * 128
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {"_id": "v1", "found": True, "_source": {"vector": vec}},
                    {"_id": "v2", "found": False},
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.get_vectors_by_ids(["v1", "v2"])
            assert "v1" in result
            assert "v2" not in result
            assert result["v1"] == vec

    @pytest.mark.asyncio
    async def test_delete(self, global_config, embed_func, mock_client):
        """delete() buffers ids; the actual bulk delete fires on flush."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (2, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.delete(["v1", "v2"])
                mock_bulk.assert_not_awaited()
                assert s._pending_vector_deletes == {"v1", "v2"}
                await s.index_done_callback()
                mock_bulk.assert_awaited_once()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 2
                assert all(a["_op_type"] == "delete" for a in actions)

    @pytest.mark.asyncio
    async def test_delete_entity(self, global_config, embed_func, mock_client):
        """delete_entity buffers a tombstone for the computed mdhash id."""
        from lightrag.utils import compute_mdhash_id

        entity_id = compute_mdhash_id("Alice", prefix="ent-")
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({entity_id: {"content": "Alice"}, "other": {"content": "x"}})
            await s.delete_entity("Alice")
            # No direct client.delete call -- delete is buffered for batched flush.
            mock_client.delete.assert_not_awaited()
            assert s._pending_vector_deletes == {entity_id}
            # The tombstone cancels the entity's buffered upsert, and only it.
            assert set(s._pending_vector_docs) == {"other"}

    @pytest.mark.asyncio
    async def test_drop_recreates_index(self, global_config, embed_func, mock_client):
        # After drop, _create_knn_index_if_not_exists is called again.
        # First call (init): exists=False -> create. Second call (after drop): exists=False -> create again.
        mock_client.indices.exists = AsyncMock(return_value=False)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.drop()
            assert result["status"] == "success"
            mock_client.indices.delete.assert_awaited_once()
            # create called twice: once during init, once during drop recreate
            assert mock_client.indices.create.await_count == 2

    @pytest.mark.asyncio
    async def test_drop_recreate_error_marks_index_not_ready(
        self, global_config, embed_func, mock_client
    ):
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with patch.object(
                s,
                "_create_knn_index_if_not_exists",
                new=AsyncMock(side_effect=OpenSearchException("recreate failed")),
            ):
                result = await s.drop()
                assert result["status"] == "error"
                assert s._index_ready is False

    @pytest.mark.asyncio
    async def test_drop_recreates_index_when_missing(
        self, global_config, embed_func, mock_client
    ):
        mock_client.indices.exists = AsyncMock(return_value=False)
        mock_client.indices.delete = AsyncMock(
            side_effect=NotFoundError(404, "not found")
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            result = await s.drop()
            assert result["status"] == "success"
            assert mock_client.indices.create.await_count == 2

    @pytest.mark.asyncio
    async def test_read_missing_index_demotes_readiness(
        self, global_config, embed_func, mock_client
    ):
        """A live index_not_found leaves the instance marked.

        The second query re-checks presence (the probe answers
        index_not_found), finds the index still gone and honours the mark
        without a second search.
        """
        mock_client.search = AsyncMock(side_effect=_missing_index_error())
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.indices.get_mapping = _gone_probe()

            assert await s.query("test", top_k=5) == []
            assert s._index_ready is False
            assert await s.query("test", top_k=5) == []
            assert mock_client.search.await_count == 1

    @pytest.mark.asyncio
    async def test_reads_recover_once_the_index_is_back(
        self, global_config, embed_func, mock_client
    ):
        """A peer that marked itself during drop()'s window heals on its next read.

        ``_index_ready`` is per-instance, so the worker that recreated the
        index cannot clear a peer's mark. Without the presence re-check the
        peer short-circuits forever: vector reads have no write to heal them,
        and /documents/clear re-initializes doc_status only.
        """
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [{"_id": "v1", "_score": 0.9, "_source": {"content": "c"}}]
                }
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            # initialize() provisions the index; only what the READ does counts.
            mock_client.indices.create.reset_mock()
            s._index_ready = False

            # The index is back on the server (another worker recreated it),
            # carrying this workspace's marker.
            mock_client.indices.get_mapping = _owned_probe(s)

            results = await s.query("test", top_k=5)

            assert s._index_ready is True
            assert [r["id"] for r in results] == ["v1"]
            mock_client.indices.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_recheck_never_creates_the_index(
        self, global_config, embed_func, mock_client
    ):
        """Reads verify, they do not provision.

        A read that created an empty index would manufacture the very
        confirmation it is supposed to be checking for. The probe confirms
        the index is gone, so every read honours the mark and short-circuits.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            # initialize() both probes and provisions; count only the reads.
            mock_client.indices.create.reset_mock()
            mock_client.indices.get_mapping = _gone_probe()
            s._index_ready = False

            assert await s.query("test", top_k=5) == []
            assert await s.get_by_id("v1") is None
            assert await s.get_by_ids(["v1"]) == [None]
            assert await s.get_vectors_by_ids(["v1"]) == {}

            assert s._index_ready is False
            # Every read probed; none of them provisioned or read the index.
            assert mock_client.indices.get_mapping.await_count == 4
            mock_client.indices.create.assert_not_awaited()
            mock_client.search.assert_not_awaited()
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_recheck_is_free_while_the_index_is_ready(
        self, global_config, embed_func, mock_client
    ):
        """The healthy path costs no extra round trip.

        Without this the re-check would be a probe on every read, which is
        the kind of cost a fallback hides -- assert the call count, not just
        the result.
        """
        mock_client.search = AsyncMock(return_value={"hits": {"hits": []}})
        mock_client.mget = AsyncMock(
            return_value={"docs": [{"_id": "v1", "found": False}]}
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.indices.get_mapping.reset_mock()

            await s.query("test", top_k=5)
            # A confirmed miss from the index reads as None, through mget only.
            assert await s.get_by_id("v1") is None
            mock_client.get.assert_not_awaited()
            await s.get_vectors_by_ids(["v1"])

            mock_client.indices.get_mapping.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_recheck_runs_outside_the_flush_lock(
        self, global_config, embed_func, mock_client
    ):
        """The probe is a round trip; holding _flush_lock across it would
        stall every concurrent upsert flush for its duration."""
        observed: list[bool] = []

        async def _probe(**_kwargs):
            observed.append(s._flush_lock.locked())
            raise _missing_index_error()

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.indices.get_mapping = AsyncMock(side_effect=_probe)
            s._index_ready = False

            assert await s.get_by_id("v1") is None
            assert await s.get_vectors_by_ids(["v1"]) == {}

            assert observed == [False, False]

    @pytest.mark.asyncio
    async def test_presence_recheck_failure_keeps_the_mark(
        self, global_config, embed_func, mock_client
    ):
        """A probe that cannot answer must not let the stale mark answer for it.

        "It was missing when I last looked and I cannot reach the cluster now"
        is not a confirmation, so query() raises rather than returning [].
        The point reads keep their own leniency and still report a miss.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            mock_client.indices.get_mapping = AsyncMock(
                side_effect=OpenSearchException("transport down")
            )
            s._index_ready = False

            with pytest.raises(OpenSearchException):
                await s.query("test", top_k=5)
            assert await s.get_by_id("v1") is None
            assert await s.get_vectors_by_ids(["v1"]) == {}
            assert s._index_ready is False
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_recheck_refuses_a_foreign_index(
        self, global_config, embed_func, mock_client
    ):
        """Existence alone must not restore readiness.

        ``_sanitize_index_name`` is lossy, so the name that came back can
        belong to another deployment. Lifting the mark on existence alone
        would serve that deployment's vectors as ours -- the collision the
        startup guard exists to catch, reached by a different door.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            s._index_ready = False
            mock_client.indices.get_mapping = _foreign_probe(s)

            # A ValueError, not an OpenSearchException: the point reads'
            # leniency must not swallow a misconfiguration this serious.
            for read in (
                lambda: s.query("test", top_k=5),
                lambda: s.get_by_id("v1"),
                lambda: s.get_by_ids(["v1"]),
                lambda: s.get_vectors_by_ids(["v1"]),
            ):
                with pytest.raises(WorkspaceIndexCollisionError):
                    await read()

            assert s._index_ready is False
            mock_client.search.assert_not_awaited()
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_recheck_adopts_an_unmarked_index(
        self, global_config, embed_func, mock_client
    ):
        """An index predating the ownership marker stays readable.

        Deliberate: it is unprotected exactly as it was before the marker
        existed, and refusing it would wedge a read-only worker against an
        index written by an older LightRAG release.

        The mapping also carries no readable dimension: that is not evidence
        of a mismatch either (as in _create_knn_index_if_not_exists, the
        dimension check is skipped rather than turned into a refusal).
        """
        mock_client.search = AsyncMock(return_value={"hits": {"hits": []}})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            s._index_ready = False
            mock_client.indices.get_mapping = AsyncMock(
                return_value={s._index_name: {"mappings": {"properties": {}}}}
            )

            assert await s.query("test", top_k=5) == []
            assert s._index_ready is True

    @pytest.mark.asyncio
    async def test_probe_in_flight_does_not_outrank_a_later_missing_mark(
        self, global_config, embed_func, mock_client
    ):
        """A stale probe answer must not restore readiness over a newer mark.

        The probe runs outside _flush_lock, so a drop() can delete the index
        and fail to recreate it while the mapping request is in flight. If the
        probe then wrote its pre-delete observation back, _index_ready would be
        True with no index behind it, and the next upsert would skip
        _ensure_index_ready and flush against nothing.
        """
        drop_ran = asyncio.Event()

        async def _probe_then_drop(**_kwargs):
            # The mapping request has been issued; let drop() run to completion
            # before this answer comes back.
            mock_client.indices.delete = AsyncMock()
            mock_client.indices.create = AsyncMock(
                side_effect=OpenSearchException("recreate failed")
            )
            await storage.drop()
            drop_ran.set()
            return {
                storage._index_name: {
                    "mappings": {
                        "_meta": _workspace_index_meta(
                            storage.workspace, storage.final_namespace
                        )
                    }
                }
            }

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            storage = self._make(global_config, embed_func)
            await storage.initialize()
            storage._index_ready = False
            mock_client.indices.get_mapping = AsyncMock(side_effect=_probe_then_drop)

            assert await storage.query("test", top_k=5) == []

            assert drop_ran.is_set()
            # drop()'s failed recreate marked the index missing AFTER the probe
            # was issued; the probe's answer must not undo that.
            assert storage._index_ready is False
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_concurrent_404_probe_outranks_one_that_saw_the_index(
        self, global_config, embed_func, mock_client
    ):
        """A probe answered 404 read the server later than one that saw the index.

        Both are in flight against the same marked instance. If the 404 simply
        returned without recording what it learned, the older probe would
        resume and restore readiness for an index that is now absent, and the
        next upsert would skip _ensure_index_ready and flush against nothing.

        Only this order needs the guarantee. If the stale probe writes True
        first, the other read short-circuits on the flag and its own search
        raises index_not_found, which re-marks the instance -- the next server
        contact is the correction.
        """
        started = asyncio.Event()
        released = asyncio.Event()
        seen: list[str] = []

        async def _probe(**_kwargs):
            if not seen:
                # Probe A: reached the server while the index was still there.
                seen.append("stale")
                started.set()
                await released.wait()
                return {
                    storage._index_name: {
                        "mappings": {
                            "_meta": _workspace_index_meta(
                                storage.workspace, storage.final_namespace
                            )
                        }
                    }
                }
            # Probe B: reached the server after the delete.
            seen.append("fresh")
            raise _missing_index_error()

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            storage = self._make(global_config, embed_func)
            await storage.initialize()
            storage._index_ready = False
            mock_client.indices.get_mapping = AsyncMock(side_effect=_probe)

            stale = asyncio.create_task(storage.query("a", top_k=5))
            await started.wait()

            # B lands, and records the absence, while A is still suspended.
            assert await storage.query("b", top_k=5) == []
            assert storage._index_ready is False

            released.set()
            assert await stale == []

            assert seen == ["stale", "fresh"]
            # A's answer predates B's; it must not put readiness back.
            assert storage._index_ready is False
            mock_client.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presence_recheck_refuses_a_foreign_dimension(
        self, global_config, embed_func, mock_client
    ):
        """Ownership is only half of what makes an index usable by this instance.

        The index name carries no model suffix on this backend, so an index
        rebuilt under a different embedding model keeps this workspace's
        marker and differs only in the vector dimension. Restoring readiness
        on the marker alone would let upsert skip _ensure_index_ready, which
        is the path that raises something an operator can act on.

        The refusal is typed: lightrag-rebuild-vdb responds to it by DROPPING
        the index, so it must be distinguishable from a cluster outage or a bad
        credential. A bare ValueError here would force that tool to catch
        Exception and destroy data on a false positive.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            s._index_ready = False
            wrong = s.embedding_func.embedding_dim + 1
            mock_client.indices.get_mapping = _owned_probe_with_dim(s, wrong)

            for read in (
                lambda: s.query("test", top_k=5),
                lambda: s.get_by_id("v1"),
                lambda: s.get_by_ids(["v1"]),
                lambda: s.get_vectors_by_ids(["v1"]),
            ):
                with pytest.raises(VectorSpaceMismatchError, match="dimension"):
                    await read()

            assert s._index_ready is False
            mock_client.search.assert_not_awaited()
            mock_client.mget.assert_not_awaited()


# ---------------------------------------------------------------------------
# Vector storage write batching (issue #2785)
# ---------------------------------------------------------------------------


class TestVectorStorageBatching:
    """Tests for the buffered upsert/delete + flush behaviour added for #2785."""

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchVectorDBStorage(
            namespace="entities",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
            meta_fields={"content", "entity_name", "src_id", "tgt_id"},
        )

    @pytest.mark.asyncio
    async def test_repeated_upserts_flush_in_one_bulk_with_batched_embeddings(
        self, global_config, embed_func, mock_client
    ):
        """Many small upsert() calls are buffered untouched, then flushed as one
        async_bulk whose deferred embeddings are batched by embedding_batch_num."""
        embed_func = CountingEmbeddingFunc()
        config = {**global_config, "embedding_batch_num": 2}
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (5, [])
                s = self._make(config, embed_func)
                await s.initialize()
                for i in range(5):
                    await s.upsert({f"v{i}": {"content": f"doc {i}"}})
                mock_bulk.assert_not_awaited()
                assert embed_func.call_count == 0
                await s.index_done_callback()
                assert embed_func.batches == [
                    ["doc 0", "doc 1"],
                    ["doc 2", "doc 3"],
                    ["doc 4"],
                ]
                mock_bulk.assert_awaited_once()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 5
                assert {a["_id"] for a in actions} == {f"v{i}" for i in range(5)}

    @pytest.mark.asyncio
    async def test_upsert_overwrites_pending_doc_for_same_id(
        self, global_config, embed_func, mock_client
    ):
        """Upserting the same id twice keeps only the latest payload."""
        embed_func = CountingEmbeddingFunc()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "first"}})
                await s.upsert({"v1": {"content": "second"}})
                await s.index_done_callback()
                assert embed_func.call_count == 1
                assert embed_func.texts == ["second"]
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 1
                assert actions[0]["_source"]["content"] == "second"

    @pytest.mark.asyncio
    async def test_delete_cancels_pending_upsert(
        self, global_config, embed_func, mock_client
    ):
        """A delete after a buffered upsert removes the upsert from the buffer."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "doomed"}})
                await s.delete(["v1"])
                assert "v1" not in s._pending_vector_docs
                assert "v1" in s._pending_vector_deletes
                await s.index_done_callback()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 1
                assert actions[0]["_op_type"] == "delete"

    @pytest.mark.asyncio
    async def test_upsert_cancels_pending_delete(
        self, global_config, embed_func, mock_client
    ):
        """An upsert after a buffered delete removes the tombstone."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.delete(["v1"])
                await s.upsert({"v1": {"content": "resurrected"}})
                assert "v1" not in s._pending_vector_deletes
                assert "v1" in s._pending_vector_docs
                await s.index_done_callback()
                actions = mock_bulk.call_args[0][1]
                assert len(actions) == 1
                assert actions[0]["_op_type"] == "index"

    @pytest.mark.asyncio
    async def test_get_by_id_reads_pending_buffer(
        self, global_config, embed_func, mock_client
    ):
        """Buffered upserts are visible to get_by_id without hitting OpenSearch."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"v1": {"content": "buffered"}})
            doc = await s.get_by_id("v1")
            assert doc is not None
            assert doc["id"] == "v1"
            assert doc["content"] == "buffered"
            # Vector field is hidden from get_by_id results, mirroring the
            # _source excludes used by query().
            assert "vector" not in doc
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_by_id_returns_none_for_pending_delete(
        self, global_config, embed_func, mock_client
    ):
        """A pending tombstone shadows any persisted doc."""
        mock_client.mget = AsyncMock()  # would be wrong to invoke
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.delete(["v1"])
            assert await s.get_by_id("v1") is None
            mock_client.mget.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_by_ids_merges_buffer_and_index(
        self, global_config, embed_func, mock_client
    ):
        """get_by_ids returns buffered docs and falls back to mget for the rest."""
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": "v2",
                        "found": True,
                        # defensive: server-side excludes might be ignored;
                        # the vector is still popped client-side.
                        "_source": {"content": "from_index", "vector": [0.2] * 128},
                    },
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"v1": {"content": "buffered"}})
            docs = await s.get_by_ids(["v1", "v2"])
            assert [d["id"] for d in docs] == ["v1", "v2"]
            assert docs[0]["content"] == "buffered"
            assert docs[1]["content"] == "from_index"
            assert all("vector" not in d for d in docs)
            # Only the unbuffered id is requested from OpenSearch,
            # and vector is excluded server-side.
            mock_client.mget.assert_awaited_once_with(
                index=s._index_name,
                body={"ids": ["v2"]},
                _source_excludes=["vector"],
            )

    @pytest.mark.asyncio
    async def test_get_vectors_by_ids_embeds_buffer_once_and_flush_reuses_it(
        self, global_config, embed_func, mock_client
    ):
        """get_vectors_by_ids lazily embeds a buffered doc without an mget
        roundtrip, and the flush reuses that embedding instead of a second one."""
        embed_func = CountingEmbeddingFunc()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "x"}})
                assert embed_func.call_count == 0
                vecs = await s.get_vectors_by_ids(["v1"])
                assert len(vecs["v1"]) == 128
                assert embed_func.call_count == 1
                mock_client.mget.assert_not_awaited()
                # Neither the first read nor a cache hit may edit the upsert.
                expected = vecs["v1"].copy()
                vecs["v1"][0] = -1.0
                cached = await s.get_vectors_by_ids(["v1"])
                assert cached["v1"] == expected
                cached["v1"][1] = -2.0
                await s.index_done_callback()
                assert embed_func.call_count == 1
                actions = mock_bulk.call_args[0][1]
                assert actions[0]["_source"]["vector"] == expected

    @pytest.mark.asyncio
    async def test_finalize_flushes_pending_ops(
        self, global_config, embed_func, mock_client
    ):
        """finalize() flushes buffered writes before releasing the client."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "to flush"}})
                await s.finalize()
                mock_bulk.assert_awaited_once()
                assert s.client is None

    @pytest.mark.asyncio
    async def test_vector_finalize_raises_when_retryable_buffer_remains(
        self, global_config, embed_func, mock_client
    ):
        """finalize() must surface a RuntimeError when retryable bulk
        failures left vector rows buffered, otherwise the upstream
        finalize_storages() call would log the storage as successfully
        finalized while writes are silently lost.

        The client is still released regardless to avoid connection leak.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch.object(
                ClientManager, "release_client", new_callable=AsyncMock
            ) as mock_release:
                with patch(
                    "lightrag.kg.opensearch_impl.helpers.async_bulk",
                    new_callable=AsyncMock,
                ) as mock_bulk:
                    mock_bulk.return_value = (
                        0,
                        [{"index": {"_id": "v1", "status": 503, "error": "down"}}],
                    )
                    s = self._make(global_config, embed_func)
                    await s.initialize()
                    await s.upsert({"v1": {"content": "stuck"}})
                    with pytest.raises(RuntimeError, match="pending upserts"):
                        await s.finalize()
                    mock_release.assert_awaited_once()
                    assert s.client is None

    @pytest.mark.asyncio
    async def test_vector_finalize_propagates_flush_exception(
        self, global_config, embed_func, mock_client
    ):
        """If async_bulk raises during the final flush, finalize() still
        releases the client and wraps the original error in a RuntimeError
        that names the unflushed buffer counts.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch.object(
                ClientManager, "release_client", new_callable=AsyncMock
            ) as mock_release:
                with patch(
                    "lightrag.kg.opensearch_impl.helpers.async_bulk",
                    new_callable=AsyncMock,
                ) as mock_bulk:
                    mock_bulk.side_effect = OpenSearchException("connection reset")
                    s = self._make(global_config, embed_func)
                    await s.initialize()
                    await s.upsert({"v1": {"content": "stuck"}})
                    with pytest.raises(RuntimeError) as exc_info:
                        await s.finalize()
                    assert isinstance(exc_info.value.__cause__, OpenSearchException)
                    mock_release.assert_awaited_once()
                    assert s.client is None

    @pytest.mark.asyncio
    async def test_vector_finalize_propagates_cancellation(
        self, global_config, embed_func, mock_client
    ):
        """asyncio.CancelledError raised during the final flush must
        propagate UN-wrapped so the shutdown sequence honours the
        cancellation signal. The client is still released (finally
        block) before the cancellation continues.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch.object(
                ClientManager, "release_client", new_callable=AsyncMock
            ) as mock_release:
                with patch(
                    "lightrag.kg.opensearch_impl.helpers.async_bulk",
                    new_callable=AsyncMock,
                ) as mock_bulk:
                    mock_bulk.side_effect = asyncio.CancelledError()
                    s = self._make(global_config, embed_func)
                    await s.initialize()
                    await s.upsert({"v1": {"content": "stuck"}})
                    with pytest.raises(asyncio.CancelledError):
                        await s.finalize()
                    mock_release.assert_awaited_once()
                    assert s.client is None

    @pytest.mark.asyncio
    async def test_drop_discards_pending_buffers(
        self, global_config, embed_func, mock_client
    ):
        """drop() throws away pending writes; nothing is flushed to a deleted index."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "doomed"}})
                await s.delete(["v2"])
                await s.drop()
                assert s._pending_vector_docs == {}
                assert s._pending_vector_deletes == set()
                mock_bulk.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_failed_flush_entries_retained_for_retry(
        self, global_config, embed_func, mock_client
    ):
        """Transient (5xx) per-doc failures stay buffered for the next flush."""
        embed_func = CountingEmbeddingFunc()
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                # First flush: v1 succeeds, v2 fails with 503 (retryable).
                mock_bulk.side_effect = [
                    (
                        1,
                        [{"index": {"_id": "v2", "status": 503, "error": "down"}}],
                    ),
                    (1, []),
                ]
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert(
                    {
                        "v1": {"content": "ok"},
                        "v2": {"content": "boom"},
                    }
                )
                await s.index_done_callback()
                # v1 cleared, v2 retained for retry.
                assert "v1" not in s._pending_vector_docs
                assert "v2" in s._pending_vector_docs
                assert s._pending_vector_docs["v2"].vector is not None
                assert embed_func.call_count == 1

                await s.index_done_callback()
                assert "v2" not in s._pending_vector_docs
                assert embed_func.call_count == 1
                assert mock_bulk.await_count == 2

    @pytest.mark.asyncio
    async def test_embedding_failure_leaves_pending_for_retry(
        self, global_config, embed_func, mock_client
    ):
        """Embedding failures behave like flush failures: buffers stay intact."""
        embed_func = CountingEmbeddingFunc(fail_times=1)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "retry me"}})

                with pytest.raises(RuntimeError, match="embedding failed"):
                    await s.index_done_callback()
                mock_bulk.assert_not_awaited()
                assert "v1" in s._pending_vector_docs
                assert s._pending_vector_docs["v1"].vector is None

                await s.index_done_callback()
                mock_bulk.assert_awaited_once()
                assert "v1" not in s._pending_vector_docs
                assert embed_func.call_count == 2

    @pytest.mark.asyncio
    async def test_delete_entity_relation_prunes_pending_buffer(
        self, global_config, embed_func, mock_client
    ):
        """Pending docs whose src_id/tgt_id match the entity are dropped before delete_by_query."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert(
                    {
                        "rel-1": {
                            "content": "Alice -> Bob",
                            "src_id": "Alice",
                            "tgt_id": "Bob",
                        },
                        "rel-2": {
                            "content": "Carol -> Dave",
                            "src_id": "Carol",
                            "tgt_id": "Dave",
                        },
                    }
                )
                await s.delete_entity_relation("Alice")
                assert "rel-1" not in s._pending_vector_docs
                assert "rel-2" in s._pending_vector_docs
                mock_client.delete_by_query.assert_awaited_once()

    def test_extract_bulk_failed_ids_classifies_by_status(self):
        from lightrag.kg.opensearch_impl import _extract_bulk_failed_ids

        # No failures -> empty containers.
        retryable, non_retryable = _extract_bulk_failed_ids(None)
        assert retryable == set()
        assert non_retryable == []
        retryable, non_retryable = _extract_bulk_failed_ids([])
        assert retryable == set()
        assert non_retryable == []

        retryable, non_retryable = _extract_bulk_failed_ids(
            [
                # Retryable: every member of _RETRYABLE_BULK_STATUSES.
                {"index": {"_id": "r-408", "status": 408}},
                {"index": {"_id": "r-429", "status": 429}},
                {"index": {"_id": "r-500", "status": 500}},
                {"index": {"_id": "r-502", "status": 502}},
                {"index": {"_id": "r-503", "status": 503}},
                {"index": {"_id": "r-504", "status": 504}},
                # Retryable: missing status (network / parse failure).
                {"create": {"_id": "r-none"}},
                # Non-retryable: bad request with dict-shape error.
                {
                    "index": {
                        "_id": "n-400",
                        "status": 400,
                        "error": {
                            "type": "mapper_parsing_exception",
                            "reason": "vector must be array",
                        },
                    }
                },
                # Non-retryable: not found on update (doc disappeared).
                {"update": {"_id": "n-404", "status": 404, "error": "not found"}},
                # Special case: delete of missing doc -> dropped from BOTH
                # sets, since the row is already gone.
                {"delete": {"_id": "drop-404", "status": 404}},
                # Malformed entries are skipped silently.
                "garbage",
                {"update": {}},
            ]
        )
        assert retryable == {
            "r-408",
            "r-429",
            "r-500",
            "r-502",
            "r-503",
            "r-504",
            "r-none",
        }

        non_retryable_ids = {op.doc_id for op in non_retryable}
        assert non_retryable_ids == {"n-400", "n-404"}

        by_id = {op.doc_id: op for op in non_retryable}
        # dict-shape error is summarised via "reason"
        assert by_id["n-400"].op == "index"
        assert by_id["n-400"].status == 400
        assert "vector must be array" in by_id["n-400"].error
        # string-shape error is passed through
        assert by_id["n-404"].op == "update"
        assert by_id["n-404"].status == 404
        assert by_id["n-404"].error == "not found"

    def test_extract_bulk_failed_ids_truncates_long_errors(self):
        from lightrag.kg.opensearch_impl import (
            _extract_bulk_failed_ids,
            _BULK_ERROR_SUMMARY_MAX_LEN,
        )

        long_reason = "x" * 1000
        _, non_retryable = _extract_bulk_failed_ids(
            [
                {
                    "index": {
                        "_id": "n-400",
                        "status": 400,
                        "error": {"reason": long_reason},
                    }
                }
            ]
        )
        assert len(non_retryable) == 1
        assert len(non_retryable[0].error) <= _BULK_ERROR_SUMMARY_MAX_LEN
        assert non_retryable[0].error.endswith("...")

    @pytest.mark.asyncio
    async def test_failed_flush_raises_on_non_retryable_entries(
        self, global_config, embed_func, mock_client
    ):
        """4xx (non-429) permanent failures must raise so the pipeline aborts
        instead of marking the document PROCESSED; the failed op is dropped
        from the buffer (it can never land — keeping it would replay-and-refail
        on every later flush), while the retryable op stays for retry. The
        error carries a sample with id/status/error so the abort is
        diagnosable."""
        # v0..v5 fail permanently (400 mapping error); v6 fails transiently.
        failed = [
            {
                "index": {
                    "_id": f"v{i}",
                    "status": 400,
                    "error": {
                        "type": "mapper_parsing_exception",
                        "reason": f"bad field {i}",
                    },
                }
            }
            for i in range(6)
        ] + [{"index": {"_id": "v6", "status": 503, "error": "down"}}]
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (0, failed)
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({f"v{i}": {"content": f"d{i}"} for i in range(7)})
                with pytest.raises(RuntimeError, match="failed permanently") as excinfo:
                    await s.index_done_callback()
                # Non-retryable ops dropped (can never land; not replayed);
                # the retryable one retained for the next flush.
                assert set(s._pending_vector_docs) == {"v6"}
        error_text = str(excinfo.value)
        # Sample contains the first 5 ids with op/status/reason text.
        for i in range(5):
            assert f"v{i}" in error_text
        assert "status=400" in error_text
        assert "bad field" in error_text
        # 6 permanent failures reported in aggregate.
        assert "6 vector ops" in error_text

    @pytest.mark.asyncio
    async def test_drop_pending_index_ops_clears_buffers(
        self, global_config, embed_func, mock_client
    ):
        """On an internal-error abort the pipeline calls drop_pending_index_ops
        to discard buffered upserts/deletes without flushing them."""
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert({"v1": {"content": "x"}, "v2": {"content": "y"}})
            s._pending_vector_deletes.add("old-id")
            assert s._pending_vector_docs
            await s.drop_pending_index_ops()
            assert not s._pending_vector_docs
            assert not s._pending_vector_deletes

    @pytest.mark.asyncio
    async def test_concurrent_writes_during_flush_are_serialised(
        self, global_config, embed_func, mock_client
    ):
        """All buffer writes acquire the namespace lock, so an upsert issued
        while a flush is in flight is blocked until the flush completes and
        then lands in the live buffer for the next flush.
        """
        flush_started = asyncio.Event()
        flush_can_finish = asyncio.Event()

        async def slow_bulk(client, actions, raise_on_error=False, **kwargs):
            flush_started.set()
            await flush_can_finish.wait()
            return (len(actions), [])

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch("lightrag.kg.opensearch_impl.helpers.async_bulk", new=slow_bulk):
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "first"}})

                flush_task = asyncio.create_task(s.index_done_callback())
                await flush_started.wait()
                # The flush is holding the lock and awaiting async_bulk.
                # Issue a concurrent upsert via create_task so we can
                # assert it is blocked (a direct await would deadlock the
                # single-threaded event loop on the lock acquisition).
                concurrent_task = asyncio.create_task(
                    s.upsert({"v2": {"content": "concurrent"}})
                )
                # Yield so the concurrent task gets a chance to start its
                # embedding computation and arrive at the lock.
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not concurrent_task.done(), (
                    "concurrent upsert should be blocked by the flush lock"
                )
                # v2 must not be visible in the buffer yet.
                assert "v2" not in s._pending_vector_docs

                # Release the bulk call; flush completes and the concurrent
                # upsert then finally writes v2 into the (now-empty) buffer.
                flush_can_finish.set()
                await flush_task
                await concurrent_task

                assert "v1" not in s._pending_vector_docs
                assert "v2" in s._pending_vector_docs

    @pytest.mark.asyncio
    async def test_concurrent_delete_during_flush_supersedes_retried_upsert(
        self, global_config, embed_func, mock_client
    ):
        """A delete that lands after a flush retains a transient failure
        wins over the retried upsert for the same id.

        Under the lock-everywhere model the delete runs strictly after the
        flush; the merge-back of the retryable v1 upsert is then cancelled
        by the delete in a single, sequential pass.
        """
        flush_started = asyncio.Event()
        flush_can_finish = asyncio.Event()

        async def slow_bulk(client, actions, raise_on_error=False, **kwargs):
            flush_started.set()
            await flush_can_finish.wait()
            # Report v1's upsert as a transient failure so the flush
            # leaves it in the buffer for retry.
            return (
                0,
                [{"index": {"_id": "v1", "status": 503, "error": "down"}}],
            )

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch("lightrag.kg.opensearch_impl.helpers.async_bulk", new=slow_bulk):
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "first"}})

                flush_task = asyncio.create_task(s.index_done_callback())
                await flush_started.wait()
                # Issue the concurrent delete; it queues behind the lock.
                delete_task = asyncio.create_task(s.delete(["v1"]))
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not delete_task.done(), (
                    "concurrent delete should be blocked by the flush lock"
                )

                flush_can_finish.set()
                await flush_task
                await delete_task

                # The retry left v1 in the docs buffer; the subsequent
                # delete then cancelled that upsert and replaced it with a
                # tombstone.
                assert "v1" not in s._pending_vector_docs
                assert "v1" in s._pending_vector_deletes

    @pytest.mark.asyncio
    async def test_get_by_id_strips_vector_from_mget_path(
        self, global_config, embed_func, mock_client
    ):
        """The mget fallback path returns the same shape as NanoVectorDB:
        no ``vector`` key, and the server-side _source_excludes is set so the
        embedding never crosses the wire in the first place.
        """
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {
                        "_id": "v1",
                        "found": True,
                        # defensive: server-side excludes might be ignored
                        # in misconfigured indices; we still pop client-side.
                        "_source": {"content": "from_index", "vector": [0.1] * 128},
                    }
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            # No upsert: buffer empty, falls through to mget.
            doc = await s.get_by_id("v1")
            assert doc is not None
            assert doc["id"] == "v1"
            assert doc["content"] == "from_index"
            assert "vector" not in doc
            mock_client.mget.assert_awaited_once_with(
                index=s._index_name,
                body={"ids": ["v1"]},
                _source_excludes=["vector"],
            )

    @pytest.mark.asyncio
    async def test_index_done_callback_flushes_when_index_recreated(
        self, global_config, embed_func, mock_client
    ):
        """If the index was marked missing after writes were buffered, the
        callback must still flush — _flush_pending_vector_ops recreates the
        index via _ensure_index_ready before issuing the bulk call.
        """
        # Sequence the indices.exists results so the second _create
        # invocation actually creates the index again.
        exists_responses = [False, False]
        mock_client.indices.exists = AsyncMock(
            side_effect=lambda **kw: (
                exists_responses.pop(0) if exists_responses else False
            )
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "ok"}})
                # Simulate the index disappearing (e.g. via a read 404)
                # AFTER the write was buffered.
                s._mark_index_missing()
                await s.index_done_callback()
                # The buffer was flushed, even though _index_ready was
                # False at callback entry.
                mock_bulk.assert_awaited_once()
                assert s._pending_vector_docs == {}
                # The index was recreated as part of flush.
                assert mock_client.indices.create.await_count >= 2

    @pytest.mark.asyncio
    async def test_delete_entity_relation_serialised_with_flush(
        self, global_config, embed_func, mock_client
    ):
        """delete_entity_relation runs entirely under the flush lock, so it
        cannot race with an in-flight bulk indexing operation."""
        flush_started = asyncio.Event()
        flush_can_finish = asyncio.Event()
        delete_started = asyncio.Event()

        async def slow_bulk(client, actions, raise_on_error=False, **kwargs):
            flush_started.set()
            await flush_can_finish.wait()
            return (len(actions), [])

        async def watch_delete_by_query(**kwargs):
            delete_started.set()
            return {"deleted": 0}

        mock_client.delete_by_query = AsyncMock(side_effect=watch_delete_by_query)

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch("lightrag.kg.opensearch_impl.helpers.async_bulk", new=slow_bulk):
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert(
                    {
                        "rel-1": {
                            "content": "X",
                            "src_id": "Alice",
                            "tgt_id": "Bob",
                        }
                    }
                )

                flush_task = asyncio.create_task(s.index_done_callback())
                await flush_started.wait()
                # delete_by_query must NOT fire while bulk is still in flight.
                rel_task = asyncio.create_task(s.delete_entity_relation("Alice"))
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not delete_started.is_set(), (
                    "delete_by_query should be blocked behind the flush lock"
                )
                assert not rel_task.done()

                flush_can_finish.set()
                await flush_task
                await rel_task
                assert delete_started.is_set()

    @pytest.mark.asyncio
    async def test_drop_serialised_with_flush(
        self, global_config, embed_func, mock_client
    ):
        """drop must serialise with an in-flight flush; the index delete
        cannot land while bulk indexing is mid-request.
        """
        flush_started = asyncio.Event()
        flush_can_finish = asyncio.Event()
        drop_delete_started = asyncio.Event()

        async def slow_bulk(client, actions, raise_on_error=False, **kwargs):
            flush_started.set()
            await flush_can_finish.wait()
            return (len(actions), [])

        async def watch_indices_delete(**kwargs):
            drop_delete_started.set()

        mock_client.indices.delete = AsyncMock(side_effect=watch_indices_delete)

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch("lightrag.kg.opensearch_impl.helpers.async_bulk", new=slow_bulk):
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "x"}})

                flush_task = asyncio.create_task(s.index_done_callback())
                await flush_started.wait()
                drop_task = asyncio.create_task(s.drop())
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not drop_delete_started.is_set(), (
                    "indices.delete should be blocked behind the flush lock"
                )
                assert not drop_task.done()

                flush_can_finish.set()
                await flush_task
                await drop_task
                assert drop_delete_started.is_set()

    @pytest.mark.asyncio
    async def test_drop_serialised_with_flush_embedding_phase(
        self, global_config, mock_client
    ):
        """drop must also wait while deferred embedding runs under the flush lock."""
        embedding_started = asyncio.Event()
        embedding_can_finish = asyncio.Event()
        drop_delete_started = asyncio.Event()

        class GatedEmbeddingFunc(MockEmbeddingFunc):
            async def __call__(self, texts, **kwargs):
                embedding_started.set()
                await embedding_can_finish.wait()
                return await super().__call__(texts, **kwargs)

        async def watch_indices_delete(**kwargs):
            drop_delete_started.set()

        mock_client.indices.delete = AsyncMock(side_effect=watch_indices_delete)
        embed_func = GatedEmbeddingFunc()

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk", new_callable=AsyncMock
            ) as mock_bulk:
                mock_bulk.return_value = (1, [])
                s = self._make(global_config, embed_func)
                await s.initialize()
                await s.upsert({"v1": {"content": "x"}})

                flush_task = asyncio.create_task(s.index_done_callback())
                await embedding_started.wait()
                drop_task = asyncio.create_task(s.drop())
                for _ in range(5):
                    await asyncio.sleep(0)
                assert not drop_delete_started.is_set(), (
                    "indices.delete should be blocked during deferred embedding"
                )
                assert not drop_task.done()

                embedding_can_finish.set()
                await flush_task
                await drop_task
                assert drop_delete_started.is_set()


# ---------------------------------------------------------------------------
# Cosine score edge cases
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Why raising EMBEDDING_BATCH_NUM does not lower the embedding call count
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Graph read contracts shared with the other backends
# ---------------------------------------------------------------------------


class TestGraphReadContract:
    """Isolated entities must still be ranked, and an absent node must be
    distinguishable from an isolated one.

    Both used to answer with a value that means something else: the degree
    ranking was derived purely from the edge index (where an entity with no
    relations has no document at all), and get_node_edges returned ``[]`` for a
    node that does not exist -- the same value an existing isolated node yields.
    """

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchGraphStorage(
            namespace="chunk_entity_relation",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @staticmethod
    def _aggs(src_buckets, tgt_buckets):
        return {
            "hits": {"hits": [], "total": {"value": 0}},
            "aggregations": {
                "src": {"buckets": src_buckets},
                "tgt": {"buckets": tgt_buckets},
                "degrees": {"buckets": _degree_buckets(src_buckets, tgt_buckets)},
                "status_counts": {"buckets": []},
            },
        }

    @staticmethod
    def _node_page(ids):
        return {
            "hits": {
                "hits": [{"_id": i, "sort": [i]} for i in ids],
                "total": {"value": len(ids)},
            }
        }

    # -- get_popular_labels -------------------------------------------------

    @pytest.mark.asyncio
    async def test_popular_labels_backfills_isolated_nodes(
        self, global_config, embed_func, mock_client
    ):
        """Degree-0 entities fill the remaining slots instead of vanishing.

        Regression: the ranking came only from the edge index aggregation, so a
        graph of entities with no relations reported an empty popular-label
        list even though every one of those entities exists.

        The isolated-node scan must also sort on entity_id explicitly. Every
        degree-0 label ties, so the scan order IS the tie-break — and the scan
        exits as soon as it has enough labels. Reusing the pagination helper
        ``_pit_sort_with_field`` would collapse to ``_shard_doc`` on OpenSearch
        >= 3.3 (the autouse fixture models that cluster), making the backfill
        return an arbitrary shard-ordered subset and omit alphabetically
        earlier entities. ``get_all_labels`` tolerates that helper only because
        it reads every page and re-sorts in Python afterwards.
        """
        mock_client.search = AsyncMock(
            side_effect=[
                self._aggs(
                    [{"key": "A", "doc_count": 5}], [{"key": "B", "doc_count": 2}]
                ),
                self._node_page(["A", "B", "Orphan1", "Orphan2"]),
            ]
        )
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect({"A", "B"}))
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            labels = await s.get_popular_labels(limit=10)

        # Connected entities first (by degree), then the isolated ones in label
        # order -- and the already-ranked ids are not repeated.
        assert labels == ["A", "B", "Orphan1", "Orphan2"]
        mock_client.create_pit.assert_awaited_once()
        mock_client.delete_pit.assert_awaited_once()
        # The PRIMARY sort key must be entity_id ascending — an added
        # tiebreaker would be harmless, a _shard_doc primary is the bug.
        scan_body = mock_client.search.call_args_list[-1].kwargs["body"]
        assert scan_body["sort"][0] == {"entity_id": {"order": "asc"}}, scan_body

    @pytest.mark.asyncio
    async def test_popular_labels_skips_node_scan_when_limit_already_filled(
        self, global_config, embed_func, mock_client
    ):
        """A large graph must not pay for the isolated-node scan: every slot is
        already taken by an entity with degree >= 1."""
        mock_client.search = AsyncMock(
            return_value=self._aggs(
                [{"key": "A", "doc_count": 5}, {"key": "B", "doc_count": 2}], []
            )
        )
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect({"A", "B"}))
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            labels = await s.get_popular_labels(limit=2)

        assert labels == ["A", "B"]
        mock_client.create_pit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_popular_labels_breaks_degree_ties_on_label(
        self, global_config, embed_func, mock_client
    ):
        """Equal degrees sort by label ascending, like the SQL/Cypher backends,
        instead of falling back to aggregation bucket order."""
        mock_client.search = AsyncMock(
            return_value=self._aggs(
                [{"key": "Zeta", "doc_count": 1}, {"key": "Alpha", "doc_count": 1}], []
            )
        )
        mock_client.mget = AsyncMock(
            side_effect=_node_mget_side_effect({"Zeta", "Alpha"})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_popular_labels(limit=2) == ["Alpha", "Zeta"]

    # -- a missing EDGE index is an empty edge set, not a missing graph -----

    @pytest.mark.asyncio
    async def test_popular_labels_missing_edge_index_ranks_from_node_index(
        self, global_config, embed_func, mock_client
    ):
        """Only the edge index is gone; the entities in the node index must
        still be returned.

        Regression: the missing-index handler wrapped the whole method, so an
        ``index_not_found`` from the edge aggregation answered ``[]`` without
        ever scanning the node index -- a graph that held entities reported as
        one that held nothing. The Mongo backend, the other two-container
        implementation, treats a missing edge collection as an empty edge set
        and ranks from the node side; this is the same rule.
        """
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            async def _search(index=None, body=None, **kwargs):
                if index == s._edges_index:
                    raise _missing_index_error()
                # The isolated-node scan searches through a PIT, without an
                # index argument.
                return self._node_page(["Orphan1", "Orphan2"])

            mock_client.search = AsyncMock(side_effect=_search)
            labels = await s.get_popular_labels(limit=10)

        assert labels == ["Orphan1", "Orphan2"]
        mock_client.create_pit.assert_awaited_once()
        # The mark still lands: the next write must recreate the edge index
        # with its mapping rather than let the cluster auto-create it.
        assert s._indices_ready is False

    @pytest.mark.asyncio
    async def test_popular_labels_missing_node_index_still_returns_empty(
        self, global_config, embed_func, mock_client
    ):
        """The confirmed-empty answer is kept for the index that holds the
        entities: no node index, no entities."""
        mock_client.search = AsyncMock(return_value=self._aggs([], []))
        mock_client.create_pit = AsyncMock(side_effect=_missing_index_error())
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            labels = await s.get_popular_labels(limit=10)

        assert labels == []
        assert s._indices_ready is False

    @pytest.mark.asyncio
    async def test_popular_labels_edge_transport_error_still_raises(
        self, global_config, embed_func, mock_client
    ):
        """Splitting the edge aggregation into its own handler must not widen
        what it swallows: a transport failure is not a missing index."""
        mock_client.search = AsyncMock(
            side_effect=TransportError(
                503, "search_phase_execution_exception", "shard failure"
            )
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with pytest.raises(TransportError):
                await s.get_popular_labels(limit=10)

        mock_client.create_pit.assert_not_awaited()
        assert s._indices_ready is True

    @pytest.mark.asyncio
    async def test_knowledge_graph_all_missing_edge_index_keeps_nodes(
        self, global_config, embed_func, mock_client
    ):
        """The ``*`` subgraph ranks from the edge index when truncated; with
        that index gone it must still return the entities, with no relations,
        instead of an empty graph.

        Regression: the same whole-method handler as get_popular_labels.
        """
        mock_client.count = AsyncMock(return_value={"count": 5})
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()

            async def _search(index=None, body=None, **kwargs):
                if index == s._edges_index:
                    raise _missing_index_error()
                assert index == s._nodes_index
                return self._node_page(["A", "B", "C", "D"])

            async def _create_pit(index=None, **kwargs):
                # The edge pass at the end opens a PIT on the edge index.
                if index == s._edges_index:
                    raise _missing_index_error()
                return {"pit_id": "pit-nodes"}

            mock_client.search = AsyncMock(side_effect=_search)
            mock_client.create_pit = AsyncMock(side_effect=_create_pit)
            mock_client.mget = AsyncMock(
                side_effect=_mget_by_ids_side_effect(
                    {node_id: {"entity_type": "person"} for node_id in "ABCD"}
                )
            )
            result = await s.get_knowledge_graph("*", max_nodes=4)

        assert result.is_truncated is True
        assert [node.id for node in result.nodes] == ["A", "B", "C", "D"]
        assert result.edges == []
        assert s._indices_ready is False

    # -- get_knowledge_graph ------------------------------------------------

    @pytest.mark.asyncio
    async def test_knowledge_graph_all_breaks_degree_ties_on_label(
        self, global_config, embed_func, mock_client
    ):
        """The max_nodes cutoff lands inside an equal-degree band, and which
        entities survive it must not be aggregation bucket order.

        Same defect as get_popular_labels, one method over: sorting on the
        degree alone is stable, so the band was cut in whatever order the
        buckets came back and the graph view silently varied.
        """
        mock_client.count = AsyncMock(return_value={"count": 3})
        mock_client.search = AsyncMock(
            return_value=self._aggs(
                [
                    {"key": "Zeta", "doc_count": 1},
                    {"key": "Beta", "doc_count": 1},
                    {"key": "Alpha", "doc_count": 1},
                ],
                [],
            )
        )
        mock_client.mget = AsyncMock(
            side_effect=_node_mget_side_effect({"Zeta", "Beta", "Alpha"})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            kg = await s.get_knowledge_graph("*", max_depth=1, max_nodes=2)

        assert sorted(node.id for node in kg.nodes) == ["Alpha", "Beta"]
        assert kg.is_truncated is True

    @pytest.mark.asyncio
    async def test_knowledge_graph_all_refills_from_the_ranked_band(
        self, global_config, embed_func, mock_client
    ):
        """A slot freed by a dangling id goes to the NEXT-RANKED candidate.

        The ranked ids are edge ENDPOINTS, so one can be a dangling id with no
        node document. Applying max_nodes before resolving existence let such
        an id consume a real node's slot and shrink the answer. Falling through
        to the isolated-node top-up instead would hand the slot to an arbitrary
        node from the node index and quietly break the ranking.
        """
        mock_client.count = AsyncMock(return_value={"count": 9})
        mock_client.search = AsyncMock(
            return_value=self._aggs(
                [
                    {"key": "Dangling", "doc_count": 9},
                    {"key": "Real", "doc_count": 5},
                    {"key": "Lower", "doc_count": 1},
                ],
                [],
            )
        )
        mock_client.mget = AsyncMock(
            side_effect=_node_mget_side_effect({"Real", "Lower"})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            kg = await s.get_knowledge_graph("*", max_depth=1, max_nodes=2)

        assert [node.id for node in kg.nodes] == ["Real", "Lower"]
        # First mget resolves the cutoff-sized slice; the second asks the rest
        # of the RANKED band for the slot "Dangling" vacated -- not the node
        # index, which would have answered with an arbitrary entity.
        requested = [
            call.kwargs["body"]["ids"] for call in mock_client.mget.await_args_list
        ]
        assert requested == [["Dangling", "Real"], ["Lower"]], requested

    @pytest.mark.asyncio
    async def test_knowledge_graph_all_isolated_topup_sorts_by_label(
        self, global_config, embed_func, mock_client
    ):
        """A truncated graph with no edge-backed candidates fills every slot
        from the node index, and those candidates all tie at degree 0 — so the
        scan order IS the tie-break.

        Nothing was accepted, so the exclusion set is empty and the scan takes
        the unexcluded fast path, which sends no sort at all: the isolates that
        survived the cutoff were whichever ones the shards answered with.
        """
        mock_client.count = AsyncMock(return_value={"count": 3})
        mock_client.search = AsyncMock(
            side_effect=[
                self._aggs([], []),  # no edges at all
                self._node_page(["Alpha", "Beta"]),
                {"hits": {"hits": [], "total": {"value": 0}}},  # edge pagination
            ]
        )
        mock_client.mget = AsyncMock(
            side_effect=_node_mget_side_effect({"Alpha", "Beta"})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            kg = await s.get_knowledge_graph("*", max_depth=1, max_nodes=2)

        scan_body = next(
            call.kwargs["body"]
            for call in mock_client.search.call_args_list
            if "match_all" in call.kwargs.get("body", {}).get("query", {})
        )
        assert scan_body["sort"][0] == {"entity_id": {"order": "asc"}}, scan_body
        assert [node.id for node in kg.nodes] == ["Alpha", "Beta"]

    @pytest.mark.asyncio
    async def test_knowledge_graph_all_topup_scan_sorts_by_label_not_shard_order(
        self, global_config, embed_func, mock_client
    ):
        """The same tie-break has to hold on the PIT path, which is what the
        top-up takes once something HAS been accepted (non-empty exclusions).

        That path reused ``_pit_sort_with_field``, a pagination tiebreaker that
        collapses to ``_shard_doc`` on OpenSearch >= 3.3 — so on any modern
        cluster the degree-0 slots were handed out in shard order, exactly the
        defect ``_collect_isolated_labels`` documents for get_popular_labels.
        The autouse fixture models such a cluster (``_shard_doc_supported``).
        """
        mock_client.count = AsyncMock(return_value={"count": 9})
        mock_client.search = AsyncMock(
            side_effect=[
                self._aggs([{"key": "Connected", "doc_count": 3}], []),
                self._node_page(["Aardvark", "Orphan"]),
                {"hits": {"hits": [], "total": {"value": 0}}},  # edge pagination
            ]
        )
        mock_client.mget = AsyncMock(
            side_effect=_node_mget_side_effect({"Connected", "Aardvark", "Orphan"})
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.get_knowledge_graph("*", max_depth=1, max_nodes=3)

        scan_body = next(
            call.kwargs["body"]
            for call in mock_client.search.call_args_list
            if "pit" in call.kwargs.get("body", {})
        )
        assert scan_body["sort"][0] == {"entity_id": {"order": "asc"}}, scan_body

    # -- get_node_edges -----------------------------------------------------

    @pytest.mark.asyncio
    async def test_get_node_edges_returns_empty_list_for_isolated_node(
        self, global_config, embed_func, mock_client
    ):
        mock_client.search = AsyncMock(
            return_value={"hits": {"hits": [], "total": {"value": 0}}}
        )
        mock_client.exists = AsyncMock(return_value=True)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_node_edges("Lonely") == []

    @pytest.mark.asyncio
    async def test_get_node_edges_returns_none_for_a_dangling_target_endpoint(
        self, global_config, embed_func, mock_client
    ):
        """An absent node answers None, never ``[]`` -- and having edges does
        NOT prove the node exists in this backend.

        Writes now materialize both endpoints, but documents indexed before that
        change can still hold an id that appears only as an edge target with no
        node document. Inferring existence from the edge scan would make this
        method answer "exists, here are its edges" for an id that has_node()
        reports absent — and delete_entity 404s on has_node(). The read must not
        depend on a write-path invariant that older data does not satisfy.
        """
        mock_client.search = AsyncMock(
            return_value={
                "hits": {
                    "hits": [
                        {
                            "_id": "e1",
                            "_source": {
                                "source_node_id": "A",
                                "target_node_id": "Target",
                            },
                            "sort": [1],
                        }
                    ],
                    "total": {"value": 1},
                }
            }
        )
        mock_client.exists = AsyncMock(return_value=False)  # no node document
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            assert await s.get_node_edges("Target") is None
            # The absent node also skips the PIT scan entirely.
            mock_client.create_pit.assert_not_awaited()


class TestGraphEndpointPlaceholderSafety:
    """A placeholder write for an edge endpoint must never destroy a real node.

    Two independent guards, because either one alone leaves a hole:

    1. ``has_nodes_batch`` must not report an ambiguous mget item as absent —
       an item-level error or a short ``docs`` array is "unknown", and the edge
       writers turn "absent" into a placeholder write.
    2. The placeholder write itself is insert-only, so even a probe that raced
       a concurrent writer cannot cost the node its properties.
    """

    def _make(self, global_config, embed_func, workspace="test"):
        return OpenSearchGraphStorage(
            namespace="chunk_entity_relation",
            global_config=global_config,
            embedding_func=embed_func,
            workspace=workspace,
        )

    @pytest.mark.asyncio
    async def test_has_nodes_batch_raises_on_short_docs_array(
        self, global_config, embed_func, mock_client
    ):
        """A response with fewer items than ids requested is malformed, not a
        set of confirmed misses for the ids that fell off the end."""
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [{"_id": "A", "found": True, "_source": {"entity_id": "A"}}]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with pytest.raises(RuntimeError, match="expected exactly 2"):
                await s.has_nodes_batch(["A", "B"])

    @pytest.mark.asyncio
    async def test_ambiguous_probe_never_reaches_the_placeholder_write(
        self, global_config, embed_func, mock_client
    ):
        """End to end: upsert_edge fails loudly instead of placeholdering.

        An mget item carrying an `error` is UNKNOWN, never "absent": OpenSearch
        answers mget with HTTP 200 even when an individual item failed
        (unavailable shard). This is the actual data-loss path — an ambiguous
        probe result feeding a placeholder write that would replace a node's
        description/source_ids.
        """
        mock_client.mget = AsyncMock(
            return_value={
                "docs": [
                    {"_id": "A", "error": {"type": "shard_unavailable"}},
                    {"_id": "B", "found": False},
                ]
            }
        )
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with pytest.raises(RuntimeError, match="mget item error"):
                await s.upsert_edge("A", "B", {"weight": "1.0"})
            # Nothing was written: not the placeholder, not the edge.
            assert mock_client.index.await_count == 0

    @pytest.mark.asyncio
    async def test_placeholder_write_is_insert_only(
        self, global_config, embed_func, mock_client
    ):
        """op_type=create, not a plain index.

        The index API REPLACES the document, so a placeholder written over an
        endpoint that already carries a real description / entity_type /
        source_ids would silently strip them. Insert-only makes the write safe
        even when the probe raced a concurrent writer that created the node.
        """
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect(set()))
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert_edge("A", "B", {"weight": "1.0"})

        node_writes = [
            c
            for c in mock_client.index.await_args_list
            if c.kwargs["index"] == s._nodes_index
        ]
        assert [c.kwargs["id"] for c in node_writes] == ["A", "B"]
        assert all(c.kwargs.get("op_type") == "create" for c in node_writes), (
            "placeholder writes must be insert-only so they cannot replace a "
            "node that already holds real properties"
        )
        # The edge itself is still a plain index (last-write-wins by design).
        edge_writes = [
            c
            for c in mock_client.index.await_args_list
            if c.kwargs["index"] == s._edges_index
        ]
        assert len(edge_writes) == 1
        assert edge_writes[0].kwargs.get("op_type") is None

    @pytest.mark.asyncio
    async def test_placeholder_conflict_is_not_an_error(
        self, global_config, embed_func, mock_client
    ):
        """A 409 means the endpoint was created between probe and write —
        exactly the race insert-only exists to survive, so the edge write must
        carry on rather than fail the document."""
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect(set()))

        async def _index(index=None, id=None, body=None, **kwargs):
            if kwargs.get("op_type") == "create":
                raise ConflictError(409, "version_conflict_engine_exception", {})
            return {"result": "created"}

        mock_client.index = AsyncMock(side_effect=_index)
        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            await s.upsert_edge("A", "B", {"weight": "1.0"})

        # Both placeholders 409'd, and the edge was still written.
        edge_writes = [
            c
            for c in mock_client.index.await_args_list
            if c.kwargs["index"] == s._edges_index
        ]
        assert len(edge_writes) == 1

    @pytest.mark.asyncio
    async def test_batch_placeholders_are_insert_only_and_tolerate_conflicts(
        self, global_config, embed_func, mock_client
    ):
        """The batch path uses the same insert-only semantics, and a per-item
        409 is filtered out instead of failing the whole batch."""
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect(set()))
        bulk_calls = []

        async def capture_bulk(_client, actions, *args, **kwargs):
            acts = list(actions)
            bulk_calls.append(acts)
            node_acts = [a for a in acts if a["_index"].endswith("-nodes")]
            if node_acts:
                # One endpoint lost the race and 409s — must not abort.
                return (
                    len(acts) - 1,
                    [{"create": {"_id": node_acts[0]["_id"], "status": 409}}],
                )
            return (len(acts), [])

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk",
                new=AsyncMock(side_effect=capture_bulk),
            ):
                await s.upsert_edges_batch([("A", "B", {"weight": "1.0"})])

        node_acts = [
            a for call in bulk_calls for a in call if a["_index"] == s._nodes_index
        ]
        assert sorted(a["_id"] for a in node_acts) == ["A", "B"]
        assert all(a["_op_type"] == "create" for a in node_acts)

    @pytest.mark.asyncio
    async def test_batch_placeholder_non_conflict_error_fails_the_write(
        self, global_config, embed_func, mock_client
    ):
        """A non-409 placeholder failure must not be swallowed: the edge would
        otherwise land against an endpoint that was never created."""
        mock_client.mget = AsyncMock(side_effect=_node_mget_side_effect(set()))

        async def capture_bulk(_client, actions, *args, **kwargs):
            acts = list(actions)
            if any(a["_index"].endswith("-nodes") for a in acts):
                return (0, [{"create": {"_id": "A", "status": 503}}])
            return (len(acts), [])

        with patch.object(ClientManager, "get_client", return_value=mock_client):
            s = self._make(global_config, embed_func)
            await s.initialize()
            with patch(
                "lightrag.kg.opensearch_impl.helpers.async_bulk",
                new=AsyncMock(side_effect=capture_bulk),
            ):
                with pytest.raises(RuntimeError, match="endpoint placeholder"):
                    await s.upsert_edges_batch([("A", "B", {"weight": "1.0"})])
