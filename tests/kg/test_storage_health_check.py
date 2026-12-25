"""``health_check()`` on every server-backed storage, against fake clients.

Each storage is built with ``__new__`` and given only the client attribute
its probe reads, so no driver connects anywhere.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

# The storage modules install a missing driver on import, so check first.
for _driver in (
    "asyncpg",
    "neo4j",
    "opensearchpy",
    "pymilvus",
    "pymongo",
    "qdrant_client",
    "redis",
):
    pytest.importorskip(
        _driver, reason=f"{_driver} is required for storage health check tests"
    )

from qdrant_client.http.api_client import SyncApis

from lightrag.exceptions import StorageNotInitializedError
from lightrag.kg.memgraph_impl import MemgraphStorage
from lightrag.kg.milvus_impl import MilvusVectorDBStorage
from lightrag.kg.mongo_impl import (
    MongoDocStatusStorage,
    MongoGraphStorage,
    MongoKVStorage,
    MongoVectorDBStorage,
)
from lightrag.kg.neo4j_impl import Neo4JStorage
from lightrag.kg.opensearch_impl import (
    OpenSearchDocStatusStorage,
    OpenSearchGraphStorage,
    OpenSearchKVStorage,
    OpenSearchVectorDBStorage,
)
from lightrag.kg.pgtable_impl import PGTableGraphStorage
from lightrag.kg.postgres_impl import (
    PGDocStatusStorage,
    PGGraphStorage,
    PGKVStorage,
    PGVectorStorage,
    PostgreSQLDB,
)
from lightrag.kg.qdrant_impl import QdrantVectorDBStorage
from lightrag.kg.redis_impl import RedisDocStatusStorage, RedisKVStorage

pytestmark = pytest.mark.offline


def _async_client(method: str, result=None):
    client = MagicMock()
    setattr(client, method, AsyncMock(return_value=result))
    return client


def _sync_client(method: str, result):
    client = MagicMock()
    setattr(client, method, MagicMock(return_value=result))
    return client


# (storage class, client attribute, probe method, healthy result, expected args)
_BACKENDS = [
    *[
        pytest.param(cls, "db", "ping", None, (), id=cls.__name__)
        for cls in (
            PGKVStorage,
            PGVectorStorage,
            PGDocStatusStorage,
            PGGraphStorage,
            PGTableGraphStorage,
        )
    ],
    *[
        pytest.param(cls, "_driver", "verify_connectivity", None, (), id=cls.__name__)
        for cls in (Neo4JStorage, MemgraphStorage)
    ],
    *[
        pytest.param(cls, "_redis", "ping", True, (), id=cls.__name__)
        for cls in (RedisKVStorage, RedisDocStatusStorage)
    ],
    *[
        pytest.param(cls, "db", "command", {"ok": 1}, ("ping",), id=cls.__name__)
        for cls in (
            MongoKVStorage,
            MongoDocStatusStorage,
            MongoGraphStorage,
            MongoVectorDBStorage,
        )
    ],
    *[
        pytest.param(cls, "client", "ping", True, (), id=cls.__name__)
        for cls in (
            OpenSearchKVStorage,
            OpenSearchDocStatusStorage,
            OpenSearchGraphStorage,
            OpenSearchVectorDBStorage,
        )
    ],
    pytest.param(
        MilvusVectorDBStorage,
        "_client",
        "has_collection",
        True,
        ("lightrag_vdb_chunks",),
        id="MilvusVectorDBStorage",
    ),
]

_SYNC_SDK = (MilvusVectorDBStorage,)


def _storage(cls, attr, client):
    storage = cls.__new__(cls)
    setattr(storage, attr, client)
    storage.final_namespace = "lightrag_vdb_chunks"
    return storage


def _client(cls, method, result):
    if cls in _SYNC_SDK:
        return _sync_client(method, result)
    return _async_client(method, result)


@pytest.mark.parametrize("cls, attr, method, result, args", _BACKENDS)
async def test_healthy_backend_is_probed_once(cls, attr, method, result, args):
    client = _client(cls, method, result)

    storage = _storage(cls, attr, client)
    assert await storage.health_check(timeout=1.25) is True
    kwargs = {"timeout": 1.25} if cls in _SYNC_SDK else {}
    getattr(client, method).assert_called_once_with(*args, **kwargs)
    twin = _storage(cls, attr, client)
    assert storage.health_check_key() is not None
    assert storage.health_check_key() == twin.health_check_key()
    if cls in _SYNC_SDK:
        twin.final_namespace = "other"
        assert storage.health_check_key() != twin.health_check_key()


@pytest.mark.parametrize(
    "cls, attr, method, result, args",
    _BACKENDS
    + [
        pytest.param(
            QdrantVectorDBStorage, "_client", None, None, (), id="QdrantVectorDBStorage"
        )
    ],
)
async def test_unopened_client_is_not_initialized(cls, attr, method, result, args):
    with pytest.raises(StorageNotInitializedError, match=cls.__name__):
        await _storage(cls, attr, None).health_check()


@pytest.mark.parametrize("exists", [True, False])
async def test_qdrant_collection_probe(exists):
    requests = []

    def send(request):
        requests.append(request)
        return httpx.Response(200, json={"result": {"exists": exists}}, request=request)

    client = MagicMock()
    client.http = SyncApis("http://localhost:6333", transport=httpx.MockTransport(send))
    try:
        storage = _storage(QdrantVectorDBStorage, "_client", client)
        if exists:
            assert await storage.health_check(timeout=1.25) is True
        else:
            with pytest.raises(
                LookupError,
                match="Qdrant collection 'lightrag_vdb_chunks' does not exist",
            ):
                await storage.health_check(timeout=1.25)
        (request,) = requests
        assert request.method == "GET"
        assert request.url.path == "/collections/lightrag_vdb_chunks/exists"
        assert set(request.extensions["timeout"].values()) == {1.25}
    finally:
        client.http.client.close()


@pytest.mark.parametrize(
    "cls, attr, method, error",
    [
        pytest.param(
            OpenSearchVectorDBStorage,
            "client",
            "ping",
            "did not answer the ping",
            id="opensearch-ping-false",
        ),
        pytest.param(
            MilvusVectorDBStorage,
            "_client",
            "has_collection",
            "Milvus collection 'lightrag_vdb_chunks' does not exist",
            id="milvus-collection-dropped",
        ),
    ],
)
async def test_negative_answer_is_a_failure(cls, attr, method, error):
    client = _client(cls, method, False)

    with pytest.raises((ConnectionError, LookupError), match=error):
        await _storage(cls, attr, client).health_check()


class _Pool:
    def __init__(self, connection):
        self.connection = connection
        self.acquired = 0

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                pool.acquired += 1
                return pool.connection

            async def __aexit__(self, *_exc):
                return False

        return _Ctx()


async def test_postgres_ping_runs_select_1_on_a_pooled_connection():
    connection = MagicMock()
    connection.fetchval = AsyncMock(return_value=1)
    db = PostgreSQLDB.__new__(PostgreSQLDB)
    db.pool = _Pool(connection)

    await db.ping()

    assert db.pool.acquired == 1
    connection.fetchval.assert_awaited_once_with("SELECT 1")


async def test_postgres_ping_reports_a_pool_that_cannot_open(monkeypatch):
    db = PostgreSQLDB.__new__(PostgreSQLDB)
    db.pool = None
    ensure = AsyncMock(side_effect=OSError("connection refused"))
    monkeypatch.setattr(db, "_ensure_pool", ensure)

    with pytest.raises(OSError, match="connection refused"):
        await db.ping()

    ensure.assert_awaited_once()
