"""RedisDocStatusStorage.get_docs_paginated: tied sort values must not let a
document get skipped or repeated across pages.

``sort_field`` (created_at/updated_at) is rarely unique: a batch upsert
commonly stamps many rows with the exact same second-resolution timestamp.
Redis's own SCAN has no guaranteed order for a given run -- it walks the
shared keyspace hash table, and real Redis can reorder the traversal of
untouched keys when an UNRELATED key is written elsewhere in the same DB
(verified against a live redis-server: inserting keys in a different
namespace changed the relative SCAN order of an untouched doc_status key
set). ``get_docs_paginated`` re-scans and re-sorts the WHOLE namespace on
every call, so without a deterministic tie-breaker two such calls can
produce two full orderings that disagree on which tied document falls
before or after the page boundary.

PGDocStatusStorage, MongoDocStatusStorage and OpenSearchDocStatusStorage all
guard the identical hazard with an id-based tie-breaker (see
``tests/kg/mongo_impl/test_mongo_doc_status_id_sort.py::test_tied_sort_values_do_not_skip_or_repeat_across_pages``);
this test pins the same contract for Redis.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from lightrag.namespace import NameSpace

from .fake_redis import FakeRedis

pytestmark = pytest.mark.offline


class _DummyEmbeddingFunc:
    embedding_dim = 1
    max_token_size = 1

    async def __call__(self, texts, **kwargs):
        return [[0.0] for _ in texts]


@pytest.fixture
def fake(monkeypatch):
    instance = FakeRedis()
    monkeypatch.setattr(
        "lightrag.kg.redis_impl.RedisConnectionManager.get_pool",
        lambda redis_url: MagicMock(name="fake_pool"),
    )
    monkeypatch.setattr(
        "lightrag.kg.redis_impl.Redis", lambda connection_pool=None, **_: instance
    )
    return instance


def _make_storage(fake):
    from lightrag.kg.redis_impl import RedisDocStatusStorage

    storage = RedisDocStatusStorage(
        namespace=NameSpace.DOC_STATUS,
        global_config={},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="ws",
    )
    storage._pool = MagicMock(name="fake_pool")
    storage._redis = fake
    storage._initialized = True
    return storage


def _tied_row(doc_id: str) -> dict:
    """All six rows share the exact same updated_at/created_at, as a batch
    upsert commonly produces."""
    return {
        "status": "processed",
        "content_summary": "s",
        "content_length": 1,
        "chunks_count": 1,
        "file_path": f"{doc_id}.txt",
        "track_id": "t",
        "content_hash": f"hash-{doc_id}",
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "metadata": {},
        "error_msg": None,
    }


DOC_IDS = [f"doc-{i:03}" for i in range(20)]


def _seed(fake, workspace: str = "ws"):
    import json

    for doc_id in DOC_IDS:
        fake.store[f"{workspace}_doc_status:{doc_id}"] = json.dumps(_tied_row(doc_id))


async def test_tied_sort_values_do_not_skip_or_repeat_across_pages(fake, monkeypatch):
    _seed(fake)
    storage = _make_storage(fake)

    # Real Redis's SCAN order for an unchanged key set can still differ
    # between two separate full scans (confirmed against a live
    # redis-server: unrelated writes elsewhere rehash the shared keyspace
    # dict and reorder the traversal). Model that directly: the first full
    # scan returns the doc_status keys ascending, the second descending --
    # the same set, a different order, nothing about the 6 documents
    # themselves changed.
    orders = iter(
        [
            sorted(f"ws_doc_status:{d}" for d in DOC_IDS),
            sorted((f"ws_doc_status:{d}" for d in DOC_IDS), reverse=True),
        ]
    )

    real_scan = fake.scan

    async def ordered_scan(cursor=0, match="", count=1000):
        if cursor != 0:
            return await real_scan(cursor, match=match, count=count)
        try:
            order = next(orders)
        except StopIteration:
            return await real_scan(cursor, match=match, count=count)
        return 0, order

    monkeypatch.setattr(fake, "scan", ordered_scan)

    page1, _ = await storage.get_docs_paginated(
        page=1, page_size=10, sort_field="updated_at", sort_direction="asc"
    )
    page2, _ = await storage.get_docs_paginated(
        page=2, page_size=10, sort_field="updated_at", sort_direction="asc"
    )

    seen = [doc_id for doc_id, _ in page1] + [doc_id for doc_id, _ in page2]
    assert sorted(seen) == sorted(DOC_IDS)
    assert len(seen) == len(set(seen)), f"document(s) repeated across pages: {seen}"
