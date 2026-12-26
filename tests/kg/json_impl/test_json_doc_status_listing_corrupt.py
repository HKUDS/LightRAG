"""Relaxed doc-status listings must skip corrupt rows, not turn into 500s.

A single non-mapping record, an empty mapping, or a row with an unknown status
used to crash ``get_status_counts`` / ``get_docs_paginated``, file and hash
lookups, and the relaxed full-doc hydration with bare KeyError / TypeError /
AttributeError.  The same class of row is already skipped-and-logged by
``get_docs_by_track_id`` and by the strict/relaxed scheduling scans.
"""

import json

import pytest

from lightrag.base import DocStatus
from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

pytestmark = pytest.mark.offline

VALID = {
    "status": "pending",
    "content_summary": "summary",
    "content_length": 1,
    "file_path": "a.txt",
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-01T00:00:00Z",
    "track_id": "t",
    "chunks_list": [],
    "content_hash": "hash",
}


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data()
    yield
    finalize_share_data()


async def _storage_over(tmp_path, payload):
    workspace_dir = tmp_path / "ws"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    (workspace_dir / "kv_store_doc_status.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    storage = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=None,
        workspace="ws",
    )
    await storage.initialize()
    return storage


@pytest.mark.asyncio
async def test_counts_and_pages_skip_unusable_rows(tmp_path):
    storage = await _storage_over(
        tmp_path,
        {
            "good": VALID,
            "empty": {},
            "bad": "garbage",
            "unknown": {"status": "not-a-status"},
        },
    )

    counts = await storage.get_status_counts()
    assert counts == {
        status.value: (1 if status is DocStatus.PENDING else 0) for status in DocStatus
    }
    assert (await storage.get_all_status_counts())["all"] == 1

    docs, total = await storage.get_docs_paginated()
    assert total == 1
    assert [doc_id for doc_id, _ in docs] == ["good"]

    pending, pending_total = await storage.get_docs_paginated(
        status_filter=DocStatus.PENDING
    )
    assert pending_total == 1
    assert [doc_id for doc_id, _ in pending] == ["good"]

    processed, processed_total = await storage.get_docs_paginated(
        status_filter=DocStatus.PROCESSED
    )
    assert (processed, processed_total) == ([], 0)


@pytest.mark.asyncio
async def test_file_hash_and_full_reads_skip_unusable_rows(tmp_path):
    storage = await _storage_over(
        tmp_path,
        {"bad": "garbage", "empty": {}, "good": VALID},
    )

    assert await storage.get_doc_by_file_path("a.txt") == VALID
    assert await storage.get_doc_by_file_basename("a.txt") == ("good", VALID)
    found = await storage.get_doc_by_content_hash("hash")
    assert found is not None and found[0] == "good"

    relaxed = await storage.get_full_docs_by_ids(["good", "bad", "empty"], strict=False)
    assert list(relaxed) == ["good"]
    with pytest.raises(TypeError):
        await storage.get_full_docs_by_ids(["bad"], strict=True)
