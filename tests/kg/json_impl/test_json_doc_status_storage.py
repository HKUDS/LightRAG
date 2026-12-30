import pytest

from lightrag.base import DocStatus
from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage
from lightrag.kg.json_kv_impl import JsonKVStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.namespace import NameSpace

pytestmark = pytest.mark.offline


class _DummyEmbeddingFunc:
    embedding_dim = 1
    max_token_size = 1

    async def __call__(self, texts, **kwargs):
        return [[0.0] for _ in texts]


def _doc(status: str, file_path: str) -> dict:
    return {
        "content_summary": f"{status} summary",
        "content_length": 10,
        "file_path": file_path,
        "status": status,
        "created_at": "2024-01-01T00:00:00+00:00",
        "updated_at": "2024-01-01T00:00:00+00:00",
        "metadata": {},
        "error_msg": None,
    }


@pytest.fixture(autouse=True)
def setup_shared_data():
    initialize_share_data()
    yield
    finalize_share_data()


@pytest.mark.asyncio
async def test_get_docs_paginated_with_status_filters(tmp_path):
    storage = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()

    async with storage._storage_lock:
        storage._data.update(
            {
                "doc-1": _doc("preprocessed", "a.pdf"),
                "doc-2": _doc("parsing", "b.pdf"),
                "doc-3": _doc("analyzing", "c.pdf"),
                "doc-4": _doc("processed", "d.pdf"),
            }
        )

    docs, total = await storage.get_docs_paginated(
        status_filter=DocStatus.PROCESSED,
        status_filters=[
            DocStatus.PREPROCESSED,
            DocStatus.PARSING,
            DocStatus.ANALYZING,
        ],
        page=1,
        page_size=10,
        sort_field="id",
        sort_direction="asc",
    )

    assert total == 3
    assert [doc_id for doc_id, _ in docs] == ["doc-1", "doc-2", "doc-3"]
    assert [doc.status for _, doc in docs] == [
        DocStatus.PREPROCESSED,
        DocStatus.PARSING,
        DocStatus.ANALYZING,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("multimodal_processed", "processed_count", "preprocessed_count"),
    [
        (False, 0, 1),
        (True, 1, 0),
        (None, 1, 0),
        (0, 1, 0),
        ("false", 1, 0),
    ],
    ids=["literal-false", "true", "none", "zero", "string-false"],
)
async def test_doc_status_counts_and_paginated_use_effective_multimodal_status(
    tmp_path, multimodal_processed, processed_count, preprocessed_count
):
    """The UI listing/counts match the status a full read exposes.

    Only literal False triggers the existing DocProcessingStatus conversion;
    0 and "false" are ordinary truthy-when-undeclared values here. Scheduling
    records and pages intentionally keep using the stored status so a text
    already indexed for a pending multimodal row is still repairable.
    """
    storage = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()
    row = _doc("processed", "a.pdf")
    row["multimodal_processed"] = multimodal_processed
    async with storage._storage_lock:
        storage._data["doc-1"] = row

    counts = await storage.get_status_counts()
    assert counts[DocStatus.PROCESSED.value] == processed_count
    assert counts[DocStatus.PREPROCESSED.value] == preprocessed_count
    assert (await storage.get_all_status_counts())["all"] == 1

    docs, total = await storage.get_docs_paginated(
        status_filter=DocStatus.PROCESSED,
        page=1,
        page_size=10,
    )
    assert total == processed_count
    assert [doc.status for _, doc in docs] == (
        [DocStatus.PROCESSED] if processed_count else []
    )

    docs, total = await storage.get_docs_paginated(
        status_filter=DocStatus.PREPROCESSED,
        page=1,
        page_size=10,
    )
    assert total == preprocessed_count
    assert [doc.status for _, doc in docs] == (
        [DocStatus.PREPROCESSED] if preprocessed_count else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sort_field", ["updated_at", "file_path"])
@pytest.mark.parametrize("sort_direction", ["asc", "desc"])
async def test_get_docs_paginated_breaks_sort_ties_by_id(
    tmp_path, sort_field, sort_direction
):
    storage = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()

    ascending_ids = [f"doc-{i:02d}" for i in range(25)]
    insertion_order = ascending_ids[7::2] + ascending_ids[:7:2] + ascending_ids[8::2]
    insertion_order += [i for i in ascending_ids if i not in insertion_order]
    rows = {}
    for doc_id in insertion_order:
        row = _doc("processed", "same.pdf")
        if int(doc_id[-2:]) % 3 == 0:
            row["created_at"] = row["updated_at"] = "2023-06-01T00:00:00+00:00"
            row["file_path"] = "a.pdf"
        rows[doc_id] = row
    async with storage._storage_lock:
        storage._data.update(rows)

    paged_ids: list[str] = []
    for page in (1, 2, 3):
        docs, total = await storage.get_docs_paginated(
            page=page,
            page_size=10,
            sort_field=sort_field,
            sort_direction=sort_direction,
        )
        assert total == 25
        paged_ids.extend(doc_id for doc_id, _ in docs)

    expected = sorted(
        rows,
        key=lambda doc_id: (rows[doc_id][sort_field], doc_id),
        reverse=sort_direction == "desc",
    )
    assert len(paged_ids) == len(set(paged_ids)) == 25
    assert paged_ids == expected


@pytest.mark.asyncio
async def test_doc_status_upsert_preserves_caller_file_path(tmp_path):
    storage = JsonDocStatusStorage(
        namespace=NameSpace.DOC_STATUS,
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()

    await storage.upsert(
        {
            "doc-1": _doc(
                DocStatus.PENDING.value,
                "/tmp/uploads/report.[native-Fi].pdf",
            )
        }
    )

    assert (await storage.get_by_id("doc-1"))["file_path"] == (
        "/tmp/uploads/report.[native-Fi].pdf"
    )
    assert await storage.get_doc_by_file_basename("report.pdf") is None


@pytest.mark.asyncio
async def test_doc_status_basename_lookup_requires_canonical_stored_path(tmp_path):
    storage = JsonDocStatusStorage(
        namespace=NameSpace.DOC_STATUS,
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()

    async with storage._storage_lock:
        storage._data["doc-1"] = _doc(
            DocStatus.PROCESSED.value,
            "report.[native].pdf",
        )

    assert await storage.get_doc_by_file_basename("report.pdf") is None


@pytest.mark.asyncio
async def test_json_kv_upsert_preserves_caller_file_paths(tmp_path):
    full_docs = JsonKVStorage(
        namespace=NameSpace.KV_STORE_FULL_DOCS,
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    text_chunks = JsonKVStorage(
        namespace=NameSpace.KV_STORE_TEXT_CHUNKS,
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await full_docs.initialize()
    await text_chunks.initialize()

    await full_docs.upsert(
        {
            "doc-1": {
                "content": "full text",
                "file_path": "/tmp/uploads/report.[native-Fi].pdf",
            }
        }
    )
    await text_chunks.upsert(
        {
            "chunk-1": {
                "content": "chunk text",
                "tokens": 2,
                "chunk_order_index": 0,
                "full_doc_id": "doc-1",
                "file_path": "/tmp/uploads/report.[native-Fi].pdf",
            }
        }
    )

    assert (await full_docs.get_by_id("doc-1"))["file_path"] == (
        "/tmp/uploads/report.[native-Fi].pdf"
    )
    assert (await text_chunks.get_by_id("chunk-1"))["file_path"] == (
        "/tmp/uploads/report.[native-Fi].pdf"
    )


@pytest.mark.asyncio
async def test_get_docs_by_statuses_strict_raises_on_bad_record(tmp_path):
    """Strict scheduling contract: a record that cannot be converted raises;
    the relaxed default keeps the historical skip-and-log behavior."""
    storage = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()

    async with storage._storage_lock:
        storage._data.update(
            {
                "doc-good": _doc("failed", "good.pdf"),
                # Missing required fields → DocProcessingStatus(**data) raises.
                "doc-bad": {"status": "failed"},
            }
        )

    relaxed = await storage.get_docs_by_statuses([DocStatus.FAILED])
    assert set(relaxed) == {"doc-good"}

    with pytest.raises(TypeError):
        await storage.get_docs_by_statuses([DocStatus.FAILED], strict=True)


@pytest.mark.asyncio
async def test_get_docs_by_statuses_missing_status_skips_relaxed_raises_strict(
    tmp_path,
):
    """A record missing its ``status`` key is just another undeserializable
    record: skipped in relaxed mode, raised under strict.  Regression guard for
    reading ``v["status"]`` OUTSIDE the try, which crashed every relaxed caller
    on such a record instead of skipping it."""
    storage = JsonDocStatusStorage(
        namespace="doc_status",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=_DummyEmbeddingFunc(),
        workspace="test",
    )
    await storage.initialize()

    async with storage._storage_lock:
        storage._data.update(
            {
                "doc-good": _doc("failed", "good.pdf"),
                "doc-nostatus": {"file_path": "x.pdf"},  # no "status" key at all
            }
        )

    relaxed = await storage.get_docs_by_statuses([DocStatus.FAILED])
    assert set(relaxed) == {"doc-good"}  # skipped, not crashed

    with pytest.raises(KeyError):
        await storage.get_docs_by_statuses([DocStatus.FAILED], strict=True)
