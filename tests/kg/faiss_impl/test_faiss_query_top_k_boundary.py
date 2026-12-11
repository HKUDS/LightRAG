"""``FaissVectorDBStorage.query()`` must answer "no rows" for a non-positive
``top_k`` instead of letting ``faiss.Index.search`` fail underneath it.

``QueryParam.top_k`` / ``chunk_top_k`` come straight from the ``TOP_K`` /
``CHUNK_TOP_K`` env vars (or the REST request body) with no minimum enforced
anywhere, and ``operate.py`` passes them straight through to
``entities_vdb.query`` / ``relationships_vdb.query`` / ``chunks_vdb.query``.
Before the guard this fix adds, ``top_k <= 0`` reached ``index.search``
unguarded, and ``faiss``'s own Python wrapper
(``faiss/class_wrappers.py::replacement_search``) asserts ``k > 0`` and
raises a bare ``AssertionError`` for it -- on an empty index as much as a
populated one. That is a crash, not an answer, so a misconfigured
``TOP_K=0`` took the whole query down instead of retrieving nothing from
this vector index.
"""

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from lightrag.kg.faiss_impl import FaissVectorDBStorage  # noqa: E402
from lightrag.kg.shared_storage import (  # noqa: E402
    initialize_share_data,
    finalize_share_data,
)
from lightrag.utils import EmbeddingFunc  # noqa: E402

DIM = 8


@pytest.fixture(autouse=True)
def _shared_data():
    finalize_share_data()
    initialize_share_data()
    yield
    finalize_share_data()


class _CountingEmbed:
    """Async embedding callable that records how many times it ran."""

    def __init__(self, dim: int = DIM):
        self.dim = dim
        self.call_count = 0

    async def __call__(self, texts, **kwargs):
        self.call_count += 1
        return np.array(
            [np.full(self.dim, i + 1, dtype=np.float32) for i, _ in enumerate(texts)]
        )


def _make_storage(tmp_path, embed: _CountingEmbed) -> FaissVectorDBStorage:
    return FaissVectorDBStorage(
        namespace="test_vectors",
        workspace="ws",
        global_config={
            "working_dir": str(tmp_path),
            "embedding_batch_num": 32,
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
        },
        embedding_func=EmbeddingFunc(embedding_dim=DIM, max_token_size=512, func=embed),
        meta_fields={"content"},
    )


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, -1, -5])
async def test_query_non_positive_top_k_returns_no_rows_populated_index(
    tmp_path, top_k
):
    """A populated index must not crash: faiss.Index.search(k<=0) asserts."""
    embed = _CountingEmbed()
    storage = _make_storage(tmp_path, embed)
    await storage.initialize()

    await storage.upsert({"id1": {"content": "alpha"}})
    await storage.index_done_callback()
    assert storage._index.ntotal == 1

    embed.call_count = 0  # reset after the upsert's own embedding call
    results = await storage.query("alpha", top_k=top_k)

    assert results == []
    assert embed.call_count == 0, "a non-positive top_k must not embed the query"


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, -1])
async def test_query_non_positive_top_k_returns_no_rows_empty_index(tmp_path, top_k):
    """Same guard on an empty index, where faiss.Index.search(k<=0) also asserts."""
    embed = _CountingEmbed()
    storage = _make_storage(tmp_path, embed)
    await storage.initialize()
    assert storage._index.ntotal == 0

    results = await storage.query("alpha", top_k=top_k)

    assert results == []
    assert embed.call_count == 0


@pytest.mark.offline
@pytest.mark.asyncio
async def test_query_non_positive_top_k_short_circuits_with_query_embedding(tmp_path):
    """The guard fires before the index too, even when no embedding call is
    involved at all (``query_embedding`` supplied directly)."""
    embed = _CountingEmbed()
    storage = _make_storage(tmp_path, embed)
    await storage.initialize()

    await storage.upsert({"id1": {"content": "alpha"}})
    await storage.index_done_callback()

    results = await storage.query("alpha", top_k=0, query_embedding=[1.0] * DIM)

    assert results == []


@pytest.mark.offline
@pytest.mark.asyncio
async def test_query_positive_top_k_still_returns_rows(tmp_path):
    """Regression guard: the new early return must not swallow a normal,
    positive top_k query."""
    embed = _CountingEmbed()
    storage = _make_storage(tmp_path, embed)
    await storage.initialize()

    await storage.upsert({"id1": {"content": "alpha"}})
    await storage.index_done_callback()

    results = await storage.query("alpha", top_k=5, query_embedding=[1.0] * DIM)

    assert len(results) == 1
    assert results[0]["id"] == "id1"
