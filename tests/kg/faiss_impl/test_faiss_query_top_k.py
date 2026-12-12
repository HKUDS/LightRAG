"""``FaissVectorDBStorage.query`` refuses a non-positive ``top_k`` (#5152).

faiss's Python wrapper asserts ``k > 0`` and raises a bare, message-less
``AssertionError``, which tells a caller nothing and differs from the explicit
``ValueError`` the Nano storage already raises for the same input. The guard
runs before the index is consulted, so an empty index refuses identically.

Existing coverage considered: ``test_faiss_deferred_delete.py`` drives
``query()`` but only with positive ``top_k``, and
``tests/kg/nano_impl/test_nano_deferred_delete.py`` pins the sibling Nano
backend, so neither can take this Faiss-specific case.
"""

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from lightrag.kg.faiss_impl import FaissVectorDBStorage  # noqa: E402
from lightrag.kg.shared_storage import (  # noqa: E402
    finalize_share_data,
    initialize_share_data,
)
from lightrag.utils import EmbeddingFunc  # noqa: E402

DIM = 8


@pytest.fixture(autouse=True)
def _shared_data():
    finalize_share_data()
    initialize_share_data()
    yield
    finalize_share_data()


async def _embed(texts, **kwargs):
    return np.ones((len(texts), DIM), dtype=np.float32)


async def _make_storage(tmp_path) -> FaissVectorDBStorage:
    storage = FaissVectorDBStorage(
        namespace="test_vectors",
        workspace="ws",
        global_config={
            "working_dir": str(tmp_path),
            "embedding_batch_num": 32,
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=DIM, max_token_size=512, func=_embed
        ),
        meta_fields={"content"},
    )
    await storage.initialize()
    return storage


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, -1])
async def test_query_refuses_a_non_positive_top_k(tmp_path, top_k):
    storage = await _make_storage(tmp_path)
    await storage.upsert({"id1": {"content": "alpha"}, "id2": {"content": "beta"}})
    await storage.index_done_callback()

    with pytest.raises(ValueError, match=rf"top_k must be a positive.*{top_k}"):
        await storage.query("alpha", top_k=top_k)


@pytest.mark.offline
@pytest.mark.asyncio
async def test_query_still_answers_a_positive_top_k(tmp_path):
    storage = await _make_storage(tmp_path)
    await storage.upsert({"id1": {"content": "alpha"}, "id2": {"content": "beta"}})
    await storage.index_done_callback()

    hits = await storage.query("alpha", top_k=1)
    assert len(hits) == 1
