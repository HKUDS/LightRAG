"""Non-positive top_k must select nothing, not every row."""

import numpy as np
import pytest

pytest.importorskip("nano_vectordb")

from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage  # noqa: E402
from lightrag.kg.shared_storage import (  # noqa: E402
    initialize_share_data,
    finalize_share_data,
)
from lightrag.utils import EmbeddingFunc  # noqa: E402

pytestmark = pytest.mark.offline

DIM = 8


async def _embed(texts, **kwargs):
    return np.ones((len(texts), DIM), dtype=np.float32)


@pytest.fixture(autouse=True)
def _shared_data():
    finalize_share_data()
    initialize_share_data()
    yield
    finalize_share_data()


@pytest.fixture
async def storage(tmp_path):
    instance = NanoVectorDBStorage(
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
    await instance.initialize()
    await instance.upsert(
        {
            "id1": {"content": "alpha"},
            "id2": {"content": "beta"},
        }
    )
    await instance.index_done_callback()
    try:
        yield instance
    finally:
        await instance.finalize()


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [0, -1])
async def test_non_positive_top_k_selects_nothing(storage, top_k):
    assert await storage.query("q", top_k=top_k, query_embedding=[1.0] * DIM) == []


@pytest.mark.asyncio
async def test_positive_top_k_still_returns_rows(storage):
    result = await storage.query("q", top_k=1, query_embedding=[1.0] * DIM)
    assert len(result) == 1
