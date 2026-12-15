"""Regression tests for :func:`lightrag.utils.pick_by_vector_similarity`.

Missing stored vectors for candidate chunks are treated as a data
inconsistency. The function returns an empty list so callers fall back to the
WEIGHT retrieval method, while emitting a diagnostic warning that includes
counts and a sample of missing chunk IDs.
"""

from unittest.mock import patch

import numpy as np
import pytest

from lightrag.utils import logger as utils_logger
from lightrag.utils import pick_by_vector_similarity

pytestmark = pytest.mark.offline


class _StubChunksVDB:
    """Minimal vector store exposing only get_vectors_by_ids."""

    def __init__(self, vectors):
        self._vectors = vectors

    async def get_vectors_by_ids(self, ids):
        # Mimic a real backend: only return entries that actually exist.
        return {cid: self._vectors[cid] for cid in ids if cid in self._vectors}


async def test_partial_missing_vectors_falls_back_and_warns(monkeypatch):
    monkeypatch.setattr("lightrag.utils._CHUNK_VECTOR_BATCH_SIZE", 2)
    query_embedding = np.array([1.0, 0.0, 0.0])
    entity_info = [{"sorted_chunks": [f"c{i}" for i in range(9)]}]
    # Three empty reads between valid batches invalidate the entire ranking.
    # Include the last vector in the count and cap the sample across batches.
    vdb = _StubChunksVDB(
        {
            "c0": np.array([1.0, 0.0, 0.0]),
            "c1": np.array([0.9, 0.1, 0.0]),
            "c8": np.array([0.0, 0.0, 1.0]),
        }
    )

    with patch.object(utils_logger, "warning") as mock_warning:
        selected = await pick_by_vector_similarity(
            query="q",
            text_chunks_storage=None,
            chunks_vdb=vdb,
            num_of_chunks=5,
            entity_info=entity_info,
            embedding_func=None,
            query_embedding=query_embedding,
        )

    assert selected == []

    # The lightrag logger has propagate=False, so inspect the logger call directly.
    assert mock_warning.call_count == 1
    fmt, expected, retrieved, missing, sample = mock_warning.call_args.args
    assert "data inconsistency detected" in fmt
    assert expected == 9
    assert retrieved == 3
    assert missing == 6
    assert sample == ["c2", "c3", "c4", "c5", "c6"]


async def test_no_vectors_at_all_returns_empty():
    entity_info = [{"sorted_chunks": ["c0", "c1"]}]
    vdb = _StubChunksVDB({})

    with patch.object(utils_logger, "warning") as mock_warning:
        selected = await pick_by_vector_similarity(
            query="q",
            text_chunks_storage=None,
            chunks_vdb=vdb,
            num_of_chunks=5,
            entity_info=entity_info,
            embedding_func=None,
            query_embedding=np.array([1.0, 0.0, 0.0]),
        )

    assert selected == []
    assert any(
        "no vectors retrieved from chunks_vdb" in call.args[0]
        for call in mock_warning.call_args_list
    )
