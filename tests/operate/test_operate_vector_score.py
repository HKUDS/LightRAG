"""``/query/data`` reports each record's vector-search score as ``vector_score``.

The vector stores return a ``distance`` with every hit, and retrieval used to
drop it. A record reached only through the graph has no score of its own, and
the dedup steps that keep a graph-derived copy ahead of its vector-retrieved
twin must hand that copy the twin's score.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightrag.base import QueryParam
from lightrag.operate import _merge_all_chunks, _perform_kg_search

pytestmark = pytest.mark.offline


class _VDB:
    """A vector store returning fixed hits."""

    cosine_better_than_threshold = 0.2

    def __init__(self, results):
        self._results = results

    async def query(self, *args, **kwargs):
        return self._results


def _graph(nodes: dict, edges: dict) -> SimpleNamespace:
    return SimpleNamespace(
        get_nodes_batch=AsyncMock(return_value=nodes),
        node_degrees_batch=AsyncMock(return_value={name: 1 for name in nodes}),
        get_nodes_edges_batch=AsyncMock(
            return_value={name: list(edges) for name in nodes}
        ),
        get_edges_batch=AsyncMock(return_value=edges),
        edge_degrees_batch=AsyncMock(return_value={pair: 1 for pair in edges}),
    )


@pytest.mark.parametrize(
    "mode, entity_scores, relation_scores",
    [
        # Relations come only from expanding the vector-found entities.
        pytest.param("local", {"Alpha": 0.71, "Beta": 0.52}, [None], id="local"),
        # Entities come only from the vector-found relation's endpoints.
        pytest.param("global", {"Beta": None, "Alpha": None}, [0.64], id="global"),
        # Both, so the round-robin dedup keeps graph copies of Beta and of the
        # relation; they must carry the score of their vector-found twin.
        pytest.param("hybrid", {"Alpha": 0.71, "Beta": 0.52}, [0.64], id="hybrid"),
    ],
)
async def test_kg_search_scores_vector_hits_and_their_graph_copies(
    mode, entity_scores, relation_scores
):
    async def _embed(texts, **kwargs):
        return np.ones((len(texts), 4), dtype=np.float32)

    text_chunks_db = MagicMock()
    text_chunks_db.embedding_func = AsyncMock(side_effect=_embed)
    text_chunks_db.global_config = {}
    edge = {"weight": 1.0, "description": "rel"}

    result = await _perform_kg_search(
        query="q",
        ll_keywords="alpha, beta",
        hl_keywords="theme",
        knowledge_graph_inst=_graph(
            nodes={"Alpha": {"description": "a"}, "Beta": {"description": "b"}},
            edges={("Alpha", "Beta"): edge, ("Beta", "Alpha"): edge},
        ),
        entities_vdb=_VDB(
            [
                {"entity_name": "Alpha", "distance": 0.71},
                {"entity_name": "Beta", "distance": 0.52},
            ]
        ),
        relationships_vdb=_VDB(
            [{"src_id": "Beta", "tgt_id": "Alpha", "distance": 0.64}]
        ),
        text_chunks_db=text_chunks_db,
        query_param=QueryParam(mode=mode, top_k=5),
    )

    entities = {e["entity_name"]: e for e in result["final_entities"]}
    relations = result["final_relations"]
    # A graph-only record has no vector_score key; the user format reads None.
    scores = {name: e.get("vector_score") for name, e in entities.items()}
    assert scores == entity_scores
    assert [r.get("vector_score") for r in relations] == relation_scores
    if mode == "hybrid":
        # The graph copies won the dedup: an endpoint entity has no rank, and a
        # graph-expanded relation is keyed by src_tgt.
        assert "rank" not in entities["Beta"]
        assert relations[0]["src_tgt"] == ("Alpha", "Beta")


async def test_merge_all_chunks_keeps_score_when_entity_copy_wins(monkeypatch):
    vector_chunks = [
        {
            "content": "v",
            "file_path": "v.txt",
            "chunk_id": "chunk-v",
            "vector_score": 0.9,
        },
        {
            "content": "s",
            "file_path": "s.txt",
            "chunk_id": "chunk-s",
            "vector_score": 0.4,
        },
    ]
    # The entity path returns chunk-s first, so its copy wins the round-robin dedup.
    monkeypatch.setattr(
        "lightrag.operate._find_related_text_unit_from_entities",
        AsyncMock(
            return_value=[{"content": "s", "file_path": "s.txt", "chunk_id": "chunk-s"}]
        ),
    )
    merged = await _merge_all_chunks(
        filtered_entities=[{"entity_name": "Alpha"}],
        filtered_relations=[],
        vector_chunks=vector_chunks,
        text_chunks_db=SimpleNamespace(global_config={}),
        query_param=QueryParam(),
    )
    assert {c["chunk_id"]: c["vector_score"] for c in merged} == {
        "chunk-v": 0.9,
        "chunk-s": 0.4,
    }
