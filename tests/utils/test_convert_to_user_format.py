"""``convert_to_user_format`` builds the ``/query/data`` payload."""

import pytest

from lightrag.utils import convert_to_user_format

pytestmark = pytest.mark.offline


def test_convert_to_user_format_exposes_vector_score():
    """Each record carries its ``vector_score``, ``None`` when it has none,
    whether the row is built from the original record or from the context."""
    entity = {"entity_name": "Alpha", "vector_score": 0.7}
    relation = {"src_id": "Alpha", "tgt_id": "Beta", "vector_score": 0.6}
    data = convert_to_user_format(
        entities_context=[{"entity": "Alpha"}, {"entity": "Gamma"}],
        relations_context=[{"entity1": "Alpha", "entity2": "Beta"}],
        chunks=[
            {"content": "c", "chunk_id": "chunk-1", "vector_score": 0.8},
            {"content": "d", "chunk_id": "chunk-2"},
        ],
        references=[],
        query_mode="mix",
        entity_id_to_original={"Alpha": entity},
        relation_id_to_original={("Alpha", "Beta"): relation},
    )["data"]
    assert [e["vector_score"] for e in data["entities"]] == [0.7, None]
    assert data["relationships"][0]["vector_score"] == 0.6
    assert [c["vector_score"] for c in data["chunks"]] == [0.8, None]
