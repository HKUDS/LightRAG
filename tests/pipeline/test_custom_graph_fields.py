"""Custom graph fields survive the manual and custom-KG creation paths.

Regression for #2101 / #2488: ``acreate_entity`` and ``ainsert_custom_kg``
copied only their fixed schema fields into the node/edge payload, so every
other key the caller supplied was silently dropped. The create paths now
preserve them: scalars under the portable attribute rule, lists/dicts as
their JSON text, and names validated like any other graph attribute.

Every case runs the real pipeline on the file-backed default storages with a
stub LLM/embedding, mirroring ``test_custom_kg_provenance_merge.py``.
"""

import json
from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id

pytestmark = pytest.mark.offline

CURATED_TEXT = "Curated note about Foo."


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


async def _llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    raise AssertionError(f"unexpected LLM call: {prompt[:200]!r}")


@pytest.fixture
async def rag(tmp_path):
    instance = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"custom_fields_{uuid4().hex}",
        llm_model_func=_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        entity_extract_max_gleaning=0,
        max_parallel_insert=1,
    )
    await instance.initialize_storages()
    try:
        yield instance
    finally:
        await instance.finalize_storages()


def _custom_kg(*, entity_extra=None, relation_extra=None) -> dict:
    return {
        "chunks": [
            {
                "content": CURATED_TEXT,
                "source_id": "curated",
                "file_path": "curated.md",
            }
        ],
        "entities": [
            {
                "entity_name": "Foo",
                "entity_type": "concept",
                "description": "Curated Foo",
                "source_id": "curated",
                "file_path": "curated.md",
                **(entity_extra or {}),
            }
        ],
        "relationships": [
            {
                "src_id": "Foo",
                "tgt_id": "Bar",
                "description": "Curated link",
                "keywords": "curated",
                "source_id": "curated",
                "file_path": "curated.md",
                **(relation_extra or {}),
            }
        ],
    }


# --- acreate_entity / acreate_relation ---------------------------------------


@pytest.mark.asyncio
async def test_acreate_entity_preserves_custom_fields(rag):
    await rag.acreate_entity(
        "Foo",
        {
            "description": "Curated Foo",
            "entity_type": "concept",
            # Reserved keys the path computes: the caller's values must lose.
            "created_at": 0,
            "entity_id": "bogus",
            # Custom fields of every storable shape.
            "department": "Physics",
            "confidence": 0.95,
            "level": 3,
            "verified": True,
            "aliases": ["F. Foo", "Foo!"],
            "meta": {"source": "manual"},
        },
    )

    node = await rag.chunk_entity_relation_graph.get_node("Foo")
    assert node["department"] == "Physics"
    assert node["confidence"] == 0.95
    assert node["level"] == 3
    assert node["verified"] is True
    # Complex values are stored as JSON text: GraphML cannot carry a nested
    # value, and the Cypher backends would store one as a non-portable type.
    assert isinstance(node["aliases"], str)
    assert json.loads(node["aliases"]) == ["F. Foo", "Foo!"]
    assert isinstance(node["meta"], str)
    assert json.loads(node["meta"]) == {"source": "manual"}
    # The reserved keys keep their computed values, not the caller's.
    assert node["entity_id"] == "Foo"
    assert node["created_at"] > 0


@pytest.mark.asyncio
async def test_acreate_entity_without_custom_fields_is_unchanged(rag):
    """The no-custom-fields payload keeps exactly the schema fields: the
    extraction must not invent keys (siblings differ, so a swapped default
    would show up here)."""
    await rag.acreate_entity("Foo", {"description": "Curated Foo"})

    node = await rag.chunk_entity_relation_graph.get_node("Foo")
    assert node == {
        "entity_id": "Foo",
        "entity_type": "UNKNOWN",
        "description": "Curated Foo",
        "source_id": "manual_creation",
        "file_path": "manual_creation",
        "created_at": node["created_at"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra,match",
    [
        ({"department": None}, "attribute 'department'"),  # None is unstorable
        ({"a.b": "x"}, "attribute name 'a.b'"),  # a MongoDB field path
        ({"$set": "x"}, "attribute name '\\$set'"),  # a MongoDB operator
        ({"aliases": [{"a"}]}, "JSON-serializable"),  # a set inside a list
        ({"bad": float("nan")}, "attribute 'bad'"),  # NaN is not finite
        ({"huge": 2**63}, "64-bit integer"),  # past the int64 bound
    ],
    ids=["none", "dot-name", "dollar-name", "set-value", "nan", "int64"],
)
async def test_acreate_entity_rejects_unstorable_custom_field(
    rag, extra, match
):
    with pytest.raises(ValueError, match=match):
        await rag.acreate_entity("Foo", {"description": "Curated Foo", **extra})

    # The refusal happens before the first write: nothing is stored.
    assert await rag.chunk_entity_relation_graph.get_node("Foo") is None
    assert (
        await rag.entities_vdb.get_by_id(compute_mdhash_id("Foo", prefix="ent-"))
        is None
    )


@pytest.mark.asyncio
async def test_acreate_relation_preserves_custom_fields(rag):
    await rag.acreate_entity("Foo", {"description": "Curated Foo"})
    await rag.acreate_entity("Bar", {"description": "Curated Bar"})
    await rag.acreate_relation(
        "Foo",
        "Bar",
        {
            "description": "Curated link",
            "keywords": "curated",
            # Reserved keys the path computes: the caller's values must lose.
            "created_at": 0,
            # Custom fields of every storable shape.
            "relation_type": "COLLABORATES_WITH",
            "confidence": 0.5,
            "periods": ["2024-01"],
        },
    )

    edge = await rag.chunk_entity_relation_graph.get_edge("Foo", "Bar")
    assert edge["relation_type"] == "COLLABORATES_WITH"
    assert edge["confidence"] == 0.5
    assert isinstance(edge["periods"], str)
    assert json.loads(edge["periods"]) == ["2024-01"]
    assert edge["created_at"] > 0


@pytest.mark.asyncio
async def test_acreate_entity_custom_fields_survive_a_later_edit(rag):
    """An edit merges into the stored object, so the custom fields it does
    not mention keep their values (the edit path still rejects unknown keys,
    so they cannot be updated through it)."""
    await rag.acreate_entity(
        "Foo",
        {"description": "Curated Foo", "department": "Physics"},
    )
    await rag.aedit_entity("Foo", {"description": "Edited Foo"})

    node = await rag.chunk_entity_relation_graph.get_node("Foo")
    assert node["description"] == "Edited Foo"
    assert node["department"] == "Physics"


# --- ainsert_custom_kg ---------------------------------------------------------


@pytest.mark.asyncio
async def test_ainsert_custom_kg_preserves_custom_fields(rag):
    await rag.ainsert_custom_kg(
        _custom_kg(
            entity_extra={"department": "Physics", "aliases": ["F. Foo"]},
            relation_extra={"relation_type": "COLLABORATES_WITH"},
        )
    )

    node = await rag.chunk_entity_relation_graph.get_node("Foo")
    assert node["department"] == "Physics"
    assert isinstance(node["aliases"], str)
    assert json.loads(node["aliases"]) == ["F. Foo"]

    edge = await rag.chunk_entity_relation_graph.get_edge("Foo", "Bar")
    assert edge["relation_type"] == "COLLABORATES_WITH"

    # The custom fields stay out of the vector payloads, which keep their
    # fixed schema.
    vector = await rag.entities_vdb.get_by_id(compute_mdhash_id("Foo", prefix="ent-"))
    assert vector is not None
    assert "department" not in vector
    assert "aliases" not in vector


@pytest.mark.asyncio
async def test_ainsert_custom_kg_rejects_bad_custom_field_before_any_write(rag):
    payload = _custom_kg(relation_extra=None)
    payload["relationships"].append(
        {
            "src_id": "Foo",
            "tgt_id": "Baz",
            "description": "Another link",
            "keywords": "curated",
            "source_id": "curated",
            "invalid_field": None,  # refused by the portable attribute rule
        }
    )

    with pytest.raises(ValueError, match=r"relationships\[1\]"):
        await rag.ainsert_custom_kg(payload)

    # Validation runs before the first write: no chunk, entity or edge landed.
    chunk_id = compute_mdhash_id(CURATED_TEXT, prefix="chunk-")
    assert await rag.text_chunks.get_by_id(chunk_id) is None
    assert await rag.chunks_vdb.get_by_id(chunk_id) is None
    assert await rag.chunk_entity_relation_graph.get_node("Foo") is None
    assert await rag.chunk_entity_relation_graph.get_edge("Foo", "Bar") is None