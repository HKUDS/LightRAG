"""``ainsert_custom_kg`` must attribute every chunk that shares a source alias.

``examples/insert_custom_kg.py`` puts two chunks under ``Source1`` and points
CompanyA, ProductX and their relation at that alias. The alias map used to keep
only the last chunk, so the first chunk stayed in ``text_chunks`` with no graph
object naming it.

The existing custom-KG tests were considered and cannot take this case:
``test_custom_kg_provenance_merge.py`` uses one chunk per alias,
``test_custom_kg_file_path_validation.py`` rejects unstorable paths, and
``tests/kg/test_batch_graph_operations.py`` also uses one chunk per alias.
"""

from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id

pytestmark = pytest.mark.offline

FIRST_CHUNK = (
    "ProductX, developed by CompanyA, has revolutionized the market "
    "with its cutting-edge features."
)
SECOND_CHUNK = "One outstanding feature of ProductX is its advanced AI capabilities."
FIRST_CHUNK_ID = compute_mdhash_id(FIRST_CHUNK, prefix="chunk-")
SECOND_CHUNK_ID = compute_mdhash_id(SECOND_CHUNK, prefix="chunk-")
SHARED_SOURCE_IDS = GRAPH_FIELD_SEP.join([FIRST_CHUNK_ID, SECOND_CHUNK_ID])


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


async def _llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    raise AssertionError("custom KG must not call the LLM")


@pytest.fixture
async def rag(tmp_path):
    instance = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"custom_kg_alias_{uuid4().hex}",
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


def _shared_alias_kg(*, weight: float) -> dict:
    return {
        "chunks": [
            {"content": FIRST_CHUNK, "source_id": "Source1"},
            {"content": SECOND_CHUNK, "source_id": "Source1"},
        ],
        "entities": [
            {
                "entity_name": "CompanyA",
                "entity_type": "Organization",
                "description": "A major technology company",
                "source_id": "Source1",
            },
            {
                "entity_name": "ProductX",
                "entity_type": "Product",
                "description": "A popular product developed by CompanyA",
                "source_id": "Source1",
            },
        ],
        "relationships": [
            {
                "src_id": "CompanyA",
                "tgt_id": "ProductX",
                "description": "CompanyA develops ProductX",
                "keywords": "develop, produce",
                "weight": weight,
                "source_id": "Source1",
            }
        ],
    }


@pytest.mark.asyncio
async def test_shared_chunk_alias_attributes_every_matching_chunk(rag):
    await rag.ainsert_custom_kg(_shared_alias_kg(weight=2.0))

    graph = rag.chunk_entity_relation_graph
    company = await graph.get_node("CompanyA")
    product = await graph.get_node("ProductX")
    edge = await graph.get_edge("CompanyA", "ProductX")
    company_tracking = await rag.entity_chunks.get_by_id("CompanyA")
    product_tracking = await rag.entity_chunks.get_by_id("ProductX")

    assert company["source_id"] == SHARED_SOURCE_IDS
    assert product["source_id"] == SHARED_SOURCE_IDS
    assert edge["source_id"] == SHARED_SOURCE_IDS
    assert company_tracking["chunk_ids"] == [FIRST_CHUNK_ID, SECOND_CHUNK_ID]
    assert product_tracking["chunk_ids"] == [FIRST_CHUNK_ID, SECOND_CHUNK_ID]
    assert await rag.text_chunks.get_by_id(FIRST_CHUNK_ID) is not None
    assert await rag.text_chunks.get_by_id(SECOND_CHUNK_ID) is not None


@pytest.mark.asyncio
async def test_shared_chunk_alias_raises_relation_weight_floor_before_writes(rag):
    with pytest.raises(
        ValueError, match=r"Custom KG relationships\[0\].*evidence count 2"
    ):
        await rag.ainsert_custom_kg(_shared_alias_kg(weight=1.0))

    graph = rag.chunk_entity_relation_graph
    assert await graph.get_node("CompanyA") is None
    assert await rag.text_chunks.get_by_id(FIRST_CHUNK_ID) is None
    assert await rag.text_chunks.get_by_id(SECOND_CHUNK_ID) is None
