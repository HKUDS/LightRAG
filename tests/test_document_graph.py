"""``LightRAG.aget_document_graph``: what one document contributed, by name."""

from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from lightrag import utils_graph
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.exceptions import DocumentGraphTooLargeError
from lightrag.lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer, make_relation_chunk_key

pytestmark = pytest.mark.offline


class _KV:
    def __init__(self, rows=None):
        self.rows = deepcopy(rows or {})
        self.reads: list = []

    async def get_by_id(self, key):
        self.reads.append(key)
        return deepcopy(self.rows.get(key))

    async def get_by_ids(self, keys):
        self.reads.extend(keys)
        return [deepcopy(self.rows.get(key)) for key in keys]


class _Graph:
    """Undirected, like the default NetworkX backend."""

    def __init__(self, nodes, edges):
        self.nodes = deepcopy(nodes)
        self.edges = {tuple(sorted(pair)): data for pair, data in edges.items()}
        self.reads: list = []

    async def get_nodes_batch(self, node_ids):
        self.reads.append(list(node_ids))
        return {n: deepcopy(self.nodes[n]) for n in node_ids if n in self.nodes}

    async def get_nodes_edges_batch(self, node_ids):
        return {
            name: [pair for pair in self.edges if name in pair] for name in node_ids
        }

    async def get_edges_batch(self, pairs):
        self.reads.append(list(pairs))
        result = {}
        for pair in pairs:
            data = self.edges.get(tuple(sorted((pair["src"], pair["tgt"]))))
            if data is not None:
                result[(pair["src"], pair["tgt"])] = deepcopy(data)
        return result


class _PreviewRag(SimpleNamespace):
    _surviving_endpoint_chunks = LightRAG._surviving_endpoint_chunks


def _rag(*, status_row=None, entity_row=None, relation_row=None):
    nodes = {
        # tracked only in this document's chunk -> exclusive
        "Alpha": {"entity_id": "Alpha", "source_id": "c1", "description": "a"},
        # tracked in another document's chunk too -> shared
        "Beta": {"entity_id": "Beta", "source_id": "c1", "description": "b"},
        # no tracking row: falls back to source_id; the placeholder survives
        # deletion's subtraction, so the entity is kept -> shared
        "Gamma": {
            "entity_id": "Gamma",
            "source_id": f"c2{GRAPH_FIELD_SEP}manual_creation",
        },
        # a bare endpoint record: stored, and kept by deletion -> shared
        "Bare": {},
        # an empty tracking row falls back to source_id, as deletion does
        # -> exclusive
        "Delta": {"entity_id": "Delta", "source_id": "c1"},
    }
    edges = {
        ("Alpha", "Beta"): {"source_id": "c1", "weight": 2.0},
        # a legacy self-loop kept in the anchors by migration
        ("Alpha", "Alpha"): {"source_id": "c1"},
        ("Beta", "Gamma"): {"source_id": f"c2{GRAPH_FIELD_SEP}c7"},
        # dangling: its Gone endpoint has no node, deletion still removes it
        ("Beta", "Gone"): {"source_id": "c1"},
        # hand-made, no source, not in the anchors: goes with Alpha
        ("Zeta", "Alpha"): {"description": "curated"},
    }
    entity_chunks = {
        "Alpha": {"chunk_ids": ["c1"], "count": 1},
        "Beta": {"chunk_ids": ["c1", "c9"], "count": 2},
        "Delta": {"chunk_ids": [], "count": 0},
    }
    relation_chunks = {make_relation_chunk_key("Alpha", "Beta"): {"chunk_ids": ["c1"]}}
    status_rows = {
        "doc-1": status_row
        if status_row is not None
        else {"status": "processed", "file_path": "a.md", "chunks_list": ["c1", "c2"]}
    }
    return _PreviewRag(
        text_chunks=_KV({"c7": {"content": "live"}}),
        doc_status=_KV(status_rows),
        full_entities=_KV(
            {"doc-1": entity_row}
            if entity_row is not None
            else {
                "doc-1": {
                    "entity_names": ["Alpha", "Bare", "Beta", "Delta", "Gamma", "Gone"],
                    "count": 6,
                }
            }
        ),
        full_relations=_KV(
            {"doc-1": relation_row}
            if relation_row is not None
            else {
                "doc-1": {
                    # stored reversed: the edge must still be found
                    "relation_pairs": [
                        ["Beta", "Alpha"],
                        ["Beta", "Gamma"],
                        ["Beta", "Gone"],
                        ["Alpha", "Delta"],
                        ["Alpha", "Alpha"],
                    ],
                    "count": 5,
                }
            }
        ),
        entity_chunks=_KV(entity_chunks),
        relation_chunks=_KV(relation_chunks),
        chunk_entity_relation_graph=_Graph(nodes, edges),
    )


async def test_document_graph_classifies_exclusive_shared_and_missing(monkeypatch):
    # Small batches, so classification spans several graph reads.
    monkeypatch.setattr(utils_graph, "DOCUMENT_GRAPH_BATCH_SIZE", 2)
    rag = _rag()

    graph = await LightRAG.aget_document_graph(rag, "doc-1")

    assert graph.doc_id == "doc-1"
    assert graph.file_path == "a.md"
    assert graph.status == "processed"
    assert graph.anchors_found is True
    assert graph.exclusive_entities == ["Alpha", "Delta"]
    assert graph.shared_entities == ["Bare", "Beta", "Gamma"]
    assert graph.missing_entities == ["Gone"]
    assert graph.exclusive_relations == [
        ["Alpha", "Alpha"],
        ["Beta", "Alpha"],
        ["Beta", "Gone"],
    ]
    assert graph.shared_relations == [["Beta", "Gamma"]]
    assert graph.missing_relations == [["Alpha", "Delta"]]
    assert graph.removed_with_endpoint_relations == [["Alpha", "Zeta"]]
    assert len(rag.chunk_entity_relation_graph.reads) > 2
    assert "nodes" not in graph.model_dump()

    # A live chunk cited only by an incident edge rescues Delta.
    rag.chunk_entity_relation_graph.edges[("Delta", "Other")] = {"source_id": "c7"}
    rescued = await LightRAG.aget_document_graph(rag, "doc-1")
    assert rescued.exclusive_entities == ["Alpha"]
    assert rescued.shared_entities == ["Bare", "Beta", "Delta", "Gamma"]


@pytest.mark.parametrize(
    ("limit", "relation_count", "graph_read"),
    [
        # Six entities (Gone included) and five relations: one over the
        # bound, refused before any graph read.
        pytest.param(10, 5, False, id="anchors"),
        # The anchors fit; the hand-made Alpha-Zeta edge then tips it over.
        pytest.param(11, 6, True, id="removed_with_endpoint"),
    ],
)
async def test_document_graph_over_the_bound_is_refused(
    monkeypatch, limit, relation_count, graph_read
):
    monkeypatch.setattr(utils_graph, "DOCUMENT_GRAPH_MAX_OBJECTS", limit)
    rag = _rag()

    with pytest.raises(DocumentGraphTooLargeError) as exc_info:
        await LightRAG.aget_document_graph(rag, "doc-1")

    assert (exc_info.value.entity_count, exc_info.value.relation_count) == (
        6,
        relation_count,
    )
    assert exc_info.value.limit == limit
    assert bool(rag.chunk_entity_relation_graph.reads) is graph_read
    assert bool(rag.entity_chunks.reads) is graph_read


async def test_document_graph_without_anchors_or_chunks():
    rag = _rag(status_row={"status": "pending", "chunks_list": []})
    rag.full_entities.rows.clear()
    rag.full_relations.rows.clear()

    assert await LightRAG.aget_document_graph(rag, "doc-404") is None
    graph = await LightRAG.aget_document_graph(rag, "doc-1")

    assert graph.anchors_found is False
    assert graph.status == "pending"
    # No chunk list to compare against: the classes are unknown, not empty.
    assert graph.exclusive_entities is None
    assert graph.shared_entities is None
    assert graph.exclusive_relations is None
    assert graph.shared_relations is None
    assert graph.removed_with_endpoint_relations is None
    assert graph.missing_entities == [] and graph.missing_relations == []
    assert rag.entity_chunks.reads == []


# ---- Parity with deletion: real storages, stub LLM -------------------------


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


# doc-a contributes Bar and Gamma alone and shares Foo with doc-b.
_DOCS = {
    "doc-a": "AONLY paragraph.",
    "doc-b": "BONLY paragraph.",
}
_EXTRACTS = {
    "AONLY": (
        "entity<|#|>Foo<|#|>concept<|#|>Foo seen in A\n"
        "entity<|#|>Bar<|#|>concept<|#|>Bar seen in A\n"
        "entity<|#|>Gamma<|#|>concept<|#|>Gamma seen in A\n"
        "relation<|#|>Foo<|#|>Bar<|#|>linked<|#|>Foo links Bar in A\n"
    ),
    "BONLY": (
        "entity<|#|>Foo<|#|>concept<|#|>Foo seen in B\n"
        "entity<|#|>Baz<|#|>concept<|#|>Baz seen in B\n"
        "relation<|#|>Foo<|#|>Baz<|#|>linked<|#|>Foo links Baz in B\n"
    ),
}


async def _stub_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    for marker, extract in _EXTRACTS.items():
        if f"{marker} paragraph" in prompt:
            return extract + "<|COMPLETE|>"
    raise AssertionError(f"unexpected LLM prompt: {prompt[:200]!r}")


@pytest.fixture
async def real_rag(tmp_path):
    instance = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"docgraph_{uuid4().hex}",
        llm_model_func=_stub_llm,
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


async def test_document_graph_exclusive_set_is_what_deletion_removes(real_rag):
    rag = real_rag
    for doc_id, text in _DOCS.items():
        await rag.ainsert(text, ids=[doc_id], file_paths=[f"{doc_id}.txt"])
    (chunk_a,) = (await rag.doc_status.get_by_id("doc-a"))["chunks_list"]
    # A present but empty tracking row: deletion falls back to source_id,
    # which names doc-a's chunk, and removes Bar.
    await rag.entity_chunks.upsert({"Bar": {"chunk_ids": [], "count": 0}})
    # A placeholder survives deletion's subtraction, so Gamma is kept.
    await rag.entity_chunks.upsert(
        {"Gamma": {"chunk_ids": [chunk_a, "manual_creation"], "count": 2}}
    )

    await rag.acreate_entity("Qux", {"description": "Curated entity"})
    await rag.acreate_relation("Bar", "Qux", {"description": "Curated relation"})
    graph = rag.chunk_entity_relation_graph
    assert await graph.has_edge("Bar", "Qux")
    # A placeholder cannot rescue Bar because it is not a stored chunk.
    await rag.relation_chunks.upsert(
        {
            make_relation_chunk_key("Foo", "Bar"): {
                "chunk_ids": [chunk_a, "manual_creation"],
                "count": 2,
            }
        }
    )

    preview = await rag.aget_document_graph("doc-a")
    assert preview.exclusive_entities == ["Bar"]
    assert preview.shared_entities == ["Foo", "Gamma"]
    assert preview.exclusive_relations == [["Bar", "Foo"]]
    assert preview.shared_relations == []
    # The curated relation is not in doc-a's rows but goes with Bar.
    assert preview.removed_with_endpoint_relations == [["Bar", "Qux"]]
    assert preview.missing_entities == [] and preview.missing_relations == []

    result = await rag.adelete_by_doc_id("doc-a")
    assert result.status == "success"

    assert await graph.has_node("Qux")
    candidates = preview.exclusive_entities + preview.shared_entities
    survivors = await graph.get_nodes_batch(candidates)
    assert sorted(set(candidates) - set(survivors)) == preview.exclusive_entities
    removed_with_endpoint = preview.removed_with_endpoint_relations
    pairs = preview.exclusive_relations + preview.shared_relations
    pairs += removed_with_endpoint
    kept_edges = await graph.get_edges_batch([{"src": s, "tgt": t} for s, t in pairs])
    removed = sorted(list(pair) for pair in pairs if tuple(pair) not in kept_edges)
    assert removed == sorted(preview.exclusive_relations + removed_with_endpoint)
