"""``LightRAG.aget_document_graph``: the subgraph one document contributed."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.lightrag import LightRAG
from lightrag.utils import make_relation_chunk_key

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

    async def get_nodes_batch(self, node_ids):
        return {n: deepcopy(self.nodes[n]) for n in node_ids if n in self.nodes}

    async def get_edges_batch(self, pairs):
        result = {}
        for pair in pairs:
            data = self.edges.get(tuple(sorted((pair["src"], pair["tgt"]))))
            if data is not None:
                result[(pair["src"], pair["tgt"])] = deepcopy(data)
        return result


def _rag(*, max_graph_nodes=1000, status_row=None, entity_row=None, relation_row=None):
    nodes = {
        # tracked only in this document's chunk -> exclusive
        "Alpha": {"entity_id": "Alpha", "source_id": "c1", "description": "a"},
        # tracked in another document's chunk too -> shared
        "Beta": {"entity_id": "Beta", "source_id": "c1", "description": "b"},
        # no tracking row: falls back to source_id, placeholder ignored
        "Gamma": {
            "entity_id": "Gamma",
            "source_id": f"c2{GRAPH_FIELD_SEP}manual_creation",
        },
        # an empty tracking row is authoritative even though source_id is ours
        "Delta": {"entity_id": "Delta", "source_id": "c1"},
    }
    edges = {
        ("Alpha", "Beta"): {"source_id": "c1", "weight": 2.0},
        ("Beta", "Gamma"): {"source_id": f"c2{GRAPH_FIELD_SEP}c7"},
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
    return SimpleNamespace(
        max_graph_nodes=max_graph_nodes,
        doc_status=_KV(status_rows),
        full_entities=_KV(
            {"doc-1": entity_row}
            if entity_row is not None
            else {
                "doc-1": {
                    "entity_names": ["Alpha", "Beta", "Delta", "Gamma", "Gone"],
                    "count": 5,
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
                        ["Alpha", "Gone"],
                        ["Alpha", "Delta"],
                    ],
                    "count": 4,
                }
            }
        ),
        entity_chunks=_KV(entity_chunks),
        relation_chunks=_KV(relation_chunks),
        chunk_entity_relation_graph=_Graph(nodes, edges),
    )


async def test_document_graph_classifies_exclusive_shared_and_missing():
    rag = _rag()

    graph = await LightRAG.aget_document_graph(rag, "doc-1")

    assert graph.doc_id == "doc-1"
    assert graph.file_path == "a.md"
    assert graph.status == "processed"
    assert graph.anchors_found is True
    assert graph.is_truncated is False
    assert [node.id for node in graph.nodes] == ["Alpha", "Beta", "Delta", "Gamma"]
    assert graph.nodes[0].properties["description"] == "a"
    assert [(e.id, e.source, e.target) for e in graph.edges] == [
        ("Alpha-Beta", "Beta", "Alpha"),
        ("Beta-Gamma", "Beta", "Gamma"),
    ]
    assert graph.edges[0].properties["weight"] == 2.0
    assert graph.exclusive_entities == ["Alpha", "Gamma"]
    assert graph.exclusive_relations == [["Beta", "Alpha"]]
    assert graph.missing_entities == ["Gone"]
    assert graph.missing_relations == [["Alpha", "Delta"], ["Alpha", "Gone"]]
    # Tracking rows are read only for objects that are in the graph.
    assert "Gone" not in rag.entity_chunks.reads


async def test_document_graph_truncation_is_capped_by_max_graph_nodes():
    rag = _rag(max_graph_nodes=2)

    graph = await LightRAG.aget_document_graph(rag, "doc-1", max_nodes=50)

    # Beta has two relations in this document; Alpha wins the tie with Gamma
    # on name. Only the edge between kept nodes is returned.
    assert graph.is_truncated is True
    assert [node.id for node in graph.nodes] == ["Alpha", "Beta"]
    assert [edge.id for edge in graph.edges] == ["Alpha-Beta"]
    # Classification still covers the whole document.
    assert graph.exclusive_entities == ["Alpha", "Gamma"]
    assert graph.missing_entities == ["Gone"]


async def test_document_graph_unknown_document_is_none():
    assert await LightRAG.aget_document_graph(_rag(), "doc-404") is None


async def test_document_graph_without_anchors_or_chunks():
    rag = _rag(status_row={"status": "pending", "chunks_list": []})
    rag.full_entities.rows.clear()
    rag.full_relations.rows.clear()

    graph = await LightRAG.aget_document_graph(rag, "doc-1")

    assert graph.anchors_found is False
    assert graph.status == "pending"
    assert graph.nodes == [] and graph.edges == []
    # No chunk list to compare against: exclusivity is unknown, not empty.
    assert graph.exclusive_entities is None
    assert graph.exclusive_relations is None
    assert rag.entity_chunks.reads == []
