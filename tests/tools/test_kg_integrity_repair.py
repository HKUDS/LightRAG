"""Tests for the KG integrity repair command construction."""

import io
import sys

import pytest

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("embedding_dim", "expected_embedding_dim"), [("", 1024), ("1536", 1536)]
)
def test_cli_opens_the_configured_backends(
    monkeypatch, embedding_dim, expected_embedding_dim
):
    """The constructor's defaults are file-backed: a CLI naming no backends
    audits an empty local directory against a server deployment and reports
    it clean."""
    import lightrag
    from lightrag.tools import kg_integrity_repair

    opened: dict[str, object] = {}

    class _Graph:
        pass

    class _KV:
        pass

    class _DocStatus:
        pass

    class _FakeRAG:
        def __init__(self, **kwargs):
            opened.update(kwargs)
            self.workspace = kwargs.get("workspace")
            self.chunk_entity_relation_graph = _Graph()
            self.text_chunks = _KV()
            self.doc_status = _DocStatus()

        async def initialize_storages(self):
            return None

        async def finalize_storages(self):
            return None

    async def _audit(_rag, *, apply):
        return {
            "entities_total": 1,
            "relations_total": 0,
            "missing_entity_anchors": {"doc-1": ["北京"]},
            "missing_relation_anchors": {},
            "orphan_entities": [],
            "orphan_relations": [],
            "repaired_docs": ["doc-1"],
        }

    monkeypatch.setenv("EMBEDDING_DIM", embedding_dim)
    # The server sanitizes this name to "off_line"; the tool must open the same.
    monkeypatch.setenv("WORKSPACE", "off-line")
    monkeypatch.setenv("LIGHTRAG_KV_STORAGE", "PGKVStorage")
    monkeypatch.setenv("LIGHTRAG_GRAPH_STORAGE", "Neo4JStorage")
    monkeypatch.setenv("LIGHTRAG_DOC_STATUS_STORAGE", "MongoDocStatusStorage")
    monkeypatch.setattr(lightrag, "LightRAG", _FakeRAG)
    monkeypatch.setattr(kg_integrity_repair, "audit_kg_integrity", _audit)
    monkeypatch.setattr(sys, "argv", ["kg_integrity_repair", "--apply", "--verbose"])
    # A cp1252 pipe (Windows) cannot encode the entity name. Printing it used to
    # raise after the repair, so the command exited with status 1.
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr(sys, "stdout", stdout)

    kg_integrity_repair.main()
    assert opened["embedding_func"].embedding_dim == expected_embedding_dim
    assert opened["workspace"] == "off_line"
    assert opened["kv_storage"] == "PGKVStorage"
    assert opened["graph_storage"] == "Neo4JStorage"
    assert opened["doc_status_storage"] == "MongoDocStatusStorage"
    # The audit never touches vectors, so no real vector store is opened.
    assert opened["vector_storage"] == "NoopVectorDBStorage"
    out = stdout.buffer.getvalue().decode("cp1252")
    assert "'off_line': graph _Graph, KV _KV, doc status _DocStatus" in out
    assert "doc-1: missing entity anchors: ['\\u5317\\u4eac']" in out


class _FakeGraph:
    def __init__(self, nodes, edges):
        self._nodes = nodes
        self._edges = edges

    async def get_all_nodes(self):
        return self._nodes

    async def get_all_edges(self):
        return self._edges


class _FakeKV:
    def __init__(self, rows):
        self._rows = rows

    async def get_by_id(self, key):
        return self._rows.get(key)

    async def get_by_ids(self, keys):
        return [self._rows.get(k) for k in keys]


class _FakeDocStatus:
    def __init__(self, rows):
        self._rows = rows

    async def get_docs_by_statuses(self, _statuses, strict=True):
        return self._rows


class _FakeRAG:
    def __init__(self, nodes, edges, chunks, doc_ids, entity_rows, relation_rows):
        self.chunk_entity_relation_graph = _FakeGraph(nodes, edges)
        self.text_chunks = _FakeKV(chunks)
        self.full_entities = _FakeKV(entity_rows)
        self.full_relations = _FakeKV(relation_rows)
        self.doc_status = _FakeDocStatus({d: {} for d in doc_ids})
        self.entity_chunks = None
        self.relation_chunks = None


async def test_audit_merges_source_ids_across_duplicate_edges_and_nodes():
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG(
        nodes=[
            {"entity_id": "A", "source_id": "chunk-1"},
            {"entity_id": "A", "source_id": "chunk-2"},
            {"entity_id": "B", "source_id": "chunk-1"},
        ],
        edges=[
            {"source": "A", "target": "B", "source_id": "orphan-chunk"},
            {"source": "B", "target": "A", "source_id": "chunk-2"},
            # doc-3 owns this relation and no entity. Its relation row names
            # the pair, so only its entity row is checked, and that row is a
            # dict the purge still rejects (no ``entity_names`` list).
            {"source": "C", "target": "D", "source_id": "chunk-3"},
        ],
        chunks={
            "chunk-1": {"full_doc_id": "doc-1"},
            "chunk-2": {"full_doc_id": "doc-2"},
            "chunk-3": {"full_doc_id": "doc-3"},
        },
        doc_ids=["doc-1", "doc-2", "doc-3"],
        entity_rows={"doc-3": {"count": 0}},
        relation_rows={"doc-3": {"relation_pairs": [["C", "D"]], "count": 1}},
    )

    report = await audit_kg_integrity(rag, apply=False)

    assert report["orphan_relations"] == []
    assert report["anchorless_docs"] == []
    assert report["missing_entity_anchors"] == {
        "doc-1": ["A", "B"],
        "doc-2": ["A"],
        "doc-3": [],
    }
    assert report["missing_relation_anchors"] == {"doc-2": [["A", "B"]]}
