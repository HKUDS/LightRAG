"""Tests for the KG integrity repair command construction."""

import pytest

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("embedding_dim", "expected_embedding_dim"), [("", 1024), ("1536", 1536)]
)
async def test_cli_opens_the_configured_backends(
    monkeypatch, capsys, embedding_dim, expected_embedding_dim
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
        return object()

    monkeypatch.setenv("EMBEDDING_DIM", embedding_dim)
    # The server sanitizes this name to "off_line"; the tool must open the same.
    monkeypatch.setenv("WORKSPACE", "off-line")
    monkeypatch.setenv("LIGHTRAG_KV_STORAGE", "PGKVStorage")
    monkeypatch.setenv("LIGHTRAG_GRAPH_STORAGE", "Neo4JStorage")
    monkeypatch.setenv("LIGHTRAG_DOC_STATUS_STORAGE", "MongoDocStatusStorage")
    monkeypatch.setattr(lightrag, "LightRAG", _FakeRAG)
    monkeypatch.setattr(kg_integrity_repair, "audit_kg_integrity", _audit)
    monkeypatch.setattr(kg_integrity_repair, "_print_report", lambda *_args: None)

    assert await kg_integrity_repair._async_main(apply=False, verbose=False) is True
    assert opened["embedding_func"].embedding_dim == expected_embedding_dim
    assert opened["workspace"] == "off_line"
    assert opened["kv_storage"] == "PGKVStorage"
    assert opened["graph_storage"] == "Neo4JStorage"
    assert opened["doc_status_storage"] == "MongoDocStatusStorage"
    # The audit never touches vectors, so no real vector store is opened.
    assert opened["vector_storage"] == "NoopVectorDBStorage"
    out = capsys.readouterr().out
    assert "'off_line': graph _Graph, KV _KV, doc status _DocStatus" in out


class _FakeGraph:
    """Minimal bounded-iteration graph matching ``BaseGraphStorage``'s contract."""

    def __init__(
        self,
        labels,
        nodes,
        edges,
        *,
        missing_capability: str | None = None,
    ):
        self._labels = list(labels)
        self._nodes = dict(nodes)
        self._edges = list(edges)
        self._missing_capability = missing_capability
        self.label_cursor_open = False
        self.reads_with_cursor_open = 0
        self.full_scan_calls: list[str] = []
        self.mutations: list[tuple[str, object]] = []

    async def get_all_nodes(self):
        self.full_scan_calls.append("get_all_nodes")
        raise AssertionError("audit_kg_integrity must not call get_all_nodes")

    async def get_all_edges(self):
        self.full_scan_calls.append("get_all_edges")
        raise AssertionError("audit_kg_integrity must not call get_all_edges")

    async def delete_node(self, node_id):
        self.mutations.append(("delete_node", node_id))
        raise AssertionError("audit_kg_integrity must never mutate the graph")

    async def remove_edges(self, edges):
        self.mutations.append(("remove_edges", edges))
        raise AssertionError("audit_kg_integrity must never mutate the graph")

    async def iter_labels(self, batch_size):
        from lightrag.exceptions import StorageCapabilityError

        if self._missing_capability == "iter_labels":
            raise StorageCapabilityError("_FakeGraph lacks iter_labels")
        self.label_cursor_open = True
        try:
            for i in range(0, len(self._labels), batch_size):
                yield self._labels[i : i + batch_size]
        finally:
            self.label_cursor_open = False

    async def get_nodes_batch(self, node_ids):
        if self.label_cursor_open:
            # A pool of one: the open label cursor holds the only connection.
            self.reads_with_cursor_open += 1
            raise TimeoutError("no free connection while the label cursor is open")
        return {n: dict(self._nodes[n]) for n in node_ids if n in self._nodes}

    async def iter_edges(self, batch_size):
        from lightrag.exceptions import StorageCapabilityError

        if self._missing_capability == "iter_edges":
            raise StorageCapabilityError("_FakeGraph lacks iter_edges")
        for i in range(0, len(self._edges), batch_size):
            yield [dict(e) for e in self._edges[i : i + batch_size]]


class _FakeKV:
    def __init__(self, rows):
        self._rows = rows
        self.batch_keys: list[str] = []

    async def get_by_id(self, key):
        return self._rows.get(key)

    async def get_by_ids(self, keys):
        self.batch_keys.extend(keys)
        return [self._rows.get(k) for k in keys]


class _FakeDocStatus:
    def __init__(self, rows):
        self._rows = rows

    async def get_docs_by_statuses(self, _statuses, strict=True):
        return self._rows


class _FakeRAG:
    def __init__(
        self,
        nodes,
        edges,
        chunks,
        doc_ids,
        entity_rows,
        relation_rows,
        *,
        labels=None,
        missing_capability: str | None = None,
    ):
        node_map = {n["entity_id"]: n for n in nodes}
        self.chunk_entity_relation_graph = _FakeGraph(
            list(node_map) if labels is None else labels,
            node_map,
            edges,
            missing_capability=missing_capability,
        )
        self.text_chunks = _FakeKV(chunks)
        self.full_entities = _FakeKV(entity_rows)
        self.full_relations = _FakeKV(relation_rows)
        self.doc_status = _FakeDocStatus({d: {} for d in doc_ids})
        self.entity_chunks = None
        self.relation_chunks = None
        self.anchor_updates: list[tuple[str, list[str], list[tuple[str, str]]]] = []

    async def _union_doc_recovery_anchors(
        self, doc_id, entities, relations, *, allow_create=False
    ):
        self.anchor_updates.append((doc_id, list(entities), list(relations)))


async def test_audit_merges_cross_batch_edges_and_streams_without_full_scan():
    from lightrag.constants import GRAPH_FIELD_SEP
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG(
        # Duplicate label "A" and vanished label "gone" in iter_labels:
        # LabelSpool deduplicates "A" and only present nodes count.
        labels=["A", "B", "A", "gone"],
        nodes=[
            {"entity_id": "A", "source_id": f"chunk-1{GRAPH_FIELD_SEP}chunk-2"},
            {"entity_id": "B", "source_id": "chunk-1"},
        ],
        edges=[
            # Reciprocal rows in separate batches (batch_size=1): source_ids
            # must union across batches so (A, B) is attributed to doc-2, not
            # reported as an orphan.
            {"source": "A", "target": "B", "source_id": "orphan-chunk"},
            # doc-3 owns this relation and no entity. Its relation row names
            # the pair, so only its entity row is checked, and that row is a
            # dict the purge still rejects (no ``entity_names`` list).
            # Because C and D are absent from the node pass, it is also a
            # dangling edge (still attributed so doc-3 is not certified empty).
            {"source": "C", "target": "D", "source_id": "chunk-3"},
            {"source": "B", "target": "A", "source_id": "chunk-2"},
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

    report = await audit_kg_integrity(rag, apply=False, batch_size=1)

    graph = rag.chunk_entity_relation_graph
    assert graph.full_scan_calls == []
    assert graph.reads_with_cursor_open == 0
    # Each chunk id is fetched from text_chunks at most once across node/edge passes.
    assert len(rag.text_chunks.batch_keys) == len(set(rag.text_chunks.batch_keys))
    assert report["entities_total"] == 2
    assert report["relations_total"] == 2
    assert report["orphan_relations"] == []
    assert report["anchorless_docs"] == []
    assert report["dangling_edges"] == [["C", "D"]]
    assert report["self_loops"] == []
    assert report["missing_entity_anchors"] == {
        "doc-1": ["A", "B"],
        "doc-2": ["A"],
        "doc-3": [],
    }
    assert report["missing_relation_anchors"] == {"doc-2": [["A", "B"]]}


async def test_audit_reports_dangling_edges_and_self_loops_as_report_only(capsys):
    from lightrag.tools.kg_integrity_repair import _print_report, audit_kg_integrity

    rag = _FakeRAG(
        nodes=[
            {"entity_id": "A", "source_id": "chunk-1"},
            {"entity_id": "B", "source_id": "chunk-1"},
        ],
        edges=[
            # Reciprocal dangling rows across batches must deduplicate.
            {"source": "ghost", "target": "A", "source_id": "missing-chunk"},
            {"source": "A", "target": "ghost", "source_id": "missing-chunk"},
            # Self-loop with unresolvable provenance (orphan + self-loop).
            {"source": "B", "target": "B", "source_id": "missing-chunk"},
            # Self-loop whose endpoint itself is missing (both dangling and self-loop).
            {"source": "phantom", "target": "phantom", "source_id": "missing-chunk"},
        ],
        chunks={"chunk-1": {"full_doc_id": "doc-1"}},
        doc_ids=["doc-1"],
        entity_rows={},
        relation_rows={},
    )

    report = await audit_kg_integrity(rag, apply=True, batch_size=1)

    assert report["dangling_edges"] == [["A", "ghost"], ["phantom", "phantom"]]
    assert report["self_loops"] == ["B", "phantom"]
    # Report-only: --apply repairs doc-1's missing entity anchor, never the graph.
    assert rag.chunk_entity_relation_graph.mutations == []
    assert rag.anchor_updates == [("doc-1", ["A", "B"], [])]

    _print_report(report, verbose=True)
    out = capsys.readouterr().out
    assert (
        "Structural anomalies (report only, never repaired): 2 dangling edges, 2 self-loops"
        in out
    )
    assert "dangling edge: ['A', 'ghost']" in out
    assert "self-loop: B" in out
    assert "self-loop: phantom" in out


@pytest.mark.parametrize("missing_capability", ["iter_labels", "iter_edges"])
async def test_audit_refuses_backend_without_bounded_iteration(missing_capability):
    from lightrag.exceptions import StorageCapabilityError
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG(
        nodes=[{"entity_id": "A", "source_id": "chunk-1"}],
        edges=[{"source": "A", "target": "B", "source_id": "chunk-1"}],
        chunks={"chunk-1": {"full_doc_id": "doc-1"}},
        doc_ids=["doc-1"],
        entity_rows={},
        relation_rows={},
        missing_capability=missing_capability,
    )

    with pytest.raises(StorageCapabilityError, match="does not fall back"):
        await audit_kg_integrity(rag, apply=False, batch_size=1)
    assert rag.chunk_entity_relation_graph.full_scan_calls == []


async def test_audit_rejects_non_positive_batch_size():
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG(
        nodes=[],
        edges=[],
        chunks={},
        doc_ids=[],
        entity_rows={},
        relation_rows={},
    )

    with pytest.raises(ValueError, match="batch_size"):
        await audit_kg_integrity(rag, batch_size=0)


async def test_audit_merges_duplicate_age_node_rows_via_iter_nodes():
    from lightrag.kg.postgres_impl import PGGraphStorage
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    storage = PGGraphStorage.__new__(PGGraphStorage)
    storage.workspace = "test_ws"
    storage.namespace = "test_graph"
    storage.graph_name = "test_graph"

    async def _query(sql, params=None):
        if "FROM test_graph.base" in sql and "OFFSET 0" in sql:
            return [{"properties": '{"entity_id": "Dana", "source_id": "chunk-a"}'}]
        if "FROM test_graph.base" in sql and "OFFSET 1" in sql:
            return [{"properties": '{"entity_id": "Dana", "source_id": "chunk-b"}'}]
        return []

    storage._query = _query

    rag = _FakeRAG(
        nodes=[],
        edges=[],
        chunks={
            "chunk-a": {"full_doc_id": "doc-a"},
            "chunk-b": {"full_doc_id": "doc-b"},
        },
        doc_ids=["doc-a", "doc-b"],
        entity_rows={},
        relation_rows={},
    )
    rag.chunk_entity_relation_graph = storage

    report = await audit_kg_integrity(rag, apply=True, batch_size=1)

    assert report["entities_total"] == 1
    assert report["anchorless_docs"] == []
    assert report["orphan_entities"] == []
    assert report["missing_entity_anchors"] == {
        "doc-a": ["Dana"],
        "doc-b": ["Dana"],
    }
    assert rag.anchor_updates == [
        ("doc-a", ["Dana"], []),
        ("doc-b", ["Dana"], []),
    ]
