"""Candidate-driven purge/rebuild primitive (issue #3400, Phase 1).

``_purge_kg_contributions`` is the shared lower-level primitive behind
whole-document purge (``_purge_doc_chunks_and_kg``) and — in later phases —
custom-chunk patch rollback. These tests drive it with in-memory fakes:

- candidates may be explicit (journal/prewrite driven) or discovered from the
  per-doc ``full_entities`` / ``full_relations`` rows;
- a candidate absent from the graph is an idempotent no-op, never an error
  (candidates are a recovery SUPERSET);
- ``patch_only=True`` must keep the base document's recovery rows;
- rollback rebuild structurally repairs provenance and reports missing cache.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
import lightrag.operate as operate_module

from lightrag import LightRAG
from lightrag.constants import GRAPH_FIELD_SEP, KG_PURGE_METADATA_KEY
from lightrag.exceptions import StorageRecordNotFoundError
from lightrag.utils import compute_mdhash_id, make_relation_chunk_key


@pytest.fixture(autouse=True)
def _storage_keyed_lock_noop(monkeypatch):
    @asynccontextmanager
    async def _noop_lock(*args, **kwargs):
        yield

    monkeypatch.setattr(operate_module, "get_storage_keyed_lock", _noop_lock)


class _KV:
    def __init__(self, data: dict | None = None):
        self.data = dict(data or {})
        self.deleted: list[str] = []

    async def get_by_id(self, key):
        return self.data.get(key)

    async def get_by_ids(self, keys):
        return [self.data.get(k) for k in keys]

    async def upsert(self, data):
        self.data.update(data)

    async def delete(self, ids):
        self.deleted.extend(ids)
        for k in ids:
            self.data.pop(k, None)

    async def index_done_callback(self):
        pass


class _DocStatus(_KV):
    """Minimal ``doc_status`` double: enough for the purge journal writes.

    Whole-document purge is journaled (issue #3400 fail-closed purge), so the
    primitive now reads and writes ``doc_status.metadata`` around its phases.
    """

    async def update_doc_status_fields(self, doc_id, fields, *, missing_ok=False):
        existing = self.data.get(doc_id)
        if existing is None:
            if missing_ok:
                return
            raise StorageRecordNotFoundError(doc_id)
        self.data[doc_id] = {**existing, **fields}

    def journal(self, doc_id: str = "d1") -> dict | None:
        return (
            (self.data.get(doc_id) or {}).get("metadata", {}).get(KG_PURGE_METADATA_KEY)
        )


class _Vdb:
    def __init__(self):
        self.deleted: list[str] = []
        self.data: dict = {}

    async def delete(self, ids):
        self.deleted.extend(ids)
        for key in ids:
            self.data.pop(key, None)

    async def upsert(self, data):
        self.data.update(data)

    async def index_done_callback(self):
        pass


class _Graph:
    def __init__(self, nodes: dict | None = None, edges: dict | None = None):
        self.nodes = dict(nodes or {})
        self.edges = dict(edges or {})
        self.removed_nodes: list[str] = []
        self.removed_edges: list[tuple[str, str]] = []

    async def get_nodes_batch(self, names):
        return {n: dict(self.nodes[n]) if n in self.nodes else None for n in names}

    async def get_edges_batch(self, pairs):
        out = {}
        for p in pairs:
            s, t = p["src"], p["tgt"]
            edge = self.edges.get((s, t)) or self.edges.get((t, s))
            out[(s, t)] = dict(edge) if edge else None
        return out

    async def get_nodes_edges_batch(self, names):
        return {n: [] for n in names}

    async def get_node(self, name):
        return self.nodes.get(name)

    async def get_edge(self, src, tgt):
        return self.edges.get((src, tgt)) or self.edges.get((tgt, src))

    async def get_node_edges(self, name):
        return [pair for pair in self.edges if name in pair]

    async def has_node(self, name):
        return name in self.nodes

    async def upsert_node(self, name, node_data):
        self.nodes[name] = dict(node_data)

    async def upsert_edge(self, src, tgt, edge_data):
        self.edges[(src, tgt)] = dict(edge_data)

    async def remove_nodes(self, names):
        self.removed_nodes.extend(names)
        for n in names:
            self.nodes.pop(n, None)

    async def remove_edges(self, pairs):
        self.removed_edges.extend(pairs)
        for s, t in pairs:
            self.edges.pop((s, t), None)
            self.edges.pop((t, s), None)


def _node(name: str, sources: list[str]) -> dict:
    return {
        "entity_id": name,
        "description": name,
        "source_id": GRAPH_FIELD_SEP.join(sources),
        "entity_type": "X",
        "file_path": "f",
    }


def _edge(sources: list[str]) -> dict:
    return {
        "description": "rel",
        "keywords": "k",
        "weight": 1.0,
        "source_id": GRAPH_FIELD_SEP.join(sources),
        "file_path": "f",
    }


def _make_rag(
    *,
    graph: _Graph,
    full_entities: _KV | None = None,
    full_relations: _KV | None = None,
    entity_chunks: _KV | None = None,
    relation_chunks: _KV | None = None,
    chunk_kg_refs: _KV | None = None,
    text_chunks: _KV | None = None,
    llm_cache: _KV | None = None,
    doc_status: _DocStatus | None = None,
) -> LightRAG:
    rag = LightRAG.__new__(LightRAG)
    rag.chunk_entity_relation_graph = graph
    # Default: a plain doc_status row with no purge journal and no recorded
    # kg_write_state — i.e. the recovery proof must come from the anchor rows.
    rag.doc_status = (
        doc_status if doc_status is not None else _DocStatus({"d1": {"metadata": {}}})
    )
    rag.full_entities = full_entities if full_entities is not None else _KV()
    rag.full_relations = full_relations if full_relations is not None else _KV()
    rag.entity_chunks = entity_chunks if entity_chunks is not None else _KV()
    rag.relation_chunks = relation_chunks if relation_chunks is not None else _KV()
    rag.chunk_kg_refs = chunk_kg_refs if chunk_kg_refs is not None else _KV()
    rag.chunks_vdb = _Vdb()
    rag.entities_vdb = _Vdb()
    rag.relationships_vdb = _Vdb()
    rag.text_chunks = text_chunks if text_chunks is not None else _KV()
    rag.llm_response_cache = llm_cache if llm_cache is not None else _KV()

    async def _noop_insert_done(*args, **kwargs):
        return None

    rag._insert_done = _noop_insert_done
    rag._build_global_config = lambda: {
        "llm_model_max_async": 1,
        "max_source_ids_per_entity": 100,
        "max_source_ids_per_relation": 100,
        "source_ids_limit_method": "KEEP",
        "max_file_paths": 100,
        "file_path_more_placeholder": "more",
    }
    return rag


def _status():
    return {"latest_message": "", "history_messages": []}, asyncio.Lock()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_whole_doc_purge_from_recovery_rows():
    """Wrapper path (regression): candidates come from the per-doc rows;
    fully-owned entity/relation are removed from graph, vector, and tracking,
    and the recovery rows are deleted at the end. A source-less candidate
    (hand-made under a key the stale anchors still name) is kept and named in
    the history, unless its endpoint is deleted (the edge goes with it)."""
    graph = _Graph(
        nodes={
            "ALICE": _node("ALICE", ["c1"]),
            "ACME": _node("ACME", ["c1"]),
            # Hand-made under keys the stale anchors still name: no source.
            "CURATED": _node("CURATED", []),
            "BOB": _node("BOB", ["c2"]),
        },
        edges={
            ("ACME", "ALICE"): _edge(["c1"]),
            ("BOB", "CURATED"): _edge([]),
            ("ALICE", "CURATED"): _edge([]),
        },
    )
    rag = _make_rag(
        graph=graph,
        full_entities=_KV(
            {"d1": {"entity_names": ["ALICE", "ACME", "CURATED"], "count": 3}}
        ),
        full_relations=_KV(
            {
                "d1": {
                    "relation_pairs": [
                        ["ACME", "ALICE"],
                        ["BOB", "CURATED"],
                        ["ALICE", "CURATED"],
                    ],
                    "count": 3,
                }
            }
        ),
        entity_chunks=_KV(
            {
                "ALICE": {"chunk_ids": ["c1"]},
                "ACME": {"chunk_ids": ["c1"]},
            }
        ),
        relation_chunks=_KV(
            {make_relation_chunk_key("ACME", "ALICE"): {"chunk_ids": ["c1"]}}
        ),
    )
    status, lock = _status()

    await rag._purge_doc_chunks_and_kg(
        "d1", ["c1"], pipeline_status=status, pipeline_status_lock=lock
    )

    assert set(graph.removed_nodes) == {"ALICE", "ACME"}
    assert graph.removed_edges == [("ACME", "ALICE")]
    assert (
        "[purge] d1: kept 2 candidate(s) with no source: CURATED, BOB~CURATED"
        in status["history_messages"]
    )
    assert rag.chunks_vdb.deleted == ["c1"]
    assert rag.text_chunks.deleted == ["c1"]
    assert set(rag.entities_vdb.deleted) == {
        compute_mdhash_id("ALICE", prefix="ent-"),
        compute_mdhash_id("ACME", prefix="ent-"),
    }
    # Recovery rows removed last (whole-doc mode).
    assert rag.full_entities.deleted == ["d1"]
    assert rag.full_relations.deleted == ["d1"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_explicit_candidates_bypass_recovery_rows():
    """Explicit candidates (journal/prewrite callers) must be used verbatim —
    the per-doc rows are not consulted for discovery."""
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1"])})

    class _ExplodingKV(_KV):
        async def get_by_id(self, key):  # discovery read would blow up
            raise AssertionError("full-index row must not be read")

    rag = _make_rag(
        graph=graph,
        full_entities=_ExplodingKV(),
        full_relations=_ExplodingKV(),
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1"]}}),
    )
    status, lock = _status()

    await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=["ALICE"],
        candidate_relations=[],
        patch_only=True,
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert graph.removed_nodes == ["ALICE"]
    # patch_only: base-document recovery rows untouched.
    assert rag.full_entities.deleted == []
    assert rag.full_relations.deleted == []


@pytest.mark.offline
@pytest.mark.asyncio
async def test_absent_candidates_are_idempotent_noops():
    """A candidate that never reached the graph (prewritten superset, or a
    previous partial purge already removed it) must be skipped silently.

    Only its tracking row, which a merge writes first, can have landed. The
    purged chunk leaves it: kept, the next merge of that name would take the
    deleted chunk for a live source, and no later deletion could remove it."""
    graph = _Graph()  # empty graph — nothing exists
    rag = _make_rag(graph=graph)
    edge_key = make_relation_chunk_key("GHOST", "PHANTOM")
    # GHOST is shared with another document whose merge failed the same way.
    await rag.entity_chunks.upsert({"GHOST": {"chunk_ids": ["c1", "c2"], "count": 2}})
    await rag.relation_chunks.upsert(
        {edge_key: {"chunk_ids": ["manual_creation", "c1"], "count": 2}}
    )
    status, lock = _status()

    await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=["GHOST"],
        candidate_relations=[("GHOST", "PHANTOM")],
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert graph.removed_nodes == []
    assert graph.removed_edges == []
    assert rag.entity_chunks.data["GHOST"]["chunk_ids"] == ["c2"]
    assert rag.entity_chunks.data["GHOST"]["count"] == 1
    assert rag.relation_chunks.data == {}
    # Chunks are still deleted (they are the doc's own data)...
    assert rag.chunks_vdb.deleted == ["c1"]
    # ...and whole-doc mode still clears the recovery rows.
    assert rag.full_entities.deleted == ["d1"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_empty_chunk_ids_returns_without_touching_storage():
    """Explicit-candidate (patch rollback) mode keeps the historical early-out.

    Whole-document mode no longer short-circuits on an empty chunk set — it
    must still resolve a recovery proof, because "no chunks" plus non-empty
    anchors is itself an unpurgeable state (see the fail-closed suite).
    """
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1"])})
    rag = _make_rag(graph=graph)
    status, lock = _status()

    await rag._purge_kg_contributions(
        "d1",
        [],
        candidate_entities=[],
        candidate_relations=[],
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert graph.removed_nodes == []
    assert rag.chunks_vdb.deleted == []
    assert rag.full_entities.deleted == []


@pytest.mark.offline
@pytest.mark.asyncio
async def test_purge_deletes_chunks_only_after_graph_repair(monkeypatch):
    """Safe destructive ordering (Phase 2): graph/vector/tracking cleanup is
    flushed BEFORE the source chunks are deleted, and the recovery rows go
    last — so a crash at any point leaves either the chunks or the anchors
    (or both) for a retry. The chunks' forward-index rows go with the chunks."""
    graph = _Graph(
        nodes={"ALICE": _node("ALICE", ["c1"])},
    )
    rag = _make_rag(
        graph=graph,
        full_entities=_KV({"d1": {"entity_names": ["ALICE"], "count": 1}}),
        full_relations=_KV({"d1": {"relation_pairs": [], "count": 0}}),
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1"]}}),
        chunk_kg_refs=_KV(
            {"c1": {"entity_names": ["ALICE"], "relation_pairs": []}, "c9": {}}
        ),
    )
    order: list[str] = []

    orig_remove_nodes = graph.remove_nodes

    async def spy_remove_nodes(names):
        order.append("graph.remove_nodes")
        await orig_remove_nodes(names)

    graph.remove_nodes = spy_remove_nodes

    async def spy_insert_done(*a, **k):
        order.append("flush")

    rag._insert_done = spy_insert_done

    orig_chunk_delete = rag.chunks_vdb.delete

    async def spy_chunk_delete(ids):
        order.append("chunks.delete")
        await orig_chunk_delete(ids)

    monkeypatch.setattr(rag.chunks_vdb, "delete", spy_chunk_delete)

    orig_fe_delete = rag.full_entities.delete

    async def spy_fe_delete(ids):
        order.append("anchors.delete")
        await orig_fe_delete(ids)

    monkeypatch.setattr(rag.full_entities, "delete", spy_fe_delete)

    orig_refs_delete = rag.chunk_kg_refs.delete

    async def spy_refs_delete(ids):
        order.append("refs.delete")
        await orig_refs_delete(ids)

    monkeypatch.setattr(rag.chunk_kg_refs, "delete", spy_refs_delete)

    async def spy_refs_flush():
        order.append("refs.flush")

    monkeypatch.setattr(rag.chunk_kg_refs, "index_done_callback", spy_refs_flush)

    status, lock = _status()
    await rag._purge_doc_chunks_and_kg(
        "d1", ["c1"], pipeline_status=status, pipeline_status_lock=lock
    )

    assert order.index("graph.remove_nodes") < order.index("flush")
    assert order.index("flush") < order.index("chunks.delete")
    assert order.index("chunks.delete") < order.index("anchors.delete")
    assert order.index("flush") < order.index("refs.delete")
    assert order.index("refs.delete") < order.index("refs.flush")
    assert order.index("refs.flush") < order.index("anchors.delete")
    assert list(rag.chunk_kg_refs.data) == ["c9"], "only the purged chunk's row"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_graph_delete_failure_keeps_chunks_and_anchors():
    """A failure while repairing graph contributions must leave both the
    chunks and the recovery rows untouched — fully retryable."""
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1"])})

    async def boom(names):
        raise RuntimeError("graph delete boom")

    graph.remove_nodes = boom
    rag = _make_rag(
        graph=graph,
        full_entities=_KV({"d1": {"entity_names": ["ALICE"], "count": 1}}),
        # Both anchor rows, as real ingestion always writes them (empty rows
        # included) — a whole-document purge needs both present as its proof.
        full_relations=_KV({"d1": {"relation_pairs": [], "count": 0}}),
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1"]}}),
    )
    status, lock = _status()

    with pytest.raises(Exception, match="Failed to delete entities"):
        await rag._purge_doc_chunks_and_kg(
            "d1", ["c1"], pipeline_status=status, pipeline_status_lock=lock
        )

    assert rag.chunks_vdb.deleted == []
    assert rag.text_chunks.deleted == []
    assert rag.full_entities.deleted == []
    assert "d1" in rag.full_entities.data


@pytest.mark.offline
@pytest.mark.asyncio
async def test_chunk_delete_failure_keeps_recovery_rows(monkeypatch):
    """A failure while deleting chunks must keep the recovery rows so the
    purge can be repeated."""
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1"])})
    rag = _make_rag(
        graph=graph,
        full_entities=_KV({"d1": {"entity_names": ["ALICE"], "count": 1}}),
        full_relations=_KV({"d1": {"relation_pairs": [], "count": 0}}),
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1"]}}),
    )

    async def boom(ids):
        raise RuntimeError("chunk delete boom")

    monkeypatch.setattr(rag.chunks_vdb, "delete", boom)
    status, lock = _status()

    with pytest.raises(Exception, match="Failed to delete document chunks"):
        await rag._purge_doc_chunks_and_kg(
            "d1", ["c1"], pipeline_status=status, pipeline_status_lock=lock
        )

    assert rag.full_entities.deleted == []
    assert "d1" in rag.full_entities.data


@pytest.mark.offline
@pytest.mark.asyncio
async def test_rollback_rebuild_repairs_provenance_when_cache_is_missing():
    """Missing cache degrades semantics but must not retain deleted sources."""
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1", "c2"])})
    rag = _make_rag(
        graph=graph,
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1", "c2"]}}),
        # c2 survives but has no cached extraction to rebuild from.
        text_chunks=_KV({"c2": {"content": "x", "llm_cache_list": []}}),
    )
    status, lock = _status()

    report = await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=["ALICE"],
        candidate_relations=[],
        rebuild_policy="rollback",
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert report.missing_cache_chunk_ids == {"c2"}
    assert report.degraded_entities == {"ALICE": ["c2"]}
    assert graph.nodes["ALICE"]["source_id"] == "c2"
    entity_vdb_id = compute_mdhash_id("ALICE", prefix="ent-")
    assert rag.entities_vdb.data[entity_vdb_id]["source_id"] == "c2"
    assert rag.entity_chunks.data["ALICE"]["chunk_ids"] == ["c2"]
    assert rag.chunks_vdb.deleted == ["c1"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_rollback_rebuild_storage_failure_keeps_source_chunks(monkeypatch):
    """Operational write failures remain retryable and converge on retry."""
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1", "c2"])})
    rag = _make_rag(
        graph=graph,
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1", "c2"]}}),
        text_chunks=_KV({"c2": {"content": "x", "llm_cache_list": []}}),
    )

    original_upsert = rag.entities_vdb.upsert

    async def upsert_boom(data):
        raise RuntimeError("entity vdb boom")

    monkeypatch.setattr(rag.entities_vdb, "upsert", upsert_boom)
    status, lock = _status()

    with pytest.raises(Exception, match="Failed to rebuild knowledge graph"):
        await rag._purge_kg_contributions(
            "d1",
            ["c1"],
            candidate_entities=["ALICE"],
            candidate_relations=[],
            rebuild_policy="rollback",
            pipeline_status=status,
            pipeline_status_lock=lock,
        )

    assert rag.chunks_vdb.deleted == []
    assert rag.text_chunks.deleted == []

    # The first attempt already repaired graph/tracking before the VDB write
    # failed. Rollback policy must nevertheless rebuild journal candidates on
    # retry, otherwise the stale VDB record would be skipped permanently.
    monkeypatch.setattr(rag.entities_vdb, "upsert", original_upsert)
    report = await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=["ALICE"],
        candidate_relations=[],
        rebuild_policy="rollback",
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert report.degraded_entities == {"ALICE": ["c2"]}
    entity_vdb_id = compute_mdhash_id("ALICE", prefix="ent-")
    assert rag.entities_vdb.data[entity_vdb_id]["source_id"] == "c2"
    assert rag.chunks_vdb.deleted == ["c1"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_rollback_tracking_write_failure_keeps_source_chunks(monkeypatch):
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1", "c2"])})
    rag = _make_rag(
        graph=graph,
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1", "c2"]}}),
        text_chunks=_KV({"c2": {"content": "x", "llm_cache_list": []}}),
    )
    original_upsert = rag.entity_chunks.upsert

    async def tracking_boom(data):
        raise RuntimeError("tracking boom")

    monkeypatch.setattr(rag.entity_chunks, "upsert", tracking_boom)
    status, lock = _status()
    with pytest.raises(Exception, match="Failed to process graph dependencies"):
        await rag._purge_kg_contributions(
            "d1",
            ["c1"],
            candidate_entities=["ALICE"],
            candidate_relations=[],
            rebuild_policy="rollback",
            pipeline_status=status,
            pipeline_status_lock=lock,
        )

    assert rag.chunks_vdb.deleted == []
    assert rag.text_chunks.deleted == []

    monkeypatch.setattr(rag.entity_chunks, "upsert", original_upsert)
    await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=["ALICE"],
        candidate_relations=[],
        rebuild_policy="rollback",
        pipeline_status=status,
        pipeline_status_lock=lock,
    )
    assert rag.entity_chunks.data["ALICE"]["chunk_ids"] == ["c2"]
    assert rag.chunks_vdb.deleted == ["c1"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_rollback_repairs_relation_when_cache_omits_target_object():
    """PR #3416 review regression: a valid cache entry can omit the edge.

    Rollback must preserve its semantic fields while removing the staged
    source from graph, vector, and tracking provenance.
    """
    graph = _Graph(
        nodes={
            "ALICE": _node("ALICE", ["c1", "c2"]),
            "BOB": _node("BOB", ["c1", "c2"]),
        },
        edges={("ALICE", "BOB"): _edge(["c1", "c2"])},
    )
    rag = _make_rag(
        graph=graph,
        relation_chunks=_KV(
            {make_relation_chunk_key("ALICE", "BOB"): {"chunk_ids": ["c1", "c2"]}}
        ),
        text_chunks=_KV(
            {
                "c2": {
                    "content": "alice only",
                    "file_path": "base.txt",
                    "llm_cache_list": ["cache-c2"],
                }
            }
        ),
        llm_cache=_KV(
            {
                "cache-c2": {
                    "cache_type": "extract",
                    "chunk_id": "c2",
                    "return": '{"entities": [{"name": "ALICE", "type": "PERSON", "description": "Alice"}], "relationships": []}',
                    "create_time": 1,
                }
            }
        ),
    )
    status, lock = _status()

    report = await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=[],
        candidate_relations=[("ALICE", "BOB")],
        patch_only=True,
        rebuild_policy="rollback",
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert report.missing_cache_chunk_ids == set()
    assert report.degraded_relationships == {("ALICE", "BOB"): ["c2"]}
    assert graph.edges[("ALICE", "BOB")]["source_id"] == "c2"
    rel_vdb_id = compute_mdhash_id("ALICEBOB", prefix="rel-")
    assert rag.relationships_vdb.data[rel_vdb_id]["source_id"] == "c2"
    tracking_key = make_relation_chunk_key("ALICE", "BOB")
    assert rag.relation_chunks.data[tracking_key]["chunk_ids"] == ["c2"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_rollback_relation_vdb_delete_failure_retries_to_convergence(
    monkeypatch,
):
    """Even the VDB cleanup preceding an upsert is strict in rollback mode."""
    graph = _Graph(
        nodes={
            "ALICE": _node("ALICE", ["c1", "c2"]),
            "BOB": _node("BOB", ["c1", "c2"]),
        },
        edges={("ALICE", "BOB"): _edge(["c1", "c2"])},
    )
    rag = _make_rag(
        graph=graph,
        relation_chunks=_KV(
            {make_relation_chunk_key("ALICE", "BOB"): {"chunk_ids": ["c1", "c2"]}}
        ),
        text_chunks=_KV({"c2": {"content": "base", "llm_cache_list": []}}),
    )
    original_delete = rag.relationships_vdb.delete

    async def delete_boom(ids):
        raise RuntimeError("relation vdb delete boom")

    monkeypatch.setattr(rag.relationships_vdb, "delete", delete_boom)
    status, lock = _status()
    with pytest.raises(Exception, match="Failed to rebuild knowledge graph"):
        await rag._purge_kg_contributions(
            "d1",
            ["c1"],
            candidate_entities=[],
            candidate_relations=[("ALICE", "BOB")],
            patch_only=True,
            rebuild_policy="rollback",
            pipeline_status=status,
            pipeline_status_lock=lock,
        )

    assert rag.chunks_vdb.deleted == []
    monkeypatch.setattr(rag.relationships_vdb, "delete", original_delete)
    report = await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=[],
        candidate_relations=[("ALICE", "BOB")],
        patch_only=True,
        rebuild_policy="rollback",
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert report.degraded_relationships == {("ALICE", "BOB"): ["c2"]}
    rel_vdb_id = compute_mdhash_id("ALICEBOB", prefix="rel-")
    assert rag.relationships_vdb.data[rel_vdb_id]["source_id"] == "c2"
    assert rag.chunks_vdb.deleted == ["c1"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_best_effort_rebuild_reextracts_surviving_chunk(monkeypatch):
    """Same partial-cache scenario with the default policy: the surviving
    chunk without an initial extraction is re-extracted (RFC #4491), and its
    records drive the rebuild."""
    calls = []

    async def fake_extract(chunks, global_config, **kwargs):
        calls.append(sorted(chunks))
        return [
            (
                {
                    "ALICE": [
                        {
                            "entity_name": "ALICE",
                            "entity_type": "person",
                            "description": "Alice re-extracted",
                            "source_id": chunk_id,
                            "file_path": "base.txt",
                        }
                    ]
                },
                {},
            )
            for chunk_id in chunks
        ]

    monkeypatch.setattr(operate_module, "extract_entities", fake_extract)
    graph = _Graph(nodes={"ALICE": _node("ALICE", ["c1", "c2"])})
    rag = _make_rag(
        graph=graph,
        entity_chunks=_KV({"ALICE": {"chunk_ids": ["c1", "c2"]}}),
        # c2 belongs to a surviving document with a status record, which is
        # what marks it as a pipeline chunk rather than custom KG content.
        text_chunks=_KV(
            {"c2": {"content": "x", "full_doc_id": "d2", "llm_cache_list": []}}
        ),
        doc_status=_DocStatus({"d1": {"metadata": {}}, "d2": {"metadata": {}}}),
    )
    status, lock = _status()

    report = await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=["ALICE"],
        candidate_relations=[],
        pipeline_status=status,
        pipeline_status_lock=lock,
    )
    # Tracking narrowed to the surviving source.
    assert rag.entity_chunks.data["ALICE"]["chunk_ids"] == ["c2"]
    assert calls == [["c2"]]
    assert report.reextracted_chunk_ids == {"c2"}
    assert report.missing_cache_chunk_ids == set()
    assert graph.nodes["ALICE"]["description"] == "Alice re-extracted"
    assert graph.nodes["ALICE"]["source_id"] == "c2"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_purge_keeps_legacy_placeholders_out_of_relation_tracking():
    """#3676 follow-up: a legacy relation carries the no-evidence placeholder
    ``manual_creation`` in both its tracking row and its edge ``source_id``.
    Purging one of its real chunks must not write that placeholder back into
    ``relation_chunks`` -- the authoritative chunk list, where a later purge or
    audit would read it as a real surviving chunk.

    Both write points are exercised here: the stage-2 tracking update computed
    from ``remaining_sources`` (nothing subtracts a placeholder -- it is not one
    of the deleted chunk IDs) and the stage-6 rebuild that rewrites the same row
    and the edge.
    """
    graph = _Graph(
        nodes={
            "ALICE": _node("ALICE", ["c1", "c2"]),
            "BOB": _node("BOB", ["c1", "c2"]),
        },
        edges={("ALICE", "BOB"): _edge(["manual_creation", "c1", "c2"])},
    )
    tracking_key = make_relation_chunk_key("ALICE", "BOB")
    rag = _make_rag(
        graph=graph,
        relation_chunks=_KV(
            {tracking_key: {"chunk_ids": ["manual_creation", "c1", "c2"]}}
        ),
        text_chunks=_KV(
            {
                "c2": {
                    "content": "alice knows bob",
                    "file_path": "base.txt",
                    "llm_cache_list": ["cache-c2"],
                }
            }
        ),
        llm_cache=_KV(
            {
                "cache-c2": {
                    "cache_type": "extract",
                    "chunk_id": "c2",
                    "return": '{"entities": [], "relationships": [{"source": "ALICE", "target": "BOB", "description": "Alice knows Bob", "keywords": "knows", "strength": 1}]}',
                    "create_time": 1,
                }
            }
        ),
    )
    status, lock = _status()

    await rag._purge_kg_contributions(
        "d1",
        ["c1"],
        candidate_entities=[],
        candidate_relations=[("ALICE", "BOB")],
        patch_only=True,
        rebuild_policy="rollback",
        pipeline_status=status,
        pipeline_status_lock=lock,
    )

    assert rag.relation_chunks.data[tracking_key]["chunk_ids"] == ["c2"]
    assert rag.relation_chunks.data[tracking_key]["count"] == 1
    assert graph.edges[("ALICE", "BOB")]["source_id"] == "c2"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_purge_tracking_update_is_placeholder_free_before_the_rebuild(
    monkeypatch,
):
    """Isolates the stage-2 tracking write from the stage-6 rebuild that would
    otherwise overwrite it. The rebuild spans LLM summaries, so a placeholder
    written into the authoritative row at stage 2 would be readable for that whole
    window, and a crash inside it would leave the row poisoned until the purge is
    retried."""
    graph = _Graph(
        nodes={
            "ALICE": _node("ALICE", ["c1", "c2"]),
            "BOB": _node("BOB", ["c1", "c2"]),
        },
        edges={("ALICE", "BOB"): _edge(["manual_creation", "c1", "c2"])},
    )
    tracking_key = make_relation_chunk_key("ALICE", "BOB")
    rag = _make_rag(
        graph=graph,
        relation_chunks=_KV(
            {tracking_key: {"chunk_ids": ["manual_creation", "c1", "c2"]}}
        ),
        text_chunks=_KV({"c2": {"content": "x", "llm_cache_list": []}}),
    )

    async def rebuild_boom(*args, **kwargs):
        raise RuntimeError("rebuild boom")

    monkeypatch.setattr(operate_module, "rebuild_knowledge_from_chunks", rebuild_boom)
    monkeypatch.setattr("lightrag.lightrag.rebuild_knowledge_from_chunks", rebuild_boom)
    status, lock = _status()

    with pytest.raises(Exception, match="Failed to rebuild knowledge graph"):
        await rag._purge_kg_contributions(
            "d1",
            ["c1"],
            candidate_entities=[],
            candidate_relations=[("ALICE", "BOB")],
            patch_only=True,
            rebuild_policy="rollback",
            pipeline_status=status,
            pipeline_status_lock=lock,
        )

    # Chunks are still present (the failure is retryable), and the authoritative
    # row already holds only real surviving chunks.
    assert rag.text_chunks.deleted == []
    assert rag.relation_chunks.data[tracking_key]["chunk_ids"] == ["c2"]
