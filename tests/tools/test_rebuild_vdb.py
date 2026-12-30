"""Tests for the offline VDB rebuild tool and the fail-loud merge semantics.

Covers:
- rebuild: payload fidelity against the authoritative write points,
  bidirectional edge dedup, quote-bearing id preservation, dirty-data
  skipping, drop-before-upsert ordering, batching with periodic flushes,
  and error collection on persistently failing batches.
- check: consistent stores, missing-record detection, quote-bearing ids
  matching the VDB and being reported verbatim, legacy reverse relation ids
  not being misreported, and batching.
- merge: _merge_entities_impl raising VectorStorageConsistencyError on
  persistent VDB failure without deleting source entities.
"""

import builtins
import os
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import lightrag.tools.rebuild_vdb as rebuild_vdb
from lightrag.exceptions import StorageCapabilityError, VectorSpaceMismatchError
from lightrag.kg.noop_vector_db_impl import NoopVectorDBStorage
from lightrag.namespace import CONFIG_CONTAINER_TAG, NameSpace
from lightrag.tools.rebuild_vdb import (
    check_vdb_consistency,
    rebuild_chunks_vdb,
    rebuild_entities_vdb,
    rebuild_relationships_vdb,
)
from lightrag.utils import (
    VectorStorageConsistencyError,
    compute_mdhash_id,
    make_relation_vdb_ids,
)

pytestmark = pytest.mark.offline


# An entity_id whose surrounding double quotes are part of the id itself, and
# which the ordinary extraction path can actually produce: normalize_entity_name
# strips an outer quote pair only when the inner content carries no double quote
# of its own, so '"Alice"' normalizes down to 'Alice' and never reaches the
# graph quoted, while this form survives intact. Pre-normalization data and
# ainsert_custom_kg can carry either shape.
#
# The deleted _strip_agtype_quotes corrupted every id of this shape (see
# lightrag/tools/rebuild_vdb.py history): the AGE ``agtype::text`` cast emits
# the scalar's raw content ('Bob', not '"Bob"'), so the helper never had a cast
# artifact to remove and only ever ate real characters. Each test below pins one
# of its former call sites; they fail behaviourally if the strip returns.
QUOTE_BEARING_ID = '"Al"ice"'


# ---------------------------------------------------------------------------
# Mocks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_library_rebuild_rejects_noop_vector_storage_before_source_reads():
    noop_vdb = NoopVectorDBStorage(
        namespace="test_vectors",
        workspace="",
        global_config={},
        embedding_func=None,
    )
    # Any source read would raise AttributeError, not the asserted refusal.
    graph = SimpleNamespace()
    text_chunks = SimpleNamespace()
    error_match = "NoopVectorDBStorage.*persistent vector storage"

    with pytest.raises(RuntimeError, match=error_match):
        await rebuild_entities_vdb(graph, noop_vdb, {})
    with pytest.raises(RuntimeError, match=error_match):
        await rebuild_relationships_vdb(graph, noop_vdb, {})
    with pytest.raises(RuntimeError, match=error_match):
        await rebuild_chunks_vdb(text_chunks, noop_vdb)


class MockVDB:
    """Vector storage mock: records upserts, aligned-None get_by_ids."""

    def __init__(self):
        self.global_config = {}  # no tokenizer -> _truncate_vdb_content is a no-op
        self.records = {}
        self.call_order = []

        async def _drop():
            self.call_order.append("drop")
            self.records.clear()
            return {"status": "success", "message": "data dropped"}

        async def _upsert(payload):
            self.call_order.append("upsert")
            self.records.update(payload)

        async def _get_by_ids(ids):
            return [
                ({"id": i, **self.records[i]} if i in self.records else None)
                for i in ids
            ]

        async def _get_exact_count():
            return len(self.records)

        self.drop = AsyncMock(side_effect=_drop)
        self.upsert = AsyncMock(side_effect=_upsert)
        self.get_by_ids = AsyncMock(side_effect=_get_by_ids)
        self.get_by_ids_strict = AsyncMock(side_effect=_get_by_ids)
        self.get_exact_count = AsyncMock(side_effect=_get_exact_count)
        self.delete = AsyncMock()
        self.index_done_callback = AsyncMock()


def make_graph(nodes=None, edges=None):
    nodes = nodes or []
    edges = edges or []
    graph = MagicMock()
    graph.get_all_nodes = AsyncMock(return_value=nodes)
    graph.get_all_edges = AsyncMock(return_value=edges)
    graph.get_nodes_batch = AsyncMock(
        side_effect=lambda labels: {
            str(item.get("entity_id") or item.get("id")): item
            for item in nodes
            if item.get("entity_id") is not None or item.get("id") is not None
        }
    )

    async def iter_labels(batch_size):
        labels = [item.get("entity_id") or item.get("id") for item in nodes]
        for start in range(0, len(labels), batch_size):
            yield labels[start : start + batch_size]

    async def iter_edges(batch_size):
        for start in range(0, len(edges), batch_size):
            yield edges[start : start + batch_size]

    graph.iter_labels = iter_labels
    graph.iter_edges = iter_edges
    return graph


class RowKV:
    """KV stand-in exposing only ``iter_rows`` -- the one surface the tool reads."""

    def __init__(self, data):
        self._data = data
        self.page_sizes = []

    async def iter_rows(self, *, page_size=200):
        self.page_sizes.append(page_size)
        for key, value in self._data.items():
            yield {"_id": key, **value}


def node(name, **overrides):
    data = {
        "entity_id": name,
        "description": f"description of {name}",
        "entity_type": "person",
        "source_id": "chunk-abc",
        "file_path": "doc.txt",
    }
    data.update(overrides)
    return data


def edge(src, tgt, **overrides):
    data = {
        "source": src,
        "target": tgt,
        "description": f"{src} knows {tgt}",
        "keywords": "knows",
        "source_id": "chunk-abc",
        "weight": 2.0,
        "file_path": "doc.txt",
    }
    data.update(overrides)
    return data


# ---------------------------------------------------------------------------
# Rebuild: entities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rebuild_entities_payload_matches_authoritative_format():
    graph = make_graph(nodes=[node("Alice")])
    vdb = MockVDB()

    stats = await rebuild_entities_vdb(graph, vdb, {})

    entity_id = compute_mdhash_id("Alice", prefix="ent-")
    assert stats["rebuilt"] == 1
    assert stats["skipped"] == 0
    assert vdb.records == {
        entity_id: {
            "entity_name": "Alice",
            "entity_type": "person",
            "content": "Alice\ndescription of Alice",
            "source_id": "chunk-abc",
            "description": "description of Alice",
            "file_path": "doc.txt",
        }
    }


@pytest.mark.asyncio
async def test_rebuild_entities_handles_missing_optional_fields():
    graph = make_graph(
        nodes=[{"id": "Bob"}]  # only "id", no entity_id, no optional fields
    )
    vdb = MockVDB()

    await rebuild_entities_vdb(graph, vdb, {})

    record = vdb.records[compute_mdhash_id("Bob", prefix="ent-")]
    assert record["entity_name"] == "Bob"
    assert record["content"] == "Bob\n"
    assert record["entity_type"] == ""
    assert record["source_id"] == ""
    assert record["file_path"] == ""


@pytest.mark.asyncio
async def test_rebuild_entities_preserves_quote_bearing_entity_id():
    # get_all_nodes() parses the whole ``properties`` object with json.loads, so
    # entity_id arrives as a plain Python string and a quote here is part of the
    # name. It must reach both the record id and entity_name unchanged, or the
    # rebuilt entity stops matching its own graph node.
    graph = make_graph(nodes=[node(QUOTE_BEARING_ID)])
    vdb = MockVDB()

    await rebuild_entities_vdb(graph, vdb, {})

    entity_id = compute_mdhash_id(QUOTE_BEARING_ID, prefix="ent-")
    assert vdb.records[entity_id]["entity_name"] == QUOTE_BEARING_ID


@pytest.mark.asyncio
async def test_rebuild_entities_skips_dirty_nodes():
    graph = make_graph(nodes=[node("Alice"), {"description": "no id"}, node("  ")])
    vdb = MockVDB()

    stats = await rebuild_entities_vdb(graph, vdb, {})

    assert stats["source_total"] == 3
    assert stats["rebuilt"] == 1
    assert stats["skipped"] == 2
    assert list(vdb.records) == [compute_mdhash_id("Alice", prefix="ent-")]


@pytest.mark.asyncio
async def test_rebuild_batches_and_periodic_flush():
    graph = make_graph(nodes=[node(f"E{i:03d}") for i in range(25)])
    vdb = MockVDB()

    stats = await rebuild_entities_vdb(graph, vdb, {}, batch_size=1)

    assert stats["batches"] == 25
    assert vdb.upsert.await_count == 25
    # periodic flush at batches 10 and 20, plus the final flush
    assert vdb.index_done_callback.await_count == 3


@pytest.mark.asyncio
async def test_rebuild_collects_batch_errors_and_continues(monkeypatch):
    # Single-attempt wrapper: no retry delays in tests
    async def _single_attempt(operation, **kwargs):
        await operation()

    monkeypatch.setattr(
        rebuild_vdb, "safe_vdb_operation_with_exception", _single_attempt
    )

    graph = make_graph(nodes=[node("Alice"), node("Bob"), node("Carol")])
    vdb = MockVDB()
    poisoned_id = compute_mdhash_id("Bob", prefix="ent-")

    async def _failing_upsert(payload):
        if poisoned_id in payload:
            raise RuntimeError("embedder down")
        vdb.records.update(payload)

    vdb.upsert = AsyncMock(side_effect=_failing_upsert)

    stats = await rebuild_entities_vdb(graph, vdb, {}, batch_size=1)

    assert stats["rebuilt"] == 2
    assert stats["failed_batches"] == 1
    assert len(stats["errors"]) == 1
    assert stats["errors"][0]["error_msg"] == "embedder down"
    assert poisoned_id not in vdb.records
    assert len(vdb.records) == 2


# ---------------------------------------------------------------------------
# Rebuild: relationships
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rebuild_relationships_payload_normalized():
    # Endpoints arrive in reverse lexicographic order; payload must be sorted
    graph = make_graph(edges=[edge("Bob", "Alice")])
    vdb = MockVDB()

    stats = await rebuild_relationships_vdb(graph, vdb, {})

    rel_id = compute_mdhash_id("Alice" + "Bob", prefix="rel-")
    assert stats["rebuilt"] == 1
    assert vdb.records == {
        rel_id: {
            "src_id": "Alice",
            "tgt_id": "Bob",
            "source_id": "chunk-abc",
            "content": "knows\tAlice\nBob\nBob knows Alice",
            "keywords": "knows",
            "description": "Bob knows Alice",
            "weight": 2.0,
            "file_path": "doc.txt",
        }
    }


@pytest.mark.asyncio
async def test_rebuild_relationships_weight_fallback():
    graph = make_graph(edges=[edge("A", "B", weight="3"), edge("C", "D", weight=None)])
    vdb = MockVDB()

    await rebuild_relationships_vdb(graph, vdb, {})

    assert vdb.records[compute_mdhash_id("AB", prefix="rel-")]["weight"] == 3.0
    assert vdb.records[compute_mdhash_id("CD", prefix="rel-")]["weight"] == 1.0


@pytest.mark.asyncio
async def test_rebuild_relationships_dedupes_bidirectional_edges():
    # Neo4j/Memgraph return each undirected edge once per direction
    graph = make_graph(edges=[edge("Alice", "Bob"), edge("Bob", "Alice")])
    vdb = MockVDB()

    stats = await rebuild_relationships_vdb(graph, vdb, {})

    assert stats["source_total"] == 2
    assert stats["rebuilt"] == 1
    assert stats["duplicates"] == 1


@pytest.mark.asyncio
async def test_rebuild_relationships_preserves_quote_bearing_endpoint_ids():
    # get_all_edges already returns plain entity_ids, so a quote-bearing
    # endpoint must reach the rebuilt record unchanged -- both in the payload
    # and in the id it is hashed into.
    graph = make_graph(edges=[edge(QUOTE_BEARING_ID, "Bob")])
    vdb = MockVDB()

    await rebuild_relationships_vdb(graph, vdb, {})

    rel_id = compute_mdhash_id(QUOTE_BEARING_ID + "Bob", prefix="rel-")
    assert vdb.records[rel_id]["src_id"] == QUOTE_BEARING_ID
    assert vdb.records[rel_id]["tgt_id"] == "Bob"


@pytest.mark.asyncio
async def test_rebuild_relationships_skips_edges_without_endpoints():
    graph = make_graph(edges=[edge("Alice", "Bob"), {"description": "no endpoints"}])
    vdb = MockVDB()

    stats = await rebuild_relationships_vdb(graph, vdb, {})

    assert stats["rebuilt"] == 1
    assert stats["skipped"] == 1


# ---------------------------------------------------------------------------
# Rebuild: chunks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rebuild_chunks_payload_from_kv_records():
    kv = RowKV(
        {
            "chunk-1": {
                "content": "chunk text",
                "full_doc_id": "doc-1",
                "file_path": "doc.txt",
                "tokens": 3,
                "chunk_order_index": 0,
            },
        }
    )
    vdb = MockVDB()

    stats = await rebuild_chunks_vdb(kv, vdb)

    assert stats["source_total"] == 1
    assert stats["rebuilt"] == 1
    record = vdb.records["chunk-1"]
    assert record["content"] == "chunk text"
    assert record["full_doc_id"] == "doc-1"
    assert record["file_path"] == "doc.txt"
    # extra pipeline fields pass through, as in the authoritative upsert
    assert record["tokens"] == 3
    assert record["chunk_order_index"] == 0
    assert vdb.drop.await_count == 1


@pytest.mark.asyncio
async def test_rebuild_chunks_covers_all_id_schemes():
    # Chunks live under several id schemes that no single prefix matches:
    # custom KG ("chunk-<hash>"), the text pipeline ("{doc_id}-chunk-{order}",
    # which does NOT start with "chunk-"), and multimodal
    # ("{doc_id}-mm-<modality>-{order}"). A prefix-only filter dropped the
    # pipeline/multimodal chunks and rebuilt to zero. All schemes must rebuild.
    kv = RowKV(
        {
            "chunk-deadbeef": {"content": "custom kg", "full_doc_id": "doc-xyz"},
            "doc-abc123-chunk-000": {"content": "first", "full_doc_id": "doc-abc123"},
            "doc-abc123-chunk-001": {"content": "second", "full_doc_id": "doc-abc123"},
            "doc-abc123-mm-drawing-000": {
                "content": "image caption",
                "full_doc_id": "doc-abc123",
            },
        }
    )
    vdb = MockVDB()

    stats = await rebuild_chunks_vdb(kv, vdb)

    assert stats["source_total"] == 4
    assert stats["rebuilt"] == 4
    assert set(vdb.records) == {
        "chunk-deadbeef",
        "doc-abc123-chunk-000",
        "doc-abc123-chunk-001",
        "doc-abc123-mm-drawing-000",
    }


# ---------------------------------------------------------------------------
# Consistency check
# ---------------------------------------------------------------------------


def seeded_vdbs(nodes, edges):
    """Build entity/relation VDB mocks already containing all graph records."""
    entities_vdb = MockVDB()
    for n in nodes:
        entities_vdb.records[compute_mdhash_id(n["entity_id"], prefix="ent-")] = {
            "entity_name": n["entity_id"]
        }
    relationships_vdb = MockVDB()
    for e in edges:
        src, tgt = sorted([e["source"], e["target"]])
        relationships_vdb.records[compute_mdhash_id(src + tgt, prefix="rel-")] = {
            "src_id": src,
            "tgt_id": tgt,
        }
    return entities_vdb, relationships_vdb


@pytest.mark.asyncio
async def test_check_all_consistent():
    nodes = [node("Alice"), node("Bob")]
    edges = [edge("Alice", "Bob")]
    graph = make_graph(nodes=nodes, edges=edges)
    entities_vdb, relationships_vdb = seeded_vdbs(nodes, edges)

    report = await check_vdb_consistency(graph, entities_vdb, relationships_vdb)

    assert report["consistent"] is True
    assert report["graph_entities"] == 2
    assert report["graph_relations"] == 1
    assert report["missing_entities"] == 0
    assert report["missing_relations"] == 0


@pytest.mark.asyncio
async def test_check_detects_missing_records():
    nodes = [node("Alice"), node("Bob")]
    edges = [edge("Alice", "Bob"), edge("Bob", "Carol")]
    graph = make_graph(nodes=nodes, edges=edges)
    entities_vdb, relationships_vdb = seeded_vdbs(nodes[:1], edges[:1])

    report = await check_vdb_consistency(graph, entities_vdb, relationships_vdb)

    assert report["consistent"] is False
    assert report["missing_entities"] == 1
    assert report["missing_entity_names"] == ["Bob"]
    assert report["missing_relations"] == 1
    assert report["missing_relation_pairs"] == ["Bob ~ Carol"]


@pytest.mark.asyncio
async def test_check_matches_quote_bearing_ids_against_the_vdb():
    # The check hashes graph names into the ids it looks up, so rewriting a name
    # makes it miss a record that is present. Rebuild and check must derive the
    # same id from the same node/edge, or the tool reports phantom gaps and
    # sends the operator into a needless (and billable) re-embed.
    nodes = [node(QUOTE_BEARING_ID)]
    edges = [edge(QUOTE_BEARING_ID, "Bob")]
    graph = make_graph(nodes=nodes, edges=edges)
    entities_vdb, relationships_vdb = seeded_vdbs(nodes, edges)

    report = await check_vdb_consistency(graph, entities_vdb, relationships_vdb)

    assert report["missing_entities"] == 0
    assert report["missing_relations"] == 0
    assert report["consistent"] is True


@pytest.mark.asyncio
async def test_check_reports_quote_bearing_names_verbatim():
    # The report is what the operator greps the graph with, so a name printed
    # here has to be the name actually stored.
    graph = make_graph(
        nodes=[node(QUOTE_BEARING_ID)], edges=[edge(QUOTE_BEARING_ID, "Bob")]
    )

    report = await check_vdb_consistency(graph, MockVDB(), MockVDB())

    assert report["consistent"] is False
    assert report["missing_entity_names"] == [QUOTE_BEARING_ID]
    assert report["missing_relation_pairs"] == [f"{QUOTE_BEARING_ID} ~ Bob"]


@pytest.mark.asyncio
async def test_check_accepts_legacy_reverse_relation_id():
    # Legacy custom-KG imports hashed the relation in original endpoint
    # order; the VDB holds only the reverse-order id. Not an inconsistency.
    graph = make_graph(edges=[edge("Bob", "Alice")])
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    reverse_id = make_relation_vdb_ids("Bob", "Alice")[1]
    relationships_vdb.records[reverse_id] = {"src_id": "Bob", "tgt_id": "Alice"}

    report = await check_vdb_consistency(graph, entities_vdb, relationships_vdb)

    assert report["missing_relations"] == 0
    assert report["consistent"] is True


@pytest.mark.asyncio
async def test_check_batches_requests():
    nodes = [node(f"E{i:03d}") for i in range(5)]
    graph = make_graph(nodes=nodes)
    entities_vdb, relationships_vdb = seeded_vdbs(nodes, [])

    report = await check_vdb_consistency(
        graph, entities_vdb, relationships_vdb, batch_size=2
    )

    assert report["consistent"] is True
    assert entities_vdb.get_by_ids_strict.await_count == 3  # ceil(5 / 2)
    assert all(
        len(call.args[0]) <= 2
        for call in entities_vdb.get_by_ids_strict.await_args_list
    )


# ---------------------------------------------------------------------------
# Merge: fail-loud semantics in _merge_entities_impl
# ---------------------------------------------------------------------------


def make_merge_graph():
    """Graph mock for merging source 'Bob' into new target 'Alice'.

    Bob has one edge to Carol; Alice does not exist yet.
    """
    graph = MagicMock()
    graph.has_node = AsyncMock(side_effect=lambda name: name == "Bob")
    graph.get_node = AsyncMock(
        return_value={
            "entity_id": "Bob",
            "description": "desc",
            "entity_type": "person",
            "source_id": "chunk-abc",
            "file_path": "doc.txt",
        }
    )
    graph.get_node_edges = AsyncMock(return_value=[("Bob", "Carol")])
    graph.get_edge = AsyncMock(
        return_value={
            "description": "knows",
            "keywords": "kw",
            "source_id": "chunk-abc",
            "weight": 1.0,
            "file_path": "doc.txt",
        }
    )
    graph.upsert_node = AsyncMock()
    graph.upsert_edge = AsyncMock()
    graph.delete_node = AsyncMock()
    graph.index_done_callback = AsyncMock()
    return graph


@pytest.fixture
def single_attempt_vdb_ops(monkeypatch):
    """Replace the retry wrapper with a single attempt to keep tests fast."""
    import lightrag.utils_graph as utils_graph

    async def _single_attempt(operation, **kwargs):
        await operation()

    monkeypatch.setattr(
        utils_graph, "safe_vdb_operation_with_exception", _single_attempt
    )


@pytest.mark.asyncio
async def test_merge_relation_vdb_delete_failure_raises_consistency_error(
    single_attempt_vdb_ops,
):
    # The step-7 delete of stale relation records runs after the graph is
    # updated; a failure there must fail loud (and not be swallowed upstream).
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    relationships_vdb.delete = AsyncMock(side_effect=RuntimeError("vdb delete down"))

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    assert "lightrag-rebuild-vdb" in str(excinfo.value)
    relationships_vdb.delete.assert_awaited()
    # Failure is before source-entity deletion (step 10)
    graph.delete_node.assert_not_awaited()
    entities_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_relation_vdb_failure_raises_consistency_error(
    single_attempt_vdb_ops,
):
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    relationships_vdb.upsert = AsyncMock(side_effect=RuntimeError("embedder down"))

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    # Fail-loud guidance in the message
    assert "lightrag-rebuild-vdb" in str(excinfo.value)
    # Graph state was written and is kept (no rollback)
    graph.upsert_edge.assert_awaited()
    # Source entities were NOT deleted (step 10 never reached)
    graph.delete_node.assert_not_awaited()
    entities_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_entity_vdb_failure_raises_consistency_error(
    single_attempt_vdb_ops,
):
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    entities_vdb.upsert = AsyncMock(side_effect=RuntimeError("embedder down"))

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    assert "lightrag-rebuild-vdb" in str(excinfo.value)
    # Relation VDB write succeeded before the entity failure
    relationships_vdb.upsert.assert_awaited()
    graph.delete_node.assert_not_awaited()
    entities_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_source_entity_delete_failure_raises_consistency_error(
    single_attempt_vdb_ops,
):
    # Step 10 deletes the source entities' vector records BEFORE removing their
    # nodes, so a delete failure here leaves the graph untouched: the sources
    # are still present with their chunk tracking intact and a retry is safe.
    # It still fails loud -- vector records deleted before the failure leave
    # those entities without an embedding until a retry or an offline rebuild.
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    entities_vdb.delete = AsyncMock(side_effect=RuntimeError("vdb delete down"))

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    message = str(excinfo.value)
    assert "lightrag-rebuild-vdb" in message
    # The node removal never ran, and the message must say so: claiming the
    # source was already gone would send an operator looking for a repair that
    # is not owed, and would hide that a plain retry is the fix.
    graph.delete_node.assert_not_awaited()
    assert "were NOT removed from the knowledge graph" in message
    entities_vdb.delete.assert_awaited()


@pytest.mark.asyncio
async def test_merge_final_persist_failure_raises_consistency_error(
    single_attempt_vdb_ops,
):
    # The step-11 _persist_graph_updates flush runs after source deletion; a
    # failure there must also fail loud (not a raw exception swallowed upstream).
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    # Succeed at the 8b flush, fail at the final persist flush (step 11).
    entities_vdb.index_done_callback = AsyncMock(
        side_effect=[None, RuntimeError("flush down")]
    )

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    message = str(excinfo.value)
    assert "lightrag-rebuild-vdb" in message
    # Source deletion already happened before the final persist.
    graph.delete_node.assert_awaited_with("Bob")
    assert "were not deleted" not in message


@pytest.mark.asyncio
async def test_merge_success_path_unaffected(single_attempt_vdb_ops):
    import lightrag.utils_graph as utils_graph
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()

    async def _noop_persist(**kwargs):
        return None

    async def _entity_info(*args, **kwargs):
        return {"entity_name": "Alice"}

    # Avoid index_done_callback/inspection helpers needing full storages
    orig_persist = utils_graph._persist_graph_updates
    orig_info = utils_graph.get_entity_info
    utils_graph._persist_graph_updates = _noop_persist
    utils_graph.get_entity_info = _entity_info
    try:
        result = await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )
    finally:
        utils_graph._persist_graph_updates = orig_persist
        utils_graph.get_entity_info = orig_info

    assert result == {"entity_name": "Alice"}
    # Both VDB writes happened and the source entity was deleted
    relationships_vdb.upsert.assert_awaited()
    entities_vdb.upsert.assert_awaited()
    graph.delete_node.assert_awaited_with("Bob")


@pytest.mark.asyncio
async def test_merge_deferred_flush_failure_raises_before_delete(
    single_attempt_vdb_ops,
):
    # Deferred-embedding backends (nano/faiss) buffer in upsert() and only embed
    # in index_done_callback, so an embedder outage surfaces at flush time. The
    # fail-loud guarantee must still hold: raise before deleting source entities.
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    # upsert succeeds (buffers); the embedding failure happens at flush.
    relationships_vdb.index_done_callback = AsyncMock(
        side_effect=RuntimeError("embedder down")
    )

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    assert "lightrag-rebuild-vdb" in str(excinfo.value)
    # upsert succeeded; the failure is the deferred flush
    relationships_vdb.upsert.assert_awaited()
    relationships_vdb.index_done_callback.assert_awaited()
    # Source entities NOT deleted (step 10 never reached), so the message holds
    graph.delete_node.assert_not_awaited()
    entities_vdb.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_merge_entity_deferred_flush_failure_raises_before_delete(
    single_attempt_vdb_ops,
):
    from lightrag.utils_graph import _merge_entities_impl

    graph = make_merge_graph()
    entities_vdb = MockVDB()
    relationships_vdb = MockVDB()
    entities_vdb.index_done_callback = AsyncMock(
        side_effect=RuntimeError("embedder down")
    )

    with pytest.raises(VectorStorageConsistencyError) as excinfo:
        await _merge_entities_impl(
            graph, entities_vdb, relationships_vdb, ["Bob"], "Alice"
        )

    assert "lightrag-rebuild-vdb" in str(excinfo.value)
    # Relation flush succeeded before the entity flush failed
    relationships_vdb.index_done_callback.assert_awaited()
    entities_vdb.index_done_callback.assert_awaited()
    graph.delete_node.assert_not_awaited()
    entities_vdb.delete.assert_not_awaited()


# ---------------------------------------------------------------------------
# Setup: check-only (no api extra) stub embedding function
# ---------------------------------------------------------------------------


def _register_json_workspace_for_fakes(working_dir: str, workspace: str) -> list:
    """Publish the JSON anchor a server start leaves (``workspace`` a member)
    and return the identity and owner rows its snapshot would hold, for a fake
    configuration storage to serve from ``iter_rows``."""
    from lightrag import config_anchor as ca
    from lightrag.config_store import json_shard_metadata_rows

    storage_uuid = ca.new_storage_uuid()
    os.makedirs(working_dir, exist_ok=True)
    ca.publish_anchor(
        working_dir,
        ca.StorageAnchor(
            backend="JsonKVStorage", storage_uuid=storage_uuid, members=(workspace,)
        ),
        replace=False,
    )
    rows = json_shard_metadata_rows(workspace, storage_uuid, updated_by="test")
    return [{**row, "_id": key} for key, row in rows.items()]


@pytest.mark.asyncio
async def test_build_embedding_func_applies_the_server_embedding_settings(monkeypatch):
    """The tool builds no LightRAG, so it does what ``__post_init__`` does
    itself: resolve the limit counter once (an unresolved hf: spec would
    reload its tokenizer file per payload), and cap concurrent calls at
    EMBEDDING_FUNC_MAX_ASYNC with EMBEDDING_TIMEOUT bound inside each call --
    a deferred-embedding flush otherwise sends every batch at once."""
    import asyncio
    import sys

    import numpy as np

    from lightrag.utils import EmbeddingFunc, describe_token_counter, embedding_timeout

    monkeypatch.setattr(sys, "argv", ["lightrag-rebuild-vdb"])
    import lightrag.api.config as api_config
    import lightrag.api.lightrag_server as server

    in_flight, peak, timeouts = 0, 0, []

    async def provider(texts):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        timeouts.append(embedding_timeout())
        await asyncio.sleep(0)
        in_flight -= 1
        return np.zeros((len(texts), 2))

    from_factory = EmbeddingFunc(
        embedding_dim=2,
        func=provider,
        model_name="text-embedding-3-large",
        max_token_size=8192,
        tokenizer="tiktoken:o200k_base",
    )
    monkeypatch.setattr(
        api_config,
        "global_args",
        SimpleNamespace(
            embedding_binding="openai",
            embedding_func_max_async=3,
            embedding_timeout=47,
        ),
    )
    monkeypatch.setattr(
        server, "create_embedding_function_from_args", lambda args: from_factory
    )

    built = rebuild_vdb.RebuildTool().build_embedding_func()

    # Resolved to the explicit spec, not the model-name or fallback encoding.
    assert describe_token_counter(built.tokenizer) == "tiktoken:o200k_base"
    assert (built.model_name, built.max_token_size) == ("text-embedding-3-large", 8192)

    await asyncio.gather(*(built([f"text {i}"]) for i in range(10)))
    assert (len(timeouts), peak) == (10, 3)
    assert set(timeouts) == {47}

    # A limit that lets no call start is refused, never left to hang.
    api_config.global_args.embedding_func_max_async = 0
    with pytest.raises(ValueError, match="EMBEDDING_FUNC_MAX_ASYNC"):
        rebuild_vdb.RebuildTool().build_embedding_func()

    # A call that ignores its timeout is cut at the server's worker cap
    # (2 x timeout); a timeout <= 0 sets no cap, as on the server.
    from lightrag.utils import WorkerTimeoutError

    async def hangs(texts):
        await asyncio.Event().wait()

    async def yields_once(texts):
        # Any cap, even 0s, would cancel this call at its first yield.
        await asyncio.sleep(0)
        return np.zeros((len(texts), 2))

    capped = rebuild_vdb._limit_embedding_calls(hangs, 1, 0.01)
    with pytest.raises(WorkerTimeoutError, match="0.02s"):
        # The outer guard turns a missing cap into a failure, not a hang.
        await asyncio.wait_for(capped(["x"]), 2)
    uncapped = rebuild_vdb._limit_embedding_calls(yields_once, 1, 0)
    assert (await uncapped(["x"])).shape == (1, 2)


@pytest.mark.asyncio
async def test_check_only_stub_carries_embedding_model_name(monkeypatch):
    # When the api extra is unavailable the tool runs check-only with a stub
    # embedding function. Qdrant/PostgreSQL locate the collection/table from
    # model_name + embedding_dim, so the stub must carry the configured
    # EMBEDDING_MODEL — otherwise check-only probes the legacy-named collection
    # and misreports records as missing.
    import lightrag.kg.factory as kg_factory
    from lightrag.tools.rebuild_vdb import RebuildTool

    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("EMBEDDING_DIM", "3072")

    captured_funcs = []

    # The JSON configuration workspace must be registered, as a server start
    # leaves it: the tool never registers one itself.
    shard_rows = _register_json_workspace_for_fakes(os.environ["WORKING_DIR"], "")

    class _DummyStorage(_FakeConfigStorage):
        def __init__(self, *, embedding_func, **kwargs):
            super().__init__(**kwargs)
            captured_funcs.append(embedding_func)

        def iter_rows(self, *, page_size=200):
            async def gen():
                for row in shard_rows:
                    yield row

            return gen()

    monkeypatch.setattr(kg_factory, "get_storage_class", lambda name: _DummyStorage)

    tool = RebuildTool()
    # Simulate the api extra being unavailable (check-only mode).
    monkeypatch.setattr(tool, "build_embedding_func", lambda: None)

    ok = await tool.setup_storages()

    assert ok is True
    assert tool.embedding_available is False
    assert tool.embedding_func.model_name == "text-embedding-3-large"
    assert tool.embedding_func.embedding_dim == 3072
    # Every storage received the stub carrying the configured model name.
    assert captured_funcs
    assert all(f.model_name == "text-embedding-3-large" for f in captured_funcs)


@pytest.mark.asyncio
async def test_check_only_stub_model_name_none_when_unset(monkeypatch):
    # EMBEDDING_MODEL unset -> model_name None (provider default), matching the
    # server factory; "None" literal is also treated as unset. This backend does
    # not name its container by model, so only the dimension has to be known.
    import lightrag.kg.factory as kg_factory
    from lightrag.tools.rebuild_vdb import RebuildTool

    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    shard_rows = _register_json_workspace_for_fakes(os.environ["WORKING_DIR"], "")

    class _DummyStorage(_FakeConfigStorage):
        def iter_rows(self, *, page_size=200):
            async def gen():
                for row in shard_rows:
                    yield row

            return gen()

    monkeypatch.setattr(kg_factory, "get_storage_class", lambda name: _DummyStorage)

    tool = RebuildTool()
    monkeypatch.setattr(tool, "build_embedding_func", lambda: None)

    assert await tool.setup_storages() is True

    assert tool.embedding_func.model_name is None


@pytest.mark.asyncio
async def test_check_only_noop_vector_storage_does_not_require_embedding_identity(
    monkeypatch,
):
    # Noop persists no vectors and validates no stored embedding space. It must
    # not be swept up by the guard that now requires a known dimension for every
    # persistent backend.
    import lightrag.kg.factory as kg_factory
    from lightrag.kg.noop_vector_db_impl import NoopVectorDBStorage
    from lightrag.tools.rebuild_vdb import RebuildTool

    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    monkeypatch.setenv("LIGHTRAG_VECTOR_STORAGE", "NoopVectorDBStorage")
    shard_rows = _register_json_workspace_for_fakes(os.environ["WORKING_DIR"], "")

    class _DummyStorage(_FakeConfigStorage):
        def iter_rows(self, *, page_size=200):
            async def gen():
                for row in shard_rows:
                    yield row

            return gen()

    monkeypatch.setattr(
        kg_factory,
        "get_storage_class",
        lambda name: (
            NoopVectorDBStorage if name == "NoopVectorDBStorage" else _DummyStorage
        ),
    )

    tool = RebuildTool()
    monkeypatch.setattr(tool, "build_embedding_func", lambda: None)

    assert await tool.setup_storages() is True

    assert isinstance(tool.entities_vdb, NoopVectorDBStorage)
    assert tool.embedding_func.embedding_dim == 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "dim", "names_by_model", "missing"),
    [
        pytest.param(
            "text-embedding-3-small",
            None,
            True,
            "EMBEDDING_DIM",
            id="model-named-provider-default-dim",
        ),
        pytest.param(
            None,
            "3072",
            True,
            "EMBEDDING_MODEL",
            id="model-named-model-unset",
        ),
        pytest.param(
            "text-embedding-3-small",
            None,
            False,
            "EMBEDDING_DIM",
            id="non-model-named-provider-default-dim",
        ),
    ],
)
async def test_check_only_refuses_an_unidentified_vector_space(
    monkeypatch, capsys, model, dim, names_by_model, missing
):
    # A model-named backend (Qdrant/Milvus/PostgreSQL) cannot resolve its
    # container when either value is missing: guessing 1024 or a legacy name
    # would probe another store. Every persistent backend also validates the
    # configured dimension against the stored one during initialization, so a
    # missing EMBEDDING_DIM (the provider default is unavailable without the api
    # extra) must be refused even on NanoVectorDB/Faiss/MongoDB/OpenSearch.
    # Otherwise the 1024 stub can report a healthy 1536/3072 store as
    # incompatible and demand a rebuild.
    import lightrag.kg.factory as kg_factory
    from lightrag.tools.rebuild_vdb import RebuildTool

    if model is None:
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    else:
        monkeypatch.setenv("EMBEDDING_MODEL", model)
    if dim is None:
        monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    else:
        monkeypatch.setenv("EMBEDDING_DIM", dim)

    if names_by_model:

        class _Backend(_FakeConfigStorage):
            @staticmethod
            def model_container_name(model_name, embedding_dim):
                return f"container_{model_name}_{embedding_dim}d"

    else:
        from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage

        class _Backend(NanoVectorDBStorage):
            pass

    constructed = []

    class _RefuseConstruction(_Backend):
        def __init__(self, **kwargs):
            constructed.append(kwargs)
            raise AssertionError("must refuse before constructing a storage")

    _register_json_workspace_for_fakes(os.environ["WORKING_DIR"], "")
    monkeypatch.setattr(
        kg_factory, "get_storage_class", lambda name: _RefuseConstruction
    )
    tool = RebuildTool()
    # Simulate the api extra being unavailable (check-only mode).
    monkeypatch.setattr(tool, "build_embedding_func", lambda: None)

    assert await tool.setup_storages() is False
    assert constructed == []
    assert f"{missing} is not set" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# CLI exit-code semantics: run() must report success/failure
# ---------------------------------------------------------------------------


def _runnable_tool(monkeypatch, inputs):
    """A RebuildTool with shared-storage init/finalize and prompts stubbed."""
    import lightrag.kg.shared_storage as shared

    monkeypatch.setattr(shared, "initialize_share_data", lambda workers=1: None)
    monkeypatch.setattr(shared, "finalize_share_data", lambda: None)
    monkeypatch.setattr("builtins.input", lambda *a: next(inputs))

    tool = rebuild_vdb.RebuildTool()
    monkeypatch.setattr(tool, "print_header", lambda: None)
    monkeypatch.setattr(tool, "confirm_server_stopped", lambda: True)
    tool.configuration_storage = _CorpusVersionWrites()
    return tool


class _CorpusVersionWrites:
    """Configuration storage double recording who moved the corpus version,
    the record the query-answer cache keys on."""

    supports_strict_point_reads = True

    def __init__(self):
        self.rows = {}
        self.writers = []

    async def get_by_id_strict(self, key):
        return self.rows.get(key)

    async def upsert(self, data):
        self.rows.update(data)
        self.writers.extend(row["updated_by"] for row in data.values())

    async def index_done_callback(self):
        return None

    async def finalize(self):
        return None


@pytest.mark.asyncio
async def test_run_returns_true_on_user_cancel(monkeypatch):
    tool = _runnable_tool(monkeypatch, iter([]))
    monkeypatch.setattr(tool, "confirm_server_stopped", lambda: False)
    tool.setup_storages = AsyncMock(return_value=True)

    assert await tool.run() is True
    tool.setup_storages.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_returns_false_on_setup_failure(monkeypatch):
    tool = _runnable_tool(monkeypatch, iter([]))
    tool.setup_storages = AsyncMock(return_value=False)

    assert await tool.run() is False


@pytest.mark.asyncio
async def test_run_returns_false_on_unhandled_exception(monkeypatch):
    tool = _runnable_tool(monkeypatch, iter([]))
    tool.setup_storages = AsyncMock(side_effect=RuntimeError("db down"))

    assert await tool.run() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_run_returns_false_when_rebuild_has_errors(monkeypatch, raises):
    tool = _runnable_tool(monkeypatch, iter(["2", "0"]))
    tool.setup_storages = AsyncMock(return_value=True)
    tool.embedding_available = True
    tool.print_source_counts = AsyncMock()
    monkeypatch.setattr(tool, "confirm_rebuild", lambda targets: True)

    failed = rebuild_vdb._new_stats("entities", 3)
    failed["failed_batches"] = 1
    failed["errors"] = [
        {
            "batch": 1,
            "records_lost": 3,
            "error_type": "RuntimeError",
            "error_msg": "embedder down",
        }
    ]
    tool.run_rebuild_entities_relations = (
        AsyncMock(side_effect=RuntimeError("the vector backend went away"))
        if raises
        else AsyncMock(return_value=[failed])
    )

    assert await tool.run() is False
    # A rebuild drops its target before it re-embeds, so retrieval changed
    # even though the rebuild failed (reported, or raised part-way): answers
    # cached before it must not be served. Once, not once per exit path.
    assert tool.configuration_storage.writers == ["lightrag-rebuild-vdb"]


@pytest.mark.asyncio
async def test_run_returns_true_on_clean_rebuild(monkeypatch):
    tool = _runnable_tool(monkeypatch, iter(["2", "2", "0"]))
    tool.setup_storages = AsyncMock(return_value=True)
    tool.embedding_available = True
    tool.print_source_counts = AsyncMock()
    monkeypatch.setattr(tool, "confirm_rebuild", lambda targets: True)

    ok = rebuild_vdb._new_stats("entities", 3)
    ok["rebuilt"] = 3
    tool.run_rebuild_entities_relations = AsyncMock(return_value=[ok])

    assert await tool.run() is True
    # Each rebuild moves the corpus version when it ends, not when the
    # session exits: the menu may stay open while the server answers queries.
    assert tool.configuration_storage.writers == ["lightrag-rebuild-vdb"] * 2


@pytest.mark.asyncio
async def test_run_check_only_exits_true(monkeypatch):
    tool = _runnable_tool(monkeypatch, iter(["1", "0"]))
    tool.setup_storages = AsyncMock(return_value=True)
    tool.embedding_available = False
    tool.run_check = AsyncMock()

    assert await tool.run() is True
    tool.run_check.assert_awaited()
    # A check reads only, so cached answers stay valid.
    assert tool.configuration_storage.writers == []


def test_main_exits_nonzero_on_failure(monkeypatch):
    monkeypatch.setattr(rebuild_vdb, "load_dotenv", lambda **k: None)
    monkeypatch.setattr(rebuild_vdb, "setup_logger", lambda *a, **k: None)

    async def _fail(**kwargs):
        return False

    monkeypatch.setattr(rebuild_vdb, "async_main", _fail)

    with pytest.raises(SystemExit) as excinfo:
        rebuild_vdb.main([])
    assert excinfo.value.code == 1


# ---------------------------------------------------------------------------
# Embedding-space refusal: the tool must tolerate it, and only it
# ---------------------------------------------------------------------------


def _mismatch(container="entities_index"):
    return VectorSpaceMismatchError(
        backend="FakeVectorStorage",
        container=container,
        expected_model="new-model",
        expected_dim=1024,
        stored_model="old-model",
        stored_dim=1024,
    )


class _RefusingVDB(MockVDB):
    """A vector storage that refuses to attach until it has been dropped.

    Models the contract every backend owes: the refusal leaves the instance
    able to serve ``drop()``, and ``drop()`` re-provisions the container in the
    current embedding space so the next ``initialize()`` attaches cleanly.
    """

    def __init__(self, refusals=1):
        super().__init__()
        self._refusals_left = refusals
        self.init_calls = 0

        async def _initialize():
            self.init_calls += 1
            if self._refusals_left > 0:
                self._refusals_left -= 1
                raise _mismatch()

        async def _drop():
            self.call_order.append("drop")
            self.records.clear()
            # A drop re-provisions the container, which is what clears the
            # refusal; without this the tool would loop forever.
            self._refusals_left = 0
            return {"status": "success", "message": "data dropped"}

        self.initialize = AsyncMock(side_effect=_initialize)
        self.drop = AsyncMock(side_effect=_drop)


class _FakeConfigStorage:
    """The surface setup_storages() touches on the configuration storage:
    the factory binds it to the reserved workspace, initializes it with the
    sources, and strict-reads the three baselines (all absent here)."""

    supports_strict_point_reads = True

    def __init__(self, **kwargs):
        self.workspace = kwargs.get("workspace")
        self.initialize = AsyncMock()

    async def get_by_id_strict(self, id):
        return None


def _tool_with_storages(entities, relationships, chunks):
    tool = rebuild_vdb.RebuildTool()
    tool.graph = SimpleNamespace(initialize=AsyncMock())
    tool.text_chunks = SimpleNamespace(initialize=AsyncMock())
    tool.configuration_storage = _FakeConfigStorage(workspace=CONFIG_CONTAINER_TAG)
    tool.entities_vdb = entities
    tool.relationships_vdb = relationships
    tool.chunks_vdb = chunks
    for vdb in (entities, relationships, chunks):
        if not hasattr(vdb, "initialize"):
            vdb.initialize = AsyncMock()
    tool.storage_names = {"graph": "g", "vector": "v", "kv": "k", "config": "c"}
    tool.embedding_func = SimpleNamespace(
        model_name="new-model", embedding_dim=1024, max_token_size=None
    )
    tool.embedding_available = True
    return tool


async def _setup_with(tool, monkeypatch):
    """Drive the real setup_storages() with the test's fakes behind the factory.

    The factory hands back exactly the objects the test built, keyed by
    namespace, so the assertions inspect the same instances setup_storages()
    initialized — a factory returning bare stand-ins would make every one of
    these tests pass on an AttributeError instead of on the behaviour.
    """
    monkeypatch.setattr(tool, "resolve_storage_names", lambda: tool.storage_names)
    monkeypatch.setattr(tool, "check_env_vars", lambda name: None)
    monkeypatch.setattr(tool, "build_embedding_func", lambda: tool.embedding_func)
    monkeypatch.setattr(
        tool, "build_global_config", lambda: {"working_dir": "./rag_storage"}
    )

    by_namespace = {
        NameSpace.GRAPH_STORE_CHUNK_ENTITY_RELATION: tool.graph,
        NameSpace.KV_STORE_TEXT_CHUNKS: tool.text_chunks,
        NameSpace.KV_STORE_CONFIG: tool.configuration_storage,
        NameSpace.VECTOR_STORE_ENTITIES: tool.entities_vdb,
        NameSpace.VECTOR_STORE_RELATIONSHIPS: tool.relationships_vdb,
        NameSpace.VECTOR_STORE_CHUNKS: tool.chunks_vdb,
    }

    def _fake_get_storage_class(name):
        def _factory(*, namespace, **kwargs):
            return by_namespace[namespace]

        return _factory

    import lightrag.kg.factory as factory

    monkeypatch.setattr(factory, "get_storage_class", _fake_get_storage_class)
    return await tool.setup_storages()


@pytest.mark.asyncio
async def test_setup_records_a_refused_vdb_instead_of_aborting(monkeypatch):
    entities = _RefusingVDB()
    tool = _tool_with_storages(entities, MockVDB(), MockVDB())

    assert await _setup_with(tool, monkeypatch) is True

    assert list(tool.incompatible_vdbs) == ["entities"]
    assert "lightrag-rebuild-vdb" in tool.incompatible_vdbs["entities"]
    # The sources and the healthy targets still came up.
    tool.graph.initialize.assert_awaited()
    tool.text_chunks.initialize.assert_awaited()
    tool.relationships_vdb.initialize.assert_awaited()
    tool.chunks_vdb.initialize.assert_awaited()
    # A refusal is not a repair: nothing was dropped during setup.
    entities.drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_setup_aborts_when_a_source_storage_fails(monkeypatch):
    tool = _tool_with_storages(MockVDB(), MockVDB(), MockVDB())
    tool.graph.initialize = AsyncMock(side_effect=RuntimeError("cluster down"))
    assert await _setup_with(tool, monkeypatch) is False


@pytest.mark.asyncio
async def test_setup_aborts_on_a_non_typed_vector_failure(monkeypatch):
    # A cluster outage must never be mistaken for a model change: the recovery
    # for the typed refusal is destructive.
    entities = MockVDB()
    entities.initialize = AsyncMock(side_effect=RuntimeError("connection refused"))
    tool = _tool_with_storages(entities, MockVDB(), MockVDB())
    for vdb in (tool.relationships_vdb, tool.chunks_vdb):
        vdb.initialize = AsyncMock()

    assert await _setup_with(tool, monkeypatch) is False
    assert tool.incompatible_vdbs == {}


@pytest.mark.asyncio
async def test_recovery_drops_then_reinitializes_the_refused_target():
    entities = _RefusingVDB()
    tool = _tool_with_storages(entities, MockVDB(), MockVDB())
    with pytest.raises(VectorSpaceMismatchError):
        await entities.initialize()  # the setup-time refusal
    tool.incompatible_vdbs = {"entities": "refused"}

    await tool.recover_incompatible(["entities", "relationships"])

    entities.drop.assert_awaited_once()
    # Two calls: the refusal, then the clean attach after the drop.
    assert entities.init_calls == 2
    assert tool.incompatible_vdbs == {}
    # A target that never refused is left alone — no gratuitous drop.
    tool.relationships_vdb.drop.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_does_not_reinitialize_when_the_drop_fails():
    entities = _RefusingVDB()
    entities.drop = AsyncMock(return_value={"status": "error", "message": "no perms"})

    with pytest.raises(RuntimeError, match="Failed to drop"):
        await rebuild_vdb.clear_vector_space_refusal(entities, "entities")
    assert entities.init_calls == 0


@pytest.mark.asyncio
async def test_check_reports_the_refusal_instead_of_all_records_missing():
    graph = make_graph(
        nodes=[node("Alice"), node("Bob")],
        edges=[edge("Alice", "Bob")],
    )
    entities_vdb, relationships_vdb = MockVDB(), MockVDB()

    report = await check_vdb_consistency(
        graph,
        entities_vdb,
        relationships_vdb,
        incompatible={"entities": str(_mismatch())},
    )

    assert report["incompatible"]["entities"]
    assert report["consistent"] is False
    # The refused store is not probed at all, so it reports no false drift.
    entities_vdb.get_by_ids_strict.assert_not_awaited()
    assert report["missing_entities"] == 0
    assert report["graph_entities"] == 2
    # Its healthy sibling is still probed and still reports honestly.
    relationships_vdb.get_by_ids_strict.assert_awaited()
    assert report["missing_relations"] == 1


@pytest.mark.asyncio
async def test_check_without_refusals_is_unchanged():
    graph = make_graph(nodes=[node("Alice")])
    report = await check_vdb_consistency(graph, MockVDB(), MockVDB())
    assert report["incompatible"] == {}
    assert report["consistent"] is False  # the vdb really is empty
    assert report["missing_entities"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["readable", "unreadable"])
async def test_run_recovers_a_refused_target_only_after_its_source_is_read(
    monkeypatch, source
):
    # Recovery drops the refused container -- the operator's fallback for
    # reverting the embedding configuration -- so it runs from before_drop,
    # after the whole source was spooled, never ahead of a source read.
    tool = _runnable_tool(monkeypatch, iter(["2", "0"]))
    tool.setup_storages = AsyncMock(return_value=True)
    tool.embedding_available = True
    tool.print_source_counts = AsyncMock()
    tool.commit_baseline = AsyncMock()
    monkeypatch.setattr(tool, "confirm_rebuild", lambda targets: True)
    tool.graph = make_graph(nodes=[node("Alice")])
    if source == "unreadable":
        tool.graph.get_nodes_batch = AsyncMock(return_value={"Alice": "{broken"})
    tool.entities_vdb, tool.relationships_vdb = MockVDB(), MockVDB()
    tool.global_config = {}
    tool.incompatible_vdbs = {"entities": "refused", "chunks": "refused"}
    tool.recover_incompatible = AsyncMock(
        side_effect=lambda labels: tool.entities_vdb.call_order.append(
            f"recover:{','.join(labels)}"
        )
    )

    if source == "readable":
        assert await tool.run() is True
        # Option 2 never recovers chunks; entities recovers right before its drop.
        assert tool.entities_vdb.call_order[:2] == ["recover:entities", "drop"]
    else:
        assert await tool.run() is False  # the source error is reported
        assert tool.entities_vdb.call_order == []
    assert all(
        call.args[0] != ["chunks"] for call in tool.recover_incompatible.await_args_list
    )


# Corruption is recoverable only after confirmation and a successful backup.
def _corrupt_target(tmp_path):
    from lightrag.exceptions import CorruptStorageSnapshotError

    path = tmp_path / "vdb_entities.json"
    path.write_bytes(b'{"matrix": "truncated')
    error = CorruptStorageSnapshotError(
        backend="NanoVectorDBStorage",
        container=str(path),
        detail="invalid JSON",
        artifacts=(str(path),),
    )
    vdb = MockVDB()
    vdb.initialize = AsyncMock(side_effect=[error, None])
    vdb.drop = AsyncMock(return_value={"status": "success"})
    return path, error, vdb


@pytest.mark.asyncio
async def test_corrupt_setup_preserves_snapshot_until_confirmed(tmp_path, monkeypatch):
    path, error, vdb = _corrupt_target(tmp_path)
    original = path.read_bytes()
    tool = _tool_with_storages(vdb, MockVDB(), MockVDB())
    assert await _setup_with(tool, monkeypatch) is True
    assert tool.corrupt_vdbs == {"entities": error}
    vdb.drop.assert_not_awaited()
    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.corrupt-*")) == []

    async def drop():
        backups = list(tmp_path.glob("*.corrupt-*"))
        assert len(backups) == 1
        assert backups[0].read_bytes() == original
        path.unlink()
        return {"status": "success"}

    vdb.drop.side_effect = drop
    await tool.recover_incompatible(["entities"])
    assert tool.corrupt_vdbs == {}
    assert tool.incompatible_vdbs == {}
    assert vdb.initialize.await_count == 2


@pytest.mark.asyncio
async def test_corrupt_backup_failure_never_drops_original(tmp_path, monkeypatch):
    path, error, vdb = _corrupt_target(tmp_path)
    tool = _tool_with_storages(vdb, MockVDB(), MockVDB())
    tool.corrupt_vdbs = {"entities": error}
    tool.incompatible_vdbs = {"entities": str(error)}
    original = path.read_bytes()

    def fail_fsync(fd):
        raise OSError("disk full")

    monkeypatch.setattr(rebuild_vdb.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="disk full"):
        await tool.recover_incompatible(["entities"])
    vdb.drop.assert_not_awaited()
    assert path.read_bytes() == original
    assert "entities" in tool.corrupt_vdbs


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["source", "cancel"])
async def test_corrupt_run_does_not_recover_before_source_check_and_confirmation(
    tmp_path, monkeypatch, failure
):
    path, error, vdb = _corrupt_target(tmp_path)
    original = path.read_bytes()
    tool = _runnable_tool(monkeypatch, iter(["2", "0"]))
    tool.setup_storages = AsyncMock(return_value=True)
    tool.embedding_available = True
    tool.entities_vdb = vdb
    tool.corrupt_vdbs = {"entities": error}
    tool.incompatible_vdbs = {"entities": str(error)}
    tool.print_source_counts = AsyncMock(
        side_effect=OSError("source unreadable") if failure == "source" else None
    )
    monkeypatch.setattr(tool, "confirm_rebuild", lambda targets: False)
    tool.recover_incompatible = AsyncMock()
    assert await tool.run() is (failure == "cancel")
    tool.recover_incompatible.assert_not_awaited()
    vdb.drop.assert_not_awaited()
    assert path.read_bytes() == original


@pytest.mark.asyncio
async def test_corrupt_unselected_target_is_not_backed_up_or_dropped(tmp_path):
    path, error, vdb = _corrupt_target(tmp_path)
    tool = _tool_with_storages(vdb, MockVDB(), MockVDB())
    tool.corrupt_vdbs = {"entities": error}
    tool.incompatible_vdbs = {"entities": str(error)}
    await tool.recover_incompatible(["chunks"])
    vdb.drop.assert_not_awaited()
    assert path.exists()
    assert list(tmp_path.glob("*.corrupt-*")) == []


@pytest.mark.asyncio
async def test_corrupt_without_artifacts_aborts_setup(tmp_path, monkeypatch):
    """Recovery is offered only to a raiser that named files to preserve.

    ``artifacts`` is what the backup copies. A raiser with none — a storage
    whose state is not a set of local files — cannot be preserved, so the
    tool must not enter the menu that ends in ``drop()``.
    """
    from lightrag.exceptions import CorruptStorageSnapshotError

    error = CorruptStorageSnapshotError(
        backend="SomeRemoteStorage",
        container="collection://entities",
        detail="unreadable",
        artifacts=(),
    )
    vdb = MockVDB()
    vdb.initialize = AsyncMock(side_effect=error)
    vdb.drop = AsyncMock(return_value={"status": "success"})
    tool = _tool_with_storages(vdb, MockVDB(), MockVDB())

    assert await _setup_with(tool, monkeypatch) is False
    assert tool.corrupt_vdbs == {}
    vdb.drop.assert_not_awaited()


def test_backup_preserves_every_artifact_under_one_token(tmp_path):
    """A multi-file storage's backups must read as one set, not three strays."""
    paths = []
    for name, payload in (("a.index", b"AAA"), ("a.meta.json", b"BB")):
        path = tmp_path / name
        path.write_bytes(payload)
        paths.append(str(path))
    absent = str(tmp_path / "a.space.json")

    backups = rebuild_vdb.backup_corrupt_snapshot((*paths, absent))

    assert len(backups) == 2
    assert len({Path(b).name.rsplit("-", 1)[1] for b in backups}) == 1
    assert [Path(b).read_bytes() for b in backups] == [b"AAA", b"BB"]
    assert all(os.path.exists(p) for p in paths)
    # A skipped member leaves no empty stand-in behind.
    assert not os.path.exists(absent + ".corrupt-" + Path(backups[0]).name[-8:])


def test_backup_refuses_when_nothing_is_left_to_preserve(tmp_path):
    """Nothing to back up means nothing may be dropped."""
    with pytest.raises(FileNotFoundError, match="none of"):
        rebuild_vdb.backup_corrupt_snapshot((str(tmp_path / "gone.index"),))


@pytest.mark.asyncio
async def test_corrupt_recovery_is_not_gated_on_one_backend_name(tmp_path, monkeypatch):
    """A non-Nano file-backed storage reaches the recovery menu too.

    The gate used to compare ``e.backend`` against the single string
    ``"NanoVectorDBStorage"``, so a corrupt Faiss pair aborted the run and the
    operator was back to deleting files by hand. What licenses recovery is
    having named the files to preserve, not being a particular class.
    """
    from lightrag.exceptions import CorruptStorageSnapshotError

    index = tmp_path / "faiss_index_entities.index"
    index.write_bytes(b"truncated")
    error = CorruptStorageSnapshotError(
        backend="FaissVectorDBStorage",
        container=str(index),
        detail="read error",
        artifacts=(str(index), str(tmp_path / "meta.json")),
    )
    vdb = MockVDB()
    vdb.initialize = AsyncMock(side_effect=error)
    vdb.drop = AsyncMock(return_value={"status": "success"})
    tool = _tool_with_storages(vdb, MockVDB(), MockVDB())

    assert await _setup_with(tool, monkeypatch) is True
    assert tool.corrupt_vdbs == {"entities": error}
    vdb.drop.assert_not_awaited()
    assert index.read_bytes() == b"truncated"


def test_a_source_that_cannot_be_read_aborts_instead_of_being_skipped(
    tmp_path, monkeypatch
):
    """Only FileNotFoundError means "this half of a torn pair is missing".

    Every other failure to open a source — a permission fault, a directory
    that vanished — is a file whose contents still exist and are not being
    preserved. Skipping it would let the caller drop that container next with
    nothing holding its rows.
    """
    present = tmp_path / "vdb_entities.json"
    present.write_bytes(b"first")
    unreadable = tmp_path / "vdb_relationships.json"
    unreadable.write_bytes(b"second")
    real_open = builtins.open

    def _deny(path, *args, **kwargs):
        if str(path) == str(unreadable):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _deny)
    with pytest.raises(PermissionError):
        rebuild_vdb.backup_corrupt_snapshot((str(present), str(unreadable)))

    assert present.read_bytes() == b"first"
    assert unreadable.read_bytes() == b"second"


def test_a_failure_on_the_second_file_keeps_the_first_backup_and_every_source(
    tmp_path, monkeypatch
):
    """A partial recovery must leave more evidence than it started with, not
    less: the sources are all untouched, the backup that completed is durable,
    and the one that did not leaves no stub pretending to be a copy."""
    first = tmp_path / "vdb_entities.json"
    first.write_bytes(b"first rows")
    second = tmp_path / "vdb_relationships.json"
    second.write_bytes(b"second rows")
    real_copy = rebuild_vdb.shutil.copyfileobj
    seen = []

    def _fail_on_second(source, destination, *args, **kwargs):
        seen.append(source.name)
        if len(seen) == 2:
            raise OSError(28, "No space left on device")
        return real_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(rebuild_vdb.shutil, "copyfileobj", _fail_on_second)
    with pytest.raises(OSError, match="No space left"):
        rebuild_vdb.backup_corrupt_snapshot((str(first), str(second)))

    assert first.read_bytes() == b"first rows"
    assert second.read_bytes() == b"second rows"
    backups = sorted(p.name for p in tmp_path.glob("*.corrupt-*"))
    assert len(backups) == 1, backups
    assert backups[0].startswith("vdb_entities.json.corrupt-")
    assert (tmp_path / backups[0]).read_bytes() == b"first rows"


@pytest.mark.parametrize("bad", ["0"])  # one ``< 1`` check; 0 is the boundary
def test_build_global_config_rejects_nonpositive_embedding_batch_num(monkeypatch, bad):
    """The tool builds vector storages without a LightRAG instance, so it
    must reject the batch size itself instead of failing mid-rebuild."""
    monkeypatch.setenv("EMBEDDING_BATCH_NUM", bad)
    tool = rebuild_vdb.RebuildTool()
    tool.storage_names = {"kv": "k", "vector": "v", "graph": "g"}
    with pytest.raises(ValueError, match="EMBEDDING_BATCH_NUM must be >= 1"):
        tool.build_global_config()


# ---------------------------------------------------------------------------
# Bounded sources and per-target verdicts
# ---------------------------------------------------------------------------


def _source_failing_on_second_page(first_page):
    """A source whose second page fails, as an expired cursor would."""

    async def iterate(*_args, **_kwargs):
        for item in first_page:
            yield [item]
        raise StorageCapabilityError("source unreadable")

    return iterate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "fault", "error"),
    [
        ("entities", "second-page", "source unreadable"),
        ("relationships", "second-page", "source unreadable"),
        ("chunks", "second-page", "source unreadable"),
        # An undecodable node takes the same ``not isinstance(node, dict)``
        # refusal as an absent one.
        ("entities", "node-absent", "'Alice' was listed but could not be read"),
    ],
)
async def test_rebuild_reads_the_whole_source_before_dropping_the_target(
    target, fault, error, tmp_path, monkeypatch
):
    # The whole source is read (and spooled) before drop(), so any source
    # fault -- a page failing late as an OpenSearch PIT or Mongo cursor that
    # expired during a slow flush would, or a listed node whose payload cannot
    # be read -- leaves the target untouched instead of half rebuilt.
    monkeypatch.setattr(rebuild_vdb.tempfile, "tempdir", str(tmp_path))
    graph = make_graph(nodes=[node("Alice")], edges=[edge("Alice", "Bob")])
    kv = RowKV({})
    if fault == "second-page":
        graph.iter_labels = _source_failing_on_second_page(["Alice"])
        graph.iter_edges = _source_failing_on_second_page([edge("Alice", "Bob")])

        async def rows(*, page_size=200):
            yield {"_id": "chunk-1", "content": "text"}
            raise StorageCapabilityError("source unreadable")

        kv.iter_rows = rows
    else:
        batch_read = {} if fault == "node-absent" else {"Alice": '{"broken json'}
        graph.get_nodes_batch = AsyncMock(return_value=batch_read)
    vdb = MockVDB()
    rebuild = {
        "entities": lambda: rebuild_entities_vdb(graph, vdb, {}),
        "relationships": lambda: rebuild_relationships_vdb(graph, vdb, {}),
        "chunks": lambda: rebuild_chunks_vdb(kv, vdb),
    }[target]

    with pytest.raises((StorageCapabilityError, RuntimeError), match=error):
        await rebuild()
    vdb.drop.assert_not_awaited()
    assert list(tmp_path.iterdir()) == []  # the spool went with the failure


@pytest.mark.asyncio
async def test_rebuild_entities_spools_then_drops_once_and_cleans_up(
    tmp_path, monkeypatch
):
    # One two-node run, batch size 1, observed from every side:
    # - node reads happen only after the label scan closed (get_nodes_batch
    #   opens a second session; with a connection pool of one, reading while
    #   iter_labels holds its cursor deadlocks);
    # - the target is dropped once, before any upsert;
    # - the spool is private while it exists and gone afterwards.
    monkeypatch.setattr(rebuild_vdb.tempfile, "tempdir", str(tmp_path))
    graph = make_graph(nodes=[node("Alice"), node("Bob")])
    scan_open = False
    reads_during_scan = []
    real_get_nodes_batch = graph.get_nodes_batch.side_effect

    async def iter_labels(batch_size):
        nonlocal scan_open
        scan_open = True
        try:
            for label in ("Alice", "Bob"):
                yield [label]
        finally:
            scan_open = False

    async def get_nodes_batch(labels):
        reads_during_scan.append(scan_open)
        return real_get_nodes_batch(labels)

    graph.iter_labels = iter_labels
    graph.get_nodes_batch = AsyncMock(side_effect=get_nodes_batch)
    vdb = MockVDB()
    seen_modes = []
    real_upsert = vdb.upsert.side_effect

    async def upsert(payload):
        seen_modes.extend(
            path.stat().st_mode & 0o777
            for path in tmp_path.rglob("*")
            if path.is_file()
        )
        await real_upsert(payload)

    vdb.upsert.side_effect = upsert

    stats = await rebuild_entities_vdb(graph, vdb, {}, batch_size=1)

    assert stats["rebuilt"] == 2
    assert sorted(vdb.records) == sorted(
        compute_mdhash_id(name, prefix="ent-") for name in ("Alice", "Bob")
    )
    assert reads_during_scan == [False, False]
    assert vdb.call_order == ["drop", "upsert", "upsert"]
    if os.name != "nt":
        assert seen_modes and set(seen_modes) == {0o600}
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("edges", "vdb_pairs", "status", "counts"),
    [
        pytest.param([], [], "consistent", (0, 0), id="empty"),
        pytest.param(
            [edge("Alice", "Bob")],
            [("Alice", "Bob"), ("Carol", "Dave")],
            "inconsistent",
            (1, 2),
            id="reverse-only-extra-found-by-count",
        ),
        # Accepted limitation (README_REBUILD_VDB.md, *Consistency check*):
        # relation ids hash the sorted names without a delimiter, so these two
        # pairs share one id. Both probes hit it, but the counts differ.
        pytest.param(
            [edge("ab", "c"), edge("a", "bc")],
            [("ab", "c")],
            "inconsistent",
            (2, 1),
            id="ambiguous-relation-id",
        ),
    ],
)
async def test_check_relationship_verdict(edges, vdb_pairs, status, counts):
    relationships_vdb = MockVDB()
    for src, tgt in vdb_pairs:
        relationships_vdb.records[make_relation_vdb_ids(src, tgt)[0]] = {}

    report = await check_vdb_consistency(
        make_graph(edges=edges), MockVDB(), relationships_vdb
    )

    target = report["targets"]["relationships"]
    assert (target["status"], target["missing"]) == (status, 0)
    assert (target["source_count"], target["target_count"]) == counts
    assert report["consistent"] is (status == "consistent")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fault", "reason", "seeded", "status"),
    [
        ("get_by_ids", "unidentifiable_probe_record", True, "inconclusive"),
        ("short_probe", "incomplete_probe_response", True, "inconclusive"),
        # A failed strict read raises; without one a miss is unprovable.
        ("strict_read", "does not support strict point reads", True, "inconclusive"),
        ("count", "does not support exact persisted counts", True, "inconclusive"),
        # A miss found before the fault is a positive finding and stands.
        ("count", "does not support exact persisted counts", False, "inconsistent"),
    ],
    ids=["unidentifiable", "short-probe", "no-strict-read", "count", "miss-then-count"],
)
async def test_check_read_fault_is_never_consistent(fault, reason, seeded, status):
    entities = MockVDB()
    if seeded:
        entities.records[compute_mdhash_id("Alice", prefix="ent-")] = {}
    if fault == "get_by_ids":
        entities.get_by_ids_strict = AsyncMock(return_value=[{"content": "no id"}])
    elif fault == "short_probe":
        entities.get_by_ids_strict = AsyncMock(return_value=[])
    elif fault == "strict_read":
        entities.get_by_ids_strict = AsyncMock(
            side_effect=StorageCapabilityError(
                "MockVDB does not support strict point reads"
            )
        )
    else:
        entities.get_exact_count = AsyncMock(
            side_effect=StorageCapabilityError(
                "MockVDB does not support exact persisted counts"
            )
        )

    report = await check_vdb_consistency(
        make_graph(nodes=[node("Alice")]), entities, MockVDB()
    )

    target = report["targets"]["entities"]
    assert target["status"] == status
    assert reason in target["reason"]
    assert report["consistent"] is False


def test_inconclusive_report_does_not_recommend_a_rebuild(capsys):
    target = {
        "status": "inconclusive",
        "source_count": 3,
        "target_count": None,
        "missing": 0,
        "missing_examples": [],
        "skipped": 0,
        "reason": "no exact count",
    }
    report = {
        "targets": {"entities": target},
        "incompatible": {},
        "consistent": False,
        "graph_entities": 3,
        "graph_relations": 0,
        "missing_entities": 0,
        "missing_relations": 0,
        "missing_entity_names": [],
        "missing_relation_pairs": [],
    }

    rebuild_vdb.RebuildTool().print_check_report(report)

    out = capsys.readouterr().out
    assert "could not be verified" in out and "no exact count" in out
    assert "Inconsistencies detected" not in out


@pytest.mark.asyncio
async def test_check_reports_a_fresh_chunk_rebuild_consistent():
    # The check must skip exactly what the rebuild skips: a chunk without
    # content has no vector, and counting it would report every fresh rebuild
    # inconsistent forever.
    kv = RowKV({"c1": {"content": "hello"}, "c2": {"content": ""}, "c3": {}})
    chunks_vdb = MockVDB()
    stats = await rebuild_chunks_vdb(kv, chunks_vdb, batch_size=2)
    assert (stats["rebuilt"], stats["skipped"]) == (1, 2)
    assert list(chunks_vdb.records) == ["c1"]

    report = await check_vdb_consistency(
        make_graph(),
        MockVDB(),
        MockVDB(),
        text_chunks_kv=kv,
        chunks_vdb=chunks_vdb,
        batch_size=2,
    )

    target = report["targets"]["chunks"]
    assert (target["status"], target["skipped"]) == ("consistent", 2)
    assert (target["source_count"], target["target_count"]) == (1, 1)
    assert kv.page_sizes == [2, 2]
