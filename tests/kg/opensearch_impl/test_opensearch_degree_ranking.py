"""``get_knowledge_graph('*')`` must rank the whole graph, not two top-N lists.

Degree came from two ``terms`` aggregations on the edge index, one per endpoint
field, each capped at its own ``size``. An entity whose in-degree and out-degree
both fell outside their respective top-N was therefore absent from the ranking
entirely, however high its undirected degree was -- an ordinary shape for a
large graph, since the cutoff normally lands in the degree-1/degree-2 band.

Edge documents now carry ``endpoints``, a multi-valued keyword holding both
ids, so one aggregation yields one bucket per entity holding true undirected
degree. The aggregation stub below implements faithful ``terms`` semantics
(buckets ordered by ``doc_count``, only the top ``size`` returned) for BOTH
shapes from the same edge list, which is what lets these tests show the old
candidate set losing an entity the new one keeps.

See docs/design/OpenSearchDegreeRanking.md.
"""

from collections import Counter
from unittest.mock import AsyncMock

import pytest

pytest.importorskip(
    "opensearchpy",
    reason="opensearch-py is required for OpenSearch storage tests",
)

from opensearchpy.exceptions import OpenSearchException  # noqa: E402

from lightrag.kg.opensearch_impl import (  # noqa: E402
    _EDGE_ENDPOINTS_BACKFILL_SCRIPT,
    _EDGE_ENDPOINTS_FIELD,
    _EDGE_ENDPOINTS_META_FLAG,
    _EDGE_ID_CANONICAL_META_FLAG,
    OpenSearchGraphStorage,
    _edge_endpoints,
    _workspace_index_meta,
)


pytestmark = pytest.mark.offline


# The issue's minimal case. Every entity has undirected degree 2, so the label
# decides the single slot and "A" must win it. "A" is the one entity that holds
# neither a top-1 out-degree (that is Z, with 2) nor a top-1 in-degree (that is
# Y, with 2), so a union of two size-1 aggregations cannot see it at all.
_EDGES = [
    {"source_node_id": "Z", "target_node_id": "P"},
    {"source_node_id": "Z", "target_node_id": "Q"},
    {"source_node_id": "R", "target_node_id": "Y"},
    {"source_node_id": "S", "target_node_id": "Y"},
    {"source_node_id": "A", "target_node_id": "T"},
    {"source_node_id": "U", "target_node_id": "A"},
]


def _edge_search_side_effect(edges):
    """Answer the degree aggregation and the both-endpoints edge fetch.

    `terms` returns only the top `size` buckets, ordered by doc_count
    descending and then by key ascending, so a key that falls off the end is
    indistinguishable from one with no edges at all -- modelling that
    truncation faithfully is the whole point here.
    """

    def _top(counts, size):
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:size]
        return [{"key": key, "doc_count": count} for key, count in ranked]

    async def _search(index=None, body=None, **kwargs):
        aggs = (body or {}).get("aggs")
        if aggs:
            if "degrees" in aggs:
                spec = aggs["degrees"]["terms"]
                assert spec["field"] == _EDGE_ENDPOINTS_FIELD
                counts = Counter()
                for edge in edges:
                    for endpoint in _edge_endpoints(
                        edge["source_node_id"], edge["target_node_id"]
                    ):
                        counts[endpoint] += 1
                buckets = _top(counts, spec["size"])
                return {
                    "hits": {"hits": []},
                    "aggregations": {
                        "degrees": {
                            "buckets": buckets,
                            "doc_count_error_upper_bound": 0,
                        }
                    },
                }

            def _terms(name, field):
                counts = Counter(edge[field] for edge in edges)
                return {"buckets": _top(counts, aggs[name]["terms"]["size"])}

            return {
                "hits": {"hits": []},
                "aggregations": {
                    "src": _terms("src", "source_node_id"),
                    "tgt": _terms("tgt", "target_node_id"),
                },
            }

        must = body["query"]["bool"]["must"]
        sources = set(must[0]["terms"]["source_node_id"])
        targets = set(must[1]["terms"]["target_node_id"])
        return {
            "hits": {
                "hits": [
                    {"_source": edge, "sort": [i]}
                    for i, edge in enumerate(edges)
                    if edge["source_node_id"] in sources
                    and edge["target_node_id"] in targets
                ]
            }
        }

    return _search


def _mget_side_effect(real_ids):
    async def _mget(index=None, body=None, **kwargs):
        return {
            "docs": [
                {"_id": nid, "found": True, "_source": {"entity_type": "person"}}
                if nid in real_ids
                else {"_id": nid, "found": False}
                for nid in body["ids"]
            ]
        }

    return _mget


def _make_storage(*, endpoints_ready, edges=_EDGES, node_count=99):
    storage = OpenSearchGraphStorage.__new__(OpenSearchGraphStorage)
    storage.workspace = "test"
    storage.global_config = {"max_graph_nodes": 1000}
    storage._nodes_index = "test-nodes"
    storage._edges_index = "test-edges"
    storage._indices_ready = True
    storage._ppl_graphlookup_available = False
    storage._edge_endpoints_ready = endpoints_ready
    storage._refresh_graph_indices_if_dirty = AsyncMock(return_value=None)
    storage.client = AsyncMock()
    storage.client.search = AsyncMock(side_effect=_edge_search_side_effect(edges))
    # node_count > max_nodes so the wildcard view reports truncation and takes
    # the ranked path rather than collecting every node.
    storage.client.count = AsyncMock(return_value={"count": node_count})
    storage.client.mget = AsyncMock(
        side_effect=_mget_side_effect(
            {e["source_node_id"] for e in edges} | {e["target_node_id"] for e in edges}
        )
    )
    storage.client.create_pit = AsyncMock(return_value={"pit_id": "pit"})
    storage.client.delete_pit = AsyncMock()
    return storage


@pytest.mark.asyncio
async def test_wildcard_ranking_sees_an_entity_outside_both_top_n():
    """One slot, three entities tied at undirected degree 2, "A" sorts first.

    "A" reaches the sort only because a single aggregation over `endpoints`
    buckets it once with its true degree. That aggregation is the only one
    sent, and it over-fetches per shard: without `shard_size` above `size` each
    shard of a multi-shard index reports only its own top `size`.
    """
    storage = _make_storage(endpoints_ready=True)

    result = await storage.get_knowledge_graph("*", max_depth=1, max_nodes=1)

    assert [node.id for node in result.nodes] == ["A"]
    assert result.is_truncated is True
    agg_bodies = [
        call.kwargs["body"]
        for call in storage.client.search.await_args_list
        if "aggs" in (call.kwargs.get("body") or {})
    ]
    assert [list(body["aggs"]) for body in agg_bodies] == [["degrees"]]
    terms = agg_bodies[0]["aggs"]["degrees"]["terms"]
    assert terms["shard_size"] > terms["size"]


@pytest.mark.asyncio
async def test_legacy_union_omits_what_the_endpoints_aggregation_ranks():
    """The defect itself, at the candidate budget the issue describes.

    Asking for one candidate, the union of two size-1 aggregations returns the
    top out-degree and the top in-degree and never sees "A"; one aggregation
    over `endpoints` returns "A" with its true undirected degree. Pinning both
    keeps the fallback from being mistaken for the fix.
    """
    legacy = _make_storage(endpoints_ready=False)
    modern = _make_storage(endpoints_ready=True)

    legacy_degrees = await legacy._degree_map_from_edge_index(1)
    modern_degrees = await modern._degree_map_from_edge_index(1)

    assert "A" not in legacy_degrees
    assert modern_degrees == {"A": 2}


@pytest.mark.asyncio
async def test_popular_labels_ranks_from_undirected_degree():
    """`get_popular_labels` ranked from the same two truncated aggregations and
    gets the same complete candidate set."""
    storage = _make_storage(endpoints_ready=True)
    storage._collect_isolated_labels = AsyncMock(return_value=[])

    labels = await storage.get_popular_labels(limit=3)

    # Every entity ties at degree 2 except the leaves, so the label orders them.
    assert labels == ["A", "Y", "Z"]


@pytest.mark.asyncio
async def test_residual_shard_error_is_reported_once(lightrag_log_records):
    """A non-zero error bound means the degrees themselves are still
    approximate. The operator is told, but once per process: on a multi-shard
    index the bound is non-zero on every call."""
    storage = _make_storage(endpoints_ready=True)
    storage.client.search = AsyncMock(
        return_value={
            "hits": {"hits": []},
            "aggregations": {
                "degrees": {
                    "buckets": [{"key": "A", "doc_count": 2}],
                    "doc_count_error_upper_bound": 7,
                }
            },
        }
    )

    assert await storage._degree_map_from_edge_index(10) == {"A": 2}
    assert await storage._degree_map_from_edge_index(10) == {"A": 2}

    reports = [
        record.getMessage()
        for record in lightrag_log_records
        if "doc_count_error_upper_bound" in record.getMessage()
    ]
    assert len(reports) == 1
    assert "doc_count_error_upper_bound=7" in reports[0]


@pytest.mark.asyncio
async def test_created_edges_index_maps_endpoints_and_stamps_the_flag():
    """Pinned on the request the storage sends, not on its source text.

    Two properties of a freshly created edges index, both of which a later
    reformatting of the literal must not be able to break:

    `endpoints` is mapped `keyword` explicitly, because the index is
    `dynamic: true` and a dynamically mapped string array becomes `text` with a
    `.keyword` subfield, which cannot be aggregated under the bare field name.

    The readiness flag is in the mapping `_meta`, so an index that can never
    hold a document without the field says so durably instead of leaving the
    next startup to recount.
    """
    storage = OpenSearchGraphStorage.__new__(OpenSearchGraphStorage)
    storage.workspace = "test"
    storage.final_namespace = "test_graph"
    storage._nodes_index = "test-nodes"
    storage._edges_index = "test-edges"
    storage._edge_endpoints_ready = False
    storage.client = AsyncMock()
    storage.client.indices.exists = AsyncMock(return_value=False)
    # The workspace claim that follows creation reads the marker back.
    marker = _workspace_index_meta("test", "test_graph")
    storage.client.indices.get_mapping = AsyncMock(
        side_effect=lambda index: {index: {"mappings": {"_meta": marker}}}
    )

    await storage._create_indices_if_not_exist()

    bodies = {
        call.kwargs["index"]: call.kwargs["body"]
        for call in storage.client.indices.create.await_args_list
    }
    mappings = bodies["test-edges"]["mappings"]

    assert mappings["properties"][_EDGE_ENDPOINTS_FIELD] == {"type": "keyword"}
    # Alongside the workspace marker, not instead of it: `_meta` is one dict.
    assert mappings["_meta"] == {
        **marker,
        _EDGE_ENDPOINTS_META_FLAG: True,
    }
    assert storage._edge_endpoints_ready is True


# -- backfill --------------------------------------------------------------


def _count(n, *, failed=0):
    """A `_count` response; `failed` shards make it a partial answer."""
    return {
        "count": n,
        "_shards": {"total": 2, "successful": 2 - failed, "failed": failed},
    }


def _counter(*, probe_missing=0, backfill_counts=()):
    """Answer both count shapes from one stub.

    The coverage probe and the backfill's own count run the same query against
    the same client; `terminate_after` is what tells them apart, and it is
    capped at 1 because the probe only ever asks a boolean.
    """
    remaining = list(backfill_counts)

    async def count(*, index=None, body=None, **kwargs):
        if kwargs.get("terminate_after"):
            return _count(min(probe_missing, 1))
        return _count(remaining.pop(0))

    return AsyncMock(side_effect=count)


def _migration_storage(*, flagged=False, missing_after_flag=0, backfill_counts=()):
    storage = OpenSearchGraphStorage.__new__(OpenSearchGraphStorage)
    storage.workspace = "test"
    storage._edges_index = "test-edges"
    storage._edge_endpoints_mapped = False
    storage._edge_endpoints_ready = False
    storage.client = AsyncMock()
    storage.client.indices.exists = AsyncMock(return_value=True)
    properties = {_EDGE_ENDPOINTS_FIELD: {"type": "keyword"}} if flagged else {}
    # A real flagged index also carries the canonical-edge-id flag, so the
    # re-stamp on the dirty path has something to preserve.
    meta = (
        {
            _EDGE_ENDPOINTS_META_FLAG: True,
            _EDGE_ID_CANONICAL_META_FLAG: True,
        }
        if flagged
        else {}
    )
    storage.client.indices.get_mapping = AsyncMock(
        return_value={
            "test-edges": {"mappings": {"properties": properties, "_meta": meta}}
        }
    )
    if flagged:
        storage.client.count = _counter(
            probe_missing=missing_after_flag, backfill_counts=backfill_counts
        )
    return storage


@pytest.mark.asyncio
async def test_backfill_lands_mapping_values_and_flag():
    storage = _migration_storage()
    storage.client.count = AsyncMock(side_effect=[_count(12), _count(0)])

    await storage._ensure_edge_endpoints_ready()

    put_bodies = [
        call.kwargs["body"]
        for call in storage.client.indices.put_mapping.await_args_list
    ]
    assert {"properties": {_EDGE_ENDPOINTS_FIELD: {"type": "keyword"}}} in put_bodies
    assert {"_meta": {_EDGE_ENDPOINTS_META_FLAG: True}} in put_bodies
    storage.client.update_by_query.assert_awaited_once()
    # The backfill touches only the documents the readiness count looks for,
    # and tolerates a concurrent writer (whose own document carries the field).
    backfill = storage.client.update_by_query.await_args.kwargs
    assert backfill["body"]["query"] == storage._edge_missing_endpoints_query()
    assert backfill["body"]["script"]["source"] == _EDGE_ENDPOINTS_BACKFILL_SCRIPT
    assert backfill["conflicts"] == "proceed"
    assert storage._edge_endpoints_ready is True
    assert storage._edge_endpoints_mapped is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "recount",
    [
        pytest.param(_count(3), id="docs-remain"),
        # `_count` answers 200 with the shards that did respond: a zero over
        # part of the index is not evidence that nothing is missing.
        pytest.param(_count(0, failed=1), id="zero-from-partial-shards"),
    ],
)
async def test_backfill_leaves_flag_unset_when_not_confirmed_complete(recount):
    """The flag is the promise the aggregation relies on. A backfill that is
    not confirmed complete must keep the legacy path rather than rank from an
    incomplete field."""
    storage = _migration_storage()
    storage.client.count = AsyncMock(side_effect=[_count(12), recount])

    await storage._ensure_edge_endpoints_ready()

    assert storage._edge_endpoints_ready is False
    put_bodies = [
        call.kwargs["body"]
        for call in storage.client.indices.put_mapping.await_args_list
    ]
    assert {"_meta": {_EDGE_ENDPOINTS_META_FLAG: True}} not in put_bodies


@pytest.mark.asyncio
async def test_completed_backfill_costs_one_bounded_probe():
    """On a flagged, clean index the coverage probe still runs, but the
    backfill and the _meta write it guards do not. The probe asks a boolean,
    so it must stop at the first hit instead of counting a whole backlog."""
    storage = _migration_storage(flagged=True)

    await storage._ensure_edge_endpoints_ready()

    assert storage._edge_endpoints_ready is True
    storage.client.count.assert_awaited_once()
    probe = storage.client.count.await_args.kwargs
    assert probe["terminate_after"] == 1
    assert probe["body"]["query"] == storage._edge_missing_endpoints_query()
    storage.client.update_by_query.assert_not_awaited()
    storage.client.indices.put_mapping.assert_not_awaited()


@pytest.mark.asyncio
async def test_flagged_index_with_missing_docs_is_backfilled_again():
    """Nothing fences writes against an old-version process, so a rolling
    deploy can index an edge without `endpoints` after the flag is stamped.
    Trusting the flag alone would leave that edge outside the aggregation
    permanently."""
    storage = _migration_storage(
        flagged=True, missing_after_flag=1, backfill_counts=(1, 0)
    )

    await storage._ensure_edge_endpoints_ready()

    storage.client.update_by_query.assert_awaited_once()
    assert storage._edge_endpoints_ready is True
    # The re-stamp must not clobber the canonical-edge-id flag sharing _meta;
    # losing it would re-trigger that whole migration on every startup.
    restamped = [
        call.kwargs["body"]["_meta"]
        for call in storage.client.indices.put_mapping.await_args_list
        if "_meta" in call.kwargs["body"]
    ]
    assert restamped == [
        {_EDGE_ENDPOINTS_META_FLAG: True, _EDGE_ID_CANONICAL_META_FLAG: True}
    ]


@pytest.mark.asyncio
async def test_flagged_index_that_cannot_be_repaired_keeps_the_legacy_ranking():
    """A backfill that does not finish must not leave the ranking claiming an
    exactness the field no longer has."""
    storage = _migration_storage(
        flagged=True, missing_after_flag=1, backfill_counts=(5, 2)
    )

    await storage._ensure_edge_endpoints_ready()

    assert storage._edge_endpoints_ready is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(OpenSearchException("rejected"), id="request-fails"),
        pytest.param(_count(0, failed=1), id="zero-from-partial-shards"),
    ],
)
async def test_unverifiable_coverage_never_trusts_the_flag(answer):
    """ "Cannot verify" must not be treated as "verified clean": a flagged
    index whose coverage cannot be read (the request fails, or some shards do
    not answer) is not marked ready on the flag alone. It degrades to the
    legacy ranking like every other failure in this method."""
    storage = _migration_storage(flagged=True)
    storage.client.count = AsyncMock(side_effect=[answer, answer])

    await storage._ensure_edge_endpoints_ready()

    assert storage._edge_endpoints_ready is False
    storage.client.update_by_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_keyword_mapping_never_becomes_ready_or_written():
    """A write that reached a `dynamic: true` index before the mapping did
    leaves `endpoints` mapped as `text`, which cannot be aggregated or changed
    in place. Such an index must stay on the legacy ranking -- marking it ready
    would make every ranking request fail -- and a process that has not
    confirmed the keyword mapping must not emit the field at all, or a
    transient mapping failure would create exactly that field."""
    storage = _migration_storage(flagged=True)
    storage.client.indices.get_mapping.return_value["test-edges"]["mappings"][
        "properties"
    ][_EDGE_ENDPOINTS_FIELD] = {"type": "text"}

    await storage._ensure_edge_endpoints_ready()

    assert storage._edge_endpoints_ready is False
    storage.client.count.assert_not_awaited()
    storage.client.indices.put_mapping.assert_not_awaited()
    # A payload read from another edge carries that edge's value: it is
    # dropped, not copied, while the mapping is unconfirmed...
    stale = {"weight": 1.0, _EDGE_ENDPOINTS_FIELD: ["X", "Y"]}
    assert storage._edge_document("A", "B", stale) == {
        "weight": 1.0,
        "source_node_id": "A",
        "target_node_id": "B",
    }
    # ...and replaced by the ids being written once it is confirmed.
    storage._edge_endpoints_mapped = True
    assert storage._edge_document("A", "B", stale)[_EDGE_ENDPOINTS_FIELD] == ["A", "B"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "recounts, backfills",
    [
        pytest.param([0], 0, id="clean-index-is-restamped"),
        pytest.param([1, 0], 1, id="dirty-index-is-repaired"),
    ],
)
async def test_probe_failure_falls_through_to_the_backfill_count(recounts, backfills):
    """A transient probe failure must not wait for the next startup: the
    backfill's own count settles what the probe could not, re-stamping a clean
    index and repairing one a rolling deploy dirtied."""
    storage = _migration_storage(flagged=True)
    answers = iter(recounts)

    async def count(*, index=None, body=None, **kwargs):
        if kwargs.get("terminate_after"):
            raise OpenSearchException("transient")
        return _count(next(answers))

    storage.client.count = AsyncMock(side_effect=count)

    await storage._ensure_edge_endpoints_ready()

    assert storage.client.update_by_query.await_count == backfills
    assert storage._edge_endpoints_ready is True
    assert list(answers) == []


@pytest.mark.asyncio
async def test_backfill_failure_degrades_instead_of_failing_startup():
    """The legacy aggregations are exactly what shipped before, so a cluster
    that cannot complete the backfill keeps serving them rather than refusing
    to start."""
    storage = _migration_storage()
    storage.client.count = AsyncMock(side_effect=OpenSearchException("boom"))

    await storage._ensure_edge_endpoints_ready()

    assert storage._edge_endpoints_ready is False
