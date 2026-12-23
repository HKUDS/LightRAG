"""Offline unit tests for the pure graph-migration helpers.

Covers the Phase 1 (AGE -> PGTable) migration invariants:
canonical ordering parity with PGTableGraphStorage (Python min/max, incl.
non-ASCII), fail-closed detection of reciprocal directed edges and duplicate
node ids, the parallel-edge backstop, derived written-node sets for
compensation, and source-driven verification.
"""

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lightrag.tools.migrate_graph_storage import (
    MigrationDataError,
    MigrationPreconditionError,
    MigrationWriteError,
    VerificationReport,
    _check_resolved_side_workspaces,
    _check_resolved_workspace,
    _precheck_neo4j_workspace,
    _precheck_requested_workspace,
    canonicalize_edge,
    compensate_partial_migration,
    count_parallel_edges,
    derive_written_node_ids,
    detect_duplicate_node_ids,
    detect_self_loop_edges,
    detect_reciprocal_pairs,
    find_non_jsonb_representable,
    dry_run_migration,
    edge_properties,
    main,
    migrate_graph,
    payloads_equal,
    sort_directed_edges,
    target_slice_is_empty,
    verify_source_side,
)

pytestmark = pytest.mark.offline


_UNSET = object()  # distinguishes "return None" from "not configured"


def _edge(source, target, **props):
    """AGE-shaped enumerated edge: properties merged with source/target."""
    return {**props, "source": source, "target": target}


# ---------------------------------------------------------------------------
# canonicalize_edge — must match PGTable's Python min/max exactly
# ---------------------------------------------------------------------------


class TestCanonicalizeEdge:
    def test_non_ascii_code_point_order(self):
        # The collation trap: PostgreSQL LEAST/GREATEST under e.g. en_US.utf8
        # would order some of these pairs differently than Python code points.
        # The tool must reproduce Python min/max bit-for-bit.
        assert canonicalize_edge("한국", "일본") == (
            min("한국", "일본"),
            max("한국", "일본"),
        )
        assert canonicalize_edge("Über", "Uber") == ("Uber", "Über")
        assert canonicalize_edge("é", "z") == ("z", "é")  # é (U+00E9) > z (U+007A)


# ---------------------------------------------------------------------------
# payloads_equal — shared type-strict comparison rule
# ---------------------------------------------------------------------------


class TestPayloadsEqual:
    def test_type_strict_scalars(self):
        # dict == would pass all three of these; the shared rule must not.
        assert not payloads_equal(True, 1)
        assert not payloads_equal(1, 1.0)
        assert not payloads_equal("1", 1)
        assert payloads_equal(1, 1)
        assert payloads_equal(True, True)
        assert payloads_equal(None, None)

    def test_nested_structures(self):
        a = {"meta": {"weight": 1.0, "tags": ["x", "y"]}, "n": 2}
        b = {"n": 2, "meta": {"tags": ["x", "y"], "weight": 1.0}}
        assert payloads_equal(a, b)
        assert not payloads_equal(
            a, {"meta": {"weight": 1, "tags": ["x", "y"]}, "n": 2}
        )
        assert not payloads_equal({"tags": ["x"]}, {"tags": ["x", "y"]})

    def test_nan_never_equal(self):
        # Safe-direction false positive, documented in the module.
        assert not payloads_equal(float("nan"), float("nan"))

    def test_tuple_wrapper_cannot_defeat_type_gate(self):
        # Regression: tuples previously fell through to leaf ==, so a tuple
        # wrapper defeated the whole recursive type gate, nested dicts
        # included. Tuples must recurse like lists.
        assert not payloads_equal(({"x": True},), ({"x": 1},))
        assert not payloads_equal((True,), (1,))
        assert payloads_equal(({"x": 1},), ({"x": 1},))

    def test_unknown_types_fail_closed(self):
        # Non-JSON types never reach leaf ==: their __eq__ may coerce
        # ({True} == {1} is True), so they compare unequal unconditionally.
        assert not payloads_equal({True}, {1})
        assert not payloads_equal({1}, {1})


# ---------------------------------------------------------------------------
# count_parallel_edges — backstop for the AGE ordered-pair invariant
# ---------------------------------------------------------------------------


class TestCountParallelEdges:
    def test_backstop_fires_on_parallel_rows(self):
        # Two rows for the SAME ordered pair with different payloads (identical
        # rows would already have collapsed under the AGE query's DISTINCT).
        edges = [
            _edge("a", "b", w=1),
            _edge("a", "b", w=2),
            _edge("x", "y", w=1),
        ]
        counts = count_parallel_edges(edges)
        assert counts[("a", "b")] == 2
        assert counts[("x", "y")] == 1
        violations = {k: c for k, c in counts.items() if c > 1}
        assert violations == {("a", "b"): 2}

    def test_reciprocal_pair_is_not_a_violation(self):
        # a->b plus b->a share a canonical key but are DISTINCT ordered pairs;
        # they belong to detect_reciprocal_pairs, not this backstop.
        edges = [_edge("a", "b", w=1), _edge("b", "a", w=2)]
        counts = count_parallel_edges(edges)
        assert counts == {("a", "b"): 1, ("b", "a"): 1}
        assert not any(c > 1 for c in counts.values())


# ---------------------------------------------------------------------------
# derive_written_node_ids — compensation set under the empty-target invariant
# ---------------------------------------------------------------------------


class TestDeriveWrittenNodeIds:
    def test_includes_auto_created_endpoints(self):
        # upsert_edges_batch silently auto-creates missing endpoints; ids never
        # present in the migrated node list must still be in the written set.
        migrated = ["a", "b"]
        edges = [_edge("a", "b"), _edge("b", "ghost"), _edge("phantom", "phantom")]
        written = derive_written_node_ids(migrated, edges)
        assert written == {"a", "b", "ghost", "phantom"}


# ---------------------------------------------------------------------------
# sort_directed_edges — determinism (AC-c)
# ---------------------------------------------------------------------------


class TestSortDirectedEdges:
    def test_deterministic_across_enumeration_orders(self):
        edges = [
            _edge("b", "c", w=2),
            _edge("a", "b", w=1),
            _edge("a", "b", w=0),  # parallel row: tiebreaker keeps order total
            _edge("한국", "일본", w=3),
        ]
        import random

        shuffled = list(edges)
        random.Random(42).shuffle(shuffled)
        assert sort_directed_edges(edges) == sort_directed_edges(shuffled)

    def test_sorted_by_source_then_target(self):
        edges = [_edge("b", "a"), _edge("a", "z"), _edge("a", "b")]
        ordered = sort_directed_edges(edges)
        assert [(e["source"], e["target"]) for e in ordered] == [
            ("a", "b"),
            ("a", "z"),
            ("b", "a"),
        ]


# ---------------------------------------------------------------------------
# verify_source_side — source-driven comparison
# ---------------------------------------------------------------------------


class TestVerifySourceSide:
    def _clean_migration(self):
        # Source: AGE-shaped, one directed row per pair. A reciprocal — even
        # with identical payloads — is refused now, so a "clean" source has
        # none: collapsing one would change degree on the way into the target.
        source_nodes: list[dict[str, Any]] = [
            {"id": "a", "entity_id": "a", "entity_type": "person"},
            {"id": "b", "entity_id": "b", "entity_type": "place"},
            {"id": "c", "entity_id": "c", "entity_type": "thing"},
        ]
        source_edges = [
            _edge("a", "b", weight=1.0),
            _edge("c", "a", weight=2.0),
        ]
        # Target: canonicalized, each undirected edge once.
        target_nodes = [dict(n) for n in source_nodes]
        target_edges = [
            _edge("a", "b", weight=1.0),
            _edge("a", "c", weight=2.0),
        ]
        return source_nodes, source_edges, target_nodes, target_edges

    def test_clean_migration_ok(self):
        report = verify_source_side(*self._clean_migration())
        assert isinstance(report, VerificationReport)
        assert report.ok

    def test_missing_node_and_edge(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        report = verify_source_side(
            source_nodes, source_edges, target_nodes[:-1], target_edges[:-1]
        )
        assert not report.ok
        assert report.missing_node_ids == ["c"]
        assert report.missing_edges == [("a", "c")]

    def test_unexpected_target_rows(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        target_nodes = target_nodes + [{"id": "stray", "entity_id": "stray"}]
        target_edges = target_edges + [_edge("a", "stray", w=9)]
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert report.unexpected_node_ids == ["stray"]
        assert report.unexpected_edges == [("a", "stray")]

    def test_edge_property_mismatch(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        target_edges[0] = _edge("a", "b", weight=99.0)
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert len(report.edge_property_mismatches) == 1
        key, src_props, tgt_props = report.edge_property_mismatches[0]
        assert key == ("a", "b")
        assert src_props == {"weight": 1.0}
        assert tgt_props == {"weight": 99.0}

    def test_node_property_mismatch(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        target_nodes[0] = {"id": "a", "entity_id": "a", "entity_type": "MUTATED"}
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert report.node_property_mismatches == [
            (
                "a",
                {"entity_id": "a", "entity_type": "person"},
                {"entity_id": "a", "entity_type": "MUTATED"},
            )
        ]

    def test_parallel_source_rows_fail_verification_in_both_orders(self):
        # Regression: parallel source rows [a->b w=1, a->b w=2] against a
        # target holding only w=2 previously yielded ok=True in one
        # enumeration order and ok=False in the other. Verify must run the
        # backstop itself and fail closed in BOTH orders.
        source_nodes = [
            {"id": "a", "entity_id": "a"},
            {"id": "b", "entity_id": "b"},
        ]
        target_nodes = [dict(n) for n in source_nodes]
        target_edges = [_edge("a", "b", weight=2)]
        parallel = [_edge("a", "b", weight=1), _edge("a", "b", weight=2)]
        for source_edges in (parallel, list(reversed(parallel))):
            report = verify_source_side(
                source_nodes, source_edges, target_nodes, target_edges
            )
            assert not report.ok
            assert report.source_parallel_violations == {("a", "b"): 2}

    def test_report_deterministic_across_enumeration_orders(self):
        # The full report (every field, not just ok) must be independent of
        # the source enumeration order, including on invariant-violating
        # input where last-write-wins map construction could otherwise vary.
        source_nodes = [
            {"id": "a", "entity_id": "a"},
            {"id": "b", "entity_id": "b"},
            {"id": "c", "entity_id": "c"},
        ]
        source_edges = [
            _edge("a", "b", weight=1),
            _edge("a", "b", weight=2),  # parallel violation
            _edge("b", "c", weight=3),
            _edge("c", "b", weight=4),  # divergent reciprocal
        ]
        target_nodes = [dict(n) for n in source_nodes]
        target_edges = [_edge("a", "b", weight=2), _edge("b", "c", weight=3)]
        report_fwd = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        report_rev = verify_source_side(
            list(reversed(source_nodes)),
            list(reversed(source_edges)),
            list(reversed(target_nodes)),
            list(reversed(target_edges)),
        )
        assert report_fwd == report_rev
        assert not report_fwd.ok

    def test_type_strict_node_property_mismatch(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        source_nodes[0]["flag"] = True
        target_nodes[0]["flag"] = 1  # dict == would coerce; must be flagged
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert [m[0] for m in report.node_property_mismatches] == ["a"]

    def test_type_strict_edge_property_mismatch(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        target_edges[1] = _edge("a", "c", weight=2)  # source has 2.0
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert [m[0] for m in report.edge_property_mismatches] == [("a", "c")]

    def test_duplicate_node_id_reported_even_with_equal_payload(self):
        # Verify runs the SAME detectors as the plan phase, so a duplicate id
        # fails it whether or not the payloads agree — per-id maps are
        # last-write-wins on both sides, so only the raw enumeration can show
        # that two source rows became one.
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        source_nodes = source_nodes + [dict(source_nodes[0])]  # byte-equal duplicate
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert report.source_duplicate_node_ids == ["a"]

    def test_reciprocal_reported_even_with_equal_payload(self):
        source_nodes, source_edges, target_nodes, target_edges = self._clean_migration()
        source_edges = source_edges + [_edge("b", "a", weight=1.0)]  # equal reciprocal
        report = verify_source_side(
            source_nodes, source_edges, target_nodes, target_edges
        )
        assert not report.ok
        assert report.source_reciprocal_pairs == [("a", "b")]


# ---------------------------------------------------------------------------
# End-to-end determinism of the pure pipeline (AC-c)
# ---------------------------------------------------------------------------


class TestDeterministicPipeline:
    def test_canonical_write_set_identical_across_two_runs(self):
        # AC-c second half: two runs over differently enumerated source reads
        # produce identical canonical write sets. This exercises the ordering
        # pipeline only — the fail-closed gates (reciprocals, duplicates,
        # parallel rows) are the callers' job and are covered separately, so
        # this input deliberately includes a reciprocal pair to prove that
        # canonicalization itself is enumeration-order independent.
        run_a = [
            _edge("b", "a", weight=1.0),
            _edge("a", "b", weight=1.0),
            _edge('He said "hi"', "O'Brien", rel="quote"),
            _edge("한국", "일본", rel="이웃"),
            _edge("loop", "loop", rel="self"),
        ]
        run_b = list(reversed(run_a))

        def pipeline(directed_edges):
            assert not any(c > 1 for c in count_parallel_edges(directed_edges).values())
            ordered = sort_directed_edges(directed_edges)
            return [
                (
                    *canonicalize_edge(e["source"], e["target"]),
                    tuple(sorted(edge_properties(e).items())),
                )
                for e in ordered
            ]

        assert pipeline(run_a) == pipeline(run_b)

    def test_edge_properties_strips_only_endpoints(self):
        e = _edge("a", "b", source_id="chunk-1", weight=1)
        assert edge_properties(e) == {"source_id": "chunk-1", "weight": 1}


# ---------------------------------------------------------------------------
# Async orchestration — fakes standing in for the storage backends
# ---------------------------------------------------------------------------


class _FakeAGESource:
    """AGE-shaped source: returns whatever node/edge dicts it was seeded with."""

    def __init__(self, nodes, edges, workspace=""):
        self._nodes = nodes
        self._edges = edges
        # Real graph storages carry the workspace they resolved to; the tool
        # cross-checks it against --workspace before doing anything
        # destructive, so the fake must carry one too.
        self.workspace = workspace
        self.finalized = False

    async def initialize(self):
        pass

    async def finalize(self):
        self.finalized = True

    async def get_all_nodes(self):
        return [dict(n) for n in self._nodes]

    async def get_all_edges(self):
        return [dict(e) for e in self._edges]


class PGGraphStorage(_FakeAGESource):
    """Named to satisfy the class-name allowlist; behavior is the fake's."""


class NetworkXStorage(_FakeAGESource):
    """Named for the class-name workspace rules; behavior is the fake's."""


class Neo4JStorage(_FakeAGESource):
    """Named for the class-name workspace rules; behavior is the fake's."""


class PGTableGraphStorage:
    """Fake target mirroring the pgtable contracts the tool relies on:

    - upsert_edges_batch canonicalizes via Python min/max and silently
      auto-creates missing endpoints as stub nodes (returns None);
    - remove_* mirror DELETE ... = ANY: absent ids are silent no-ops;
    - get_all_* merge ids into the dicts ("id" / "source"+"target");
    - is_empty records the call and returns None. Real graph storages do
      not have this attribute AT ALL (the None-returning stub in base.py is
      BaseKVStorage's; BaseGraphStorage defines nothing like it) — the fake
      carries one purely as a never-call tripwire so AC-a can assert the
      gate never even attempts it.

    ``foreign_nodes`` stands in for another workspace slice: the real
    remove_* are workspace-scoped, so compensation must leave it untouched.
    """

    def __init__(
        self,
        seed_nodes=None,
        foreign_nodes=None,
        fail_edge_batch_after=None,
        drop_result=_UNSET,
        workspace="",
    ):
        # drop_result: force drop() to report a failure the way the real
        # backend does (a returned {"status": "error"} dict, not an exception).
        self.drop_result = drop_result
        self.workspace = workspace
        self.nodes: dict[str, dict[str, Any]] = dict(seed_nodes or {})
        self.edges: dict[tuple[str, str], dict[str, Any]] = {}
        self.foreign_nodes: dict[str, dict[str, Any]] = dict(foreign_nodes or {})
        self.calls: list[str] = []
        self.remove_edges_args = None
        self.remove_nodes_args = None
        self.is_empty_called = False
        self.fail_edge_batch_after = fail_edge_batch_after
        self.finalized = False

    async def initialize(self):
        pass

    async def finalize(self):
        self.finalized = True

    async def is_empty(self):
        self.is_empty_called = True  # tripwire: real graph storages lack this

    async def get_all_nodes(self):
        self.calls.append("get_all_nodes")
        return sorted(
            ({**props, "id": nid} for nid, props in self.nodes.items()),
            key=lambda n: n["id"],
        )

    async def get_all_edges(self):
        self.calls.append("get_all_edges")
        return [
            {**props, "source": src, "target": tgt}
            for (src, tgt), props in sorted(self.edges.items())
        ]

    async def upsert_nodes_batch(self, nodes):
        self.calls.append("upsert_nodes_batch")
        for node_id, props in nodes:
            assert "entity_id" in props
            self.nodes[node_id] = {**self.nodes.get(node_id, {}), **props}

    async def upsert_edges_batch(self, edges):
        self.calls.append("upsert_edges_batch")
        for i, (src, tgt, props) in enumerate(edges):
            if (
                self.fail_edge_batch_after is not None
                and i >= self.fail_edge_batch_after
            ):
                raise RuntimeError("injected edge-batch failure")
            key = (min(src, tgt), max(src, tgt))
            for nid in key:
                # Silent endpoint auto-creation (CTE ON CONFLICT DO NOTHING).
                self.nodes.setdefault(nid, {"entity_id": nid})
            self.edges[key] = dict(props)

    async def remove_edges(self, edges):
        self.calls.append("remove_edges")
        self.remove_edges_args = list(edges)
        for src, tgt in edges:
            self.edges.pop((min(src, tgt), max(src, tgt)), None)  # absent: no-op

    async def remove_nodes(self, nodes):
        self.calls.append("remove_nodes")
        self.remove_nodes_args = list(nodes)
        for nid in nodes:
            self.nodes.pop(nid, None)  # absent: no-op

    async def index_done_callback(self):
        # Mirrors pgtable_impl: PostgreSQL writes are immediately durable, so
        # the commit is a no-op returning None (only False means "declined").
        return None

    async def drop(self):
        self.calls.append("drop")
        # Mirrors the real contract: PGTableGraphStorage.drop() reports failure
        # by RETURNING {"status": "error", ...} rather than raising, so a fake
        # that returned None (or always succeeded) would hide an unchecked
        # return value in the caller.
        if self.drop_result is not _UNSET:
            return self.drop_result
        self.nodes.clear()
        self.edges.clear()
        return {"status": "success", "message": "data dropped"}


def _source(nodes=None, edges=None):
    node_dicts = [
        {"id": nid, "entity_id": nid, "entity_type": "thing"} for nid in (nodes or [])
    ]
    return PGGraphStorage(node_dicts, edges or [])


class TestSourceNodeIdentity:
    """A real AGE graph can hold a vertex with no properties (`CREATE (n:base)`),
    which enumerates as {"id": None}. That must be refused, not crashed on."""

    async def test_node_without_identity_is_refused_before_any_write(self):
        target = PGTableGraphStorage()
        source = PGGraphStorage([{"id": None}], [])
        with pytest.raises(MigrationDataError, match="non-string id"):
            await migrate_graph(source, target)
        assert target.calls.count("upsert_nodes_batch") == 0

    async def test_mixed_valid_and_identityless_raises_data_error_not_typeerror(self):
        # Regression: identity used to be checked after the duplicate scan and
        # the deterministic sort, so a None id blew up with
        # "TypeError: '<' not supported between instances of 'NoneType' and
        # 'str'" — a crash where the operator needed a diagnosis.
        target = PGTableGraphStorage()
        source = PGGraphStorage(
            [{"id": "alice", "entity_id": "alice"}, {"id": None}], []
        )
        with pytest.raises(MigrationDataError):
            await migrate_graph(source, target)

    async def test_entity_id_disagreeing_with_id_is_refused(self):
        target = PGTableGraphStorage()
        source = PGGraphStorage([{"id": "a", "entity_id": "b"}], [])
        with pytest.raises(MigrationDataError, match="disagrees"):
            await migrate_graph(source, target)

    async def test_force_mode_refuses_identityless_node_before_dropping(self):
        target = PGTableGraphStorage(seed_nodes={"pre": {"entity_id": "pre"}})
        source = PGGraphStorage([{"id": None}], [])
        with pytest.raises(MigrationDataError):
            await migrate_graph(source, target, force_empty_target=True)
        assert "drop" not in target.calls
        assert target.calls.count("upsert_nodes_batch") == 0
        assert target.nodes == {"pre": {"entity_id": "pre"}}


class TestDetectSelfLoopEdges:
    """The migration tool refuses a source graph that contains a self-loop.

    ``BaseGraphStorage.node_degree`` states a graph must not hold one, so the
    source is invariant-violating. Neither alternative to refusing is safe:
    carrying it across propagates the violation, and DROPPING it orphans the
    relation's ``relationships_vdb`` row -- this tool migrates the graph only,
    and ``adelete_by_relation`` 404s once the graph edge is gone, so the row
    becomes unreachable through every public API. Refusing keeps the cleanup
    possible at the source, where the graph edge still exists.
    """

    def test_reports_every_offender_sorted_and_deduped(self):
        """The message names what the operator has to clean up, so the list
        must be complete and stable."""
        edges = [
            {"source": "z", "target": "z"},
            {"source": "a", "target": "a"},
            {"source": "z", "target": "z"},
        ]

        assert detect_self_loop_edges(edges) == ["a", "z"]

    def test_reciprocals_are_not_self_loops(self):
        """Only ``src == tgt``: a reciprocal pair is a different refusal, and
        folding it in here would hide what detect_reciprocal_pairs reports."""
        edges = [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}]

        assert detect_self_loop_edges(edges) == []
        assert detect_reciprocal_pairs(edges) == [("a", "b")]


class TestCardinalityPreservingPolicy:
    """Reciprocals and duplicates are refused regardless of payload equality:
    collapsing them preserves payloads but changes degree and cardinality."""

    async def test_equal_reciprocal_edges_are_refused(self):
        target = PGTableGraphStorage()
        source = _source(
            ["a", "b"], [_edge("a", "b", weight=1.0), _edge("b", "a", weight=1.0)]
        )
        with pytest.raises(MigrationDataError, match="reciprocal"):
            await migrate_graph(source, target)
        assert target.calls.count("upsert_nodes_batch") == 0

    def test_duplicate_detection_ignores_payloads(self):
        nodes = [{"id": "a", "entity_id": "a", "p": 1}, {"id": "a", "entity_id": "a"}]
        assert detect_duplicate_node_ids(nodes) == ["a"]


class TestJsonbRepresentability:
    """agtype represents values PostgreSQL jsonb cannot: NaN/+-Infinity, -0.0
    (whose sign is normalised away), and strings holding a NUL or an unpaired
    surrogate (which jsonb's underlying text type cannot hold)."""

    async def test_non_finite_payload_is_refused_before_the_drop(self):
        target = PGTableGraphStorage(seed_nodes={"pre": {"entity_id": "pre"}})
        source = _source(["a", "b"], [_edge("a", "b", weight=float("nan"))])
        with pytest.raises(MigrationDataError, match="NaN"):
            await migrate_graph(source, target, force_empty_target=True)
        # The point of the check: the destructive step never ran.
        assert "drop" not in target.calls
        assert target.nodes == {"pre": {"entity_id": "pre"}}

    def test_finds_nan_and_infinities_with_paths(self):
        offenders = find_non_jsonb_representable(
            [
                ("edge x", {"w": float("inf")}),
                ("node y", {"meta": {"vals": [1.0, float("-inf")]}}),
                ("node z", {"w": 1.0}),
            ]
        )
        assert [label for label, _ in offenders] == ["edge x", "node y"]
        assert offenders[0][1] == ["w"]
        assert offenders[1][1] == ["meta.vals[1]"]

    def test_finds_nul_and_lone_surrogate_strings(self):
        # jsonb is stored as PostgreSQL text: a NUL is rejected outright
        # ("\\u0000 cannot be converted to text") and an unpaired surrogate has
        # no UTF-8 encoding at all, so the driver cannot even send it. Python
        # str and AGE's agtype both accept them, so a source graph can carry
        # them all the way to the write.
        offenders = find_non_jsonb_representable(
            [
                ("node nul", {"description": "before\x00after"}),
                ("edge surrogate", {"meta": {"vals": ["ok", "lone\ud800"]}}),
            ]
        )
        assert offenders == [
            ("edge surrogate", ["meta.vals[1]"]),
            ("node nul", ["description"]),
        ]

    def test_offending_key_is_reported(self):
        # A key is serialized into the same jsonb document, so a NUL in a key
        # aborts the write exactly as one in a value does.
        offenders = find_non_jsonb_representable([("node k", {"bad\x00key": 1})])
        assert offenders == [("node k", ["bad\x00key"])]

    def test_ordinary_unicode_passes(self):
        # The gate must not become a general non-ASCII filter: everything here
        # round-trips through jsonb unchanged. "\U0001f600" is a PAIRED
        # surrogate pair on narrow builds and a single astral code point here;
        # either way it is valid UTF-8 and must not be flagged.
        assert (
            find_non_jsonb_representable(
                [
                    ("node ko", {"entity_id": "한국", "desc": "이웃 관계"}),
                    ("node astral", {"label": "graph \U0001f600 store"}),
                    ("node quotes", {"q": 'He said "hi" - O\'Brien'}),
                ]
            )
            == []
        )


class TestNegativeZero:
    def test_signed_zero_is_a_difference(self):
        assert not payloads_equal(-0.0, 0.0)
        assert payloads_equal(-0.0, -0.0)
        assert not payloads_equal({"w": -0.0}, {"w": 0.0})


class TestDropStatusContract:
    @pytest.mark.parametrize(
        "drop_result",
        # A non-success status is TestForceModeOrdering's regression case.
        [None, {"message": "no status"}, "success"],
        ids=["none", "no-status", "not-a-dict"],
    )
    async def test_only_explicit_success_counts_as_dropped(self, drop_result):
        # "not an error" is not the same as "succeeded": a no-op drop returning
        # any of these would otherwise let the run write into rows it does not
        # own and then compensate against them.
        target = PGTableGraphStorage(
            seed_nodes={"pre": {"entity_id": "pre"}}, drop_result=drop_result
        )
        source = _source(["a", "b"], [_edge("a", "b", weight=1.0)])
        with pytest.raises(MigrationPreconditionError, match="status"):
            await migrate_graph(source, target, force_empty_target=True)
        assert target.calls.count("upsert_nodes_batch") == 0
        assert target.nodes == {"pre": {"entity_id": "pre"}}


class TestCancellationCompensates:
    async def test_cancellation_mid_write_still_compensates(self):
        # Regression: the write block caught `Exception`, but
        # asyncio.CancelledError does not subclass it — a Ctrl-C or a cancelled
        # task partway through the writes left the target populated with no
        # compensation and no report, which is the exact outcome the id-scoped
        # undo exists to prevent.
        target = PGTableGraphStorage()

        async def cancel_during_edges(edges):
            target.calls.append("upsert_edges_batch")
            raise asyncio.CancelledError()

        target.upsert_edges_batch = cancel_during_edges
        source = _source(["a", "b"], [_edge("a", "b", weight=1.0)])

        with pytest.raises(asyncio.CancelledError):
            await migrate_graph(source, target)

        # Compensation ran, and cancellation kept propagating as itself.
        assert "remove_edges" in target.calls
        assert "remove_nodes" in target.calls
        assert target.nodes == {}


class TestForceModeOrdering:
    """force_empty_target drops pre-existing data; that must be the LAST thing
    that can go wrong, not the first thing that happens."""

    @pytest.mark.parametrize(
        "source_nodes, error",
        [
            (
                [
                    {"id": "a", "entity_id": "a", "description": "one"},
                    {"id": "a", "entity_id": "a", "description": "two"},
                ],
                MigrationDataError,
            ),
            # An empty source (a NetworkX file not under WORKING_DIR, a Neo4j
            # on the wrong database) would otherwise drop the target, write
            # nothing and still verify.
            ([], MigrationPreconditionError),
        ],
        ids=["duplicate-ids", "empty-source"],
    )
    async def test_source_check_failure_does_not_destroy_the_target(
        self, source_nodes, error
    ):
        # Regression: drop() used to run before the source was validated, so a
        # source that fails a fail-closed check cost the operator their
        # existing target slice and produced nothing in return.
        target = PGTableGraphStorage(seed_nodes={"pre": {"entity_id": "pre"}})
        source = PGGraphStorage(source_nodes, [])
        with pytest.raises(error):
            await migrate_graph(source, target, force_empty_target=True)
        assert "drop" not in target.calls, "the target was dropped before validation"
        assert target.nodes == {"pre": {"entity_id": "pre"}}

    async def test_failed_drop_is_not_reported_as_a_successful_drop(self):
        # Regression: PGTableGraphStorage.drop() reports failure by RETURNING
        # {"status": "error"} rather than raising. An unchecked return value
        # recorded the slice as dropped and let the migration write into — and
        # later compensate against — rows it does not own.
        target = PGTableGraphStorage(
            seed_nodes={"pre": {"entity_id": "pre"}},
            drop_result={"status": "error", "message": "permission denied"},
        )
        source = _source(["a", "b"], [_edge("a", "b", weight=1.0)])
        with pytest.raises(MigrationPreconditionError, match="permission denied"):
            await migrate_graph(source, target, force_empty_target=True)
        assert "upsert_nodes_batch" not in target.calls
        assert target.nodes == {"pre": {"entity_id": "pre"}}


class TestResolvedWorkspace:
    """POSTGRES_WORKSPACE outranks the constructor argument, so --workspace
    alone does not determine which slice a destructive run acts on."""

    def test_env_override_of_requested_workspace_is_refused(self):
        source = PGGraphStorage([], [])
        source.workspace = "production"
        target = PGTableGraphStorage(workspace="production")
        with pytest.raises(MigrationPreconditionError, match="was not named"):
            _check_resolved_workspace("staging", source, target)

    def test_empty_request_accepts_whatever_the_backends_resolve(self):
        source = PGGraphStorage([], [])
        source.workspace = "default"
        target = PGTableGraphStorage(workspace="default")
        _check_resolved_workspace("", source, target)

    def test_env_override_is_refused_before_anything_is_constructed(self, monkeypatch):
        # Regression: the resolved-workspace check could only run AFTER both
        # storages were initialized, and initialize() is not read-only — it runs
        # DDL and _normalize_legacy_edges, which deletes and re-inserts edge
        # rows. Refusing afterwards still mutated the workspace we refused to
        # touch, so the check has to happen before any connection is opened.
        monkeypatch.setenv("POSTGRES_WORKSPACE", "production")
        with pytest.raises(MigrationPreconditionError, match="outranks it"):
            _precheck_requested_workspace("staging")

    def test_config_ini_workspace_is_refused_like_the_env_var(
        self, monkeypatch, tmp_path
    ):
        # Regression: the precheck only read POSTGRES_WORKSPACE, but the
        # backends resolve through PGPostgresDB.get_config, which falls back to
        # config.ini's [postgres] workspace when the env var is unset. A
        # checked-in config.ini therefore outranked --workspace with nothing on
        # screen to suggest it, and initialize() would mutate the wrong slice
        # before the resolved-workspace backstop could speak.
        monkeypatch.delenv("POSTGRES_WORKSPACE", raising=False)
        (tmp_path / "config.ini").write_text(
            "[postgres]\nworkspace = production\n", encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)  # config.ini is read cwd-relative
        with pytest.raises(MigrationPreconditionError, match="config.ini") as excinfo:
            _precheck_requested_workspace("staging")
        assert "production" in str(excinfo.value)
        # Matching or unnamed requests still pass through the same branch.
        _precheck_requested_workspace("production")
        _precheck_requested_workspace("")

    def test_config_ini_without_a_workspace_key_is_ignored(self, monkeypatch, tmp_path):
        monkeypatch.delenv("POSTGRES_WORKSPACE", raising=False)
        (tmp_path / "config.ini").write_text(
            "[postgres]\nhost = localhost\n", encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        _precheck_requested_workspace("staging")

    def test_env_var_outranks_config_ini(self, monkeypatch, tmp_path):
        # get_config reads os.environ FIRST, so config.ini must not be
        # consulted (let alone reported) when the env var is set.
        (tmp_path / "config.ini").write_text(
            "[postgres]\nworkspace = fromfile\n", encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("POSTGRES_WORKSPACE", "production")
        with pytest.raises(
            MigrationPreconditionError, match="POSTGRES_WORKSPACE"
        ) as excinfo:
            _precheck_requested_workspace("staging")
        assert "fromfile" not in str(excinfo.value)

    @pytest.mark.parametrize(
        "env_var, value, precheck",
        [
            # Padding does not redirect: the PostgreSQL client strips it from
            # the workspace and Neo4JStorage from the node label.
            ("POSTGRES_WORKSPACE", " production ", _precheck_requested_workspace),
            ("NEO4J_WORKSPACE", " production ", _precheck_neo4j_workspace),
        ],
        ids=["postgres", "neo4j"],
    )
    def test_precheck_allows_matching_or_unnamed_workspace(
        self, monkeypatch, env_var, value, precheck
    ):
        monkeypatch.setenv(env_var, value)
        precheck("production")
        precheck("")  # operator named nothing
        monkeypatch.delenv(env_var, raising=False)
        precheck("staging")

    @pytest.mark.parametrize(
        "env_var, backend_args, side",
        [
            ("POSTGRES_WORKSPACE", ["--workspace", "staging"], "source"),
            (
                "NEO4J_WORKSPACE",
                [
                    "--workspace",
                    "staging",
                    "--source-backend",
                    "NetworkXStorage",
                    "--target-backend",
                    "Neo4JStorage",
                ],
                "target",
            ),
            (
                "NEO4J_WORKSPACE",
                [
                    "--workspace",
                    "staging",
                    "--source-backend",
                    "Neo4JStorage",
                    "--target-backend",
                    "NetworkXStorage",
                ],
                "source",
            ),
            # Per-side: --workspace matches the env, but the target side is
            # named separately and the env would replace it.
            (
                "NEO4J_WORKSPACE",
                [
                    "--workspace",
                    "production",
                    "--source-backend",
                    "NetworkXStorage",
                    "--target-backend",
                    "Neo4JStorage",
                    "--target-workspace",
                    "staging",
                ],
                "target",
            ),
            # Both PostgreSQL sides share one check: it must still run for the
            # target's own workspace, not be skipped after the source passed.
            (
                "POSTGRES_WORKSPACE",
                [
                    "--source-workspace",
                    "production",
                    "--target-workspace",
                    "staging",
                ],
                "target",
            ),
            # Per-side run with the target unnamed: it must land on Neo4j's
            # default, so the env override is refused before Neo4j's
            # initialize() creates indexes in the overriding workspace.
            (
                "NEO4J_WORKSPACE",
                [
                    "--source-backend",
                    "NetworkXStorage",
                    "--target-backend",
                    "Neo4JStorage",
                    "--source-workspace",
                    "test",
                ],
                "target",
            ),
        ],
        ids=[
            "postgres",
            "neo4j-target",
            "neo4j-source",
            "neo4j-target-per-side",
            "postgres-target-per-side",
            "neo4j-unnamed-target-per-side",
        ],
    )
    def test_cli_refuses_env_override_before_touching_the_factory(
        self, monkeypatch, capsys, env_var, backend_args, side
    ):
        import lightrag.kg.factory as factory

        def exploding_get_storage_class(name):
            raise AssertionError(
                f"no backend may be constructed for a refused workspace (got {name!r})"
            )

        monkeypatch.setattr(factory, "get_storage_class", exploding_get_storage_class)
        monkeypatch.setenv(env_var, "production")
        with pytest.raises(SystemExit) as excinfo:
            main(backend_args)
        assert excinfo.value.code == 1
        out = capsys.readouterr().out
        assert "outranks it" in out and env_var in out
        assert f"{side} side:" in out

    @pytest.mark.parametrize(
        "source_ws, target_ws, accepted",
        [
            ("", "base", True),  # each backend's own default
            ("base", "base", True),  # same name on both sides
            ("staging", " staging ", True),  # NEO4J_WORKSPACE padded, same label
            ("", "staging", False),
            ("staging", "base", False),  # NEO4J_WORKSPACE unset, NetworkX named
        ],
        ids=[
            "both-defaults",
            "same-name",
            "padded-label",
            "default-vs-named",
            "named-vs-default",
        ],
    )
    def test_backend_default_workspace_names_match(
        self, source_ws, target_ws, accepted
    ):
        # NetworkX resolves an empty request to "" and Neo4j to "base"; a
        # server left on the default workspace must be migratable, while any
        # other difference stays a refusal. Considered extending
        # test_divergent_workspaces_between_backends_are_refused: its PG fakes
        # have no differing default names, and it pins one refusal only.
        source = NetworkXStorage([], [], workspace=source_ws)
        target = Neo4JStorage([], [], workspace=target_ws)
        if accepted:
            # Requesting the source's own name must be accepted as well.
            _check_resolved_workspace(source_ws, source, target)
        else:
            with pytest.raises(
                MigrationPreconditionError, match="different workspaces"
            ):
                _check_resolved_workspace("", source, target)

    @pytest.mark.parametrize(
        "requested, resolved, error",
        [
            # Unnamed source on its default; a padded target is the same label.
            (("", "prod"), ("", " prod "), None),
            (("test", "prod"), ("test", "production"), "requested target"),
            (("test", "prod"), ("other", "prod"), "requested source"),
            # Unnamed target moved by an env override: with the same-workspace
            # rule off, --force-empty-target would drop a slice never named.
            (("teamA", ""), ("teamA", "prod"), "no target workspace"),
        ],
        ids=[
            "unnamed-source",
            "target-overridden",
            "source-overridden",
            "unnamed-target-overridden",
        ],
    )
    def test_per_side_workspaces_must_land_where_named(
        self, requested, resolved, error
    ):
        # --source-workspace / --target-workspace: the sides may differ, but
        # an env or config.ini override that moved a side is still refused.
        # Considered test_backend_default_workspace_names_match: it pins the
        # same-workspace rule, which this mode deliberately does not apply.
        # Accepting two named sides that differ is pinned end to end by
        # test_apply_performs_migration_and_exits_zero[per-side].
        source = NetworkXStorage([], [], workspace=resolved[0])
        target = Neo4JStorage([], [], workspace=resolved[1])
        if error is None:
            _check_resolved_side_workspaces(*requested, source, target)
        else:
            with pytest.raises(MigrationPreconditionError, match=error):
                _check_resolved_side_workspaces(*requested, source, target)

    def test_divergent_workspaces_between_backends_are_refused(self):
        source = PGGraphStorage([], [])
        source.workspace = "a"
        target = PGTableGraphStorage(workspace="b")
        with pytest.raises(MigrationPreconditionError, match="different workspaces"):
            _check_resolved_workspace("", source, target)


class TestMigrationPreconditions:
    async def test_non_empty_target_rejected_before_any_write(self):
        # AC-a: rejection via get_all_nodes, is_empty never awaited, non-zero
        # exit contract, zero writes issued.
        target = PGTableGraphStorage(seed_nodes={"pre": {"entity_id": "pre"}})
        with pytest.raises(MigrationPreconditionError) as excinfo:
            await migrate_graph(_source(["a"], [_edge("a", "a")]), target)
        assert excinfo.value.exit_code != 0
        assert target.is_empty_called is False
        assert target.calls == ["get_all_nodes"]  # the gate read; no writes
        assert target.nodes == {"pre": {"entity_id": "pre"}}

    async def test_pair_allowlist_rejects_unknown_backends(self):
        class SomeOtherStorage(_FakeAGESource):
            pass

        target = PGTableGraphStorage()
        with pytest.raises(MigrationPreconditionError):
            await migrate_graph(SomeOtherStorage([], []), target)
        assert target.calls == []  # rejected before even the empty gate

        class SomeOtherTarget(PGTableGraphStorage):
            pass

        with pytest.raises(MigrationPreconditionError):
            await migrate_graph(_source(), SomeOtherTarget())

    async def test_target_slice_is_empty_uses_get_all_nodes(self):
        target = PGTableGraphStorage()
        assert await target_slice_is_empty(target) is True
        target.nodes["x"] = {"entity_id": "x"}
        assert await target_slice_is_empty(target) is False
        assert target.is_empty_called is False

    async def test_force_empty_target_drops_then_migrates(self):
        target = PGTableGraphStorage(seed_nodes={"pre": {"entity_id": "pre"}})
        report = await migrate_graph(
            _source(["a", "b"], [_edge("a", "b", weight=1.0)]),
            target,
            force_empty_target=True,
        )
        assert "drop" in target.calls
        assert report.verified
        assert "pre" not in target.nodes

    async def test_parallel_source_rows_fail_before_any_write(self):
        target = PGTableGraphStorage()
        source = _source(["a", "b"], [_edge("a", "b", w=1), _edge("a", "b", w=2)])
        with pytest.raises(MigrationDataError):
            await migrate_graph(source, target)
        assert "upsert_nodes_batch" not in target.calls

    async def test_duplicate_node_ids_with_divergent_payloads_fail_before_any_write(
        self,
    ):
        # The gate's demonstrated defect: [{id:a,p:1},{id:a,p:2}] previously
        # migrated "verified" with p:1 silently gone (both the batch writer
        # and verification collapse per-id last-write-wins).
        target = PGTableGraphStorage()
        source = PGGraphStorage(
            [
                {"id": "a", "entity_id": "a", "p": 1},
                {"id": "a", "entity_id": "a", "p": 2},
            ],
            [],
        )
        with pytest.raises(MigrationDataError):
            await migrate_graph(source, target)
        assert "upsert_nodes_batch" not in target.calls
        assert "upsert_edges_batch" not in target.calls
        assert target.nodes == {}

    async def test_node_without_entity_id_fails_before_any_write(self):
        target = PGTableGraphStorage()
        source = PGGraphStorage([{"id": "a", "entity_type": "thing"}], [])
        with pytest.raises(MigrationDataError):
            await migrate_graph(source, target)
        assert "upsert_nodes_batch" not in target.calls


class TestMigrationSuccess:
    async def test_full_migration_verified(self):
        source = _source(
            ["a", "b", "한국"],
            [
                _edge("a", "b", weight=1.0),
                _edge("한국", "a", rel="이웃"),
            ],
        )
        target = PGTableGraphStorage()
        report = await migrate_graph(source, target)
        assert report.verified
        assert report.verification is not None and report.verification.ok
        assert report.node_count == 3
        assert report.edge_count == 2  # reciprocal deduped
        assert set(target.edges) == {("a", "b"), ("a", "한국")}
        assert report.compensated is False

    async def test_auto_created_endpoint_without_source_node_fails_closed(self):
        # "ghost" appears only as an edge endpoint. A real AGE source cannot
        # produce this (get_all_edges joins endpoints to the node table), so
        # if it happens the enumeration was incomplete: the target
        # auto-creates a stub node the source never enumerated, source-driven
        # verification flags it as unexpected, and the run compensates. The
        # derived write set must carry the stub so compensation removes it.
        source = _source(["a"], [_edge("a", "ghost", w=1)])
        target = PGTableGraphStorage()
        with pytest.raises(MigrationWriteError) as excinfo:
            await migrate_graph(source, target)
        report = excinfo.value.report
        assert report.written_node_ids == ["a", "ghost"]
        assert report.verification is not None
        assert report.verification.unexpected_node_ids == ["ghost"]
        assert report.compensated
        assert target.nodes == {} and target.edges == {}

    async def test_verification_fails_when_target_drops_an_edge(self):
        class LossyTarget(PGTableGraphStorage):
            async def upsert_edges_batch(self, edges):
                await super().upsert_edges_batch(edges[:-1])  # silently drop one

        # Keep the class-name allowlist matching despite the subclass.
        LossyTarget.__name__ = "PGTableGraphStorage"

        source = _source(["a", "b", "c"], [_edge("a", "b", w=1), _edge("b", "c", w=2)])
        target = LossyTarget()
        with pytest.raises(MigrationWriteError) as excinfo:
            await migrate_graph(source, target)
        report = excinfo.value.report
        assert report.verification is not None and not report.verification.ok
        assert report.verification.missing_edges == [("b", "c")]
        assert report.compensated
        assert target.nodes == {} and target.edges == {}


class TestMigrationCompensation:
    async def test_edge_batch_failure_compensates_exactly_written_ids(self):
        # AC-b: injected edge-batch failure -> compensation removes exactly
        # the derived written set (auto-created endpoints included), and
        # data outside that set (another workspace slice) is untouched.
        source = _source(["a", "b"], [_edge("a", "b", w=1), _edge("b", "ghost", w=2)])
        target = PGTableGraphStorage(
            foreign_nodes={"other": {"entity_id": "other"}},
            fail_edge_batch_after=1,  # first edge applies, second raises
        )
        with pytest.raises(MigrationWriteError) as excinfo:
            await migrate_graph(source, target)
        report = excinfo.value.report
        assert report.compensated
        assert report.compensation_error is None
        # Exactly the derived superset was passed — including "ghost", whose
        # edge never landed (absent-id no-op contract), and nothing more.
        assert report.written_node_ids == ["a", "b", "ghost"]
        assert target.remove_nodes_args == ["a", "b", "ghost"]
        assert target.remove_edges_args == [("a", "b"), ("b", "ghost")]
        # Slice is clean again; the foreign slice was never touched.
        assert target.nodes == {} and target.edges == {}
        assert target.foreign_nodes == {"other": {"entity_id": "other"}}

    async def test_compensation_removes_edges_before_nodes(self):
        # FK order is asserted, not assumed.
        source = _source(["a", "b"], [_edge("a", "b", w=1)])
        target = PGTableGraphStorage(fail_edge_batch_after=0)
        with pytest.raises(MigrationWriteError):
            await migrate_graph(source, target)
        assert target.calls.index("remove_edges") < target.calls.index("remove_nodes")

    async def test_absent_ids_are_noops_for_compensation(self):
        # Pin the DELETE ... = ANY contract the tool relies on: compensating
        # with ids that were never written must not raise and must not touch
        # unrelated rows.
        target = PGTableGraphStorage(seed_nodes={"keep": {"entity_id": "keep"}})
        await compensate_partial_migration(
            target, ["never-written"], [("never", "written")]
        )
        assert target.nodes == {"keep": {"entity_id": "keep"}}

    async def test_failed_compensation_is_reported_not_swallowed(self):
        class BrokenRemoveTarget(PGTableGraphStorage):
            # Parameter name matches the base signature (keyword callers must
            # keep working); it is unused because the fake fails up front.
            async def remove_nodes(self, nodes):
                del nodes
                raise RuntimeError("connection lost during compensation")

        # Keep the class-name allowlist matching despite the subclass.
        BrokenRemoveTarget.__name__ = "PGTableGraphStorage"

        source = _source(["a", "b"], [_edge("a", "b", w=1)])
        target = BrokenRemoveTarget(fail_edge_batch_after=0)
        with pytest.raises(MigrationWriteError) as excinfo:
            await migrate_graph(source, target)
        report = excinfo.value.report
        assert report.compensated is False
        assert "connection lost" in report.compensation_error
        # Manual-cleanup contract: the report still carries the full sets.
        assert report.written_node_ids == ["a", "b"]
        assert report.written_edge_keys == [("a", "b")]
        assert "COMPENSATION INCOMPLETE" in str(excinfo.value)


# ---------------------------------------------------------------------------
# CLI — argparse wiring, exit codes, factory-based instantiation
# ---------------------------------------------------------------------------


def _patch_factory(monkeypatch, source, target):
    """Route the CLI's lazy get_storage_class import to the prepared fakes.

    Returns the constructor kwargs recorded per backend name so tests can
    assert what the CLI instantiated with. Never touches a real database.
    """
    import lightrag.kg.factory as factory

    ctor_kwargs: dict[str, dict[str, Any]] = {}
    instances = {"PGGraphStorage": source, "PGTableGraphStorage": target}

    def fake_get_storage_class(name):
        instance = instances[name]

        def ctor(**kwargs):
            ctor_kwargs[name] = kwargs
            # Mimic the backends resolving their workspace. Without a
            # POSTGRES_WORKSPACE override they land on what was requested,
            # which is what the tool cross-checks before acting.
            instance.workspace = kwargs.get("workspace", "")
            return instance

        return ctor

    monkeypatch.setattr(factory, "get_storage_class", fake_get_storage_class)
    return ctor_kwargs


class TestCli:
    def _fakes(self):
        source = _source(["a", "b"], [_edge("a", "b", weight=1.0)])
        target = PGTableGraphStorage()
        return source, target

    def test_dry_run_default_writes_nothing(self, monkeypatch, capsys):
        # AC-1: the default invocation is a read-only preflight — zero write
        # calls of any kind on the target, and a report is still produced.
        source, target = self._fakes()
        _patch_factory(monkeypatch, source, target)
        main([])  # no SystemExit: dry run succeeded
        assert set(target.calls) <= {"get_all_nodes", "get_all_edges"}
        for write_call in (
            "upsert_nodes_batch",
            "upsert_edges_batch",
            "remove_nodes",
            "remove_edges",
            "drop",
        ):
            assert write_call not in target.calls
        assert target.nodes == {} and target.edges == {}
        out = capsys.readouterr().out
        assert "'mode': 'dry-run'" in out
        assert "'nodes': 2" in out and "'edges': 1" in out
        assert "'verified': False" in out
        # Empty target: no destructive consequence to disclose.
        assert "'target_non_empty': False" in out
        assert "'would_drop_target_slice': False" in out
        # The preview names the source side's workspace too, not just the
        # target's: a destructive run never leaves either side implicit.
        assert "'source_workspace': ''" in out
        assert source.finalized and target.finalized

    @pytest.mark.parametrize(
        "workspace_args, source_ws, target_ws",
        [
            ([], "", ""),
            # Sides named separately may differ; each backend is built with
            # its own workspace and the report names both.
            (
                ["--source-workspace", "test", "--target-workspace", "prod"],
                "test",
                "prod",
            ),
        ],
        ids=["shared", "per-side"],
    )
    def test_apply_performs_migration_and_exits_zero(
        self, monkeypatch, capsys, workspace_args, source_ws, target_ws
    ):
        source, target = self._fakes()
        ctor_kwargs = _patch_factory(monkeypatch, source, target)
        main(["--apply", *workspace_args])  # no SystemExit: exit code zero
        assert target.edges == {("a", "b"): {"weight": 1.0}}
        assert ctor_kwargs["PGGraphStorage"]["workspace"] == source_ws
        assert ctor_kwargs["PGTableGraphStorage"]["workspace"] == target_ws
        out = capsys.readouterr().out
        assert "'mode': 'apply'" in out
        assert "'verified': True" in out
        assert "'dropped_target_slice': False" in out
        assert f"'workspace': {target_ws!r}" in out
        assert f"'source_workspace': {source_ws!r}" in out

    def test_failing_migration_exits_nonzero_without_writes(self, monkeypatch, capsys):
        # Non-empty target: precondition failure must surface as a non-zero
        # SystemExit (a shell script must never see success), with no writes.
        source, target = self._fakes()
        target.nodes["pre"] = {"entity_id": "pre"}
        _patch_factory(monkeypatch, source, target)
        with pytest.raises(SystemExit) as excinfo:
            main(["--apply"])
        assert excinfo.value.code == 1
        assert "upsert_nodes_batch" not in target.calls
        assert target.nodes == {"pre": {"entity_id": "pre"}}
        assert "'error':" in capsys.readouterr().out
        assert source.finalized and target.finalized

    def test_write_failure_exit_code_and_report(self, monkeypatch, capsys):
        source, target = self._fakes()
        target.fail_edge_batch_after = 0
        _patch_factory(monkeypatch, source, target)
        with pytest.raises(SystemExit) as excinfo:
            main(["--apply"])
        assert excinfo.value.code == 1
        out = capsys.readouterr().out
        assert "'compensated': True" in out

    def test_rejected_pair_exits_nonzero_before_instantiation(
        self, monkeypatch, capsys
    ):
        import lightrag.kg.factory as factory

        def exploding_get_storage_class(name):
            raise AssertionError(
                f"factory must not be called for a rejected pair (got {name!r})"
            )

        monkeypatch.setattr(factory, "get_storage_class", exploding_get_storage_class)
        with pytest.raises(SystemExit) as excinfo:
            main(["--source-backend", "NetworkXStorage"])
        assert excinfo.value.code == 1
        assert "unsupported migration pair" in capsys.readouterr().out

    def test_shared_data_is_initialized_before_any_storage_is_built(self, monkeypatch):
        """Regression: the CLI must call initialize_share_data() first.

        The graph backends acquire shared-storage locks inside initialize(),
        which raise "Shared data not initialized. Call initialize_share_data()
        before using locks!" when it was skipped. Constructing the storage
        succeeds, so only running the real backend surfaces this — it was found
        by the manual AGE end-to-end run, not by these fakes. Every other tool
        in lightrag/tools does the same call, so this pins the convention.
        """
        import lightrag.kg.shared_storage as shared_storage

        order: list[str] = []

        def recording_initialize_share_data(*args, **kwargs):
            order.append(f"initialize_share_data{args or ()}")

        monkeypatch.setattr(
            shared_storage, "initialize_share_data", recording_initialize_share_data
        )

        source, target = self._fakes()
        import lightrag.kg.factory as factory

        instances = {"PGGraphStorage": source, "PGTableGraphStorage": target}

        def fake_get_storage_class(name):
            def ctor(**kwargs):
                order.append(f"build:{name}")
                return instances[name]

            return ctor

        monkeypatch.setattr(factory, "get_storage_class", fake_get_storage_class)

        main([])

        assert order, "initialize_share_data was never called"
        assert order[0].startswith("initialize_share_data"), (
            f"shared data must be initialized before any storage is built, got {order}"
        )
        assert "build:PGGraphStorage" in order

    def test_workspace_flag_overrides_env(self, monkeypatch):
        source, target = self._fakes()
        ctor_kwargs = _patch_factory(monkeypatch, source, target)
        monkeypatch.setenv("WORKSPACE", "env-ws")
        # An explicit name keeps its exact spelling, even when it needs
        # sanitization as a server WORKSPACE fallback.
        main(["--workspace", "my-project"])
        assert ctor_kwargs["PGGraphStorage"]["workspace"] == "my-project"
        assert ctor_kwargs["PGTableGraphStorage"]["workspace"] == "my-project"

    def test_workspace_defaults_to_env(self, monkeypatch):
        source, target = self._fakes()
        ctor_kwargs = _patch_factory(monkeypatch, source, target)
        # The server serves WORKSPACE=my-project under my_project; the CLI
        # default must read the same namespace, not a raw empty slice.
        monkeypatch.setenv("WORKSPACE", "my-project")
        main([])
        assert ctor_kwargs["PGGraphStorage"]["workspace"] == "my_project"
        assert ctor_kwargs["PGTableGraphStorage"]["workspace"] == "my_project"

    def test_reserved_env_workspace_reports_json(self, monkeypatch, capsys):
        monkeypatch.setenv("WORKSPACE", "$meta")
        with pytest.raises(SystemExit) as excinfo:
            main([])
        assert excinfo.value.code == 1
        out = capsys.readouterr().out
        assert "Invalid workspace name" in out
        assert "'error':" in out

    def test_force_empty_target_defaults_false_and_dry_run_never_drops(
        self, monkeypatch, capsys
    ):
        source, target = self._fakes()
        target.nodes["pre"] = {"entity_id": "pre"}
        _patch_factory(monkeypatch, source, target)
        # Default: refused (exercised above). With the flag, the dry run is
        # not refused — but it must NOT drop; only the apply run may.
        main(["--force-empty-target"])
        assert "drop" not in target.calls
        assert target.nodes["pre"] == {"entity_id": "pre"}
        out = capsys.readouterr().out
        assert "'mode': 'dry-run'" in out
        # The preview must disclose the destructive consequence of apply.
        assert "'target_non_empty': True" in out
        assert "'would_drop_target_slice': True" in out

    def test_apply_force_reports_dropped_slice(self, monkeypatch, capsys):
        source, target = self._fakes()
        target.nodes["pre"] = {"entity_id": "pre"}
        _patch_factory(monkeypatch, source, target)
        main(["--apply", "--force-empty-target"])
        assert "drop" in target.calls
        out = capsys.readouterr().out
        assert "'target_non_empty': True" in out
        assert "'dropped_target_slice': True" in out

    def test_storage_init_failure_reports_and_finalizes(self, monkeypatch, capsys):
        # DB-unreachable analogue: initialize of the SECOND storage fails.
        # rebuild_vdb precedent: report + non-zero exit, no raw traceback.
        # Both the fully-built source (via the finally) and the partially
        # built target (best-effort finalize inside the builder) must be
        # released.
        source, _ = self._fakes()

        class FailingInitTarget(PGTableGraphStorage):
            async def initialize(self):
                raise RuntimeError("db unreachable")

        target = FailingInitTarget()
        _patch_factory(monkeypatch, source, target)
        with pytest.raises(SystemExit) as excinfo:
            main(["--apply"])
        assert excinfo.value.code == 1
        assert "storage initialization failed" in capsys.readouterr().out
        assert source.finalized
        assert target.finalized

    async def test_dry_run_migration_rejects_non_empty_target(self):
        # Library-level twin of the CLI default-refusal path.
        source, target = self._fakes()
        target.nodes["pre"] = {"entity_id": "pre"}
        with pytest.raises(MigrationPreconditionError):
            await dry_run_migration(source, target)

    def test_cli_import_is_offline_safe(self):
        # The offline CI does not install asyncpg: importing the module —
        # CLI entry point included — must not pull it in. Subprocess keeps
        # the probe independent of whatever the surrounding test session
        # already imported.
        import lightrag

        repo_root = Path(lightrag.__file__).resolve().parents[1]
        code = (
            "import sys\n"
            "import lightrag.tools.migrate_graph_storage as m\n"
            "assert callable(m.main)\n"
            "assert 'asyncpg' not in sys.modules, 'CLI import pulled asyncpg'\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, cwd=repo_root)
