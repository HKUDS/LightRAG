"""Helpers of ``doc_ids`` retrieval in the knowledge-graph modes
(``lightrag/query_doc_scope.py``, a new module).

Existing tests considered: tests/operate/test_query_doc_filter.py drives the
operate call sites and the end-to-end result per mode, and takes the
cases that need a graph; the branch rules here (scorer batching and
cancellation, pool order, the sub-graph cap, rank ties, record scoping) need
inputs a whole query cannot reach cheaply. The vector scorer comes from the
closed doc_ids PR, whose tests drove it through query helpers that no longer
exist, so its tests are rewritten against the scorer itself.
"""

import asyncio
import weakref
from collections import Counter
from types import SimpleNamespace

import pytest

from lightrag import query_doc_scope as scope
from lightrag.utils import compute_mdhash_id, make_relation_vdb_ids

pytestmark = pytest.mark.offline


def test_cosine_scores_and_ranking():
    vectors = {
        "same": [2.0, 0.0],
        "tie-b": [1.0, 1.0],
        "tie-a": [1.0, 1.0],
        "below": [0.0, 1.0],
        "nan": [float("nan"), 1.0],
        "zero": [0.0, 0.0],
    }
    scores = scope.cosine_scores([1.0, 0.0], vectors)
    assert scores["same"] == pytest.approx(1.0)
    # An exact tie, tie-b first in the store's order.
    assert scores["tie-a"] == scores["tie-b"] == pytest.approx(0.7071, abs=1e-4)
    # Zero and non-finite vectors score 0, as lightrag.utils.cosine_similarity.
    assert (scores["below"], scores["nan"], scores["zero"]) == (0.0, 0.0, 0.0)

    ranked = scope.rank_scores(scores, threshold=0.5, top_k=2)
    # Best first; at or above the threshold; equal scores by id; top_k cut.
    assert [i for _, i in ranked] == ["same", "tie-a"]
    assert [i for _, i in scope.rank_scores(scores, 0.5, 10)] == [
        "same",
        "tie-a",
        "tie-b",
    ]
    assert scope.rank_scores({"x": 0.5}, threshold=0.5, top_k=1) == [(0.5, "x")]


@pytest.mark.asyncio
@pytest.mark.parametrize("store_waits", [True, False], ids=["server", "in-process"])
async def test_batches_overlap_up_to_the_cap_and_share_the_loop(
    monkeypatch, store_waits
):
    monkeypatch.setattr(scope, "VECTOR_FETCH_BATCH", 2)
    monkeypatch.setattr(scope, "VECTOR_FETCH_CONCURRENCY", 2)
    in_flight, peak, turns_seen, turns, fetched = 0, 0, [], 0, []

    class Batch(dict):
        """A vector batch whose lifetime the store can observe."""

    previous = None

    async def get_vectors_by_ids(ids):
        nonlocal in_flight, peak, previous
        in_flight += 1
        peak = max(peak, in_flight)
        turns_seen.append(turns)
        fetched.append(ids)
        if store_waits:  # a server store: the read waits on the network
            await asyncio.sleep(0)
        in_flight -= 1
        # Scored vectors must be released before another batch is returned,
        # even when requests overlap and share the event loop.
        assert previous is None or previous() is None
        # The store holds no vector for v3: it is left out, not scored 0.
        batch = Batch({i: [1.0, 0.0] for i in ids if i != "v3"})
        previous = weakref.ref(batch)
        return batch

    async def other_request():  # counts the turns it gets meanwhile
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    ticker = asyncio.ensure_future(other_request())
    try:
        scores = await scope.score_vdb_ids(
            SimpleNamespace(get_vectors_by_ids=get_vectors_by_ids),
            ["v4", "v0", "v1", "v2", "v3", "v0"],
            [1.0, 0.0],
        )
    finally:
        ticker.cancel()

    assert scores == {"v0": 1.0, "v1": 1.0, "v2": 1.0, "v4": 1.0}
    # Deduplicated and sorted, then cut into batches of VECTOR_FETCH_BATCH.
    assert sorted(fetched) == [["v0", "v1"], ["v2", "v3"], ["v4"]]
    if store_waits:
        assert peak == 2  # overlapped, and never past the cap
    else:  # nothing waits, yet another request runs after every 2 batches
        assert max(Counter(turns_seen).values()) == 2, turns_seen


def _score_each_id(store, ids):
    return scope.score_vdb_ids(store, ids, [1.0, 0.0])


def _search_each_id(store, ids):
    return scope.search_chunk_pool(store, [(i, None) for i in ids], 1, ["A"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "run", [_score_each_id, _search_each_id], ids=["vector-batches", "pool-searches"]
)
async def test_a_failed_read_cancels_the_rest_and_raises_as_is(monkeypatch, run):
    monkeypatch.setattr(scope, "VECTOR_FETCH_BATCH", 1)
    cancelled, never = [], asyncio.Event()

    async def read(key):
        if key == "v0":
            await asyncio.sleep(0)
            raise ValueError("store down")
        try:
            await never.wait()
        except asyncio.CancelledError:
            cancelled.append(key)
            raise

    store = SimpleNamespace(
        get_vectors_by_ids=lambda ids: read(ids[0]),
        query=lambda text, *a, **kw: read(text),
    )
    # Bounded: if the others were left running, cleanup would wait forever,
    # and a pool search left running would never record its cancellation.
    with pytest.raises(ValueError, match="store down"):
        await asyncio.wait_for(run(store, ["v0", "v1", "v2", "v3"]), timeout=5)
    assert sorted(cancelled) == ["v1", "v2", "v3"]


def test_pool_takes_each_search_in_turn_and_keeps_first_positions():
    q = [{"id": "c1"}, {"id": "c2"}, {"id": "c3"}]
    ll = [{"id": "c2"}, {"id": "c4"}]
    hl = []
    assert [r["id"] for r in scope.round_robin_pool([q, ll, hl])] == [
        "c1",
        "c2",
        "c4",
        "c3",
    ]


@pytest.mark.asyncio
async def test_pool_searches_run_together_filtered_and_checked(lightrag_log_records):
    calls = []
    both_started = asyncio.Barrier(2)

    async def query(text, top_k, query_embedding=None, *, doc_ids=None):
        calls.append((text, top_k, query_embedding, sorted(doc_ids)))
        await asyncio.wait_for(both_started.wait(), timeout=5)
        rows = [{"id": f"{text}-1", "full_doc_id": "A"}]
        if text == "q":
            rows.append({"id": "q-2", "full_doc_id": "B", "file_path": "b.md"})
        if text == "ll":  # a store ignoring the filter
            rows.append({"id": "x-1", "full_doc_id": "X"})
        return rows

    refs = _Refs({})
    doc_scope, lists = await scope.build_doc_scope(
        SimpleNamespace(query=query),
        refs,
        [("q", [1.0]), ("", None), ("ll", [2.0]), ("ll", [2.0])],
        chunk_top_k=2,
        doc_ids=("A", "B"),
    )

    # A text given twice (the keyword fallback) is searched once and fills
    # both of its places.
    q_rows = [
        {"id": "q-1", "full_doc_id": "A"},
        {"id": "q-2", "full_doc_id": "B", "file_path": "b.md"},
    ]
    ll_rows = [{"id": "ll-1", "full_doc_id": "A"}]
    assert lists == [q_rows, [], ll_rows, ll_rows]
    # Each search widened; one at each rank in turn, so a keyword's best
    # chunk is not pushed out by the question's tail.
    assert sorted(calls) == [
        ("ll", 10, [2.0], ["A", "B"]),
        ("q", 10, [1.0], ["A", "B"]),
    ]
    assert doc_scope.pool_ids == ["q-1", "ll-1", "q-2"]
    assert refs.reads == [["q-1", "ll-1", "q-2"]]
    assert doc_scope.chunk_files == {"q-2": "b.md"}
    errors = [r.getMessage() for r in lightrag_log_records if r.levelname == "ERROR"]
    assert len(errors) == 1 and "outside doc_ids" in errors[0] and "x-1" in errors[0]


class _Refs:
    def __init__(self, rows):
        self.rows = rows
        self.reads = []

    async def get_by_ids(self, ids):
        self.reads.append(list(ids))
        return [self.rows.get(i) for i in ids]


@pytest.mark.asyncio
async def test_sub_graph_walks_the_pool_in_order_up_to_the_cap(lightrag_log_records):
    refs = _Refs(
        {
            "c1": {"entity_names": ["B", "A", "B"], "relation_pairs": [["B", "A"]]},
            "c3": {
                # Malformed entries are skipped, not fatal.
                "entity_names": ["C", "A", 7, ""],
                "relation_pairs": [
                    ["A", "C"],
                    ["C", "B"],
                    ["A"],
                    ["A", None],
                    ["B", "A"],
                ],
            },
            "c4": {"entity_names": [], "relation_pairs": []},
        }
    )

    sub = await scope.build_sub_graph(refs, ["c1", "c2", "c3", "c4"], max_objects=2)

    assert refs.reads == [["c1", "c2", "c3", "c4"]]
    # The cap stops new objects (entity C, relation B~C), not the support of
    # those already held.
    assert sub.entities == {"B": ["c1"], "A": ["c1", "c3"]}
    assert sub.relations == {("A", "B"): ["c1", "c3"], ("A", "C"): ["c3"]}
    assert sub.chunks_without_row == 1
    warnings = [
        r.getMessage() for r in lightrag_log_records if r.levelname == "WARNING"
    ]
    assert len(warnings) == 1
    assert "1 of 4 pool chunks" in warnings[0] and scope.REBUILD_TOOL in warnings[0]


class _Vdb:
    """Vectors and rows by vector id; records what it was asked."""

    cosine_better_than_threshold = 0.5

    def __init__(self, rows, deleted=()):
        self.rows = rows  # vector id -> (row, vector)
        self.deleted = set(deleted)  # rows gone since their vectors were read
        self.embedded = []

    async def get_vectors_by_ids(self, ids):
        return {i: self.rows[i][1] for i in ids if i in self.rows}

    async def get_by_ids_strict(self, ids):
        return [
            dict(self.rows[i][0]) if i in self.rows and i not in self.deleted else None
            for i in ids
        ]

    async def embedding_func(self, texts, **kwargs):
        self.embedded.append(texts)
        return [[1.0, 0.0]]


def _ent(name):
    return compute_mdhash_id(name, prefix="ent-")


@pytest.mark.asyncio
@pytest.mark.parametrize("embedding", [[1.0, 0.0], None], ids=["given", "embedded"])
async def test_sub_graph_entities_rank_by_their_stored_vectors(embedding):
    vdb = _Vdb(
        {
            # Deleted after its vector was read: left out, and the rows after
            # it keep their own names.
            _ent("Gone"): ({"entity_name": "Gone"}, [1.0, 0.0]),
            # A row without its name gets the one it was ranked under.
            _ent("Best"): ({"created_at": 11}, [1.0, 0.1]),
            _ent("Next"): ({"entity_name": "Next", "created_at": 22}, [1.0, 0.4]),
            # cos 0.74: under the store's threshold of 0.8.
            _ent("Below"): ({"entity_name": "Below"}, [1.0, 0.9]),
            # Outside the sub-graph: never ranked, however close.
            _ent("Other"): ({"entity_name": "Other"}, [1.0, 0.0]),
        },
        deleted=[_ent("Gone")],
    )
    vdb.cosine_better_than_threshold = 0.8
    sub = scope.SubGraph(
        entities={n: ["c1"] for n in ("Below", "Renamed", "Next", "Best", "Gone")}
    )

    rows = await scope.rank_sub_graph_entities(vdb, sub, "who", embedding, top_k=5)

    # Renamed has no vector and is dropped.
    assert [(r["entity_name"], r["created_at"]) for r in rows] == [
        ("Best", 11),
        ("Next", 22),
    ]
    assert vdb.embedded == ([] if embedding else [["who"]])


@pytest.mark.asyncio
async def test_a_relation_with_vectors_under_both_orders_takes_one_place():
    forward, backward = make_relation_vdb_ids("Alpha", "Shared")
    (gamma,) = make_relation_vdb_ids("Alpha", "Gamma")[:1]
    (low,) = make_relation_vdb_ids("Alpha", "Low")[:1]
    # The better vector is under the id read first, so keeping the last one
    # read instead would show.
    better, worse = sorted([forward, backward])
    orders = {forward: ("Alpha", "Shared"), backward: ("Shared", "Alpha")}
    vdb = _Vdb(
        {
            better: (dict(zip(("src_id", "tgt_id"), orders[better])), [1.0, 0.0]),
            worse: (dict(zip(("src_id", "tgt_id"), orders[worse])), [1.0, 0.6]),
            gamma: ({"src_id": "Alpha", "tgt_id": "Gamma"}, [1.0, 0.3]),
            low: ({"src_id": "Alpha", "tgt_id": "Low"}, [0.0, 1.0]),  # under 0.5
        }
    )
    sub = scope.SubGraph(
        relations={
            ("Alpha", "Shared"): ["c1"],
            ("Alpha", "Gamma"): ["c2"],
            ("Alpha", "Low"): ["c2"],
        }
    )

    rows = await scope.rank_sub_graph_relations(vdb, sub, "how", [1.0, 0.0], top_k=5)

    assert [(r["src_id"], r["tgt_id"]) for r in rows] == [
        orders[better],
        ("Alpha", "Gamma"),
    ]


class _Chunks:
    files = {"D1": "one.md", "D9": "nine.md"}

    def __init__(self, docs):
        self.docs = docs  # chunk id -> full_doc_id
        self.reads = []

    async def get_by_ids(self, ids):
        self.reads.append(list(ids))
        return [
            {"full_doc_id": self.docs[i], "file_path": self.files[self.docs[i]]}
            if i in self.docs
            else None
            for i in ids
        ]


@pytest.mark.asyncio
async def test_records_keep_only_the_chunks_and_files_of_the_selection(
    lightrag_log_records,
):
    sep = scope.GRAPH_FIELD_SEP
    sub = scope.SubGraph(relations={("A", "B"): ["p1"]})
    doc_scope = scope.DocScope(frozenset({"D1"}), ["p1", "p2"], sub)
    doc_scope.chunk_files.update({"p1": "pool.md", "p2": "pool.md"})
    records = [
        # In the sub-graph: its pool chunk, though source_id (capped) lacks it.
        {"src_tgt": ("B", "A"), "source_id": "x1", "file_path": "nine.md"},
        {"src_tgt": ("A", "C"), "source_id": f"x2{sep}p2"},  # names a pool chunk
        {"src_id": "A", "tgt_id": "D", "source_id": f"x3{sep}s1"},  # s1 is in D1
        {"src_tgt": ("A", "E"), "source_id": "x4"},  # only another document
        {"src_tgt": ("A", "F"), "source_id": "manual_creation"},  # no source
        {"src_tgt": ("A", "G"), "source_id": "gone"},  # chunk deleted
        {"entity_name": "Z", "source_id": "x4"},  # an entity, same rule
    ]
    text_chunks = _Chunks({"x1": "D9", "x2": "D9", "x3": "D9", "s1": "D1", "x4": "D9"})
    originals = [dict(r) for r in records]

    # Local retrieval's edges are checked first, by the same rule: those in
    # the sub-graph or naming a pool chunk pass unread.
    edges = [r for r in records if "src_tgt" in r]
    passed = await scope.keep_edges_mentioned_by_the_selection(
        edges, text_chunks, doc_scope
    )
    assert [e["src_tgt"] for e in passed] == [("B", "A"), ("A", "C")]
    assert text_chunks.reads == [["gone", "x4"]]

    kept = await scope.scope_records(records, text_chunks, doc_scope)

    assert [(r["source_id"], r["file_path"]) for r in kept] == [
        ("p1", "pool.md"),
        ("p2", "pool.md"),
        ("s1", "one.md"),
    ]
    assert records == originals  # copies; the graph's records are untouched
    # One more batch, of the chunks not read yet; pool chunks and
    # placeholders are never read.
    assert text_chunks.reads[1:] == [["s1", "x1", "x2", "x3"]]
    # The answers are kept for the checks that follow.
    await scope.read_chunk_docs(text_chunks, doc_scope, ["s1", "x4", "p1"])
    assert len(text_chunks.reads) == 2

    # The final check on merged chunks uses those answers, and logs a drop as
    # an error: upstream should never let one through.
    merged = [{"chunk_id": c} for c in ("p2", "x4", "s1", "gone")]
    assert scope.drop_chunks_outside(merged, doc_scope) == [
        {"chunk_id": "p2"},
        {"chunk_id": "s1"},
    ]
    assert len(text_chunks.reads) == 2
    errors = [r.getMessage() for r in lightrag_log_records if r.levelname == "ERROR"]
    assert len(errors) == 1 and "'x4', 'gone'" in errors[0]
