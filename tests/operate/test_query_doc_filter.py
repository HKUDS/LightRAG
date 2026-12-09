"""``QueryParam.doc_ids``: every chunk a query uses comes from the selection.

New file: no existing test covers the filter. The cache partition is pinned
in ``tests/llm/test_query_cache_kg_chunk_selection.py`` and the HTTP 400 /
hand-over from ``LightRAG`` in ``tests/api/routes/test_query_failure_status.py``.

The fixture corpus has two documents. Document B holds the best match for
every search, so an unfiltered query reaches it and a filter that leaks shows.
"""

import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightrag import operate
from lightrag.base import QueryParam
from lightrag.constants import DEFAULT_QUERY_PRIORITY
from lightrag.exceptions import QueryDocFilterError
from lightrag.operate import (
    QueryDocFilter,
    _get_edge_data,
    _get_vector_context,
    _merge_all_chunks,
    _perform_kg_search,
    _restrict_to_doc_filter,
    resolve_query_doc_filter,
)
from lightrag.utils import Tokenizer, compute_mdhash_id, make_relation_vdb_ids

pytestmark = pytest.mark.offline

SEP = "<SEP>"
A_FILTER = QueryDocFilter(
    ("doc-a",), frozenset({"a-1", "a-2"}), {"a-1": "a.md", "a-2": "a.md"}
)
CHUNKS = {
    "a-1": {"content": "alpha text", "file_path": "a.md", "vector": [1.0, 0.0]},
    "a-2": {"content": "alpha more", "file_path": "a.md", "vector": [0.6, 0.8]},
    "b-1": {"content": "beta text", "file_path": "b.md", "vector": [1.0, 0.0]},
}
# "Shared" names a chunk of each document, but its stored file_path lists only
# b.md: provenance must be rebuilt from the allowed chunks, not narrowed.
NODES = {
    "Beta": {"entity_type": "T", "source_id": "b-1", "file_path": "b.md"},
    "Shared": {"entity_type": "T", "source_id": f"b-1{SEP}a-2", "file_path": "b.md"},
    "Alpha": {"entity_type": "T", "source_id": "a-1", "file_path": "a.md"},
}
EDGES = {
    ("Beta", "Shared"): {"weight": 2.0, "source_id": "b-1", "file_path": "b.md"},
    ("Alpha", "Shared"): {"weight": 1.0, "source_id": "a-1", "file_path": "a.md"},
}


def _doc_status(rows):
    """``get_by_ids`` as PostgreSQL's: ``[]`` when no id matches, else one
    entry (``None`` when absent) per id."""

    def get_by_ids(ids):
        found = [rows.get(i) for i in ids]
        return found if any(found) else []

    return SimpleNamespace(get_by_ids=AsyncMock(side_effect=get_by_ids))


def _processed(chunks, file_path):
    return {"status": "processed", "chunks_list": chunks, "file_path": file_path}


# --------------------------------------------------------------------------- #
# Resolving doc_ids
# --------------------------------------------------------------------------- #


async def test_resolve_builds_the_union_of_the_documents_chunk_lists():
    status = _doc_status(
        {
            "doc-a": _processed(["a-1", "a-2"], "a.md"),
            "doc-b": _processed(["b-1"], "b.md"),
            # Processed with no chunks at all: accepted, it answers nothing.
            "doc-e": {**_processed([], "e.md"), "chunks_count": 0},
        }
    )

    # doc-b has no anchor rows (older data): its objects are found by search.
    full_entities = _doc_status({"doc-a": {"entity_names": ["Alpha", "Shared"]}})
    full_relations = _doc_status({"doc-a": {"relation_pairs": [["Alpha", "Shared"]]}})

    assert await resolve_query_doc_filter(status, None) is None
    doc_filter = await resolve_query_doc_filter(
        status, ["doc-b", " doc-a ", "doc-b"], full_entities, full_relations
    )

    assert doc_filter.doc_ids == ("doc-a", "doc-b")
    assert doc_filter.chunk_ids == {"a-1", "a-2", "b-1"}
    assert doc_filter.chunk_files == {"a-1": "a.md", "a-2": "a.md", "b-1": "b.md"}
    assert doc_filter.entity_names == {"Alpha", "Shared"}
    assert doc_filter.relation_pairs == {("Alpha", "Shared")}
    assert doc_filter.cache_key() == ("\n<doc_ids>\n", "doc-a", "doc-b")
    assert not doc_filter.entities_anchored and not doc_filter.relations_anchored
    only_a = await resolve_query_doc_filter(
        status, ["doc-a"], full_entities, full_relations
    )
    assert only_a.entities_anchored and only_a.relations_anchored
    # The anchors are optional: without them the filter still resolves.
    bare = await resolve_query_doc_filter(status, ["doc-a"])
    assert bare.chunk_ids == {"a-1", "a-2"} and not bare.entity_names
    assert not bare.entities_anchored
    assert (await resolve_query_doc_filter(status, ["doc-e"])).chunk_ids == set()
    # Any other row count would pair ids with the wrong rows: fail loudly.
    short = SimpleNamespace(get_by_ids=AsyncMock(return_value=[_processed([], "x")]))
    with pytest.raises(RuntimeError, match="returned 1 rows for 2 ids"):
        await resolve_query_doc_filter(short, ["doc-a", "doc-b"])


@pytest.mark.parametrize(
    "doc_ids, message",
    [
        pytest.param([], "empty", id="empty-list"),
        pytest.param(["  "], "empty", id="blank-ids"),
        pytest.param("doc-a", "must be a list", id="a-string"),
        pytest.param(["doc-a", "doc-x"], r"unknown: \['doc-x'\]", id="unknown"),
        # No id matches: PostgreSQL returns [] rather than a None per id.
        pytest.param(
            ["doc-x", "doc-y"], r"unknown: \['doc-x', 'doc-y'\]", id="all-unknown"
        ),
        pytest.param(["doc-l"], r"doc-l \(no chunk list; reprocess it\)", id="legacy"),
        # No count recorded either: only a count of 0 proves "no chunks".
        pytest.param(["doc-m"], r"doc-m \(no chunk list", id="legacy-no-count"),
        pytest.param(["doc-p"], r"doc-p \(pending\)", id="pending"),
        pytest.param(
            ["doc-n"], r"doc-n \(no chunk list; reprocess it\)", id="no-chunk-list"
        ),
    ],
)
async def test_resolve_refuses_ids_it_cannot_answer_from(doc_ids, message):
    status = _doc_status(
        {
            "doc-a": _processed(["a-1"], "a.md"),
            "doc-p": {"status": "pending", "chunks_list": [], "file_path": "p.md"},
            "doc-n": {"status": "processed", "file_path": "n.md"},
            # Processed before chunk lists were recorded: the list defaults to [].
            "doc-l": {**_processed([], "l.md"), "chunks_count": 3},
            "doc-m": _processed([], "m.md"),
        }
    )
    with pytest.raises(QueryDocFilterError, match=message):
        await resolve_query_doc_filter(status, doc_ids)


def test_restrict_keeps_records_with_an_allowed_chunk_and_rebuilds_provenance():
    records = [{"entity_name": name, **props} for name, props in NODES.items()]

    assert _restrict_to_doc_filter(records, None) is records
    kept = _restrict_to_doc_filter(records, A_FILTER)

    assert [r["entity_name"] for r in kept] == ["Shared", "Alpha"]
    assert kept[0]["source_id"] == "a-2"
    # Rebuilt from a-2's document, although the stored list named only b.md.
    assert kept[0]["file_path"] == "a.md"
    assert records[1]["source_id"] == f"b-1{SEP}a-2"  # the input is not mutated


# --------------------------------------------------------------------------- #
# The search stage, per mode
# --------------------------------------------------------------------------- #


class _Graph:
    global_config: dict = {}

    def __init__(self, nodes=NODES, edges=EDGES):
        self.nodes, self.edges = nodes, edges
        self.node_reads, self.edge_reads = [], []

    async def get_nodes_batch(self, names):
        self.node_reads.append(len(names))
        return {n: dict(self.nodes[n]) for n in names if n in self.nodes}

    async def node_degrees_batch(self, names):
        return {n: 1 for n in names}

    async def get_ranked_edges_batch(self, names, limit):
        edges = [(s, t, 1) for (s, t) in self.edges if s in names or t in names]
        return edges, len(edges)

    async def get_edges_batch(self, pairs):
        self.edge_reads.append(len(pairs))
        return {
            (p["src"], p["tgt"]): dict(self.edges[(p["src"], p["tgt"])])
            for p in pairs
            if (p["src"], p["tgt"]) in self.edges
        }


def _vdb(rows):
    vdb = MagicMock()
    vdb.cosine_better_than_threshold = 0.0
    vdb.query = AsyncMock(return_value=rows)
    return vdb


def _chunks_vdb():
    vdb = _vdb(
        [
            {"id": i, **{k: v for k, v in CHUNKS[i].items() if k != "vector"}}
            for i in ("b-1", "a-1")
        ]
    )
    vdb.get_vectors_by_ids = AsyncMock(
        side_effect=lambda ids: {i: CHUNKS[i]["vector"] for i in ids}
    )
    # Rows without an id field, as PostgreSQL's raw table rows: the filter
    # must line them up by position.
    vdb.get_by_ids = AsyncMock(
        side_effect=lambda ids: [
            {
                "content": CHUNKS[i]["content"],
                "file_path": CHUNKS[i]["file_path"],
            }
            for i in ids
        ]
    )
    vdb.embedding_func = AsyncMock(side_effect=_embed)
    return vdb


async def _embed(texts, **_kwargs):
    return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


async def _search(mode, doc_filter):
    text_chunks_db = MagicMock()
    text_chunks_db.embedding_func = AsyncMock(side_effect=_embed)
    text_chunks_db.global_config = {"kg_chunk_pick_method": "WEIGHT"}
    entities_vdb = _vdb([{"entity_name": n} for n in NODES])
    relationships_vdb = _vdb([{"src_id": s, "tgt_id": t} for (s, t) in EDGES])
    result = await _perform_kg_search(
        query="who is alpha",
        ll_keywords="alpha",
        hl_keywords="relations",
        knowledge_graph_inst=_Graph(),
        entities_vdb=entities_vdb,
        relationships_vdb=relationships_vdb,
        text_chunks_db=text_chunks_db,
        query_param=QueryParam(mode=mode, top_k=2, chunk_top_k=2),
        chunks_vdb=_chunks_vdb(),
        doc_filter=doc_filter,
    )
    used = set()
    for record in result["final_entities"] + result["final_relations"]:
        used.update(record["source_id"].split(SEP))
    used.update(c["chunk_id"] for c in result["vector_chunks"])
    searched = [
        v.query.call_args.kwargs["top_k"]
        for v in (entities_vdb, relationships_vdb)
        if v.query.called
    ]
    return result, used, searched


@pytest.mark.parametrize("mode", ["local", "global", "hybrid", "mix"])
async def test_kg_search_returns_only_the_selected_documents_chunks(mode):
    _, unfiltered, searched = await _search(mode, None)
    assert "b-1" in unfiltered  # the setup reaches the excluded document
    assert set(searched) == {2}

    result, used, searched = await _search(mode, A_FILTER)

    assert used and used <= A_FILTER.chunk_ids
    assert result["final_entities"] or result["final_relations"]
    # Over-fetched, so a narrow selection still fills top_k.
    assert set(searched) == {2 * operate.DOC_FILTER_OVERFETCH}
    for record in result["final_entities"] + result["final_relations"]:
        assert record["file_path"] == "a.md"


# Twelve document-B objects outscore everything of document A, so the 5x
# search (top_k=2 -> 10 hits) never reaches A's "Alpha". The anchors name it.
NOISE = [f"Noise-{i}" for i in range(12)]
ANCHOR_NODES = {
    **NODES,
    **{n: {"entity_type": "T", "source_id": "b-1", "file_path": "b.md"} for n in NOISE},
}
ANCHOR_EDGES = {
    **EDGES,
    **{
        (n, "Beta"): {"weight": 1.0, "source_id": "b-1", "file_path": "b.md"}
        for n in NOISE
    },
}
TOP, LOW = [1.0, 0.0], [0.6, 0.8]  # cosine 1.0 and 0.6 against the query


def _scored_vdb(rows, hit_ids):
    """A store holding ``rows`` (id -> (record, vector)) whose search
    returns ``hit_ids``. Hits carry no ``id``, as PostgreSQL's entity and
    relation searches return none: ids must be computed from names."""
    vdb = MagicMock()
    vdb.cosine_better_than_threshold = 0.0
    vdb.query = AsyncMock(
        side_effect=lambda _q, top_k, **_kw: [dict(rows[i][0]) for i in hit_ids][:top_k]
    )
    vdb.get_vectors_by_ids = AsyncMock(
        side_effect=lambda ids: {i: rows[i][1] for i in ids if i in rows}
    )
    vdb.embedding_func = AsyncMock(side_effect=_embed)
    return vdb


def _ent(name, vector):
    return compute_mdhash_id(name, prefix="ent-"), ({"entity_name": name}, vector)


def _rel(src, tgt, vector):
    rel_id = make_relation_vdb_ids(src, tgt)[0]
    return rel_id, ({"src_id": src, "tgt_id": tgt}, vector)


@pytest.mark.parametrize("mode", ["local", "global"])
@pytest.mark.parametrize(
    "anchors, alpha_is_a_hit, found, searches, graph_pages",
    [
        # Every anchor has a vector: no search, only the anchors are read.
        pytest.param("current", False, True, [], [1], id="anchors-find-it"),
        # The anchors also name the twelve B objects (an anchor is a superset):
        # they outrank Alpha and fail the source_id check, so the graph is
        # read in doubling pages (2, 4, then the last 7) to reach Alpha.
        pytest.param("superset", False, True, [], [2, 4, 7], id="paged-graph-reads"),
        # The search alone: A's objects rank below the cut (the known limit).
        pytest.param("none", False, False, ["wide"], [2, 4, 4], id="no-anchors"),
        # A rename left the anchor naming "Gone", which has no vector: the
        # 5x search runs and finds "Alpha" at rank 6.
        pytest.param("stale", True, True, ["wide"], [2, 4, 4], id="stale-anchors"),
        # A document without an anchor row: its objects need the search too.
        pytest.param(
            "incomplete", False, True, ["wide"], [2, 4, 5], id="unanchored-doc"
        ),
        # DOC_FILTER_EXACT_LIMIT = 1 counts objects: one relation is stored
        # under two ids (both endpoint orders) and still ranks exactly.
        pytest.param("limit-1", False, True, [], [1], id="at-the-limit"),
        # DOC_FILTER_EXACT_LIMIT = 0: past it, the 5x search alone.
        pytest.param("limit-0", False, False, ["wide"], [2, 4, 4], id="past-the-limit"),
    ],
)
async def test_anchors_find_selected_objects_the_search_ranks_out(
    monkeypatch, mode, anchors, alpha_is_a_hit, found, searches, graph_pages
):
    if anchors.startswith("limit-"):
        monkeypatch.setattr(operate, "DOC_FILTER_EXACT_LIMIT", int(anchors[-1]))
    entities = dict(
        [_ent(n, TOP) for n in NOISE] + [_ent("Alpha", LOW), _ent("Shared", LOW)]
    )
    relations = dict(
        [_rel(n, "Beta", TOP) for n in NOISE] + [_rel("Alpha", "Shared", LOW)]
    )
    ent_hits = [k for k, (r, _) in entities.items() if r["entity_name"] in NOISE]
    rel_hits = [k for k, (r, _) in relations.items() if r["src_id"] in NOISE]
    if alpha_is_a_hit:  # rank 6: outside top_k=2, inside the 5x search
        ent_hits.insert(5, compute_mdhash_id("Alpha", prefix="ent-"))
        rel_hits.insert(5, make_relation_vdb_ids("Alpha", "Shared")[0])
    names = {"none": set(), "stale": {"Gone"}, "superset": {"Alpha", *NOISE}}.get(
        anchors, {"Alpha"}
    )
    pairs = {
        "none": set(),
        "stale": {("Gone", "X")},
        "superset": {("Alpha", "Shared"), *((n, "Beta") for n in NOISE)},
    }.get(anchors, {("Alpha", "Shared")})
    doc_filter = QueryDocFilter(
        A_FILTER.doc_ids,
        A_FILTER.chunk_ids,
        A_FILTER.chunk_files,
        frozenset(names),
        frozenset(pairs),
        entities_anchored=anchors != "incomplete",
        relations_anchored=anchors != "incomplete",
    )
    text_chunks_db = MagicMock()
    text_chunks_db.global_config = {"kg_chunk_pick_method": "WEIGHT"}
    entities_vdb = _scored_vdb(entities, ent_hits)
    relationships_vdb = _scored_vdb(relations, rel_hits)
    graph = _Graph(ANCHOR_NODES, ANCHOR_EDGES)

    result = await _perform_kg_search(
        query="who is alpha",
        ll_keywords="alpha",
        hl_keywords="relations",
        knowledge_graph_inst=graph,
        entities_vdb=entities_vdb,
        relationships_vdb=relationships_vdb,
        text_chunks_db=text_chunks_db,
        query_param=QueryParam(mode=mode, top_k=2),
        chunks_vdb=_chunks_vdb(),
        doc_filter=doc_filter,
    )

    if mode == "local":
        got = "Alpha" in {e["entity_name"] for e in result["final_entities"]}
    else:
        got = ("Alpha", "Shared") in {
            (r["src_id"], r["tgt_id"]) for r in result["final_relations"]
        }
    assert got == found
    searched_vdb = entities_vdb if mode == "local" else relationships_vdb
    searched = searched_vdb.query
    # Ranking the anchors embeds the query (the setup's pre-compute fails),
    # at query priority; the 5x search alone leaves it to the store.
    assert [c.kwargs for c in searched_vdb.embedding_func.call_args_list] == (
        []
        if anchors in ("none", "limit-0")
        else [{"context": "query", "_priority": DEFAULT_QUERY_PRIORITY}]
    )
    wide = 2 * operate.DOC_FILTER_OVERFETCH
    assert [c.kwargs["top_k"] for c in searched.call_args_list] == [
        wide for _ in searches
    ]
    # The first graph reads are the candidate pages (later ones expand them).
    reads = graph.node_reads if mode == "local" else graph.edge_reads
    assert reads[: len(graph_pages)] == graph_pages
    for record in result["final_entities"] + result["final_relations"]:
        assert set(record["source_id"].split(SEP)) <= A_FILTER.chunk_ids


@pytest.mark.parametrize("store_waits", [True, False], ids=["server", "in-process"])
async def test_vector_fetches_overlap_up_to_the_cap_and_share_the_loop(
    monkeypatch, store_waits
):
    """No test above can see how batches are scheduled, only what they fetch."""
    monkeypatch.setattr(operate, "DOC_FILTER_FETCH_BATCH", 1)
    monkeypatch.setattr(operate, "DOC_FILTER_FETCH_CONCURRENCY", 2)
    in_flight, peak, turns_seen, turns = 0, 0, [], 0

    async def get_vectors_by_ids(ids):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        turns_seen.append(turns)
        if store_waits:  # a server store: the fetch waits on the network
            await asyncio.sleep(0)
        in_flight -= 1
        return {i: [1.0, 0.0] for i in ids}

    async def other_request():  # counts the turns it gets meanwhile
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    ticker = asyncio.ensure_future(other_request())
    try:
        scores = await operate._score_vdb_ids(
            SimpleNamespace(get_vectors_by_ids=get_vectors_by_ids),
            [f"v{i}" for i in range(5)],
            [1.0, 0.0],
        )
    finally:
        ticker.cancel()

    assert scores == {f"v{i}": 1.0 for i in range(5)}
    if store_waits:
        assert peak == 2  # overlapped, and never past the cap
    else:  # nothing waits, yet another request runs after every 2 batches
        assert max(Counter(turns_seen).values()) == 2, turns_seen


async def test_a_failed_vector_fetch_cancels_the_rest_and_raises_as_is(monkeypatch):
    monkeypatch.setattr(operate, "DOC_FILTER_FETCH_BATCH", 1)
    cancelled, never = [], asyncio.Event()

    async def get_vectors_by_ids(ids):
        if ids == ["v0"]:
            await asyncio.sleep(0)
            raise ValueError("store down")
        try:
            await never.wait()
        except asyncio.CancelledError:
            cancelled.append(ids[0])
            raise

    # Bounded: if the rest were left running, cleanup would wait forever.
    with pytest.raises(ValueError, match="store down"):
        await asyncio.wait_for(
            operate._score_vdb_ids(
                SimpleNamespace(get_vectors_by_ids=get_vectors_by_ids),
                ["v0", "v1", "v2", "v3"],
                [1.0, 0.0],
            ),
            timeout=5,
        )
    assert sorted(cancelled) == ["v1", "v2", "v3"]


async def test_a_relation_stored_under_both_orders_takes_one_top_k_place():
    """Legacy custom-KG data: both endpoint orders have a vector."""
    nodes = {
        n: {"entity_type": "T", "source_id": "a-1", "file_path": "a.md"}
        for n in ("Alpha", "Shared", "Gamma")
    }
    edges = {
        ("Alpha", "Shared"): {"weight": 1.0, "source_id": "a-1", "file_path": "a.md"},
        ("Alpha", "Gamma"): {"weight": 1.0, "source_id": "a-2", "file_path": "a.md"},
    }
    forward, backward = make_relation_vdb_ids("Alpha", "Shared")
    row = {"src_id": "Alpha", "tgt_id": "Shared"}
    rows = {
        forward: (row, TOP),
        backward: (row, TOP),
        _rel("Alpha", "Gamma", LOW)[0]: ({"src_id": "Alpha", "tgt_id": "Gamma"}, LOW),
    }
    doc_filter = QueryDocFilter(
        A_FILTER.doc_ids,
        A_FILTER.chunk_ids,
        A_FILTER.chunk_files,
        relation_pairs=frozenset({("Alpha", "Shared"), ("Alpha", "Gamma")}),
        relations_anchored=True,
    )

    edge_datas, _ = await _get_edge_data(
        "relations",
        _Graph(nodes, edges),
        _scored_vdb(rows, []),
        QueryParam(top_k=2),
        query_embedding=[1.0, 0.0],
        doc_filter=doc_filter,
    )

    assert [(e["src_id"], e["tgt_id"]) for e in edge_datas] == [
        ("Alpha", "Shared"),
        ("Alpha", "Gamma"),
    ]


# --------------------------------------------------------------------------- #
# Vector chunks: exact ranking for a small selection, over-fetch for a large one
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("exact", [True, False], ids=["exact", "overfetch"])
async def test_vector_context_ranks_only_the_selected_chunks(monkeypatch, exact):
    if exact:  # vectors are fetched a batch at a time, never all at once
        monkeypatch.setattr(operate, "DOC_FILTER_FETCH_BATCH", 1)
    else:
        monkeypatch.setattr(operate, "DOC_FILTER_EXACT_LIMIT", 1)
    vdb = _chunks_vdb()

    chunks = await _get_vector_context(
        "q", vdb, QueryParam(chunk_top_k=1), [1.0, 0.0], doc_filter=A_FILTER
    )

    # b-1 ties a-1 for the best score and is listed first by the store.
    assert [c["chunk_id"] for c in chunks] == ["a-1"]
    if exact:
        vdb.query.assert_not_called()
        fetched = [c.args[0] for c in vdb.get_vectors_by_ids.call_args_list]
        assert fetched == [["a-1"], ["a-2"]]
    else:
        assert vdb.query.call_args.kwargs["top_k"] == operate.DOC_FILTER_OVERFETCH


async def test_exact_ranking_orders_by_similarity_and_applies_the_threshold():
    vdb = _chunks_vdb()
    vdb.cosine_better_than_threshold = 0.5
    # cos(a-1) = 0.0, cos(a-2) = 0.8 against this query vector.
    chunks = await _get_vector_context(
        "q", vdb, QueryParam(chunk_top_k=5), [0.0, 1.0], doc_filter=A_FILTER
    )
    assert [c["chunk_id"] for c in chunks] == ["a-2"]
    # Zero and non-finite vectors score 0, as lightrag.utils.cosine_similarity.
    assert operate._cosine_scores(
        [1.0, 0.0], {"n": [float("nan"), 1.0], "z": [0.0, 0.0]}
    ) == {"n": 0.0, "z": 0.0}


# --------------------------------------------------------------------------- #
# The last check before reranking, and naive mode end to end
# --------------------------------------------------------------------------- #


async def test_merge_drops_and_logs_a_chunk_from_outside_the_selection(
    lightrag_log_records,
):
    vector_chunks = [
        {"chunk_id": "b-1", "content": "beta", "file_path": "b.md"},
        {"chunk_id": "a-1", "content": "alpha", "file_path": "a.md"},
    ]

    unfiltered = await _merge_all_chunks([], [], vector_chunks)
    merged = await _merge_all_chunks([], [], vector_chunks, doc_filter=A_FILTER)

    assert [c["chunk_id"] for c in unfiltered] == ["b-1", "a-1"]
    assert [c["chunk_id"] for c in merged] == ["a-1"]
    assert any("dropped 1 chunk" in r.getMessage() for r in lightrag_log_records)


class _CharTokenizer:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


async def test_naive_query_context_holds_only_the_selected_documents():
    config = {
        "tokenizer": Tokenizer("char", _CharTokenizer()),
        "role_llm_funcs": {"query": AsyncMock()},
    }
    param = QueryParam(mode="naive", only_need_context=True, enable_rerank=False)

    unfiltered = await operate.naive_query("q", _chunks_vdb(), param, config)
    vdb = _chunks_vdb()
    filtered = await operate.naive_query("q", vdb, param, config, doc_filter=A_FILTER)

    assert "beta text" in unfiltered.content
    assert "beta text" not in filtered.content
    assert "alpha text" in filtered.content
    # The query is embedded here, not by the store: at query priority, as
    # every store's own search does.
    assert vdb.embedding_func.call_args.kwargs == {
        "context": "query",
        "_priority": DEFAULT_QUERY_PRIORITY,
    }
