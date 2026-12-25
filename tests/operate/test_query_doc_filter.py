"""QueryParam.doc_ids in the query layer: validation before retrieval, and the
graph modes' retrieval from the selected documents (the helpers themselves are
pinned in tests/test_query_doc_scope.py). New because no test drove the
validation: the tests of lightrag/query_validation.py check request fields
with no storage behind them, and no graph-mode test could take a selection.
The filter handed to the chunk search, and the check that drops a chunk from
outside the selection, are pinned with the other _get_vector_context tests in
test_operate_vector_context.py."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.base import DocStatus, QueryParam
from lightrag.exceptions import QueryDocFilterError
from lightrag.operate import (
    kg_query,
    normalize_query_doc_ids,
    validate_query_doc_ids,
)

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

_STATUS = {
    "doc-a": DocStatus.PROCESSED,
    "doc-b": DocStatus.PROCESSED,
    "doc-p": DocStatus.PENDING,
    "doc-f": DocStatus.FAILED,
}


def _doc_status():
    # get_docs_by_ids: a mapping of the ids confirmed to exist.
    return SimpleNamespace(
        get_docs_by_ids=AsyncMock(
            side_effect=lambda ids, strict: {
                i: SimpleNamespace(status=_STATUS[i]) for i in ids if i in _STATUS
            }
        )
    )


def _chunks_vdb(reason=None):
    return SimpleNamespace(doc_filter_unavailable=lambda: reason)


@pytest.mark.parametrize(
    "doc_ids, expected",
    [
        # Custom ids are stored verbatim, so padding is part of the id; only
        # blank entries are dropped.
        pytest.param(
            ["doc-b", " doc-a ", "doc-b", "  "], (" doc-a ", "doc-b"), id="exact"
        ),
        pytest.param(("doc-a",), ("doc-a",), id="tuple"),
    ],
)
async def test_doc_ids_are_normalized(doc_ids, expected):
    assert normalize_query_doc_ids(doc_ids) == expected


@pytest.mark.parametrize(
    "doc_ids, message",
    [
        pytest.param([], "doc_ids is empty", id="empty"),
        pytest.param(["  ", ""], "doc_ids is empty", id="blank"),
        pytest.param("doc-a", "must be a list", id="string"),
        pytest.param({"doc-a": 1}, "must be a list", id="dict"),
    ],
)
async def test_doc_ids_that_name_nothing_are_refused(doc_ids, message):
    with pytest.raises(QueryDocFilterError, match=message):
        normalize_query_doc_ids(doc_ids)


@pytest.mark.parametrize("mode", ["naive", "local", "global", "hybrid", "mix"])
async def test_valid_doc_ids_are_returned_normalized(mode):
    doc_status = _doc_status()

    got = await validate_query_doc_ids(
        QueryParam(mode=mode, doc_ids=["doc-b", "doc-a"]), doc_status, _chunks_vdb()
    )

    assert got == ("doc-a", "doc-b")
    doc_status.get_docs_by_ids.assert_awaited_once_with(["doc-a", "doc-b"], strict=True)


@pytest.mark.parametrize(
    "mode, doc_ids, reason, message",
    [
        pytest.param("bypass", ["doc-a"], None, "mode='bypass'", id="bypass"),
        # A KG mode gets as far as the storage check.
        pytest.param(
            "mix", ["doc-a"], "X cannot filter", "X cannot filter", id="storage"
        ),
        pytest.param(
            "naive",
            ["doc-a", "doc-x", "doc-p", "doc-f"],
            None,
            "unknown: ['doc-x']; not processed: ['doc-f (failed)', 'doc-p (pending)']",
            id="unknown-and-unready",
        ),
    ],
)
async def test_doc_ids_that_cannot_be_answered_are_refused_before_retrieval(
    mode, doc_ids, reason, message
):
    doc_status = _doc_status()

    with pytest.raises(QueryDocFilterError) as info:
        await validate_query_doc_ids(
            QueryParam(mode=mode, doc_ids=doc_ids), doc_status, _chunks_vdb(reason)
        )

    assert message in str(info.value)
    # The mode and the storage are refused without reading doc_status.
    assert doc_status.get_docs_by_ids.await_count == (
        0 if mode == "bypass" or reason else 1
    )


async def test_a_failed_doc_status_read_is_raised_not_reported_as_unknown_ids():
    doc_status = SimpleNamespace(
        get_docs_by_ids=AsyncMock(side_effect=ConnectionError("doc_status down"))
    )

    with pytest.raises(ConnectionError, match="doc_status down"):
        await validate_query_doc_ids(
            QueryParam(mode="naive", doc_ids=["doc-a", "doc-b"]),
            doc_status,
            _chunks_vdb(),
        )


async def test_unset_doc_ids_read_nothing():
    doc_status = _doc_status()

    assert (
        await validate_query_doc_ids(QueryParam(mode="mix"), doc_status, None) is None
    )
    doc_status.get_docs_by_ids.assert_not_awaited()


@pytest.mark.parametrize("missing", ["chunks_vdb", "chunk_kg_refs"])
async def test_kg_query_without_the_scope_stores_refuses_doc_ids(missing):
    # A direct caller that does not hand over both stores must not get an
    # unfiltered answer. None storages and config: any retrieval step would
    # fail differently.
    stores = {"chunks_vdb": object(), "chunk_kg_refs": object(), missing: None}
    with pytest.raises(QueryDocFilterError, match="chunk_kg_refs forward index"):
        await kg_query(
            "q",
            None,
            None,
            None,
            None,
            QueryParam(mode="mix", doc_ids=["doc-a"]),
            {},
            **stores,
        )


# --------------------------------------------------------------------------- #
# Local and global retrieval on the sub-graph (operate's call sites)
# --------------------------------------------------------------------------- #


class _Vdb:
    cosine_better_than_threshold = 0.1

    def __init__(self, rows):
        self.rows = rows  # vector id -> (row, vector)
        self.searched = False

    async def query(self, *args, **kwargs):  # the unfiltered search
        self.searched = True
        return []

    async def get_vectors_by_ids(self, ids):
        return {i: self.rows[i][1] for i in ids if i in self.rows}

    async def get_by_ids_strict(self, ids):
        return [dict(self.rows[i][0]) if i in self.rows else None for i in ids]


class _Chunks:
    async def get_by_ids(self, ids):
        docs = {"sel-2": "doc-a", "far-1": "doc-z"}
        return [{"full_doc_id": docs[i]} if i in docs else None for i in ids]


@pytest.fixture
async def _graph(tmp_path):
    from lightrag.kg.networkx_impl import NetworkXStorage
    from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

    finalize_share_data()
    initialize_share_data()
    graph = NetworkXStorage(
        namespace="chunk_entity_relation",
        workspace="ws",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=None,
    )
    await graph.initialize()
    for name in ("Alpha", "Beta", "Gamma", "Far"):
        await graph.upsert_node(name, {"entity_id": name, "source_id": "pool-1"})
    edges = {
        ("Alpha", "Beta"): "far-1",  # in the sub-graph
        ("Alpha", "Gamma"): "sel-2",  # a selected chunk outside the pool
        ("Alpha", "Far"): "far-1",  # only another document names it
        ("Beta", "Gamma"): "far-1",  # in the sub-graph; Gamma is not
    }
    for (a, b), source in edges.items():
        await graph.upsert_edge(a, b, {"weight": 1.0, "source_id": source})
    yield graph
    finalize_share_data()


async def test_local_and_global_retrieval_run_on_the_sub_graph(_graph):
    from lightrag import query_doc_scope as scope
    from lightrag.operate import _get_edge_data, _get_node_data
    from lightrag.utils import compute_mdhash_id, make_relation_vdb_ids

    sub = scope.SubGraph(
        entities={"Alpha": ["pool-1"], "Beta": ["pool-1"]},
        relations={("Alpha", "Beta"): ["pool-1"], ("Beta", "Gamma"): ["pool-1"]},
    )
    doc_scope = scope.DocScope(frozenset({"doc-a"}), ["pool-1"], sub)
    entities_vdb = _Vdb(
        {
            compute_mdhash_id(n, prefix="ent-"): ({"entity_name": n}, [1.0, 0.0])
            for n in ("Alpha", "Beta", "Gamma", "Far")
        }
    )
    relationships_vdb = _Vdb(
        {
            make_relation_vdb_ids(a, b)[0]: ({"src_id": a, "tgt_id": b}, v)
            for a, b, v in (
                ("Alpha", "Beta", [1.0, 0.0]),
                ("Beta", "Gamma", [1.0, 0.2]),
                ("Alpha", "Gamma", [1.0, 0.0]),
            )
        }
    )
    param = QueryParam(top_k=10)

    entities, relations = await _get_node_data(
        "who", _graph, entities_vdb, param, [1.0, 0.0], doc_scope, _Chunks()
    )
    # Only the sub-graph's entities. Their edges are checked here, before the
    # merge with global relations, so a dropped one takes no place in it: the
    # edge to Far is named by another document only, the edge to Gamma by a
    # selected chunk.
    assert sorted(e["entity_name"] for e in entities) == ["Alpha", "Beta"]
    assert sorted(r["src_tgt"] for r in relations) == [
        ("Alpha", "Beta"),
        ("Alpha", "Gamma"),
        ("Beta", "Gamma"),
    ]

    relations, entities = await _get_edge_data(
        "how", _graph, relationships_vdb, param, [1.0, 0.0], doc_scope
    )
    # Only the sub-graph's relations; Gamma is not in the sub-graph's entities.
    assert [(r["src_id"], r["tgt_id"]) for r in relations] == [
        ("Alpha", "Beta"),
        ("Beta", "Gamma"),
    ]
    assert [e["entity_name"] for e in entities] == ["Alpha", "Beta"]
    assert not entities_vdb.searched and not relationships_vdb.searched


class _ChunkStore:
    """text_chunks: doc-a is selected, doc-z is not."""

    rows = {
        "pool-1": {"content": "pool text", "full_doc_id": "doc-a", "file_path": "a.md"},
        "sel-2": {
            "content": "selected text",
            "full_doc_id": "doc-a",
            "file_path": "a.md",
        },
        "far-1": {"content": "far text", "full_doc_id": "doc-z", "file_path": "z.md"},
        **{
            f"extra-{i}": {
                "content": f"extra text {i}",
                "full_doc_id": "doc-a",
                "file_path": "a.md",
            }
            for i in (1, 2, 3)
        },
    }

    def __init__(self):
        from lightrag.utils import Tokenizer

        class _Characters:
            def encode(self, content):
                return [ord(c) for c in content]

            def decode(self, tokens):
                return "".join(chr(t) for t in tokens)

        self.global_config = {
            "tokenizer": Tokenizer("characters", _Characters()),
            "kg_chunk_pick_method": "WEIGHT",
        }

    async def embedding_func(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

    async def get_by_ids(self, ids):
        return [dict(self.rows[i], id=i) if i in self.rows else None for i in ids]


class _FilteredChunksVdb:
    cosine_better_than_threshold = 0.1

    def __init__(self):
        self.calls = []

    async def query(self, text, top_k, query_embedding=None, *, doc_ids=None):
        self.calls.append((text, top_k, tuple(doc_ids), query_embedding is not None))
        if "doc-a" not in doc_ids:
            return []
        # The question's search also finds chunks that name nothing.
        ids = ["pool-1"] + (["extra-1", "extra-2", "extra-3"] if text == _Q else [])
        return [dict(_ChunkStore.rows[i], id=i) for i in ids]


class _Refs:
    async def get_by_ids(self, ids):
        rows = {
            "pool-1": {
                "entity_names": ["Alpha", "Beta"],
                "relation_pairs": [["Alpha", "Beta"]],
            }
        }
        return [rows.get(i) for i in ids]


_Q = "what links them"


async def _query_selection(
    graph, mode, *, strict=False, cache=None, pick="WEIGHT", manual_edge=False
):
    """A doc_ids=["doc-a"] context over a graph doc-z also contributed to."""
    from lightrag.utils import compute_mdhash_id, make_relation_vdb_ids

    _graph = graph

    sep = "<SEP>"
    # Alpha and its edge to Beta were also extracted from doc-z.
    await _graph.upsert_node(
        "Alpha",
        {
            "entity_id": "Alpha",
            "source_id": f"pool-1{sep}far-1",
            "file_path": f"a.md{sep}z.md",
            "description": "excluded entity",
            "entity_type": "excluded type",
        },
    )
    await _graph.upsert_edge(
        "Alpha",
        "Beta",
        {
            "weight": 1.0,
            "source_id": "" if manual_edge else "far-1",
            "file_path": "z.md",
            "description": "Manual edge" if manual_edge else "excluded relation",
            "keywords": "handwritten" if manual_edge else "excluded keywords",
        },
    )
    entities_vdb = _Vdb(
        {
            compute_mdhash_id(n, prefix="ent-"): ({"entity_name": n}, [1.0, 0.0])
            for n in ("Alpha", "Beta", "Gamma", "Far")
        }
    )
    relationships_vdb = _Vdb(
        {
            make_relation_vdb_ids(a, b)[0]: ({"src_id": a, "tgt_id": b}, [1.0, 0.0])
            for a, b in (("Alpha", "Beta"), ("Alpha", "Far"), ("Beta", "Gamma"))
        }
    )
    chunks_vdb = _FilteredChunksVdb()
    text_chunks = _ChunkStore()

    chunks_vdb.get_vectors_by_ids = AsyncMock(
        side_effect=lambda ids: {cid: [1.0, 0.0] for cid in ids}
    )
    text_chunks.rows = {
        cid: dict(row, llm_cache_list=[f"default:extract:{cid}"])
        for cid, row in text_chunks.rows.items()
    }
    model = AsyncMock()
    text_chunks.global_config.update(
        kg_chunk_pick_method=pick, role_llm_funcs={"query": model, "keyword": model}
    )
    result = await kg_query(
        _Q,
        _graph,
        entities_vdb,
        relationships_vdb,
        text_chunks,
        QueryParam(
            mode=mode,
            top_k=10,
            chunk_top_k=3,
            doc_ids=["doc-a"],
            include_retrieval_diagnostics=True,
            ll_keywords=["who"],
            hl_keywords=["how"],
            only_need_context=True,
            doc_ids_strict=strict,
        ),
        text_chunks.global_config,
        hashing_kv=cache,
        chunks_vdb=chunks_vdb,
        chunk_kg_refs=_Refs(),
    )
    model.assert_not_awaited()
    assert not entities_vdb.searched and not relationships_vdb.searched
    return result, chunks_vdb


@pytest.mark.parametrize("mode", ["local", "global", "mix"])
async def test_a_kg_query_answers_from_the_selected_documents_only(_graph, mode):
    result, chunks_vdb = await _query_selection(_graph, mode)

    data = result.raw_data["data"]
    assert "excluded entity" in result.content and "excluded relation" in result.content
    # Alpha~Beta keeps its place through the pool chunk that names it; local
    # retrieval adds Alpha~Gamma, which a selected chunk names; doc-z's text,
    # file and edges (Alpha~Far, Beta~Gamma) never show.
    local = mode != "global"
    assert "far text" not in result.content and "z.md" not in result.content
    retrieved = result.raw_data["metadata"]["retrieval_diagnostics"]["retrieved"]
    if mode == "mix":
        # Its vector chunks: the question's own filtered search, cut to
        # chunk_top_k (pool-1 is also an entity chunk, tracked as that).
        ids = {r["chunk_id"] for r in retrieved}
        assert {"pool-1", "extra-1", "extra-2"} <= ids and "extra-3" not in ids
    else:
        assert sorted(c["content"] for c in data["chunks"]) == (
            ["pool text", "selected text"] if local else ["pool text"]
        )
    assert sorted((e["entity_name"], e["file_path"]) for e in data["entities"]) == [
        ("Alpha", "a.md"),
        ("Beta", "a.md"),
    ]
    assert sorted(
        (r["src_id"], r["tgt_id"], r["file_path"]) for r in data["relationships"]
    ) == [("Alpha", "Beta", "a.md")] + ([("Alpha", "Gamma", "a.md")] if local else [])
    # The pool searches: the question plus each keyword list the mode uses,
    # each widened, all filtered, all embedded in the query's one batch (the
    # question too, though the WEIGHT pick alone would not embed it).
    texts = {"local": [_Q, "who"], "global": [_Q, "how"]}
    expected = texts.get(mode, [_Q, "who", "how"])
    assert sorted(chunks_vdb.calls) == sorted(
        (t, 15, ("doc-a",), True) for t in expected
    )


async def test_a_chunk_from_outside_the_selection_never_reaches_the_context(
    _graph, monkeypatch, lightrag_log_records
):
    # An upstream defect: records keep every chunk of their source_id.
    from lightrag import query_doc_scope as scope

    async def keep_all(records, *_args):
        return records

    monkeypatch.setattr(scope, "scope_records", keep_all)

    result, _ = await _query_selection(_graph, "local")

    assert "far text" not in {c["content"] for c in result.raw_data["data"]["chunks"]}
    errors = [r.getMessage() for r in lightrag_log_records if r.levelname == "ERROR"]
    assert len(errors) == 1 and "'far-1'" in errors[0]


@pytest.mark.parametrize(
    "mode,pick",
    [
        ("local", "WEIGHT"),
        ("global", "VECTOR"),
        ("hybrid", "VECTOR"),
        ("mix", "WEIGHT"),
    ],
)
async def test_strict_context_uses_only_selected_extractions(_graph, mode, pick):
    # A shared extraction can carry a first-writer id outside the selection.
    row = {
        "cache_type": "extract",
        "chunk_id": "far-1",
        "return": (
            "entity<|#|>Alpha<|#|>Person<|#|>Selected person\n"
            "relation<|#|>Beta<|#|>Alpha<|#|>partners<|#|>Selected link\n<|COMPLETE|>"
        ),
    }
    cache = SimpleNamespace(
        get_by_ids=AsyncMock(
            side_effect=lambda keys: [
                row if k.endswith(":pool-1") else None for k in keys
            ]
        )
    )
    result, vdb = await _query_selection(
        _graph, mode, strict=True, cache=cache, pick=pick
    )
    assert "excluded" not in result.content and "excluded" not in str(result.raw_data)
    assert "Selected person" in result.content and "Selected link" in result.content
    data = result.raw_data["data"]
    assert [(e["entity_name"], e["entity_type"]) for e in data["entities"]] == [
        ("Alpha", "person")
    ]
    assert [r["keywords"] for r in data["relationships"]] == ["partners"]
    cache.get_by_ids.assert_awaited_once()
    assert "default:extract:far-1" not in cache.get_by_ids.call_args.args[0]
    vdb.get_vectors_by_ids.assert_awaited_once()


@pytest.mark.parametrize("missing", ["disabled", "cleared", "invalid"])
async def test_strict_missing_cache_keeps_chunks_only(
    _graph, missing, lightrag_log_records
):
    cache = None
    if missing != "disabled":
        row = (
            None if missing == "cleared" else {"cache_type": "extract", "return": None}
        )
        cache = SimpleNamespace(
            get_by_ids=AsyncMock(side_effect=lambda keys: [row] * len(keys))
        )
    result, _ = await _query_selection(_graph, "local", strict=True, cache=cache)
    assert "excluded" not in result.content
    data = result.raw_data["data"]
    assert data["entities"] == data["relationships"] == []
    assert sorted(c["content"] for c in data["chunks"]) == [
        "pool text",
        "selected text",
    ]
    warnings = [
        r.getMessage()
        for r in lightrag_log_records
        if r.getMessage().startswith("doc_ids_strict:")
    ]
    assert len(warnings) == 1 and "2 entities and 2 relations" in warnings[0]


async def test_strict_preserves_manual_objects_reached_through_forward_support(_graph):
    await _graph.upsert_node(
        "Beta",
        {
            "entity_id": "Beta",
            "source_id": "manual_creation<SEP>UNKNOWN",
            "description": "Manual note",
        },
    )
    result, _ = await _query_selection(_graph, "global", strict=True, manual_edge=True)
    assert "Manual note" in result.content and "Manual edge" in result.content
    assert "excluded" not in result.content
    assert [e["entity_name"] for e in result.raw_data["data"]["entities"]] == ["Beta"]


async def test_strict_nearest_five_join_unique_records_in_order():
    from lightrag import query_doc_scope
    from lightrag.operate import _rebuild_strict_descriptions

    ids = list("abcdef")
    scope = query_doc_scope.DocScope(
        frozenset({"doc-a"}), ids, query_doc_scope.SubGraph()
    )
    search = {
        "doc_scope": scope,
        "query_embedding": [1.0, 0.0],
        "final_entities": [{"entity_name": "Alpha", "source_id": "<SEP>".join(ids)}],
        "final_relations": [],
    }
    vectors = SimpleNamespace(
        get_vectors_by_ids=AsyncMock(
            return_value={cid: [i, 1.0] for i, cid in enumerate(ids)}
        )
    )
    chunks = SimpleNamespace(
        get_by_ids=AsyncMock(
            side_effect=lambda keys: [
                {
                    "full_doc_id": "doc-z" if cid == "e" else "doc-a",
                    "llm_cache_list": [cid, "glean"] if cid == "f" else [cid],
                }
                for cid in keys
            ]
        )
    )

    def extract(key):
        description = {
            "f": "nearest",
            "glean": "additional",
            "d": "nearest",
            "c": "third",
            "b": "last",
        }.get(key, "excluded")
        return {
            "cache_type": "extract",
            "return": json.dumps(
                {
                    "entities": [
                        {"name": "Alpha", "type": "Person", "description": description}
                    ]
                }
            ),
        }

    cache = SimpleNamespace(
        get_by_ids=AsyncMock(side_effect=lambda keys: [extract(k) for k in keys])
    )
    await _rebuild_strict_descriptions(search, vectors, chunks, cache)
    assert set(chunks.get_by_ids.call_args.args[0]) == set("bcdef")
    assert search["final_entities"][0]["description"].splitlines() == [
        "nearest",
        "additional",
        "third",
        "last",
    ]
