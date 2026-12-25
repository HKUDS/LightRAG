import pytest

from lightrag.base import QueryContextResult, QueryParam
from lightrag.operate import kg_query, naive_query
from lightrag.utils import Tokenizer


class _Tokenizer:
    def encode(self, content):
        return [ord(char) for char in content]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


class _Cache:
    def __init__(self):
        self.global_config = {"enable_llm_cache": True}
        self.store = {}

    async def get_by_id(self, key):
        return self.store.get(key)

    async def upsert(self, entries):
        self.store.update(entries)


class _TextChunks:
    def __init__(self, global_config):
        self.global_config = global_config


class _Model:
    def __init__(self):
        self.calls = 0

    async def __call__(self, *_args, **_kwargs):
        self.calls += 1
        return f"answer-{self.calls}"


class _ChunksVDB:
    cosine_better_than_threshold = 0.0

    async def query(self, *_args, doc_ids=None, **_kwargs):
        # The same chunk whatever the filter, so only the key can tell
        # selections apart.
        return [
            {
                "id": "chunk-1",
                "content": "topic chunk",
                "file_path": "a.md",
                "full_doc_id": doc_ids[0] if doc_ids else "doc-1",
            }
        ]


async def _rerank(query, documents, top_n=None):
    return [{"index": i, "relevance_score": 0.9} for i in range(len(documents))]


async def _failing_rerank(query, documents, top_n=None):
    _failing_rerank.calls += 1
    raise RuntimeError("reranker unavailable")


_failing_rerank.calls = 0


def _config(model):
    return {
        "tokenizer": Tokenizer("fake", _Tokenizer()),
        "role_llm_funcs": {"query": model},
        "addon_params": {"language": "en"},
        "related_chunk_number": 1,
        "kg_chunk_pick_method": "WEIGHT",
        "rerank_model_func": None,
        "min_rerank_score": 0.0,
        "max_total_tokens": 4096,
    }


async def _run(config, cache, mode="local", doc_ids=None, strict=False):
    if mode == "naive":
        return await naive_query(
            "query",
            _ChunksVDB(),
            QueryParam(
                mode="naive", enable_rerank=True, doc_ids=doc_ids, doc_ids_strict=strict
            ),
            config,
            hashing_kv=cache,
        )
    return await kg_query(
        "query",
        None,
        None,
        None,
        _TextChunks(config),
        QueryParam(
            mode=mode,
            enable_rerank=True,
            ll_keywords=["topic"],
            doc_ids=doc_ids,
            doc_ids_strict=strict,
        ),
        config,
        hashing_kv=cache,
        # Unused by the stubbed context; doc_ids refuses without them.
        chunks_vdb=_ChunksVDB(),
        chunk_kg_refs=object(),
    )


@pytest.fixture
def stub_query_context(monkeypatch):
    async def fake_keywords(*_args, **_kwargs):
        return "", "topic"

    async def fake_context(*args, **_kwargs):
        config = args[6].global_config
        context = (
            f"chunks={config['related_chunk_number']};"
            f"method={config['kg_chunk_pick_method']};"
            f"headings={config.get('enable_content_headings', False)}"
            f"{config.get('description', '')}"
        )
        # What process_chunks_unified reports: a failing reranker falls back.
        applied = config["rerank_model_func"] is _rerank
        return QueryContextResult(
            context=context,
            raw_data={"metadata": {"processing_info": {"rerank_applied": applied}}},
        )

    monkeypatch.setattr("lightrag.operate.get_keywords_from_query", fake_keywords)
    monkeypatch.setattr("lightrag.operate._build_query_context", fake_context)


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,base,setting,first_value,second_value",
    [
        pytest.param("local", {}, "related_chunk_number", 1, 5, id="related-chunks"),
        pytest.param(
            "local", {}, "kg_chunk_pick_method", "WEIGHT", "VECTOR", id="pick-method"
        ),
        # A reranker reorders and filters the chunks the reference list is
        # numbered from, so turning one on or moving its threshold must miss.
        pytest.param("local", {}, "rerank_model_func", None, _rerank, id="kg-reranker"),
        pytest.param(
            "naive", {}, "rerank_model_func", None, _rerank, id="naive-reranker"
        ),
        pytest.param(
            "local",
            {"rerank_model_func": _rerank},
            "min_rerank_score",
            0.0,
            0.5,
            id="kg-min-score",
        ),
        pytest.param(
            "naive",
            {"rerank_model_func": _rerank},
            "min_rerank_score",
            0.0,
            0.5,
            id="naive-min-score",
        ),
        # An answer built while the reranker failed is not reranked, so it
        # must not be served once the reranker answers again.
        pytest.param(
            "local", {}, "rerank_model_func", _failing_rerank, _rerank, id="kg-recovers"
        ),
        pytest.param(
            "naive",
            {},
            "rerank_model_func",
            _failing_rerank,
            _rerank,
            id="naive-recovers",
        ),
    ],
)
async def test_retrieval_settings_partition_answer_cache(
    mode, base, setting, first_value, second_value, stub_query_context
):
    model = _Model()
    config = {**_config(model), **base}
    cache = _Cache()

    config[setting] = first_value
    first = await _run(config, cache, mode)
    config[setting] = second_value
    second = await _run(config, cache, mode)

    assert first.content == "answer-1"
    assert second.content == "answer-2"
    assert model.calls == 2
    assert len([key for key in cache.store if ":query:" in key]) == 2


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting,first_value,second_value",
    [
        pytest.param("related_chunk_number", 1, 5, id="related-chunks"),
        pytest.param("kg_chunk_pick_method", "WEIGHT", "VECTOR", id="pick-method"),
        pytest.param("enable_content_headings", True, False, id="content-headings"),
    ],
)
async def test_graph_answer_cache_keys_the_storage_snapshot(
    setting, first_value, second_value, stub_query_context
):
    """The KG context is built from the text-chunk storage's config snapshot,
    which diverges from the per-call global_config once an attribute is changed
    on a live LightRAG. The key must follow the snapshot, or an answer built
    under one setting is served to a context built under the other."""
    model = _Model()
    live_config = {**_config(model), setting: first_value}
    cache = _Cache()

    for snapshot_value in (first_value, second_value):
        await kg_query(
            "query",
            None,
            None,
            None,
            _TextChunks({**live_config, setting: snapshot_value}),
            QueryParam(mode="local", enable_rerank=True, ll_keywords=["topic"]),
            live_config,
            hashing_kv=cache,
        )

    assert model.calls == 2
    assert len([key for key in cache.store if ":query:" in key]) == 2


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,first_reranker,second_reranker,second_min_score",
    [
        pytest.param("local", None, None, 0.0, id="kg"),
        pytest.param("naive", _rerank, _rerank, 0.0, id="naive-reranker"),
        # A failed rerank leaves the retrieval order, the context of no
        # reranker, so it shares that key.
        pytest.param("local", None, _failing_rerank, 0.0, id="kg-failed-rerank"),
        pytest.param("naive", None, _failing_rerank, 0.0, id="naive-failed-rerank"),
        # The fallback chunks carry no rerank score, so a cutoff above the
        # 1.0 an unscored chunk is read as must not drop them.
        pytest.param(
            "naive", None, _failing_rerank, 1.5, id="naive-failed-high-cutoff"
        ),
    ],
)
async def test_same_retrieval_settings_still_hit_answer_cache(
    mode, first_reranker, second_reranker, second_min_score, stub_query_context
):
    model = _Model()
    config = _config(model)
    cache = _Cache()

    config["rerank_model_func"] = first_reranker
    first = await _run(config, cache, mode)
    calls_before = _failing_rerank.calls
    config["rerank_model_func"] = second_reranker
    config["min_rerank_score"] = second_min_score
    second = await _run(config, cache, mode)

    if mode == "naive" and second_reranker is _failing_rerank:
        assert _failing_rerank.calls == calls_before + 1  # the fallback ran

    assert second is not None
    assert first.content == second.content == "answer-1"
    assert model.calls == 1
    assert len([key for key in cache.store if ":query:" in key]) == 1


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,second,answers",
    [
        pytest.param(None, ["doc-1"], 2, id="filter-added"),
        pytest.param(["doc-1"], ["doc-1", "doc-2"], 2, id="selection-grows"),
        # The same selection in another order or with repeats is one entry.
        pytest.param(["doc-2", "doc-1"], ["doc-1", "doc-2", "doc-2"], 1, id="same-set"),
    ],
)
@pytest.mark.parametrize("mode", ["naive", "local"])
async def test_doc_ids_partition_the_answer_cache(
    mode, first, second, answers, stub_query_context
):
    model = _Model()
    config = _config(model)
    cache = _Cache()

    await _run(config, cache, mode, doc_ids=first)
    await _run(config, cache, mode, doc_ids=second)

    assert model.calls == answers
    assert len([key for key in cache.store if ":query:" in key]) == answers


@pytest.mark.offline
@pytest.mark.asyncio
async def test_graph_answer_cache_key_reads_chunk_top_k_none_as_top_k(
    stub_query_context,
):
    """chunk_top_k=None keeps top_k chunks, the same context as naming top_k,
    so both share one answer cache entry."""
    model = _Model()
    config = _config(model)
    cache = _Cache()

    for chunk_top_k in (None, 3):
        await kg_query(
            "query",
            None,
            None,
            None,
            _TextChunks(config),
            QueryParam(
                mode="local",
                top_k=3,
                chunk_top_k=chunk_top_k,
                ll_keywords=["topic"],
            ),
            config,
            hashing_kv=cache,
        )

    assert model.calls == 1
    assert len([key for key in cache.store if ":query:" in key]) == 1


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["naive", "local"])
async def test_strict_answers_never_hit_merged_entries(mode, stub_query_context):
    model = _Model()
    config, cache = _config(model), _Cache()
    await _run(config, cache, mode, ["doc-1"])
    await _run(config, cache, mode, ["doc-1"], strict=True)
    await _run(config, cache, mode, ["doc-1"], strict=True)
    assert model.calls == 2


@pytest.mark.offline
@pytest.mark.asyncio
async def test_strict_weight_answers_follow_extraction_availability(stub_query_context):
    model = _Model()
    config, cache = _config(model), _Cache()
    config["description"] = "Cached description"
    await _run(config, cache, "local", ["doc-1"], strict=True)
    del config["description"]
    await _run(config, cache, "local", ["doc-1"], strict=True)
    assert model.calls == 2
