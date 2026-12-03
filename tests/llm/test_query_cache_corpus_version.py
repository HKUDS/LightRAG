"""The query-answer cache is keyed by the workspace's corpus version.

An answer computed before a document is inserted or deleted must never be
served afterwards. The cache key used to carry nothing about the corpus, so a
cached answer outlived the change (#4082). These tests drive the real
``kg_query`` / ``naive_query`` cache path with a corpus-version record whose
token changes between the two requests.
"""

from __future__ import annotations

import pytest

from lightrag.base import QueryContextResult, QueryParam
from lightrag.operate import kg_query, naive_query
from lightrag.utils import Tokenizer

pytestmark = pytest.mark.offline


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

    def query_keys(self):
        return [key for key in self.store if ":query:" in key]


class _CorpusConfig:
    """The configuration-storage shape the query reads strictly."""

    supports_strict_point_reads = True

    def __init__(self, token="", *, read_error=None):
        self.token = token
        self.read_error = read_error
        self.reads = 0

    async def get_by_id_strict(self, key):
        self.reads += 1
        if key != "ws/corpus_version":
            return None
        if self.read_error is not None:
            raise self.read_error
        return {
            "schema_version": 1,
            "workspace": "ws",
            "updated_at": "2026-12-03T00:00:00+00:00",
            "updated_by": "test",
            "value": {"token": self.token},
        }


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

    async def query(self, *_args, **_kwargs):
        return [{"id": "chunk-1", "content": "topic chunk", "file_path": "a.md"}]


def _config(model, corpus):
    return {
        "tokenizer": Tokenizer("fake", _Tokenizer()),
        "role_llm_funcs": {"query": model},
        "addon_params": {"language": "en"},
        "related_chunk_number": 1,
        "kg_chunk_pick_method": "WEIGHT",
        "rerank_model_func": None,
        "min_rerank_score": 0.0,
        "max_total_tokens": 4096,
        "workspace": "ws",
        "configuration_storage": corpus,
    }


async def _run(config, cache, mode):
    if mode == "naive":
        return await naive_query(
            "query",
            _ChunksVDB(),
            QueryParam(mode="naive"),
            config,
            hashing_kv=cache,
        )
    return await kg_query(
        "query",
        None,
        None,
        None,
        _TextChunks(config),
        QueryParam(mode=mode, ll_keywords=["topic"]),
        config,
        hashing_kv=cache,
    )


@pytest.fixture
def stub_query_context(monkeypatch):
    async def fake_keywords(*_args, **_kwargs):
        return "", "topic"

    async def fake_context(*_args, **_kwargs):
        return QueryContextResult(
            context="topic chunk",
            raw_data={"metadata": {"processing_info": {"rerank_applied": False}}},
        )

    monkeypatch.setattr("lightrag.operate.get_keywords_from_query", fake_keywords)
    monkeypatch.setattr("lightrag.operate._build_query_context", fake_context)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "naive"])
async def test_a_changed_corpus_version_misses_the_old_answer(
    mode, stub_query_context
):
    model = _Model()
    corpus = _CorpusConfig(token="before")
    cache = _Cache()
    config = _config(model, corpus)

    first = await _run(config, cache, mode)
    corpus.token = "after"
    second = await _run(config, cache, mode)

    assert first.content == "answer-1"
    assert second.content == "answer-2"
    assert model.calls == 2
    assert len(cache.query_keys()) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "naive"])
async def test_the_same_corpus_version_still_hits(mode, stub_query_context):
    model = _Model()
    corpus = _CorpusConfig(token="unchanged")
    cache = _Cache()
    config = _config(model, corpus)

    first = await _run(config, cache, mode)
    second = await _run(config, cache, mode)

    assert first.content == second.content == "answer-1"
    assert model.calls == 1
    assert len(cache.query_keys()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "naive"])
async def test_a_failed_version_read_bypasses_the_answer_cache(
    mode, stub_query_context
):
    model = _Model()
    corpus = _CorpusConfig(token="before", read_error=ConnectionError("down"))
    cache = _Cache()
    config = _config(model, corpus)

    first = await _run(config, cache, mode)
    second = await _run(config, cache, mode)

    # Neither request reads nor writes the answer cache: an unreadable version
    # must not be mistaken for the empty token.
    assert first.content == "answer-1"
    assert second.content == "answer-2"
    assert model.calls == 2
    assert cache.query_keys() == []
    assert corpus.reads == 2
