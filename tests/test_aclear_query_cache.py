"""``LightRAG.aclear_query_cache``: drop the query-answer cache, nothing else.

The answer cache key carries nothing about corpus state, so a cached answer
outlives the ingestion that should have changed it. ``query`` / ``keywords``
rows name no chunk (they are outside ``_REFERENCE_CARRYING_CACHE_TYPES``), so
unlike the whole-cache drop this needs no pipeline reservation -- but its
commit still publishes the whole cache namespace, extract rows the pipeline
has buffered included, so it must be the ordered ``text_chunks`` ->
``llm_response_cache`` pair, and a pair that did not land is a failure.

The scenarios that need a real commit run ``aclear_query_cache`` on a stub
that carries a real ``JsonKVStorage`` cache (the deferred backend where the
ordering matters) and a chunk store whose commit the test controls; nothing
else of a ``LightRAG`` is built. The stub has no pipeline access at all, so a
reservation taken here would fail the test; the route test pins that the call
is accepted while the pipeline is busy. See HKUDS/LightRAG#4082 and *LLM
extraction cache reachability* in docs/design/PurgeRecoveryContract.md.
"""

from __future__ import annotations

import pytest

from lightrag import LightRAG
from lightrag.kg.json_kv_impl import JsonKVStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.lightrag import QUERY_CACHE_TYPES, _REFERENCE_CARRYING_CACHE_TYPES
from lightrag.utils import load_json

pytestmark = pytest.mark.offline


@pytest.fixture
def _shared_data():
    finalize_share_data()
    initialize_share_data()
    yield
    finalize_share_data()


# Every cache type the codebase writes, in the key shapes it writes them.
_QUERY_ROWS = {
    "mix:query:q1": "query",
    "naive:query:q2": "query",
    "hybrid:keywords:k1": "keywords",
}
_SURVIVING_ROWS = {
    "default:extract:e1": "extract",
    "default:summary:s1": "summary",
    "default:smartheading:h1": "smartheading",
    "default:analysis:a1": "analysis",
}
_ALL_ROWS = {**_QUERY_ROWS, **_SURVIVING_ROWS}


async def _chunk_commit_lands():
    return None


class _Chunks:
    """The chunk half of the ordered pair, with the outcome the test picks."""

    def __init__(self, order: list[str], commit):
        self._order = order
        self._commit = commit

    async def index_done_callback(self):
        self._order.append("text_chunks")
        return await self._commit()


class _CacheOnlyRag:
    """What ``aclear_query_cache`` and its ordered commit touch, bound to the
    real implementations."""

    aclear_query_cache = LightRAG.aclear_query_cache
    _query_done = LightRAG._query_done
    _record_chunk_reference_commit_failure = (
        LightRAG._record_chunk_reference_commit_failure
    )
    _chunk_reference_commit_failed = False

    def __init__(self, cache, chunks):
        self.llm_response_cache = cache
        self.text_chunks = chunks


async def _seeded_rag(tmp_path, order: list[str], chunks=_chunk_commit_lands):
    cache = JsonKVStorage(
        namespace="llm_response_cache",
        workspace="clearquery",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=None,
    )
    await cache.initialize()
    await cache.upsert(
        {
            k: {"return": f"answer for {k}", "cache_type": t}
            for k, t in _ALL_ROWS.items()
        }
    )
    await cache.index_done_callback()
    cache_commit = cache.index_done_callback

    async def _cache_commit():
        order.append("llm_response_cache")
        return await cache_commit()

    cache.index_done_callback = _cache_commit
    return _CacheOnlyRag(cache, _Chunks(order, chunks))


def _on_disk(rag) -> set[str]:
    return set(load_json(rag.llm_response_cache._file_name) or {})


def test_query_cache_types_carry_no_reference():
    """The whole safety argument: nothing points at a row this may delete."""
    assert not QUERY_CACHE_TYPES & _REFERENCE_CARRYING_CACHE_TYPES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cache_types", "deleted_keys"),
    [
        (None, set(_QUERY_ROWS)),
        (["query"], {"mix:query:q1", "naive:query:q2"}),
    ],
    ids=["default-both", "query-only"],
)
async def test_deletes_only_the_selected_rows_and_commits_the_ordered_pair(
    tmp_path, _shared_data, cache_types, deleted_keys
):
    """One run pins every facet of a successful clear: only the selected
    query-cache types go, the extraction-side rows survive, the deletion is on
    disk (a crash must not bring the rows back), and the commit is the ordered
    pair."""
    order: list[str] = []
    rag = await _seeded_rag(tmp_path, order)

    args = () if cache_types is None else (cache_types,)
    deleted = await rag.aclear_query_cache(*args)

    assert deleted == len(deleted_keys)
    assert _on_disk(rag) == set(_ALL_ROWS) - deleted_keys
    assert order == ["text_chunks", "llm_response_cache"], order


async def _chunk_commit_raises():
    raise RuntimeError("chunk store is down")


async def _chunk_commit_declines():
    return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks", [_chunk_commit_raises, _chunk_commit_declines], ids=["raised", "declined"]
)
async def test_a_failed_chunk_commit_is_reported_as_a_failure(
    tmp_path, _shared_data, chunks
):
    """The query path logs and moves on; this caller changed the cache, so a
    pair that did not land must not come back as success -- the rows are gone
    from memory only and would return after a restart. The two cases are the
    two ways ``_query_done`` withholds the cache half."""
    order: list[str] = []
    rag = await _seeded_rag(tmp_path, order, chunks)

    with pytest.raises(RuntimeError, match="commit did not land"):
        await rag.aclear_query_cache()

    assert order == ["text_chunks"], order
    assert _on_disk(rag) == set(_ALL_ROWS)


class _NeverCalledCache:
    def __init__(self):
        self.calls: list[set[str]] = []

    async def delete_by_cache_types(self, cache_types):
        self.calls.append(set(cache_types))
        raise AssertionError("refused types must not reach the storage")


class _StubRag:
    """Only what the argument check touches: refusal happens before storage."""

    aclear_query_cache = LightRAG.aclear_query_cache

    def __init__(self):
        self.llm_response_cache = _NeverCalledCache()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cache_types", [["query", "extract"], []], ids=["reference-type", "empty"]
)
async def test_any_other_type_is_refused_before_deleting(cache_types):
    """A valid type must not carry an invalid one through, and an empty set is
    not "everything"."""
    rag = _StubRag()

    with pytest.raises(ValueError, match="non-empty subset"):
        await rag.aclear_query_cache(cache_types)

    assert rag.llm_response_cache.calls == []
