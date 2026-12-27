"""A failed answering LLM call must raise, never come back as an empty answer.

``aquery_llm`` used to catch every exception and return
``{"status": "failure", "llm_response": {"content": None}}``. ``aquery`` turned
that into ``None``, and the REST routes into HTTP 200 with "No relevant context
found for the query." -- a timeout looked like an empty knowledge base (#4475).

Retrieval is real here except for the search transport, so the failure lands
exactly where the issue reported it: after context was built, in the call to
the answering LLM.
"""

import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.utils import Tokenizer

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

_TIMEOUT_MESSAGE = "query LLM func: Worker execution timeout after 2s"


class _CharacterTokenizer:
    def encode(self, content):
        return [ord(char) for char in content]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


@pytest.fixture
def failing_rag(monkeypatch):
    chunk = {
        "id": "chunk-1",
        "chunk_id": "chunk-1",
        "content": "Retrieved evidence.",
        "file_path": "source.md",
    }
    search = {
        "final_entities": [],
        "final_relations": [],
        "vector_chunks": [chunk],
        "chunk_tracking": {"chunk-1": {"source": "C", "frequency": 1, "order": 1}},
        "query_embedding": None,
    }
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )
    model = AsyncMock(side_effect=TimeoutError(_TIMEOUT_MESSAGE))
    config = {
        "tokenizer": Tokenizer("character", _CharacterTokenizer()),
        "role_llm_funcs": {"query": model},
        "addon_params": {"language": "en"},
    }
    cache = SimpleNamespace(
        global_config={"enable_llm_cache": False},
        get_by_id=AsyncMock(return_value=None),
        upsert=AsyncMock(),
    )
    rag = SimpleNamespace(
        _build_global_config=lambda: config,
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        chunk_kg_refs=None,
        text_chunks=SimpleNamespace(global_config=config),
        chunks_vdb=SimpleNamespace(
            cosine_better_than_threshold=0.0, query=AsyncMock(return_value=[chunk])
        ),
        llm_response_cache=cache,
    )
    rag.aquery_llm = partial(LightRAG.aquery_llm, rag)
    return rag, model


def _param(mode: str, stream: bool) -> QueryParam:
    return QueryParam(mode=mode, ll_keywords=["evidence"], stream=stream)


@pytest.fixture
def streaming_rag(failing_rag):
    rag, model = failing_rag
    model.side_effect = None
    rag._query_done = partial(LightRAG._query_done, rag)
    rag.text_chunks.index_done_callback = AsyncMock(return_value=True)
    rag.llm_response_cache.index_done_callback = AsyncMock()
    return rag, model.return_value, rag.llm_response_cache.index_done_callback


@pytest.mark.parametrize(
    "mode, failure",
    [("naive", OSError("cache flush")), ("mix", asyncio.CancelledError("disconnect"))],
    ids=["cache-error", "disconnect"],
)
async def test_aquery_closes_an_answer_it_cannot_return(streaming_rag, mode, failure):
    rag, stream, flush = streaming_rag
    flush.side_effect = failure
    closed_before_return = []

    async def close():
        if isinstance(failure, asyncio.CancelledError):
            # A second cancellation must neither interrupt nor detach the close.
            query.cancel()
            await asyncio.sleep(0)
        closed_before_return.append(not query.done())
        if isinstance(failure, OSError):
            raise RuntimeError("close failed")

    stream.aclose.side_effect = close
    query = asyncio.create_task(
        LightRAG.aquery(rag, "Find evidence", param=_param(mode, True))
    )
    with pytest.raises(type(failure), match=str(failure)):
        await query

    flush.assert_awaited_once()
    assert closed_before_return == [True]


async def test_aquery_stalled_close_cannot_hold_the_flush_error(
    streaming_rag, monkeypatch
):
    rag, stream, flush = streaming_rag
    flush.side_effect = OSError("cache flush")
    monkeypatch.setattr("lightrag.lightrag._STREAM_CLOSE_TIMEOUT", 0.02)
    release = asyncio.Event()
    unwinding = asyncio.Event()
    finished = asyncio.Event()

    async def close():
        query.cancel()
        try:
            await release.wait()
        finally:
            # Even cancelling a stalled close can lead to more async cleanup.
            unwinding.set()
            await release.wait()
            finished.set()

    stream.aclose.side_effect = close
    query = asyncio.create_task(
        LightRAG.aquery(rag, "Find evidence", param=_param("naive", True))
    )
    try:
        done, _ = await asyncio.wait({query}, timeout=1)
        assert query in done
        await asyncio.wait_for(unwinding.wait(), timeout=1)
    finally:
        release.set()
        with pytest.raises(OSError, match="cache flush"):
            await query
    await asyncio.wait_for(finished.wait(), timeout=1)
    stream.aclose.assert_awaited_once()


async def test_aquery_hands_off_the_open_stream_on_a_deferred_commit(streaming_rag):
    rag, stream, flush = streaming_rag
    flush.return_value = False

    result = await LightRAG.aquery(rag, "Find evidence", param=_param("mix", True))

    flush.assert_awaited_once()
    assert result is stream
    stream.aclose.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["naive", "mix", "bypass"])
async def test_aquery_llm_raises_when_the_answering_llm_fails(
    failing_rag, mode, stream
):
    rag, model = failing_rag

    with pytest.raises(TimeoutError, match="Worker execution timeout"):
        await rag.aquery_llm("Find evidence", param=_param(mode, stream))

    # The fault fired in the answering call, after retrieval succeeded.
    model.assert_awaited_once()


# ``aquery`` awaits ``aquery_llm`` before it branches on streaming, so the
# exception leaves the same way in every mode; the mode x stream behaviour is
# pinned on ``aquery_llm`` by test_aquery_llm_raises_when_the_answering_llm_fails.
@pytest.mark.parametrize("stream", [False])
@pytest.mark.parametrize("mode", ["mix"])
async def test_aquery_raises_instead_of_returning_none(failing_rag, mode, stream):
    rag, model = failing_rag

    with pytest.raises(TimeoutError, match="Worker execution timeout"):
        await LightRAG.aquery(rag, "Find evidence", param=_param(mode, stream))

    model.assert_awaited_once()
