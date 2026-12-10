"""QueryParam.doc_ids in the query layer: validation before retrieval, and the
graph modes' refusal. New because no test drove the validation: the tests of
lightrag/query_validation.py check request fields with no storage behind them.
The filter handed to the chunk search, and the check that drops a chunk from
outside the selection, are pinned with the other _get_vector_context tests in
test_operate_vector_context.py."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.base import QueryParam
from lightrag.exceptions import QueryDocFilterError
from lightrag.operate import (
    kg_query,
    normalize_query_doc_ids,
    validate_query_doc_ids,
)

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

_STATUS = {
    "doc-a": {"status": "processed"},
    "doc-b": {"status": "processed"},
    "doc-p": {"status": "pending"},
    "doc-f": {"status": "failed"},
}


def _doc_status(rows=None):
    rows = _STATUS if rows is None else rows
    return SimpleNamespace(
        get_by_ids=AsyncMock(side_effect=lambda ids: [rows.get(i) for i in ids])
    )


def _chunks_vdb(reason=None):
    return SimpleNamespace(doc_filter_unavailable=lambda: reason)


@pytest.mark.parametrize(
    "doc_ids, expected",
    [
        pytest.param(None, None, id="unset"),
        pytest.param(
            ["doc-b", " doc-a ", "doc-b"], ("doc-a", "doc-b"), id="normalized"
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


async def test_valid_doc_ids_are_returned_normalized():
    doc_status = _doc_status()

    got = await validate_query_doc_ids(
        QueryParam(mode="naive", doc_ids=["doc-b", "doc-a"]), doc_status, _chunks_vdb()
    )

    assert got == ("doc-a", "doc-b")
    doc_status.get_by_ids.assert_awaited_once_with(["doc-a", "doc-b"])


@pytest.mark.parametrize(
    "mode, doc_ids, rows, reason, message",
    [
        pytest.param("mix", ["doc-a"], None, None, "mode='naive' only", id="kg-mode"),
        pytest.param("bypass", ["doc-a"], None, None, "mode='bypass'", id="bypass"),
        pytest.param(
            "naive", ["doc-a"], None, "X cannot filter", "X cannot filter", id="storage"
        ),
        pytest.param(
            "naive",
            ["doc-a", "doc-x", "doc-p", "doc-f"],
            None,
            None,
            "unknown: ['doc-x']; not processed: ['doc-f (failed)', 'doc-p (pending)']",
            id="unknown-and-unready",
        ),
        # PostgreSQL answers [] when no id matches.
        pytest.param(
            "naive",
            ["doc-x", "doc-y"],
            {},
            None,
            "unknown: ['doc-x', 'doc-y']",
            id="pg-empty",
        ),
    ],
)
async def test_doc_ids_that_cannot_be_answered_are_refused_before_retrieval(
    mode, doc_ids, rows, reason, message
):
    doc_status = _doc_status(rows)
    if rows == {}:
        doc_status.get_by_ids = AsyncMock(return_value=[])

    with pytest.raises(QueryDocFilterError) as info:
        await validate_query_doc_ids(
            QueryParam(mode=mode, doc_ids=doc_ids), doc_status, _chunks_vdb(reason)
        )

    assert message in str(info.value)
    # The mode and the storage are refused without reading doc_status.
    assert doc_status.get_by_ids.await_count == (0 if mode != "naive" or reason else 1)


async def test_a_short_doc_status_answer_is_an_error_not_a_refusal():
    doc_status = SimpleNamespace(
        get_by_ids=AsyncMock(return_value=[{"status": "processed"}])
    )

    with pytest.raises(RuntimeError, match="returned 1 rows for 2 ids"):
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
    doc_status.get_by_ids.assert_not_awaited()


async def test_kg_query_refuses_doc_ids_before_touching_anything():
    # The refusal does not depend on the graph mode.
    # None storages and config: any retrieval step would fail differently.
    with pytest.raises(QueryDocFilterError, match="mode='naive' only"):
        await kg_query(
            "q", None, None, None, None, QueryParam(mode="mix", doc_ids=["doc-a"]), {}
        )
