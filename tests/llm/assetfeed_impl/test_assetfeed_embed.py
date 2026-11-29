"""Tests for lightrag.llm.assetfeed.assetfeed_embed (HTTP mocked)."""

from unittest.mock import patch

import aiohttp
import numpy as np
import pytest

from lightrag.llm.assetfeed import assetfeed_embed
from tests._rerank_session import mock_rerank_session

pytestmark = pytest.mark.offline

SESSION = "lightrag.llm.assetfeed.aiohttp.ClientSession"


def _rows(count, dim=1024):
    # Row i is filled with the value i, so a reordering shows in the output.
    return [
        {"index": i, "embedding": [float(i)] * dim, "object": "embedding"}
        for i in range(count)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context, expected_input_type",
    [("query", "query"), ("document", "document"), (None, None)],
)
async def test_context_is_sent_as_input_type(context, expected_input_type):
    session, captured = mock_rerank_session({"data": _rows(2)})

    with patch(SESSION, return_value=session):
        result = await assetfeed_embed(["a", "b"], api_key="test-key", context=context)

    payload = captured["kwargs"]["json"]
    assert payload.get("input_type") == expected_input_type
    assert payload["model"] == "assetfeed/assetfeed-embed-v1"
    assert payload["input"] == ["a", "b"]
    # The wrapper injects the declared dimension.
    assert payload["dimensions"] == 1024
    assert captured["args"][0] == "https://api.assetfeed.com/api/v1/models/embeddings"
    assert captured["kwargs"]["headers"]["Authorization"] == "Bearer test-key"
    assert result.shape == (2, 1024)


@pytest.mark.asyncio
async def test_rows_are_returned_in_input_order():
    rows = _rows(3, dim=4)[::-1]  # response arrives reversed
    session, _ = mock_rerank_session({"data": rows})

    with patch(SESSION, return_value=session):
        result = await assetfeed_embed.func(["a", "b", "c"], api_key="test-key")

    assert result.dtype == np.float32
    assert result[:, 0].tolist() == [0.0, 1.0, 2.0]


@pytest.mark.asyncio
async def test_count_mismatch_raises():
    session, _ = mock_rerank_session({"data": _rows(1, dim=4)})

    with patch(SESSION, return_value=session):
        with pytest.raises(ValueError, match="1 embeddings for 2 texts"):
            await assetfeed_embed.func(["a", "b"], api_key="test-key")


@pytest.mark.asyncio
async def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)

    with pytest.raises(ValueError, match="ASSETFEED_API_KEY"):
        await assetfeed_embed.func(["a"])


@pytest.mark.asyncio
async def test_error_status_raises_without_retry():
    session, _ = mock_rerank_session({})
    response = session.post()  # the shared mock response for every post
    response.status = 401
    session.post.reset_mock()

    with patch(SESSION, return_value=session):
        with pytest.raises(aiohttp.ClientResponseError) as excinfo:
            await assetfeed_embed.func(["a"], api_key="bad")

    assert excinfo.value.status == 401
    # 401 is not transient, so there is exactly one attempt.
    assert session.post.call_count == 1
