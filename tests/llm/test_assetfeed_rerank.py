"""Tests for lightrag.rerank.assetfeed_rerank.

assetfeed_rerank is a standard-format (flat payload, top-level ``results``)
wrapper like cohere_rerank, with its own defaults and API key resolution. It
sends no ``return_documents`` key, unlike jina_rerank.
"""

from unittest.mock import patch

import pytest

from lightrag.rerank import assetfeed_rerank
from tests._rerank_session import mock_rerank_session

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_request_defaults_and_flat_payload():
    session, captured = mock_rerank_session({"results": []})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await assetfeed_rerank(
            query="capital of France",
            documents=["Paris is the capital.", "Tokyo is a city."],
            api_key="test-key",
            top_n=1,
        )

    assert captured["args"][0] == "https://api.assetfeed.com/api/v1/models/rerank"
    assert captured["kwargs"]["headers"]["Authorization"] == "Bearer test-key"
    assert captured["kwargs"]["json"] == {
        "model": "assetfeed/assetfeed-rerank-v1",
        "query": "capital of France",
        "documents": ["Paris is the capital.", "Tokyo is a city."],
        "top_n": 1,
    }


@pytest.mark.asyncio
async def test_parses_top_level_results():
    session, _ = mock_rerank_session(
        {
            "results": [
                {"index": 1, "relevance_score": 0.91},
                {"index": 0, "relevance_score": 0.12},
            ]
        }
    )

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        result = await assetfeed_rerank(
            query="q", documents=["doc0", "doc1"], api_key="test-key"
        )

    assert result == [
        {"index": 1, "relevance_score": 0.91},
        {"index": 0, "relevance_score": 0.12},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "assetfeed_key, binding_key, expected",
    [
        ("from-assetfeed", "from-binding", "from-assetfeed"),
        (None, "from-binding", "from-binding"),
    ],
)
async def test_api_key_falls_back_to_env(
    monkeypatch, assetfeed_key, binding_key, expected
):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    monkeypatch.delenv("RERANK_BINDING_API_KEY", raising=False)
    if assetfeed_key:
        monkeypatch.setenv("ASSETFEED_API_KEY", assetfeed_key)
    monkeypatch.setenv("RERANK_BINDING_API_KEY", binding_key)
    session, captured = mock_rerank_session({"results": []})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await assetfeed_rerank(query="q", documents=["a"])

    assert captured["kwargs"]["headers"]["Authorization"] == f"Bearer {expected}"
