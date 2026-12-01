"""Jina embedding rows must remain aligned with the input text batch."""

import base64
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.llm import jina

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture
def serve_embeddings(monkeypatch):
    def serve(rows):
        response = MagicMock(status=200)
        response.json = AsyncMock(
            return_value={
                "data": rows,
                "usage": {"prompt_tokens": 11, "total_tokens": 13},
            }
        )
        session = MagicMock()
        session.post.return_value.__aenter__.return_value = response
        factory = MagicMock()
        factory.return_value.__aenter__.return_value = session
        monkeypatch.setattr(jina.aiohttp, "ClientSession", factory)
        return session.post

    return serve


def embedding(value, **metadata):
    encoded = base64.b64encode(np.asarray([value, 0], dtype=np.float32)).decode()
    return {"embedding": encoded, **metadata}


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([embedding(2, index=1), embedding(1, index=0)], id="reversed"),
        pytest.param([embedding(1), embedding(2)], id="unindexed"),
        # A custom endpoint may ignore "embedding_type": "base64".
        pytest.param(
            [
                {"embedding": [2.0, 0.0], "index": 1},
                {"embedding": [1.0, 0.0], "index": 0},
            ],
            id="plain-float",
        ),
    ],
)
async def test_embeddings_follow_input_order(serve_embeddings, rows):
    post = serve_embeddings(rows)

    with EmbeddingUsageMonitor(limit=100).collecting() as reported:
        result = await jina.jina_embed.func(
            ["first", "second"], api_key="test-key", embedding_dim=2
        )

    np.testing.assert_array_equal(result, [[1, 0], [2, 0]])
    # The response's input-token usage reaches the token counter check.
    assert reported.prompt_tokens == 11
    assert post.call_args.kwargs["json"]["input"] == ["first", "second"]


@pytest.mark.parametrize(
    "second_index",
    [
        pytest.param(0, id="duplicate"),
        pytest.param(2, id="out-of-range"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="missing"),
    ],
)
async def test_invalid_indices_do_not_return_misaligned_vectors(
    serve_embeddings, second_index
):
    second = embedding(2) if second_index is None else embedding(2, index=second_index)
    serve_embeddings([embedding(1, index=0), second])

    with pytest.raises(ValueError, match="embedding indices"):
        await jina.jina_embed.func(
            ["first", "second"], api_key="test-key", embedding_dim=2
        )
