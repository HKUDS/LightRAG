"""OpenAI-compatible embedding indices identify input positions."""

import json

import httpx
import numpy as np
import pytest

from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.llm.openai import openai_embed

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


def _row(index, value):
    row = {"object": "embedding", "embedding": [value]}
    if index is not None:
        row["index"] = index
    return row


_BAD_INDICES = "invalid embedding indices for 2 texts"
_ERROR = {"message": "No endpoints found", "code": 404}


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([_row(1, 1.0), _row(0, 0.0)], [[0.0], [1.0]], id="shuffled"),
        # Endpoints that send no index at all keep their response order.
        pytest.param(
            [_row(None, 1.0), _row(None, 0.0)], [[1.0], [0.0]], id="unindexed"
        ),
        pytest.param([_row(0, 0.0), _row(0, 1.0)], _BAD_INDICES, id="duplicate"),
        pytest.param([_row(1, 1.0), _row(None, 0.0)], _BAD_INDICES, id="partial"),
        # True == 1, so only the type check rejects a boolean index.
        pytest.param([_row(True, 1.0), _row(0, 0.0)], _BAD_INDICES, id="non-int"),
        # A gateway's 200 with an error body and no ``data``: the error is named.
        pytest.param(
            None, "no embeddings for 2 texts: .*No endpoints found", id="no-data"
        ),
    ],
)
async def test_openai_embedding_input_order(rows, expected):
    def respond(request):
        assert json.loads(request.content)["input"] == ["first", "second"]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "test-embedding",
                **({"data": rows} if rows is not None else {"error": _ERROR}),
                "usage": {"prompt_tokens": 7, "total_tokens": 9},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        call = openai_embed.func(
            ["first", "second"],
            api_key="test-key",
            base_url="https://example.invalid/v1",
            client_configs={"http_client": client},
        )
        with EmbeddingUsageMonitor(limit=100).collecting() as usage:
            if isinstance(expected, str):
                with pytest.raises(ValueError, match=expected):
                    await call
            else:
                np.testing.assert_array_equal(await call, expected)
                # The provider's input-token count reaches the counter check.
                assert usage.prompt_tokens == 7
