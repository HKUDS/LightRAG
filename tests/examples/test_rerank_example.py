from unittest.mock import AsyncMock

import pytest

from tests.examples._demo_source import load_demo_definition


@pytest.mark.offline
async def test_direct_rerank_distinguishes_rank_from_document_index(capsys):
    rerank = AsyncMock(
        return_value=[
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.6},
        ]
    )
    demo = load_demo_definition(
        "rerank_example.py", "test_direct_rerank", {"rerank_model_func": rerank}
    )
    await demo()
    documents = rerank.await_args.kwargs["documents"]
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"  1. Score: 0.9000 | documents[2]: {documents[2]}",
        f"  2. Score: 0.6000 | documents[0]: {documents[0]}",
    ]
