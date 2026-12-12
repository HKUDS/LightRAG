"""RAGAS must see chunks in prompt order even when /query groups them by file."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from lightrag.evaluation.eval_rag_quality import RAGEvaluator
from lightrag.utils import generate_reference_list_from_chunks

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "order",
    [
        pytest.param(["B1", "A1", "A2"], id="more-frequent-file-first"),
        pytest.param(["A1", "B1", "A2"], id="interleaved-files"),
    ],
)
async def test_query_preserves_chunk_order_for_ragas(monkeypatch, order):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    from lightrag.api.routers.query_routes import create_query_routes

    monkeypatch.setattr("lightrag.api.utils_api.auth_configured", False)
    stored_chunks = [{"file_path": f"{text[0]}.md", "content": text} for text in order]
    # /query serializes both content and chunk_indices as null for this file.
    stored_chunks.append({"file_path": "C.md", "content": ""})
    references, chunks = generate_reference_list_from_chunks(stored_chunks)
    query = AsyncMock(
        return_value={
            "llm_response": {"content": "answer"},
            "data": {"references": references, "chunks": chunks},
        }
    )
    app = FastAPI()
    app.include_router(create_query_routes(SimpleNamespace(aquery_llm=query)))
    evaluator = object.__new__(RAGEvaluator)
    evaluator.rag_api_url = "http://lightrag.test"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://lightrag.test"
    ) as client:
        result = await evaluator.generate_rag_response("Which chunk?", client)
        query.assert_awaited_once()
        # /query/stream builds the same reference line as /query.
        stream = await client.post(
            "/query/stream",
            json={
                "query": "Which chunk?",
                "stream": False,
                "include_references": True,
                "include_chunk_content": True,
            },
        )

    assert result["contexts"] == order
    assert result["references"] == [
        {"reference_id": "1", "file_path": "A.md", "content": ["A1", "A2"]},
        {"reference_id": "2", "file_path": "B.md", "content": ["B1"]},
        {"reference_id": "3", "file_path": "C.md", "content": []},
    ]
    positions = {text: i for i, text in enumerate(order)}
    assert json.loads(stream.text.splitlines()[0])["references"] == [
        {
            "reference_id": "1",
            "file_path": "A.md",
            "content": ["A1", "A2"],
            "chunk_indices": [positions["A1"], positions["A2"]],
        },
        {
            "reference_id": "2",
            "file_path": "B.md",
            "content": ["B1"],
            "chunk_indices": [positions["B1"]],
        },
        {"reference_id": "3", "file_path": "C.md"},
    ]
