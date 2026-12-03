"""Bedrock Cohere Embed input_type must follow LightRAG's query/document context.

Cohere Embed (v3/v4) is an asymmetric embedding model: a search query and an
indexed document are meant to embed into different regions of the vector
space, selected by the request's ``input_type`` ("search_query" vs
"search_document"). LightRAG's own query path calls every embedding function
with ``context="query"`` for the query vector and ``context="document"`` (or
no context) for indexed chunks -- see ``lightrag/utils.py``'s
``EmbeddingFunc.__call__`` and its callers in ``lightrag/operate.py`` /
``lightrag/utils.py``.

Before this fix, ``bedrock_embed`` had no ``context`` parameter at all, so
Bedrock's Cohere path hardcoded ``input_type="search_document"`` for every
call, including the ones LightRAG makes for a user's query. That silently
degrades retrieval relevance for anyone who points
``EMBEDDING_BINDING=bedrock`` + a Cohere Embed model (the combination
``docs/ProgramingWithCore.md`` and ``env.example`` document) at Bedrock: no
exception is raised, every request "succeeds", but queries are embedded as
if they were documents.
"""

from collections.abc import AsyncIterator

import pytest
from aiohttp import web

from lightrag.llm.bedrock import bedrock_embed

pytestmark = pytest.mark.offline


@pytest.fixture
async def bedrock_cohere_endpoint(
    unused_tcp_port: int, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> AsyncIterator[tuple[str, list[dict]]]:
    """A local stand-in for the real ``bedrock-runtime`` Cohere invoke_model route.

    Routed through aioboto3/botocore exactly as a real client would call it
    (via ``endpoint_url``), not mocked at the Python-object level, so this
    exercises the real SDK request-building path.
    """
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    requests: list[dict] = []

    async def invoke(request: web.Request) -> web.Response:
        body = await request.json()
        requests.append({"body": body})
        vectors = [[0.1] * 1536 for _ in body["texts"]]
        response = {
            "embeddings": {"float": vectors},
            "response_type": "embeddings_by_type",
        }
        return web.json_response(
            response, headers={"x-amzn-bedrock-input-token-count": "9"}
        )

    app = web.Application()
    app.router.add_post("/model/{model}/invoke", invoke)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
        yield f"http://127.0.0.1:{unused_tcp_port}", requests
    finally:
        await runner.cleanup()


async def _embed(endpoint: str, **kwargs) -> None:
    # bedrock_embed.func is the real, unwrapped function (still carrying its
    # own @retry policy); calling it this way mirrors how the EmbeddingFunc
    # wrapper (and the API server's "optimized" direct-call path) reach it.
    await bedrock_embed.func(
        ["some text"],
        model="cohere.embed-v4:0",
        aws_region="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        endpoint_url=endpoint,
        **kwargs,
    )


async def test_bedrock_cohere_embed_query_context_uses_search_query_input_type(
    bedrock_cohere_endpoint,
):
    """LightRAG's query-time call (``context="query"``) must reach Cohere as
    ``input_type="search_query"``, not the document-indexing value."""
    endpoint, requests = bedrock_cohere_endpoint

    await _embed(endpoint, context="query")

    assert requests[-1]["body"]["input_type"] == "search_query"


async def test_bedrock_cohere_embed_document_context_uses_search_document_input_type(
    bedrock_cohere_endpoint,
):
    """Indexing calls (``context="document"`` or no context) keep Cohere's
    document-side input_type, preserving existing behavior."""
    endpoint, requests = bedrock_cohere_endpoint

    await _embed(endpoint, context="document")
    await _embed(endpoint)

    assert requests[-2]["body"]["input_type"] == "search_document"
    assert requests[-1]["body"]["input_type"] == "search_document"


async def test_bedrock_embed_declares_asymmetric_support():
    """``bedrock_embed`` must expose ``context`` so ``wrap_embedding_func_with_attrs``
    auto-detects ``supports_asymmetric=True`` -- otherwise LightRAG's
    ``EmbeddingFunc.__call__`` silently drops the ``context`` kwarg before it
    ever reaches this binding (see ``EmbeddingFunc.__call__`` in
    ``lightrag/utils.py``), and the two tests above would never see a real
    query call in the first place.
    """
    assert bedrock_embed.supports_asymmetric is True
