"""Bedrock embedding requests and responses through the real SDK boundary."""

import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web

from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.llm.bedrock import bedrock_embed

pytestmark = pytest.mark.offline


@pytest.fixture
async def bedrock_endpoint(
    unused_tcp_port: int, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> AsyncIterator[tuple[str, list[dict]]]:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    requests: list[dict] = []

    async def invoke(request: web.Request) -> web.Response:
        body = await request.json()
        model = request.match_info["model"]
        requests.append(
            {
                "model": model,
                "body": body,
                "session_token": request.headers.get("X-Amz-Security-Token"),
            }
        )
        if model.endswith("cohere.embed-v4:0"):
            vectors = [
                [0.25 * index] * body.get("output_dimension", 1536)
                for index, _ in enumerate(body["texts"], 1)
            ]
            response = {
                "embeddings": {"float": vectors},
                "response_type": "embeddings_by_type",
            }
        else:
            dimension = 1536 if "v1" in model else body.get("dimensions", 1024)
            vector = [0.1] * dimension
            response = {"embedding": vector, "inputTextTokenCount": 1}
            if "v2" in model:
                response["embeddingsByType"] = {"float": vector}
        # Bedrock reports the request's input tokens in this header for
        # every embedding model.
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


def _server_args(
    endpoint: str,
    model: str,
    dimension: int,
    send_dimensions: bool,
    base_model: str | None,
    *,
    asymmetric: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        llm_binding="bedrock",
        embedding_binding="bedrock",
        embedding_model=model,
        embedding_binding_host=endpoint,
        embedding_binding_api_key=None,
        embedding_document_prefix=None,
        embedding_query_prefix=None,
        embedding_send_dim=send_dimensions,
        embedding_dim=dimension,
        embedding_token_limit=None,
        embedding_asymmetric=asymmetric,
        embedding_asymmetric_configured=asymmetric,
        embedding_query_prefix_configured=False,
        embedding_document_prefix_configured=False,
        aws_region="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        aws_session_token="test-session",
        bedrock_embedding_base_model=base_model,
    )


@pytest.mark.parametrize(
    ("model", "dimension", "send_dimensions", "base_model"),
    [
        # v2 forwards ``dimensions`` unchanged; there is no allowed-value check.
        ("amazon.titan-embed-text-v2:0", 256, True, None),
        ("amazon.titan-embed-text-v2:0", 1024, False, None),
        ("amazon.titan-embed-text-v1", 1536, True, None),
        # One case per branch: typed response, profile prefix, ARN path.
        pytest.param("cohere.embed-v4:0", 512, True, None, id="cohere-v4"),
        pytest.param("us.cohere.embed-v4:0", 1536, False, None, id="cohere-v4-profile"),
        pytest.param(
            "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0",
            1024,
            False,
            None,
            id="titan-v2-foundation-arn",
        ),
        # An opaque ARN is invoked as is; its base model shapes the request.
        pytest.param(
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/ab12cd34",
            256,
            True,
            "amazon.titan-embed-text-v2:0",
            id="application-profile-base-model",
        ),
    ],
)
async def test_server_embedding_dimension(
    bedrock_endpoint,
    model: str,
    dimension: int,
    send_dimensions: bool,
    base_model: str | None,
):
    with patch.object(sys, "argv", ["lightrag-server"]):
        from lightrag.api.lightrag_server import create_embedding_function_from_args

    endpoint, requests = bedrock_endpoint
    args = _server_args(endpoint, model, dimension, send_dimensions, base_model)
    embedding = create_embedding_function_from_args(args)
    shaped_by = base_model or model

    # A Cohere batch is one request, sent at Bedrock's limit of 96 texts.
    texts = [f"document {i}" for i in range(96 if "cohere." in shaped_by else 2)]
    with EmbeddingUsageMonitor(limit=100).collecting() as reported:
        result = await embedding(texts)

    assert result.shape == (len(texts), dimension)
    # Cohere takes the batch in one request, Titan one request per text.
    assert reported.prompt_tokens == (9 if "cohere." in shaped_by else 18)
    if "cohere." in shaped_by:
        expected = {"texts": texts, "input_type": "search_document", "truncate": "NONE"}
        if "embed-v4" in shaped_by and send_dimensions:
            expected["output_dimension"] = dimension
        assert [r["body"] for r in requests] == [expected]
        assert result[:, 0].tolist() == [0.25 * i for i in range(1, 97)]
    else:
        assert [r["body"]["inputText"] for r in requests] == texts
        assert result[:, 0].tolist() == [0.1, 0.1]
    assert all(r["model"] == model for r in requests)
    if "v2" in shaped_by and send_dimensions:
        assert all(r["body"]["dimensions"] == dimension for r in requests)
    else:
        assert all("dimensions" not in r["body"] for r in requests)
    assert all(r["session_token"] == "test-session" for r in requests)


async def test_bedrock_embed_preserves_positional_auth_arguments(bedrock_endpoint):
    endpoint, requests = bedrock_endpoint

    result = await bedrock_embed.func(
        ["a document"],
        "amazon.titan-embed-text-v2:0",
        "test-key",
        "test-secret",
        "test-session",
        "us-east-1",
        None,
        endpoint,
    )

    assert result.shape == (1, 1024)
    assert requests[0]["session_token"] == "test-session"
    assert "dimensions" not in requests[0]["body"]


@pytest.mark.parametrize(
    ("asymmetric", "expected"),
    [
        # Without the opt-in the server stays symmetric: a query is a document.
        pytest.param(False, ["search_document"] * 3, id="symmetric"),
        pytest.param(
            True, ["search_document", "search_query", "search_document"], id="opt-in"
        ),
    ],
)
async def test_server_cohere_input_type_follows_context(
    bedrock_endpoint, asymmetric: bool, expected: list[str]
):
    with patch.object(sys, "argv", ["lightrag-server"]):
        from lightrag.api.lightrag_server import create_embedding_function_from_args

    endpoint, requests = bedrock_endpoint
    embedding = create_embedding_function_from_args(
        _server_args(
            endpoint, "us.cohere.embed-v4:0", 1536, False, None, asymmetric=asymmetric
        )
    )

    await embedding(["a document"])
    await embedding(["a query"], context="query")
    await embedding(["a document"], context="document")

    assert [r["body"]["input_type"] for r in requests] == expected


@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("amazon.titan-embed-text-v2:0", None),
        # The base model decides, not the Cohere-looking ID Bedrock is called with.
        ("us.cohere.embed-v4:0", "amazon.titan-embed-text-v2:0"),
    ],
)
def test_server_refuses_asymmetric_titan(model: str, base_model: str | None):
    with patch.object(sys, "argv", ["lightrag-server"]):
        from lightrag.api.lightrag_server import create_embedding_function_from_args

    args = _server_args(
        "http://127.0.0.1:1", model, 1024, False, base_model, asymmetric=True
    )
    with pytest.raises(ValueError, match="Cohere Embed models only"):
        create_embedding_function_from_args(args)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"context": "query"}, "search_query"),
        # An explicit input_type wins over the context mapping.
        ({"context": "query", "input_type": "clustering"}, "clustering"),
    ],
)
async def test_bedrock_embed_cohere_input_type(
    bedrock_endpoint, kwargs: dict, expected: str
):
    endpoint, requests = bedrock_endpoint

    await bedrock_embed.func(
        ["some text"],
        model="cohere.embed-v4:0",
        aws_region="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        endpoint_url=endpoint,
        **kwargs,
    )

    assert [r["body"]["input_type"] for r in requests] == [expected]
