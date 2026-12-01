"""Bedrock embedding requests and responses through the real SDK boundary."""

import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web
from tenacity import wait_none

from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.llm.bedrock import BedrockRateLimitError, bedrock_embed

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
        if "cohere." in model:
            if len(body["texts"]) > 96:
                return web.json_response(
                    {"message": "Cohere accepts at most 96 texts per request"},
                    status=400,
                    headers={"x-amzn-errortype": "ValidationException"},
                )
            retry_once = body["texts"][:1] == ["retry once"] and not any(
                r["body"].get("texts", [])[:1] == ["retry once"] for r in requests[:-1]
            )
            if retry_once or body["texts"][:1] == ["always throttle"]:
                return web.json_response(
                    {"message": "try again"},
                    status=429,
                    headers={"x-amzn-errortype": "ThrottlingException"},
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
        elif model == "cohere.embed-english-v3":
            vectors = [
                [0.25 * index] * 1024 for index, _ in enumerate(body["texts"], 1)
            ]
            response = {"embeddings": vectors, "response_type": "embeddings_floats"}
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


@pytest.mark.parametrize(
    ("model", "dimension", "send_dimensions", "base_model"),
    [
        # v2 forwards ``dimensions`` unchanged; there is no allowed-value check.
        ("amazon.titan-embed-text-v2:0", 256, True, None),
        ("amazon.titan-embed-text-v2:0", 1024, False, None),
        ("amazon.titan-embed-text-v1", 1536, True, None),
        ("cohere.embed-english-v3", 1024, True, None),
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
    args = SimpleNamespace(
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
        embedding_asymmetric=False,
        embedding_asymmetric_configured=False,
        embedding_query_prefix_configured=False,
        embedding_document_prefix_configured=False,
        aws_region="us-east-1",
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        aws_session_token="test-session",
        bedrock_embedding_base_model=base_model,
    )
    embedding = create_embedding_function_from_args(args)
    shaped_by = base_model or model

    texts = ["a document", "another document"]
    with EmbeddingUsageMonitor(limit=100).collecting() as reported:
        result = await embedding(texts)

    assert result.shape == (2, dimension)
    # Cohere takes the batch in one request, Titan one request per text.
    assert reported.prompt_tokens == (9 if "cohere." in shaped_by else 18)
    if "cohere." in shaped_by:
        expected = {"texts": texts, "input_type": "search_document", "truncate": "NONE"}
        if "embed-v4" in shaped_by and send_dimensions:
            expected["output_dimension"] = dimension
        assert [r["body"] for r in requests] == [expected]
        assert result[:, 0].tolist() == [0.25, 0.5]
    else:
        assert [r["body"]["inputText"] for r in requests] == texts
        assert result[:, 0].tolist() == [0.1, 0.1]
    assert all(r["model"] == model for r in requests)
    if "v2" in shaped_by and send_dimensions:
        assert all(r["body"]["dimensions"] == dimension for r in requests)
    else:
        assert all("dimensions" not in r["body"] for r in requests)
    assert all(r["session_token"] == "test-session" for r in requests)


@pytest.mark.parametrize(
    ("model", "size", "retry_tail"),
    [
        pytest.param("cohere.embed-english-v3", 96, False, id="v3-at-limit"),
        pytest.param("cohere.embed-english-v3", 97, False, id="v3-split"),
        pytest.param("cohere.embed-v4:0", 97, True, id="v4-retry-tail"),
    ],
)
async def test_cohere_embedding_batches_keep_input_order(
    bedrock_endpoint, monkeypatch, model, size, retry_tail
):
    endpoint, requests = bedrock_endpoint
    texts = [f"document {i}" for i in range(size)]
    if retry_tail:
        texts[-1] = "retry once"
        monkeypatch.setattr(bedrock_embed.func.retry, "wait", wait_none())

    result = await bedrock_embed.func(
        texts,
        model=model,
        aws_access_key_id="test-key",
        aws_secret_access_key="test-secret",
        aws_region="us-east-1",
        endpoint_url=endpoint,
        embedding_dim=1024,
    )

    expected_batches = [texts[:96]]
    if size > 96:
        expected_batches.append(texts[96:])
    if retry_tail:
        expected_batches.append(texts[96:])
    assert [r["body"]["texts"] for r in requests] == expected_batches
    assert result.shape == (size, 1024)
    assert result[:, 0].tolist() == [0.25 * (index % 96 + 1) for index in range(size)]


async def test_cohere_embedding_tail_exhaustion_does_not_repeat_first_batch(
    bedrock_endpoint, monkeypatch
):
    endpoint, requests = bedrock_endpoint
    head = [f"document {i}" for i in range(96)]
    tail = ["always throttle"]
    monkeypatch.setattr(bedrock_embed.func.retry, "wait", wait_none())

    with pytest.raises(BedrockRateLimitError, match="try again"):
        await bedrock_embed.func(
            head + tail,
            model="cohere.embed-english-v3",
            aws_access_key_id="test-key",
            aws_secret_access_key="test-secret",
            aws_region="us-east-1",
            endpoint_url=endpoint,
        )

    assert [r["body"]["texts"] for r in requests] == [head] + [tail] * 5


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
