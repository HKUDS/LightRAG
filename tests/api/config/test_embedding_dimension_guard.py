"""Startup validation for custom embedding dimensions across all bindings.

Covers every binding that goes through create_optimized_embedding_function.
See: https://github.com/HKUDS/LightRAG/issues/3644
"""

import re
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from lightrag.llm.openai import openai_embed

pytestmark = pytest.mark.offline


def _create_embedding_function(
    *,
    binding: str,
    model: str | None,
    embedding_dim: int | None,
    document_prefix: str | None = None,
    query_prefix: str | None = None,
    asymmetric: bool = False,
):
    with patch.object(sys, "argv", ["lightrag-server"]):
        from lightrag.api.lightrag_server import create_optimized_embedding_function

    args = SimpleNamespace(
        embedding_dim=embedding_dim,
        embedding_token_limit=None,
        embedding_asymmetric=asymmetric,
        embedding_asymmetric_configured=True,
        embedding_query_prefix_configured=query_prefix is not None,
        embedding_document_prefix_configured=document_prefix is not None,
    )
    return create_optimized_embedding_function(
        config_cache=MagicMock(ollama_embedding_options=None),
        binding=binding,
        model=model,
        host="http://localhost:11434",
        api_key="test-key",
        args=args,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asymmetric", [False, True])
async def test_openai_counter_counts_the_prefix_given_to_the_binding(
    monkeypatch, asymmetric
):
    requests = []

    async def capture(texts, context="document", **kwargs):
        requests.extend(
            (kwargs.get(f"{context}_prefix") or "") + text for text in texts
        )
        return np.ones((len(texts), 2))

    monkeypatch.setattr(openai_embed, "func", capture)
    argv = ["lightrag-server", "--embedding-binding", "openai"]
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("EMBEDDING_DIM", "2")
    monkeypatch.setenv("EMBEDDING_ASYMMETRIC", str(asymmetric))
    monkeypatch.setenv("EMBEDDING_DOCUMENT_PREFIX", "passage: ")
    monkeypatch.setenv("EMBEDDING_QUERY_PREFIX", "query: ")
    monkeypatch.setenv("EMBEDDING_TOKENIZER", "tiktoken:o200k_base")
    if asymmetric:
        argv.extend(["--embedding-tokenizer", "tiktoken:cl100k_base"])
    monkeypatch.setattr(sys, "argv", argv)
    from lightrag.api.config import parse_args
    from lightrag.api.lightrag_server import create_embedding_function_from_args

    embedding = create_embedding_function_from_args(parse_args())
    assert embedding.tokenizer == (
        "tiktoken:cl100k_base" if asymmetric else "tiktoken:o200k_base"
    )
    await embedding(["工单驳回"], context="document")
    await embedding(["工单驳回"], context="query")
    assert requests == (
        ["passage: 工单驳回", "query: 工单驳回"] if asymmetric else ["工单驳回"] * 2
    )
    counter = embedding.resolve_tokenizer()
    assert [
        embedding.count_tokens("工单驳回", context) for context in ("document", "query")
    ] == [counter.count(request) for request in requests]


# Each binding keeps its own guard membership and provider default, so both
# are listed per binding. An explicit EMBEDDING_DIM is resolved by one shared
# step for every guarded binding, so it is checked on OpenAI only.


@pytest.mark.parametrize(
    ("binding", "model"),
    [
        ("ollama", "nomic-embed-text"),
        ("openai", "text-embedding-3-large"),
        ("jina", "jina-embeddings-v3"),
        ("gemini", "text-embedding-004"),
        ("bedrock", "us.cohere.embed-v4:0"),
        ("voyageai", "voyage-3-lite"),
        ("nvidia", "nvidia/nemotron-3.5-embed-8b"),
    ],
)
def test_custom_model_requires_explicit_dim(binding, model):
    with pytest.raises(ValueError, match=rf"EMBEDDING_DIM.*{re.escape(model)}"):
        _create_embedding_function(binding=binding, model=model, embedding_dim=None)


def test_bedrock_refuses_cohere_embed_v3_at_startup():
    """Not a case of the test above: the model is refused whatever the
    dimension, so the server fails at startup, not on the first document."""
    from lightrag.llm.bedrock import BedrockError

    with pytest.raises(
        BedrockError, match="cohere.embed-multilingual-v3.*not supported"
    ):
        _create_embedding_function(
            binding="bedrock", model="cohere.embed-multilingual-v3", embedding_dim=1024
        )


@pytest.mark.parametrize(
    ("binding", "model", "provider_dim"),
    [
        ("ollama", None, 1024),
        # The configured name equals the default, with or without Ollama's
        # ``:latest`` suffix.
        ("ollama", "bge-m3", 1024),
        ("ollama", "bge-m3:latest", 1024),
        ("openai", None, 1536),
        ("jina", None, 2048),
        ("gemini", None, 1536),
        ("bedrock", None, 1024),
        ("voyageai", None, 1024),
        ("nvidia", None, 2048),
    ],
)
def test_default_model_keeps_provider_dimension(binding, model, provider_dim):
    func = _create_embedding_function(binding=binding, model=model, embedding_dim=None)
    assert func.embedding_dim == provider_dim


def test_custom_model_accepts_explicit_dim():
    func = _create_embedding_function(
        binding="openai",
        model="text-embedding-3-large",
        embedding_dim=3072,
    )
    assert func.embedding_dim == 3072


# --- Azure OpenAI (always requires explicit dim) ---


class TestAzureOpenAIEmbeddingDimGuard:
    def test_any_model_requires_explicit_dim(self):
        with pytest.raises(ValueError, match=r"EMBEDDING_DIM.*Azure OpenAI"):
            _create_embedding_function(
                binding="azure_openai",
                model="my-custom-embedding-deployment",
                embedding_dim=None,
            )

    def test_configured_model_accepts_explicit_dim(self):
        func = _create_embedding_function(
            binding="azure_openai",
            model="my-custom-embedding-deployment",
            embedding_dim=1536,
        )
        assert func.embedding_dim == 1536

    def test_env_deployment_without_model_requires_explicit_dim(self):
        """Regression: AZURE_EMBEDDING_DEPLOYMENT set but EMBEDDING_MODEL unset."""
        with patch.dict(
            "os.environ", {"AZURE_EMBEDDING_DEPLOYMENT": "text-embedding-3-large"}
        ):
            with pytest.raises(ValueError, match=r"EMBEDDING_DIM.*Azure OpenAI"):
                _create_embedding_function(
                    binding="azure_openai",
                    model=None,
                    embedding_dim=None,
                )

    def test_message_names_the_deployment_that_wins_at_runtime(self):
        """azure_openai_embed resolves AZURE_EMBEDDING_DEPLOYMENT *before* the
        configured model, so the guard must name the deployment, not the model."""
        with patch.dict("os.environ", {"AZURE_EMBEDDING_DEPLOYMENT": "env-deployment"}):
            with pytest.raises(ValueError) as excinfo:
                _create_embedding_function(
                    binding="azure_openai",
                    model="model-deployment",
                    embedding_dim=None,
                )
        assert "env-deployment" in str(excinfo.value)
        assert "model-deployment" not in str(excinfo.value)


# --- Non-positive EMBEDDING_DIM must never satisfy the guard ---


class TestNonPositiveEmbeddingDim:
    """EMBEDDING_DIM=0 is not "a dimension is configured".

    The effective dimension is resolved with a truthiness test, so 0 silently
    falls back to the provider default. The guard must treat it as unset, and
    the config layer must reject it outright.
    """

    def test_zero_dim_does_not_satisfy_the_custom_model_guard(self):
        with pytest.raises(ValueError, match=r"EMBEDDING_DIM.*text-embedding-3-large"):
            _create_embedding_function(
                binding="openai",
                model="text-embedding-3-large",
                embedding_dim=0,
            )

    def test_zero_dim_does_not_satisfy_the_azure_guard(self):
        with pytest.raises(ValueError, match=r"EMBEDDING_DIM.*Azure OpenAI"):
            _create_embedding_function(
                binding="azure_openai",
                model="my-custom-embedding-deployment",
                embedding_dim=0,
            )

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_config_layer_rejects_non_positive_dim(self, monkeypatch, value):
        monkeypatch.setattr(sys, "argv", ["lightrag-server"])
        monkeypatch.setenv("EMBEDDING_DIM", value)
        from lightrag.api.config import parse_args

        with pytest.raises(SystemExit, match=r"EMBEDDING_DIM must be a positive"):
            parse_args()

    def test_config_layer_accepts_positive_dim(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["lightrag-server"])
        monkeypatch.setenv("EMBEDDING_DIM", "1024")
        from lightrag.api.config import parse_args

        assert parse_args().embedding_dim == 1024


# --- lollms (no guard — ignores model parameter) ---


class TestLollmsNoGuard:
    def test_no_guard_applied(self):
        func = _create_embedding_function(
            binding="lollms",
            model="some-model",
            embedding_dim=None,
        )
        assert func is not None
