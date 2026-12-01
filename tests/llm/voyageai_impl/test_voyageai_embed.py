"""Unit tests for lightrag.llm.voyageai.

These tests mock voyageai.AsyncClient so they run fully offline.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from lightrag.embedding_usage import EmbeddingUsageMonitor


pytestmark = pytest.mark.offline


@pytest.fixture
def fake_voyage_response():
    """Build a fake VoyageAI embed response with N rows of fixed-dim vectors."""

    def _make(n: int, dim: int = 8) -> MagicMock:
        rng = np.linspace(0.0, 1.0, num=dim, dtype=np.float32)
        rows = [rng.tolist() for _ in range(n)]
        resp = MagicMock()
        resp.embeddings = rows
        resp.total_tokens = 17
        return resp

    return _make


@pytest.fixture
def patched_async_client(fake_voyage_response):
    """Patch voyageai.AsyncClient so each call returns a recorded response."""
    captured: list[dict] = []

    async def fake_embed(**kwargs):
        captured.append(kwargs)
        return fake_voyage_response(len(kwargs["texts"]))

    fake_client = MagicMock()
    fake_client.embed = fake_embed

    with patch(
        "lightrag.llm.voyageai.voyageai.AsyncClient", return_value=fake_client
    ) as m:
        yield captured, m


@pytest.mark.asyncio
async def test_voyageai_embed_passes_model(patched_async_client):
    """The function should forward the model parameter to the SDK."""
    captured, _ = patched_async_client
    from lightrag.llm.voyageai import voyageai_embed

    with EmbeddingUsageMonitor(limit=100).collecting() as reported:
        out = await voyageai_embed.func(
            texts=["hello", "world"], model="voyage-3-lite", api_key="fake"
        )

    assert isinstance(out, np.ndarray)
    assert out.shape[0] == 2
    assert len(captured) == 1
    assert captured[0]["model"] == "voyage-3-lite"
    # The SDK's token total reaches the embedding token counter check.
    assert reported.prompt_tokens == 17


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, None),
        ("  ", None),
        ("DEFAULT_VOYAGEAI_ENDPOINT", None),
        (" https://voyage-gw.example/v1 ", "https://voyage-gw.example/v1"),
    ],
    ids=["unset", "blank", "sentinel", "gateway"],
)
@pytest.mark.asyncio
async def test_voyageai_embed_base_url_reaches_client(
    patched_async_client, base_url, expected
):
    """An unset/sentinel endpoint must leave base_url to the SDK (it derives
    the host from the key type); a real URL is passed through, stripped."""
    _, client_cls = patched_async_client
    from lightrag.llm.voyageai import voyageai_embed

    await voyageai_embed.func(texts=["x"], api_key="fake", base_url=base_url)

    client_kwargs = client_cls.call_args.kwargs
    assert client_kwargs.get("base_url") == expected
    assert ("base_url" in client_kwargs) == (expected is not None)


@pytest.mark.asyncio
async def test_voyageai_embed_accepts_legacy_voyage_api_key(
    patched_async_client, monkeypatch
):
    """Setting only VOYAGE_API_KEY (the SDK's name) must work for backward compat."""
    captured, _ = patched_async_client
    monkeypatch.delenv("VOYAGEAI_API_KEY", raising=False)
    monkeypatch.setenv("VOYAGE_API_KEY", "key-from-legacy-name")

    from lightrag.llm.voyageai import voyageai_embed

    await voyageai_embed.func(texts=["x"], model="voyage-3")
    assert len(captured) == 1


@pytest.mark.asyncio
async def test_voyageai_embed_accepts_voyageai_api_key(
    patched_async_client, monkeypatch
):
    """The newer VOYAGEAI_API_KEY name must also still work."""
    captured, _ = patched_async_client
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setenv("VOYAGEAI_API_KEY", "key-from-new-name")

    from lightrag.llm.voyageai import voyageai_embed

    await voyageai_embed.func(texts=["x"], model="voyage-3")
    assert len(captured) == 1


@pytest.mark.asyncio
async def test_voyageai_embed_raises_when_no_api_key(monkeypatch):
    """Without any API key configured the call should raise ValueError."""
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.delenv("VOYAGEAI_API_KEY", raising=False)

    from lightrag.llm.voyageai import voyageai_embed

    with pytest.raises(ValueError, match="VOYAGE_API_KEY"):
        await voyageai_embed.func(texts=["x"])


@pytest.mark.asyncio
async def test_voyageai_embed_forwards_input_type(patched_async_client):
    """input_type kwarg must reach the SDK so callers can drive query/document selection."""
    captured, _ = patched_async_client
    from lightrag.llm.voyageai import voyageai_embed

    await voyageai_embed.func(texts=["q"], api_key="fake", input_type="query")
    await voyageai_embed.func(texts=["d"], api_key="fake", input_type="document")
    assert captured[0]["input_type"] == "query"
    assert captured[1]["input_type"] == "document"


@pytest.mark.asyncio
async def test_voyageai_embed_maps_context_to_input_type(patched_async_client):
    """LightRAG query/document context should drive VoyageAI's input_type."""
    captured, _ = patched_async_client
    from lightrag.llm.voyageai import voyageai_embed

    await voyageai_embed.func(texts=["q"], api_key="fake", context="query")
    await voyageai_embed.func(texts=["d"], api_key="fake", context="document")
    assert captured[0]["input_type"] == "query"
    assert captured[1]["input_type"] == "document"


@pytest.mark.asyncio
async def test_voyageai_embed_explicit_input_type_overrides_context(
    patched_async_client,
):
    """Explicit input_type must keep direct callers backward compatible."""
    captured, _ = patched_async_client
    from lightrag.llm.voyageai import voyageai_embed

    await voyageai_embed.func(
        texts=["x"], api_key="fake", input_type="document", context="query"
    )
    assert captured[0]["input_type"] == "document"


def test_voyageai_embed_declares_asymmetric_support():
    from lightrag.llm.voyageai import voyageai_embed

    assert voyageai_embed.supports_asymmetric is True


def test_anthropic_embed_deprecation_shim():
    """``anthropic_embed`` must remain importable and emit DeprecationWarning."""
    import warnings

    from lightrag.llm.anthropic import anthropic_embed  # must not ImportError

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        coro = anthropic_embed(texts=["x"], api_key="ignored-mock")
        # Close the coroutine to silence "never awaited" runtime warnings;
        # we only care that the deprecation warning fired at call time.
        if hasattr(coro, "close"):
            coro.close()

    assert any(issubclass(w.category, DeprecationWarning) for w in caught), (
        "anthropic_embed should warn DeprecationWarning"
    )


@pytest.mark.asyncio
async def test_voyageai_embed_reraises_original_error_after_retries(monkeypatch):
    """Exhausted retries surface the provider's own error, not RetryError."""
    from voyageai.error import RateLimitError

    from lightrag.llm.voyageai import voyageai_embed

    error = RateLimitError("rate limited, try again later")
    fake_client = MagicMock()
    fake_client.embed = AsyncMock(side_effect=error)
    monkeypatch.setattr(voyageai_embed.func.retry, "sleep", AsyncMock())

    with patch("lightrag.llm.voyageai.voyageai.AsyncClient", return_value=fake_client):
        with pytest.raises(RateLimitError) as exc_info:
            await voyageai_embed.func(["hello"], api_key="fake")

    assert exc_info.value is error
    assert fake_client.embed.await_count == 3
