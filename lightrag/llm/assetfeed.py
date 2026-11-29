import os
import pipmaster as pm  # Pipmaster for dynamic library install

# install specific modules
if not pm.is_installed("aiohttp"):
    pm.install("aiohttp")
if not pm.is_installed("tenacity"):
    pm.install("tenacity")

import numpy as np
import aiohttp
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)
from lightrag.llm._aiohttp_retry import is_transient_aiohttp_error
from lightrag.utils import embedding_timeout, wrap_embedding_func_with_attrs, logger

ASSETFEED_EMBEDDINGS_URL = "https://api.assetfeed.com/api/v1/models/embeddings"


@wrap_embedding_func_with_attrs(
    embedding_dim=1024,
    max_token_size=1024,
    model_name="assetfeed/assetfeed-embed-v1",
    supports_asymmetric=True,
    send_dimensions=True,
)
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_exception(is_transient_aiohttp_error),
    # Surface the last attempt's own exception rather than tenacity.RetryError.
    reraise=True,
)
async def assetfeed_embed(
    texts: list[str],
    model: str = "assetfeed/assetfeed-embed-v1",
    embedding_dim: int | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    context: str | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """Generate embeddings for a list of texts using the AssetFeed embeddings API.

    The API takes up to 64 texts per request and returns 1024, 512 or 256
    dimensions. Queries are truncated at 512 tokens and documents at 1024. See
    https://assetfeed.com/models/embeddings.

    Args:
        texts: List of texts to embed.
        model: The AssetFeed embedding model.
        embedding_dim: Output dimension (1024, 512 or 256). Injected by the
            EmbeddingFunc wrapper from the decorator; do not pass it manually.
        base_url: Optional endpoint override.
        api_key: AssetFeed API key. If None, uses the ``ASSETFEED_API_KEY``
            environment variable.
        context: "query" for search queries, "document" for indexed content.
            Injected by the EmbeddingFunc wrapper (``supports_asymmetric=True``)
            and sent as the API's ``input_type``. When None, the API default
            (document) applies.
        timeout: Total request timeout in seconds for one attempt. None (the
            default) uses LightRAG's ``default_embedding_timeout`` inside a
            LightRAG embedding call; 0 or a negative value, or None outside
            one, keeps aiohttp's session default (300 s).

    Returns:
        A numpy array of embeddings in input order.

    Raises:
        ValueError: If no API key is available or the response is malformed.
        aiohttp.ClientResponseError: If the API returns an error response.
            Connection failures and 408 / 409 / 429 / 5xx responses are retried
            up to three attempts first; the last attempt's exception is raised
            as-is, never wrapped in ``tenacity.RetryError``.
    """
    if not texts:
        return np.array([])

    effective_api_key = api_key or os.getenv("ASSETFEED_API_KEY")
    if not effective_api_key:
        raise ValueError("ASSETFEED_API_KEY environment variable is required")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {effective_api_key}",
    }
    payload: dict = {"model": model, "input": texts, "encoding_format": "float"}
    if embedding_dim is not None:
        payload["dimensions"] = embedding_dim
    if context in ("query", "document"):
        payload["input_type"] = context

    # None keeps aiohttp's session default (ClientTimeout(total=None) never times out).
    session_kwargs = {}
    effective_timeout = embedding_timeout(timeout)
    if effective_timeout is not None:
        session_kwargs["timeout"] = aiohttp.ClientTimeout(total=effective_timeout)

    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(
            base_url or ASSETFEED_EMBEDDINGS_URL, headers=headers, json=payload
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                logger.error(f"AssetFeed API error {response.status}: {error_text}")
                raise aiohttp.ClientResponseError(
                    request_info=response.request_info,
                    history=response.history,
                    status=response.status,
                    message=f"AssetFeed API error: {error_text}",
                )
            data_list = (await response.json()).get("data") or []

    if len(data_list) != len(texts):
        raise ValueError(
            f"AssetFeed API returned {len(data_list)} embeddings for {len(texts)} texts"
        )

    # Vector stores consume rows positionally, not by the provider's index.
    if any("index" in row for row in data_list):
        indices = [row.get("index") for row in data_list]
        if any(type(index) is not int for index in indices) or set(indices) != set(
            range(len(texts))
        ):
            raise ValueError(
                f"AssetFeed API returned invalid embedding indices for "
                f"{len(texts)} texts (first 10: {indices[:10]})"
            )
        data_list = sorted(data_list, key=lambda row: row["index"])

    return np.array([row["embedding"] for row in data_list], dtype=np.float32)
