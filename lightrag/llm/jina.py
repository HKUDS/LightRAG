import os
import pipmaster as pm  # Pipmaster for dynamic library install

# install specific modules
if not pm.is_installed("aiohttp"):
    pm.install("aiohttp")
if not pm.is_installed("tenacity"):
    pm.install("tenacity")

import numpy as np
import base64
import aiohttp
from tenacity import (
    retry,
    wait_exponential,
    retry_if_exception,
)
from lightrag.llm._aiohttp_retry import (
    aiohttp_retry_after,
    is_aiohttp_rate_limit_error,
    is_transient_aiohttp_error,
)
from lightrag.llm._rate_limit_retry import (
    RateLimitAwareRetry,
    embedding_rate_limit_budget,
)
from lightrag.embedding_usage import report_embedding_usage
from lightrag.utils import embedding_timeout, wrap_embedding_func_with_attrs, logger


async def fetch_data(url, headers, data, timeout=None):
    # ``timeout`` is a resolved value: None keeps aiohttp's session default
    # rather than building ClientTimeout(total=None), which never times out.
    session_kwargs = {}
    if timeout is not None:
        session_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(url, headers=headers, json=data) as response:
            if response.status != 200:
                error_text = await response.text(errors="replace")

                # Check if the error response is HTML (common for 502, 503, etc.).
                # The doctype is case-insensitive in HTML, and a legacy one
                # (<!DOCTYPE HTML PUBLIC ...>) continues after "html", so the
                # prefix is compared lowercased and without the closing ">".
                content_type = response.headers.get("content-type", "").lower()
                is_html_error = (
                    error_text.strip().lower().startswith("<!doctype html")
                    or "text/html" in content_type
                )

                if is_html_error:
                    # Provide clean, user-friendly error messages for HTML error pages
                    if response.status == 502:
                        clean_error = "Bad Gateway (502) - Jina AI service temporarily unavailable. Please try again in a few minutes."
                    elif response.status == 503:
                        clean_error = "Service Unavailable (503) - Jina AI service is temporarily overloaded. Please try again later."
                    elif response.status == 504:
                        clean_error = "Gateway Timeout (504) - Jina AI service request timed out. Please try again."
                    else:
                        clean_error = f"HTTP {response.status} - Jina AI service error. Please try again later."
                else:
                    # Use original error text if it's not HTML
                    clean_error = error_text

                logger.error(f"Jina API error {response.status}: {clean_error}")
                raise aiohttp.ClientResponseError(
                    request_info=response.request_info,
                    history=response.history,
                    status=response.status,
                    message=f"Jina API error: {clean_error}",
                    # Retry-After, read by the 429 schedule below.
                    headers=response.headers,
                )
            response_json = await response.json()
            if not isinstance(response_json, dict):
                raise ValueError(
                    "Jina API returned a non-object response body: "
                    f"{type(response_json).__name__}"
                )
            # For the embedding token counter check; a no-op unless one is running.
            usage = response_json.get("usage")
            if isinstance(usage, dict):
                report_embedding_usage(
                    usage.get("prompt_tokens") or usage.get("total_tokens")
                )
            data_list = response_json.get("data", [])
            if not data_list:
                # A gateway or custom endpoint can answer 200 with an error
                # body and no data; name that error instead of reporting an
                # unexplained empty result.
                error = response_json.get("error")
                if error:
                    raise ValueError(f"Jina API returned no embedding data: {error}")
                return []
            if not isinstance(data_list, list):
                raise ValueError(
                    "Jina API returned embedding data that is not a list: "
                    f"{type(data_list).__name__}"
                )
            return data_list


# A throughput 429 is waited out within the call's embedding timeout (the
# shared schedule in lightrag.llm._rate_limit_retry); every other transient
# error gets three attempts.
_EMBED_RETRY = RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=60),
    embedding_rate_limit_budget,
    is_rate_limit=is_aiohttp_rate_limit_error,
    retry_after=aiohttp_retry_after,
)


@wrap_embedding_func_with_attrs(
    embedding_dim=2048,
    max_token_size=8192,
    model_name="jina-embeddings-v4",
    supports_asymmetric=True,
)
@retry(
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    retry=retry_if_exception(is_transient_aiohttp_error),
    # Surface the last attempt's own exception rather than tenacity.RetryError,
    # so the document's error_msg carries Jina's message and callers can still
    # catch aiohttp.ClientResponseError.
    reraise=True,
)
async def jina_embed(
    texts: list[str],
    model: str = "jina-embeddings-v4",
    embedding_dim: int = 2048,
    late_chunking: bool = False,
    base_url: str = None,
    api_key: str = None,
    context: str | None = None,
    task: str | None = None,
    timeout: float | None = None,
) -> np.ndarray:
    """Generate embeddings for a list of texts using Jina AI's API.

    Args:
        texts: List of texts to embed.
        model: The Jina embedding model to use (default: jina-embeddings-v4).
            Supported models: jina-embeddings-v3, jina-embeddings-v4, etc.
        embedding_dim: The embedding dimensions (default: 2048 for jina-embeddings-v4).
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper.
            Do NOT manually pass this parameter when calling the function directly.
            The dimension is controlled by the @wrap_embedding_func_with_attrs decorator.
            Manually passing a different value will trigger a warning and be ignored.
            When provided (by EmbeddingFunc), it will be passed to the Jina API for dimension reduction.
        late_chunking: Whether to use late chunking.
        base_url: Optional base URL for the Jina API.
        api_key: Optional Jina API key. If None, uses the JINA_API_KEY environment variable.
        context: The embedding context - "query" for search queries, "document" for indexed content.
            **IMPORTANT**: This parameter is automatically injected by the EmbeddingFunc wrapper
            when supports_asymmetric=True. When ``task`` is left at its default of None,
            ``context`` drives the task selection.
        task: Embedding task mode. Default is None so that ``context`` (when present)
            picks the right Jina task:
            - "retrieval.query" for context="query"
            - "retrieval.passage" for context="document"
            - "text-matching" otherwise (true backward-compatible default)
            Any explicit non-None task value overrides context-based selection.
        timeout: Total request timeout in seconds for one attempt. None (the
            default) uses LightRAG's ``default_embedding_timeout`` inside a
            LightRAG embedding call; 0 or a negative value, or None outside
            one, keeps aiohttp's session default (300 s).


    Returns:
        A numpy array of embeddings in input order. Indexed responses are
        validated and reordered; responses without indices retain
        their response order for compatibility with custom endpoints.
        Each row's embedding is read as base64 or a plain float list,
        whichever a custom endpoint actually returns.

    Raises:
        aiohttp.ClientError: If there is a connection error with the Jina API.
        aiohttp.ClientResponseError: If the Jina API returns an error response.
            Connection failures and 408 / 409 / 5xx responses are retried up
            to three attempts first; a 429 is retried with backoff (honoring
            ``Retry-After``) within the embedding timeout. The last attempt's
            exception is raised as-is, never wrapped in ``tenacity.RetryError``.
        TimeoutError: If an attempt exceeds ``timeout``; retried the same way.
    """
    effective_api_key = api_key or os.getenv("JINA_API_KEY")
    if not effective_api_key:
        raise ValueError("JINA_API_KEY environment variable is required")

    url = base_url or "https://api.jina.ai/v1/embeddings"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {effective_api_key}",
    }

    # Determine task based on context if not explicitly provided
    if task is None:
        if context == "query":
            task = "retrieval.query"
        elif context == "document":
            task = "retrieval.passage"
        else:
            task = "text-matching"  # Default for backward compatibility

    data = {
        "model": model,
        "task": task,
        "dimensions": embedding_dim,
        "embedding_type": "base64",
        "input": texts,
    }

    # Only add optional parameters if they have non-default values
    if late_chunking:
        data["late_chunking"] = late_chunking

    logger.debug(
        f"Jina embedding request: {len(texts)} texts, dimensions: {embedding_dim}"
    )

    try:
        data_list = await fetch_data(
            url, headers, data, timeout=embedding_timeout(timeout)
        )

        if not data_list:
            logger.error("Jina API returned empty data list")
            raise ValueError("Jina API returned empty data list")

        if len(data_list) != len(texts):
            logger.error(
                f"Jina API returned {len(data_list)} embeddings for {len(texts)} texts"
            )
            raise ValueError(
                f"Jina API returned {len(data_list)} embeddings for {len(texts)} texts"
            )

        # Rows from a gateway or custom endpoint are not guaranteed to carry
        # the documented shape; reject them by name instead of crashing on
        # string indices or a missing key below.
        for position, row in enumerate(data_list):
            if not isinstance(row, dict) or not isinstance(
                row.get("embedding"), (list, str)
            ):
                raise ValueError(
                    f"Jina API returned a malformed embedding row at "
                    f"position {position}: expected an object with an "
                    f"'embedding' list or base64 string"
                )

        # Vector stores consume rows positionally, not by the provider's index.
        if any("index" in row for row in data_list):
            indices = [row.get("index") for row in data_list]
            if any(type(index) is not int for index in indices) or set(indices) != set(
                range(len(texts))
            ):
                raise ValueError(
                    f"Jina API returned invalid embedding indices for "
                    f"{len(texts)} texts (first 10: {indices[:10]})"
                )
            data_list = sorted(data_list, key=lambda row: row["index"])

        # A custom endpoint may ignore "embedding_type" and return plain float
        # lists, so decode each row by its own shape.
        embeddings = np.array(
            [
                np.array(dp["embedding"], dtype=np.float32)
                if isinstance(dp["embedding"], list)
                else np.frombuffer(base64.b64decode(dp["embedding"]), dtype=np.float32)
                for dp in data_list
            ]
        )
        logger.debug(f"Jina embeddings generated: shape {embeddings.shape}")

        return embeddings

    except Exception as e:
        logger.error(f"Jina embedding error: {e}")
        raise
