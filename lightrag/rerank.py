from __future__ import annotations

import os
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception,
    wait_exponential,
)

from .llm._aiohttp_retry import (
    aiohttp_retry_after,
    is_aiohttp_rate_limit_error,
    is_transient_aiohttp_error,
)
from .llm._rate_limit_retry import RateLimitAwareRetry, rerank_rate_limit_budget
from .utils import (
    logger,
    normalize_rerank_result,
    rerank_timeout,
    run_in_tokenizer_executor,
)

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)

# Default per-document token budget when chunking for rerank.
# 4096 matches Cohere rerank-v3.5; smaller models (e.g. ColBERT, 512-token limit)
# should override this to leave margin below their hard limit.
DEFAULT_RERANK_MAX_TOKENS_PER_DOC = 4096

# Practical lower bound for a rerank chunk window. Below this the loop still
# terminates (guaranteed by the max_tokens >= 1 guard and the overlap clamp), but
# every document explodes into many tiny, low-signal chunks — inflating the request
# payload and the number of scores to aggregate. Configured values below this are
# accepted but warned about at startup rather than silently degrading query latency.
MIN_PRACTICAL_RERANK_MAX_TOKENS = 64


def chunk_documents_for_rerank(
    documents: List[str],
    max_tokens: int = 480,
    overlap_tokens: int = 32,
    tokenizer_model: str = "gpt-4o-mini",
) -> Tuple[List[str], List[int]]:
    """
    Chunk documents that exceed token limit for reranking.

    Args:
        documents: List of document strings to chunk
        max_tokens: Maximum tokens per chunk (default 480 to leave margin for 512 limit)
        overlap_tokens: Number of tokens to overlap between chunks
        tokenizer_model: Model name for tiktoken tokenizer

    Returns:
        Tuple of (chunked_documents, original_doc_indices)
        - chunked_documents: List of document chunks (may be more than input)
        - original_doc_indices: Maps each chunk back to its original document index

    Raises:
        TokenBudgetError: If one complete Unicode code point exceeds max_tokens
            when using the tokenizer; lossy replacement characters are not emitted.
    """
    if max_tokens < 1:
        # max_tokens=0 makes the chunk window zero-width and the loop never advances
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")

    if overlap_tokens < 0:
        # Checked up front, before the tokenizer/fallback branching below, so a
        # negative value is always rejected -- including for a short document
        # that never enters either windowing loop and would otherwise let the
        # invalid value pass through unnoticed.
        raise ValueError(f"overlap_tokens must be non-negative, got {overlap_tokens}")

    # Clamp overlap_tokens to ensure the loop always advances.
    # If overlap_tokens >= max_tokens the loop would never progress. Recover by
    # clamping to max_tokens // 2 rather than max_tokens - 1: the latter leaves an
    # advance of a single token per step, exploding a document into O(tokens) chunks.
    # Halving keeps the advance at ~half the window (0 overlap when max_tokens == 1).
    if overlap_tokens >= max_tokens:
        original_overlap = overlap_tokens
        overlap_tokens = max_tokens // 2
        logger.warning(
            f"overlap_tokens ({original_overlap}) must be less than max_tokens ({max_tokens}). "
            f"Clamping to {overlap_tokens} to prevent infinite loop."
        )

    try:
        from .utils import TiktokenTokenizer

        tokenizer = TiktokenTokenizer(model_name=tokenizer_model)
    except Exception as e:
        logger.warning(
            f"Failed to initialize tokenizer: {e}. Using character-based approximation."
        )
        # Fallback: approximate 1 token ≈ 4 characters
        max_chars = max_tokens * 4
        overlap_chars = overlap_tokens * 4

        chunked_docs = []
        doc_indices = []

        for idx, doc in enumerate(documents):
            if len(doc) <= max_chars:
                chunked_docs.append(doc)
                doc_indices.append(idx)
            else:
                # Split into overlapping chunks
                start = 0
                while start < len(doc):
                    end = min(start + max_chars, len(doc))
                    chunk = doc[start:end]
                    chunked_docs.append(chunk)
                    doc_indices.append(idx)

                    if end >= len(doc):
                        break
                    start = end - overlap_chars

        return chunked_docs, doc_indices

    # Use tokenizer for accurate chunking
    chunked_docs = []
    doc_indices = []

    for idx, doc in enumerate(documents):
        tokens = tokenizer.encode(doc)

        if len(tokens) <= max_tokens:
            # Document fits in one chunk
            chunked_docs.append(doc)
            doc_indices.append(idx)
        else:
            # Token windows can cut through a Unicode code point. Use source
            # spans so each chunk preserves text and fits after re-encoding.
            for span in tokenizer.split_by_token_limit(doc, max_tokens, overlap_tokens):
                chunked_docs.append(doc[span.start : span.end])
                doc_indices.append(idx)

    return chunked_docs, doc_indices


async def achunk_documents_for_rerank(
    documents: List[str],
    max_tokens: int = 480,
    overlap_tokens: int = 32,
    tokenizer_model: str = "gpt-4o-mini",
) -> Tuple[List[str], List[int]]:
    """Async :func:`chunk_documents_for_rerank`.

    Reranking runs on the query path and this function encodes every document
    once, then re-encodes candidate windows of each over-budget document while
    searching for safe boundaries, so on the event loop it scales the stall with
    the number and size of retrieved chunks. The whole function is a single
    submission; splitting it per document would make the executor queue grow with
    the result set instead of with the number of in-flight requests.
    """
    return await run_in_tokenizer_executor(
        chunk_documents_for_rerank,
        documents,
        max_tokens,
        overlap_tokens,
        tokenizer_model,
    )


def aggregate_chunk_scores(
    chunk_results: List[Dict[str, Any]],
    doc_indices: List[int],
    num_original_docs: int,
    aggregation: str = "max",
) -> List[Dict[str, Any]]:
    """
    Aggregate rerank scores from document chunks back to original documents.

    Args:
        chunk_results: Rerank results for chunks [{"index": chunk_idx, "relevance_score": score}, ...]
        doc_indices: Maps each chunk index to original document index
        num_original_docs: Total number of original documents
        aggregation: Strategy for aggregating scores ("max", "mean", "first").
            "first" selects the score of each document's earliest scored chunk
            (lowest chunk index present in chunk_results), independent of
            provider result ordering. A chunk index the provider returns more
            than once counts once, at its highest score, under every strategy.

    Returns:
        List of results for original documents [{"index": doc_idx, "relevance_score": score}, ...]
    """
    if not chunk_results or not doc_indices:
        return []

    # Keep one score per chunk, matching indexed query reranking.
    doc_scores: Dict[int, Dict[int, float]] = {}

    for result in chunk_results:
        normalized_result, _ = normalize_rerank_result(result, len(doc_indices))
        if normalized_result is None:
            continue

        chunk_idx = normalized_result["index"]
        score = normalized_result["relevance_score"]

        original_doc_idx = doc_indices[chunk_idx]
        if (
            isinstance(original_doc_idx, int)
            and 0 <= original_doc_idx < num_original_docs
        ):
            scores = doc_scores.setdefault(original_doc_idx, {})
            scores[chunk_idx] = max(scores.get(chunk_idx, score), score)

    # Aggregate scores
    aggregated_results = []
    # Preserve original document order for tied scores.
    for doc_idx in range(num_original_docs):
        if doc_idx not in doc_scores:
            continue
        entries = doc_scores[doc_idx]

        if aggregation == "max":
            final_score = max(entries.values())
        elif aggregation == "mean":
            final_score = sum(entries.values()) / len(entries)
        elif aggregation == "first":
            # Providers typically return results sorted by score, not chunk order.
            final_score = entries[min(entries)]
        else:
            logger.warning(f"Unknown aggregation strategy: {aggregation}, using max")
            final_score = max(entries.values())

        aggregated_results.append(
            {
                "index": doc_idx,
                "relevance_score": final_score,
            }
        )

    # Sort by relevance score (descending)
    aggregated_results.sort(key=lambda x: x["relevance_score"], reverse=True)

    return aggregated_results


# A throughput 429 is waited out within the call's rerank timeout (the shared
# schedule in lightrag.llm._rate_limit_retry); every other transient error
# gets three attempts.
_RERANK_RETRY = RateLimitAwareRetry(
    wait_exponential(multiplier=1, min=4, max=60),
    rerank_rate_limit_budget,
    is_rate_limit=is_aiohttp_rate_limit_error,
    retry_after=aiohttp_retry_after,
)


def _normalize_api_key(api_key: Optional[str]) -> Optional[str]:
    """Treat empty or whitespace-only API keys as unset."""
    if api_key is None or not api_key.strip():
        return None
    return api_key


@retry(
    stop=_RERANK_RETRY.stop,
    wait=_RERANK_RETRY.wait,
    retry=retry_if_exception(is_transient_aiohttp_error),
    # Surface the last attempt's own exception rather than tenacity.RetryError,
    # so the "Error during reranking" log names the provider's message.
    reraise=True,
)
async def generic_rerank_api(
    query: str,
    documents: List[str],
    model: str,
    base_url: str,
    api_key: Optional[str],
    top_n: Optional[int] = None,
    return_documents: Optional[bool] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    response_format: str = "standard",  # "standard" (Jina/Cohere) or "aliyun"
    request_format: str = "standard",  # "standard" (Jina/Cohere) or "aliyun"
    enable_chunking: bool = False,
    max_tokens_per_doc: int = 480,
    timeout: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Generic rerank API call for Jina/Cohere/Aliyun models.

    Args:
        query: The search query
        documents: List of strings to rerank
        model: Model name to use
        base_url: API endpoint URL
        api_key: API key for authentication
        top_n: Number of top results to return
        return_documents: Whether to return document text (Jina only)
        extra_body: Additional body parameters, merged into the request last.
            Its ``top_n`` therefore takes precedence over the explicit
            ``top_n``; with chunking enabled it limits documents after
            aggregation instead, and neither limit is sent to the provider.
        response_format: Response format type ("standard" for Jina/Cohere, "aliyun" for Aliyun)
        request_format: Request format type
        enable_chunking: Whether to chunk documents exceeding token limit
        max_tokens_per_doc: Maximum tokens per document for chunking
        timeout: Total request timeout in seconds for one attempt. None (the
            default) uses LightRAG's ``default_rerank_timeout`` inside a
            LightRAG rerank call; 0 or a negative value, or None outside one,
            keeps aiohttp's session default (300 s).

    Returns:
        List of dictionary of ["index": int, "relevance_score": float].
        Returns an empty list for a non-object JSON response or no usable results.

    Raises:
        aiohttp.ClientResponseError: If the rerank API returns a non-200
            response. Connection failures and 408 / 409 / 5xx responses are
            retried up to three attempts first; a 429 is retried with backoff
            (honoring ``Retry-After``) within the rerank timeout. The last
            attempt's exception is raised as-is, never wrapped in
            ``tenacity.RetryError``.
        TimeoutError: If an attempt exceeds ``timeout``; retried the same way.
        ValueError: If ``top_n`` is negative, ``extra_body["top_n"]`` is not a
            non-negative integer with chunking enabled, or ``response_format``
            is unsupported.
    """
    if not base_url:
        raise ValueError("Base URL is required")

    if top_n is not None and top_n < 0:
        # A negative slice stop would silently drop the last |top_n| results.
        raise ValueError(f"top_n must be non-negative, got {top_n}")

    if response_format not in ("aliyun", "standard"):
        raise ValueError(f"Unsupported response format: {response_format}")

    headers = {"Content-Type": "application/json"}
    normalized_api_key = _normalize_api_key(api_key)
    if normalized_api_key is not None:
        headers["Authorization"] = f"Bearer {normalized_api_key}"

    # Handle document chunking if enabled
    original_documents = documents
    doc_indices = None
    original_top_n = top_n  # Save original top_n for post-aggregation limiting

    if enable_chunking:
        if extra_body is not None and "top_n" in extra_body:
            extra_body = extra_body.copy()
            extra_top_n = extra_body.pop("top_n")
            # Without chunking, extra_body overrides the explicit top_n in the
            # request, so it takes precedence here too.
            if extra_top_n is not None:
                if type(extra_top_n) is not int or extra_top_n < 0:
                    raise ValueError(
                        "extra_body['top_n'] must be a non-negative integer"
                    )
                original_top_n = extra_top_n

        documents, doc_indices = await achunk_documents_for_rerank(
            documents, max_tokens=max_tokens_per_doc
        )
        logger.debug(
            f"Chunked {len(original_documents)} documents into {len(documents)} chunks"
        )
        # When chunking is enabled, disable top_n at API level to get all chunk scores
        # This ensures proper document-level coverage after aggregation
        # We'll apply top_n to aggregated document results instead
        if top_n is not None:
            logger.debug(
                f"Chunking enabled: disabled API-level top_n={top_n} to ensure complete document coverage"
            )
            top_n = None

    # Build request payload based on request format
    if request_format == "aliyun":
        # Aliyun format: nested input/parameters structure
        payload = {
            "model": model,
            "input": {
                "query": query,
                "documents": documents,
            },
            "parameters": {},
        }

        # Add optional parameters to parameters object
        if top_n is not None:
            payload["parameters"]["top_n"] = top_n

        if return_documents is not None:
            payload["parameters"]["return_documents"] = return_documents

        # Add extra parameters to parameters object
        if extra_body:
            payload["parameters"].update(extra_body)
    else:
        # Standard format for Jina/Cohere/OpenAI
        payload = {
            "model": model,
            "query": query,
            "documents": documents,
        }

        # Add optional parameters
        if top_n is not None:
            payload["top_n"] = top_n

        # Only Jina API supports return_documents parameter
        if return_documents is not None and response_format in ("standard",):
            payload["return_documents"] = return_documents

        # Add extra parameters
        if extra_body:
            payload.update(extra_body)

    logger.debug(
        f"Rerank request: {len(documents)} documents, model: {model}, format: {response_format}"
    )

    # Omitted (not ClientTimeout(total=None), which never times out) when
    # LightRAG sets no timeout, so aiohttp's session default applies.
    session_kwargs: Dict[str, Any] = {}
    effective_timeout = rerank_timeout(timeout)
    if effective_timeout is not None:
        session_kwargs["timeout"] = aiohttp.ClientTimeout(total=effective_timeout)

    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(base_url, headers=headers, json=payload) as response:
            if response.status != 200:
                error_text = await response.text(errors="replace")
                content_type = response.headers.get("content-type", "").lower()
                # The doctype is case-insensitive in HTML, and a legacy one
                # (<!DOCTYPE HTML PUBLIC ...>) continues after "html", so the
                # prefix is compared lowercased and without the closing ">".
                is_html_error = (
                    error_text.strip().lower().startswith("<!doctype html")
                    or "text/html" in content_type
                )
                if is_html_error:
                    if response.status == 502:
                        clean_error = "Bad Gateway (502) - Rerank service temporarily unavailable. Please try again in a few minutes."
                    elif response.status == 503:
                        clean_error = "Service Unavailable (503) - Rerank service is temporarily overloaded. Please try again later."
                    elif response.status == 504:
                        clean_error = "Gateway Timeout (504) - Rerank service request timed out. Please try again."
                    else:
                        clean_error = f"HTTP {response.status} - Rerank service error. Please try again later."
                else:
                    clean_error = error_text
                logger.error(f"Rerank API error {response.status}: {clean_error}")
                raise aiohttp.ClientResponseError(
                    request_info=response.request_info,
                    history=response.history,
                    status=response.status,
                    message=f"Rerank API error: {clean_error}",
                    # Retry-After, read by the 429 schedule above.
                    headers=response.headers,
                )

            response_json = await response.json()

            if not isinstance(response_json, dict):
                logger.warning(
                    "Expected rerank response to be a JSON object, got %s",
                    type(response_json).__name__,
                )
                return []

            if response_format == "aliyun":
                # Aliyun format: {"output": {"results": [...]}}
                output = response_json.get("output", {})
                if not isinstance(output, dict):
                    logger.warning(
                        "Expected 'output' to be a JSON object, got %s",
                        type(output).__name__,
                    )
                    return []
                results = output.get("results", [])
                if not isinstance(results, list):
                    logger.warning(
                        f"Expected 'output.results' to be list, got {type(results)}: {results}"
                    )
                    results = []
            else:
                # Standard format: {"results": [...]}
                results = response_json.get("results", [])
                if not isinstance(results, list):
                    logger.warning(
                        f"Expected 'results' to be list, got {type(results)}: {results}"
                    )
                    results = []
            if not results:
                logger.warning("Rerank API returned empty results")
                return []

            # Standardize valid provider results and report malformed entries as one
            # bounded summary rather than failing the entire user query.
            invalid_results = Counter()
            standardized_results = []
            for result in results:
                normalized_result, invalid_reason = normalize_rerank_result(
                    result, len(documents)
                )
                if normalized_result is None:
                    invalid_results[invalid_reason] += 1
                    continue
                standardized_results.append(normalized_result)

            if invalid_results:
                invalid_summary = ", ".join(
                    f"{reason}={count}"
                    for reason, count in sorted(invalid_results.items())
                )
                logger.warning(
                    "Discarded %s malformed rerank result(s): %s",
                    sum(invalid_results.values()),
                    invalid_summary,
                )

            if not standardized_results:
                logger.warning("Rerank API returned no usable results")
                return []

            # Aggregate chunk scores back to original documents if chunking was enabled
            if enable_chunking and doc_indices:
                standardized_results = aggregate_chunk_scores(
                    standardized_results,
                    doc_indices,
                    len(original_documents),
                    aggregation="max",
                )
                # Apply original top_n limit at document level (post-aggregation)
                # This preserves document-level semantics: top_n limits documents, not chunks
                if (
                    original_top_n is not None
                    and len(standardized_results) > original_top_n
                ):
                    standardized_results = standardized_results[:original_top_n]

            return standardized_results


async def cohere_rerank(
    query: str,
    documents: List[str],
    top_n: Optional[int] = None,
    api_key: Optional[str] = None,
    model: str = "rerank-v3.5",
    base_url: str = "https://api.cohere.com/v2/rerank",
    extra_body: Optional[Dict[str, Any]] = None,
    enable_chunking: bool = False,
    max_tokens_per_doc: int = 4096,
    timeout: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Rerank documents using Cohere API.

    Supports both standard Cohere API and Cohere-compatible proxies

    Args:
        query: The search query
        documents: List of strings to rerank
        top_n: Number of top results to return
        api_key: API key for authentication
        model: rerank model name (default: rerank-v3.5)
        base_url: API endpoint
        extra_body: Additional body for http request(reserved for extra params)
        enable_chunking: Whether to chunk documents exceeding max_tokens_per_doc
        max_tokens_per_doc: Maximum tokens per document (default: 4096 for Cohere v3.5)
        timeout: Request timeout in seconds; see ``generic_rerank_api``.

    Returns:
        List of dictionary of ["index": int, "relevance_score": float]

    Example:
        >>> # Standard Cohere API
        >>> results = await cohere_rerank(
        ...     query="What is the meaning of life?",
        ...     documents=["Doc1", "Doc2"],
        ...     api_key="your-cohere-key"
        ... )

        >>> # LiteLLM proxy with user authentication
        >>> results = await cohere_rerank(
        ...     query="What is vector search?",
        ...     documents=["Doc1", "Doc2"],
        ...     model="answerai-colbert-small-v1",
        ...     base_url="https://llm-proxy.example.com/v2/rerank",
        ...     api_key="your-proxy-key",
        ...     enable_chunking=True,
        ...     max_tokens_per_doc=480
        ... )
    """
    api_key = (
        _normalize_api_key(api_key)
        or _normalize_api_key(os.getenv("COHERE_API_KEY"))
        or _normalize_api_key(os.getenv("RERANK_BINDING_API_KEY"))
    )

    return await generic_rerank_api(
        query=query,
        documents=documents,
        model=model,
        base_url=base_url,
        api_key=api_key,
        top_n=top_n,
        return_documents=None,  # Cohere doesn't support this parameter
        extra_body=extra_body,
        response_format="standard",
        enable_chunking=enable_chunking,
        max_tokens_per_doc=max_tokens_per_doc,
        timeout=timeout,
    )


async def jina_rerank(
    query: str,
    documents: List[str],
    top_n: Optional[int] = None,
    api_key: Optional[str] = None,
    model: str = "jina-reranker-v2-base-multilingual",
    base_url: str = "https://api.jina.ai/v1/rerank",
    extra_body: Optional[Dict[str, Any]] = None,
    timeout: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Rerank documents using Jina AI API.

    Args:
        query: The search query
        documents: List of strings to rerank
        top_n: Number of top results to return
        api_key: API key
        model: rerank model name
        base_url: API endpoint
        extra_body: Additional body for http request(reserved for extra params)
        timeout: Request timeout in seconds; see ``generic_rerank_api``.

    Returns:
        List of dictionary of ["index": int, "relevance_score": float]
    """
    api_key = (
        _normalize_api_key(api_key)
        or _normalize_api_key(os.getenv("JINA_API_KEY"))
        or _normalize_api_key(os.getenv("RERANK_BINDING_API_KEY"))
    )

    return await generic_rerank_api(
        query=query,
        documents=documents,
        model=model,
        base_url=base_url,
        api_key=api_key,
        top_n=top_n,
        return_documents=False,
        extra_body=extra_body,
        response_format="standard",
        timeout=timeout,
    )


async def ali_rerank(
    query: str,
    documents: List[str],
    top_n: Optional[int] = None,
    api_key: Optional[str] = None,
    model: str = "gte-rerank-v2",
    base_url: str = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
    extra_body: Optional[Dict[str, Any]] = None,
    timeout: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Rerank documents using Aliyun DashScope API.

    Args:
        query: The search query
        documents: List of strings to rerank
        top_n: Number of top results to return
        api_key: Aliyun API key
        model: rerank model name
        base_url: API endpoint
        extra_body: Additional body for http request(reserved for extra params)
        timeout: Request timeout in seconds; see ``generic_rerank_api``.

    Returns:
        List of dictionary of ["index": int, "relevance_score": float]
    """
    api_key = (
        _normalize_api_key(api_key)
        or _normalize_api_key(os.getenv("DASHSCOPE_API_KEY"))
        or _normalize_api_key(os.getenv("RERANK_BINDING_API_KEY"))
    )

    return await generic_rerank_api(
        query=query,
        documents=documents,
        model=model,
        base_url=base_url,
        api_key=api_key,
        top_n=top_n,
        return_documents=False,  # Aliyun doesn't need this parameter
        extra_body=extra_body,
        response_format="aliyun",
        request_format="aliyun",
        timeout=timeout,
    )


"""Please run this test as a module:
python -m lightrag.rerank
"""
if __name__ == "__main__":
    import asyncio

    async def main():
        # Example usage - documents should be strings, not dictionaries
        docs = [
            "The capital of France is Paris.",
            "Tokyo is the capital of Japan.",
            "London is the capital of England.",
        ]

        query = "What is the capital of France?"

        # Test Jina rerank
        try:
            print("=== Jina Rerank ===")
            result = await jina_rerank(
                query=query,
                documents=docs,
                top_n=2,
            )
            print("Results:")
            for item in result:
                print(f"Index: {item['index']}, Score: {item['relevance_score']:.4f}")
                print(f"Document: {docs[item['index']]}")
        except Exception as e:
            print(f"Jina Error: {e}")

        # Test Cohere rerank
        try:
            print("\n=== Cohere Rerank ===")
            result = await cohere_rerank(
                query=query,
                documents=docs,
                top_n=2,
            )
            print("Results:")
            for item in result:
                print(f"Index: {item['index']}, Score: {item['relevance_score']:.4f}")
                print(f"Document: {docs[item['index']]}")
        except Exception as e:
            print(f"Cohere Error: {e}")

        # Test Aliyun rerank
        try:
            print("\n=== Aliyun Rerank ===")
            result = await ali_rerank(
                query=query,
                documents=docs,
                top_n=2,
            )
            print("Results:")
            for item in result:
                print(f"Index: {item['index']}, Score: {item['relevance_score']:.4f}")
                print(f"Document: {docs[item['index']]}")
        except Exception as e:
            print(f"Aliyun Error: {e}")

    asyncio.run(main())
