import base64
import sys
from typing import Any

if sys.version_info < (3, 9):
    pass
else:
    pass

import pipmaster as pm  # Pipmaster for dynamic library install

# install specific modules
if not pm.is_installed("openai"):
    pm.install("openai")

from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)
from tenacity import (
    retry,
    retry_if_exception,
    retry_if_exception_type,
)

from lightrag.embedding_usage import report_embedding_usage
from lightrag.llm.openai import (
    _EMBED_RETRY,
    _is_retryable_rate_limit_error,
    _is_transient_status_error,
)

from lightrag.utils import (
    embedding_timeout,
    wrap_embedding_func_with_attrs,
)


import numpy as np


@wrap_embedding_func_with_attrs(
    embedding_dim=2048, max_token_size=8192, model_name="nvidia_embedding_model"
)
@retry(
    # Same schedule as openai_embed: a throughput 429 is waited out within the
    # call's embedding timeout, every other error gets three attempts.
    stop=_EMBED_RETRY.stop,
    wait=_EMBED_RETRY.wait,
    # The client runs with max_retries=0, so this predicate must cover
    # everything the SDK's own loop retried: 429, >= 500, 408 and 409. The 429
    # branch goes through the shared predicate, not a bare
    # retry_if_exception_type(RateLimitError), so a permanent spend stop (a
    # LiteLLM budget_exceeded or an OpenAI insufficient_quota) fails on the
    # first attempt instead of paying the full backoff window -- see
    # ``_is_retryable_rate_limit_error`` in lightrag.llm.openai.
    retry=retry_if_exception(_is_retryable_rate_limit_error)
    | retry_if_exception_type(
        (APIConnectionError, APITimeoutError, InternalServerError)
    )
    | retry_if_exception(_is_transient_status_error),
    reraise=True,
)
async def nvidia_openai_embed(
    texts: list[str],
    model: str = "nvidia/llama-3.2-nv-embedqa-1b-v1",
    # refer to https://build.nvidia.com/nim?filters=usecase%3Ausecase_text_to_embedding
    base_url: str = "https://integrate.api.nvidia.com/v1",
    api_key: str = None,
    input_type: str | None = None,  # "query" or "passage"; None defers to context
    trunc: str = "NONE",  # NONE or START or END
    encode: str = "float",  # float or base64
    context: str | None = None,
    timeout: float | None = None,
    token_tracker: Any | None = None,
) -> np.ndarray:
    """Generate embeddings with an NVIDIA NIM embedding model.

    NVIDIA's embedqa models are asymmetric: a search query and an indexed
    document embed into different regions of the vector space, distinguished
    by `input_type`. Without an explicit `input_type`, this maps LightRAG's
    own `context` ("query" / "document") onto NVIDIA's "query" / "passage"
    values, so a query embedded via a LightRAG query path actually uses
    NVIDIA's query mode instead of always defaulting to "passage".

    ``timeout`` (seconds) defaults to LightRAG's ``default_embedding_timeout``
    inside a LightRAG embedding call; 0 or a negative value, or None outside
    one, keeps the OpenAI SDK default.

    ``token_tracker`` matches the OpenAI binding's contract: ``prompt_tokens``
    and ``total_tokens`` are recorded from the response's ``usage``, mirroring
    ``openai_embed``. An embed call has no generation, so ``completion_tokens``
    stays at the tracker's default of 0.
    """
    if input_type is None:
        input_type = "query" if context == "query" else "passage"

    # @retry above owns retries. The SDK defaults to max_retries=2, which
    # would turn each of its attempts into up to three requests. Retry-After
    # is read by the @retry above instead, as in ``openai.py``.
    client_kwargs = {"max_retries": 0}
    if base_url is not None:
        client_kwargs["base_url"] = base_url
    if api_key:
        client_kwargs["api_key"] = api_key
    # Omitted rather than passed as None, which the SDK reads as "no timeout".
    timeout = embedding_timeout(timeout)
    if timeout is not None:
        client_kwargs["timeout"] = timeout

    openai_async_client = AsyncOpenAI(**client_kwargs)
    # Hold the client in an async-with so its httpx connection pool is
    # released on every exit path (success, error, and each @retry attempt),
    # instead of leaking one pool per call until GC. Mirrors ``openai_embed``.
    async with openai_async_client:
        response = await openai_async_client.embeddings.create(
            model=model,
            input=texts,
            encoding_format=encode,
            extra_body={"input_type": input_type, "truncate": trunc},
        )
        usage = getattr(response, "usage", None)
        if token_tracker and usage is not None:
            token_tracker.add_usage(
                {
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                    "total_tokens": getattr(usage, "total_tokens", 0),
                }
            )
        # For the embedding token counter check; a no-op unless one is running.
        report_embedding_usage(getattr(usage, "prompt_tokens", None))
        rows = response.data
        if rows is None:
            raise ValueError(
                f"NVIDIA API returned no embeddings for {len(texts)} texts"
            )
        # NIM labels every row with its input position; vector stores consume
        # rows positionally. An endpoint that omits indices entirely keeps its
        # response order, but a partially or inconsistently indexed batch or a
        # mismatched row count is rejected. Mirrors ``openai_embed``.
        indices = [getattr(row, "index", None) for row in rows]
        if any(index is not None for index in indices):
            if (
                len(indices) != len(texts)
                or any(type(index) is not int for index in indices)
                or set(indices) != set(range(len(texts)))
            ):
                raise ValueError(
                    f"NVIDIA API returned invalid embedding indices "
                    f"for {len(texts)} texts (first 10: {indices[:10]})"
                )
            rows = sorted(rows, key=lambda row: row.index)
        elif len(rows) != len(texts):
            raise ValueError(
                f"NVIDIA API returned {len(rows)} embeddings for {len(texts)} texts"
            )
        # The SDK leaves explicitly requested base64 responses encoded.
        # Both encodings return float32, matching ``openai_embed``.
        return np.array(
            [
                np.frombuffer(base64.b64decode(dp.embedding), dtype=np.float32)
                if isinstance(dp.embedding, str)
                else np.asarray(dp.embedding, dtype=np.float32)
                for dp in rows
            ]
        )
