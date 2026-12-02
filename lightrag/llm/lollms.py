import codecs
import json
import sys
import warnings

if sys.version_info < (3, 9):
    from typing import AsyncIterator
else:
    from collections.abc import AsyncIterator
import pipmaster as pm  # Pipmaster for dynamic library install

if not pm.is_installed("aiohttp"):
    pm.install("aiohttp")

import aiohttp
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)

from typing import Any, List, Union
import numpy as np

from lightrag.llm._aiohttp_retry import is_transient_aiohttp_error
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    embedding_timeout,
    provider_timeout,
    wrap_embedding_func_with_attrs,
)


def _raise_if_lollms_error_body(text: str) -> None:
    """Raise if a 200 ``/lollms_generate`` body is the server's own error envelope.

    The lollms server answers a generation failure that happens inside its
    own request handler (model not loaded, a callback exception, a crash
    mid-generation) with HTTP 200 and the plain dict
    ``{"status": False, "error": "..."}`` -- FastAPI serializes a returned
    dict as a 2xx JSON body rather than raising an HTTP error status, so
    ``raise_for_status`` never fires for it. Left unchecked, that error
    message would be cached and handed back to the caller as if it were
    the model's own completion.
    """
    try:
        parsed = json.loads(text)
    except ValueError:
        return
    if isinstance(parsed, dict) and parsed.get("status") is False:
        raise RuntimeError(f"lollms generation failed: {parsed.get('error', text)}")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception(is_transient_aiohttp_error),
    # Surface the last attempt's own exception rather than tenacity.RetryError,
    # so the document's error_msg carries the transport error's message.
    reraise=True,
)
async def lollms_model_if_cache(
    model,
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    base_url="http://localhost:9600",
    image_inputs: list[Any] | None = None,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    """Client implementation for lollms generation.

    Structured output note:
    - This adapter does not support OpenAI-style ``response_format`` JSON mode.
    - If callers pass ``response_format``, it is stripped before the request.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      accepted only as compatibility shims; they emit warnings and are ignored.

    Vision note:
    - lollms does not support image inputs. Passing a non-empty
      ``image_inputs`` raises :class:`NotImplementedError`.

    Caching note:
    - The ``/lollms_generate`` endpoint exposes no stop reason: its
      response carries no field indicating whether generation completed
      naturally or was cut off by ``n_predict``. A response capped by
      ``n_predict`` (set explicitly, or derived from the generic
      ``max_tokens`` alias) may therefore be cached as if complete, and
      replayed unchanged from the cache even after the caller raises the
      token budget.

    Retry note:
    - A non-streaming request is retried up to three times on the failures
      ``is_transient_aiohttp_error`` classifies as transient (connection
      failures, timeouts, truncated bodies, transient HTTP statuses); any
      other error fails on the first attempt.
    - A streaming request is not retried: its connection is opened only when
      the caller starts iterating, after this function has returned.

    Server-side error note:
    - A non-streaming request whose body is the server's own
      ``{"status": False, "error": ...}`` envelope (an internal generation
      failure answered with HTTP 200) raises :class:`RuntimeError` instead
      of returning that text as the completion. This check does not cover
      the streaming path, whose body is read incrementally by the caller
      after this function returns.
    """
    if image_inputs:
        raise NotImplementedError(
            "lollms binding does not support image_inputs; configure a "
            "vision-capable VLM provider (openai/azure_openai/gemini/bedrock/"
            "ollama/anthropic) for VLM_LLM_BINDING."
        )

    if enable_cot:
        from lightrag.utils import logger

        logger.debug("enable_cot=True is not supported for lollms and will be ignored.")

    # lollms has no JSON mode; drop response_format and warn when legacy
    # boolean shim flags are set.
    if kwargs.pop("keyword_extraction", False):
        warnings.warn(
            "lollms_model_if_cache(keyword_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if kwargs.pop("entity_extraction", False):
        warnings.warn(
            "lollms_model_if_cache(entity_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    kwargs.pop("response_format", None)

    stream = True if kwargs.get("stream") else False
    api_key = kwargs.pop("api_key", None)
    headers = (
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        if api_key
        else {"Content-Type": "application/json"}
    )

    # Extract lollms specific parameters
    n_predict = kwargs.get("n_predict")
    if n_predict is None:
        n_predict = kwargs.get("max_tokens")
    request_data = {
        "prompt": prompt,
        "model_name": model,
        "personality": kwargs.get("personality", -1),
        "n_predict": n_predict,
        "stream": stream,
        "temperature": kwargs.get("temperature", 1.0),
        "top_k": kwargs.get("top_k", 50),
        "top_p": kwargs.get("top_p", 0.95),
        "repeat_penalty": kwargs.get("repeat_penalty", 0.8),
        "repeat_last_n": kwargs.get("repeat_last_n", 40),
        "seed": kwargs.get("seed", None),
        "n_threads": kwargs.get("n_threads", 8),
    }

    # Prepare the full prompt including history
    full_prompt = ""
    if system_prompt:
        full_prompt += f"{system_prompt}\n"
    for msg in history_messages:
        full_prompt += f"{msg['role']}: {msg['content']}\n"
    full_prompt += prompt

    request_data["prompt"] = full_prompt
    # <= 0 or unset keeps aiohttp's session default; ClientTimeout(total=None)
    # would mean "no timeout at all".
    timeout = provider_timeout(kwargs.get("timeout"))
    # Raise ClientResponseError on a non-2xx status before the body is read,
    # so an error page never becomes model output; the retry predicate above
    # then classifies its status.
    session_kwargs: dict = {"headers": headers, "raise_for_status": True}
    if timeout is not None:
        session_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)

    if stream:

        async def inner():
            async with aiohttp.ClientSession(**session_kwargs) as session:
                async with session.post(
                    f"{base_url}/lollms_generate", json=request_data
                ) as response:
                    decoder = codecs.getincrementaldecoder("utf-8")()
                    async for chunk in response.content.iter_any():
                        text = decoder.decode(chunk)
                        if text:
                            yield text
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        yield tail

        return inner()

    async with aiohttp.ClientSession(**session_kwargs) as session:
        async with session.post(
            f"{base_url}/lollms_generate", json=request_data
        ) as response:
            text = await response.text()
            _raise_if_lollms_error_body(text)
            return text


async def lollms_model_complete(
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    keyword_extraction=False,
    entity_extraction=False,
    **kwargs,
) -> Union[str, AsyncIterator[str]]:
    """Complete function for lollms model generation."""

    apply_llm_timeout(kwargs)
    # Forward legacy extraction flags as kwargs so lollms_model_if_cache can
    # emit a single DeprecationWarning with the correct stack frame.
    if keyword_extraction:
        kwargs.setdefault("keyword_extraction", True)
    if entity_extraction:
        kwargs.setdefault("entity_extraction", True)
    model_name = kwargs["hashing_kv"].global_config["llm_model_name"]

    return await lollms_model_if_cache(
        model_name,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        **kwargs,
    )


@wrap_embedding_func_with_attrs(
    embedding_dim=1024, max_token_size=8192, model_name="lollms_embedding_model"
)
async def lollms_embed(
    texts: List[str], embed_model=None, base_url="http://localhost:9600", **kwargs
) -> np.ndarray:
    """
    Generate embeddings for a list of texts using lollms server.

    Args:
        texts: List of strings to embed
        embed_model: Model name (not used directly as lollms uses configured vectorizer)
        base_url: URL of the lollms server
        **kwargs: Additional arguments passed to the request. A ``timeout``
            (seconds) here is the session's total timeout; without one,
            LightRAG's ``default_embedding_timeout`` applies inside a LightRAG
            embedding call. 0 or a negative value, or no timeout outside one,
            keeps aiohttp's session default (300 s).

    Returns:
        np.ndarray: Array of embeddings
    """
    api_key = kwargs.pop("api_key", None)
    if api_key and not api_key.lower().startswith("bearer "):
        api_key = f"Bearer {api_key}"
    headers = (
        {"Content-Type": "application/json", "Authorization": api_key}
        if api_key
        else {"Content-Type": "application/json"}
    )
    # Fail on a non-2xx status before parsing the body as an embedding.
    session_kwargs: dict[str, Any] = {"headers": headers, "raise_for_status": True}
    timeout = embedding_timeout(kwargs.pop("timeout", None))
    if timeout is not None:
        session_kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(**session_kwargs) as session:
        embeddings = []
        for text in texts:
            request_data = {"text": text}

            async with session.post(
                f"{base_url}/lollms_embed",
                json=request_data,
            ) as response:
                result = await response.json()
                embeddings.append(result["vector"])

        return np.array(embeddings)
