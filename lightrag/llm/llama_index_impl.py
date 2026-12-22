import warnings

import pipmaster as pm

# Install required dependencies BEFORE the first llama_index import. A guard
# placed after it never runs: the import raises ModuleNotFoundError first, so
# the module is unimportable on exactly the machines the guard exists for.
# Every sibling provider (ollama, anthropic, bedrock) orders it this way, and
# tests/llm/test_provider_install_guards.py holds all of them to it.
if not pm.is_installed("llama-index"):
    pm.install("llama-index")

from llama_index.core.llms import (
    ChatMessage,
    MessageRole,
    ChatResponse,
)
from typing import Any, List, Optional
from lightrag.exceptions import EmptyTruncatedResponseError

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.settings import Settings as LlamaIndexSettings
from lightrag.utils import (
    TruncatedResponse,
    empty_length_truncated_hint,
    logger,
    wrap_embedding_func_with_attrs,
)
import numpy as np


def configure_llama_index(settings: Any = None, **kwargs):
    """
    Configure LlamaIndex settings.

    Args:
        settings: Settings object to configure in place. If None, uses the
            LlamaIndex Settings singleton. Provided objects are not installed
            as global settings.
        **kwargs: Additional settings to override/configure
    """
    if settings is None:
        settings = LlamaIndexSettings

    # Update settings with any provided kwargs. Look the name up on the class,
    # not the instance: hasattr() on the instance runs lazy property getters
    # (Settings.llm, Settings.embed_model) that load a default OpenAI model and
    # raise without OPENAI_API_KEY, before the caller's value is assigned.
    for key, value in kwargs.items():
        if hasattr(type(settings), key) or key in getattr(settings, "__dict__", {}):
            setattr(settings, key, value)
        else:
            logger.warning(f"Unknown LlamaIndex setting: {key}")

    return settings


def format_chat_messages(messages):
    """Format chat messages into LlamaIndex format."""
    formatted_messages = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            formatted_messages.append(
                ChatMessage(role=MessageRole.SYSTEM, content=content)
            )
        elif role == "assistant":
            formatted_messages.append(
                ChatMessage(role=MessageRole.ASSISTANT, content=content)
            )
        elif role == "user":
            formatted_messages.append(
                ChatMessage(role=MessageRole.USER, content=content)
            )
        else:
            logger.warning(f"Unknown role {role}, treating as user message")
            formatted_messages.append(
                ChatMessage(role=MessageRole.USER, content=content)
            )

    return formatted_messages


async def llama_index_complete_if_cache(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    history_messages: List[dict] = [],
    enable_cot: bool = False,
    chat_kwargs={},
) -> str:
    """Complete the prompt using LlamaIndex.

    Retries belong to the llama_index model: this function adds none and
    lets the provider's exception propagate unchanged. Tune them on the model
    (for example ``OpenAI(max_retries=...)``); an extra retry layer here would
    multiply the provider's own attempts.

    A truncated completion is returned as ``TruncatedResponse`` so the LLM
    cache does not store it. An empty or blank one raises
    ``EmptyTruncatedResponseError``. Detection uses ``response.raw`` and covers
    OpenAI's first choice with ``finish_reason="length"`` and Anthropic's
    response dictionary with ``stop_reason`` set to ``max_tokens`` or
    ``model_context_window_exceeded``. Other responses are returned unmarked.
    """
    if enable_cot:
        logger.debug(
            "enable_cot=True is not supported for LlamaIndex implementation and will be ignored."
        )
    try:
        # Format messages for chat
        formatted_messages = []

        # Add system message if provided
        if system_prompt:
            formatted_messages.append(
                ChatMessage(role=MessageRole.SYSTEM, content=system_prompt)
            )

        # Add history messages
        formatted_messages.extend(format_chat_messages(history_messages))

        # Add current prompt
        formatted_messages.append(ChatMessage(role=MessageRole.USER, content=prompt))

        response: ChatResponse = await model.achat(
            messages=formatted_messages, **chat_kwargs
        )

        content = response.message.content
        # LlamaIndex keeps the OpenAI completion object but converts the
        # Anthropic message to a dictionary.
        raw = getattr(response, "raw", None)
        choices = getattr(raw, "choices", None)
        stop_reason = raw.get("stop_reason") if isinstance(raw, dict) else None
        if (
            isinstance(choices, list)
            and choices
            and getattr(choices[0], "finish_reason", None) == "length"
        ) or stop_reason in ("max_tokens", "model_context_window_exceeded"):
            if not content or not content.strip():
                if stop_reason == "model_context_window_exceeded":
                    raise EmptyTruncatedResponseError(
                        "The context window is full. Please shorten the input "
                        "or use a model with a larger context window."
                    )
                raise EmptyTruncatedResponseError(
                    empty_length_truncated_hint("consider raising max_tokens")
                )
            return TruncatedResponse(content)
        return content

    except Exception as e:
        logger.error(f"Error in llama_index_complete_if_cache: {str(e)}")
        raise


async def llama_index_complete(
    prompt,
    system_prompt=None,
    history_messages=None,
    enable_cot: bool = False,
    keyword_extraction=False,
    entity_extraction=False,
    settings: Any = None,
    **kwargs,
) -> str:
    """
    Main completion function for LlamaIndex.

    Args:
        prompt: Input prompt
        system_prompt: Optional system prompt
        history_messages: Optional chat history
        keyword_extraction: Deprecated compatibility shim. Emits a warning and
            is ignored.
        entity_extraction: Deprecated compatibility shim. Emits a warning and
            is ignored.
        settings: Accepted for backward compatibility and ignored. The
            completion always runs on ``llm_instance``; a LlamaIndex
            ``Settings`` object is neither installed globally nor consulted,
            so configure the model on the ``llm_instance`` you pass.
        **kwargs: Additional arguments. ``llm_instance`` (required) is the
            LlamaIndex LLM the completion runs on. ``response_format`` is not
            supported by this adapter and is stripped before calling
            LlamaIndex.
            ``max_tokens`` is folded into ``chat_kwargs`` (without overriding
            an explicit ``chat_kwargs["max_tokens"]``) since llama_index has
            no top-level parameter for it.

    Structured output note:
    - This adapter does not support OpenAI-style ``response_format`` JSON mode.
    - If callers pass ``response_format``, it is stripped before generation.
    """
    if history_messages is None:
        history_messages = []

    # LlamaIndex adapters have no JSON mode; drop response_format and warn
    # when legacy boolean shim flags are set.
    if kwargs.pop("keyword_extraction", False) or keyword_extraction:
        warnings.warn(
            "llama_index_complete(keyword_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if kwargs.pop("entity_extraction", False) or entity_extraction:
        warnings.warn(
            "llama_index_complete(entity_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    kwargs.pop("response_format", None)
    # hashing_kv is injected unconditionally by the role LLM wrapper.
    # Neither it nor streaming is a llama_index_complete_if_cache
    # parameter, or supported by this adapter -- both are dropped, matching
    # the explicit-pop pattern in openai.py / ollama.py / anthropic.py.
    kwargs.pop("hashing_kv", None)
    kwargs.pop("stream", None)
    # max_tokens is injected by use_llm_func_with_cache when configured.
    # llama_index_complete_if_cache has no top-level max_tokens parameter
    # of its own, but forwards chat_kwargs straight into the underlying
    # LLM's achat(), so fold it in there instead of discarding it silently.
    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens is not None:
        chat_kwargs = dict(kwargs.get("chat_kwargs") or {})
        chat_kwargs.setdefault("max_tokens", max_tokens)
        kwargs["chat_kwargs"] = chat_kwargs
    result = await llama_index_complete_if_cache(
        kwargs.pop("llm_instance", None),
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        enable_cot=enable_cot,
        **kwargs,
    )
    return result


@wrap_embedding_func_with_attrs(embedding_dim=1536, max_token_size=8192)
async def llama_index_embed(
    texts: list[str],
    embed_model: BaseEmbedding = None,
    settings: Any = None,
    **kwargs,
) -> np.ndarray:
    """
    Generate embeddings using LlamaIndex

    The model's ``embed_batch_size`` and ``embeddings_cache`` apply: each call
    is split into sub-batches of at most ``embed_batch_size`` texts, sent as
    concurrent requests. Set ``embed_batch_size >= embedding_batch_num`` to
    keep one request per call. See "Embedding batch sizes" in
    docs/ProgramingWithCore.md.

    Retries belong to the llama_index model: this function adds none and
    lets the provider's exception propagate unchanged. Tune them on the model
    (for example ``OpenAIEmbedding(max_retries=...)``); an extra retry layer
    here would multiply the provider's own attempts.

    Args:
        texts: List of texts to embed
        embed_model: LlamaIndex embedding model
        settings: Optional LlamaIndex settings
        **kwargs: Additional arguments
    """
    if settings:
        configure_llama_index(settings)

    if embed_model is None:
        raise ValueError("embed_model must be provided")

    # Preserve the model's batching, cache, and callbacks on the async path.
    embeddings = await embed_model.aget_text_embedding_batch(texts)
    return np.array(embeddings)
