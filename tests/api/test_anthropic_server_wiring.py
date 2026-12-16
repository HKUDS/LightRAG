"""Startup wiring for the base and cross-provider anthropic LLM bindings.

The server's LLM wrappers must reach ``anthropic_complete_if_cache`` (not the
OpenAI Chat Completions fallback), forward provider options such as
``cache_system_prompt``, and never hand a base provider's API key to a
cross-provider Anthropic role.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest

from lightrag.llm import anthropic as anthropic_binding

pytestmark = pytest.mark.offline

_AMBIENT_ENV = (
    "LLM_BINDING_HOST",
    "LLM_BINDING_API_KEY",
    "LLM_TIMEOUT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_LLM_TEMPERATURE",
    "ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT",
    "EXTRACT_LLM_BINDING",
    "EXTRACT_LLM_MODEL",
    "EXTRACT_LLM_BINDING_HOST",
    "EXTRACT_LLM_BINDING_API_KEY",
    "EXTRACT_LLM_TIMEOUT",
    "EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT",
)


@pytest.fixture
def recorder(monkeypatch):
    for name in _AMBIENT_ENV:
        monkeypatch.delenv(name, raising=False)
    mocked = AsyncMock(return_value="anthropic-ok")
    monkeypatch.setattr(
        anthropic_binding, "anthropic_complete_if_cache", mocked, raising=False
    )
    return mocked


def _kwargs(recorder):
    return recorder.await_args.kwargs


def test_base_binding_routes_to_anthropic_driver(prepare_startup, recorder):
    startup = prepare_startup(
        {
            "LLM_BINDING": "anthropic",
            "LLM_BINDING_HOST": "DEFAULT_ANTHROPIC_ENDPOINT",
            "LLM_BINDING_API_KEY": "base-key",
            "LLM_TIMEOUT": "123",
        }
    )

    func = startup.constructor_kwargs()["llm_model_func"]
    assert asyncio.run(func("hello")) == "anthropic-ok"

    assert recorder.await_args.args[:2] == (startup.args.llm_model, "hello")
    kwargs = _kwargs(recorder)
    assert kwargs["base_url"] is None
    assert kwargs["api_key"] == "base-key"
    assert kwargs["timeout"] == 123
    assert "cache_system_prompt" not in kwargs
    assert "top_p" not in kwargs
    assert "top_k" not in kwargs
    assert "max_tokens" not in kwargs
    assert "stop_sequences" not in kwargs


def test_base_binding_forwards_host_override_options_and_timeout(
    prepare_startup, recorder
):
    startup = prepare_startup(
        {
            "LLM_BINDING": "anthropic",
            "LLM_BINDING_HOST": "https://anthropic-gateway.example",
            "LLM_BINDING_API_KEY": "base-key",
            "LLM_TIMEOUT": "180",
            "ANTHROPIC_LLM_TEMPERATURE": "0.35",
            "ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT": "true",
        }
    )

    func = startup.constructor_kwargs()["llm_model_func"]
    asyncio.run(func("hello", timeout=5))

    kwargs = _kwargs(recorder)
    assert kwargs["base_url"] == "https://anthropic-gateway.example"
    assert kwargs["temperature"] == 0.35
    assert kwargs["cache_system_prompt"] is True
    assert kwargs["timeout"] == 180


def test_base_binding_falls_back_to_anthropic_api_key(prepare_startup, recorder):
    startup = prepare_startup(
        {
            "LLM_BINDING": "anthropic",
            "LLM_BINDING_API_KEY": None,
            "ANTHROPIC_API_KEY": "sdk-key",
        }
    )

    asyncio.run(startup.constructor_kwargs()["llm_model_func"]("hello"))

    assert _kwargs(recorder)["api_key"] == "sdk-key"


def test_cross_provider_extract_role_forwards_options_and_role_key(
    prepare_startup, recorder
):
    startup = prepare_startup(
        {
            "LLM_BINDING": "openai",
            "LLM_BINDING_API_KEY": "openai-secret",
            "EXTRACT_LLM_BINDING": "anthropic",
            "EXTRACT_LLM_MODEL": "claude-sonnet-4-6",
            "EXTRACT_LLM_BINDING_HOST": "https://extract-gateway.example",
            "EXTRACT_LLM_BINDING_API_KEY": "extract-secret",
            "EXTRACT_LLM_TIMEOUT": "99",
            "EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT": "true",
        }
    )

    constructor = startup.constructor_kwargs()
    extract = constructor["role_llm_configs"]["extract"]
    assert asyncio.run(extract.func("hello")) == "anthropic-ok"

    assert recorder.await_args.args[:2] == ("claude-sonnet-4-6", "hello")
    kwargs = _kwargs(recorder)
    assert kwargs["base_url"] == "https://extract-gateway.example"
    assert kwargs["api_key"] == "extract-secret"
    assert kwargs["cache_system_prompt"] is True
    assert kwargs["timeout"] == 99
    assert extract.metadata["binding"] == "anthropic"
    assert extract.metadata["provider_options"] == {"cache_system_prompt": True}
    assert extract.metadata["api_key"] == "extract-secret"
    # The base OpenAI key stays with the base binding.
    assert "openai-secret" not in repr(kwargs)


def test_cross_provider_role_uses_anthropic_api_key_not_base_key(
    prepare_startup, recorder
):
    startup = prepare_startup(
        {
            "LLM_BINDING": "openai",
            "LLM_BINDING_API_KEY": "openai-secret",
            "EXTRACT_LLM_BINDING": "anthropic",
            "EXTRACT_LLM_MODEL": "claude-sonnet-4-6",
            "ANTHROPIC_API_KEY": "sdk-key",
        }
    )

    constructor = startup.constructor_kwargs()
    asyncio.run(constructor["role_llm_configs"]["extract"].func("hello"))

    kwargs = _kwargs(recorder)
    assert kwargs["base_url"] is None
    assert kwargs["api_key"] == "sdk-key"


def test_non_anthropic_role_options_do_not_reach_the_anthropic_driver(
    prepare_startup, recorder
):
    startup = prepare_startup(
        {
            "LLM_BINDING": "openai",
            "LLM_BINDING_API_KEY": "openai-secret",
            "EXTRACT_LLM_BINDING": "anthropic",
            "EXTRACT_LLM_MODEL": "claude-sonnet-4-6",
            "EXTRACT_LLM_BINDING_API_KEY": "extract-secret",
            "EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT": "true",
        }
    )

    constructor = startup.constructor_kwargs()
    query_metadata = constructor["role_llm_configs"]["query"].metadata

    assert query_metadata["binding"] == "openai"
    assert query_metadata["provider_options"] == {}
