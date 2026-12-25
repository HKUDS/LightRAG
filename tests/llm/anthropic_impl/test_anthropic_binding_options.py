"""Anthropic provider options and the Messages API request they produce.

Unset optional fields must stay out of the request: newer Claude models reject
``temperature`` together with ``top_p``, ``max_tokens`` is required by the SDK,
and an empty ``stop_sequences`` array is rejected by the Messages API.
"""

from argparse import ArgumentParser, Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from lightrag.constants import DEFAULT_TEMPERATURE
from lightrag.llm import anthropic as anthropic_binding
from lightrag.llm.binding_options import AnthropicLLMOptions, BindingOptions

pytestmark = pytest.mark.offline

_OPTION_ENV = (
    "ANTHROPIC_LLM_TEMPERATURE",
    "ANTHROPIC_LLM_MAX_TOKENS",
    "ANTHROPIC_LLM_TOP_P",
    "ANTHROPIC_LLM_TOP_K",
    "ANTHROPIC_LLM_STOP_SEQUENCES",
    "ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT",
)


@pytest.fixture
def clean_option_env(monkeypatch):
    for name in _OPTION_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return monkeypatch


def _client():
    message = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        stop_reason="end_turn",
        usage=None,
    )
    return SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=message)),
        close=AsyncMock(),
    )


def test_option_defaults_keep_optional_fields_unset():
    options = AnthropicLLMOptions()

    assert options.temperature == DEFAULT_TEMPERATURE
    assert options.max_tokens is None
    assert options.top_p is None
    assert options.top_k is None
    assert options.stop_sequences == []
    assert options.cache_system_prompt is False
    assert AnthropicLLMOptions._binding_name == "anthropic_llm"


def test_unset_env_options_are_not_registered(clean_option_env):
    parser = ArgumentParser()
    AnthropicLLMOptions.add_args(parser)

    assert AnthropicLLMOptions.options_dict(parser.parse_args([])) == {}


def test_env_options_are_parsed_without_conflicting_defaults(clean_option_env):
    clean_option_env.setenv("ANTHROPIC_LLM_TEMPERATURE", "0.4")
    clean_option_env.setenv("ANTHROPIC_LLM_MAX_TOKENS", "4096")
    clean_option_env.setenv("ANTHROPIC_LLM_STOP_SEQUENCES", '["END"]')
    parser = ArgumentParser()
    AnthropicLLMOptions.add_args(parser)

    args = parser.parse_args([])

    assert AnthropicLLMOptions.options_dict(args) == {
        "temperature": 0.4,
        "max_tokens": 4096,
        "stop_sequences": ["END"],
    }
    assert not hasattr(args, "anthropic_llm_top_p")
    assert not hasattr(args, "anthropic_llm_top_k")


def test_cli_options_and_extract_role_cache_override(clean_option_env):
    clean_option_env.setenv("EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT", "true")
    parser = ArgumentParser()
    AnthropicLLMOptions.add_args(parser)
    args = parser.parse_args(["--anthropic-llm-temperature", "0.6"])

    extract = AnthropicLLMOptions.options_dict_for_role(args, "extract")
    query = AnthropicLLMOptions.options_dict_for_role(args, "query")
    cross_provider = AnthropicLLMOptions.options_dict_for_role(
        Namespace(), "extract", is_cross_provider=True
    )

    assert extract == {"temperature": 0.6, "cache_system_prompt": True}
    assert query == {"temperature": 0.6}
    assert cross_provider == {"cache_system_prompt": True}
    for name in ("top_p", "top_k", "max_tokens", "stop_sequences"):
        assert name not in extract
        assert name not in cross_provider


def test_invalid_role_override_keeps_base_option(
    clean_option_env, lightrag_log_records
):
    clean_option_env.setenv("EXTRACT_ANTHROPIC_LLM_TOP_P", "0.9x")
    args = Namespace(anthropic_llm_temperature=0.2)

    options = AnthropicLLMOptions.options_dict_for_role(args, "extract")

    assert options == {"temperature": 0.2}
    assert any(
        "EXTRACT_ANTHROPIC_LLM_TOP_P" in record.getMessage()
        for record in lightrag_log_records
    )


def test_dot_env_sample_lists_anthropic_options():
    sample = BindingOptions.generate_dot_env_sample()

    assert "ANTHROPIC_LLM_TEMPERATURE" in sample
    assert "ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT" in sample
    assert "EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT" in sample


async def test_none_options_and_empty_stop_sequences_are_omitted(clean_option_env):
    client = _client()
    with patch.object(
        anthropic_binding, "AsyncAnthropic", return_value=client
    ) as client_cls:
        result = await anthropic_binding.anthropic_complete_if_cache(
            model="claude-test",
            prompt="hello",
            api_key="test-key",
            temperature=0.3,
            max_tokens=None,
            top_p=None,
            top_k=None,
            stop_sequences=[],
        )

    assert result == "ok"
    assert "base_url" not in client_cls.call_args.kwargs
    params = client.messages.create.await_args.kwargs
    assert params["temperature"] == 0.3
    assert params["max_tokens"] == 8192
    for name in ("top_p", "top_k", "stop_sequences"):
        assert name not in params


async def test_explicit_options_reach_messages_create(clean_option_env):
    client = _client()
    with patch.object(anthropic_binding, "AsyncAnthropic", return_value=client):
        await anthropic_binding.anthropic_complete_if_cache(
            model="claude-test",
            prompt="hello",
            api_key="test-key",
            max_tokens=2048,
            top_p=0.8,
            top_k=20,
            stop_sequences=["END"],
            cache_system_prompt=True,
            system_prompt="rules",
        )

    params = client.messages.create.await_args.kwargs
    assert params["max_tokens"] == 2048
    assert params["top_p"] == 0.8
    assert params["top_k"] == 20
    assert params["stop_sequences"] == ["END"]
    assert params["system"] == [
        {"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}
    ]
    assert "cache_system_prompt" not in params


@pytest.mark.parametrize(
    "base_url",
    [
        None,
        "",
        "  ",
        "DEFAULT_ANTHROPIC_ENDPOINT",
        "https://api.anthropic.com",
        "https://api.anthropic.com/",
    ],
    ids=["none", "empty", "blank", "sentinel", "service-root", "service-root-slash"],
)
async def test_sdk_default_endpoints_do_not_override_base_url(
    clean_option_env, base_url
):
    client = _client()
    with patch.object(
        anthropic_binding, "AsyncAnthropic", return_value=client
    ) as client_cls:
        await anthropic_binding.anthropic_complete_if_cache(
            model="claude-test", prompt="hello", api_key="test-key", base_url=base_url
        )

    assert "base_url" not in client_cls.call_args.kwargs


async def test_gateway_base_url_is_forwarded(clean_option_env):
    client = _client()
    with patch.object(
        anthropic_binding, "AsyncAnthropic", return_value=client
    ) as client_cls:
        await anthropic_binding.anthropic_complete_if_cache(
            model="claude-test",
            prompt="hello",
            api_key="test-key",
            base_url="  https://anthropic-gateway.example  ",
        )

    assert (
        client_cls.call_args.kwargs["base_url"] == "https://anthropic-gateway.example"
    )
