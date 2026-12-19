"""Config wiring for the anthropic LLM binding and its role overrides."""

from __future__ import annotations

import sys

import pytest

from lightrag.api.config import get_default_host, parse_args
from lightrag.llm.binding_options import AnthropicLLMOptions

pytestmark = pytest.mark.offline

_AMBIENT_ENV = (
    "LLM_BINDING",
    "LLM_BINDING_HOST",
    "LLM_BINDING_API_KEY",
    "LLM_TIMEOUT",
    "VLM_PROCESS_ENABLE",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_LLM_TEMPERATURE",
    "ANTHROPIC_LLM_TOP_P",
    "ANTHROPIC_LLM_TOP_K",
    "ANTHROPIC_LLM_MAX_TOKENS",
    "ANTHROPIC_LLM_STOP_SEQUENCES",
    "ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT",
    "EXTRACT_LLM_BINDING",
    "EXTRACT_LLM_MODEL",
    "EXTRACT_LLM_BINDING_HOST",
    "EXTRACT_LLM_BINDING_API_KEY",
    "EXTRACT_LLM_TIMEOUT",
    "EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT",
)


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    for name in _AMBIENT_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_binding_is_an_accepted_llm_binding_choice(clean_env):
    clean_env.setenv("LLM_BINDING", "anthropic")

    args = parse_args()

    assert args.llm_binding == "anthropic"
    assert args.llm_binding_host == "DEFAULT_ANTHROPIC_ENDPOINT"


def test_default_host_and_its_override(clean_env):
    clean_env.delenv("LLM_BINDING_HOST", raising=False)
    assert get_default_host("anthropic") == "DEFAULT_ANTHROPIC_ENDPOINT"

    clean_env.setenv("LLM_BINDING_HOST", "https://gateway.example")
    assert get_default_host("anthropic") == "https://gateway.example"


def test_options_use_their_own_env_namespace(clean_env):
    clean_env.setenv("LLM_BINDING", "anthropic")
    clean_env.setenv("ANTHROPIC_LLM_TEMPERATURE", "0.3")
    clean_env.setenv("ANTHROPIC_LLM_MAX_TOKENS", "4096")
    clean_env.setenv("ANTHROPIC_LLM_STOP_SEQUENCES", '["END"]')
    # Chat Completions options must not reach the Messages API driver.
    clean_env.setenv("OPENAI_LLM_TEMPERATURE", "0.9")

    options = AnthropicLLMOptions.options_dict(parse_args())

    assert options == {
        "temperature": 0.3,
        "max_tokens": 4096,
        "stop_sequences": ["END"],
    }
    assert "top_p" not in options
    assert "top_k" not in options


def test_cli_options_are_registered_for_the_binding(clean_env):
    clean_env.setattr(
        sys,
        "argv",
        [
            "lightrag-server",
            "--llm-binding",
            "anthropic",
            "--anthropic-llm-top_p",
            "0.7",
            "--anthropic-llm-cache_system_prompt",
            "true",
        ],
    )

    args = parse_args()

    assert args.anthropic_llm_top_p == 0.7
    assert args.anthropic_llm_cache_system_prompt is True
    assert not hasattr(args, "anthropic_llm_top_k")


def test_extract_role_cache_override_is_read_without_registering_the_group(clean_env):
    clean_env.setenv("LLM_BINDING", "openai")
    clean_env.setenv("EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT", "true")

    args = parse_args()
    options = AnthropicLLMOptions.options_dict_for_role(args, "extract", True)

    assert options == {"cache_system_prompt": True}
    assert "top_p" not in options
    assert "max_tokens" not in options


def test_vlm_error_message_lists_anthropic(clean_env):
    clean_env.setenv("LLM_BINDING", "lollms")
    clean_env.setenv("VLM_PROCESS_ENABLE", "true")

    with pytest.raises(SystemExit) as exc_info:
        parse_args()

    assert "anthropic" in str(exc_info.value)


def test_cross_provider_role_accepts_anthropic_api_key(clean_env):
    clean_env.setenv("LLM_BINDING", "openai")
    clean_env.setenv("LLM_BINDING_API_KEY", "openai-secret")
    clean_env.setenv("EXTRACT_LLM_BINDING", "anthropic")
    clean_env.setenv("EXTRACT_LLM_MODEL", "claude-sonnet-4-6")
    clean_env.setenv("ANTHROPIC_API_KEY", "anthropic-secret")

    args = parse_args()

    assert args.extract_llm_binding == "anthropic"
    assert args.extract_llm_binding_host == "DEFAULT_ANTHROPIC_ENDPOINT"
    assert args.extract_llm_binding_api_key == "anthropic-secret"
    assert args.llm_binding_api_key == "openai-secret"


def test_cross_provider_role_key_wins_over_anthropic_api_key(clean_env):
    clean_env.setenv("LLM_BINDING", "openai")
    clean_env.setenv("LLM_BINDING_API_KEY", "openai-secret")
    clean_env.setenv("EXTRACT_LLM_BINDING", "anthropic")
    clean_env.setenv("EXTRACT_LLM_MODEL", "claude-sonnet-4-6")
    clean_env.setenv("EXTRACT_LLM_BINDING_API_KEY", "extract-secret")
    clean_env.setenv("ANTHROPIC_API_KEY", "anthropic-secret")

    args = parse_args()

    assert args.extract_llm_binding_api_key == "extract-secret"


def test_cross_provider_role_without_any_anthropic_key_is_rejected(clean_env):
    clean_env.setenv("LLM_BINDING", "openai")
    clean_env.setenv("LLM_BINDING_API_KEY", "openai-secret")
    clean_env.setenv("EXTRACT_LLM_BINDING", "anthropic")
    clean_env.setenv("EXTRACT_LLM_MODEL", "claude-sonnet-4-6")

    with pytest.raises(SystemExit) as exc_info:
        parse_args()

    assert "EXTRACT_LLM_BINDING_API_KEY" in str(exc_info.value)
