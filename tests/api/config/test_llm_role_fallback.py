"""Offline tests for per-role LLM fallback configuration and composition."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, patch

import pytest

from lightrag import ROLES
from lightrag.api.config import parse_args

pytestmark = pytest.mark.offline


_FALLBACK_SUFFIXES = (
    "BINDING",
    "MODEL",
    "BINDING_HOST",
    "BINDING_API_KEY",
)


def _fallback_env_keys() -> list[str]:
    keys = [f"LLM_FALLBACK_{suffix}" for suffix in _FALLBACK_SUFFIXES]
    for spec in ROLES:
        keys.extend(
            f"{spec.env_prefix}_LLM_FALLBACK_{suffix}" for suffix in _FALLBACK_SUFFIXES
        )
    return keys


def _clear_fallback_env(monkeypatch) -> None:
    for key in _fallback_env_keys():
        monkeypatch.delenv(key, raising=False)


def _parse(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    return parse_args()


def test_base_fallback_applies_to_text_roles_only(monkeypatch):
    _clear_fallback_env(monkeypatch)
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("LLM_BINDING_HOST", "https://primary.example/v1")
    monkeypatch.setenv("LLM_BINDING_API_KEY", "primary-key")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "backup-model")

    args = _parse(monkeypatch)

    assert args.llm_fallback_binding == "openai"
    assert args.llm_fallback_model == "backup-model"
    # A missing fallback host uses the binding default, not LLM_BINDING_HOST.
    assert args.llm_fallback_binding_host == "https://api.openai.com/v1"
    assert args.llm_fallback_binding_api_key == "primary-key"
    for role in ("extract", "keyword", "query"):
        assert getattr(args, f"{role}_llm_fallback_binding") == "openai"
        assert getattr(args, f"{role}_llm_fallback_model") == "backup-model"
        assert (
            getattr(args, f"{role}_llm_fallback_binding_host")
            == "https://api.openai.com/v1"
        )
        assert getattr(args, f"{role}_llm_fallback_binding_api_key") == "primary-key"
    assert args.vlm_llm_fallback_binding is None
    assert args.vlm_llm_fallback_model is None


def test_role_fallback_replaces_base_fallback_for_that_role(monkeypatch):
    _clear_fallback_env(monkeypatch)
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("LLM_BINDING_API_KEY", "primary-key")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "base-backup")
    monkeypatch.setenv("EXTRACT_LLM_FALLBACK_BINDING", "ollama")
    monkeypatch.setenv("EXTRACT_LLM_FALLBACK_MODEL", "qwen-backup")
    monkeypatch.setenv("EXTRACT_LLM_FALLBACK_BINDING_API_KEY", "local-key")

    args = _parse(monkeypatch)

    assert args.extract_llm_fallback_binding == "ollama"
    assert args.extract_llm_fallback_model == "qwen-backup"
    assert args.extract_llm_fallback_binding_host == "http://localhost:11434"
    assert args.extract_llm_fallback_binding_api_key == "local-key"
    assert args.keyword_llm_fallback_model == "base-backup"
    assert args.query_llm_fallback_model == "base-backup"
    assert args.vlm_llm_fallback_model is None


def test_vlm_fallback_requires_its_own_variables(monkeypatch):
    _clear_fallback_env(monkeypatch)
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("LLM_BINDING_API_KEY", "primary-key")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "base-backup")
    monkeypatch.setenv("VLM_LLM_FALLBACK_MODEL", "vision-backup")

    args = _parse(monkeypatch)

    assert args.extract_llm_fallback_model == "base-backup"
    assert args.vlm_llm_fallback_model == "vision-backup"
    assert args.vlm_llm_fallback_binding == "openai"
    assert args.vlm_llm_fallback_binding_api_key == "primary-key"


def test_fallback_model_is_required_when_base_vars_are_set(monkeypatch):
    _clear_fallback_env(monkeypatch)
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("LLM_BINDING_API_KEY", "primary-key")
    monkeypatch.setenv("LLM_FALLBACK_BINDING", "ollama")

    with pytest.raises(SystemExit, match="LLM_FALLBACK_MODEL"):
        _parse(monkeypatch)


def test_cross_provider_fallback_requires_api_key(monkeypatch):
    _clear_fallback_env(monkeypatch)
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("LLM_BINDING_API_KEY", "primary-key")
    monkeypatch.setenv("LLM_FALLBACK_BINDING", "ollama")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "qwen-backup")

    with pytest.raises(SystemExit, match="LLM_FALLBACK_BINDING_API_KEY"):
        _parse(monkeypatch)


def test_bedrock_fallback_rejects_api_key(monkeypatch):
    _clear_fallback_env(monkeypatch)
    monkeypatch.setenv("LLM_BINDING", "openai")
    monkeypatch.setenv("LLM_BINDING_API_KEY", "primary-key")
    monkeypatch.setenv("LLM_FALLBACK_BINDING", "bedrock")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "backup-model")
    monkeypatch.setenv("LLM_FALLBACK_BINDING_API_KEY", "not-allowed")

    with pytest.raises(SystemExit, match="does not support"):
        _parse(monkeypatch)


@pytest.mark.asyncio
async def test_role_factory_uses_fallback_after_primary_failure(
    monkeypatch, prepare_startup
):
    _clear_fallback_env(monkeypatch)
    startup = prepare_startup(
        {
            "LLM_BINDING": "openai",
            "LLM_MODEL": "primary-model",
            "LLM_BINDING_HOST": "https://primary.example/v1",
            "LLM_BINDING_API_KEY": "primary-key",
            "LLM_FALLBACK_BINDING": "openai",
            "LLM_FALLBACK_MODEL": "backup-model",
            "LLM_FALLBACK_BINDING_HOST": "https://backup.example/v1",
            "LLM_FALLBACK_BINDING_API_KEY": "backup-key",
        }
    )
    calls = []

    async def fake_complete(model, prompt, **kwargs):
        calls.append((model, prompt, kwargs))
        if model == "primary-model":
            raise RuntimeError("primary outage")
        return f"{model}:{prompt}"

    with patch(
        "lightrag.llm.openai.openai_complete_if_cache",
        AsyncMock(side_effect=fake_complete),
    ):
        role_configs = startup.constructor_kwargs()["role_llm_configs"]

    extract_config = role_configs["extract"]

    result = await extract_config.func("hello")

    assert result == "backup-model:hello"
    assert [(model, prompt) for model, prompt, _ in calls] == [
        ("primary-model", "hello"),
        ("backup-model", "hello"),
    ]
    assert calls[1][2]["base_url"] == "https://backup.example/v1"
    assert calls[1][2]["api_key"] == "backup-key"
    fallback_meta = extract_config.metadata.get("fallback")
    assert fallback_meta is not None
    assert fallback_meta["binding"] == "openai"
    assert fallback_meta["model"] == "backup-model"
    assert fallback_meta["host"] == "https://backup.example/v1"
    assert fallback_meta["api_key"] == "backup-key"


@pytest.mark.asyncio
async def test_runtime_builder_update_keeps_fallback(monkeypatch, prepare_startup):
    _clear_fallback_env(monkeypatch)
    startup = prepare_startup(
        {
            "LLM_BINDING": "openai",
            "LLM_MODEL": "primary-model",
            "LLM_BINDING_HOST": "https://primary.example/v1",
            "LLM_BINDING_API_KEY": "primary-key",
            "LLM_FALLBACK_BINDING": "openai",
            "LLM_FALLBACK_MODEL": "backup-model",
            "LLM_FALLBACK_BINDING_HOST": "https://backup.example/v1",
            "LLM_FALLBACK_BINDING_API_KEY": "backup-key",
        }
    )
    calls = []

    async def fake_complete(model, prompt, **kwargs):
        calls.append((model, prompt))
        if model == "runtime-primary":
            raise RuntimeError("updated primary outage")
        return f"{model}:{prompt}"

    class FakeRag:
        last_kwargs = None
        last_instance = None

        def __init__(self, **kwargs):
            type(self).last_kwargs = kwargs
            type(self).last_instance = self
            self.ollama_server_infos = kwargs.get("ollama_server_infos")
            self.builder = None

        def register_role_llm_builder(self, builder):
            self.builder = builder

        def get_llm_role_config(self):
            return {}

    monkeypatch.setattr(startup.server, "LightRAG", FakeRag)

    with patch(
        "lightrag.llm.openai.openai_complete_if_cache",
        AsyncMock(side_effect=fake_complete),
    ):
        startup.server.create_app(startup.args)

        fake_rag = FakeRag.last_instance
        query_config = fake_rag.last_kwargs["role_llm_configs"]["query"]
        updated_meta = dict(query_config.metadata)
        updated_meta["model"] = "runtime-primary"
        rebuilt_func, _ = fake_rag.builder("query", updated_meta)

        result = await rebuilt_func("hello")

    assert result == "backup-model:hello"
    assert calls == [("runtime-primary", "hello"), ("backup-model", "hello")]
