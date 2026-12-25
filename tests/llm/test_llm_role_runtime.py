"""Offline tests for role-specific LLM runtime configuration."""

import asyncio
import json
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from lightrag import LightRAG, ROLES, RoleLLMConfig
from lightrag.base import StoragesStatus
from lightrag.llm.binding_options import OpenAILLMOptions
from lightrag.llm_roles import apply_llm_timeout
from lightrag.utils import (
    EmbeddingFunc,
    TokenTracker,
    Tokenizer,
    resolve_token_tracker,
)


pytestmark = pytest.mark.offline


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _mock_embedding(texts: list[str]) -> np.ndarray:
    return np.random.rand(len(texts), 16)


async def _base_llm(*args, **kwargs) -> str:
    return "base"


_ROLE_FIELD_SUFFIXES = (
    ("_llm_model_func", "func"),
    ("_llm_model_kwargs", "kwargs"),
    ("_llm_model_max_async", "max_async"),
    ("_llm_timeout", "timeout"),
)


def _make_rag(tmp_path, **kwargs) -> LightRAG:
    """Create a LightRAG for role tests.

    Accepts both the canonical ``role_llm_configs={...}`` style and shorthand
    ``{role}_llm_model_func`` / ``{role}_llm_model_kwargs`` etc. keyword
    arguments. Shorthand kwargs are folded into ``role_llm_configs`` so the
    body of each test reads clearly.
    """
    role_configs: dict[str, RoleLLMConfig] = {}
    explicit = kwargs.pop("role_llm_configs", None)
    if explicit is not None:
        for name, cfg in explicit.items():
            role_configs[name] = (
                cfg if isinstance(cfg, RoleLLMConfig) else RoleLLMConfig(**dict(cfg))
            )

    for spec in ROLES:
        bucket = {}
        for suffix, target in _ROLE_FIELD_SUFFIXES:
            key = f"{spec.name}{suffix}"
            if key in kwargs:
                bucket[target] = kwargs.pop(key)
        if bucket:
            existing = role_configs.get(spec.name)
            if existing is not None:
                for target, value in bucket.items():
                    if getattr(existing, target) is None:
                        setattr(existing, target, value)
            else:
                role_configs[spec.name] = RoleLLMConfig(**bucket)

    if role_configs:
        kwargs["role_llm_configs"] = role_configs
    kwargs.setdefault("llm_model_func", _base_llm)

    return LightRAG(
        working_dir=str(tmp_path / "role-runtime"),
        workspace="role-runtime",
        embedding_func=EmbeddingFunc(
            embedding_dim=16,
            max_token_size=4096,
            func=_mock_embedding,
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        **kwargs,
    )


def _captured_messages(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _role_config_headers(caplog) -> list[str]:
    return [
        message
        for message in _captured_messages(caplog)
        if "Role LLM Configuration" in message
    ]


def _clear_role_provider_env(monkeypatch, role: str, options_cls) -> None:
    for arg_item in options_cls.args_env_name_type_value():
        monkeypatch.delenv(f"{role.upper()}_{arg_item['env_name']}", raising=False)


ROLE_MAX_ASYNC_ENV_KEYS = (
    "EXTRACT_MAX_ASYNC_LLM",
    "KEYWORD_MAX_ASYNC_LLM",
    "QUERY_MAX_ASYNC_LLM",
    "VLM_MAX_ASYNC_LLM",
)


def test_role_max_async_env_override_keeps_other_roles_inherited(tmp_path, monkeypatch):
    # Use the literal "None" string rather than delenv: storage modules
    # (e.g. lightrag.kg.networkx_impl) are imported lazily during
    # LightRAG() and re-run load_dotenv(override=False), which would
    # restore deleted vars from .env. Setting "None" keeps the variable
    # present so load_dotenv leaves it alone, and _optional_env_int
    # interprets the string as Python None via special_none=True.
    for env_key in ROLE_MAX_ASYNC_ENV_KEYS:
        monkeypatch.setenv(env_key, "None")
    monkeypatch.setenv("EXTRACT_MAX_ASYNC_LLM", "7")

    rag = _make_rag(tmp_path, llm_model_max_async=10)

    assert rag._role_llm_states["extract"].max_async == 7
    assert rag._role_llm_states["keyword"].max_async is None
    assert rag._role_llm_states["query"].max_async is None
    assert rag._role_llm_states["vlm"].max_async is None
    assert rag._get_effective_role_llm_max_async("extract") == 7
    assert rag._get_effective_role_llm_max_async("keyword") == 10
    assert rag._get_effective_role_llm_max_async("query") == 10
    assert rag._get_effective_role_llm_max_async("vlm") == 10


ROLE_CACHE_SYSTEM_PROMPT_ENV_KEYS = (
    "EXTRACT_LLM_CACHE_SYSTEM_PROMPT",
    "KEYWORD_LLM_CACHE_SYSTEM_PROMPT",
    "QUERY_LLM_CACHE_SYSTEM_PROMPT",
    "VLM_LLM_CACHE_SYSTEM_PROMPT",
)


@pytest.mark.asyncio
async def test_role_cache_system_prompt_env_seed_reaches_anthropic_request(
    tmp_path, monkeypatch
):
    """{ROLE}_LLM_CACHE_SYSTEM_PROMPT reaches the request anthropic_complete
    sends, and an explicit cache_system_prompt in the role's kwargs wins."""
    from lightrag.llm.anthropic import anthropic_complete

    for env_key in ROLE_CACHE_SYSTEM_PROMPT_ENV_KEYS:
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("EXTRACT_LLM_CACHE_SYSTEM_PROMPT", "true")
    monkeypatch.setenv("QUERY_LLM_CACHE_SYSTEM_PROMPT", "true")

    rag = _make_rag(
        tmp_path,
        extract_llm_model_func=anthropic_complete,
        query_llm_model_func=anthropic_complete,
        query_llm_model_kwargs={"cache_system_prompt": False},
    )

    assert rag._get_effective_role_llm_kwargs("query") == {"cache_system_prompt": False}
    # The seed is not written into the role's own kwargs.
    assert rag._role_llm_states["extract"].kwargs is None

    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="answer")],
        stop_reason="end_turn",
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=4,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
        ),
    )
    create = AsyncMock(return_value=response)
    client = SimpleNamespace(messages=SimpleNamespace(create=create), close=AsyncMock())

    with patch("lightrag.llm.anthropic.AsyncAnthropic", return_value=client):
        result = await rag.role_llm_funcs["extract"](
            "extract prompt", system_prompt="shared extraction rules"
        )

    assert result == "answer"
    assert create.await_args.kwargs["system"] == [
        {
            "type": "text",
            "text": "shared extraction rules",
            "cache_control": {"type": "ephemeral"},
        }
    ]


def test_role_cache_system_prompt_env_seed_is_ignored_with_warning(
    tmp_path, monkeypatch, lightrag_log_records
):
    """A role function that does not declare cache_system_prompt never gets
    the seed (openai_complete_if_cache would forward it into the SDK call),
    and the ignored variable is reported: at construction, and again when a
    runtime update moves a seeded role onto such a function. A blank value
    is unset, not False."""
    from lightrag.llm.anthropic import anthropic_complete
    from lightrag.llm.openai import openai_complete_if_cache

    def ignored_warnings() -> list[str]:
        return [
            record.getMessage().split(" ", 1)[0]
            for record in lightrag_log_records
            if record.levelname == "WARNING" and "has no effect" in record.getMessage()
        ]

    for env_key in ROLE_CACHE_SYSTEM_PROMPT_ENV_KEYS:
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("KEYWORD_LLM_CACHE_SYSTEM_PROMPT", "true")
    monkeypatch.setenv("QUERY_LLM_CACHE_SYSTEM_PROMPT", "true")
    monkeypatch.setenv("VLM_LLM_CACHE_SYSTEM_PROMPT", "")

    rag = _make_rag(
        tmp_path,
        keyword_llm_model_func=openai_complete_if_cache,
        query_llm_model_func=anthropic_complete,
        vlm_llm_model_func=anthropic_complete,
    )

    assert "cache_system_prompt" not in rag._get_effective_role_llm_kwargs("keyword")
    assert "cache_system_prompt" not in rag._get_effective_role_llm_kwargs("vlm")
    assert rag._get_effective_role_llm_kwargs("query")["cache_system_prompt"] is True
    assert ignored_warnings() == ["KEYWORD_LLM_CACHE_SYSTEM_PROMPT"]

    rag.update_llm_role_config("query", model_func=openai_complete_if_cache)

    assert "cache_system_prompt" not in rag._get_effective_role_llm_kwargs("query")
    assert ignored_warnings() == [
        "KEYWORD_LLM_CACHE_SYSTEM_PROMPT",
        "QUERY_LLM_CACHE_SYSTEM_PROMPT",
    ]


@pytest.mark.asyncio
async def test_no_role_configs_keeps_base_raw_and_wraps_each_role(tmp_path):
    """Regression: base llm_model_func must stay raw; each role still gets
    its own queue wrapper around the base func when no override is given."""
    rag = _make_rag(tmp_path)

    # Base is the user-provided callable, untouched by any wrapper.
    assert rag.llm_model_func is _base_llm

    # Every role has a wrapped (queue-managed) func that's distinct from base.
    for spec in ROLES:
        wrapped = rag.role_llm_funcs[spec.name]
        assert callable(wrapped)
        assert wrapped is not _base_llm

    # All four role wrappers are independent (separate queues).
    wrappers = [rag.role_llm_funcs[spec.name] for spec in ROLES]
    assert len({id(w) for w in wrappers}) == len(wrappers)

    # Calling any role wrapper hits the base function.
    assert await rag.role_llm_funcs["extract"]("p") == "base"
    assert await rag.role_llm_funcs["vlm"]("p") == "base"

    # get_llm_queue_status no longer reports a 'base' entry.
    status = await rag.get_llm_queue_status()
    assert "base" not in status
    assert set(status) == {spec.name for spec in ROLES}


@pytest.mark.asyncio
async def test_role_llm_configs_accepts_dict_form(tmp_path):
    """Init accepts plain dicts in role_llm_configs (auto-normalized to RoleLLMConfig)."""

    async def query_fn(*args, **kwargs):
        return "query-via-dict"

    rag = LightRAG(
        working_dir=str(tmp_path / "dict-form"),
        workspace="dict-form",
        llm_model_func=_base_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=16, max_token_size=4096, func=_mock_embedding
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        role_llm_configs={"query": {"func": query_fn, "max_async": 5}},
    )

    assert rag._role_llm_states["query"].raw_func is query_fn
    assert rag._role_llm_states["query"].max_async == 5
    # Roles not present in the dict still wrap the base function.
    assert rag._role_llm_states["extract"].raw_func is _base_llm
    assert await rag.role_llm_funcs["query"]("ping") == "query-via-dict"


def test_role_llm_configs_rejects_unknown_role_keys(tmp_path):
    with pytest.raises(ValueError, match="qurey"):
        _make_rag(tmp_path, role_llm_configs={"qurey": {}})


def test_role_llm_config_logs_once_on_init_with_metadata(
    tmp_path, caplog, lightrag_caplog
):
    with caplog.at_level("INFO", logger="lightrag"):
        rag = _make_rag(
            tmp_path,
            role_llm_configs={
                "query": RoleLLMConfig(
                    max_async=7,
                    timeout=42,
                    metadata={
                        "binding": "openai",
                        "model": "gpt-test",
                        "host": "https://api.example.com/v1",
                        "api_key": "secret-key",
                        "provider_options": {
                            "temperature": 0.1,
                            "token": "nested-token",
                            "thinking_token_budget": 2000,
                            "max_tokens": 2048,
                            "max_completion_tokens": 3072,
                            "max_output_tokens": 4096,
                        },
                        "bedrock_aws_options": {
                            "region_name": "us-east-1",
                            "aws_secret_access_key": "aws-secret",
                        },
                    },
                )
            },
        )

    snapshot = rag.get_llm_role_config("query")
    assert snapshot["binding"] == "openai"
    assert snapshot["model"] == "gpt-test"
    assert snapshot["host"] == "https://api.example.com/v1"
    assert snapshot["max_async"] == 7
    assert snapshot["timeout"] == 42
    assert snapshot["metadata"]["provider_options"]["thinking_token_budget"] == 2000
    assert snapshot["metadata"]["provider_options"]["max_tokens"] == 2048
    assert snapshot["metadata"]["provider_options"]["max_completion_tokens"] == 3072
    assert snapshot["metadata"]["provider_options"]["max_output_tokens"] == 4096
    assert "token" not in snapshot["metadata"]["provider_options"]

    headers = _role_config_headers(caplog)
    assert len(headers) == 1
    assert "initialized" in headers[0]
    messages = "\n".join(_captured_messages(caplog))
    assert " - query: openai/gpt-test" in messages
    assert "max_async=7" in messages
    assert "timeout=42" in messages
    assert "secret-key" not in messages
    assert "nested-token" not in messages
    assert "aws-secret" not in messages


@pytest.mark.asyncio
async def test_role_kwargs_replace_base_kwargs_and_unset_ones_inherit(tmp_path):
    """A role without kwargs inherits the base ``llm_model_kwargs`` object by
    object, so a shared ``TokenTracker`` reaches it. A role with its own
    kwargs replaces the base ones as a whole; nothing is merged in, the
    tracker included."""
    tracker = TokenTracker()
    calls: dict[str, dict] = {}

    def recorder(role: str):
        async def func(*args, **kwargs):
            calls[role] = kwargs
            return role

        return func

    rag = _make_rag(
        tmp_path,
        llm_model_kwargs={"shared": "base", "token_tracker": tracker},
        extract_llm_model_func=recorder("extract"),
        extract_llm_model_kwargs={"shared": "extract"},
        keyword_llm_model_func=recorder("keyword"),
    )

    await rag.role_llm_funcs["extract"]("extract prompt")
    await rag.role_llm_funcs["keyword"]("keyword prompt")

    assert calls["keyword"]["shared"] == "base"
    assert calls["keyword"]["token_tracker"] is tracker
    assert calls["extract"]["shared"] == "extract"
    assert "token_tracker" not in calls["extract"]
    assert "hashing_kv" in calls["extract"]


@pytest.mark.asyncio
async def test_active_token_tracker_reaches_role_calls(tmp_path):
    """``with tracker:`` collects role calls made inside the block.

    The wrapper injects the active tracker only into functions that
    declare ``token_tracker``; an explicit tracker bound in the role
    kwargs wins over the active one, and a function taking only
    ``**kwargs`` never receives the keyword -- but when it forwards to
    a binding, the binding resolves the active tracker itself, which
    is how the default ``**kwargs`` wrappers collect.
    """
    seen: dict[str, object] = {}

    def declaring(role: str):
        async def func(prompt, hashing_kv=None, token_tracker=None):
            seen[role] = token_tracker
            if token_tracker is not None:
                token_tracker.add_usage(
                    {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
                )
            return role

        return func

    async def binding(prompt, token_tracker=None):
        # Stands in for a ``*_complete_if_cache`` binding.
        tracker = resolve_token_tracker(token_tracker)
        if tracker is not None:
            tracker.add_usage(
                {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
            )
        return "extract"

    async def opaque(prompt, hashing_kv=None, **kwargs):
        seen["extract"] = kwargs
        return await binding(prompt, **kwargs)

    explicit = TokenTracker()
    rag = _make_rag(
        tmp_path,
        extract_llm_model_func=opaque,
        keyword_llm_model_func=declaring("keyword"),
        query_llm_model_func=declaring("query"),
        query_llm_model_kwargs={"token_tracker": explicit},
    )

    await rag.role_llm_funcs["keyword"]("outside")
    assert seen["keyword"] is None

    active = TokenTracker()
    with active:
        await rag.role_llm_funcs["keyword"]("inside")
        await rag.role_llm_funcs["query"]("inside")
        await rag.role_llm_funcs["extract"]("inside")

    assert seen["keyword"] is active
    # The declaring keyword call and the opaque extract call both land
    # on the active tracker, once each.
    assert active.call_count == 2
    assert active.total_tokens == 10
    assert seen["query"] is explicit
    assert explicit.call_count == 1
    assert "token_tracker" not in seen["extract"]


@pytest.mark.asyncio
async def test_update_llm_role_config_rewraps_without_double_call(tmp_path):
    call_count = 0
    seen_tags = []

    async def query_func(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        seen_tags.append(kwargs.get("tag"))
        return "query"

    rag = _make_rag(
        tmp_path,
        query_llm_model_func=query_func,
        query_llm_model_kwargs={"tag": "v1"},
    )

    await rag.role_llm_funcs["query"]("first")
    assert call_count == 1
    assert seen_tags[-1] == "v1"

    rag.update_llm_role_config("query", max_async=3)
    await rag.role_llm_funcs["query"]("next")

    rag.update_llm_role_config("query", model_kwargs={"tag": "v2"})
    await rag.role_llm_funcs["query"]("final")

    # A rewrap that wrapped the previous wrapper would call the function
    # more than once per request.
    assert call_count == 3
    assert seen_tags[-1] == "v2"
    assert rag._role_llm_states["query"].max_async == 3
    await rag.wait_for_retired_llm_queues()


@pytest.mark.asyncio
async def test_aupdate_llm_role_config_drains_old_queue(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def old_query_func(*args, **kwargs):
        started.set()
        await release.wait()
        return "old"

    async def new_query_func(*args, **kwargs):
        return "new"

    rag = _make_rag(tmp_path, query_llm_model_func=old_query_func)

    old_call = asyncio.create_task(rag.role_llm_funcs["query"]("old"))
    await started.wait()

    update_call = asyncio.create_task(
        rag.aupdate_llm_role_config("query", model_func=new_query_func)
    )
    await asyncio.sleep(0.05)
    assert not update_call.done()
    assert await rag.role_llm_funcs["query"]("new") == "new"

    release.set()
    assert await old_call == "old"
    await update_call


@pytest.mark.asyncio
async def test_sync_update_tracks_retired_queue_cleanup(tmp_path):
    async def query_func(*args, **kwargs):
        return "old"

    async def new_query_func(*args, **kwargs):
        return "new"

    rag = _make_rag(tmp_path, query_llm_model_func=query_func)

    assert await rag.role_llm_funcs["query"]("before") == "old"
    rag.update_llm_role_config("query", model_func=new_query_func)
    assert await rag.role_llm_funcs["query"]("after") == "new"

    await rag.wait_for_retired_llm_queues()
    assert not rag._retired_llm_queue_cleanup_tasks


def test_sync_update_without_event_loop_skips_cleanup(
    tmp_path, caplog, lightrag_caplog
):
    async def query_func(*args, **kwargs):
        return "old"

    async def new_query_func(*args, **kwargs):
        return "new"

    rag = _make_rag(tmp_path, query_llm_model_func=query_func)

    with caplog.at_level("WARNING", logger="lightrag"):
        rag.update_llm_role_config("query", model_func=new_query_func)

    assert not rag._retired_llm_queue_cleanup_tasks
    assert any(
        "no event loop is running" in record.getMessage() for record in caplog.records
    )

    async def call_new() -> str:
        return await rag.role_llm_funcs["query"]("after")

    assert asyncio.run(call_new()) == "new"


@pytest.mark.asyncio
async def test_aupdate_llm_role_config_updates_cache_identity(tmp_path):
    async def query_func(*_args, **_kwargs):
        return "query"

    rag = _make_rag(tmp_path)
    rag.register_role_llm_builder(lambda _role, _meta: (query_func, {}))

    await rag.aupdate_llm_role_config(
        "query",
        binding="openai",
        model="gpt-cache-test",
        host="https://api.example.com/v1",
    )

    identity = rag._build_global_config()["llm_cache_identities"]["query"]

    assert identity == {
        "role": "query",
        "binding": "openai",
        "model": "gpt-cache-test",
        "host": "https://api.example.com/v1",
    }
    await rag.wait_for_retired_llm_queues()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "explicit_model_func", [False, True], ids=["builder", "explicit-model-func"]
)
async def test_update_llm_role_config_with_builder_metadata(
    tmp_path, explicit_model_func
):
    """A metadata update rebuilds the role through the registered builder,
    unless the caller also passes model_func: that function then wins and the
    role keeps its existing kwargs."""
    builder_calls = []
    built_calls = []
    explicit_calls = []

    def builder(role: str, meta: dict):
        builder_calls.append((role, dict(meta)))

        async def built_func(*args, **kwargs):
            built_calls.append(dict(kwargs))
            return f"{meta['model']}"

        return built_func, {
            "runtime_host": meta["host"],
            "provider_options": meta["provider_options"],
        }

    async def explicit_func(*args, **kwargs):
        explicit_calls.append(dict(kwargs))
        return "explicit"

    rag = _make_rag(tmp_path, query_llm_model_kwargs={"tag": "existing"})
    rag.register_role_llm_builder(builder)
    rag.set_role_llm_metadata(
        "query",
        binding="openai",
        model="old-model",
        host="https://old-host",
        api_key="old-key",
        provider_options={"temperature": 0.1},
    )

    update = {
        "binding": "gemini",
        "model": "gemini-2.0-flash",
        "host": "https://new-host",
        "api_key": "new-key",
        "provider_options": {"temperature": 0.3, "top_k": 8},
    }
    if explicit_model_func:
        update["model_func"] = explicit_func
    rag.update_llm_role_config("query", **update)

    result = await rag.role_llm_funcs["query"]("hello")
    metadata = rag._role_llm_states["query"].metadata
    assert metadata["binding"] == "gemini"
    assert metadata["model"] == "gemini-2.0-flash"
    assert metadata["host"] == "https://new-host"
    if explicit_model_func:
        assert result == "explicit"
        assert builder_calls == []
        assert explicit_calls[-1]["tag"] == "existing"
        assert "runtime_host" not in explicit_calls[-1]
    else:
        assert result == "gemini-2.0-flash"
        assert builder_calls[-1][0] == "query"
        assert builder_calls[-1][1]["binding"] == "gemini"
        assert built_calls[-1]["runtime_host"] == "https://new-host"
        assert built_calls[-1]["provider_options"]["top_k"] == 8
        assert "tag" not in built_calls[-1]
    await rag.wait_for_retired_llm_queues()


def test_update_llm_role_config_logs_after_success(tmp_path, caplog, lightrag_caplog):
    async def built_func(*args, **kwargs):
        return "ok"

    def builder(role: str, meta: dict):
        return built_func, None

    rag = _make_rag(
        tmp_path,
        role_llm_configs={
            "query": RoleLLMConfig(
                metadata={
                    "base_binding": "openai",
                    "binding": "openai",
                    "model": "old-model",
                    "host": "https://old.example/v1",
                },
            )
        },
    )
    rag.register_role_llm_builder(builder)

    caplog.clear()
    with caplog.at_level("INFO", logger="lightrag"):
        rag.update_llm_role_config(
            "query",
            binding="gemini",
            model="gemini-2.0-flash",
            host="https://gemini.example/v1",
            api_key="new-secret",
            provider_options={"token": "nested-token"},
        )

    headers = _role_config_headers(caplog)
    assert len(headers) == 1
    assert "updated: query" in headers[0]
    messages = "\n".join(_captured_messages(caplog))
    assert " - query: gemini/gemini-2.0-flash" in messages
    assert "host=https://gemini.example/v1" in messages
    assert "is_cross_provider" not in messages
    assert "new-secret" not in messages
    assert "nested-token" not in messages


@pytest.mark.asyncio
async def test_aupdate_llm_role_config_logs_after_success(
    tmp_path, caplog, lightrag_caplog
):
    async def new_query_func(*args, **kwargs):
        return "new-query"

    rag = _make_rag(
        tmp_path,
        role_llm_configs={
            "query": RoleLLMConfig(
                metadata={
                    "binding": "openai",
                    "model": "old-model",
                    "host": "https://old.example/v1",
                },
            )
        },
    )

    caplog.clear()
    with caplog.at_level("INFO", logger="lightrag"):
        await rag.aupdate_llm_role_config(
            "query",
            model_func=new_query_func,
            max_async=2,
            timeout=180,
        )

    headers = _role_config_headers(caplog)
    assert len(headers) == 1
    assert "updated: query" in headers[0]
    messages = "\n".join(_captured_messages(caplog))
    assert " - query: openai/old-model" in messages
    assert "max_async=2" in messages
    assert "timeout=180" in messages


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role", "update", "error", "match"),
    [
        # A metadata field with no registered builder and no model_func.
        pytest.param(
            "query",
            {"binding": "openai"},
            ValueError,
            "Runtime role builder is not configured",
            id="metadata-without-builder",
        ),
        pytest.param(
            "query",
            {"model_func": "not-a-func"},
            TypeError,
            "model_func must be callable",
            id="non-callable-model-func",
        ),
        # A typo surfaces as ValueError, not KeyError.
        pytest.param(
            "qurey", {"max_async": 2}, ValueError, "Invalid LLM role", id="unknown-role"
        ),
    ],
)
async def test_aupdate_llm_role_config_rejects_invalid_update_before_mutation(
    tmp_path, role, update, error, match
):
    """An invalid update fails loudly and leaves the role untouched, so the
    caller can recover."""
    rag = _make_rag(tmp_path)
    original_wrapped = rag.role_llm_funcs["query"]
    original_metadata = dict(rag._role_llm_states["query"].metadata)

    with pytest.raises(error, match=match):
        await rag.aupdate_llm_role_config(role, **update)

    assert rag.role_llm_funcs["query"] is original_wrapped
    assert rag._role_llm_states["query"].metadata == original_metadata
    assert await rag.role_llm_funcs["query"]("ping") == "base"


@pytest.mark.asyncio
async def test_aupdate_llm_role_config_rolls_back_and_keeps_old_wrapped(
    tmp_path, caplog, lightrag_caplog
):
    """When the builder raises, the update rolls state back, logs no
    "updated" header, AND skips the retired-wrapper shutdown — the swap
    effectively never happened, so the old queue must remain live and accept
    new work. The sync variant shares the same apply step."""

    async def query_func(*args, **kwargs):
        return "old"

    rag = _make_rag(
        tmp_path,
        query_llm_model_func=query_func,
        query_llm_model_kwargs={"tag": "before"},
    )
    rag.set_role_llm_metadata(
        "query",
        binding="openai",
        model="base-model",
        host="https://base",
    )

    original_wrapped = rag.role_llm_funcs["query"]
    original_raw = rag._role_llm_states["query"].raw_func
    original_metadata = dict(rag._role_llm_states["query"].metadata)
    original_kwargs = dict(rag.role_llm_kwargs["query"])

    def failing_builder(_role, _meta):
        raise RuntimeError("builder boom")

    rag.register_role_llm_builder(failing_builder)

    caplog.clear()
    with caplog.at_level("INFO", logger="lightrag"):
        with pytest.raises(RuntimeError, match="builder boom"):
            await rag.aupdate_llm_role_config(
                "query",
                binding="gemini",
                model="new-model",
                provider_options={"temperature": 0.9},
            )

    assert rag.role_llm_funcs["query"] is original_wrapped
    assert rag._role_llm_states["query"].raw_func is original_raw
    assert rag._role_llm_states["query"].metadata == original_metadata
    assert rag.role_llm_kwargs["query"] == original_kwargs
    assert not _role_config_headers(caplog)
    # Critical: old wrapper was NOT shut down — it still serves calls.
    assert await rag.role_llm_funcs["query"]("ping") == "old"


@pytest.mark.asyncio
async def test_aupdate_llm_role_config_drain_timeout_does_not_propagate(
    tmp_path, monkeypatch, caplog, lightrag_caplog
):
    """If the retired queue drain hits its timeout, the underlying
    shutdown falls through to forced cancellation. aupdate must absorb
    that — no TimeoutError leaking to the caller — so config swaps stay
    bounded even with a deep backlog of slow LLM calls."""
    started = asyncio.Event()

    async def stuck_func(*args, **kwargs):
        started.set()
        await asyncio.sleep(60)
        return "never"

    async def new_func(*args, **kwargs):
        return "new"

    rag = _make_rag(tmp_path, query_llm_model_func=stuck_func)

    async def fast_shutdown(_self, wrapped_func):
        shutdown = getattr(wrapped_func, "shutdown", None)
        if callable(shutdown):
            await shutdown(graceful=True, timeout=0.05)

    monkeypatch.setattr(LightRAG, "_shutdown_llm_wrapper", fast_shutdown)

    in_flight = asyncio.create_task(rag.role_llm_funcs["query"]("hold"))
    await started.wait()

    with caplog.at_level("WARNING", logger="lightrag"):
        await rag.aupdate_llm_role_config("query", model_func=new_func)

    with pytest.raises(asyncio.CancelledError):
        await in_flight

    assert await rag.role_llm_funcs["query"]("now") == "new"
    assert any(
        "Graceful drain timed out" in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_llm_role_config_and_queue_status_are_observable(tmp_path):
    rag = _make_rag(tmp_path, query_llm_model_kwargs={"tag": "query"})
    rag.set_role_llm_metadata(
        "query",
        binding="openai",
        model="gpt-test",
        host="https://api.example.com/v1",
        api_key="secret-key",
        provider_options={"temperature": 0.1},
    )

    all_configs = rag.get_llm_role_config()
    assert set(all_configs) == {"extract", "keyword", "query", "vlm"}
    assert all_configs["query"]["binding"] == "openai"
    assert all_configs["query"]["model"] == "gpt-test"
    # Auth-bearing fields are dropped from the observability snapshot,
    # not masked — there is no "***" placeholder to confuse consumers.
    assert "api_key" not in all_configs["query"]["metadata"]
    assert all_configs["query"]["has_model_kwargs"] is True

    # Raw secrets remain accessible to in-process components that legitimately
    # need them (role builder, provider clients), but are not exposed via the
    # public observability method.
    assert rag._role_llm_states["query"].metadata["api_key"] == "secret-key"

    queue_status = await rag.get_llm_queue_status()
    assert set(queue_status) == {"extract", "keyword", "query", "vlm"}
    assert queue_status["query"]["available"] is True
    assert queue_status["query"]["queue_name"] == "query LLM func"


@pytest.mark.asyncio
async def test_embedding_and_rerank_queue_status_are_observable(tmp_path):
    async def rerank_func(*args, **kwargs):
        return []

    rag = _make_rag(tmp_path, rerank_model_func=rerank_func)

    embedding_status = await rag.get_embedding_queue_status()
    rerank_status = await rag.get_rerank_queue_status()

    assert embedding_status["available"] is True
    assert embedding_status["queue_name"] == "Embedding func"
    assert embedding_status["max_async"] == rag.embedding_func_max_async
    assert rerank_status["available"] is True
    assert rerank_status["queue_name"] == "Rerank func"
    assert rerank_status["max_async"] == rag.rerank_model_max_async


@pytest.mark.asyncio
async def test_finalize_storages_shuts_down_all_model_queues(tmp_path):
    """Finalize owns model-queue cleanup even before storage initialization.

    This is the lifecycle used by synchronous wrappers and asyncio.run(): the
    event loop is destroyed immediately after finalize returns, so no worker
    or health-check task may remain pending on it.
    """

    async def rerank_func(*args, **kwargs):
        return []

    rag = _make_rag(tmp_path, rerank_model_func=rerank_func)

    for wrapped in rag.role_llm_funcs.values():
        assert await wrapped("warmup") == "base"
    await rag.embedding_func(["warmup"])
    assert await rag.rerank_model_func("warmup") == []

    assert all(
        status["initialized"]
        for status in (
            *(await rag.get_llm_queue_status()).values(),
            await rag.get_embedding_queue_status(),
            await rag.get_rerank_queue_status(),
        )
    )

    await rag.finalize_storages()
    # Re-entry is supported and must not recreate workers.
    await rag.finalize_storages()

    statuses = (
        *(await rag.get_llm_queue_status()).values(),
        await rag.get_embedding_queue_status(),
        await rag.get_rerank_queue_status(),
    )
    assert all(status["initialized"] is False for status in statuses)
    assert all(status["worker_count"] == 0 for status in statuses)


@pytest.mark.asyncio
async def test_finalize_keeps_embedding_queue_open_until_storages_are_finalized(
    tmp_path,
):
    """A vector storage's ``finalize()`` flushes pending upserts, and that
    flush embeds first. The embedding queue used to be shut down together
    with the LLM queues, before the storages, so the flush was rejected with
    "Queue is shutting down" and the buffered vectors were dropped -- on every
    server stop that interrupted an ingestion."""
    rag = _make_rag(tmp_path)
    await rag.initialize_storages()
    for wrapped in rag.role_llm_funcs.values():
        assert await wrapped("warmup") == "base"
    await rag.embedding_func(["warmup"])

    seen: dict[str, object] = {}
    original_finalize = rag.chunks_vdb.finalize

    async def finalize_with_pending_flush():
        # What the LLM queues look like when the storages are torn down.
        seen["llm_queues_open"] = [
            role
            for role, status in (await rag.get_llm_queue_status()).items()
            if status["initialized"]
        ]
        # The pending-upsert flush: it must still be able to embed.
        seen["flushed"] = len(await rag.embedding_func(["pending vector"]))
        await original_finalize()

    rag.chunks_vdb.finalize = finalize_with_pending_flush

    await rag.finalize_storages()

    assert seen == {"llm_queues_open": [], "flushed": 1}
    # ... and finalize still owns the embedding queue's shutdown.
    embedding_status = await rag.get_embedding_queue_status()
    assert embedding_status["initialized"] is False
    assert embedding_status["worker_count"] == 0
    with pytest.raises(RuntimeError, match="Queue is shutting down"):
        await rag.embedding_func(["after finalize"])


async def _buffer_pending_vector(rag: LightRAG) -> None:
    """Leave one upsert buffered in a Nano vector storage, unflushed.

    The embedding workers start lazily, and the buffered upsert does not
    embed, so warm them up first: the tests then see whether an interrupted
    finalize shut them down."""
    await rag.embedding_func(["warmup"])
    await rag.relationships_vdb.upsert(
        {"rel-pending": {"src_id": "A", "tgt_id": "B", "content": "pending"}}
    )
    assert rag.relationships_vdb._pending_upserts


def _persisted_vector_ids(rag: LightRAG) -> set[str]:
    with open(rag.relationships_vdb._client_file_name, encoding="utf-8") as f:
        return {row["__id__"] for row in json.load(f)["data"]}


async def _assert_flushed_and_embedding_closed(rag: LightRAG) -> None:
    """The finalize ran its storage teardown to completion with the embedding
    queue still open, so the buffered vector reached disk -- and only then was
    the embedding queue shut down."""
    assert rag._storages_status == StoragesStatus.FINALIZED
    assert "rel-pending" in _persisted_vector_ids(rag)
    embedding_status = await rag.get_embedding_queue_status()
    assert embedding_status["initialized"] is False
    assert embedding_status["worker_count"] == 0


@pytest.mark.asyncio
async def test_cancel_inside_storage_loop_still_flushes_later_vectors(tmp_path):
    """Shutting the embedding queue down is permanent, so it must not run
    before the vector storages have flushed. A cancel raised inside one
    storage's release is absorbed by the shielded teardown; the storages
    after it -- here the one holding the buffered vector -- must still find
    the embedding queue open and flush."""
    rag = _make_rag(tmp_path)
    await rag.initialize_storages()
    await _buffer_pending_vector(rag)

    original_finalize = rag.entities_vdb.finalize

    async def cancelled_once():
        rag.entities_vdb.finalize = original_finalize
        raise asyncio.CancelledError()

    rag.entities_vdb.finalize = cancelled_once

    await rag.finalize_storages()

    await _assert_flushed_and_embedding_closed(rag)


@pytest.mark.asyncio
async def test_cancel_during_rerank_drain_still_flushes_vectors(tmp_path):
    """The LLM/rerank drain runs before the storages; a finalize cancelled
    there absorbs the cancel, runs the storage teardown with the embedding
    queue still open, and re-raises the cancellation only afterwards
    (regression case from the review of PR #4396)."""
    started, release, draining = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def rerank_func(*args, **kwargs):
        started.set()
        await release.wait()
        return []

    rag = _make_rag(tmp_path, rerank_model_func=rerank_func)
    await rag.initialize_storages()
    await _buffer_pending_vector(rag)

    # An in-flight rerank call keeps the rerank drain waiting.
    call = asyncio.create_task(rag.rerank_model_func("query", ["document"]))
    await asyncio.wait_for(started.wait(), 5)
    original_shutdown = rag.rerank_model_func.shutdown

    async def observed_shutdown(*args, **kwargs):
        draining.set()
        await original_shutdown(*args, **kwargs)

    rag.rerank_model_func.shutdown = observed_shutdown
    stop = asyncio.create_task(rag.finalize_storages())
    try:
        await asyncio.wait_for(draining.wait(), 5)
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stop, 5)
    finally:
        release.set()
        await asyncio.wait_for(call, 5)
        rag.rerank_model_func.shutdown = original_shutdown

    await _assert_flushed_and_embedding_closed(rag)


def test_get_llm_role_config_strips_bedrock_and_password_fields(tmp_path):
    rag = _make_rag(tmp_path)
    rag.set_role_llm_metadata(
        "query",
        binding="bedrock",
        model="claude-3",
        password="proxy-password",
        provider_options={
            "temperature": 0.1,
            "extra_body": {
                "safe_option": True,
                "api_key": "nested-api-key",
                "headers": {
                    "Authorization": "Bearer nested-token",
                    "X-API-Key": "nested-api-key",
                    "Accept": "application/json",
                },
                "tools": [
                    {"name": "safe-tool", "token": "nested-token"},
                ],
            },
        },
        bedrock_aws_options={
            "region_name": "us-east-1",
            "aws_access_key_id": "AKIA-secret",
            "aws_secret_access_key": "TOPSECRET",
            "aws_session_token": "SESSION",
        },
    )

    snapshot = rag.get_llm_role_config("query")
    assert "password" not in snapshot["metadata"]
    provider_options = snapshot["metadata"]["provider_options"]
    assert provider_options["temperature"] == 0.1
    extra_body = provider_options["extra_body"]
    assert extra_body["safe_option"] is True
    assert "api_key" not in extra_body
    assert extra_body["headers"] == {"Accept": "application/json"}
    assert extra_body["tools"] == [{"name": "safe-tool"}]
    bedrock = snapshot["metadata"]["bedrock_aws_options"]
    # Non-secret fields stay; auth-bearing fields are removed entirely.
    assert bedrock["region_name"] == "us-east-1"
    assert "aws_access_key_id" not in bedrock
    assert "aws_secret_access_key" not in bedrock
    assert "aws_session_token" not in bedrock

    # Mutating the returned snapshot must not affect the live state.
    snapshot["metadata"]["bedrock_aws_options"]["region_name"] = "tampered"
    assert (
        rag._role_llm_states["query"].metadata["bedrock_aws_options"]["region_name"]
        == "us-east-1"
    )


@pytest.mark.asyncio
async def test_cross_provider_update_does_not_inherit_base_kwargs(tmp_path):
    built_calls = []

    def builder(role: str, meta: dict):
        async def built_func(*args, **kwargs):
            built_calls.append(
                {"role": role, "meta": dict(meta), "kwargs": dict(kwargs)}
            )
            return "ok"

        return built_func, None

    rag = _make_rag(
        tmp_path,
        llm_model_kwargs={
            "host": "http://base-host:11434",
            "options": {"temperature": 0.1},
            "api_key": "base-key",
        },
    )
    rag.register_role_llm_builder(builder)
    rag.set_role_llm_metadata(
        "query",
        base_binding="ollama",
        binding="ollama",
        model="base-ollama",
        host="http://base-host:11434",
        api_key="base-key",
        provider_options={"temperature": 0.1},
        is_cross_provider=False,
    )

    rag.update_llm_role_config(
        "query",
        binding="openai",
        model="gpt-4o-mini",
        host="https://api.example.com/v1",
        api_key="role-key",
        provider_options={"temperature": 0.4},
    )

    await rag.role_llm_funcs["query"]("hello")
    call_kwargs = built_calls[-1]["kwargs"]
    assert call_kwargs["hashing_kv"] is not None
    assert "host" not in call_kwargs
    assert "options" not in call_kwargs
    assert "api_key" not in call_kwargs


def test_options_dict_for_role_inherits_same_provider(monkeypatch):
    args = Namespace(
        openai_llm_temperature=0.2,
        openai_llm_top_p=0.8,
        openai_llm_extra_body={"base": True},
    )
    _clear_role_provider_env(monkeypatch, "extract", OpenAILLMOptions)
    monkeypatch.setenv("EXTRACT_OPENAI_LLM_TEMPERATURE", "0.7")

    options = OpenAILLMOptions.options_dict_for_role(args, "extract")

    assert options["temperature"] == 0.7
    assert options["top_p"] == 0.8
    assert options["extra_body"] == {"base": True}


def test_options_dict_for_role_resets_cross_provider(monkeypatch):
    args = Namespace(
        openai_llm_temperature=0.2,
        openai_llm_top_p=0.8,
        openai_llm_extra_body={"base": True},
    )
    _clear_role_provider_env(monkeypatch, "query", OpenAILLMOptions)
    monkeypatch.setenv("QUERY_OPENAI_LLM_TOP_P", "0.6")
    monkeypatch.setenv("QUERY_OPENAI_LLM_MAX_COMPLETION_TOKENS", "500")

    options = OpenAILLMOptions.options_dict_for_role(
        args, "query", is_cross_provider=True
    )

    assert options == {"top_p": 0.6, "max_completion_tokens": 500}


def test_options_dict_for_role_parses_nested_extra_body_cross_provider(monkeypatch):
    args = Namespace(openai_llm_extra_body={"base": True})
    _clear_role_provider_env(monkeypatch, "keyword", OpenAILLMOptions)
    monkeypatch.setenv(
        "KEYWORD_OPENAI_LLM_EXTRA_BODY",
        '{"chat_template_kwargs": {"enable_thinking": false}}',
    )

    options = OpenAILLMOptions.options_dict_for_role(
        args, "keyword", is_cross_provider=True
    )

    assert options["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def _timeout_probe_func(calls: list[dict]):
    """A custom llm_model_func recording its kwargs and the timeout a bundled
    provider wrapper would apply at this point of the call."""

    async def func(*args, **kwargs):
        probe: dict = {}
        apply_llm_timeout(probe)
        calls.append({"kwargs": kwargs, "applied": probe.get("timeout")})
        return "ok"

    return func


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("role_config", "expected_applied", "expected_timeout_kwarg"),
    [
        pytest.param({"timeout": 180}, 180, {}, id="role-own-timeout"),
        # A role without its own timeout uses the base one its queue uses.
        pytest.param({}, 30, {}, id="inherited-base-timeout"),
        pytest.param({"timeout": 0}, 0, {}, id="zero-applied-verbatim"),
        # A timeout the caller put in the role kwargs reaches the function
        # unchanged; the role timeout does not override it.
        pytest.param(
            {"timeout": 180, "kwargs": {"timeout": 45}},
            180,
            {"timeout": 45},
            id="kwargs-timeout",
        ),
    ],
)
async def test_role_call_exposes_effective_timeout_without_passing_it(
    tmp_path, role_config, expected_applied, expected_timeout_kwarg
):
    calls: list[dict] = []
    rag = _make_rag(
        tmp_path,
        default_llm_timeout=30,
        llm_model_func=_timeout_probe_func(calls),
        role_llm_configs={"extract": RoleLLMConfig(**role_config)},
    )

    await rag.role_llm_funcs["extract"]("prompt")

    assert len(calls) == 1
    assert calls[0]["applied"] == expected_applied
    # A custom function is never handed a timeout it did not ask for, not
    # even timeout=None: a function without that parameter would raise.
    passed = {k: v for k, v in calls[0]["kwargs"].items() if k == "timeout"}
    assert passed == expected_timeout_kwarg


@pytest.mark.asyncio
async def test_role_timeout_follows_runtime_update_and_does_not_leak(tmp_path):
    calls: list[dict] = []
    rag = _make_rag(
        tmp_path,
        default_llm_timeout=30,
        query_llm_model_func=_timeout_probe_func(calls),
        query_llm_timeout=120,
    )

    await rag.role_llm_funcs["query"]("first")
    rag.update_llm_role_config("query", timeout=300)
    await rag.role_llm_funcs["query"]("second")

    assert [call["applied"] for call in calls] == [120, 300]
    # Outside a role call nothing is left behind in this context.
    outside: dict = {}
    apply_llm_timeout(outside)
    assert "timeout" not in outside
    await rag.wait_for_retired_llm_queues()
