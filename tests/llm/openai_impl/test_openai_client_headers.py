"""Client-config headers must reach completion and embedding HTTP requests."""

import httpx
import pytest
from openai import PermissionDeniedError

from lightrag.llm import openai as openai_module
from lightrag.llm.openai import (
    azure_openai_complete_if_cache,
    azure_openai_embed,
    create_openai_async_client,
    openai_complete_if_cache,
    openai_embed,
)

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["completion", "embedding"])
async def test_client_config_headers_reach_requests(monkeypatch, operation):
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "environment-workspace")
    captured = []

    def respond(request):
        captured.append(request)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"object": "embedding", "index": 0, "embedding": [0.0] * 1536}
                    ],
                    "model": "text-embedding-3-small",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    headers = {
        "X-Custom-Route": "caller-route",
        "User-Agent": "caller-agent",
        "X-DashScope-Workspace": "caller-workspace",
    }
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    configs = {"default_headers": headers, "http_client": http_client}
    options = {"api_key": "test-key", "base_url": "https://example.invalid/v1"}
    try:
        if operation == "completion":
            assert (
                await openai_complete_if_cache(
                    "test-model", "hello", openai_client_configs=configs, **options
                )
                == "done"
            )
        else:
            result = await openai_embed(["hello"], client_configs=configs, **options)
            assert result.shape == (1, 1536)
    finally:
        await http_client.aclose()

    assert len(captured) == 1
    sent = captured[0].headers
    assert sent["X-Custom-Route"] == "caller-route"
    assert sent["User-Agent"] == "caller-agent"
    assert sent["X-DashScope-Workspace"] == "caller-workspace"
    assert sent["Content-Type"] == "application/json"
    assert configs["default_headers"] is headers
    assert headers == {
        "X-Custom-Route": "caller-route",
        "User-Agent": "caller-agent",
        "X-DashScope-Workspace": "caller-workspace",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    # None takes the ``client_configs is None`` branch; every other empty
    # shape reaches the same ``.get("default_headers") or {}``.
    "configs",
    [None, {"default_headers": None}],
)
async def test_missing_custom_headers_keep_lightrag_defaults(monkeypatch, configs):
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "  environment-workspace  ")
    async with create_openai_async_client(
        api_key="test-key", client_configs=configs
    ) as client:
        assert "LightRAG/" in client.default_headers["User-Agent"]
        assert client.default_headers["Content-Type"] == "application/json"
        assert (
            client.default_headers["X-DashScope-Workspace"] == "environment-workspace"
        )


_ENV_BASE_URL = "https://environment.invalid/v1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("explicit", "configs", "env_base_url", "expected"),
    [
        pytest.param(
            {},
            {"base_url": "http://localhost:8000/v1", "api_key": "configs-key"},
            _ENV_BASE_URL,
            {"base_url": "http://localhost:8000/v1", "api_key": "configs-key"},
            id="configs-beat-defaults",
        ),
        pytest.param(
            {"base_url": "https://explicit.invalid/v1", "api_key": "explicit-key"},
            {"base_url": "http://localhost:8000/v1", "api_key": "configs-key"},
            _ENV_BASE_URL,
            {"base_url": "https://explicit.invalid/v1", "api_key": "explicit-key"},
            id="explicit-beats-configs",
        ),
        pytest.param(
            {},
            {},
            _ENV_BASE_URL,
            {"base_url": _ENV_BASE_URL, "api_key": "env-key"},
            id="environment-without-configs",
        ),
        pytest.param(
            {"base_url": ""},
            {},
            _ENV_BASE_URL,
            {"base_url": _ENV_BASE_URL, "api_key": "env-key"},
            id="empty-explicit-base-url-uses-environment",
        ),
        pytest.param(
            {"base_url": "   "},
            {},
            _ENV_BASE_URL,
            {"base_url": _ENV_BASE_URL, "api_key": "env-key"},
            id="whitespace-explicit-base-url-uses-environment",
        ),
        pytest.param(
            {"base_url": ""},
            {},
            " ",
            {"base_url": "https://api.openai.com/v1", "api_key": "env-key"},
            id="blank-environment-base-url-uses-default",
        ),
    ],
)
async def test_client_configs_endpoint_and_key_precedence(
    monkeypatch, explicit, configs, env_base_url, expected
):
    """explicit params > client_configs > environment, as the docstring says.

    A ``base_url`` in ``client_configs`` used to be replaced by
    OPENAI_API_BASE (or api.openai.com), sending the request and its key to
    another endpoint than the one configured. A blank explicit value or a
    blank OPENAI_API_BASE is unset, not an empty endpoint.
    """
    monkeypatch.setenv("OPENAI_API_BASE", env_base_url)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    async with create_openai_async_client(client_configs=configs, **explicit) as client:
        assert str(client.base_url).rstrip("/") == expected["base_url"]
        assert client.api_key == expected["api_key"]


@pytest.mark.asyncio
async def test_empty_azure_base_url_uses_azure_endpoint_environment(monkeypatch):
    """The env template's blank host must not become an empty Azure endpoint."""
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://azure.invalid")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-key")

    async with create_openai_async_client(
        base_url="", use_azure=True, api_version="2024-02-01"
    ) as client:
        assert str(client.base_url).startswith("https://azure.invalid")


class _ClientBuilt(Exception):
    """Stops a wrapper once its client exists; no retry predicate matches it."""


async def _key_built_by(monkeypatch, call):
    """Run a wrapper up to its client construction; return the client's key."""
    real_builder = openai_module.create_openai_async_client
    built = []

    def recording_builder(**kwargs):
        built.append(real_builder(**kwargs).api_key)
        raise _ClientBuilt

    monkeypatch.setattr(openai_module, "create_openai_async_client", recording_builder)
    with pytest.raises(_ClientBuilt):
        await call()
    return built[0]


async def _azure_builder(monkeypatch, configs):
    async with create_openai_async_client(
        base_url="https://example.invalid",
        use_azure=True,
        api_version="2024-02-01",
        client_configs=configs,
    ) as client:
        return client.api_key


async def _azure_complete(monkeypatch, configs):
    return await _key_built_by(
        monkeypatch,
        lambda: azure_openai_complete_if_cache(
            "deployment",
            "prompt",
            base_url="https://example.invalid",
            openai_client_configs=configs,
        ),
    )


async def _azure_embed(monkeypatch, configs):
    return await _key_built_by(
        monkeypatch,
        lambda: azure_openai_embed.func(
            ["text"], base_url="https://example.invalid", client_configs=configs
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(_azure_builder, id="builder"),
        pytest.param(_azure_complete, id="complete-wrapper"),
        pytest.param(_azure_embed, id="embed-wrapper"),
    ],
)
async def test_azure_client_configs_key_beats_environment(monkeypatch, entry):
    """The Azure wrappers read the environment key themselves, so every entry
    point, not only the builder, must consult client_configs first."""
    for name in (
        "AZURE_OPENAI_API_KEY",
        "LLM_BINDING_API_KEY",
        "AZURE_EMBEDDING_API_KEY",
        "EMBEDDING_BINDING_API_KEY",
    ):
        monkeypatch.setenv(name, "env-key")
    assert await entry(monkeypatch, {"api_key": "configs-key"}) == "configs-key"


@pytest.mark.asyncio
async def test_azure_custom_headers_are_preserved(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "environment-workspace")
    headers = {"X-Custom-Route": "azure-route"}
    async with create_openai_async_client(
        api_key="test-key",
        base_url="https://example.invalid",
        use_azure=True,
        api_version="2024-02-01",
        client_configs={"default_headers": headers},
    ) as client:
        assert client.default_headers["X-Custom-Route"] == "azure-route"
        assert "X-DashScope-Workspace" not in client.default_headers
    assert headers == {"X-Custom-Route": "azure-route"}


@pytest.mark.asyncio
async def test_caller_headers_override_defaults_case_insensitively(monkeypatch):
    """A caller key differing only in case replaces the default, never duplicates it."""
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "environment-workspace")
    captured = []

    def respond(request):
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.0] * 8}],
                "model": "test-embedding",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    headers = {
        "user-agent": "caller-agent",
        "x-dashscope-workspace": "caller-workspace",
    }
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        await openai_embed.func(
            ["hello"],
            model="test-embedding",
            api_key="test-key",
            base_url="https://example.invalid/v1",
            client_configs={"default_headers": headers, "http_client": http_client},
        )
    finally:
        await http_client.aclose()

    assert len(captured) == 1
    sent = captured[0].headers
    assert sent.get_list("User-Agent") == ["caller-agent"]
    assert sent.get_list("X-DashScope-Workspace") == ["caller-workspace"]
    assert sent.get_list("Content-Type") == ["application/json"]
    assert headers == {
        "user-agent": "caller-agent",
        "x-dashscope-workspace": "caller-workspace",
    }


@pytest.mark.asyncio
async def test_extra_headers_reach_the_request_but_not_the_logs(lightrag_caplog):
    """A header value can be a gateway credential; a failed call dumps its
    parameters into the ERROR log, where only the header names may appear."""
    captured = []

    def respond(request):
        captured.append(request)
        return httpx.Response(403, json={"error": {"message": "denied"}})

    headers = {"X-Gateway-Key": "gateway-secret"}
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        with lightrag_caplog.at_level("DEBUG", logger="lightrag"):
            with pytest.raises(PermissionDeniedError):
                await openai_complete_if_cache(
                    "test-model",
                    "hello",
                    api_key="test-key",
                    base_url="https://example.invalid/v1",
                    openai_client_configs={"http_client": http_client},
                    extra_headers=headers,
                )
    finally:
        await http_client.aclose()

    assert [r.headers["X-Gateway-Key"] for r in captured] == ["gateway-secret"]
    log = [r.getMessage() for r in lightrag_caplog.records]
    dumps = [m for m in log if "Params:" in m or m.startswith("Additional kwargs:")]
    assert len(dumps) == 2
    assert all("'extra_headers': {'X-Gateway-Key': '***'}" in m for m in dumps)
    assert not [m for m in log if "gateway-secret" in m]
