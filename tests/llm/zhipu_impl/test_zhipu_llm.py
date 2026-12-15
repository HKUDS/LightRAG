import asyncio
import importlib
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from tenacity import wait_none

from lightrag.utils import is_truncated_response


def _fake_embedding_vector(dim=1024):
    return [0.1] * dim


def _fake_chat_response(
    content="", reasoning_content="", usage=None, finish_reason="stop"
):
    message = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=usage,
    )


class FakeClientBase:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass


class FakeZaiError(Exception):
    pass


class FakeAPIStatusError(FakeZaiError):
    def __init__(self, status_code, response=None):
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code
        self.response = response


class FakeAPIConnectionError(FakeZaiError):
    pass


class FakeAPITimeoutError(FakeAPIConnectionError):
    pass


# Mirrors the zai-sdk hierarchy the retry predicate relies on; the real
# classes are pinned by test_retry_predicate_matches_real_zai_error_classes.
_fake_zai_errors = SimpleNamespace(
    ZaiError=FakeZaiError,
    APIStatusError=FakeAPIStatusError,
    APIConnectionError=FakeAPIConnectionError,
    APITimeoutError=FakeAPITimeoutError,
)


def _load_zhipu_module(monkeypatch, client_factory):
    fake_pm = SimpleNamespace(
        is_installed=lambda name: True,
        install=lambda name: None,
    )
    fake_zai = SimpleNamespace(
        ZhipuAiClient=client_factory, core=SimpleNamespace(_errors=_fake_zai_errors)
    )

    monkeypatch.setitem(sys.modules, "pipmaster", fake_pm)
    monkeypatch.setitem(sys.modules, "zai", fake_zai)
    monkeypatch.setitem(sys.modules, "zai.core", fake_zai.core)
    monkeypatch.setitem(sys.modules, "zai.core._errors", _fake_zai_errors)
    sys.modules.pop("lightrag.llm.zhipu", None)

    return importlib.import_module("lightrag.llm.zhipu")


def _no_retry_wait(monkeypatch, zhipu_module):
    monkeypatch.setattr(zhipu_module.zhipu_complete_if_cache.retry, "wait", wait_none())
    monkeypatch.setattr(zhipu_module.zhipu_embedding.func.retry, "wait", wait_none())


def _failing_client(errors, calls, client_kwargs=None):
    """A client whose chat and embeddings calls raise ``errors`` in order, then succeed."""
    pending = list(errors)

    class FakeClient(FakeClientBase):
        def __init__(self, **kwargs):
            if client_kwargs is not None:
                client_kwargs.append(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            self.embeddings = SimpleNamespace(create=self.embed)

        def _next(self):
            calls.append(1)
            if pending:
                raise pending.pop(0)

        def create(self, **kwargs):
            self._next()
            return _fake_chat_response(content="answer")

        def embed(self, **kwargs):
            self._next()
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=_fake_embedding_vector())]
            )

    return FakeClient


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_embedding_sends_dimensions_when_embedding_dim_provided(
    monkeypatch,
):
    captured_calls = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.embeddings = SimpleNamespace(create=self.create)

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=_fake_embedding_vector())]
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_embedding.func(
        ["hello"],
        api_key="test-key",
        embedding_dim=2048,
    )

    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 1024)
    assert captured_calls == [
        {"model": "embedding-3", "input": ["hello"], "dimensions": 2048}
    ]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_embedding_omits_dimensions_when_embedding_dim_not_provided(
    monkeypatch,
):
    captured_calls = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.embeddings = SimpleNamespace(create=self.create)

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=_fake_embedding_vector())]
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    await zhipu_module.zhipu_embedding.func(["hello"], api_key="test-key")

    assert captured_calls == [{"model": "embedding-3", "input": ["hello"]}]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_embedding_reads_legacy_zhipuai_env_when_no_api_key(
    monkeypatch,
):
    received_keys = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, base_url=None, **kwargs):
            received_keys.append((api_key, base_url))
            self.embeddings = SimpleNamespace(create=self.create)

        def create(self, **kwargs):
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=_fake_embedding_vector())]
            )

    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.delenv("ZAI_BASE_URL", raising=False)
    monkeypatch.setenv("ZHIPUAI_API_KEY", "env-key")
    monkeypatch.setenv("ZHIPUAI_BASE_URL", "https://proxy.example/v4")
    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    await zhipu_module.zhipu_embedding.func(["hello"])

    assert received_keys == [("env-key", "https://proxy.example/v4")]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_complete_forwards_official_thinking(monkeypatch):
    captured_calls = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return _fake_chat_response(content="final answer")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello",
        api_key="test-key",
        thinking={"type": "enabled"},
    )

    assert result == "final answer"
    assert captured_calls[0]["thinking"] == {"type": "enabled"}


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage_attributes", "expected_usage"),
    [
        pytest.param(
            {
                "prompt_tokens_details": SimpleNamespace(cached_tokens=8),
            },
            {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "cached_prompt_tokens": 8,
            },
            id="cached-prompt-tokens",
        ),
        pytest.param(
            {
                "prompt_tokens_details": SimpleNamespace(cached_tokens=0),
            },
            {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "cached_prompt_tokens": 0,
            },
            id="zero-cached-prompt-tokens",
        ),
        pytest.param(
            # No attribute at all: an older or duck-typed usage object. The
            # SDK's own ``prompt_tokens_details=None`` takes the same path.
            {},
            {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            id="no-prompt-token-details",
        ),
    ],
)
async def test_zhipu_complete_records_token_usage(
    monkeypatch, usage_attributes, expected_usage
):
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=4,
        total_tokens=14,
        **usage_attributes,
    )

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(content="answer", usage=usage)

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    class FakeTracker:
        def __init__(self):
            self.calls = []

        def add_usage(self, token_counts):
            self.calls.append(token_counts)

    tracker = FakeTracker()
    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key", token_tracker=tracker
    )

    assert result == "answer"
    assert tracker.calls == [expected_usage]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_length_finish_reason_marks_result_truncated(monkeypatch):
    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(content="partial answer", finish_reason="length")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key"
    )

    assert is_truncated_response(result)
    assert result == "partial answer"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_stop_finish_reason_keeps_plain_response(monkeypatch):
    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(content="complete answer", finish_reason="stop")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key"
    )

    assert not is_truncated_response(result)
    assert result == "complete answer"


class _FakeTracker:
    def add_usage(self, token_counts):
        pass


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, value",
    [("token_tracker", _FakeTracker()), ("stream", True)],
    ids=["token_tracker", "stream"],
)
async def test_zhipu_complete_lightrag_only_kwargs_never_reach_the_raw_client_call(
    monkeypatch, name, value
):
    """token_tracker is LightRAG-only, and streaming is not implemented, so
    neither may reach the client call: with stream=True the SDK returns a
    Stream without ``.choices``, which the fake mimics."""
    captured_calls = []

    class FakeStream:
        pass

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            if kwargs.get("stream"):
                return FakeStream()
            return _fake_chat_response(content="answer")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key", **{name: value}
    )

    assert result == "answer"
    assert name not in captured_calls[0]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_complete_filters_reasoning_when_cot_disabled(monkeypatch):
    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(
                content="visible answer",
                reasoning_content="hidden chain of thought",
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello",
        api_key="test-key",
        enable_cot=False,
    )

    assert result == "visible answer"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_complete_includes_reasoning_when_cot_enabled(monkeypatch):
    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(
                content="visible answer",
                reasoning_content="hidden chain of thought",
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello",
        api_key="test-key",
        enable_cot=True,
    )

    assert result == "<think>hidden chain of thought</think>visible answer"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_keyword_extraction_ignores_reasoning_content(monkeypatch):
    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(
                content='{"high_level_keywords": ["AI"], "low_level_keywords": ["RAG"]}',
                reasoning_content="this should not be parsed",
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    with pytest.warns(DeprecationWarning):
        result = await zhipu_module.zhipu_complete(
            prompt="hello",
            api_key="test-key",
            keyword_extraction=True,
            enable_cot=True,
        )

    assert result == '{"high_level_keywords": ["AI"], "low_level_keywords": ["RAG"]}'


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_if_cache_entity_extraction_maps_to_json_object(monkeypatch):
    captured_calls = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return _fake_chat_response(
                content='{"entities":[],"relationships":[]}',
                reasoning_content="this should not be parsed",
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    with pytest.warns(DeprecationWarning):
        result = await zhipu_module.zhipu_complete_if_cache(
            prompt="hello",
            api_key="test-key",
            entity_extraction=True,
            enable_cot=True,
        )

    assert result == '{"entities":[],"relationships":[]}'
    assert captured_calls[0]["response_format"] == {"type": "json_object"}
    assert "entity_extraction" not in captured_calls[0]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_complete_runs_client_call_off_the_event_loop_thread(monkeypatch):
    """ZhipuAI wraps a synchronous httpx.Client, so calling it directly from
    this async function would block the event loop for the whole HTTP
    request. The call must run on a worker thread instead."""
    call_thread_id = {}
    main_thread_id = threading.get_ident()

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            call_thread_id["id"] = threading.get_ident()
            return _fake_chat_response(content="answer")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key"
    )

    assert result == "answer"
    assert call_thread_id["id"] != main_thread_id


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_embedding_runs_client_call_off_the_event_loop_thread(monkeypatch):
    call_thread_id = {}
    main_thread_id = threading.get_ident()

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.embeddings = SimpleNamespace(create=self.create)

        def create(self, **kwargs):
            call_thread_id["id"] = threading.get_ident()
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=_fake_embedding_vector())]
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    await zhipu_module.zhipu_embedding.func(["hello"], api_key="test-key")

    assert call_thread_id["id"] != main_thread_id


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_complete_logs_and_repropagates_cancellation(monkeypatch):
    """Cancelling the outer await (e.g. an execution timeout) still has to
    propagate CancelledError, with a warning noting the SDK call keeps
    running in the background thread until it finishes on its own."""
    call_started = threading.Event()
    release_call = threading.Event()
    warnings_logged = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            call_started.set()
            release_call.wait(timeout=5)
            return _fake_chat_response(content="answer")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)
    monkeypatch.setattr(
        zhipu_module.logger, "warning", lambda msg: warnings_logged.append(msg)
    )

    task = asyncio.ensure_future(
        zhipu_module.zhipu_complete_if_cache(prompt="hello", api_key="test-key")
    )
    for _ in range(500):
        if call_started.is_set():
            break
        await asyncio.sleep(0.01)
    assert call_started.is_set()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    release_call.set()
    assert len(warnings_logged) == 1
    assert "cancelled while awaiting the SDK call" in warnings_logged[0]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_if_cache_structured_output_disables_cot(monkeypatch):
    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            return _fake_chat_response(
                content='{"answer":"ok"}',
                reasoning_content="this should not be included",
            )

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello",
        api_key="test-key",
        response_format={"type": "json_object"},
        enable_cot=True,
    )

    assert result == '{"answer":"ok"}'
    assert "<think>" not in result


def _hashing_kv(llm_model_name):
    return SimpleNamespace(global_config={"llm_model_name": llm_model_name})


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_kwargs, expected_model",
    [
        pytest.param({}, "glm-4-flashx", id="no-hashing-kv"),
        pytest.param({"hashing_kv": None}, "glm-4-flashx", id="hashing-kv-none"),
        pytest.param(
            {"hashing_kv": SimpleNamespace()}, "glm-4-flashx", id="no-global-config"
        ),
        pytest.param(
            {"hashing_kv": SimpleNamespace(global_config=None)},
            "glm-4-flashx",
            id="non-mapping-global-config",
        ),
        pytest.param(
            {"hashing_kv": SimpleNamespace(global_config={})},
            "glm-4-flashx",
            id="missing-llm-model-name",
        ),
        pytest.param({"hashing_kv": _hashing_kv(None)}, "glm-4-flashx", id="cfg-none"),
        pytest.param({"hashing_kv": _hashing_kv("")}, "glm-4-flashx", id="cfg-empty"),
        pytest.param(
            {"hashing_kv": _hashing_kv("   ")}, "glm-4-flashx", id="cfg-whitespace"
        ),
        pytest.param(
            {"hashing_kv": _hashing_kv("glm-4-plus")}, "glm-4-plus", id="cfg-set"
        ),
        pytest.param(
            {"hashing_kv": _hashing_kv(" glm-4-plus ")}, "glm-4-plus", id="cfg-padded"
        ),
        pytest.param(
            {"model": "glm-4-air", "hashing_kv": _hashing_kv("glm-4-plus")},
            "glm-4-air",
            id="explicit-wins",
        ),
        pytest.param(
            {"model": " glm-4-air ", "hashing_kv": _hashing_kv("glm-4-plus")},
            "glm-4-air",
            id="explicit-padded",
        ),
        pytest.param(
            {"model": None, "hashing_kv": _hashing_kv("glm-4-plus")},
            "glm-4-plus",
            id="explicit-none-falls-through",
        ),
        pytest.param(
            {"model": "", "hashing_kv": _hashing_kv("glm-4-plus")},
            "glm-4-plus",
            id="explicit-empty-falls-through",
        ),
        pytest.param(
            {"model": "  ", "hashing_kv": _hashing_kv("glm-4-plus")},
            "glm-4-plus",
            id="explicit-whitespace-falls-through",
        ),
        pytest.param({"model": ""}, "glm-4-flashx", id="explicit-empty-no-cfg"),
    ],
)
async def test_zhipu_complete_resolves_model_precedence(
    monkeypatch, call_kwargs, expected_model
):
    zhipu_module = _load_zhipu_module(monkeypatch, FakeClientBase)
    mock = AsyncMock(return_value="answer")
    monkeypatch.setattr(zhipu_module, "zhipu_complete_if_cache", mock)

    await zhipu_module.zhipu_complete("hello", **call_kwargs)

    mock.assert_awaited_once()
    forwarded = mock.await_args.kwargs
    assert forwarded["model"] == expected_model
    if "hashing_kv" in call_kwargs:
        # The retry budget reads hashing_kv off the call, so it must survive.
        assert forwarded["hashing_kv"] is call_kwargs["hashing_kv"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_complete_forwards_configured_model_and_strips_hashing_kv(
    monkeypatch,
):
    captured_calls = []

    class FakeClient(FakeClientBase):
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return _fake_chat_response(content="answer")

    zhipu_module = _load_zhipu_module(monkeypatch, FakeClient)

    result = await zhipu_module.zhipu_complete(
        prompt="hello",
        api_key="test-key",
        model=None,
        hashing_kv=_hashing_kv("glm-4-plus"),
    )

    assert result == "answer"
    assert len(captured_calls) == 1
    assert captured_calls[0]["model"] == "glm-4-plus"
    assert "hashing_kv" not in captured_calls[0]


_TRANSIENT_ERRORS = [
    pytest.param(lambda: FakeAPIStatusError(429), id="429-rate-limit"),
    pytest.param(lambda: FakeAPIStatusError(408), id="408-request-timeout"),
    pytest.param(lambda: FakeAPIStatusError(409), id="409-lock-timeout"),
    pytest.param(lambda: FakeAPIStatusError(500), id="500-internal"),
    pytest.param(lambda: FakeAPIConnectionError("Connection error."), id="conn"),
    # 503 takes the same ``>= 500`` branch as 500, and the SDK's timeout error
    # subclasses its connection error.
]

_PERMANENT_ERRORS = [
    pytest.param(lambda: FakeAPIStatusError(400), id="400-bad-request"),
    pytest.param(lambda: FakeZaiError("api_key not provided"), id="zai-error"),
    pytest.param(lambda: ValueError("not an SDK error"), id="foreign"),
]


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("make_error", _TRANSIENT_ERRORS)
async def test_zhipu_complete_retries_transient_zai_errors(monkeypatch, make_error):
    calls = []
    zhipu_module = _load_zhipu_module(
        monkeypatch, _failing_client([make_error()], calls)
    )
    _no_retry_wait(monkeypatch, zhipu_module)

    result = await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key"
    )

    assert result == "answer"
    assert len(calls) == 2


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("make_error", _PERMANENT_ERRORS)
async def test_zhipu_complete_fails_fast_on_permanent_errors(monkeypatch, make_error):
    calls = []
    error = make_error()
    zhipu_module = _load_zhipu_module(monkeypatch, _failing_client([error], calls))
    _no_retry_wait(monkeypatch, zhipu_module)

    with pytest.raises(type(error)):
        await zhipu_module.zhipu_complete_if_cache(prompt="hello", api_key="test-key")

    assert len(calls) == 1


def _zhipu_429(code=None, headers=None):
    """A 429 carrying Zhipu's business ``code`` in the documented envelope."""
    import httpx

    body = {"error": {"code": code, "message": "rate limited"}} if code else {}
    return FakeAPIStatusError(429, httpx.Response(429, json=body, headers=headers))


async def _complete(zhipu_module, timeout):
    # ``timeout`` plays LightRAG's LLM queue: ``default_llm_timeout`` is what
    # the queue was sized from.
    hashing_kv = SimpleNamespace(global_config={"default_llm_timeout": timeout})
    return await zhipu_module.zhipu_complete_if_cache(
        prompt="hello", api_key="test-key", hashing_kv=hashing_kv
    )


async def _embed(zhipu_module, timeout):
    # ``timeout`` binds the embedding timeout the queue was sized from.
    from lightrag.utils import bind_embedding_timeout

    return await bind_embedding_timeout(zhipu_module.zhipu_embedding.func, timeout)(
        ["hello"], api_key="test-key"
    )


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, timeout, make_error, expected_sleeps",
    [
        # 1302 (rate limit reached): the backoff doubles until the next wait
        # would overrun the queue's timeout. It used to stop at 4, 4.
        pytest.param(
            _complete, 30, lambda: _zhipu_429("1302"), [4, 8, 16], id="complete-1302"
        ),
        # The backoff stops doubling at 60 s within the 240 s default.
        pytest.param(
            _complete,
            None,
            lambda: _zhipu_429("1305"),
            [4, 8, 16, 32, 60, 60, 60],
            id="complete-1305-default-timeout",
        ),
        # A gateway 429 without Zhipu's envelope is a throttle too.
        pytest.param(
            _embed, None, lambda: _zhipu_429(), [4, 8, 16], id="embed-no-code"
        ),
        # A Retry-After longer than the backoff is waited out in full.
        pytest.param(
            _complete,
            30,
            lambda: _zhipu_429("1302", {"Retry-After": "20"}),
            [20],
            id="complete-retry-after",
        ),
        # An account in arrears does not clear within the window: it keeps
        # the transient schedule, as does every other non-429 error.
        pytest.param(
            _complete, 30, lambda: _zhipu_429("1113"), [4, 4], id="complete-1113"
        ),
        pytest.param(
            _embed, None, lambda: FakeAPIStatusError(503), [4, 4], id="embed-503"
        ),
    ],
)
async def test_zhipu_reraises_the_sdk_error_after_the_last_attempt(
    monkeypatch, call, timeout, make_error, expected_sleeps
):
    """A throughput 429 backs off 4, 8, 16, 32, 60 s, never sooner than the
    server's Retry-After, within the call's queue timeout (the shared schedule
    pinned in tests/llm/openai_impl/test_openai_permanent_rate_limit.py). Then
    the SDK's own error -- not a tenacity.RetryError -- reaches the caller."""
    calls, sleeps = [], []
    errors = [make_error() for _ in range(len(expected_sleeps) + 1)]
    zhipu_module = _load_zhipu_module(monkeypatch, _failing_client(errors, calls))

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(zhipu_module.zhipu_complete_if_cache.retry, "sleep", sleep)
    monkeypatch.setattr(zhipu_module.zhipu_embedding.func.retry, "sleep", sleep)

    with pytest.raises(FakeAPIStatusError) as exc_info:
        await call(zhipu_module, timeout)

    assert exc_info.value is errors[-1]
    assert sleeps == expected_sleeps
    assert len(calls) == len(expected_sleeps) + 1


@pytest.mark.offline
@pytest.mark.asyncio
# The full table runs on zhipu_complete; embedding shares the predicate, so it
# keeps one case per path into it: a retryable status and a connection error.
@pytest.mark.parametrize(
    "make_error", [p for p in _TRANSIENT_ERRORS if p.id in ("429-rate-limit", "conn")]
)
async def test_zhipu_embedding_retries_transient_zai_errors(monkeypatch, make_error):
    calls = []
    zhipu_module = _load_zhipu_module(
        monkeypatch, _failing_client([make_error()], calls)
    )
    _no_retry_wait(monkeypatch, zhipu_module)

    result = await zhipu_module.zhipu_embedding.func(["hello"], api_key="test-key")

    assert result.shape == (1, 1024)
    assert len(calls) == 2


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_embedding_wraps_permanent_errors_without_retrying(monkeypatch):
    calls = []
    error = FakeAPIStatusError(400)
    zhipu_module = _load_zhipu_module(monkeypatch, _failing_client([error], calls))
    _no_retry_wait(monkeypatch, zhipu_module)

    with pytest.raises(Exception, match="Error calling ChatGLM Embedding API") as exc:
        await zhipu_module.zhipu_embedding.func(["hello"], api_key="test-key")

    assert exc.value.__cause__ is error
    assert len(calls) == 1


@pytest.mark.offline
@pytest.mark.asyncio
async def test_zhipu_client_disables_the_sdk_retry_loop(monkeypatch):
    calls, client_kwargs = [], []
    zhipu_module = _load_zhipu_module(
        monkeypatch, _failing_client([], calls, client_kwargs)
    )

    await zhipu_module.zhipu_complete_if_cache(prompt="hello", api_key="test-key")
    await zhipu_module.zhipu_embedding.func(["hello"], api_key="test-key")

    assert [kwargs.get("max_retries") for kwargs in client_kwargs] == [0, 0]


@pytest.mark.offline
def test_retry_predicate_matches_real_zai_error_classes(monkeypatch):
    """Pin the predicate to the real zai-sdk classes and their private import path."""
    errors = pytest.importorskip("zai.core._errors")
    httpx = pytest.importorskip("httpx")
    monkeypatch.delitem(sys.modules, "lightrag.llm.zhipu", raising=False)
    zhipu_module = importlib.import_module("lightrag.llm.zhipu")
    request = httpx.Request("POST", "https://open.bigmodel.cn/api/paas/v4/x")

    def status_error(cls, code):
        response = httpx.Response(code, request=request)
        return cls(message=f"Error code: {code}", response=response)

    retryable = [
        errors.APITimeoutError(request=request),
        errors.APIConnectionError(request=request),
        status_error(errors.APIReachLimitError, 429),
        status_error(errors.APIInternalError, 500),
        status_error(errors.APIServerFlowExceedError, 503),
        status_error(errors.APIStatusError, 502),
        status_error(errors.APIStatusError, 408),
        status_error(errors.APIStatusError, 409),
    ]
    permanent = [
        status_error(errors.APIRequestFailedError, 400),
        status_error(errors.APIAuthenticationError, 401),
        status_error(errors.APIStatusError, 404),
        errors.ZaiError("api_key not provided"),
    ]

    assert [zhipu_module._is_retryable_zhipu_error(e) for e in retryable] == [
        True
    ] * len(retryable)
    assert [zhipu_module._is_retryable_zhipu_error(e) for e in permanent] == [
        False
    ] * len(permanent)

    # The throughput classification reads the business code off the real
    # error's response: 1302 waits out the window, 1113 (arrears) does not.
    def reach_limit(code):
        response = httpx.Response(
            429, json={"error": {"code": code, "message": "x"}}, request=request
        )
        return errors.APIReachLimitError(message="Error code: 429", response=response)

    assert {
        code: zhipu_module._is_zhipu_rate_limit_error(reach_limit(code))
        for code in ("1302", "1113")
    } == {"1302": True, "1113": False}
