import asyncio
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.utils import is_truncated_response


class _FakeGeminiAPIError(Exception):
    """Stand-in for google.genai.errors.APIError."""

    def __init__(self, code, details=None):
        self.code = code
        self.details = details
        super().__init__(f"fake gemini api error {code}")


class _FakeGeminiClientError(_FakeGeminiAPIError):
    """Stand-in for google.genai.errors.ClientError (4xx)."""


class _FakeGeminiServerError(_FakeGeminiAPIError):
    """Stand-in for google.genai.errors.ServerError (5xx)."""


class _FakeOutcome:
    """Stand-in for tenacity's Future outcome: a failed call carrying exc."""

    failed = True

    def __init__(self, exc):
        self._exc = exc

    def exception(self):
        return self._exc


class _FakeRetryState:
    """Minimal tenacity RetryCallState double: just enough for retry_base."""

    def __init__(self, exc):
        self.outcome = _FakeOutcome(exc)


def _load_gemini_module(monkeypatch, request, finish_reasons=()):
    """Fresh-import ``lightrag.llm.gemini`` against stubbed google SDKs.

    ``finish_reasons`` adds members to the fake ``FinishReason`` namespace
    (string sentinels standing in for the SDK enum members).
    """
    fake_pm = SimpleNamespace(
        is_installed=lambda name: True,
        install=lambda name: None,
    )

    class FakeGenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeHttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_types = SimpleNamespace(
        GenerateContentConfig=FakeGenerateContentConfig,
        HttpOptions=FakeHttpOptions,
        # gemini.py compares candidates[0].finish_reason against this enum on
        # the non-streaming path (truncation marker); string sentinels stand in
        # for the real google.genai enum members.
        FinishReason=SimpleNamespace(
            MAX_TOKENS="MAX_TOKENS", STOP="STOP", **{m: m for m in finish_reasons}
        ),
    )
    fake_genai_errors = SimpleNamespace(
        APIError=_FakeGeminiAPIError,
        ClientError=_FakeGeminiClientError,
        ServerError=_FakeGeminiServerError,
    )
    fake_genai = SimpleNamespace(
        Client=lambda **kwargs: SimpleNamespace(kwargs=kwargs),
        errors=fake_genai_errors,
    )
    fake_google_module = ModuleType("google")
    fake_google_module.genai = fake_genai
    fake_api_exceptions = SimpleNamespace(
        InternalServerError=type("InternalServerError", (Exception,), {}),
        ServiceUnavailable=type("ServiceUnavailable", (Exception,), {}),
        ResourceExhausted=type("ResourceExhausted", (Exception,), {}),
        GatewayTimeout=type("GatewayTimeout", (Exception,), {}),
        BadGateway=type("BadGateway", (Exception,), {}),
        DeadlineExceeded=type("DeadlineExceeded", (Exception,), {}),
        Aborted=type("Aborted", (Exception,), {}),
        Unknown=type("Unknown", (Exception,), {}),
    )
    fake_google_api_core = ModuleType("google.api_core")
    fake_google_api_core.exceptions = fake_api_exceptions

    monkeypatch.setitem(sys.modules, "pipmaster", fake_pm)
    monkeypatch.setitem(sys.modules, "google", fake_google_module)
    monkeypatch.setitem(
        sys.modules,
        "google.genai",
        SimpleNamespace(types=fake_types, errors=fake_genai_errors),
    )
    monkeypatch.setitem(sys.modules, "google.api_core", fake_google_api_core)
    monkeypatch.setitem(sys.modules, "google.api_core.exceptions", fake_api_exceptions)

    # Force a fresh import of lightrag.llm.gemini against the fakes above,
    # and restore the original module (or absence) on teardown — otherwise
    # subsequent tests (e.g. tests/llm/test_asymmetric_embedding.py) inherit
    # this stubbed `genai.types` namespace and break with AttributeError on
    # types.EmbedContentConfig. Note: clearing sys.modules alone is not
    # enough — Python also caches the submodule as an attribute on the parent
    # package, and `from lightrag.llm import gemini` resolves via that
    # attribute. Both pointers must be cleared.
    parent = sys.modules.get("lightrag.llm")
    original_gemini = sys.modules.get("lightrag.llm.gemini")
    original_parent_attr = getattr(parent, "gemini", None) if parent else None
    sys.modules.pop("lightrag.llm.gemini", None)
    if parent is not None and hasattr(parent, "gemini"):
        delattr(parent, "gemini")

    def _restore_gemini():
        if original_gemini is not None:
            sys.modules["lightrag.llm.gemini"] = original_gemini
        else:
            sys.modules.pop("lightrag.llm.gemini", None)
        if parent is not None:
            if original_parent_attr is not None:
                parent.gemini = original_parent_attr
            elif hasattr(parent, "gemini"):
                delattr(parent, "gemini")

    request.addfinalizer(_restore_gemini)

    return importlib.import_module("lightrag.llm.gemini")


def _make_fake_gemini_response(
    regular_text="", thought_text="", finish_reason=None, block_reason=None, total=3
):
    """A fake GenerateContentResponse.

    ``block_reason`` models an input-side block: candidates are then absent
    (None), as the SDK returns them, and prompt_feedback carries the reason.
    ``total`` sets the usage total (prompt 1, candidates ``total - 1``).
    """
    # A list models one candidate whose text arrives split over several parts
    parts = []
    for text, thought in ((thought_text, True), (regular_text, False)):
        for piece in [text] if isinstance(text, str) else text:
            if piece:
                parts.append(SimpleNamespace(text=piece, thought=thought))

    if block_reason is not None:
        candidates = None
    else:
        candidates = [
            SimpleNamespace(
                content=SimpleNamespace(parts=parts),
                finish_reason=finish_reason,
            ),
        ]
    return SimpleNamespace(
        candidates=candidates,
        prompt_feedback=SimpleNamespace(block_reason=block_reason),
        usage_metadata=SimpleNamespace(
            prompt_token_count=1,
            candidates_token_count=total - 1,
            total_token_count=total,
        ),
    )


_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


@pytest.mark.offline
@pytest.mark.parametrize(
    "response_format",
    [
        pytest.param(_ANSWER_SCHEMA, id="bare-schema"),
        pytest.param(
            {
                "type": "json_schema",
                "json_schema": {"name": "answer_payload", "schema": _ANSWER_SCHEMA},
            },
            id="openai-json-schema-wrapper",
        ),
    ],
)
def test_gemini_maps_schema_response_format_to_response_json_schema(
    monkeypatch, request, response_format
):
    gemini_module = _load_gemini_module(monkeypatch, request)

    config = gemini_module._build_generation_config(
        base_config=None,
        system_prompt=None,
        response_format=response_format,
    )

    assert config.kwargs["response_mime_type"] == "application/json"
    assert config.kwargs["response_json_schema"] == _ANSWER_SCHEMA
    assert "response_schema" not in config.kwargs


@pytest.mark.offline
def test_gemini_safety_settings_mapping_is_converted_to_sdk_list_shape(
    monkeypatch, request
):
    """GeminiLLMOptions documents safety_settings as a JSON object (a plain
    {category: threshold} mapping) and the server forwards that mapping into
    generation_config unchanged. google.genai.types.GenerateContentConfig
    requires safety_settings to be a list of {category, threshold} entries
    and rejects a bare mapping outright, so every completion call made with
    this documented option crashed before a request was ever sent."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    config = gemini_module._build_generation_config(
        base_config={
            "safety_settings": {
                "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
                "HARM_CATEGORY_HATE_SPEECH": "BLOCK_ONLY_HIGH",
            }
        },
        system_prompt=None,
        response_format=None,
    )

    assert config.kwargs["safety_settings"] == [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
    ]


@pytest.mark.offline
def test_gemini_safety_settings_list_shape_passes_through_unchanged(
    monkeypatch, request
):
    """A caller already passing the SDK's native list shape must not be
    altered by the dict-to-list normalization."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    native_shape = [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]
    config = gemini_module._build_generation_config(
        base_config={"safety_settings": native_shape},
        system_prompt=None,
        response_format=None,
    )

    assert config.kwargs["safety_settings"] == native_shape


@pytest.mark.offline
def test_gemini_safety_settings_single_sdk_entry_is_wrapped_not_unpacked(
    monkeypatch, request
):
    """A single SDK entry written as a dict must become a one-item list.
    Read as a category-to-threshold mapping it would turn into the bogus
    categories "category" and "threshold", which the SDK only warns about,
    so the misconfiguration would reach the API instead of failing here."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    entry = {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}
    config = gemini_module._build_generation_config(
        base_config={"safety_settings": entry},
        system_prompt=None,
        response_format=None,
    )

    assert config.kwargs["safety_settings"] == [entry]


@pytest.mark.offline
def test_gemini_rejects_typed_response_format(monkeypatch, request):
    gemini_module = _load_gemini_module(monkeypatch, request)

    class FakeSchemaModel:
        """A class object where Gemini expects a dict schema (typed/Pydantic)."""

    with pytest.raises(TypeError, match="typed/Pydantic"):
        gemini_module._validate_gemini_response_format(FakeSchemaModel)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("base_url", "expected_http_options"),
    [
        pytest.param(
            "https://generativelanguage.googleapis.com",
            {"timeout": 1234},
            id="default-service-root-is-not-a-custom-base-url",
        ),
        pytest.param(
            "https://proxy.example.com",
            {"base_url": "https://proxy.example.com", "timeout": 1234},
            id="custom-base-url-is-preserved",
        ),
    ],
)
def test_gemini_client_http_options(
    monkeypatch, request, base_url, expected_http_options
):
    gemini_module = _load_gemini_module(monkeypatch, request)
    gemini_module._get_gemini_client.cache_clear()
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)

    client = gemini_module._get_gemini_client("test-key", base_url, 1234)

    assert client.kwargs["api_key"] == "test-key"
    assert client.kwargs["http_options"].kwargs == expected_http_options


@pytest.mark.offline
@pytest.mark.parametrize("value", ["true", "True", "1"])
def test_gemini_vertexai_env_is_parsed_like_the_sdk(monkeypatch, request, value):
    """google-genai enables Vertex AI for "true" or "1", so LightRAG must too.

    Otherwise "1" is read as AI Studio mode: an API key is demanded, and the
    client built with it is switched to Vertex AI by the SDK anyway.
    """
    gemini_module = _load_gemini_module(monkeypatch, request)
    gemini_module._get_gemini_client.cache_clear()
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", value)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    monkeypatch.delenv("LLM_BINDING_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    key = gemini_module._ensure_api_key(None)
    client = gemini_module._get_gemini_client(key, None)

    assert key == ""
    assert client.kwargs["vertexai"] is True
    assert client.kwargs["project"] == "test-project"
    assert "api_key" not in client.kwargs


@pytest.mark.offline
@pytest.mark.parametrize("value", ["false", "0", ""])
def test_gemini_vertexai_env_off_uses_api_key(monkeypatch, request, value):
    gemini_module = _load_gemini_module(monkeypatch, request)
    gemini_module._get_gemini_client.cache_clear()
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", value)
    # A cross-provider Gemini embedding: LLM_BINDING_API_KEY is the OpenAI
    # key and must not win over the Gemini key.
    monkeypatch.setenv("LLM_BINDING_API_KEY", "sk-other-provider")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-key")

    client = gemini_module._get_gemini_client("test-key", None)

    assert client.kwargs["api_key"] == "test-key"
    assert client.kwargs["vertexai"] is False
    assert gemini_module._ensure_api_key("") == "gemini-env-key"
    assert gemini_module._ensure_api_key("explicit-key") == "explicit-key"


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "trailing_usage_only", "truncated"),
    [
        pytest.param("STOP", False, False, id="stop"),
        # Real Gemini streams often emit finish_reason=MAX_TOKENS on the final
        # content chunk followed by a usage-only chunk with candidates=None;
        # the trailing chunk must update usage without clearing the marker.
        pytest.param("MAX_TOKENS", True, True, id="max-tokens-trailing-usage"),
    ],
)
async def test_gemini_streaming_structured_output_disables_cot(
    monkeypatch, request, finish_reason, trailing_usage_only, truncated
):
    gemini_module = _load_gemini_module(monkeypatch, request)

    content_chunk = _make_fake_gemini_response(
        regular_text='{"answer":"ok"}',
        thought_text="this should not be included",
        finish_reason=finish_reason,
    )
    content_chunk.usage_metadata.cached_content_token_count = 5
    stream_chunks = [content_chunk]
    expected_total = 3
    if trailing_usage_only:
        usage_chunk = SimpleNamespace(
            candidates=None,
            prompt_feedback=SimpleNamespace(block_reason=None),
            usage_metadata=SimpleNamespace(
                prompt_token_count=1,
                candidates_token_count=6,
                total_token_count=7,
                cached_content_token_count=5,
            ),
        )
        stream_chunks.append(usage_chunk)
        expected_total = 7

    async def _chunk_stream():
        for item in stream_chunks:
            yield item

    async def _fake_generate_content_stream(**kwargs):
        return _chunk_stream()

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=_fake_generate_content_stream
            )
        )
    )

    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)
    recorded: list[dict] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model",
        prompt="hello",
        stream=True,
        enable_cot=True,
        response_format={"type": "json_object"},
        api_key="test-key",
        token_tracker=tracker,
    )
    chunks = [chunk async for chunk in stream]

    assert chunks == (['{"answer":"ok"}', ""] if truncated else ['{"answer":"ok"}'])
    assert is_truncated_response(chunks[-1]) is truncated
    assert not any(is_truncated_response(chunk) for chunk in chunks[:-1])
    # The streamed usage reaches the tracker, cached prompt tokens included.
    assert recorded == [
        {
            "prompt_tokens": 1,
            "completion_tokens": expected_total - 1,
            "total_tokens": expected_total,
            "cached_prompt_tokens": 5,
        }
    ]


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("responses", "expected_chunks", "truncated"),
    [
        pytest.param(
            [
                # One chunk whose thought text is split over two parts,
                # joined as-is
                _make_fake_gemini_response(thought_text=["think ", r"\ud83d"]),
                _make_fake_gemini_response(thought_text=r"\ude00 \u4f"),
                _make_fake_gemini_response(regular_text=r"ans\u00"),
                _make_fake_gemini_response(
                    regular_text=r"41 \u4f", finish_reason="STOP"
                ),
            ],
            [
                "<think>",
                "think ",
                "😀 ",
                r"\u4f",
                "</think>",
                "ans",
                "A ",
                r"\u4f",
            ],
            False,
            id="thought-then-answer-stop",
        ),
        # When MAX_TOKENS cuts off a COT stream mid-thought, the pending escape
        # tail and closing </think> tag must precede the truncation marker.
        pytest.param(
            [
                _make_fake_gemini_response(
                    thought_text=r"think \u4f", finish_reason="MAX_TOKENS"
                ),
            ],
            ["<think>", "think ", r"\u4f", "</think>", ""],
            True,
            id="thought-only-max-tokens",
        ),
        # A chunk carrying both thought and answer parts emits its thought
        # before </think> closes the section, as the non-streaming path does.
        pytest.param(
            [
                _make_fake_gemini_response(
                    thought_text="Plan.", regular_text="Answer.", finish_reason="STOP"
                ),
            ],
            ["<think>", "Plan.", "</think>", "Answer."],
            False,
            id="first-chunk-thought-and-answer",
        ),
        # The thought's surrogate escape is split across the chunk that also
        # carries the answer: the thought is fed before </think> closes it.
        pytest.param(
            [
                _make_fake_gemini_response(thought_text=r"Step 1 \ud83d"),
                _make_fake_gemini_response(
                    thought_text=r"\ude00 Step 2.",
                    regular_text="Answer.",
                    finish_reason="STOP",
                ),
            ],
            ["<think>", "Step 1 ", "😀 Step 2.", "</think>", "Answer."],
            False,
            id="transition-chunk-thought-and-answer",
        ),
        # A thought arriving after the answer began is dropped, not wrapped in
        # a stray <think> section.
        pytest.param(
            [
                _make_fake_gemini_response(regular_text="Answer A. "),
                _make_fake_gemini_response(
                    thought_text="late thought",
                    regular_text="Answer B.",
                    finish_reason="STOP",
                ),
            ],
            ["Answer A. ", "Answer B."],
            False,
            id="late-thought-after-answer",
        ),
    ],
)
async def test_gemini_streaming_cot_chunk_sequence(
    monkeypatch, request, responses, expected_chunks, truncated
):
    # Thoughts and answer are two texts; the thought's open escape is flushed
    # before </think>, the answer's at the end of the stream. Within one chunk
    # the thought is emitted before the answer closes the COT section.
    gemini_module = _load_gemini_module(monkeypatch, request)

    async def _chunks():
        for response in responses:
            yield response

    async def _fake_generate_content_stream(**kwargs):
        return _chunks()

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=_fake_generate_content_stream
            )
        )
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model",
        prompt="hello",
        stream=True,
        enable_cot=True,
        api_key="test-key",
    )

    chunks = [chunk async for chunk in stream]
    assert chunks == expected_chunks
    assert is_truncated_response(chunks[-1]) is truncated
    assert not any(is_truncated_response(chunk) for chunk in chunks[:-1])


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "persistent-first-error",
        "transient-first-error",
        "error-after-first-chunk",
        "empty-stream",
    ],
)
async def test_gemini_stream_retries_only_before_first_chunk(
    monkeypatch, request, case
):
    """A lazy SDK stream is retryable only before its first chunk.

    The persistent case also pins the exhausted-retry contract shared with the
    non-streaming path: three attempts, then the SDK's own error, never
    ``tenacity.RetryError``.
    """
    from tenacity import wait_none

    gemini_module = _load_gemini_module(monkeypatch, request)
    monkeypatch.setattr(
        gemini_module.gemini_complete_if_cache.retry, "wait", wait_none()
    )

    first = _make_fake_gemini_response(regular_text="first")
    second = _make_fake_gemini_response(regular_text=" second")
    error = _FakeGeminiServerError(503)
    plans = {
        "persistent-first-error": [[error], [error], [error]],
        "transient-first-error": [[error], [first, second]],
        "error-after-first-chunk": [[first, error]],
        "empty-stream": [[]],
    }[case]
    attempts = 0

    async def _lazy_stream(plan):
        for item in plan:
            if isinstance(item, BaseException):
                raise item
            yield item

    async def _fake_generate_content_stream(**kwargs):
        nonlocal attempts
        plan = plans[attempts]
        attempts += 1
        return _lazy_stream(plan)

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=_fake_generate_content_stream
            )
        )
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    chunks = []
    if case in {"persistent-first-error", "error-after-first-chunk"}:
        with pytest.raises(_FakeGeminiServerError, match="503"):
            stream = await gemini_module.gemini_complete_if_cache(
                model="gemini-model", prompt="hi", stream=True, api_key="test-key"
            )
            async for chunk in stream:
                chunks.append(chunk)
    else:
        stream = await gemini_module.gemini_complete_if_cache(
            model="gemini-model", prompt="hi", stream=True, api_key="test-key"
        )
        chunks = [chunk async for chunk in stream]

    expected = {
        "persistent-first-error": (3, []),
        "transient-first-error": (2, ["first", " second"]),
        "error-after-first-chunk": (1, ["first"]),
        "empty-stream": (1, []),
    }[case]
    assert (attempts, chunks) == expected


def _make_nonstreaming_client(fake_response):
    """Fake client whose generate_content returns ``fake_response``; every
    request is logged in ``client.calls`` so a test can count attempts."""
    calls = []

    async def _fake_generate_content(**kwargs):
        calls.append(kwargs)
        return fake_response

    return SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=_fake_generate_content)
        ),
        calls=calls,
    )


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported", "expected_extra"),
    [
        pytest.param(None, {"total_tokens": 1}, id="missing-counts"),
        pytest.param(
            0, {"total_tokens": 0, "cached_prompt_tokens": 0}, id="zero-counts"
        ),
    ],
)
async def test_gemini_returns_text_with_partial_token_counts(
    monkeypatch, request, reported, expected_extra
):
    """google-genai usage counts may be None; the tracker must get ints.

    A reported zero, total or cached, is kept; a missing total is summed and a
    missing cached count is left out, as in the OpenAI binding. A plain
    recording tracker stands in for ``TokenTracker``: the binding accepts any
    object with ``add_usage(dict)``, and ``TokenTracker`` drops a None cached
    count itself, so only the raw dict shows what the binding sent.
    """
    gemini_module = _load_gemini_module(monkeypatch, request)
    response = _make_fake_gemini_response(regular_text="answer", finish_reason="STOP")
    response.usage_metadata.candidates_token_count = None
    response.usage_metadata.total_token_count = reported
    response.usage_metadata.cached_content_token_count = reported
    fake_client = _make_nonstreaming_client(response)
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)
    recorded: list[dict] = []
    tracker = SimpleNamespace(add_usage=recorded.append)

    result = await gemini_module.gemini_complete_if_cache(
        model="gemini-model",
        prompt="Question",
        api_key="test-key",
        token_tracker=tracker,
    )

    assert result == "answer"
    assert recorded == [{"prompt_tokens": 1, "completion_tokens": 0, **expected_extra}]


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "raw_json", "truncated", "second_finish_reason"),
    [
        pytest.param(
            "MAX_TOKENS", '{"entities":[{"name":"Ali', True, None, id="max-tokens"
        ),
        # One candidate's text parts are pieces of one answer: no separator
        pytest.param(
            "STOP",
            ['{"entities":[{"name":"Al', 'i"}]}'],
            False,
            None,
            id="stop-json-split-across-parts",
        ),
        # The text of every candidate is joined, so a later candidate cut off
        # by the token limit truncates the result too.
        pytest.param(
            "STOP",
            '{"entities":[]}',
            True,
            "MAX_TOKENS",
            id="second-candidate-max-tokens",
        ),
    ],
)
async def test_gemini_finish_reason_sets_truncation_marker(
    monkeypatch, request, finish_reason, raw_json, truncated, second_finish_reason
):
    """MAX_TOKENS truncation is returned for salvage but flagged uncacheable."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    response = _make_fake_gemini_response(
        regular_text=raw_json, finish_reason=finish_reason
    )
    if second_finish_reason is not None:
        response.candidates.append(
            SimpleNamespace(
                content=SimpleNamespace(parts=[]), finish_reason=second_finish_reason
            )
        )
    fake_client = _make_nonstreaming_client(response)
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    result = await gemini_module.gemini_complete_if_cache(
        model="gemini-model",
        prompt="Extract entities",
        api_key="test-key",
    )

    assert result == "".join(raw_json)
    assert is_truncated_response(result) is truncated


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_separate_candidates_stay_on_separate_lines(monkeypatch, request):
    """Only the parts of one candidate are joined as-is; candidates are separate answers."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    response = _make_fake_gemini_response(finish_reason="STOP")
    response.candidates = [
        SimpleNamespace(
            content=SimpleNamespace(parts=[SimpleNamespace(text=text, thought=False)]),
            finish_reason="STOP",
        )
        for text in ("first", "second")
    ]
    fake_client = _make_nonstreaming_client(response)
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    result = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="Question", api_key="test-key"
    )

    assert result == "first\nsecond"


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_thinking_only_max_tokens_response_raises(monkeypatch, request):
    """The #3597 shape on Gemini: the whole budget went to the thought trace.

    ``final_text`` is non-empty at the pre-strip check (it is
    ``<think>...</think>``), so only a check AFTER ``remove_think_tags`` sees
    that nothing usable came back. It used to be returned as an empty —
    truncation-flagged — success.

    The usage is still recorded: the raise used to precede the token
    accounting, so the request that spent its whole output budget on
    reasoning was the one missing from usage reporting (Codex review on
    PR #3607). Such a request's output is almost all thinking, which Gemini
    reports in ``thoughts_token_count`` outside ``candidates_token_count`` and
    bills as output, so both count as completion tokens, also in a computed
    total.
    """
    from lightrag.exceptions import EmptyTruncatedResponseError

    gemini_module = _load_gemini_module(monkeypatch, request)

    calls = {"n": 0}
    fake_response = _make_fake_gemini_response(
        thought_text="let me carefully consider the entities",
        finish_reason="MAX_TOKENS",
    )
    fake_response.usage_metadata.thoughts_token_count = 300
    fake_response.usage_metadata.total_token_count = None

    async def _counting_generate_content(**kwargs):
        calls["n"] += 1
        return fake_response

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=_counting_generate_content)
        )
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)
    tracked: list[dict] = []
    tracker = SimpleNamespace(add_usage=tracked.append)

    # DECORATED call, deliberately: token-limit exhaustion is deterministic,
    # so it must escape the retry predicate and fail after ONE request —
    # retrying re-buys the same full-budget generation to fail identically
    # (Codex review on PR #3607).
    with pytest.raises(EmptyTruncatedResponseError) as excinfo:
        await gemini_module.gemini_complete_if_cache(
            model="gemini-model",
            prompt="Extract entities",
            api_key="test-key",
            enable_cot=True,
            token_tracker=tracker,
        )

    assert calls["n"] == 1, "a deterministic token-limit failure must not retry"
    assert tracked == [
        {"prompt_tokens": 1, "completion_tokens": 302, "total_tokens": 303}
    ], "the exhausted request's tokens vanished from usage accounting"
    message = str(excinfo.value)
    assert "Received empty content from Gemini API" in message
    assert "finish_reason=MAX_TOKENS" in message
    assert "budget consumed by reasoning" in message
    assert "GEMINI_LLM_MAX_OUTPUT_TOKENS" in message


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_no_content_at_all_names_the_token_limit(monkeypatch, request):
    """The pre-existing empty-response raise now says WHY it was empty."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    fake_client = _make_nonstreaming_client(
        _make_fake_gemini_response(finish_reason="MAX_TOKENS")
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    from lightrag.exceptions import EmptyTruncatedResponseError

    with pytest.raises(EmptyTruncatedResponseError) as excinfo:
        await gemini_module.gemini_complete_if_cache(
            model="gemini-model",
            prompt="Extract entities",
            api_key="test-key",
        )

    message = str(excinfo.value)
    assert "finish_reason=MAX_TOKENS" in message
    assert "candidates_token_count=2" in message
    assert "GEMINI_LLM_MAX_OUTPUT_TOKENS" in message


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_non_length_empty_response_stays_retryable(monkeypatch, request):
    """The split's other half: an empty response that ended normally is a
    sampling artifact a fresh attempt can fix, so it must keep raising the
    retryable type — NOT the fail-fast one."""
    from lightrag.exceptions import EmptyTruncatedResponseError

    gemini_module = _load_gemini_module(monkeypatch, request)

    fake_client = _make_nonstreaming_client(
        _make_fake_gemini_response(finish_reason="STOP")
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    # __wrapped__ to skip the retry loop's real backoff sleeps.
    with pytest.raises(gemini_module.InvalidResponseError) as excinfo:
        await gemini_module.gemini_complete_if_cache.__wrapped__(
            model="gemini-model",
            prompt="Extract entities",
            api_key="test-key",
        )

    assert not isinstance(excinfo.value, EmptyTruncatedResponseError)
    assert "model produced no output" in str(excinfo.value)


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("enable_cot", [True, False])
async def test_gemini_thinking_only_stop_response_stays_retryable(
    monkeypatch, request, enable_cot
):
    """A reasoning-only response that ended normally raises the retryable
    type with enable_cot=True, exactly as it does with enable_cot=False: the
    <think> wrapper must not turn it into an empty "answer" that skips the
    retry (and that the query path would return as the result)."""
    from lightrag.exceptions import EmptyTruncatedResponseError

    gemini_module = _load_gemini_module(monkeypatch, request)

    fake_client = _make_nonstreaming_client(
        _make_fake_gemini_response(thought_text="thinking", finish_reason="STOP")
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    # __wrapped__ to skip the retry loop's real backoff sleeps.
    with pytest.raises(gemini_module.InvalidResponseError) as excinfo:
        await gemini_module.gemini_complete_if_cache.__wrapped__(
            model="gemini-model",
            prompt="Extract entities",
            api_key="test-key",
            enable_cot=enable_cot,
        )

    assert not isinstance(excinfo.value, EmptyTruncatedResponseError)
    assert "model returned reasoning-only output" in str(excinfo.value)


def _make_capturing_client(fake_response):
    captured: dict = {}

    async def _fake_generate_content(**kwargs):
        captured.update(kwargs)
        return fake_response

    client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=_fake_generate_content)
        )
    )
    return client, captured


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("generation_kwargs", "expected_max_output_tokens"),
    [
        pytest.param({"max_tokens": 37}, 37, id="generic-limit-maps-to-native-field"),
        pytest.param(
            {"max_tokens": 37, "generation_config": {"temperature": 0.2}},
            37,
            id="generic-limit-preserves-other-generation-config",
        ),
        pytest.param(
            {"generation_config": {"max_output_tokens": 41}},
            41,
            id="native-limit-is-preserved",
        ),
        pytest.param(
            {"max_tokens": 37, "generation_config": {"max_output_tokens": 41}},
            41,
            id="native-limit-takes-precedence",
        ),
    ],
)
async def test_gemini_max_tokens_alias_precedence(
    monkeypatch, request, generation_kwargs, expected_max_output_tokens
):
    """LightRAG's generic max_tokens kwarg reaches Gemini's native config field."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    fake_client, captured = _make_capturing_client(
        _make_fake_gemini_response(regular_text="ok")
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hi", api_key="test-key", **generation_kwargs
    )

    assert captured["config"].kwargs.get("max_output_tokens") == (
        expected_max_output_tokens
    )
    if "temperature" in generation_kwargs.get("generation_config", {}):
        assert captured["config"].kwargs.get("temperature") == generation_kwargs[
            "generation_config"
        ].get("temperature")


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_no_max_tokens_builds_no_config(monkeypatch, request):
    """Absent both the generic and native knobs, no config object is sent at all."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    fake_client, captured = _make_capturing_client(
        _make_fake_gemini_response(regular_text="ok")
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hi", api_key="test-key"
    )

    assert "config" not in captured


@pytest.mark.offline
def test_gemini_complete_retry_predicate_matches_native_genai_errors(
    monkeypatch, request
):
    """google-genai raises its own errors.ServerError/ClientError -- never
    google.api_core.exceptions, which this SDK's request path never touches.
    A predicate built only from google.api_core.exceptions types never
    matches a real transient failure, so a 503 gets zero retries instead of
    the intended three."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    def _would_retry(exc):
        return gemini_module.gemini_complete_if_cache.retry.retry(_FakeRetryState(exc))

    # A transient 5xx from the real SDK must be retried.
    assert _would_retry(_FakeGeminiServerError(503)) is True
    # 429 rate-limiting surfaces as a ClientError (4xx) in this SDK's
    # scheme rather than a distinct "resource exhausted" type, but it is
    # still transient and worth a fresh attempt.
    assert _would_retry(_FakeGeminiClientError(429)) is True
    # An ordinary 4xx (bad request, bad auth) must NOT be retried.
    assert _would_retry(_FakeGeminiClientError(400)) is False


@pytest.mark.offline
def test_gemini_embed_retry_predicate_matches_native_genai_server_error(
    monkeypatch, request
):
    """Same misclassification as the completion path, in gemini_embed's
    own retry decorator."""
    gemini_module = _load_gemini_module(monkeypatch, request)

    would_retry = gemini_module.gemini_embed.func.retry.retry(
        _FakeRetryState(_FakeGeminiServerError(503))
    )

    assert would_retry is True


def _gemini_429_body(*quota_ids, retry_delay=None):
    """A 429 RESOURCE_EXHAUSTED body as the Gemini API sends it."""
    details = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": quota_id} for quota_id in quota_ids],
        }
    ]
    if retry_delay is not None:
        details.append(
            {
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": retry_delay,
            }
        )
    return {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": details}}


def _gemini_429(*quota_ids, retry_delay=None):
    return _FakeGeminiClientError(
        429, _gemini_429_body(*quota_ids, retry_delay=retry_delay)
    )


_PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
_PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"


async def _gemini_embed(gemini_module, timeout):
    # ``timeout`` binds the embedding timeout the queue was sized from.
    from lightrag.utils import bind_embedding_timeout

    return await bind_embedding_timeout(gemini_module.gemini_embed.func, timeout)(
        ["hello"], api_key="test-key"
    )


async def _gemini_complete(gemini_module, timeout):
    # ``timeout`` plays LightRAG's LLM queue: ``default_llm_timeout`` is what
    # the queue was sized from.
    hashing_kv = SimpleNamespace(global_config={"default_llm_timeout": timeout})
    return await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hi", api_key="test-key", hashing_kv=hashing_kv
    )


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, timeout, make_error, expected_sleeps",
    [
        # A per-minute throttle: the backoff doubles until the next wait would
        # overrun the 30 s default embedding timeout. It used to stop at 4, 4.
        pytest.param(
            _gemini_embed,
            None,
            lambda: _gemini_429(_PER_MINUTE),
            [4, 8, 16],
            id="embed-per-minute",
        ),
        # RetryInfo longer than the backoff is waited out, within the queue's
        # timeout.
        pytest.param(
            _gemini_complete,
            90,
            lambda: _gemini_429(_PER_MINUTE, retry_delay="37.5s"),
            [37.5, 37.5],
            id="complete-retry-info",
        ),
        # Without QuotaFailure details (Vertex AI) a 429 is a throttle.
        pytest.param(
            _gemini_complete,
            30,
            lambda: _FakeGeminiClientError(429),
            [4, 8, 16],
            id="complete-no-details",
        ),
        # A per-day quota does not refill within the timeout, even listed
        # beside a per-minute one (a free-tier ``limit: 0`` names both); its
        # RetryInfo is the minute window's. It keeps the transient schedule.
        pytest.param(
            _gemini_complete,
            None,
            lambda: _gemini_429(_PER_MINUTE, _PER_DAY, retry_delay="37s"),
            [4, 4],
            id="complete-per-day",
        ),
        # Every other retryable error keeps three attempts on its own wait.
        pytest.param(
            _gemini_embed,
            None,
            lambda: _FakeGeminiServerError(503),
            [4, 4],
            id="embed-5xx-unchanged",
        ),
    ],
)
async def test_gemini_exhausted_retries_reraise_the_sdk_error(
    monkeypatch, request, call, timeout, make_error, expected_sleeps
):
    """A throughput 429 backs off 4, 8, 16, 32, 60 s, never sooner than
    Gemini's RetryInfo delay, within the call's queue timeout (the shared
    schedule pinned in tests/llm/openai_impl/test_openai_permanent_rate_limit.py).
    The exhausted error reaches the caller as the SDK's own, not as
    tenacity.RetryError."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(gemini_module.gemini_embed.func.retry, "sleep", sleep)
    monkeypatch.setattr(gemini_module.gemini_complete_if_cache.retry, "sleep", sleep)
    for request_type in ("EmbedContentConfig", "Content", "Part"):
        monkeypatch.setattr(
            gemini_module.types,
            request_type,
            lambda **kwargs: SimpleNamespace(**kwargs),
            raising=False,
        )

    errors = []

    async def _failing_call(**kwargs):
        errors.append(make_error())
        raise errors[-1]

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                embed_content=_failing_call, generate_content=_failing_call
            )
        )
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    with pytest.raises(_FakeGeminiAPIError) as excinfo:
        await call(gemini_module, timeout)

    assert excinfo.value is errors[-1]
    assert sleeps == expected_sleeps
    assert len(errors) == len(expected_sleeps) + 1


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, headers, expected_sleeps",
    [
        pytest.param(
            _gemini_429_body(_PER_MINUTE, retry_delay="37.5s"),
            {},
            [37.5, 37.5],
            id="per-minute-retry-info",
        ),
        # No google.rpc details: the hint comes from the real error's response.
        pytest.param(
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
            {"Retry-After": "20"},
            [20, 20, 20],
            id="retry-after-header",
        ),
    ],
)
async def test_gemini_429_schedule_matches_real_genai_client_error(
    monkeypatch, body, headers, expected_sleeps
):
    """Pin the 429 classification and hint to the real google-genai error,
    as the SDK builds it from the HTTP response, so a change to its error
    type or to where it keeps the body and the response is caught."""
    genai_errors = pytest.importorskip("google.genai.errors")
    httpx = pytest.importorskip("httpx")
    monkeypatch.delitem(sys.modules, "lightrag.llm.gemini", raising=False)
    gemini_module = importlib.import_module("lightrag.llm.gemini")
    sleeps = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(gemini_module.gemini_complete_if_cache.retry, "sleep", sleep)

    errors = []

    async def _failing_call(**kwargs):
        response = httpx.Response(
            429,
            json=body,
            headers=headers,
            request=httpx.Request(
                "POST", "https://generativelanguage.googleapis.com/v1beta/x"
            ),
        )
        try:
            genai_errors.APIError.raise_for_response(response)
        except genai_errors.ClientError as exc:
            errors.append(exc)
            raise

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_failing_call))
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    with pytest.raises(genai_errors.ClientError) as excinfo:
        await _gemini_complete(gemini_module, 90)

    assert excinfo.value is errors[-1]
    assert sleeps == expected_sleeps
    assert len(errors) == len(expected_sleeps) + 1


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_embed_sends_declared_dimension_only_through_the_wrapper(
    monkeypatch, request
):
    """``embedding_func=gemini_embed`` used as-is must request the declared
    dimension (Gemini answers 3072 wide without ``output_dimensionality``,
    which fails the wrapper's 1536 check), while a direct ``.func`` call
    without ``embedding_dim`` keeps asking for the model's native size.
    """
    gemini_module = _load_gemini_module(monkeypatch, request)
    for request_type in ("EmbedContentConfig", "Content", "Part"):
        monkeypatch.setattr(
            gemini_module.types,
            request_type,
            lambda **kwargs: SimpleNamespace(**kwargs),
            raising=False,
        )

    requested: list[int | None] = []

    async def _embed_content(**kwargs):
        dim = getattr(kwargs["config"], "output_dimensionality", None)
        requested.append(dim)
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[1.0] * (dim or 3072))
                for _ in kwargs["contents"]
            ]
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(embed_content=_embed_content))
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    wrapped = await gemini_module.gemini_embed(["hello"], api_key="test-key")
    direct = await gemini_module.gemini_embed.func(["hello"], api_key="test-key")

    assert requested == [1536, None]
    assert wrapped.shape == (1, 1536)
    assert direct.shape == (1, 3072)


def _vertex_embedding(token_count):
    statistics = (
        None
        if token_count is None
        else SimpleNamespace(token_count=token_count, truncated=False)
    )
    return SimpleNamespace(values=[1.0] * 1536, statistics=statistics)


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token_counts", "expected_tokens"),
    [
        # Vertex AI reports a float per embedding; the batch total is reported.
        pytest.param([7.0, 5.0], 12, id="vertex-statistics"),
        # A partial sum would under-count, so the batch is not reported. This
        # also covers the Gemini Developer API, which reports no count at all.
        pytest.param([7.0, None], None, id="row-without-statistics"),
    ],
)
async def test_gemini_embed_reports_vertex_token_count_to_monitor_and_tracker(
    monkeypatch, request, token_counts, expected_tokens
):
    gemini_module = _load_gemini_module(monkeypatch, request)
    for request_type in ("EmbedContentConfig", "Content", "Part"):
        monkeypatch.setattr(
            gemini_module.types,
            request_type,
            lambda **kwargs: SimpleNamespace(**kwargs),
            raising=False,
        )

    reported: list[int] = []
    monkeypatch.setattr(gemini_module, "report_embedding_usage", reported.append)

    async def _embed_content(**kwargs):
        return SimpleNamespace(
            embeddings=[_vertex_embedding(count) for count in token_counts]
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(embed_content=_embed_content))
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)

    tracker_calls: list[dict[str, int]] = []
    tracker = SimpleNamespace(add_usage=tracker_calls.append)

    embeddings = await gemini_module.gemini_embed.func(
        ["hello", "world"], api_key="test-key", token_tracker=tracker
    )

    assert embeddings.shape == (2, 1536)
    if expected_tokens is None:
        assert (reported, tracker_calls) == ([], [])
    else:
        assert reported == [expected_tokens]
        assert tracker_calls == [
            {"prompt_tokens": expected_tokens, "total_tokens": expected_tokens}
        ]


class _TrackingGeminiStream:
    """Async iterator shaped like google-genai's streaming response."""

    def __init__(self, chunks=(), *, error=None, block=False, close_error=None):
        self._chunks = list(chunks)
        self._error = error
        self._block = block
        self.aclose = AsyncMock(side_effect=close_error)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._chunks:
            return self._chunks.pop(0)
        if self._error is not None:
            raise self._error
        if self._block:
            await asyncio.Event().wait()
        raise StopAsyncIteration


def _patch_gemini_stream_factory(monkeypatch, gemini_module, *streams):
    attempts = []

    async def _fake_generate_content_stream(**kwargs):
        stream = streams[len(attempts)]
        attempts.append(stream)
        return stream

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=_fake_generate_content_stream
            )
        )
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: fake_client)
    return attempts


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_unstarted_aclose_closes_stream_once(monkeypatch, request):
    gemini_module = _load_gemini_module(monkeypatch, request)
    stream_iter = _TrackingGeminiStream(
        [_make_fake_gemini_response(regular_text="hello")]
    )
    _patch_gemini_stream_factory(monkeypatch, gemini_module, stream_iter)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hello", stream=True, api_key="test-key"
    )
    assert stream_iter.aclose.await_count == 0

    await stream.aclose()
    await stream.aclose()
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()

    stream_iter.aclose.assert_awaited_once()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_full_consumption_extra_aclose_closes_stream_once(
    monkeypatch, request
):
    gemini_module = _load_gemini_module(monkeypatch, request)
    stream_iter = _TrackingGeminiStream(
        [
            _make_fake_gemini_response(regular_text="hello"),
            _make_fake_gemini_response(regular_text=" world", finish_reason="STOP"),
        ]
    )
    _patch_gemini_stream_factory(monkeypatch, gemini_module, stream_iter)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hello", stream=True, api_key="test-key"
    )
    chunks = [chunk async for chunk in stream]
    await stream.aclose()

    assert "".join(chunks) == "hello world"
    stream_iter.aclose.assert_awaited_once()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_early_aclose_closes_stream_once(monkeypatch, request):
    gemini_module = _load_gemini_module(monkeypatch, request)
    stream_iter = _TrackingGeminiStream(
        [
            _make_fake_gemini_response(regular_text="hello"),
            _make_fake_gemini_response(regular_text=" world"),
        ]
    )
    _patch_gemini_stream_factory(monkeypatch, gemini_module, stream_iter)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hello", stream=True, api_key="test-key"
    )
    assert await stream.__anext__() == "hello"
    await stream.aclose()
    await stream.aclose()
    with pytest.raises(StopAsyncIteration):
        await stream.__anext__()

    stream_iter.aclose.assert_awaited_once()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_cancelled_read_closes_stream_once(monkeypatch, request):
    gemini_module = _load_gemini_module(monkeypatch, request)
    stream_iter = _TrackingGeminiStream(
        [_make_fake_gemini_response(regular_text="hello")], block=True
    )
    _patch_gemini_stream_factory(monkeypatch, gemini_module, stream_iter)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hello", stream=True, api_key="test-key"
    )
    assert await stream.__anext__() == "hello"
    pending = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    stream_iter.aclose.assert_awaited_once()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_close_cancelled_propagates(monkeypatch, request):
    gemini_module = _load_gemini_module(monkeypatch, request)
    stream_iter = _TrackingGeminiStream(
        [_make_fake_gemini_response(regular_text="hello")],
        close_error=asyncio.CancelledError(),
    )
    _patch_gemini_stream_factory(monkeypatch, gemini_module, stream_iter)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hello", stream=True, api_key="test-key"
    )
    assert await stream.__anext__() == "hello"
    with pytest.raises(asyncio.CancelledError):
        await stream.aclose()

    stream_iter.aclose.assert_awaited_once()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_first_chunk_failure_closes_failed_stream_before_retry(
    monkeypatch, request
):
    from tenacity import wait_none

    gemini_module = _load_gemini_module(monkeypatch, request)
    monkeypatch.setattr(
        gemini_module.gemini_complete_if_cache.retry, "wait", wait_none()
    )
    failed = _TrackingGeminiStream([], error=_FakeGeminiServerError(503))
    healthy = _TrackingGeminiStream([_make_fake_gemini_response(regular_text="ok")])
    attempts = _patch_gemini_stream_factory(monkeypatch, gemini_module, failed, healthy)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hi", stream=True, api_key="test-key"
    )
    chunks = [chunk async for chunk in stream]

    assert len(attempts) == 2
    assert chunks == ["ok"]
    failed.aclose.assert_awaited_once()
    healthy.aclose.assert_awaited_once()


@pytest.mark.offline
@pytest.mark.asyncio
async def test_gemini_stream_closes_stream_when_usage_tracker_raises(
    monkeypatch, request
):
    gemini_module = _load_gemini_module(monkeypatch, request)
    stream_iter = _TrackingGeminiStream(
        [_make_fake_gemini_response(regular_text="hello", total=4)]
    )
    _patch_gemini_stream_factory(monkeypatch, gemini_module, stream_iter)

    def _fail_usage(_counts):
        raise RuntimeError("tracker failed")

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model",
        prompt="hello",
        stream=True,
        api_key="test-key",
        token_tracker=SimpleNamespace(add_usage=_fail_usage),
    )
    with pytest.raises(RuntimeError, match="tracker failed"):
        [chunk async for chunk in stream]

    stream_iter.aclose.assert_awaited_once()
