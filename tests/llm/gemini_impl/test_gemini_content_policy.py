"""Gemini provider-moderation verdicts raise ContentPolicyViolationError once.

A safety-family ``finish_reason`` or a ``prompt_feedback.block_reason`` is a
deterministic provider verdict, not caller-budget truncation and not a sampling
artifact: it must raise the non-retryable ``ContentPolicyViolationError`` after
ONE attempt (non-streaming) or mid-iterator (streaming), naming the reason,
instead of the retryable empty-response path or a silent empty stream. The
controls pin the neighbouring non-moderation signals.
"""

from types import SimpleNamespace

import pytest
from tenacity import wait_none

from lightrag.exceptions import ContentPolicyViolationError
from tests.llm.gemini_impl.test_gemini_llm import (
    _load_gemini_module as load_gemini_module,
)

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


# The safety-family finish reasons confirmed against google-genai 2.34.0. Each
# member is its own branch of the membership test, so each gets a case.
_SAFETY_MEMBERS = [
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
]
# Verdicts newer than the pinned SDK: deliberately absent from the fake
# FinishReason namespace, so their cases also pin the binding's raw-name
# fallback for an SDK that predates the member.
_NEWER_SAFETY_MEMBERS = ["MODEL_ARMOR", "ESCALATION", "PUP_LIMITED_DISABLED"]


def _load_gemini_module(monkeypatch, request):
    """The sibling suite's loader, with the safety family in ``FinishReason``."""
    return load_gemini_module(monkeypatch, request, finish_reasons=_SAFETY_MEMBERS)


def _make_response(
    regular_text="", thought_text="", finish_reason=None, block_reason=None, total=3
):
    """A fake GenerateContentResponse.

    ``block_reason`` models an input-side block: candidates are then absent
    (None), as the SDK returns them, and prompt_feedback carries the reason.
    """
    parts = []
    if thought_text:
        parts.append(SimpleNamespace(text=thought_text, thought=True))
    if regular_text:
        parts.append(SimpleNamespace(text=regular_text, thought=False))

    if block_reason is not None:
        candidates = None
        prompt_feedback = SimpleNamespace(block_reason=block_reason)
    else:
        candidates = [
            SimpleNamespace(
                content=SimpleNamespace(parts=parts), finish_reason=finish_reason
            )
        ]
        prompt_feedback = SimpleNamespace(block_reason=None)

    return SimpleNamespace(
        candidates=candidates,
        prompt_feedback=prompt_feedback,
        usage_metadata=SimpleNamespace(
            prompt_token_count=1,
            candidates_token_count=total - 1,
            total_token_count=total,
        ),
    )


def _counting_client(response):
    """Non-streaming client whose generate_content counts attempts."""
    calls = {"n": 0}

    async def _generate_content(**kwargs):
        calls["n"] += 1
        return response

    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
    )
    return client, calls


def _no_backoff(monkeypatch, gemini_module):
    monkeypatch.setattr(
        gemini_module.gemini_complete_if_cache.retry, "wait", wait_none()
    )


@pytest.mark.parametrize("member", _SAFETY_MEMBERS + _NEWER_SAFETY_MEMBERS)
async def test_safety_finish_reason_raises_policy_error_once(
    monkeypatch, request, member
):
    """Each safety-family finish_reason is a deterministic verdict: it raises
    ContentPolicyViolationError after ONE decorated attempt and names the
    reason, never the retryable empty-response path."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    _no_backoff(monkeypatch, gemini_module)
    client, calls = _counting_client(_make_response(finish_reason=member))
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: client)

    with pytest.raises(ContentPolicyViolationError) as excinfo:
        await gemini_module.gemini_complete_if_cache(
            model="gemini-model", prompt="hi", api_key="test-key"
        )

    assert calls["n"] == 1, "a deterministic policy verdict must not retry"
    assert f"finish_reason={member}" in str(excinfo.value)


async def test_safety_finish_reason_with_partial_text_raises_not_returns(
    monkeypatch, request
):
    """A policy stop is not caller-budget truncation: flagged partial text must
    never be returned or cached as a complete answer, so it raises even though
    the response carries usable-looking text. The flagged candidate is the
    SECOND of two (candidate_count > 1): the text extractor joins every
    candidate, so every candidate's finish_reason is checked."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    _no_backoff(monkeypatch, gemini_module)
    response = _make_response(regular_text="clean answer", finish_reason="STOP")
    flagged = _make_response(
        regular_text="flagged partial answer", finish_reason="SAFETY"
    )
    response.candidates.append(flagged.candidates[0])
    client, calls = _counting_client(response)
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: client)

    with pytest.raises(ContentPolicyViolationError) as excinfo:
        await gemini_module.gemini_complete_if_cache(
            model="gemini-model", prompt="hi", api_key="test-key"
        )

    assert calls["n"] == 1
    message = str(excinfo.value)
    assert "finish_reason=SAFETY" in message
    assert "flagged partial answer" not in message, "must never log response content"


# OTHER ("blocked due to unknown reasons") is a prompt block too.
@pytest.mark.parametrize("reason", ["SAFETY", "OTHER"])
async def test_prompt_block_reason_raises_policy_error_once(
    monkeypatch, request, reason
):
    """An input-side block (prompt_feedback.block_reason, candidates absent)
    raises ContentPolicyViolationError naming the actual block reason after ONE
    attempt, instead of 'model produced no output' retried three times."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    _no_backoff(monkeypatch, gemini_module)
    client, calls = _counting_client(_make_response(block_reason=reason))
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: client)

    with pytest.raises(ContentPolicyViolationError) as excinfo:
        await gemini_module.gemini_complete_if_cache(
            model="gemini-model", prompt="hi", api_key="test-key"
        )

    assert calls["n"] == 1
    assert f"block_reason={reason}" in str(excinfo.value)


async def test_stream_safety_finish_reason_raises_mid_iterator(monkeypatch, request):
    """A blocked stream used to end empty and successful. A safety finish_reason
    on a later chunk must raise mid-iterator, after partial text was yielded,
    with the billed usage recorded first."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    first = _make_response(regular_text="partial ", finish_reason=None)
    blocked = _make_response(finish_reason="SAFETY", total=7)

    async def _stream(**kwargs):
        async def _gen():
            yield first
            yield blocked

        return _gen()

    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=_stream))
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: client)

    recorded = []
    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model",
        prompt="hi",
        api_key="test-key",
        stream=True,
        token_tracker=SimpleNamespace(add_usage=recorded.append),
    )
    collected = []
    with pytest.raises(ContentPolicyViolationError) as excinfo:
        async for chunk in stream:
            collected.append(chunk)

    assert collected == ["partial "], "partial text precedes the mid-iterator raise"
    assert "finish_reason=SAFETY" in str(excinfo.value)
    # Counted once, from the verdict chunk's usage, not the earlier chunk's.
    assert [r["total_tokens"] for r in recorded] == [7]


async def test_stream_prompt_block_reason_raises_mid_iterator(monkeypatch, request):
    """An input-side block surfaced on a stream chunk raises mid-iterator rather
    than letting the stream complete empty and successful."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    blocked = _make_response(block_reason="JAILBREAK")

    async def _stream(**kwargs):
        async def _gen():
            yield blocked

        return _gen()

    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=_stream))
    )
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: client)

    stream = await gemini_module.gemini_complete_if_cache(
        model="gemini-model", prompt="hi", api_key="test-key", stream=True
    )
    with pytest.raises(ContentPolicyViolationError) as excinfo:
        async for _chunk in stream:
            pass

    assert "block_reason=JAILBREAK" in str(excinfo.value)


# STOP and MAX_TOKENS are pinned by test_gemini_llm.py's empty-response tests,
# whose type assertions fail if either is classified as a verdict.
@pytest.mark.parametrize(
    "response_kwargs",
    [
        # finish_reason OTHER is "unknown reason", not moderation.
        pytest.param({"finish_reason": "OTHER"}, id="other-finish-reason"),
        # The proto default is not a block.
        pytest.param(
            {"block_reason": "BLOCKED_REASON_UNSPECIFIED"},
            id="unspecified-block-reason",
        ),
    ],
)
async def test_non_moderation_signals_stay_retryable(
    monkeypatch, request, response_kwargs
):
    """Control: the moderation classification must not swallow neighbouring
    signals. An empty response carrying one stays the retryable
    InvalidResponseError (three decorated attempts)."""
    gemini_module = _load_gemini_module(monkeypatch, request)
    _no_backoff(monkeypatch, gemini_module)
    client, calls = _counting_client(_make_response(**response_kwargs))
    monkeypatch.setattr(gemini_module, "_get_gemini_client", lambda *args: client)

    with pytest.raises(gemini_module.InvalidResponseError) as excinfo:
        await gemini_module.gemini_complete_if_cache(
            model="gemini-model", prompt="hi", api_key="test-key"
        )

    assert calls["n"] == 3
    assert not isinstance(excinfo.value, ContentPolicyViolationError)
