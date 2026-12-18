"""The embedding token counter is checked against provider-reported usage."""

import copy
import logging
from functools import partial

import numpy as np
import pytest

import lightrag.embedding_usage as embedding_usage
from lightrag import LightRAG
from lightrag.embedding_usage import (
    SAMPLE_EVERY,
    EmbeddingUsageMonitor,
    report_embedding_usage,
)
from lightrag.utils import EmbeddingFunc

pytestmark = pytest.mark.offline

_LIMIT = 100
# Four 20-character texts: 80 local tokens a call, each text under half the limit.
_BATCH = ["x" * 20] * 4


class _CharCounter:
    def count(self, text: str) -> int:
        return len(text)


class _Provider:
    """An embedding function that reports ``factor`` times the character count."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.tracked_calls = 0

    async def __call__(self, texts):
        # What a binding does after a successful response.
        if embedding_usage._COLLECTOR.get() is not None:
            self.tracked_calls += 1
        report_embedding_usage(round(self.factor * sum(map(len, texts))))
        return np.ones((len(texts), 2), dtype=np.float32)


def _embedding(func, **overrides) -> EmbeddingFunc:
    options = {
        "tokenizer": _CharCounter(),
        "usage_monitor": EmbeddingUsageMonitor(_LIMIT, "test-model"),
    }
    options.update(overrides)
    return EmbeddingFunc(embedding_dim=2, func=func, max_token_size=_LIMIT, **options)


def _reports(records) -> list[tuple[int, str]]:
    return [
        (record.levelno, record.getMessage())
        for record in records
        if "Embedding token counter" in record.getMessage()
    ]


@pytest.fixture(autouse=True)
def _two_calls_per_window(monkeypatch):
    # 160 local tokens: the second 80-token call closes each window.
    monkeypatch.setattr(embedding_usage, "VERDICT_WINDOW_TOKENS", 160)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("factors", "expected"),
    [
        pytest.param([1.0], ["(ratio 1.00)."], id="match"),
        pytest.param(
            [1.25], ["(ratio 1.25). The counter under-counts"], id="under-count"
        ),
        pytest.param([0.5], ["(ratio 0.50). The counter over-counts"], id="over-count"),
        # A later window is logged again only when it is materially worse,
        # and the worst ratio outlives a better window after it.
        pytest.param(
            [1.25, 1.5, 1.3], ["(ratio 1.25).", "(ratio 1.50)."], id="worse-later"
        ),
    ],
)
async def test_ratio_is_logged_once_per_verdict_and_never_warns(
    lightrag_log_records, factors, expected
):
    provider = _Provider(factors[0])
    embedding = _embedding(provider)
    calls = 0
    for factor in factors:
        provider.factor = factor
        # Two sampled calls close a window; after the first verdict only every
        # SAMPLE_EVERY-th call is sampled.
        target = provider.tracked_calls + 2
        for _ in range(SAMPLE_EVERY * 2):
            if provider.tracked_calls == target:
                break
            await embedding(_BATCH)
            calls += 1

    reports = _reports(lightrag_log_records)
    # A ratio alone is never a warning: no text was at risk.
    assert [level for level, _ in reports] == [logging.INFO] * len(expected)
    for (_, message), fragment in zip(reports, expected):
        assert fragment in message
    monitor = embedding.usage_monitor
    assert monitor.last_ratio == pytest.approx(factors[-1])
    assert monitor.worst_ratio == pytest.approx(max(factors))
    # Calls 1 and 2 give the first verdict; later samples are calls 16, 32, ...
    assert calls == 2 if len(factors) == 1 else calls == SAMPLE_EVERY * 4


@pytest.mark.asyncio
async def test_only_a_text_at_risk_warns_once_per_ratio(lightrag_log_records):
    provider = _Provider(1.25)
    embedding = _embedding(provider)

    def warnings() -> list[str]:
        return [
            record.getMessage()
            for record in lightrag_log_records
            if record.levelno == logging.WARNING
        ]

    async def close_a_window() -> None:
        target = provider.tracked_calls + 2
        for _ in range(SAMPLE_EVERY * 2):
            if provider.tracked_calls == target:
                break
            await embedding(_BATCH)

    # Before a ratio is known nothing can be judged; the largest count is
    # remembered. 80 * 1.25 is exactly the limit, so the first ratio does not
    # put it at risk.
    embedding.check_limit_risk(80)
    embedding.check_limit_risk(10)
    await close_a_window()
    assert warnings() == []

    # 81 * 1.25 > 100.
    embedding.check_limit_risk(81)
    assert len(warnings()) == 1
    assert "a text of 81 tokens by the local counter is about 101" in warnings()[0]
    assert "(ratio 1.25, limit 100)" in warnings()[0]
    # It names the fix, and does not suggest a limit: lowering the limit
    # cannot silence a check that only knows the configured one.
    assert "EmbeddingFunc(tokenizer=...)" in warnings()[0]
    assert "lower" not in warnings()[0]

    # Further texts at risk are not logged again for the same ratio, however
    # many there are, and a slightly worse window (under 10%) does not reopen it.
    for count in (95, 99, 100):
        embedding.check_limit_risk(count)
    provider.factor = 1.3
    await close_a_window()
    assert len(warnings()) == 1

    # A materially worse ratio does, once, and it judges the largest text
    # already seen without waiting for another one.
    provider.factor = 1.5
    await close_a_window()
    assert len(warnings()) == 2
    assert "a text of 100 tokens" in warnings()[1]
    assert "(ratio 1.50, limit 100)" in warnings()[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["near-limit-text", "function-reports-nothing", "implausible-usage"]
)
async def test_calls_that_cannot_be_compared_are_left_alone(lightrag_log_records, case):
    provider = _Provider(1.5)
    batch, func = _BATCH, provider
    if case == "near-limit-text":
        # 51 local tokens is over half the limit: a truncating provider would
        # report the truncated size, so the whole call is excluded.
        batch = ["x" * 20, "x" * 51]
    elif case == "implausible-usage":
        # Ten times the local count is not a tokenizer difference.
        provider.factor = 10.0
    else:

        async def func(texts):
            return np.ones((len(texts), 2), dtype=np.float32)

    embedding = _embedding(func)
    # Calls 1-2 close a window; calls 16 and 32 are the next two samples.
    calls = SAMPLE_EVERY * 2 if case == "implausible-usage" else 4
    for _ in range(calls):
        await embedding(batch)

    # Two windows closed in the implausible case: it is said once, at INFO,
    # and no ratio is kept, so no text can be judged at risk by it.
    reports = _reports(lightrag_log_records)
    if case == "implausible-usage":
        assert [level for level, _ in reports] == [logging.INFO]
        assert "(ratio 10.00). That is not a plausible" in reports[0][1]
        embedding.check_limit_risk(_LIMIT)
    else:
        assert reports == []
    assert embedding.usage_monitor.last_ratio is None
    assert embedding.usage_monitor.worst_ratio is None
    assert not [r for r in lightrag_log_records if r.levelno >= logging.WARNING]
    # Outside a call nothing is collecting, so a report goes nowhere.
    assert embedding_usage._COLLECTOR.get() is None
    report_embedding_usage(999)
    assert provider.tracked_calls == (0 if case == "function-reports-nothing" else 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["partial-bound", "positional", "positional-only"])
async def test_a_callers_own_tracker_is_untouched_while_usage_is_collected(shape):
    """Nothing is added to the call, whatever way the caller passes a tracker.

    Each shape broke when the collector was passed as a ``token_tracker``
    keyword: it replaced a tracker bound with ``partial``, and raised
    ``TypeError`` beside a positional one or a positional-only parameter.
    """
    caller_usage = []

    class _CallerTracker:
        def add_usage(self, counts):
            caller_usage.append(counts["prompt_tokens"])

    def account(texts, token_tracker):
        reported = round(1.25 * sum(map(len, texts)))
        if token_tracker is not None:
            token_tracker.add_usage({"prompt_tokens": reported})
        report_embedding_usage(reported)
        return np.ones((len(texts), 2), dtype=np.float32)

    async def embed(texts, token_tracker=None):
        return account(texts, token_tracker)

    async def embed_positional_only(texts, token_tracker=None, /):
        return account(texts, token_tracker)

    tracker = _CallerTracker()
    func, call_args = embed, ()
    if shape == "partial-bound":
        func = partial(embed, token_tracker=tracker)
    elif shape == "positional":
        call_args = (tracker,)
    else:
        func = embed_positional_only

    embedding = _embedding(func)
    for _ in range(2):
        await embedding(_BATCH, *call_args)

    # The caller's tracker saw every call (the last shape passes none), and
    # the two calls still gave the monitor its verdict.
    assert caller_usage == ([] if shape == "positional-only" else [100, 100])
    assert embedding.usage_monitor.last_ratio == pytest.approx(1.25)


@pytest.mark.asyncio
async def test_light_rag_checks_its_embedding_function(tmp_path, lightrag_log_records):
    """LightRAG attaches the monitor, and usage survives its call wrappers."""
    provider = _Provider(1.25)
    rag = LightRAG(
        working_dir=str(tmp_path),
        llm_model_func=lambda: None,
        embedding_func=_embedding(provider, usage_monitor=None),
    )
    monitor = rag.embedding_func.usage_monitor
    assert (monitor.limit, monitor.model_name) == (_LIMIT, None)
    # ``dataclasses.asdict`` deep-copies the embedding function on every
    # config build: the copies must share the one record (and its lock).
    assert copy.deepcopy(rag.embedding_func).usage_monitor is monitor

    # A text enforced before any ratio is known: 90 * 1.25 > 100 once it is.
    rag.embedding_func.check_limit_risk(90)
    rag.embedding_func.check_limit_risk(10)
    assert not [r for r in lightrag_log_records if r.levelno >= logging.WARNING]

    for _ in range(2):
        await rag.embedding_func(_BATCH)

    assert [level for level, _ in _reports(lightrag_log_records)] == [logging.INFO]
    assert monitor.worst_ratio == pytest.approx(1.25)
    # The first ratio judges the largest count remembered from before it.
    assert [
        "a text of 90 tokens by the local counter is about 112" in r.getMessage()
        for r in lightrag_log_records
        if r.levelno == logging.WARNING
    ] == [True]
