"""The embedding token counter is checked against provider-reported usage."""

import copy
import logging
from functools import partial

import numpy as np
import pytest

import lightrag.embedding_usage as embedding_usage
from lightrag import LightRAG
from lightrag.embedding_usage import SAMPLE_EVERY, EmbeddingUsageMonitor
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

    async def __call__(self, texts, token_tracker=None):
        if token_tracker is not None:
            self.tracked_calls += 1
            token_tracker.add_usage(
                {"prompt_tokens": round(self.factor * sum(map(len, texts)))}
            )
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
        pytest.param([1.0], [(logging.INFO, "(ratio 1.00).")], id="match"),
        pytest.param(
            [1.25],
            [(logging.WARNING, "under-counts by 1.25x for model test-model")],
            id="under-count",
        ),
        pytest.param(
            [0.5], [(logging.INFO, "The counter over-counts")], id="over-count"
        ),
        # A later window is reported again only when it is materially worse.
        pytest.param(
            [1.25, 1.3, 1.5],
            [
                (logging.WARNING, "under-counts by 1.25x"),
                (logging.WARNING, "under-counts by 1.50x"),
            ],
            id="worse-later",
        ),
    ],
)
async def test_counter_is_reported_once_per_verdict(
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
        while provider.tracked_calls < target:
            await embedding(_BATCH)
            calls += 1

    reports = _reports(lightrag_log_records)
    assert [level for level, _ in reports] == [level for level, _ in expected]
    for (_, message), (_, fragment) in zip(reports, expected):
        assert fragment in message
    assert embedding.usage_monitor.last_ratio == pytest.approx(factors[-1])
    # Calls 1 and 2 give the first verdict; later samples are calls 16, 32, ...
    assert calls == 2 if len(factors) == 1 else calls == SAMPLE_EVERY * 4
    if expected[0][0] == logging.WARNING:
        assert f"lower the limit to about {int(_LIMIT / factors[0])} " in reports[0][1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "near-limit-text",
        "caller-tracks-usage",
        "caller-positional-tracker",
        "caller-bound-tracker",
        "function-reports-nothing",
    ],
)
async def test_calls_that_cannot_be_compared_are_left_alone(lightrag_log_records, case):
    provider = _Provider(1.5)
    batch, call_args, call_options, func = _BATCH, (), {}, provider
    caller_usage = []
    if case == "near-limit-text":
        # 51 local tokens is over half the limit: a truncating provider would
        # report the truncated size, so the whole call is excluded.
        batch = ["x" * 20, "x" * 51]
    elif case.startswith("caller-"):

        class _CallerTracker:
            def add_usage(self, counts):
                caller_usage.append(counts["prompt_tokens"])

        if case == "caller-tracks-usage":
            call_options = {"token_tracker": _CallerTracker()}
        elif case == "caller-positional-tracker":
            call_args = (_CallerTracker(),)
        else:
            # Bound to the function itself, so no call ever passes it.
            func = partial(provider.__call__, token_tracker=_CallerTracker())
    else:

        async def func(texts):
            return np.ones((len(texts), 2), dtype=np.float32)

    embedding = _embedding(func)
    for _ in range(4):
        await embedding(batch, *call_args, **call_options)

    assert _reports(lightrag_log_records) == []
    assert embedding.usage_monitor.last_ratio is None
    assert caller_usage == ([120] * 4 if case.startswith("caller-") else [])
    assert provider.tracked_calls == (0 if case == "function-reports-nothing" else 4)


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

    for _ in range(2):
        await rag.embedding_func(_BATCH)

    assert [level for level, _ in _reports(lightrag_log_records)] == [logging.WARNING]
    assert monitor.last_ratio == pytest.approx(1.25)
