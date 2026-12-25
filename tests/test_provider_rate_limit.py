"""Client-side RPM / TPM pacing of provider calls (``lightrag.provider_rate_limit``).

Limiter tests use a 50 ms window on the event loop's own clock, so pacing
is observable without waiting a real minute.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.provider_rate_limit import (
    CallRateGate,
    ProviderRateLimiter,
    estimate_embedding_call_tokens,
    estimate_llm_call_tokens,
    per_worker_limit,
)
from lightrag.utils import EmbeddingFunc, Tokenizer, priority_limit_async_func_call

pytestmark = pytest.mark.offline

WINDOW = 0.05


def _limiter(**limits) -> ProviderRateLimiter:
    loop = asyncio.get_running_loop()
    return ProviderRateLimiter("Test", window=WINDOW, clock=loop.time, **limits)


async def test_requests_per_minute_paces_calls_past_the_limit():
    limiter = _limiter(requests_per_minute=2)

    waits = await asyncio.gather(*(limiter.acquire() for _ in range(3)))

    assert waits[:2] == [0, 0]
    assert waits[2] > WINDOW / 2
    stats = limiter.stats()
    assert stats["admitted_total"] == 3
    assert stats["throttled_total"] == 1
    assert stats["waiting"] == 0


async def test_tokens_per_minute_paces_calls_and_admits_an_oversized_call_alone():
    limiter = _limiter(tokens_per_minute=100)

    assert await limiter.acquire(60) == 0
    assert await limiter.acquire(60) > WINDOW / 2  # 120 > 100: waits
    # 500 never fits 100: admitted once the window holds no other tokens.
    assert await limiter.acquire(500) > WINDOW / 2
    stats = limiter.stats()
    assert stats["tokens_in_window"] == 500
    assert stats["oversized_total"] == 1


async def test_waiters_keep_their_order_and_a_cancelled_one_gives_up_its_place():
    limiter = _limiter(requests_per_minute=1)
    order: list[str] = []

    async def call(name: str) -> None:
        await limiter.acquire()
        order.append(name)

    await call("a")
    b = asyncio.create_task(call("b"))
    c = asyncio.create_task(call("c"))
    d = asyncio.create_task(call("d"))
    await asyncio.sleep(0)
    b.cancel()
    await asyncio.gather(c, d)

    assert order == ["a", "c", "d"]
    assert b.cancelled()
    assert limiter.stats()["admitted_total"] == 3
    assert limiter.stats()["waiting"] == 0


async def test_without_limits_acquire_never_waits_or_counts():
    limiter = ProviderRateLimiter("Off", requests_per_minute=0)

    assert not limiter.enabled
    assert await limiter.acquire(10**9) == 0.0
    assert limiter.stats()["admitted_total"] == 0


@pytest.mark.parametrize(
    "limits",
    [{"requests_per_minute": -1}, {"tokens_per_minute": 1.5}, {"window": 0}],
)
def test_invalid_limits_are_rejected(limits):
    with pytest.raises(ValueError):
        ProviderRateLimiter("Bad", **limits)


def test_llm_token_estimate_counts_every_text_part_plus_the_output_cap():
    count = len  # one token per character
    history = [
        {"role": "user", "content": "abc"},
        {"role": "assistant", "content": [{"type": "text", "text": "de"}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": "x"}]},
    ]
    kwargs = {"system_prompt": "sys", "history_messages": history}

    assert estimate_llm_call_tokens(count, ("hello",), kwargs) == 5 + 3 + 3 + 2
    # The role's default cap applies; the call's own cap wins over it.
    assert estimate_llm_call_tokens(count, ("hi",), {}, {"max_tokens": 40}) == 42
    assert (
        estimate_llm_call_tokens(
            count, ("hi",), {"max_completion_tokens": 7}, {"max_tokens": 40}
        )
        == 9
    )
    assert estimate_embedding_call_tokens(count, (["ab", "cde"],), {}) == 5


@pytest.mark.parametrize(
    ("total", "workers", "expected"),
    [(None, 4, None), (0, 4, None), (100, 1, 100), (100, 3, 33), (2, 4, 1)],
)
def test_per_worker_limit_splits_without_turning_a_limit_off(total, workers, expected):
    assert per_worker_limit(total, workers) == expected


async def test_queue_wait_is_outside_the_execution_timeout_and_a_gate_error_fails_the_call():
    release = asyncio.Event()
    gate_calls: list[tuple] = []
    calls: list[str] = []

    async def gate(args, kwargs):
        gate_calls.append(args)
        if args[0] == "boom":
            raise RuntimeError("estimate broke")
        await release.wait()

    async def provider(name):
        calls.append(name)
        return name

    wrapped = priority_limit_async_func_call(
        1, max_execution_timeout=0.05, queue_name="rl-test", rate_limiter=gate
    )(provider)
    try:
        slow = asyncio.create_task(wrapped("slow"))
        await asyncio.sleep(0.1)  # twice the execution timeout, all in the gate
        release.set()
        assert await slow == "slow"

        with pytest.raises(RuntimeError, match="estimate broke"):
            await wrapped("boom")
        assert calls == ["slow"]
    finally:
        await wrapped.shutdown()


async def test_a_call_abandoned_while_waiting_for_the_gate_never_starts():
    calls: list[str] = []

    async def gate(args, kwargs):
        await asyncio.Event().wait()

    async def provider(name):
        calls.append(name)

    wrapped = priority_limit_async_func_call(
        1, queue_name="rl-cancel", rate_limiter=gate
    )(provider)
    try:
        with pytest.raises(asyncio.TimeoutError):
            await wrapped("late", _timeout=0.05)
        await asyncio.sleep(0.05)
        assert calls == []
    finally:
        await wrapped.shutdown()


class _CharTokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def test_lightrag_paces_every_llm_role_and_embedding_calls_through_shared_limiters(
    tmp_path,
):
    async def llm(prompt, **kwargs):
        return "ok"

    async def embed(texts):
        return np.ones((len(texts), 4))

    initialize_share_data()
    try:
        rag = LightRAG(
            working_dir=str(tmp_path / "wd"),
            workspace="rate-limit",
            llm_model_func=llm,
            llm_model_kwargs={"max_tokens": 10},
            embedding_func=EmbeddingFunc(embedding_dim=4, func=embed),
            tokenizer=Tokenizer("chars", _CharTokenizer()),
            llm_requests_per_minute=50,
            llm_tokens_per_minute=10_000,
            embedding_tokens_per_minute=10_000,
        )
        await rag.role_llm_funcs["extract"]("abcd")
        await rag.role_llm_funcs["query"]("xy", system_prompt="s")
        await rag.embedding_func(["hello", "abc"])

        status = rag.get_rate_limit_status()
        # One budget across roles: (4 + 10) + (2 + 1 + 10).
        assert status["llm"]["requests_in_window"] == 2
        assert status["llm"]["tokens_in_window"] == 27
        assert status["embedding"]["tokens_in_window"] == 8
        assert status["embedding"]["requests_per_minute"] is None
        assert status["rerank"] is None
    finally:
        finalize_share_data()


def test_call_rate_gate_counts_a_failing_estimate_as_zero_tokens():
    async def run():
        limiter = _limiter(tokens_per_minute=5)

        def broken(args, kwargs):
            raise TypeError("unexpected prompt type")

        gate = CallRateGate(limiter, broken)
        await gate((object(),), {})
        return limiter.stats()

    stats = asyncio.run(run())
    assert stats["admitted_total"] == 1
    assert stats["tokens_in_window"] == 0
