"""Regression test: jina_embed retries only what the shared policy calls transient."""

from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy

from lightrag.llm import jina
from lightrag.llm.jina import jina_embed
from lightrag.utils import bind_embedding_timeout

pytestmark = pytest.mark.offline

_URL = "https://api.jina.ai/v1/embeddings"


def _status_response(status: int, headers: dict | None = None) -> MagicMock:
    response = MagicMock(status=status)
    response.headers = CIMultiDictProxy(
        CIMultiDict({"content-type": "application/json", **(headers or {})})
    )
    response.request_info = aiohttp.RequestInfo(
        url=_URL, method="POST", headers={}, real_url=_URL
    )
    response.history = ()
    response.text = AsyncMock(return_value=f'{{"detail": "HTTP {status}"}}')
    return response


@pytest.fixture(autouse=True)
def recorded_sleeps(monkeypatch):
    """Record the waits tenacity schedules instead of sleeping through them.

    monkeypatch.setattr reverts this automatically, so later tests still sleep
    through the real backoff.
    """
    monkeypatch.setenv("JINA_API_KEY", "irrelevant")
    sleeps: list[float] = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(jina_embed.func.retry, "sleep", sleep)
    return sleeps


async def _attempts_for(monkeypatch, outcome, timeout=None) -> tuple[int, Exception]:
    """Run jina_embed against a session whose every post yields ``outcome``:
    raised when the request is entered if it is an exception, else returned
    as the response."""
    session = MagicMock()
    if isinstance(outcome, BaseException):
        session.post.return_value.__aenter__.side_effect = outcome
    else:
        session.post.return_value.__aenter__.return_value = outcome
    factory = MagicMock()
    factory.return_value.__aenter__.return_value = session
    monkeypatch.setattr(jina.aiohttp, "ClientSession", factory)

    # ``timeout`` plays LightRAG's embedding queue: it binds the embedding
    # timeout the queue was sized from, which is what the 429 budget reads.
    # reraise=True: the caller sees the provider's own exception, never
    # tenacity.RetryError, whether or not the error was retried.
    with pytest.raises(Exception) as excinfo:
        await bind_embedding_timeout(jina_embed.func, timeout)(
            texts=["hello"], api_key="key", embedding_dim=3
        )
    return session.post.call_count, excinfo.value


async def test_html_error_page_is_cleaned_case_insensitively(monkeypatch):
    response = _status_response(502)
    response.text = AsyncMock(
        return_value="<!DocType HTML><html><body>Bad Gateway</body></html>"
    )

    _, error = await _attempts_for(monkeypatch, response)

    message = str(error)
    assert "Bad Gateway (502)" in message
    assert "<html" not in message.lower()


@pytest.mark.parametrize(
    ("outcome", "timeout", "expected_sleeps"),
    [
        pytest.param(_status_response(401), None, [], id="permanent-status"),
        pytest.param(_status_response(503), None, [4, 4], id="transient-status"),
        pytest.param(aiohttp.InvalidURL("not-a-valid-url"), None, [], id="invalid-url"),
        pytest.param(
            aiohttp.ClientConnectionError("reset"), None, [4, 4], id="connection"
        ),
        # A throughput 429 backs off 4, 8, 16 s within the 30 s default
        # embedding timeout. It used to stop at 4, 4.
        pytest.param(_status_response(429), None, [4, 8, 16], id="429-backoff"),
        # A raised EMBEDDING_TIMEOUT widens the window.
        pytest.param(
            _status_response(429), 90, [4, 8, 16, 32], id="429-raised-timeout"
        ),
        # Retry-After reaches the schedule through the raised error's headers.
        pytest.param(
            _status_response(429, {"Retry-After": "20"}),
            None,
            [20],
            id="429-retry-after",
        ),
    ],
)
async def test_retry_follows_the_shared_classification(
    monkeypatch, recorded_sleeps, outcome, timeout, expected_sleeps
):
    """One case per branch of ``is_transient_aiohttp_error``, plus the 429
    schedule (pinned in tests/llm/openai_impl/test_openai_permanent_rate_limit.py).

    The full table is pinned in ``tests/llm/test_aiohttp_retry.py``; this pins
    that jina_embed uses it and re-raises the provider's own exception.
    """
    calls, raised = await _attempts_for(monkeypatch, outcome, timeout)

    assert recorded_sleeps == expected_sleeps
    assert calls == len(expected_sleeps) + 1
    if isinstance(outcome, BaseException):
        assert raised is outcome
    else:
        assert isinstance(raised, aiohttp.ClientResponseError)
        assert raised.status == outcome.status
