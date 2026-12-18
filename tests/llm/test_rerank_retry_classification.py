"""Regression test: generic_rerank_api must not retry permanent errors.

Every rerank query with a bad API key used to pay three requests plus the
exponential backoff before ``apply_rerank_if_enabled`` fell back to the
original chunk order, and the fallback log showed ``tenacity.RetryError``
instead of the provider's message.
"""

from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy

from lightrag.rerank import generic_rerank_api
from lightrag.utils import bind_rerank_timeout

pytestmark = pytest.mark.offline

_URL = "http://rerank.test/v1/rerank"


@pytest.fixture(autouse=True)
def recorded_sleeps(monkeypatch):
    """Record the waits tenacity schedules instead of sleeping through them;
    monkeypatch restores the real sleep after each test."""
    sleeps: list[float] = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(generic_rerank_api.retry, "sleep", sleep)
    return sleeps


def _response(
    status: int, json_body=None, headers: dict | None = None, detail: str = ""
) -> Mock:
    response = Mock()
    response.status = status
    response.headers = CIMultiDictProxy(
        CIMultiDict({"content-type": "application/json", **(headers or {})})
    )
    response.request_info = aiohttp.RequestInfo(
        url=_URL, method="POST", headers={}, real_url=_URL
    )
    response.history = ()
    response.text = AsyncMock(return_value=f'{{"detail": "HTTP {status}{detail}"}}')
    response.json = AsyncMock(return_value=json_body)
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=None)
    return response


def _session(*outcomes) -> Mock:
    """A ClientSession whose successive posts yield ``outcomes``.

    An exception outcome is raised when the request is entered, the way a
    transport failure surfaces from ``session.post``; anything else is the
    response object.
    """
    posts = []
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            ctx = Mock()
            ctx.__aenter__ = AsyncMock(side_effect=outcome)
            ctx.__aexit__ = AsyncMock(return_value=None)
            posts.append(ctx)
        else:
            posts.append(outcome)
    session = Mock()
    session.post = Mock(side_effect=posts)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)
    return session


async def _rerank(session: Mock, timeout=None):
    # ``timeout`` plays LightRAG's rerank queue: it binds the rerank timeout
    # the queue was sized from, which is what the 429 budget reads.
    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        return await bind_rerank_timeout(generic_rerank_api, timeout)(
            query="q",
            documents=["a", "b"],
            model="m",
            base_url=_URL,
            api_key="key",
        )


@pytest.mark.parametrize(
    ("status", "headers", "detail", "timeout", "expected_sleeps"),
    [
        pytest.param(401, None, "", None, [], id="permanent"),
        pytest.param(503, None, "", None, [4, 4], id="transient"),
        # A throughput 429 backs off 4, 8, 16 s within the 30 s default
        # rerank timeout. It used to stop at 4, 4.
        pytest.param(429, None, "", None, [4, 8, 16], id="429-backoff"),
        # A raised RERANK_TIMEOUT widens the window.
        pytest.param(429, None, "", 90, [4, 8, 16, 32], id="429-raised-timeout"),
        # Retry-After is read from the response headers, case-insensitively.
        pytest.param(429, {"Retry-After": "20"}, "", None, [20], id="429-retry-after"),
        # A LiteLLM spend stop in front of the provider keeps the transient
        # schedule instead of waiting out the window.
        pytest.param(
            429, None, " budget_exceeded", None, [4, 4], id="429-budget-exceeded"
        ),
    ],
)
async def test_status_retry_follows_the_shared_classification(
    recorded_sleeps, status, headers, detail, timeout, expected_sleeps
):
    """One status per branch; the full table is in tests/llm/test_aiohttp_retry.py.

    A throughput 429 is waited out on the shared schedule (pinned in
    tests/llm/openai_impl/test_openai_permanent_rate_limit.py)."""
    attempts = len(expected_sleeps) + 1
    session = _session(
        *[_response(status, headers=headers, detail=detail) for _ in range(attempts)]
    )

    # reraise=True: the provider's own exception, never tenacity.RetryError.
    with pytest.raises(aiohttp.ClientResponseError) as excinfo:
        await _rerank(session, timeout)

    assert recorded_sleeps == expected_sleeps
    assert session.post.call_count == attempts
    assert excinfo.value.status == status


async def test_transient_status_then_success_returns_results():
    """A 503 with invalid UTF-8 must still retry and return the 200 results."""
    unavailable = _response(503)
    unavailable.text = AsyncMock(side_effect=b"Service unavailable \xff".decode)
    ok = _response(200, {"results": [{"index": 1, "relevance_score": 0.9}]})
    session = _session(unavailable, ok)

    result = await _rerank(session)

    assert session.post.call_count == 2
    assert result == [{"index": 1, "relevance_score": 0.9}]


@pytest.mark.parametrize(
    ("make_exc", "attempts"),
    [
        pytest.param(lambda: aiohttp.InvalidURL("not-a-url"), 1, id="invalid-url"),
        pytest.param(
            lambda: aiohttp.ClientConnectionError("connection reset"),
            3,
            id="connection",
        ),
    ],
)
async def test_transport_retry_follows_the_shared_classification(make_exc, attempts):
    """A transport failure raised by ``session.post`` reaches the same policy."""
    session = _session(*[make_exc() for _ in range(3)])

    with pytest.raises(type(make_exc())):
        await _rerank(session)

    assert session.post.call_count == attempts


@pytest.mark.parametrize(
    "doctype",
    ["<!DocType HTML>", '<!DOCTYPE HTML PUBLIC "-//IETF//DTD HTML 2.0//EN">'],
    ids=["mixed-case", "legacy-public-id"],
)
async def test_html_error_body_cleaned_whatever_the_doctype_form(doctype):
    """A reverse proxy's HTML error page must be replaced with a clean
    message whatever form its doctype takes: any letter case (HTML's doctype
    is case-insensitive) and a legacy doctype carrying a public identifier
    (Apache's default error pages). ``_response`` keeps Content-Type as
    application/json, so detection can't fall back to the header and must
    sniff the body itself."""

    def html_response() -> Mock:
        response = _response(502)
        response.text = AsyncMock(
            return_value=f"{doctype}<html><body>Bad Gateway</body></html>"
        )
        return response

    # 502 is transient: every attempt gets its own response.
    session = _session(*[html_response() for _ in range(3)])

    with pytest.raises(aiohttp.ClientResponseError) as excinfo:
        await _rerank(session)

    assert excinfo.value.message == (
        "Rerank API error: Bad Gateway (502) - Rerank service temporarily "
        "unavailable. Please try again in a few minutes."
    )
