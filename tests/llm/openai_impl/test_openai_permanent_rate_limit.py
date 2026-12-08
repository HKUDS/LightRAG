"""A permanent spend stop must fail fast instead of being retried.

LiteLLM reports an exhausted spend budget as HTTP 429 with
``type == "budget_exceeded"``, which the OpenAI SDK surfaces as
``RateLimitError`` -- indistinguishable, by type alone, from an ordinary
throughput throttle. The bindings retried it three times with exponential
backoff and then raised ``tenacity.RetryError``, so every remaining chunk in
the run paid the full backoff window and the operator-actionable message
("Budget has been exceeded! Team=... Max budget: 180.0") was buried behind an
opaque wrapper.

The budget only clears when an operator raises or resets it, so the retry
predicate now excludes it while ordinary 429s keep their backoff. OpenAI's
native ``insufficient_quota`` is the same shape of permanent 429 and is
classified alongside it. The original ``RateLimitError`` still propagates
unchanged -- callers doing ``except RateLimitError`` / ``isinstance`` keep
working, and the failure summary carries the provider's own message.
"""

import email.utils
from types import SimpleNamespace

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from tenacity import RetryCallState, wait_none

from lightrag.llm._error_utils import is_permanent_rate_limit_error
from lightrag.llm.openai import (
    TransientBadRequestError,
    _RateLimitAwareRetry,
    _retry_after_seconds,
    openai_complete_if_cache,
    openai_embed,
)
from lightrag.utils import bind_embedding_timeout

pytestmark = pytest.mark.offline

# Verbatim from the OpenAI SDK's own unwrapping: ``_make_status_error`` does
# ``data = body.get("error", body)``, so ``error.body`` is the inner object.
BUDGET_BODY = {
    "message": (
        "Budget has been exceeded! Team=6ef183de-04ba-4114-8ef6-4b628370bc8c "
        "Current cost: 180.1173603404399, Max budget: 180.0"
    ),
    "type": "budget_exceeded",
    "param": None,
    "code": "429",
}

# OpenAI's own permanent 429: the account's billing quota is exhausted.
QUOTA_BODY = {
    "message": (
        "You exceeded your current quota, please check your plan and billing details."
    ),
    "type": "insufficient_quota",
    "param": None,
    "code": "insufficient_quota",
}

THROTTLE_BODY = {
    "message": "Rate limit reached for gpt-4o-mini. Please try again in 1s.",
    "type": "requests",
    "param": None,
    "code": "rate_limit_exceeded",
}


def _make_rate_limit_error(body: object, message: str | None = None) -> RateLimitError:
    request = httpx.Request("POST", "https://proxy.example/v1/chat/completions")
    response = httpx.Response(status_code=429, request=request)
    return RateLimitError(
        message or f"Error code: 429 - {body}", response=response, body=body
    )


@pytest.fixture
def no_retry_wait(monkeypatch):
    """Strip the exponential backoff so the retrying cases stay fast.

    ``wraps`` stores the ``AsyncRetrying`` instance on ``.retry`` and each call
    copies it, so patching the attribute here reaches the per-call copy.
    """
    monkeypatch.setattr(openai_complete_if_cache.retry, "wait", wait_none())
    monkeypatch.setattr(openai_embed.func.retry, "wait", wait_none())


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body, message",
    [
        # One case per allow-list member and one per body shape; the two axes
        # are independent, so their cross product is not needed. The body
        # cases carry a message without the slug, so the rendered-message
        # fallback cannot answer for the body probe.
        pytest.param(BUDGET_BODY, "Error code: 429", id="budget-unwrapped-body"),
        pytest.param(
            {"error": QUOTA_BODY}, "Error code: 429", id="quota-nested-envelope"
        ),
        pytest.param(
            None,
            "Error code: 429 - {'error': {'message': 'Budget has been exceeded! "
            "Team=x', 'type': 'budget_exceeded', 'param': None, 'code': '429'}}",
            id="message-only",
        ),
    ],
)
def test_permanent_spend_stop_is_detected(body, message):
    assert is_permanent_rate_limit_error(_make_rate_limit_error(body, message)) is True


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"error": THROTTLE_BODY}, id="nested-throughput-throttle"),
        pytest.param(None, id="no-body"),
        pytest.param("plain text error page", id="non-mapping-body"),
    ],
)
def test_ordinary_rate_limit_is_not_a_spend_stop(body):
    assert is_permanent_rate_limit_error(_make_rate_limit_error(body)) is False


# ---------------------------------------------------------------------------
# Retry behaviour, counted at the HTTP level
# ---------------------------------------------------------------------------
#
# These tests count the requests that actually reach the wire, so they see the
# OpenAI SDK's own retry loop as well as tenacity's. The SDK defaults to
# ``max_retries=2`` and its ``_should_retry`` is body-blind (it retries every
# 429), so a permanent spend stop would cost three requests even with the
# tenacity predicate in place; ``create_openai_async_client`` builds the client
# with ``max_retries=0``, and a count of exactly one pins both.


def _counting_transport(
    counter: list[int],
    body: dict | None,
    status_code: int = 429,
    headers: dict[str, str] | None = None,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        counter[0] += 1
        return httpx.Response(
            status_code, json={"error": body} if body else {}, headers=headers
        )

    return httpx.MockTransport(handler)


def _client_factory(transport: httpx.MockTransport):
    """Build a fresh client per call, all sharing one counting transport.

    Every tenacity attempt calls ``create_openai_async_client`` anew, and the
    error handlers close the client they were given, so a single shared
    instance would fail the second attempt with a connection error instead of
    reaching the transport.
    """
    from lightrag.llm.openai import create_openai_async_client

    def factory(**_kwargs):
        return create_openai_async_client(
            api_key="test-key",
            base_url="https://proxy.example/v1",
            client_configs={"http_client": httpx.AsyncClient(transport=transport)},
        )

    return factory


async def _call_complete(timeout=None):
    return await openai_complete_if_cache(
        model="gpt-4o-mini", prompt="hello", timeout=timeout
    )


async def _call_complete_queued(timeout=None):
    # ``timeout`` plays LightRAG's LLM queue: ``default_llm_timeout`` is what
    # the queue was sized from. The request timeout argument is longer.
    hashing_kv = SimpleNamespace(global_config={"default_llm_timeout": timeout})
    return await openai_complete_if_cache(
        model="gpt-4o-mini", prompt="hello", hashing_kv=hashing_kv, timeout=240
    )


async def _call_embed(timeout=None):
    # ``timeout`` plays LightRAG's queue: it binds the embedding timeout the
    # queue was sized from, which is what the 429 budget reads.
    return await bind_embedding_timeout(openai_embed, timeout)(["hello"])


# Which permanent type each entry point gets does not matter: the detection
# table above covers every member, and both decorators share one predicate.
@pytest.mark.parametrize(
    "call, body",
    [
        pytest.param(_call_complete, BUDGET_BODY, id="complete-budget-exceeded"),
        pytest.param(_call_embed, QUOTA_BODY, id="embed-insufficient-quota"),
    ],
)
@pytest.mark.asyncio
async def test_spend_stop_costs_exactly_one_http_request(
    monkeypatch, no_retry_wait, call, body
):
    """One request, and the provider's own RateLimitError reaches the caller."""
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(_counting_transport(calls, body)),
    )

    with pytest.raises(RateLimitError) as excinfo:
        await call()

    assert calls[0] == 1
    # The actionable operator message survives instead of being wrapped away.
    assert body["message"] in str(excinfo.value)


@pytest.fixture
def recorded_sleeps(monkeypatch):
    """Record the waits tenacity schedules instead of sleeping through them."""
    sleeps: list[float] = []

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(openai_complete_if_cache.retry, "sleep", sleep)
    monkeypatch.setattr(openai_embed.func.retry, "sleep", sleep)
    return sleeps


@pytest.mark.parametrize(
    "call, timeout, status_code, headers, expected_sleeps",
    [
        # No hint: the backoff doubles until the next wait would overrun the
        # budget, the 30 s default embedding timeout. It used to stop at 4, 4.
        pytest.param(_call_embed, None, 429, None, [4, 8, 16], id="embed-backoff"),
        # A raised EMBEDDING_TIMEOUT widens the window.
        pytest.param(
            _call_embed, 90, 429, None, [4, 8, 16, 32], id="embed-raised-timeout"
        ),
        # A timeout too short for the doubling backoff still gets what main
        # gave every 429: three attempts, 4 s apart.
        pytest.param(_call_embed, 10, 429, None, [4, 4], id="embed-short-timeout"),
        # The backoff stops doubling at 60 s.
        pytest.param(
            _call_complete,
            240,
            429,
            None,
            [4, 8, 16, 32, 60, 60, 60],
            id="complete-backoff-ceiling",
        ),
        # A hint that fits the budget but exceeds 60 s is retried at 60 s, as
        # the SDK's own loop capped it.
        pytest.param(
            _call_complete,
            240,
            429,
            {"retry-after": "90"},
            [60, 60, 60],
            id="retry-after-capped",
        ),
        # A date already past asks for no extra wait; it is not a 60-year one.
        pytest.param(
            _call_embed,
            None,
            429,
            {"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"},
            [4, 8, 16],
            id="retry-after-past-date",
        ),
        # A Retry-After longer than the backoff is waited out in full.
        pytest.param(
            _call_embed, None, 429, {"retry-after": "20"}, [20], id="retry-after"
        ),
        # The completion budget is its own (role) timeout argument.
        pytest.param(
            _call_complete,
            30,
            429,
            {"retry-after-ms": "12500"},
            [12.5, 12.5],
            id="complete-retry-after-ms",
        ),
        # Inside LightRAG the budget is the timeout the LLM queue was sized
        # from, not a longer request timeout argument: the queue would cancel
        # the call during the 32 s wait.
        pytest.param(
            _call_complete_queued,
            30,
            429,
            None,
            [4, 8, 16],
            id="complete-queue-timeout",
        ),
        # More than the budget has left: fail now with the 429 instead of
        # sleeping into the worker queue's cancellation.
        pytest.param(
            _call_embed, None, 429, {"retry-after": "3600"}, [], id="over-budget"
        ),
        # Every other retryable error keeps three attempts on its own wait,
        # whatever the headers say.
        pytest.param(
            _call_embed, None, 503, {"retry-after": "20"}, [4, 4], id="5xx-unchanged"
        ),
    ],
)
@pytest.mark.asyncio
async def test_throughput_429_is_waited_out_within_the_timeout(
    monkeypatch,
    recorded_sleeps,
    call,
    timeout,
    status_code,
    headers,
    expected_sleeps,
):
    """A throughput 429 backs off 4, 8, 16, 32, 60 s, never sooner than the
    server's Retry-After, while the waits fit inside the call's timeout. Then
    the original error -- not a tenacity.RetryError -- reaches the caller."""
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(
            _counting_transport(calls, THROTTLE_BODY, status_code, headers)
        ),
    )

    with pytest.raises(APIStatusError) as excinfo:
        await call(timeout)

    assert recorded_sleeps == expected_sleeps
    assert calls[0] == len(expected_sleeps) + 1
    assert excinfo.value.status_code == status_code


@pytest.mark.parametrize(
    "request_seconds, stops",
    [pytest.param(20, False, id="fits"), pytest.param(40, True, id="overruns")],
)
def test_time_spent_in_requests_counts_against_the_429_budget(request_seconds, stops):
    """The budget is wall-clock time, not only the waits: slow 429s use it up,
    so the next attempt could not finish before the queue cancels the call.
    The transport test above cannot show it: its requests take no time.

    Attempt 4 (past the three-attempt floor) of a 60 s budget wants a 32 s
    wait. The earlier waits alone count 28 s, which fits; 40 s on the clock
    does not."""
    request = httpx.Request("POST", "https://proxy.example/v1/embeddings")
    error = RateLimitError(
        "Error code: 429",
        response=httpx.Response(429, request=request),
        body={"error": THROTTLE_BODY},
    )
    state = RetryCallState(retry_object=None, fn=None, args=(), kwargs={})
    state.attempt_number = 4
    state.set_exception((RateLimitError, error, None))
    state.outcome_timestamp = state.start_time + request_seconds
    policy = _RateLimitAwareRetry(wait_none(), lambda _state: 60.0)

    assert policy.stop(state) is stops


_NOW = 1_800_000_000.5


@pytest.mark.parametrize(
    "headers, expected",
    [
        pytest.param({"retry-after-ms": "250", "retry-after": "7"}, 0.25, id="ms-wins"),
        pytest.param(
            {"retry-after-ms": "soon", "retry-after": "7"}, 7, id="bad-ms-falls-back"
        ),
        # An HTTP date is relative to now, frozen below at _NOW. The date has
        # whole seconds and _NOW half of one, hence 29.5.
        pytest.param(
            {"retry-after": email.utils.formatdate(_NOW + 30, usegmt=True)},
            29.5,
            id="http-date",
        ),
        pytest.param({"retry-after": "nan"}, None, id="non-finite"),
        pytest.param({"retry-after": "soon"}, None, id="unparsable"),
        pytest.param({}, None, id="absent"),
    ],
)
def test_retry_after_header_forms(monkeypatch, headers, expected):
    # Only the module's view of the clock: asyncio and httpx keep the real one.
    monkeypatch.setattr(
        "lightrag.llm._rate_limit_retry.time", SimpleNamespace(time=lambda: _NOW)
    )
    request = httpx.Request("POST", "https://proxy.example/v1/embeddings")
    response = httpx.Response(429, request=request, headers=headers)
    error = RateLimitError("Error code: 429", response=response, body=None)
    assert _retry_after_seconds(error) == expected


def test_client_configs_can_restore_sdk_retries():
    """Escape hatch: the SDK's own retry loop stays available on request."""
    from lightrag.llm.openai import create_openai_async_client

    client = create_openai_async_client(api_key="k", client_configs={"max_retries": 2})
    assert client.max_retries == 2


# ---------------------------------------------------------------------------
# Retry ownership -- what the SDK loop used to cover
# ---------------------------------------------------------------------------
#
# ``max_retries=0`` moves the whole retry decision to tenacity, so the outer
# loop must cover everything the SDK's ``_should_retry`` did. Connection
# errors, timeouts, 429 and >=500 already had predicates; 408 and 409 did not.
# ``_make_status_error`` maps 409 to ConflictError and has no branch for 408 at
# all (it arrives as a bare APIStatusError), so neither matched anything.


@pytest.mark.parametrize("status_code", [408, 409])
@pytest.mark.asyncio
async def test_complete_retries_transient_statuses(
    monkeypatch, no_retry_wait, status_code
):
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(_counting_transport(calls, None, status_code)),
    )

    with pytest.raises(APIStatusError) as excinfo:
        await openai_complete_if_cache(model="gpt-4o-mini", prompt="hello")

    assert calls[0] == 3
    assert excinfo.value.status_code == status_code


# Both members are pinned on completion above; embed only has to prove that its
# decorator carries the same predicate.
@pytest.mark.parametrize("status_code", [408])
@pytest.mark.asyncio
async def test_embed_retries_transient_statuses(
    monkeypatch, no_retry_wait, status_code
):
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(_counting_transport(calls, None, status_code)),
    )

    with pytest.raises(APIStatusError) as excinfo:
        await openai_embed(["hello"])

    assert calls[0] == 3
    assert excinfo.value.status_code == status_code


# The 400 a gateway answers when the request body arrived corrupted succeeds on
# a resend, so embed retries it like completion does (whose handler is pinned
# in test_openai_retry_transient.py); every other 400 still costs one request.
@pytest.mark.parametrize(
    "message, error_type, requests",
    [
        pytest.param(
            "We could not parse the JSON body of your request.",
            TransientBadRequestError,
            3,
            id="json-parse-400-retried",
        ),
        pytest.param(
            "'dimensions' is not supported for this model.",
            BadRequestError,
            1,
            id="genuine-400-fails-fast",
        ),
    ],
)
@pytest.mark.asyncio
async def test_embed_retries_only_the_transient_json_parse_400(
    monkeypatch, no_retry_wait, message, error_type, requests
):
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(_counting_transport(calls, {"message": message}, 400)),
    )

    with pytest.raises(error_type):
        await openai_embed(["hello"])

    assert calls[0] == requests


@pytest.mark.parametrize("status_code", [400, 422])
@pytest.mark.asyncio
async def test_client_errors_still_fail_fast(monkeypatch, no_retry_wait, status_code):
    """Ownership transfer must not widen: the SDK never retried these either."""
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(_counting_transport(calls, None, status_code)),
    )

    with pytest.raises(APIStatusError):
        await openai_complete_if_cache(model="gpt-4o-mini", prompt="hello")

    assert calls[0] == 1


# ---------------------------------------------------------------------------
# Exhausted retries surface the provider's own error, not tenacity.RetryError
# ---------------------------------------------------------------------------


def _disconnecting_transport(counter: list[int]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        counter[0] += 1
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize(
    "call", [_call_complete, _call_embed], ids=["complete", "embed"]
)
@pytest.mark.asyncio
async def test_exhausted_5xx_reraises_internal_server_error(
    monkeypatch, no_retry_wait, call
):
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(
            _counting_transport(calls, {"message": "upstream connect error"}, 503)
        ),
    )

    with pytest.raises(InternalServerError) as excinfo:
        await call()

    assert calls[0] == 3
    assert excinfo.value.status_code == 503
    assert "upstream connect error" in str(excinfo.value)


@pytest.mark.parametrize(
    "call", [_call_complete, _call_embed], ids=["complete", "embed"]
)
@pytest.mark.asyncio
async def test_exhausted_connection_error_reraises_api_connection_error(
    monkeypatch, no_retry_wait, call
):
    calls = [0]
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client",
        _client_factory(_disconnecting_transport(calls)),
    )

    with pytest.raises(APIConnectionError):
        await call()

    assert calls[0] == 3
