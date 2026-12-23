"""Tests for the POST /login endpoint.

Focus: the endpoint runs the CPU-bound bcrypt verification off the event loop.

verify_password now performs one bcrypt for *every* attempt (including unknown
usernames, to equalize timing — GHSA-c759-cx9p-mrwq). Because /login is
``async def``, running that bcrypt inline would block the event loop for
~100 ms per request, so a flood of unauthenticated login attempts with random
usernames could starve the whole API (DoS). The route must therefore offload
verification with ``asyncio.to_thread`` and still return the correct result.
"""

import asyncio
import json
import sys
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from tests.api._cheap_bcrypt import CHEAP_DUMMY_SPEC


pytestmark = pytest.mark.offline

_ENV_VARS_TO_ISOLATE = (
    "LLM_BINDING",
    "EMBEDDING_BINDING",
    "AUTH_ACCOUNTS",
    "TOKEN_SECRET",
    "LIGHTRAG_API_KEY",
    "WHITELIST_PATHS",
    "LIGHTRAG_API_PREFIX",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """Keep tests hermetic from developer-local .env and global config state."""
    for var in _ENV_VARS_TO_ISOLATE:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AUTH_ACCOUNTS", "")
    monkeypatch.setenv("LIGHTRAG_API_KEY", "")
    monkeypatch.setenv("TOKEN_SECRET", "")
    monkeypatch.setenv("WHITELIST_PATHS", "/health,/api/*")
    monkeypatch.setenv("LLM_BINDING", "ollama")
    monkeypatch.setenv("EMBEDDING_BINDING", "ollama")
    # Part of the minimal viable server config since create_app began
    # refusing to start without a named embedding model. The ollama
    # binding's own default, so no EMBEDDING_DIM is implied.
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3:latest")

    import lightrag.api.config as config

    config._global_args = None
    config._initialized = False
    yield
    config._global_args = None
    config._initialized = False


class _FakeLightRAG:
    def __init__(self, *_args, **_kwargs):
        pass

    def register_role_llm_builder(self, _builder):
        return None

    def set_role_llm_metadata(self, _role, **_metadata):
        return None

    def get_llm_role_config(self):
        return {}

    async def get_llm_queue_status(self, include_base=True):
        return {}

    async def get_embedding_queue_status(self):
        return {}

    async def get_rerank_queue_status(self):
        return {}


class _FakeOllamaAPI:
    def __init__(self, *_args, **_kwargs):
        self.router = APIRouter()


def _build_server(monkeypatch):
    """Build the full app via create_app with all backend I/O mocked out.

    Returns the lightrag_server module so callers can reach auth_handler.
    """
    from lightrag.api.config import parse_args, initialize_config

    original_argv = sys.argv.copy()
    try:
        sys.argv = ["lightrag-server"]
        args = parse_args()
    finally:
        sys.argv = original_argv
    initialize_config(args, force=True)

    import lightrag.api.lightrag_server as lightrag_server

    monkeypatch.setattr(lightrag_server, "LightRAG", _FakeLightRAG)
    monkeypatch.setattr(lightrag_server, "check_frontend_build", lambda: (True, False))
    for factory in (
        "create_document_routes",
        "create_query_routes",
        "create_graph_routes",
    ):
        monkeypatch.setattr(lightrag_server, factory, lambda *_a, **_k: APIRouter())
    monkeypatch.setattr(lightrag_server, "OllamaAPI", _FakeOllamaAPI)
    monkeypatch.setattr(
        lightrag_server, "get_namespace_data", AsyncMock(return_value={"busy": False})
    )
    monkeypatch.setattr(lightrag_server, "get_default_workspace", lambda: "default")
    monkeypatch.setattr(
        lightrag_server,
        "cleanup_keyed_lock",
        lambda: {"cleanup_performed": {}, "current_status": {}},
    )

    app = lightrag_server.create_app(args)
    # The accounts here are plaintext, so the only bcrypt a login runs is the
    # timing-equalizing dummy: a cost-4 one keeps every path and call count.
    # Patched where AuthHandler reads it: other tests reload lightrag.api.auth,
    # so sys.modules may hold a newer module than the one the handler uses.
    monkeypatch.setitem(
        type(lightrag_server.auth_handler).verify_password.__globals__,
        "_DUMMY_VERIFY_SPEC",
        CHEAP_DUMMY_SPEC,
    )
    return lightrag_server, app


def _client_with_account(
    monkeypatch, username="admin", password="s3cret-plain", forwarded_allow_ips=None
):
    """Build a client whose auth_handler has a single configured account.

    ``forwarded_allow_ips`` wraps the app in uvicorn's proxy-headers middleware,
    trusting those peers the way ``FORWARDED_ALLOW_IPS`` does in production.
    """
    lightrag_server, app = _build_server(monkeypatch)
    monkeypatch.setattr(lightrag_server.auth_handler, "accounts", {username: password})
    if forwarded_allow_ips is not None:
        app = ProxyHeadersMiddleware(app, trusted_hosts=forwarded_allow_ips)
    return lightrag_server, TestClient(app)


def test_login_correct_password_returns_token(monkeypatch):
    _server, client = _client_with_account(monkeypatch)

    resp = client.post("/login", data={"username": "admin", "password": "s3cret-plain"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["access_token"]
    assert body["auth_mode"] == "enabled"


def test_login_wrong_password_is_401(monkeypatch):
    """A wrong password must be rejected. This also guards the ``await``: if the
    to_thread call were not awaited, ``password_ok`` would be a truthy coroutine
    and the wrong password would be accepted.
    """
    _server, client = _client_with_account(monkeypatch)

    resp = client.post("/login", data={"username": "admin", "password": "wrong"})

    assert resp.status_code == 401


def test_login_unknown_username_is_401(monkeypatch):
    _server, client = _client_with_account(monkeypatch)

    resp = client.post("/login", data={"username": "ghost", "password": "whatever"})

    assert resp.status_code == 401


def test_login_offloads_verification_to_thread(monkeypatch):
    """The bcrypt verification must run via asyncio.to_thread so it does not
    block the event loop (unauthenticated DoS surface, since every attempt now
    costs one bcrypt).
    """
    lightrag_server, _app = _build_server(monkeypatch)
    monkeypatch.setattr(
        lightrag_server.auth_handler, "accounts", {"admin": "s3cret-plain"}
    )

    offloaded = []
    real_to_thread = asyncio.to_thread

    async def spy(func, *args, **kwargs):
        offloaded.append(getattr(func, "__name__", func))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(lightrag_server.asyncio, "to_thread", spy)

    client = TestClient(_app)
    resp = client.post("/login", data={"username": "admin", "password": "s3cret-plain"})

    assert resp.status_code == 200
    assert "verify_password" in offloaded


def test_login_locks_out_after_max_failed_attempts(monkeypatch):
    monkeypatch.setenv("LOGIN_MAX_FAILED_ATTEMPTS", "3")
    monkeypatch.setenv("LOGIN_LOCKOUT_WINDOW_SECONDS", "300")
    _server, client = _client_with_account(monkeypatch)

    for _ in range(3):
        resp = client.post("/login", data={"username": "admin", "password": "bad"})
        assert resp.status_code == 401

    locked = client.post("/login", data={"username": "admin", "password": "bad"})
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) >= 1


def test_login_lockout_returns_429_without_bcrypt(monkeypatch):
    """A locked-out attempt must be rejected before the bcrypt verification, so
    lockout also caps the CPU/DoS cost of a login flood.
    """
    monkeypatch.setenv("LOGIN_MAX_FAILED_ATTEMPTS", "2")
    lightrag_server, app = _build_server(monkeypatch)
    monkeypatch.setattr(
        lightrag_server.auth_handler, "accounts", {"admin": "s3cret-plain"}
    )

    verify_calls = []
    real_to_thread = asyncio.to_thread

    async def spy(func, *args, **kwargs):
        verify_calls.append(getattr(func, "__name__", func))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(lightrag_server.asyncio, "to_thread", spy)

    client = TestClient(app)
    for _ in range(2):
        client.post("/login", data={"username": "admin", "password": "bad"})
    calls_before_lockout = len(verify_calls)

    resp = client.post("/login", data={"username": "admin", "password": "bad"})
    assert resp.status_code == 429
    assert len(verify_calls) == calls_before_lockout  # no bcrypt on the locked call


@pytest.mark.parametrize("username", ["admin", "ghost"])
def test_refused_logins_are_written_to_the_security_log(
    monkeypatch, tmp_path, username
):
    """Known or not, the username is logged only as its keyed hash, and an
    accepted login writes nothing."""
    path = tmp_path / "security.log"
    monkeypatch.setenv("SECURITY_LOG_FILE", str(path))
    monkeypatch.setenv("LOGIN_MAX_FAILED_ATTEMPTS", "1")
    server, client = _client_with_account(monkeypatch)
    try:
        client.post("/login", data={"username": "admin", "password": "s3cret-plain"})
        for _ in range(2):
            client.post("/login", data={"username": username, "password": "bad"})
    finally:
        server.configure_security_log(None)

    text = path.read_text()
    events = [json.loads(line) for line in text.splitlines()]
    assert [(e["event"], e["status"], e["route"]) for e in events] == [
        ("login_failed", 401, "/login"),
        ("login_locked", 429, "/login"),
    ]
    principals = {event["principal"] for event in events}
    assert principals == {server.auth_handler.security_principal(username)}
    assert username not in text and "bad" not in text


def test_login_success_resets_lockout(monkeypatch):
    """A successful login clears the failure counter. With max=2, the sequence
    fail, success, fail, fail must stay 401 throughout; without the reset the
    last attempt would be 429.
    """
    monkeypatch.setenv("LOGIN_MAX_FAILED_ATTEMPTS", "2")
    _server, client = _client_with_account(monkeypatch)

    def status(password):
        return client.post(
            "/login", data={"username": "admin", "password": password}
        ).status_code

    assert status("bad") == 401
    assert status("s3cret-plain") == 200  # resets the counter
    assert status("bad") == 401
    assert status("bad") == 401  # would be 429 if the success had not reset


@pytest.mark.parametrize(
    ("forwarded_allow_ips", "next_forwarded_for", "next_username", "expected"),
    [
        pytest.param(None, None, "bob", 401, id="other-username-same-ip"),
        pytest.param(
            "testclient", "198.51.100.7", "admin", 401, id="trusted-proxy-other-client"
        ),
        pytest.param(
            "127.0.0.1", "198.51.100.7", "admin", 429, id="untrusted-peer-forged-header"
        ),
    ],
)
def test_login_lockout_bucket_is_client_ip_and_username(
    monkeypatch, forwarded_allow_ips, next_forwarded_for, next_username, expected
):
    """The lockout bucket is the resolved client IP plus the username.

    Behind a peer listed in FORWARDED_ALLOW_IPS the client IP comes from
    X-Forwarded-For, so another client behind the same proxy keeps its own
    bucket; from an unlisted peer the header is ignored and cannot be used to
    leave a locked bucket.
    """
    monkeypatch.setenv("LOGIN_MAX_FAILED_ATTEMPTS", "2")
    _server, client = _client_with_account(  # only "admin" configured
        monkeypatch, forwarded_allow_ips=forwarded_allow_ips
    )
    locked_client = {"X-Forwarded-For": "198.51.100.6"}

    for _ in range(2):
        client.post(
            "/login",
            data={"username": "admin", "password": "bad"},
            headers=locked_client,
        )
    assert (
        client.post(
            "/login",
            data={"username": "admin", "password": "bad"},
            headers=locked_client,
        ).status_code
        == 429
    )

    headers = (
        {} if next_forwarded_for is None else {"X-Forwarded-For": next_forwarded_for}
    )
    assert (
        client.post(
            "/login",
            data={"username": next_username, "password": "bad"},
            headers=headers,
        ).status_code
        == expected
    )


async def test_login_concurrent_attempts_cannot_bypass_limit(monkeypatch):
    """Many simultaneous wrong-password requests must not all slip past the
    limiter while bcrypt is in flight (TOCTOU): at most max_attempts may reach
    verification, the rest must be rejected with 429.
    """
    monkeypatch.setenv("LOGIN_MAX_FAILED_ATTEMPTS", "5")
    lightrag_server, app = _build_server(monkeypatch)
    monkeypatch.setattr(
        lightrag_server.auth_handler, "accounts", {"admin": "s3cret-plain"}
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        responses = await asyncio.gather(
            *(
                client.post("/login", data={"username": "admin", "password": "bad"})
                for _ in range(40)
            )
        )

    codes = [r.status_code for r in responses]
    # At most max_attempts guesses reach bcrypt (401); everyone else is locked
    # out (429). Before the pre-reservation fix all 40 returned 401.
    assert codes.count(401) <= 5
    assert codes.count(429) >= 35
    assert codes.count(401) + codes.count(429) == 40


def test_failed_login_does_not_retain_the_submitted_username(monkeypatch):
    """A failed login must not keep a request-body-sized username in memory.

    Regression: the limiter stored ``client_ip:username`` verbatim, so an
    anonymous caller could retain almost the whole request-body ceiling per
    failed login, up to the key-count cap (memory exhaustion).
    """
    import inspect

    _server, app = _build_server(monkeypatch)
    monkeypatch.setattr(_server.auth_handler, "accounts", {"admin": "s3cret-plain"})
    route = next(r for r in app.routes if getattr(r, "path", "") == "/login")
    limiter = inspect.getclosurevars(route.endpoint).nonlocals["login_rate_limiter"]
    client = TestClient(app)

    for i in range(3):
        username = f"{i:04d}" + "A" * 500_000
        resp = client.post("/login", data={"username": username, "password": "bad"})
        assert resp.status_code == 401

    assert len(limiter._entries) == 3
    assert sum(len(slot) for slot in limiter._entries) == 3 * 32
