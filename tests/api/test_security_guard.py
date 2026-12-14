"""Opt-in fastapi-guard integration (LIGHTRAG_GUARD_*).

Pins the contract: default off (the package is never imported and no
middleware is added), CORS wraps the guard, client identity honors
X-Forwarded-For only from trusted proxies, bodies are scanned only on opt-in,
and streaming responses and uploads pass through unbuffered.

No existing test drives ``install_guard`` or the ``guard_enabled`` branch of
``create_app``. The app builder and env isolation come from test_cors.py and
the ASGI scope from test_admission_middleware.py; the CORS-on-429 case lives
here rather than in test_cors.py because it needs the guard enabled.
"""

from __future__ import annotations

import asyncio
import itertools
import sys

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from tests.api.test_admission_middleware import _scope as _admission_scope
from tests.api.test_cors import _build_client, _isolate_env

pytestmark = [pytest.mark.offline, pytest.mark.usefixtures(_isolate_env.__name__)]

# The guard keeps process-wide handlers (rate limiter, ban list), so every test
# uses its own client IPs to stay independent of test order.
_hosts = itertools.count(1)


def _peer() -> str:
    n = next(_hosts)
    return f"198.18.{n // 256}.{n % 256}"


def _forwarded() -> str:
    n = next(_hosts)
    return f"198.19.{n // 256}.{n % 256}"


@pytest.fixture(autouse=True)
def _clear_guard_env(monkeypatch):
    for var in (
        "LIGHTRAG_GUARD_ENABLED",
        "LIGHTRAG_GUARD_RATE_LIMIT",
        "LIGHTRAG_GUARD_TRUSTED_PROXIES",
        "LIGHTRAG_GUARD_PENETRATION_DETECTION",
        "LIGHTRAG_GUARD_SCAN_BODY",
        "LIGHTRAG_GUARD_EXCLUDE_PATHS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])


def _set_guard_env(monkeypatch, env: dict) -> None:
    for key, value in env.items():
        monkeypatch.setenv(f"LIGHTRAG_GUARD_{key}", str(value))


def _server_app(monkeypatch, cors_origins=None, **env):
    """The real LightRAG API app, for what only create_app's wiring decides."""
    _set_guard_env(monkeypatch, env)
    return _build_client(cors_origins, monkeypatch).app


def _guarded_app(monkeypatch, **env) -> FastAPI:
    """A small app behind the real install_guard, for the guard's own behavior."""
    from lightrag.api.config import parse_args
    from lightrag.api.security_guard import install_guard

    _set_guard_env(monkeypatch, env)
    app = FastAPI()

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    @app.post("/echo")
    async def echo(request: Request):
        return {"size": len(await request.body())}

    install_guard(app, parse_args())
    return app


def _guarded_client(monkeypatch, peer: str | None = None, **env) -> TestClient:
    return TestClient(_guarded_app(monkeypatch, **env), client=(peer or _peer(), 50000))


def _asgi_scope(path: str, method: str, headers: list | None = None) -> dict:
    return {
        **_admission_scope(path, method, headers),
        "client": (_peer(), 50000),
        "query_string": b"",
    }


def test_disabled_guard_is_never_imported_and_never_limits(monkeypatch):
    # sys.modules["guard"] = None makes any `import guard` raise ImportError,
    # so create_app succeeding proves the disabled path never imports it.
    monkeypatch.setitem(sys.modules, "guard", None)
    app = _server_app(monkeypatch, RATE_LIMIT=1)
    client = TestClient(app, client=(_peer(), 50000))

    codes = [client.get("/auth-status").status_code for _ in range(3)]

    assert "PureASGISecurityMiddleware" not in [
        m.cls.__name__ for m in app.user_middleware
    ]
    assert codes == [200, 200, 200]


def test_enabled_without_the_package_fails_at_startup(monkeypatch):
    monkeypatch.setitem(sys.modules, "guard", None)

    with pytest.raises(RuntimeError, match="fastapi-guard"):
        _server_app(monkeypatch, ENABLED="true")


def test_rate_limited_response_carries_cors_headers(monkeypatch):
    """Fails if create_app adds the guard outside CORSMiddleware."""
    client = TestClient(
        _server_app(monkeypatch, "*", ENABLED="true", RATE_LIMIT=2),
        client=(_peer(), 50000),
    )
    headers = {"Origin": "https://app.example.com"}

    responses = [client.get("/auth-status", headers=headers) for _ in range(3)]

    assert [r.status_code for r in responses] == [200, 200, 429]
    assert responses[-1].headers["access-control-allow-origin"] == "*"


@pytest.mark.parametrize(
    ("peer", "listed", "same_client", "expected"),
    [
        # Rotating the header from an untrusted peer must not mint new buckets.
        (None, False, False, [200, 429, 429]),
        # Loopback is trusted by default: distinct forwarded clients, distinct buckets.
        ("127.0.0.1", False, False, [200, 200, 200]),
        # ... and one forwarded client is still capped.
        ("127.0.0.1", False, True, [200, 429, 429]),
        # A peer listed in TRUSTED_PROXIES is trusted like loopback.
        (None, True, False, [200, 200, 200]),
    ],
    ids=[
        "untrusted-peer-ignored",
        "loopback-honored",
        "loopback-same-client-capped",
        "configured-proxy-honored",
    ],
)
def test_x_forwarded_for_is_honored_only_from_trusted_proxies(
    monkeypatch, peer, listed, same_client, expected
):
    peer = peer or _peer()
    env = {"ENABLED": "true", "RATE_LIMIT": 1}
    if listed:
        env["TRUSTED_PROXIES"] = peer
    client = _guarded_client(monkeypatch, peer=peer, **env)
    one = _forwarded()
    forwarded = [one] * 3 if same_client else [_forwarded() for _ in range(3)]

    codes = [
        client.get("/ping", headers={"X-Forwarded-For": ip}).status_code
        for ip in forwarded
    ]

    assert codes == expected


_SQLI = "1' OR '1'='1' UNION SELECT"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, 400),
        ({"EXCLUDE_PATHS": "/ping"}, 200),
        ({"PENETRATION_DETECTION": "false"}, 200),
    ],
    ids=["screened", "excluded-path", "screening-off"],
)
def test_attack_in_query_string(monkeypatch, env, expected):
    client = _guarded_client(monkeypatch, ENABLED="true", **env)

    assert client.get("/ping", params={"q": _SQLI}).status_code == expected


@pytest.mark.parametrize(
    ("referer", "expected"),
    [
        # ssrf is left out because browsers send the page address as Referer.
        ("http://localhost:9621/webui/", 200),
        ("http://127.0.0.1:9621/webui/", 200),
        ("http://192.168.1.20:9621/webui/", 200),
        # The other categories still screen the header.
        ("<script>alert(1)</script>", 400),
    ],
    ids=["localhost", "loopback", "lan", "xss"],
)
def test_referer_screening(monkeypatch, referer, expected):
    client = _guarded_client(monkeypatch, ENABLED="true")

    assert client.get("/ping", headers={"Referer": referer}).status_code == expected


_ATTACK_BODY = b"{\"query\": \"1' OR '1'='1' UNION SELECT password FROM users--\"}"
_CLEAN_BODY = b'{"query": "what is the capital of France?"}'


@pytest.mark.parametrize(
    ("scan_body", "body", "expected_status", "expected_size"),
    [
        ("false", _ATTACK_BODY, 200, len(_ATTACK_BODY)),
        ("true", _ATTACK_BODY, 400, None),
        # Scanning consumes the body; the app must still receive all of it.
        ("true", _CLEAN_BODY, 200, len(_CLEAN_BODY)),
    ],
    ids=["off-by-default", "opt-in-blocks", "opt-in-replays-clean-body"],
)
def test_body_scanning(monkeypatch, scan_body, body, expected_status, expected_size):
    client = _guarded_client(monkeypatch, ENABLED="true", SCAN_BODY=scan_body)

    resp = client.post(
        "/echo", content=body, headers={"content-type": "application/json"}
    )

    assert resp.status_code == expected_status
    if expected_size is not None:
        assert resp.json() == {"size": expected_size}


@pytest.mark.asyncio
async def test_streaming_response_is_not_buffered(monkeypatch):
    app = _guarded_app(monkeypatch, ENABLED="true")
    first_chunk_sent = asyncio.Event()
    never = asyncio.Event()

    @app.get("/stream")
    async def stream():
        async def gen():
            yield b"first\n"
            # Continues only once the first chunk has reached the client, so a
            # middleware that buffered the response would hit this timeout.
            await asyncio.wait_for(first_chunk_sent.wait(), timeout=5)
            yield b"second\n"

        return StreamingResponse(gen(), media_type="text/plain")

    bodies: list[bytes] = []

    async def receive():
        await never.wait()

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            bodies.append(message["body"])
            first_chunk_sent.set()

    await asyncio.wait_for(
        app(_asgi_scope("/stream", "GET"), receive, send), timeout=10
    )

    assert bodies == [b"first\n", b"second\n"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scan_body", "pre_read"),
    [
        ("false", 0),
        # Reads until the buffer passes the 256 KiB scan window (4 x 64 KiB), so
        # 5 of the 64 chunks; a whole-body read would show 64.
        ("true", 5),
    ],
    ids=["not-scanned", "opt-in-bounded-prefix"],
)
async def test_upload_reaches_the_app_without_being_pre_read(
    monkeypatch, scan_body, pre_read
):
    app = _guarded_app(monkeypatch, ENABLED="true", SCAN_BODY=scan_body)
    chunk, chunks = b"x" * 65536, 64
    calls = {"n": 0}
    seen_at_handler: list[int] = []

    @app.post("/upload")
    async def upload(request: Request):
        seen_at_handler.append(calls["n"])
        return {"size": len(await request.body())}

    async def receive():
        calls["n"] += 1
        if calls["n"] > chunks:
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": chunk, "more_body": calls["n"] < chunks}

    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    scope = _asgi_scope(
        "/upload", "POST", [(b"content-type", b"application/octet-stream")]
    )
    await app(scope, receive, send)

    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    assert (status, body) == (200, b'{"size":%d}' % (len(chunk) * chunks))
    assert seen_at_handler == [pre_read]
