"""The security event log: which refusals write an event, and what it says.

The credential cases go through the real auth dependencies behind the real
middleware, so each one pins the reason together with the status the client got.
The ``/login`` events are pinned on the full server in ``test_login_route.py``.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import sys

import jwt
import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from tests.api.test_admission_middleware import _Downstream, _rag, _Recorder, _scope
from tests.api.test_startup_errors import restored_loggers

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_utils_api = importlib.import_module("lightrag.api.utils_api")
_events = importlib.import_module("lightrag.api.security_events")
_log_middleware = importlib.import_module("lightrag.api.security_log_middleware")
_admission_middleware = importlib.import_module("lightrag.api.admission_middleware")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

API_KEY = "the-operators-secret-api-key"


@pytest.fixture
def security_log(tmp_path):
    path = tmp_path / "logs" / "security.log"
    _events.configure_security_log(str(path))
    yield path
    _events.configure_security_log(None)


def _read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _client(monkeypatch, *, accounts: bool, api_key: str | None) -> TestClient:
    handler = _utils_api.auth_handler
    monkeypatch.setattr(handler, "accounts", {"alice": "current"} if accounts else {})
    monkeypatch.setattr(_utils_api, "auth_configured", accounts)
    monkeypatch.setattr(_utils_api, "whitelist_patterns", [])

    app = FastAPI()
    enforced = Depends(_utils_api.get_combined_auth_dependency(api_key))
    ollama = Depends(
        _utils_api.get_combined_auth_dependency(api_key, accept_bearer_api_key=True)
    )

    @app.get("/documents/track_status/{track_id}", dependencies=[enforced])
    async def track_status(track_id: str):
        return {}

    @app.get("/api/tags", dependencies=[ollama])
    async def tags():
        return {}

    @app.get("/health")
    async def health(_=Depends(_utils_api.get_auth_status_dependency(api_key))):
        return {}

    @app.post("/documents/scan", dependencies=[enforced])
    async def scan(status: int):
        raise HTTPException(status_code=status)

    @app.get("/documents/scan", dependencies=[enforced])
    async def not_an_admission(status: int):
        raise HTTPException(status_code=status)

    app.add_middleware(_log_middleware.SecurityLogMiddleware)
    return TestClient(app, client=("203.0.113.9", 1234))


def _token(monkeypatch, kind: str) -> str:
    handler = _utils_api.auth_handler
    if kind == "revoked":
        with monkeypatch.context() as patch:
            patch.setattr(handler, "accounts", {"alice": "replaced"})
            return handler.create_token("alice")
    if kind == "guest":
        return handler.create_token("guest", role="guest")
    if kind == "expired":
        return handler.create_token("alice", custom_expire_hours=-1)
    if kind == "signature":
        return jwt.encode(
            {"sub": "alice", "exp": 4102444800}, "x" * 32, algorithm="HS256"
        )
    return {"valid": handler.create_token("alice")}.get(kind, kind)


def _principal(username: str) -> str:
    return hmac.new(
        _utils_api.auth_handler.secret.encode(),
        b"lightrag-security-principal-v1" + username.encode(),
        hashlib.sha256,
    ).hexdigest()[:16]


TRACK = "/documents/track_status/{track_id}"


@pytest.mark.parametrize(
    "accounts,api_key,route,token,key,status,event,reason,principal",
    [
        # fmt: off
        pytest.param(
            True,
            None,
            TRACK,
            "expired",
            None,
            401,
            "token_expired",
            "expired",
            None,
            id="expired",
        ),
        pytest.param(
            True,
            None,
            TRACK,
            "signature",
            None,
            401,
            "token_invalid",
            "signature",
            None,
            id="forged",
        ),
        pytest.param(
            True,
            None,
            TRACK,
            "not-a-jwt",
            None,
            401,
            "token_invalid",
            "malformed",
            None,
            id="malformed",
        ),
        pytest.param(
            True,
            None,
            TRACK,
            "revoked",
            None,
            401,
            "token_invalid",
            "revoked",
            "alice",
            id="revoked",
        ),
        pytest.param(
            True,
            None,
            TRACK,
            "guest",
            None,
            401,
            "token_invalid",
            "revoked",
            None,
            id="guest-token-with-accounts",
        ),
        pytest.param(
            False,
            API_KEY,
            TRACK,
            None,
            "wrong",
            403,
            "api_key_invalid",
            "mismatch",
            None,
            id="wrong-key",
        ),
        pytest.param(
            True,
            API_KEY,
            TRACK,
            None,
            "wrong",
            401,
            "api_key_invalid",
            "mismatch",
            None,
            id="wrong-key-with-accounts",
        ),
        pytest.param(
            True,
            API_KEY,
            "/api/tags",
            "wrong",
            None,
            401,
            "api_key_invalid",
            "mismatch",
            None,
            id="wrong-bearer-key",
        ),
        pytest.param(
            True,
            API_KEY,
            "/api/tags",
            "expired",
            None,
            401,
            "token_expired",
            "expired",
            None,
            id="expired-on-a-bearer-key-route",
        ),
        pytest.param(
            True,
            None,
            "/health",
            "expired",
            None,
            200,
            "token_expired",
            "expired",
            None,
            id="health-expired",
        ),
        pytest.param(
            True,
            API_KEY,
            "/health",
            None,
            "wrong",
            200,
            "api_key_invalid",
            "mismatch",
            None,
            id="health-wrong-key",
        ),
        # fmt: on
    ],
)
def test_refused_credential_writes_one_event(
    monkeypatch,
    security_log,
    accounts,
    api_key,
    route,
    token,
    key,
    status,
    event,
    reason,
    principal,
):
    client = _client(monkeypatch, accounts=accounts, api_key=api_key)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {_token(monkeypatch, token)}"
    if key:
        headers["X-API-Key"] = key

    url = route.replace("{track_id}", "private-id") + "?label=private-query"
    response = client.get(url, headers=headers)

    assert response.status_code == status
    (written,) = _read(security_log)
    assert written.pop("ts").endswith("+00:00")
    assert written == {
        "event": event,
        "client_ip": "203.0.113.9",
        "principal": principal and _principal(principal),
        "method": "GET",
        "route": route,
        "status": status,
        "reason": reason,
    }


@pytest.mark.parametrize("route", ["/documents/track_status/x", "/health"])
@pytest.mark.parametrize(
    "token,key",
    [
        pytest.param("valid", None, id="token"),
        pytest.param("valid", "wrong", id="token-and-wrong-key"),
        pytest.param(None, API_KEY, id="key"),
        pytest.param(None, None, id="no-credential"),
    ],
)
def test_accepted_or_absent_credential_writes_nothing(
    monkeypatch, security_log, route, token, key
):
    client = _client(monkeypatch, accounts=True, api_key=API_KEY)
    headers = {"X-API-Key": key} if key else {}
    if token:
        headers["Authorization"] = f"Bearer {_token(monkeypatch, token)}"

    response = client.get(route, headers=headers)

    refused = route != "/health" and not (token or key)
    assert response.status_code == (401 if refused else 200)
    assert _read(security_log) == []


@pytest.mark.parametrize(
    "accounts,api_key,credential,principal",
    [
        pytest.param(True, None, "valid", "alice", id="account"),
        pytest.param(False, API_KEY, "key", "api_key", id="api-key"),
        pytest.param(False, None, "guest", "guest", id="guest"),
        pytest.param(False, None, None, "guest", id="open-server"),
    ],
)
@pytest.mark.parametrize("status,reason", [(429, "capacity"), (503, "unavailable")])
def test_refused_admission_names_the_caller(
    monkeypatch,
    security_log,
    accounts,
    api_key,
    credential,
    principal,
    status,
    reason,
):
    client = _client(monkeypatch, accounts=accounts, api_key=api_key)
    headers = {}
    if credential == "key":
        headers["X-API-Key"] = API_KEY
    elif credential:
        headers["Authorization"] = f"Bearer {_token(monkeypatch, credential)}"

    # Only the refusal of new work counts: another status, or another method on
    # the same path, is not an admission decision.
    client.post("/documents/scan", params={"status": 409}, headers=headers)
    client.get("/documents/scan", params={"status": status}, headers=headers)
    client.post("/documents/scan", params={"status": status}, headers=headers)

    (written,) = _read(security_log)
    assert (written["event"], written["reason"]) == ("admission_refused", reason)
    assert (written["route"], written["status"]) == ("/documents/scan", status)
    assert written["principal"] == (
        _principal("alice") if principal == "alice" else principal
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key,status,event,principal",
    [
        pytest.param(API_KEY, 429, "admission_refused", "api_key", id="over-capacity"),
        pytest.param("wrong", 401, "api_key_invalid", None, id="wrong-key"),
    ],
)
async def test_refusal_before_the_router_is_logged(
    monkeypatch, security_log, key, status, event, principal
):
    """The admission middleware answers before a route is matched, so the path
    stands in for the route, without the server's own prefix."""
    monkeypatch.setattr(_utils_api, "auth_configured", False)
    monkeypatch.setattr(_utils_api, "whitelist_patterns", [])
    rag = await _rag(capacity=1, active=1)
    downstream = _Downstream()
    app = _log_middleware.SecurityLogMiddleware(
        _admission_middleware.AdmissionMiddleware(
            downstream, rag_getter=lambda: rag, api_key=API_KEY, api_prefix="/site01"
        ),
        api_prefix="/site01",
    )
    recorder = _Recorder()

    await app(
        {
            **_scope(headers=[(b"x-api-key", key.encode())]),
            "path": "/site01/documents/upload",
            "root_path": "/site01",
        },
        recorder.receive,
        recorder.send,
    )

    assert (recorder.status, downstream.calls) == (status, 0)
    (written,) = _read(security_log)
    assert (written["event"], written["status"]) == (event, status)
    assert (written["route"], written["principal"]) == ("/documents/upload", principal)
    assert written["client_ip"] is None


def test_gunicorn_workers_keep_the_security_log(monkeypatch, security_log):
    """``post_fork`` hands the ``lightrag.*`` loggers to the main log file."""
    from lightrag.api import gunicorn_config

    monkeypatch.setattr(gunicorn_config, "log_file_path", str(security_log) + ".main")
    with restored_loggers("uvicorn", "lightrag"):
        gunicorn_config.post_fork(server=None, worker=None)
        client = _client(monkeypatch, accounts=False, api_key=API_KEY)
        client.get("/health", headers={"X-API-Key": "wrong"})

    assert [event["event"] for event in _read(security_log)] == ["api_key_invalid"]


def test_log_follows_a_rotated_file(monkeypatch, security_log):
    client = _client(monkeypatch, accounts=False, api_key=API_KEY)
    client.get("/health", headers={"X-API-Key": "first"})
    rotated = security_log.rename(security_log.with_suffix(".1"))

    client.get("/health", headers={"X-API-Key": "second"})

    assert (len(_read(rotated)), len(_read(security_log))) == (1, 1)
