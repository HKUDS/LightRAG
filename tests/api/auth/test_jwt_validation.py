"""Offline guards that forged or tampered JWTs are rejected after a PyJWT upgrade."""

import base64
import importlib
import json
import sys
from types import SimpleNamespace

import jwt
import pytest
from fastapi import HTTPException

_SECRET = "test-jwt-secret-that-is-at-least-32-bytes"


@pytest.fixture
def make_handler(monkeypatch):
    """Build an AuthHandler for the given AUTH_ACCOUNTS and TOKEN_SECRET.

    Each call stands for one server start: AUTH_ACCOUNTS is read only there.
    """
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]
    try:
        config = importlib.import_module("lightrag.api.config")
    finally:
        sys.argv = original_argv

    def settings(accounts, secret):
        return SimpleNamespace(
            token_secret=secret,
            jwt_algorithm="HS256",
            token_expire_hours=48,
            guest_token_expire_hours=24,
            auth_accounts=accounts,
        )

    # The module builds its own AuthHandler at import time.
    monkeypatch.setattr(config, "global_args", settings("admin:admin_pass", _SECRET))
    sys.modules.pop("lightrag.api.auth", None)
    auth = importlib.import_module("lightrag.api.auth")

    def build(accounts="admin:admin_pass", secret=_SECRET):
        monkeypatch.setattr(auth, "global_args", settings(accounts, secret))
        return auth.AuthHandler()

    yield build
    sys.modules.pop("lightrag.api.auth", None)


@pytest.fixture
def handler(make_handler):
    return make_handler()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _valid_account_payload(handler) -> dict:
    """Claims the handler accepts once correctly signed, so each forgery test
    below fails on the one property it corrupts, not on the account check."""
    return {
        "sub": "admin",
        "role": "user",
        "exp": 4102444800,
        "cred": handler._credential_version("admin"),
    }


def _assert_rejected(handler, token: str, reason: str) -> None:
    """The reason is for the security log; the client sees one answer for all."""
    with pytest.raises(HTTPException) as exc_info:
        handler.validate_token(token)
    assert (exc_info.value.status_code, exc_info.value.detail) == (401, "Invalid token")
    assert exc_info.value.reason == reason


@pytest.mark.offline
def test_valid_token_round_trips(handler):
    token = handler.create_token("admin", role="user")

    info = handler.validate_token(token)

    assert info["username"] == "admin"
    assert info["role"] == "user"
    # The base payload of the forgery tests below is valid once signed, so
    # each of them fails only on the property it corrupts.
    signed = jwt.encode(_valid_account_payload(handler), _SECRET, algorithm="HS256")
    assert handler.validate_token(signed)["username"] == "admin"


@pytest.mark.offline
@pytest.mark.parametrize(
    "accounts_after_restart",
    [
        pytest.param("other:other_pass", id="account-removed"),
        pytest.param("admin:rotated_pass,other:other_pass", id="password-changed"),
    ],
)
def test_account_change_revokes_issued_tokens(make_handler, accounts_after_restart):
    """Removing an account or changing its password ends its issued sessions.

    The signing secret is unchanged, so only the account check can refuse it.
    """
    token = make_handler("admin:admin_pass,other:other_pass").create_token("admin")
    restarted = make_handler(accounts_after_restart)

    _assert_rejected(restarted, token, "revoked")
    assert restarted.validate_token(restarted.create_token("other"))["username"] == (
        "other"
    )


@pytest.mark.offline
@pytest.mark.parametrize(
    "cred",
    [
        pytest.param(None, id="missing-pre-upgrade-token"),
        pytest.param("0" * 64, id="wrong"),
        pytest.param("\u00e9" * 64, id="non-ascii-is-401-not-500"),
        pytest.param(["x"], id="non-string"),
    ],
)
def test_signed_token_with_bad_credential_version_is_rejected(handler, cred):
    payload = {"sub": "admin", "role": "user", "exp": 4102444800}
    if cred is not None:
        payload["cred"] = cred

    token = jwt.encode(payload, _SECRET, algorithm="HS256")
    _assert_rejected(handler, token, "revoked")


@pytest.mark.offline
def test_credential_version_claim_is_keyed_by_the_token_secret(make_handler):
    """The claim is readable by the token holder, so it must not be a plain
    digest of the password: the same account under another TOKEN_SECRET must
    yield a different value.
    """
    claims = [
        jwt.decode(
            make_handler(secret=secret).create_token("admin"),
            secret,
            algorithms=["HS256"],
        )["cred"]
        for secret in (_SECRET, "another-jwt-secret-that-is-32-bytes-long")
    ]

    assert claims[0] != claims[1]


@pytest.mark.offline
def test_tampered_signature_is_rejected(handler):
    header, payload, signature = handler.create_token("admin").split(".")
    flipped = ("A" if signature[0] != "A" else "B") + signature[1:]

    _assert_rejected(handler, ".".join([header, payload, flipped]), "signature")


@pytest.mark.offline
def test_token_signed_with_other_secret_is_rejected(handler):
    forged = jwt.encode(
        _valid_account_payload(handler),
        "some-other-secret-that-is-32-bytes-long",
        algorithm="HS256",
    )

    _assert_rejected(handler, forged, "signature")


@pytest.mark.offline
def test_unsigned_alg_none_token_is_rejected(handler):
    header = _b64(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    payload = _b64(json.dumps(_valid_account_payload(handler)).encode())

    _assert_rejected(handler, f"{header}.{payload}.", "malformed")


@pytest.mark.offline
def test_swapped_payload_with_old_signature_is_rejected(handler):
    header, _, signature = handler.create_token("admin").split(".")
    forged_payload = _b64(json.dumps(_valid_account_payload(handler)).encode())

    _assert_rejected(
        handler, ".".join([header, forged_payload, signature]), "signature"
    )
