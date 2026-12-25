"""Tests for credential-gated configuration disclosure on ``GET /health``.

Issue #3294: ``/health`` is whitelisted by default so it answers unauthenticated
liveness probes (HTTP 200). It must therefore reveal sensitive runtime
configuration (filesystem paths, LLM/embedding provider + model + host, storage
backends, queue status, ...) ONLY to authenticated callers. These tests pin
that behavior across the three authentication modes:

- fully open (no AUTH_ACCOUNTS, no API key): everything is open anyway, so the
  full configuration is returned to every caller.
- password auth (AUTH_ACCOUNTS): only a valid non-guest JWT (or a configured
  API key) unlocks the configuration; anonymous probes get liveness only.
- API-key-only: only a valid X-API-Key unlocks the configuration.

In every case ``/health`` returns HTTP 200 so external liveness probes keep
working.
"""

import sys
from unittest.mock import AsyncMock

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient


pytestmark = pytest.mark.offline

# Fields that must NEVER appear in an unauthenticated response.
_SENSITIVE_TOP_LEVEL = ("working_directory", "input_directory", "configuration")
# Liveness fields that must always be present (safe; already exposed by the
# unauthenticated /auth-status endpoint or pure liveness signals).
_LIVENESS_FIELDS = ("status", "auth_mode", "core_version", "api_version")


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
    monkeypatch.setenv("WHITELIST_PATHS", "/health/*,/api/*")
    monkeypatch.setenv("LLM_BINDING", "ollama")
    monkeypatch.setenv("EMBEDDING_BINDING", "ollama")
    # Part of the minimal viable server config since create_app began
    # refusing to start without a named embedding model. The ollama
    # binding's own default, so no EMBEDDING_DIM is implied.
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3:latest")

    import lightrag.api.config as config

    monkeypatch.setattr(config, "_global_args", None)
    monkeypatch.setattr(config, "_initialized", False)


class _FakeLightRAG:
    """Minimal stand-in implementing the async surface /health touches."""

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

    # /health/ready: the report the next check returns (or the exception it
    # raises), and the timeouts it was called with.
    health_report: dict | Exception = {"ready": True, "storages": {}}
    health_timeouts: list[float] = []

    async def ahealth_check(self, timeout=5.0):
        type(self).health_timeouts.append(timeout)
        if isinstance(self.health_report, Exception):
            raise self.health_report
        return self.health_report


class _FakeOllamaAPI:
    def __init__(self, *_args, **_kwargs):
        self.router = APIRouter()


def _build_client(monkeypatch, *, api_key=None, pipeline_status=None):
    """Build a /health-capable TestClient with all backend I/O mocked out."""
    from lightrag.api.config import parse_args, initialize_config

    original_argv = sys.argv.copy()
    try:
        sys.argv = ["lightrag-server"]
        args = parse_args()
    finally:
        sys.argv = original_argv
    if api_key is not None:
        args.key = api_key
    initialize_config(args, force=True)

    import lightrag.api.lightrag_server as lightrag_server

    monkeypatch.setattr(lightrag_server, "LightRAG", _FakeLightRAG)
    monkeypatch.setattr(lightrag_server, "check_frontend_build", lambda: (True, False))
    monkeypatch.setattr(
        lightrag_server, "create_document_routes", lambda *_a, **_k: APIRouter()
    )
    monkeypatch.setattr(
        lightrag_server, "create_query_routes", lambda *_a, **_k: APIRouter()
    )
    monkeypatch.setattr(
        lightrag_server, "create_graph_routes", lambda *_a, **_k: APIRouter()
    )
    monkeypatch.setattr(lightrag_server, "OllamaAPI", _FakeOllamaAPI)
    monkeypatch.setattr(
        lightrag_server,
        "get_namespace_data",
        AsyncMock(
            return_value=(
                {"busy": False} if pipeline_status is None else pipeline_status
            )
        ),
    )
    monkeypatch.setattr(lightrag_server, "get_default_workspace", lambda: "default")
    monkeypatch.setattr(
        lightrag_server,
        "cleanup_keyed_lock",
        lambda: {"cleanup_performed": {}, "current_status": {}},
    )

    app = lightrag_server.create_app(args)
    return TestClient(app)


def _set_auth_mode(monkeypatch, *, auth_configured):
    """Override the module-level auth flags the /health gate reads at runtime.

    Also pin a whitelist that exempts /health so combined_auth keeps returning
    200 for anonymous callers (the gate, not combined_auth, hides the config).
    """
    import lightrag.api.utils_api as utils_api

    monkeypatch.setattr(utils_api, "auth_configured", auth_configured)
    monkeypatch.setattr(
        utils_api, "whitelist_patterns", [("/health", True), ("/api", True)]
    )


def _assert_liveness_only(body):
    for field in _LIVENESS_FIELDS:
        assert field in body, f"liveness field {field!r} missing"
    for field in _SENSITIVE_TOP_LEVEL:
        assert field not in body, f"sensitive field {field!r} leaked"


def _assert_full_config(body):
    assert "configuration" in body
    assert "working_directory" in body
    assert "llm_binding" in body["configuration"]


# --------------------------------------------------------------------------- #
# Fully open mode: everything is open, so config is returned to everyone.
# --------------------------------------------------------------------------- #
def test_open_mode_returns_full_config_to_anonymous(monkeypatch):
    client = _build_client(monkeypatch)
    _set_auth_mode(monkeypatch, auth_configured=False)

    resp = client.get("/health")

    assert resp.status_code == 200
    _assert_full_config(resp.json())


def test_health_reads_pipeline_status_with_one_snapshot(monkeypatch):
    class SnapshotOnlyStatus(dict):
        copy_calls = 0

        def copy(self):
            self.copy_calls += 1
            return dict.copy(self)

        def get(self, *_args, **_kwargs):
            raise AssertionError("/health must not issue per-field proxy gets")

    status = SnapshotOnlyStatus(
        {
            "busy": False,
            "scanning": False,
            "destructive_busy": False,
            "pending_enqueues": 0,
        }
    )
    client = _build_client(monkeypatch, pipeline_status=status)
    _set_auth_mode(monkeypatch, auth_configured=False)

    response = client.get("/health")

    assert response.status_code == 200
    assert status.copy_calls == 1


# --------------------------------------------------------------------------- #
# Password auth: anonymous gets liveness only; a valid token unlocks config.
# --------------------------------------------------------------------------- #
def test_password_mode_anonymous_gets_liveness_only(monkeypatch):
    client = _build_client(monkeypatch)
    _set_auth_mode(monkeypatch, auth_configured=True)

    resp = client.get("/health")

    assert resp.status_code == 200  # liveness probe must stay green
    _assert_liveness_only(resp.json())


def test_password_mode_valid_token_unlocks_config(monkeypatch):
    import lightrag.api.utils_api as utils_api

    client = _build_client(monkeypatch)
    _set_auth_mode(monkeypatch, auth_configured=True)
    monkeypatch.setattr(
        utils_api.auth_handler,
        "validate_token",
        lambda token: (
            {"username": "admin", "role": "user"}
            if token == "valid-user-token"
            else (_ for _ in ()).throw(ValueError("bad token"))
        ),
    )

    resp = client.get("/health", headers={"Authorization": "Bearer valid-user-token"})

    assert resp.status_code == 200
    _assert_full_config(resp.json())


def test_password_mode_guest_token_stays_liveness_only(monkeypatch):
    import lightrag.api.utils_api as utils_api

    client = _build_client(monkeypatch)
    _set_auth_mode(monkeypatch, auth_configured=True)
    monkeypatch.setattr(
        utils_api.auth_handler,
        "validate_token",
        lambda token: {"username": "guest", "role": "guest"},
    )

    resp = client.get("/health", headers={"Authorization": "Bearer guest-token"})

    assert resp.status_code == 200
    _assert_liveness_only(resp.json())


# --------------------------------------------------------------------------- #
# API-key-only mode: only a valid X-API-Key unlocks the configuration.
# --------------------------------------------------------------------------- #
def test_api_key_mode_anonymous_gets_liveness_only(monkeypatch):
    client = _build_client(monkeypatch, api_key="secret-key")
    _set_auth_mode(monkeypatch, auth_configured=False)

    resp = client.get("/health")

    assert resp.status_code == 200
    _assert_liveness_only(resp.json())


def test_api_key_mode_valid_key_unlocks_config(monkeypatch):
    client = _build_client(monkeypatch, api_key="secret-key")
    _set_auth_mode(monkeypatch, auth_configured=False)

    resp = client.get("/health", headers={"X-API-Key": "secret-key"})

    assert resp.status_code == 200
    _assert_full_config(resp.json())


# --------------------------------------------------------------------------- #
# Combined mode (AUTH_ACCOUNTS + LIGHTRAG_API_KEY): either a valid JWT or a
# valid X-API-Key unlocks the configuration; an anonymous probe gets liveness.
# --------------------------------------------------------------------------- #
def test_combined_mode_anonymous_gets_liveness_only(monkeypatch):
    client = _build_client(monkeypatch, api_key="secret-key")
    _set_auth_mode(monkeypatch, auth_configured=True)

    resp = client.get("/health")

    assert resp.status_code == 200
    _assert_liveness_only(resp.json())


def test_combined_mode_valid_api_key_unlocks_config(monkeypatch):
    client = _build_client(monkeypatch, api_key="secret-key")
    _set_auth_mode(monkeypatch, auth_configured=True)

    resp = client.get("/health", headers={"X-API-Key": "secret-key"})

    assert resp.status_code == 200
    _assert_full_config(resp.json())


# --------------------------------------------------------------------------- #
# /health/ready: storage readiness, 200/503, details only when authenticated.
# --------------------------------------------------------------------------- #
_READY_REPORT = {
    "ready": True,
    "storages_status": "initialized",
    "storages": {
        "doc_status": {
            "backend": "PGDocStatusStorage",
            "ok": True,
            "probed": True,
            "latency_ms": 1.5,
        }
    },
}
_NOT_READY_REPORT = {
    "ready": False,
    "storages_status": "initialized",
    "storages": {
        "chunk_entity_relation_graph": {
            "backend": "Neo4JStorage",
            "ok": False,
            "error_type": "ServiceUnavailable",
            "error": "Couldn't connect",
            "latency_ms": 3.0,
        }
    },
}


@pytest.mark.parametrize(
    "report, status_code, status, public",
    [
        pytest.param(_READY_REPORT, 200, "ready", True, id="ready"),
        pytest.param(_NOT_READY_REPORT, 503, "not_ready", True, id="not-ready"),
        pytest.param(_READY_REPORT, 200, "ready", False, id="liveness-only"),
    ],
)
def test_readiness_status_and_disclosure(
    monkeypatch, report, status_code, status, public
):
    monkeypatch.setenv("HEALTH_READY_TIMEOUT", "2.5")
    monkeypatch.setattr(_FakeLightRAG, "health_report", report)
    monkeypatch.setattr(_FakeLightRAG, "health_timeouts", [])
    client = _build_client(monkeypatch, api_key="secret-key")
    _set_auth_mode(monkeypatch, auth_configured=False)

    if not public:
        import lightrag.api.utils_api as utils_api

        monkeypatch.setattr(utils_api, "whitelist_patterns", [("/health", False)])

    anonymous = client.get("/health/ready")
    if public:
        assert anonymous.status_code == status_code
        assert anonymous.json() == {"status": status}
        assert anonymous.headers["cache-control"] == "no-store"
    else:
        assert anonymous.status_code == 403
        assert _FakeLightRAG.health_timeouts == []

    authenticated = client.get("/health/ready", headers={"X-API-Key": "secret-key"})

    assert authenticated.status_code == status_code
    assert authenticated.json() == {
        "status": status,
        "storages_status": "initialized",
        "storages": report["storages"],
    }
    assert _FakeLightRAG.health_timeouts == [2.5] * (2 if public else 1)


def test_readiness_check_that_raises_is_not_ready(monkeypatch):
    monkeypatch.setattr(_FakeLightRAG, "health_report", RuntimeError("boom"))
    client = _build_client(monkeypatch)
    _set_auth_mode(monkeypatch, auth_configured=False)

    resp = client.get("/health/ready")

    assert resp.status_code == 503
    assert resp.json() == {
        "status": "not_ready",
        "reason": "check failed: RuntimeError",
    }
