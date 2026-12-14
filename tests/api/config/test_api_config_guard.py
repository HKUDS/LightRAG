"""Offline tests for the LIGHTRAG_GUARD_* settings parsing (opt-in fastapi-guard)."""

from __future__ import annotations

import sys

import pytest

from lightrag.api.config import parse_args
from lightrag.api.security_guard import DEFAULT_EXCLUDE_PATHS

pytestmark = pytest.mark.offline

# (variable, attribute, default, override, parsed override). Each override differs
# from its default, so a variable that is not read at all goes red.
_SETTINGS = [
    ("ENABLED", "guard_enabled", False, "true", True),
    ("RATE_LIMIT", "guard_rate_limit", 600, "25", 25),
    ("RATE_LIMIT_WINDOW", "guard_rate_limit_window", 60, "7", 7),
    (
        "TRUSTED_PROXIES",
        "guard_trusted_proxies",
        "127.0.0.1,::1",
        "10.0.0.0/8",
        "10.0.0.0/8",
    ),
    ("TRUSTED_PROXY_DEPTH", "guard_trusted_proxy_depth", 1, "3", 3),
    ("WHITELIST", "guard_whitelist", "", "192.0.2.0/24", "192.0.2.0/24"),
    ("BLACKLIST", "guard_blacklist", "", "198.51.100.9", "198.51.100.9"),
    ("PENETRATION_DETECTION", "guard_penetration_detection", True, "false", False),
    ("SCAN_BODY", "guard_scan_body", False, "true", True),
    ("PASSIVE_MODE", "guard_passive_mode", False, "true", True),
    (
        "EXCLUDE_PATHS",
        "guard_exclude_paths",
        DEFAULT_EXCLUDE_PATHS,
        "/health",
        "/health",
    ),
]
_IDS = [setting[0] for setting in _SETTINGS]
_FIELDS = ("variable", "attribute", "default", "override", "parsed")


def _parse_guard_args(monkeypatch, variable: str, value: str | None):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    monkeypatch.setenv("LLM_BINDING", "openai")
    if value is None:
        monkeypatch.delenv(f"LIGHTRAG_GUARD_{variable}", raising=False)
    else:
        monkeypatch.setenv(f"LIGHTRAG_GUARD_{variable}", value)
    return parse_args()


@pytest.mark.parametrize(_FIELDS, _SETTINGS, ids=_IDS)
def test_guard_setting_default(
    monkeypatch, variable, attribute, default, override, parsed
):
    assert getattr(_parse_guard_args(monkeypatch, variable, None), attribute) == default


@pytest.mark.parametrize(_FIELDS, _SETTINGS, ids=_IDS)
def test_guard_setting_is_read_from_the_environment(
    monkeypatch, variable, attribute, default, override, parsed
):
    args = _parse_guard_args(monkeypatch, variable, override)

    assert getattr(args, attribute) == parsed
