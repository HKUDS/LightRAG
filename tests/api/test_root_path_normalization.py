"""Unit tests for ``_RootPathNormalizationMiddleware``'s raw_path rebuild."""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("prefix", ["/site01", "/café", "/知识库"])
async def test_root_path_is_encoded_as_utf8_in_raw_path(monkeypatch, prefix):
    """ASGI raw_path is UTF-8 encoded, so the prepended prefix must be too.

    ``TestUvicornRootPathSemantics::test_mount_strip_mode_matches`` already
    drives the middleware through full-app routing, but only observes the
    HTTP status; this test pins the rebuilt scope's raw_path bytes directly.
    """
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    from lightrag.api.lightrag_server import _RootPathNormalizationMiddleware

    captured = {}

    async def dummy(scope, receive, send):
        captured.update(scope)

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        pass

    scope = {
        "type": "http",
        "root_path": prefix,
        "path": "/webui/",
        "raw_path": b"/webui/",
    }
    await _RootPathNormalizationMiddleware(dummy)(scope, receive, send)

    assert captured["path"] == prefix + "/webui/"
    assert captured["raw_path"] == (prefix + "/webui/").encode("utf-8")
