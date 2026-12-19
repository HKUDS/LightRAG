"""The ``mineru`` block of the /health snapshot (``_build_mineru_status``).

local_v1 projects the V1 knobs (v1_tier / v1_ocr_mode / page_ranges) against
MINERU_LOCAL_ENDPOINT; the official and local projections keep their existing
key sets so the health contract for legacy modes is unchanged.
"""

from __future__ import annotations

import importlib
import sys

import pytest

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_server = importlib.import_module("lightrag.api.lightrag_server")
sys.argv = _original_argv

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("mode", ["local_v1", "local_tasks"])
def test_v1_family_reports_endpoint_and_v1_options(monkeypatch, mode):
    monkeypatch.setenv("MINERU_API_MODE", mode)
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://mineru.test:8000")
    monkeypatch.setenv("MINERU_V1_TIER", "advanced")
    monkeypatch.setenv("MINERU_V1_OCR_MODE", "ocr")
    monkeypatch.setenv("MINERU_PAGE_RANGES", "1-5,8")
    status = _server._build_mineru_status()
    assert status["api_mode"] == mode
    assert status["endpoint"] == "http://mineru.test:8000"
    assert status["options"] == {
        "v1_tier": "advanced",
        "v1_ocr_mode": "ocr",
        "page_ranges": "1-5,8",
    }


@pytest.mark.parametrize("mode", ["local_v1", "local_tasks"])
def test_v1_family_defaults(monkeypatch, mode):
    monkeypatch.setenv("MINERU_API_MODE", mode)
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://mineru.test:8000")
    monkeypatch.delenv("MINERU_PAGE_RANGES", raising=False)
    status = _server._build_mineru_status()
    assert status["options"] == {
        "v1_tier": "",
        "v1_ocr_mode": "auto",
        "page_ranges": "",
    }


def test_official_projection_unchanged(monkeypatch):
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_OFFICIAL_ENDPOINT", "https://mineru.net")
    status = _server._build_mineru_status()
    assert status["endpoint"] == "https://mineru.net"
    assert set(status["options"]) == {
        "language",
        "enable_table",
        "enable_formula",
        "model_version",
        "is_ocr",
    }


def test_local_projection_unchanged(monkeypatch):
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://mineru.test:8000")
    status = _server._build_mineru_status()
    assert status["endpoint"] == "http://mineru.test:8000"
    assert set(status["options"]) == {
        "language",
        "enable_table",
        "enable_formula",
        "local_backend",
        "local_parse_method",
        "local_image_analysis",
    }


def test_no_mode_reports_empty_block(monkeypatch):
    monkeypatch.delenv("MINERU_API_MODE", raising=False)
    assert _server._build_mineru_status() == {
        "endpoint": "",
        "api_mode": None,
        "options": {},
    }
