"""TOP_K / CHUNK_TOP_K fail-fast validation at server start."""

from __future__ import annotations

import sys

import pytest

from lightrag.api.config import parse_args

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("env_key", "value"),
    [("TOP_K", "0"), ("CHUNK_TOP_K", "-3")],
)
def test_non_positive_query_size_refuses_to_start(monkeypatch, env_key, value):
    """Each is the default of every query that names no size, and the core
    refuses a size below 1, so the server would fail every such query."""
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    monkeypatch.setenv("TOP_K", "11")
    monkeypatch.setenv("CHUNK_TOP_K", "7")
    monkeypatch.setenv(env_key, value)

    with pytest.raises(
        SystemExit, match=rf"^{env_key} must be a positive.*got {value}"
    ):
        parse_args()
