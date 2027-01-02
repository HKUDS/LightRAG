"""``lightrag-gunicorn`` builds a ``bind`` value Gunicorn can parse."""

from __future__ import annotations

import sys

import pytest

if sys.platform == "win32":  # pragma: no cover - import-time guard
    pytest.skip(
        "gunicorn.util imports fcntl, so this module cannot even be collected "
        "on Windows, where lightrag-gunicorn does not run",
        allow_module_level=True,
    )

from gunicorn.util import parse_address

from lightrag.api.run_with_gunicorn import _gunicorn_bind

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "host, bind, parsed_host",
    [
        # IPv4 and hostnames stay byte-identical to the unbracketed form.
        ("0.0.0.0", "0.0.0.0:9622", "0.0.0.0"),
        # Gunicorn splits a bare "::1:9622" at the first colon and refuses
        # to start, so an IPv6 literal must reach it bracketed.
        ("::1", "[::1]:9622", "::1"),
        ("::", "[::]:9622", "::"),
        ("[::1]", "[::1]:9622", "::1"),
    ],
)
def test_bind_parses_back_to_the_configured_host(monkeypatch, host, bind, parsed_host):
    # The helper imports lightrag.api.config, which parses argv on import.
    monkeypatch.setattr(sys, "argv", ["lightrag-gunicorn"])

    assert _gunicorn_bind(host, 9622) == bind
    assert parse_address(bind) == (parsed_host, 9622)
