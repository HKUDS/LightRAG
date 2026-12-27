"""``lightrag-gunicorn`` builds a ``bind`` value Gunicorn can parse."""

from __future__ import annotations

import sys

import pytest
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


def test_bind_flags_win_over_the_environment(monkeypatch):
    """``--host`` / ``--port`` override ``HOST`` / ``PORT`` (or ``.env``) as
    they do for ``lightrag-server``, also when they repeat the defaults."""
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("PORT", "9700")
    # One worker: with more, main() stops on macOS when the shell does not set
    # OBJC_DISABLE_INITIALIZE_FORK_SAFETY.
    flags = ["--workers", "1", "--host", "0.0.0.0", "--port", "9621"]
    monkeypatch.setattr(sys, "argv", ["lightrag-gunicorn", *flags])

    from gunicorn.app.base import BaseApplication

    from lightrag.api import config, gunicorn_config, run_with_gunicorn, utils_api
    from lightrag.kg import shared_storage

    monkeypatch.setattr(config, "_global_args", None)
    monkeypatch.setattr(config, "_initialized", False)
    monkeypatch.setattr(utils_api, "check_env_file", lambda: True)
    monkeypatch.setattr(utils_api, "display_splash_screen", lambda args: None)
    monkeypatch.setattr(shared_storage, "initialize_share_data", lambda *a, **k: None)
    # main() writes these; naming them here puts the old values back.
    monkeypatch.setenv("LIGHTRAG_GUNICORN_MODE", "")
    for name in "bind workers loglevel timeout keepalive working_dir workspace".split():
        monkeypatch.setattr(gunicorn_config, name, None, raising=False)

    bound = []
    monkeypatch.setattr(BaseApplication, "run", lambda app: bound.extend(app.cfg.bind))
    run_with_gunicorn.main()

    assert bound == ["0.0.0.0:9621"]
