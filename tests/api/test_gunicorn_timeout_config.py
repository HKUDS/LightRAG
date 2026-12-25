"""``TIMEOUT=None`` must disable the Gunicorn worker timeout."""

from __future__ import annotations

import sys

import pytest
from gunicorn.config import Config

from lightrag.api import run_with_gunicorn

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "timeout_env, argv, expected",
    [
        # TIMEOUT=None asks for an infinite worker timeout (Gunicorn's 0).
        ("None", ["lightrag-gunicorn"], 0),
        ("150", ["lightrag-gunicorn"], 180),
        (
            None,
            ["lightrag-gunicorn"],
            330,
        ),  # DEFAULT_TIMEOUT + 30 when TIMEOUT is unset
        ("None", ["lightrag-gunicorn", "--timeout", "120"], 150),
    ],
    ids=["none", "explicit", "default", "cli_overrides_none"],
)
def test_gunicorn_worker_timeout(monkeypatch, timeout_env, argv, expected):
    """Verify Gunicorn Config.timeout for TIMEOUT=None, explicit, unset, and CLI override."""
    if timeout_env is None:
        monkeypatch.delenv("TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("TIMEOUT", timeout_env)
    monkeypatch.setattr(sys, "argv", argv)

    from lightrag.api import config, gunicorn_config, utils_api
    from lightrag.kg import shared_storage

    monkeypatch.setattr(config, "_global_args", None)
    monkeypatch.setattr(config, "_initialized", False)
    monkeypatch.setattr(utils_api, "check_env_file", lambda: True)
    monkeypatch.setattr(utils_api, "display_splash_screen", lambda *a, **k: None)
    monkeypatch.setattr(
        run_with_gunicorn, "check_and_install_dependencies", lambda: None
    )
    monkeypatch.setattr(shared_storage, "initialize_share_data", lambda *a, **k: None)
    monkeypatch.setattr(
        gunicorn_config,
        "timeout",
        getattr(gunicorn_config, "timeout", None),
        raising=False,
    )

    captured = {}

    def run(self):
        self.cfg = Config()
        self.load_config()
        captured["timeout"] = self.cfg.timeout

    monkeypatch.setattr("gunicorn.app.base.BaseApplication.run", run)

    run_with_gunicorn.main()

    assert captured["timeout"] == expected
