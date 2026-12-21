"""``lightrag-server`` starts when stdout cannot encode its splash screen."""

from __future__ import annotations

import io
import sys
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.offline


def test_main_starts_on_a_stdout_that_cannot_encode_the_splash(
    prepare_startup, monkeypatch
):
    # The existing main() tests (test_launcher_does_not_pass_root_path_to_uvicorn,
    # test_uvicorn_warns_before_the_splash) replace the splash screen, so neither
    # prints it. cp1252 is what a redirected stdout uses on Western Windows.
    server = prepare_startup().server
    for name in (
        "check_env_file",
        "check_and_install_dependencies",
        "configure_logging",
        "update_uvicorn_mode_config",
        "create_app",
    ):
        monkeypatch.setattr(server, name, Mock())
    run = Mock()
    monkeypatch.setattr(server.uvicorn, "run", run)
    monkeypatch.delenv("GUNICORN_CMD_ARGS", raising=False)
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr(sys, "stdout", stdout)

    server.main()

    run.assert_called_once()
    output = stdout.buffer.getvalue().decode("cp1252")
    assert "\\u2554" in output  # the splash's top left corner, escaped
    assert "LightRAG Server v" in output
