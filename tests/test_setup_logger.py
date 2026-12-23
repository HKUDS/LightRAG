"""setup_logger must accept an explicitly supplied bare relative filename.

``os.path.dirname("lightrag.log")`` is an empty string, and
``os.makedirs("")`` raises ``FileNotFoundError`` before the file handler is
installed, leaving the logger with only its console handler.
"""

from __future__ import annotations

import logging

import pytest

from lightrag.utils import setup_logger

pytestmark = pytest.mark.offline


@pytest.fixture
def _logger_names():
    names = []
    yield names
    for name in names:
        logger = logging.getLogger(name)
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)


def test_bare_relative_filename(monkeypatch, tmp_path, _logger_names):
    monkeypatch.chdir(tmp_path)
    _logger_names.append("lightrag.test_relative_log")

    setup_logger("lightrag.test_relative_log", log_file_path="lightrag.log")

    assert (tmp_path / "lightrag.log").exists()


def test_relative_filename_with_parent_dirs(monkeypatch, tmp_path, _logger_names):
    monkeypatch.chdir(tmp_path)
    _logger_names.append("lightrag.test_nested_log")

    setup_logger("lightrag.test_nested_log", log_file_path="logs/sub/nested.log")

    assert (tmp_path / "logs" / "sub" / "nested.log").exists()
