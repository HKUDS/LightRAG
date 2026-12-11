"""Configured Langfuse keys must not fail silently when the client is absent.

The OpenAI binding imports the Langfuse client only when both keys are set.
When the import fails it falls back to the standard client, which is correct,
but the user needs to see that tracing is off; a DEBUG line is invisible at
the default INFO level. The fallback runs at import time, so the test loads a
fresh copy of the module under a private name, leaving the shared
``lightrag.llm.openai`` that other tests patch untouched.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import pytest

import lightrag.llm.openai as shared_openai

pytestmark = pytest.mark.offline


def test_missing_langfuse_client_warns_when_keys_are_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lightrag_log_records: list[logging.LogRecord],
) -> None:
    # The module calls load_dotenv(".env") at import: keep a developer's .env
    # out of os.environ by importing from an empty directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    # None entries make the import raise ImportError whether or not the
    # package is installed. The submodule needs its own entry: an import
    # finds a cached ``langfuse.openai`` without consulting its parent.
    monkeypatch.setitem(sys.modules, "langfuse", None)
    monkeypatch.setitem(sys.modules, "langfuse.openai", None)

    # A sibling name keeps the module's relative imports resolvable.
    name = "lightrag.llm._openai_langfuse_fallback_probe"
    spec = importlib.util.spec_from_file_location(name, shared_openai.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)

    assert module.LANGFUSE_ENABLED is False
    warnings = [
        r.getMessage()
        for r in lightrag_log_records
        if r.levelno >= logging.WARNING and "Langfuse" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "tracing is off" in warnings[0]
    assert "lightrag-hku[observability]" in warnings[0]
