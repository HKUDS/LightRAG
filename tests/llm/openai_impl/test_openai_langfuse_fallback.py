"""Configured Langfuse keys must not fail silently when the client is absent.

The OpenAI binding imports the Langfuse client only when both keys are set.
When the import fails it falls back to the standard client, which is correct,
but the user needs to see that tracing is off; a DEBUG line is invisible at
the default INFO level. The fallback is import-time behavior, so this runs in
a fresh interpreter where a stub ``langfuse`` package refuses the import.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.offline

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_missing_langfuse_client_warns_when_keys_are_configured(tmp_path: Path) -> None:
    stub = tmp_path / "langfuse"
    stub.mkdir()
    (stub / "__init__.py").write_text(
        "raise ImportError('simulated missing langfuse')\n", encoding="utf-8"
    )

    env = os.environ.copy()
    env["LANGFUSE_PUBLIC_KEY"] = "pk-lf-test"
    env["LANGFUSE_SECRET_KEY"] = "sk-lf-test"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(REPO_ROOT), env.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from lightrag.llm import openai; print(openai.LANGFUSE_ENABLED)",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"
    assert "Langfuse keys are configured" in result.stderr
    assert "standard OpenAI client" in result.stderr
