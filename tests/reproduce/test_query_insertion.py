"""Step 1 retries transient insert failures and reports a failed batch."""

import runpy
from pathlib import Path
from unittest.mock import Mock, call

import pytest

pytestmark = pytest.mark.offline

REPRODUCE_DIR = Path(__file__).resolve().parents[2] / "reproduce"


@pytest.mark.parametrize("script", ["Step_1.py", "Step_1_openai_compatible.py"])
def test_insert_text_retries_only_between_attempts(script, tmp_path, monkeypatch):
    # Both scripts create a working directory one level above the script cwd.
    scripts = tmp_path / "reproduce"
    scripts.mkdir()
    monkeypatch.chdir(scripts)
    insert_text = runpy.run_path(str(REPRODUCE_DIR / script))["insert_text"]
    sleep = Mock()
    monkeypatch.setattr("time.sleep", sleep)
    contexts = tmp_path / "contexts.json"
    contexts.write_text('["soil"]', encoding="utf-8")
    rag = Mock()
    failure = RuntimeError("storage unavailable")
    rag.insert.side_effect = [TimeoutError(), TimeoutError(), failure]

    with pytest.raises(RuntimeError) as exc:
        insert_text(rag, contexts)
    assert exc.value is failure
    assert rag.insert.call_args_list == [call(["soil"])] * 3
    assert sleep.call_args_list == [call(10), call(10)]

    sleep.reset_mock()
    rag.insert.reset_mock()
    rag.insert.side_effect = [TimeoutError(), None]
    insert_text(rag, contexts)
    assert rag.insert.call_count == 2
    sleep.assert_called_once_with(10)
