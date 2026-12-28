"""Exercise the Step 0 context file on hosts with a non-UTF-8 locale."""

import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from reproduce.Step_0 import extract_unique_contexts

pytestmark = pytest.mark.offline

REPRODUCE_DIR = Path(__file__).resolve().parents[2] / "reproduce"


def test_unique_contexts_reach_index_and_question_prompt_intact(tmp_path, monkeypatch):
    def locale_open(path, mode="r", **kwargs):
        kwargs.setdefault("encoding", "latin-1")
        return open(path, mode, **kwargs)

    context = "café"
    source = tmp_path / "agriculture.jsonl"
    source.write_text(json.dumps({"context": context}) + "\n", encoding="utf-8")
    contexts = tmp_path / "datasets" / "unique_contexts"
    extract_unique_contexts(tmp_path, contexts)
    (tmp_path / "datasets" / "questions").mkdir()
    scripts = tmp_path / "reproduce"
    scripts.mkdir()
    monkeypatch.chdir(scripts)

    # Both Step 1 scripts create their working directory relative to the cwd.
    for name in ("Step_1.py", "Step_1_openai_compatible.py"):
        script = runpy.run_path(
            str(REPRODUCE_DIR / name), init_globals={"open": locale_open}
        )
        rag = Mock()
        script["insert_text"](rag, contexts / "agriculture_unique_contexts.json")
        rag.insert.assert_called_once_with([context])

    # Step 2 loads a tokenizer and requests a completion at import time.
    tokenizer = Mock()
    tokenizer.tokenize.side_effect = str.split
    tokenizer.convert_tokens_to_string.side_effect = " ".join
    transformers = Mock()
    transformers.GPT2Tokenizer.from_pretrained.return_value = tokenizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    client = Mock()
    complete = client.return_value.chat.completions.create
    complete.return_value.choices = [Mock(message=Mock(content="Question"))]
    monkeypatch.setattr("openai.OpenAI", client)
    runpy.run_path(str(REPRODUCE_DIR / "Step_2.py"), init_globals={"open": locale_open})
    assert context in complete.call_args.kwargs["messages"][-1]["content"]
