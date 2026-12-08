"""Truncation of a sidecar description must stay a source prefix."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lightrag.constants import DEFAULT_MAX_EXTRACT_INPUT_TOKENS
from lightrag.pipeline import _PipelineMixin
from lightrag.utils import TiktokenTokenizer

pytestmark = pytest.mark.offline


def test_truncated_description_has_no_replacement_character(tmp_path: Path):
    description = "汤温为 80°C，温度曲线以 🧭 标出拐点。🚀 " * 2000
    tokenizer = TiktokenTokenizer(model_name="gpt-4o-mini")
    blocks = tmp_path / "demo.blocks.jsonl"
    blocks.touch()
    item = {
        "footnotes": ["units"],
        "llm_analyze_result": {
            "status": "success",
            "name": "D",
            "type": "Chart",
            "description": description,
        },
    }
    (tmp_path / "demo.drawings.json").write_text(
        json.dumps({"drawings": {"drawing": item}}, ensure_ascii=False),
        encoding="utf-8",
    )

    (chunk,) = _PipelineMixin._build_mm_chunks_from_sidecars(
        SimpleNamespace(tokenizer=tokenizer),
        "test",
        "demo.pdf",
        str(blocks),
        0,
    )

    kept = chunk["content"].split("\n\n")[1]
    assert "\ufffd" not in kept
    assert description.startswith(kept)
    assert chunk["tokens"] <= DEFAULT_MAX_EXTRACT_INPUT_TOKENS
