"""Exercise Step 0 on mixed-quality JSONL files."""

import json

import pytest

from reproduce.Step_0 import extract_unique_contexts

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "bad_row",
    ['["array"]', '{"context": ["nested"]}', '{"context": 42}', "not json"],
    ids=["non-object", "unhashable", "non-text", "invalid-json"],
)
def test_extract_keeps_valid_contexts_around_bad_rows(tmp_path, bad_row):
    rows = ['{"context": "A"}', bad_row, '{"context": "B"}', '{"context": "A"}']
    (tmp_path / "data.jsonl").write_text("\n".join(rows), encoding="utf-8")
    output = tmp_path / "out"

    extract_unique_contexts(str(tmp_path), str(output))

    result = output / "data_unique_contexts.json"
    assert json.loads(result.read_text(encoding="utf-8")) == ["A", "B"]
