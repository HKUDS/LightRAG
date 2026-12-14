"""A cached extraction result that is valid, empty JSON must not fall through
to the delimiter parser: that parser has no chance of finding a
"<|COMPLETE|>" marker in a JSON payload and would log a misleading warning
about it, even though the JSON was parsed successfully and simply carried no
entities or relationships.
"""

from __future__ import annotations

import logging

import pytest

from lightrag.operate import _rebuild_from_extraction_result

pytestmark = pytest.mark.offline


class DummyKV:
    async def get_by_id(self, key):
        return {"file_path": "doc.pdf"}


@pytest.mark.asyncio
async def test_rebuild_accepts_valid_empty_json_without_delimiter_warning(
    caplog, lightrag_caplog
) -> None:
    with caplog.at_level(logging.WARNING, logger="lightrag"):
        nodes, edges = await _rebuild_from_extraction_result(
            DummyKV(),
            '{"entities": [], "relationships": []}',
            chunk_id="chunk-1",
            timestamp=1,
        )
    assert nodes == {}
    assert edges == {}
    assert "Complete delimiter can not be found" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            '{"entities":[{"name":"Alice","type":"person",'
            '"description":"an engineer"}],"relationships":[]}',
            id="plain",
        ),
        pytest.param(
            '````json\n{"entities":[{"name":"Alice","type":"person",'
            '"description":"uses ```python\\nprint(1)\\n```"}],'
            '"relationships":[]}\n````',
            id="4bt-nested-fence",
        ),
        pytest.param(
            '~~~json\n{"entities":[{"name":"Alice","type":"person",'
            '"description":"an engineer"}],"relationships":[]}\n~~~',
            id="tilde-fence",
        ),
        # Shapes initial JSON extraction recovers (tolerant_load_json_dict)
        # although the response neither starts with "{" nor is a closed
        # fence; the delimiter parser reads nothing from them.
        pytest.param(
            'Here is the result:\n{"entities":[{"name":"Alice","type":"person",'
            '"description":"an engineer"}],"relationships":[]}',
            id="leading-prose",
        ),
        pytest.param(
            '```json\n{"entities":[{"name":"Alice","type":"person",'
            '"description":"an engineer"}],"relationships":[]}\n```\nDone.',
            id="fence-then-remark",
        ),
        pytest.param(
            '```json\n{"entities":[{"name":"Alice","type":"person",'
            '"description":"an engineer"}],"relationships":[]}',
            id="unclosed-fence",
        ),
    ],
)
async def test_rebuild_returns_entities_from_plain_and_fenced_json(
    raw: str, caplog, lightrag_caplog
) -> None:
    with caplog.at_level(logging.WARNING, logger="lightrag"):
        nodes, edges = await _rebuild_from_extraction_result(
            DummyKV(),
            raw,
            chunk_id="chunk-cm-fence",
            timestamp=1,
        )
    assert "Alice" in nodes
    assert edges == {}
    assert "Complete delimiter can not be found" not in caplog.text
