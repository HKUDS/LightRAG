"""One failure must be reported once.

When a cache-rebuild payload looks like JSON but cannot be parsed,
``_process_json_extraction_result`` logs the failure and
``_rebuild_from_extraction_result`` then tries the delimiter parser as a
speculative rescue. That rescue attempt must not announce the same failure a
second time with its own "Complete delimiter can not be found" WARNING: the
delimiter is missing because the payload was never delimiter-formatted, which
is a consequence of the already-reported failure rather than a new finding.

A genuinely delimiter-formatted payload that is missing its terminator is a
different matter -- nothing else reported it, so that WARNING stays. So is a
payload that parses cleanly but carries the wrong schema: the JSON parser
accepts it and says nothing, so demoting there would leave the chunk with no
parse-level warning at all.
"""

from __future__ import annotations

import logging

import pytest

from lightrag.operate import _rebuild_from_extraction_result

pytestmark = pytest.mark.offline

_DELIMITER_WARNING = "Complete delimiter can not be found"
_JSON_WARNING = "JSON extraction result is empty or unrecoverable"


class DummyKV:
    async def get_by_id(self, key):
        return {"file_path": "doc.pdf"}


def _warnings(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


@pytest.mark.asyncio
async def test_unparseable_json_payload_reports_the_failure_exactly_once(
    caplog, lightrag_caplog
) -> None:
    with caplog.at_level(logging.DEBUG, logger="lightrag"):
        nodes, edges = await _rebuild_from_extraction_result(
            DummyKV(),
            "{not json at all, no delimiter either",
            chunk_id="chunk-1",
            timestamp=1,
        )

    assert nodes == {}
    assert edges == {}

    warnings = _warnings(caplog)
    assert len(warnings) == 1, warnings
    assert _JSON_WARNING in warnings[0]

    # The rescue attempt's own finding is kept for diagnosis, just not at a
    # level that reads as a second, independent failure.
    assert _DELIMITER_WARNING in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            '("entity"<|#|>Alice<|#|>person<|#|>an engineer)', id="plain-records"
        ),
        # A description quoting an extraction object: the recovered object
        # must not take the records' place.
        pytest.param(
            '("entity"<|#|>Alice<|#|>person<|#|>reads {"entities": []} files)',
            id="records-quoting-an-extraction-object",
        ),
    ],
)
async def test_delimiter_payload_missing_its_terminator_still_warns(
    raw: str, caplog, lightrag_caplog
) -> None:
    """The payload never looked like JSON, so no one else reported anything and
    the delimiter parser's warning is the only signal there is."""
    with caplog.at_level(logging.WARNING, logger="lightrag"):
        nodes, _edges = await _rebuild_from_extraction_result(
            DummyKV(),
            raw,
            chunk_id="chunk-2",
            timestamp=1,
        )

    assert "Alice" in nodes
    warnings = _warnings(caplog)
    assert any(_DELIMITER_WARNING in message for message in warnings), warnings


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            '{}\n("entity"<|#|>Alice<|#|>person<|#|>an engineer)\n<|COMPLETE|>',
            id="empty-object",
        ),
        # Parses, but carries no extraction field: initial extraction in text
        # mode reads the records that follow it.
        pytest.param(
            "{note: records follow}\n"
            '("entity"<|#|>Alice<|#|>person<|#|>an engineer)\n<|COMPLETE|>',
            id="wrong-schema-object",
        ),
    ],
)
async def test_json_payload_rescued_by_the_delimiter_parser_keeps_its_records(
    raw: str, caplog, lightrag_caplog
) -> None:
    """Demoting the warning must not disturb the rescue itself: an empty JSON
    object with delimiter records appended still yields those records."""
    with caplog.at_level(logging.WARNING, logger="lightrag"):
        nodes, _edges = await _rebuild_from_extraction_result(
            DummyKV(),
            raw,
            chunk_id="chunk-3",
            timestamp=1,
        )

    assert "Alice" in nodes


@pytest.mark.asyncio
async def test_wrong_schema_json_payload_never_reaches_the_fallback(
    monkeypatch, caplog, lightrag_caplog
) -> None:
    """A payload that parses but carries none of the extraction fields extracts
    nothing, and ``_process_json_extraction_result`` reports nothing about it.

    This is what makes the demotion above safe to apply unconditionally: such a
    payload is accepted as a successful parse and returns early, so the
    delimiter parser is never invoked and there is no warning to lose. Keying
    the demotion off the empty extraction result instead of off the parse
    outcome would silence this chunk's only warning the moment that early
    return went away, so pin the early return itself.
    """
    from lightrag import operate

    calls: list[str] = []

    async def _spy(result, chunk_key, *args, **kwargs):
        calls.append(chunk_key)
        return {}, {}

    monkeypatch.setattr(operate, "_process_extraction_result", _spy)

    with caplog.at_level(logging.WARNING, logger="lightrag"):
        nodes, edges = await _rebuild_from_extraction_result(
            DummyKV(),
            '{"answer": "no entities found"}',
            chunk_id="chunk-4",
            timestamp=1,
        )

    assert nodes == {}
    assert edges == {}
    assert calls == [], calls
    assert _warnings(caplog) == []
