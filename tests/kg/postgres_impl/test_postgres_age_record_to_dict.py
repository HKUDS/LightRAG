"""Unit tests for PGGraphStorage._record_to_dict with AGE agtype strings.

AGE annotates vertex/edge results with a trailing ``::vertex`` / ``::edge``
suffix, including when the result is an array of vertices or edges. The array
detection must happen after that suffix is stripped.
"""

import pytest

from lightrag.kg.postgres_impl import PGGraphStorage


pytestmark = pytest.mark.offline


class _FakeRecord:
    """Minimal asyncpg.Record stand-in: keys() plus item access."""

    def __init__(self, values: dict):
        self._values = values

    def keys(self):
        return self._values.keys()

    def __getitem__(self, key):
        return self._values[key]


def test_vertex_array_with_type_suffix():
    vertex = {"id": 1, "label": "Person", "properties": {"name": "A"}}
    record = _FakeRecord(
        {"nodes": '[{"id": 1, "label": "Person", "properties": {"name": "A"}}]::vertex'}
    )

    assert PGGraphStorage._record_to_dict(record) == {"nodes": [vertex]}


def test_edge_array_with_type_suffix():
    edge = {
        "id": 2,
        "label": "KNOWS",
        "start_id": 1,
        "end_id": 3,
        "properties": {"weight": 0.5},
    }
    record = _FakeRecord(
        {
            "edges": '[{"id": 2, "label": "KNOWS", "start_id": 1, '
            '"end_id": 3, "properties": {"weight": 0.5}}]::edge'
        }
    )

    assert PGGraphStorage._record_to_dict(record) == {"edges": [edge]}


def test_single_vertex_is_unchanged():
    vertex = {"id": 1, "label": "Person", "properties": {"name": "A"}}
    record = _FakeRecord(
        {"nodes": '{"id": 1, "label": "Person", "properties": {"name": "A"}}::vertex'}
    )

    assert PGGraphStorage._record_to_dict(record) == {"nodes": vertex}


def test_non_agtype_value_is_unchanged():
    record = _FakeRecord({"nodes": "plain text", "count": 7})

    assert PGGraphStorage._record_to_dict(record) == {"nodes": "plain text", "count": 7}


def test_bracketed_non_agtype_strings_with_double_colon_are_preserved():
    record = _FakeRecord(
        {
            "log": "[INFO] a::b",
            "cpp_types": '["std::vector", "std::map"]',
            "unknown_array": '[{"id": 1}]::path',
        }
    )

    assert PGGraphStorage._record_to_dict(record) == {
        "log": "[INFO] a::b",
        "cpp_types": '["std::vector", "std::map"]',
        "unknown_array": '[{"id": 1}]::path',
    }
