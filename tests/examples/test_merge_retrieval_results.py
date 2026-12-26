"""Offline checks for combining graph chunks with external search hits."""

import pytest

from examples.merge_retrieval_results import merge_passages

pytestmark = pytest.mark.offline


def test_merge_passages_keeps_all_sources_and_distinct_chunks_per_file():
    shared = {
        "content": "First",
        "file_path": "graph.md",
        "chunk_id": "g1",
        "reference_id": "7",
    }
    other = {**shared, "content": "Second", "chunk_id": "g2"}
    result = {"status": "success", "data": {"chunks": [shared, other]}}
    hit = {"content": " First ", "file_path": "index.md", "chunk_id": "g1"}

    passages = merge_passages(
        result, vector=[hit, hit], full_text=[hit, {**hit, "content": "  "}]
    )

    assert list(passages) == ["First", "Second"]
    assert [
        (s["retriever"], s["file_path"], s["chunk_id"], s["reference_id"])
        for s in passages["First"]
    ] == [
        ("lightrag", "graph.md", "g1", "7"),
        ("vector", "index.md", "g1", ""),
        ("full_text", "index.md", "g1", ""),
    ]
    (second,) = passages["Second"]
    assert (second["chunk_id"], second["reference_id"]) == ("g2", "7")


def test_no_graph_results_keeps_external_hits():
    result = {
        "status": "failure",
        "data": {},
        "metadata": {"failure_reason": "no_results"},
    }
    hit = {"content": "External only", "file_path": "index.md", "chunk_id": "x"}

    assert list(merge_passages(result, full_text=[hit])) == ["External only"]


def test_other_failures_are_reported():
    result = {"status": "failure", "message": "Search failed", "data": {}}
    with pytest.raises(RuntimeError, match="Search failed"):
        merge_passages(result)
