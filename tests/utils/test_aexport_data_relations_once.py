"""aexport_data: each relation is exported once, not once per direction.

Relations are undirected in every graph backend: ``has_edge(a, b)`` and
``has_edge(b, a)`` both answer for the same edge. The export used to probe
every *ordered* entity pair, so each relation came out twice, once per
orientation, doubling the Relations section of the file. Probing pairs also
cost one storage round trip per pair of entities, related or not.
"""

from __future__ import annotations

import csv
from pathlib import Path

import networkx as nx
import pytest

from lightrag import utils
from lightrag.utils import aexport_data
from tests.utils._export_fakes import NullVdb, make_networkx_storage

pytestmark = pytest.mark.offline


def _relation_rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = lines.index("# RELATIONS") + 1
    end = lines.index("", start)
    return list(csv.DictReader(lines[start:end]))


@pytest.mark.asyncio
async def test_undirected_relation_is_exported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two per batch, so both the entities and BOB's relations span batches.
    monkeypatch.setattr(utils, "_EXPORT_GRAPH_BATCH_SIZE", 2)
    graph = nx.Graph()
    graph.add_edge("DAVE", "BOB", description="hired", source_id="chunk-4")
    graph.add_edge("ALICE", "BOB", description="knows", source_id="chunk-1")
    # Stored properties that share a name with the endpoint fields.
    graph.add_edge("CAROL", "BOB", source="wiki", target="HR", source_id="chunk-2")
    graph.add_edge("ERIN", "BOB", description="mentors", source_id="chunk-5")
    graph.add_edge("BOB", "BOB", description="self", source_id="chunk-6")
    graph.add_node("FRANK", source_id="chunk-3")
    storage = make_networkx_storage(graph)
    edge_reads: list[str] = []
    for name in ("has_edge", "get_edge", "get_nodes_edges_batch", "get_edges_batch"):

        def record(*args, _name=name, _read=getattr(storage, name)):
            edge_reads.append(_name)
            return _read(*args)

        monkeypatch.setattr(storage, name, record)
    output = tmp_path / "export.csv"

    await aexport_data(
        storage,
        NullVdb(),
        NullVdb(),
        str(output),
        file_format="csv",
    )

    # Ordered by the entity list; the earlier entity is the source.
    pairs = [("ALICE", "BOB"), ("BOB", "CAROL"), ("BOB", "DAVE"), ("BOB", "ERIN")]
    assert _relation_rows(output) == [
        {
            "src_entity": src,
            "tgt_entity": tgt,
            "source_id": graph.edges[src, tgt]["source_id"],
            "graph_data": str(graph.edges[src, tgt]),
        }
        for src, tgt in pairs
    ]
    # Reads follow entities and relations, not the 15 pairs of entities.
    assert edge_reads.count("get_nodes_edges_batch") == 3
    assert edge_reads.count("get_edges_batch") == 2
    assert len(edge_reads) == 5
