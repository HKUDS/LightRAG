"""aexport_data: the Excel branch must keep working across pandas majors.

The export builds DataFrames from lists of dicts and writes them through
``pd.ExcelWriter(engine="xlsxwriter")``. pandas 3.0 changed the default dtype
for text columns (object -> str) and dropped a number of legacy code paths, so
this pins the observable output: one sheet per non-empty section, no index
column, and ``None`` cells left empty rather than rendered as text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from lightrag.utils import aexport_data

pytestmark = pytest.mark.offline


class _FakeGraph:
    """Minimal graph storage surface consumed by aexport_data."""

    def __init__(self, nodes: dict[str, Any], edges: dict[tuple[str, str], Any]):
        self._nodes = nodes
        self._edges = edges

    async def get_all_labels(self) -> list[str]:
        return list(self._nodes)

    async def get_node(self, entity_name: str) -> Any:
        return self._nodes.get(entity_name)

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        return {n: [edge for edge in self._edges if n in edge] for n in node_ids}

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], Any]:
        requested = [(p["src"], p["tgt"]) for p in pairs]
        return {
            pair: self._edges.get(pair) or self._edges[pair[::-1]] for pair in requested
        }


class _FakeVdb:
    def __init__(self, data: list[dict[str, Any]] | None = None):
        self._data = data or []

    @property
    async def client_storage(self) -> dict[str, Any]:
        return {"data": self._data}

    async def get_by_id(self, _id: str) -> None:  # pragma: no cover - unused here
        raise AssertionError("include_vector_data=False must not query the VDB")


def _read_sheets(path: Path) -> dict[str, list[list[Any]]]:
    openpyxl = pytest.importorskip("openpyxl")
    workbook = openpyxl.load_workbook(path)
    try:
        return {
            name: [list(row) for row in workbook[name].iter_rows(values_only=True)]
            for name in workbook.sheetnames
        }
    finally:
        workbook.close()


@pytest.mark.asyncio
async def test_excel_export_writes_one_sheet_per_non_empty_section(
    tmp_path: Path,
) -> None:
    graph = _FakeGraph(
        nodes={
            "ALICE": {"entity_type": "person", "source_id": "chunk-1"},
            "internal:ALICE": {"entity_type": "person", "source_id": "chunk-2"},
            # Extracted from code or math text: a name that starts with "=".
            "=> arrow": {"entity_type": "operator", "source_id": "chunk-3"},
        },
        edges={
            ("ALICE", "internal:ALICE"): {"weight": 1.0, "source_id": "chunk-1"},
            # Stored, and so listed, later entity first, as MongoDB, Memgraph and
            # OpenSearch may; the row still starts with the earlier entity.
            ("=> arrow", "internal:ALICE"): {"weight": 1.0, "source_id": "chunk-3"},
        },
    )
    relationships_vdb = _FakeVdb([{"__id__": "rel-1", "src_id": "ALICE"}])
    output = tmp_path / "export.xlsx"

    await aexport_data(
        graph,
        _FakeVdb(),
        relationships_vdb,
        str(output),
        file_format="excel",
    )

    sheets = _read_sheets(output)
    assert set(sheets) == {"Entities", "Relations", "Relationships"}

    # index=False: the first column is a real field, not the DataFrame index.
    assert sheets["Entities"][0] == ["entity_name", "source_id", "graph_data"]
    assert sheets["Entities"][1][:2] == ["ALICE", "chunk-1"]
    assert sheets["Entities"][2][:2] == ["internal:ALICE", "chunk-2"]
    assert sheets["Entities"][3][:2] == ["=> arrow", "chunk-3"]

    assert sheets["Relations"][0] == [
        "src_entity",
        "tgt_entity",
        "source_id",
        "graph_data",
    ]
    assert len(sheets["Relations"]) == 3
    assert sheets["Relations"][1][:3] == ["ALICE", "internal:ALICE", "chunk-1"]
    assert sheets["Relations"][2][:3] == ["internal:ALICE", "=> arrow", "chunk-3"]

    # A name starting with "=" is text. xlsxwriter turns it into a formula by
    # default, which loses the name (the cell shows 0) and is not even valid.
    workbook = pytest.importorskip("openpyxl").load_workbook(output)
    try:
        assert workbook["Entities"]["A4"].data_type == "s"
        assert workbook["Relations"]["B3"].data_type == "s"
    finally:
        workbook.close()

    assert sheets["Relationships"][0] == ["relationship_id", "data"]
    assert sheets["Relationships"][1][0] == "rel-1"


@pytest.mark.asyncio
async def test_excel_export_leaves_missing_source_ids_empty(tmp_path: Path) -> None:
    """A source-less node yields source_id=None, which must not become text."""
    graph = _FakeGraph(
        nodes={"ALICE": {"entity_type": "person"}},
        edges={},
    )
    output = tmp_path / "export.xlsx"

    await aexport_data(
        graph,
        _FakeVdb(),
        _FakeVdb([{"__id__": "rel-1"}]),
        str(output),
        file_format="excel",
    )

    sheets = _read_sheets(output)
    # No edges and no relations rows -> that sheet is skipped entirely.
    assert set(sheets) == {"Entities", "Relationships"}
    header, row = sheets["Entities"]
    assert row[header.index("source_id")] is None
    assert row[header.index("graph_data")] == str({"entity_type": "person"})


@pytest.mark.asyncio
async def test_excel_export_preserves_workbook_when_relation_exceeds_utf16_limit(
    tmp_path: Path,
) -> None:
    edge = {"description": ""}
    # Include the serialized dict in the limit. The emoji takes two UTF-16 units.
    edge["description"] = "x" * (32_767 - len(str(edge)) - 2) + "😀"
    graph = _FakeGraph(nodes={"A": {}, "B": {}}, edges={("A", "B"): edge})
    output = tmp_path / "export.xlsx"

    await aexport_data(graph, _FakeVdb(), _FakeVdb(), str(output), file_format="excel")
    original = output.read_bytes()
    header, row = _read_sheets(output)["Relations"]
    assert row[header.index("graph_data")] == str(edge)

    edge["description"] += "x"
    with pytest.raises(ValueError, match=r"Relations.*row 2.*graph_data.*32768"):
        await aexport_data(
            graph, _FakeVdb(), _FakeVdb(), str(output), file_format="excel"
        )
    assert output.read_bytes() == original
