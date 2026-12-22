"""Tests for legacy text extraction helpers."""

from __future__ import annotations

import json
from copy import deepcopy
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile
from xml.etree import ElementTree as ET

import pytest
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.shared import OxmlElement
from docx.oxml.ns import qn
from lxml import etree
from openpyxl import Workbook
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.opc.constants import CONTENT_TYPE as CT
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.util import Inches

from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text
from tests.parser.docx._alternate_content import add_alternate_blocks, wrap_alternate


_NS_URI = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS = {"main": _NS_URI}


def _inject_cached_value(
    data: bytes, cell_ref: str, cached_value: str | int | float
) -> bytes:
    """Patch a worksheet's XML so ``cell_ref`` carries a cached ``<v>`` value.

    ``openpyxl`` writes formula expressions but never a cached calculated value,
    so we inject one to exercise the ``data_only=True`` read path. String results
    are tagged ``t="str"`` to match how Excel records a text-valued formula.
    """

    root = ET.fromstring(data)
    for cell in root.findall(".//main:c", _NS):
        if cell.attrib.get("r") != cell_ref:
            continue
        if isinstance(cached_value, str):
            cell.set("t", "str")
        value_node = cell.find("main:v", _NS)
        if value_node is None:
            value_node = ET.SubElement(cell, f"{{{_NS_URI}}}v")
        value_node.text = str(cached_value)
        break
    return ET.tostring(root, encoding="utf-8", xml_declaration=False)


def _patch_xlsx(
    file_bytes: bytes, injections: dict[str, tuple[str, str | int | float]]
) -> bytes:
    """Rewrite worksheet parts in ``file_bytes`` with cached formula values.

    ``injections`` maps a worksheet part name (e.g. ``xl/worksheets/sheet1.xml``)
    to a ``(cell_ref, cached_value)`` pair.
    """

    source = BytesIO(file_bytes)
    patched = BytesIO()
    with ZipFile(source, "r") as zin, ZipFile(patched, "w", ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in injections:
                cell_ref, cached_value = injections[item.filename]
                data = _inject_cached_value(data, cell_ref, cached_value)
            zout.writestr(item, data)
    return patched.getvalue()


def _make_xlsx_bytes(*, cached_formula_value: str | int | float | None) -> bytes:
    """Build a minimal single-sheet workbook with one formula cell.

    ``openpyxl`` writes the formula expression, but not a cached calculated
    value. When ``cached_formula_value`` is given we patch the worksheet XML so
    the extractor exercises the ``data_only=True`` path; when it is ``None`` the
    workbook carries no cache and the formula-text fallback path is exercised.
    """

    bio = BytesIO()
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws["A1"] = 1
    ws["A2"] = 2
    ws["B1"] = "=SUM(A1:A2)"
    wb.save(bio)

    if cached_formula_value is None:
        return bio.getvalue()

    return _patch_xlsx(
        bio.getvalue(), {"xl/worksheets/sheet1.xml": ("B1", cached_formula_value)}
    )


def _make_multi_sheet_xlsx_bytes() -> bytes:
    """Two sheets of differing shape, each with a cached formula result.

    Exercises the per-sheet title matching (``wb_formulas[sheet.title]``), the
    cross-view dimension union, and a string-valued cached result.
    """

    bio = BytesIO()
    wb = Workbook()
    numbers = wb.active
    numbers.title = "Numbers"
    numbers["A1"] = 1
    numbers["A2"] = 2
    numbers["B1"] = "=SUM(A1:A2)"

    words = wb.create_sheet("Words")
    words["A1"] = "foo"
    words["B1"] = '=A1&"bar"'
    wb.save(bio)

    return _patch_xlsx(
        bio.getvalue(),
        {
            "xl/worksheets/sheet1.xml": ("B1", 3),
            "xl/worksheets/sheet2.xml": ("B1", "foobar"),
        },
    )


@pytest.mark.offline
@pytest.mark.parametrize(
    ("cached_value", "expected", "rewrite"),
    [
        # No cached value at all: index the formula text.
        pytest.param(None, "=SUM(A1:A2)", None, id="uncached"),
        # Excel caches a formula that evaluates to "" as an empty <v/>: the
        # cell is empty, not uncomputed, so its formula text is not content.
        pytest.param("", "", None, id="empty-result"),
        # A declared dimension that starts past A1 must not shift the cells.
        pytest.param(
            "",
            "",
            lambda data: _set_dimension(data, "B1:B1"),
            id="empty-result-dimension-past-a1",
        ),
        # Rows and cells without an ``r`` reference follow the one before.
        pytest.param("", "", lambda data: _drop_cell_refs(data), id="no-refs"),
    ],
)
def test_extract_text_xlsx_falls_back_to_formula_text_when_cache_missing(
    cached_value, expected, rewrite
):
    file_bytes = _make_xlsx_bytes(cached_formula_value=cached_value)
    if rewrite is not None:
        file_bytes = rewrite(file_bytes)

    text = extract_text(file_bytes, "xlsx")

    assert text.splitlines()[1] == f"1\t{expected}"


def _make_blank_xlsx_bytes(*, fill: object = None) -> bytes:
    """An openpyxl-saved workbook whose sheets hold no cell content unless
    ``fill`` is given: titles and separators are all the extractor emits."""
    bio = BytesIO()
    wb = Workbook()
    wb.active.title = "Cover"
    data = wb.create_sheet("Data")
    if fill is not None:
        data["A1"] = fill
    wb.save(bio)
    return bio.getvalue()


@pytest.mark.offline
@pytest.mark.parametrize(
    "fill",
    [None, "   ", "\t\n"],
    ids=["no-cells", "spaces", "tab-newline"],
)
def test_extract_text_xlsx_without_any_cell_content_extracts_nothing(fill):
    # Sheet titles, separators and whitespace-only cells are formatting, not
    # body text: the extractor must return "" so LegacyParser's "no usable
    # text" guard fails the doc instead of persisting it. The tab/newline case
    # must be judged before escaping, which turns it into visible text.
    assert extract_text(_make_blank_xlsx_bytes(fill=fill), "xlsx") == ""


@pytest.mark.offline
def test_extract_text_xlsx_keeps_formatting_when_a_sheet_has_content():
    # The blank-workbook guard must not drop the visible sheet separators of a
    # workbook that does have content, including the empty sheet's title.
    text = extract_text(_make_blank_xlsx_bytes(fill=0), "xlsx")

    assert text == (
        "==================== Sheet: Cover ====================\n"
        "\n"
        "==================== Sheet: Data ====================\n"
        "0\n"
        "===================="
    )


@pytest.mark.offline
def test_extract_text_xlsx_handles_multiple_sheets_and_string_results():
    file_bytes = _make_multi_sheet_xlsx_bytes()

    text = extract_text(file_bytes, "xlsx")

    # Both sheets are emitted, matched to their own formula view by title.
    assert "Sheet: Numbers" in text
    assert "Sheet: Words" in text
    # Numeric cached result preferred over the SUM formula text.
    assert "3" in text
    assert "=SUM(A1:A2)" not in text
    # String cached result preferred over the concatenation formula text.
    assert "foobar" in text
    assert '=A1&"bar"' not in text


def _make_ragged_rows_xlsx_bytes() -> bytes:
    """Rows of unequal width, a row holding no cell, and an uncached formula."""
    bio = BytesIO()
    wb = Workbook()
    ws = wb.active
    ws.title = "Ragged"
    ws["A1"] = "header-a"
    ws["C1"] = "header-c"  # B1 empty
    ws["A2"] = "x"
    ws["B2"] = "y"
    ws["C2"] = "z"
    ws["D2"] = "w"  # the widest row
    ws["A3"] = "short"
    ws["B5"] = "=A2"  # row 4 holds no cell
    wb.save(bio)
    return bio.getvalue()


_RAGGED_ROWS_TEXT = [
    "header-a\t\theader-c\t",
    "x\ty\tz\tw",
    "short\t\t\t",
    "",
    "\t=A2\t\t",
]


def _rewrite_sheet1(file_bytes: bytes, rewrite) -> bytes:
    """Return the workbook with ``rewrite(root)`` applied to ``sheet1.xml``."""
    patched = BytesIO()
    with (
        ZipFile(BytesIO(file_bytes)) as source,
        ZipFile(patched, "w", ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                root = ET.fromstring(data)
                rewrite(root)
                data = ET.tostring(root, encoding="utf-8")
            target.writestr(item, data)
    return patched.getvalue()


def _set_dimension(file_bytes: bytes, ref: str | None) -> bytes:
    """Declare ``ref`` as the sheet's ``<dimension>``, or drop it for ``None``."""

    def rewrite(root) -> None:
        dimension = root.find("main:dimension", _NS)
        assert dimension is not None
        if ref is None:
            root.remove(dimension)
        else:
            dimension.set("ref", ref)

    return _rewrite_sheet1(file_bytes, rewrite)


def _drop_cell_refs(file_bytes: bytes) -> bytes:
    """Remove every ``<row r>`` and ``<c r>``; both are optional in OOXML."""

    def rewrite(root) -> None:
        for tag in ("row", "c"):
            for element in root.iter(f"{{{_NS_URI}}}{tag}"):
                element.attrib.pop("r", None)

    return _rewrite_sheet1(file_bytes, rewrite)


@pytest.mark.offline
def test_extract_text_xlsx_pads_ragged_rows_to_the_sheet_width():
    text = extract_text(_make_ragged_rows_xlsx_bytes(), "xlsx")

    assert text.splitlines()[1:-1] == _RAGGED_ROWS_TEXT


@pytest.mark.offline
@pytest.mark.parametrize(
    "dimension",
    [
        "A1",
        "A1:XFD1048576",
    ],
)
def test_extract_text_xlsx_ignores_the_declared_dimension(dimension):
    """The cells decide what is extracted, not the producer's ``<dimension>``.

    A read-only sheet trusts that element: too small a range drops the cells
    outside it without an error, too large a one pads every row out to it.
    """
    file_bytes = _set_dimension(_make_ragged_rows_xlsx_bytes(), dimension)

    text = extract_text(file_bytes, "xlsx")

    assert text.splitlines()[1:-1] == _RAGGED_ROWS_TEXT


def _append_empty_rows(file_bytes: bytes, *numbers: int) -> bytes:
    """Append ``<row>`` elements without cells, e.g. formatted empty rows."""

    def rewrite(root) -> None:
        sheet_data = root.find("main:sheetData", _NS)
        for number in numbers:
            ET.SubElement(
                sheet_data,
                f"{{{_NS_URI}}}row",
                {"r": str(number), "ht": "30", "customHeight": "1"},
            )

    return _rewrite_sheet1(file_bytes, rewrite)


@pytest.mark.offline
def test_extract_text_xlsx_does_not_buffer_rows_after_the_last_cell():
    """A formatted empty row far below the cells must not be buffered per row.

    Read-only iteration emits every row up to it; in a real sheet that row can
    be the last one, 1048576.
    """
    import tracemalloc

    file_bytes = _append_empty_rows(_make_ragged_rows_xlsx_bytes(), 150_000)

    tracemalloc.start()
    try:
        text = extract_text(file_bytes, "xlsx")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert text.splitlines()[1:-1] == _RAGGED_ROWS_TEXT
    # One buffered entry per row took about 9 MiB here; parsing takes under 1.
    assert peak < 3 * 1024 * 1024


@pytest.mark.offline
@pytest.mark.parametrize("failing_load", [None, 1, 2])
def test_extract_text_xlsx_closes_every_workbook_it_opened(monkeypatch, failing_load):
    """Both workbooks are closed, also when the second load or the read fails."""
    import openpyxl

    real_load = openpyxl.load_workbook
    opened: list = []
    closed: list = []

    def load_workbook(*args, **kwargs):
        if failing_load == len(opened) + 1:
            opened.append(None)
            raise ValueError("broken workbook")
        workbook = real_load(*args, **kwargs)
        real_close = workbook.close
        opened.append(workbook)

        def close() -> None:
            closed.append(workbook)
            real_close()

        workbook.close = close
        return workbook

    monkeypatch.setattr(openpyxl, "load_workbook", load_workbook)
    file_bytes = _make_ragged_rows_xlsx_bytes()

    if failing_load is None:
        extract_text(file_bytes, "xlsx")
    else:
        with pytest.raises(ValueError, match="broken workbook"):
            extract_text(file_bytes, "xlsx")

    loaded = [workbook for workbook in opened if workbook is not None]
    assert all(workbook.read_only for workbook in loaded)
    assert closed == loaded[::-1]
    assert len(closed) == {None: 2, 1: 0, 2: 1}[failing_load]


def _retype_b1_formula(
    file_bytes: bytes, attrs: dict[str, str], formula_text: str | None
) -> bytes:
    """Rewrite the ``<f>`` node of cell B1 in ``sheet1.xml``.

    ``openpyxl`` cannot write array or data-table formulas without cached
    values the way other producers do, so the tests build an ordinary formula
    workbook and retype its formula node here. Any cached ``<v>`` is kept.
    """

    patched = BytesIO()
    with (
        ZipFile(BytesIO(file_bytes)) as source,
        ZipFile(patched, "w", ZIP_DEFLATED) as target,
    ):
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                root = ET.fromstring(data)
                cell = root.find(".//main:c[@r='B1']", _NS)
                formula_node = cell.find("main:f", _NS)
                for key, value in attrs.items():
                    formula_node.set(key, value)
                formula_node.text = formula_text
                data = ET.tostring(root, encoding="utf-8")
            target.writestr(item, data)
    return patched.getvalue()


@pytest.mark.offline
@pytest.mark.parametrize("formula", ["=A1:A2*2", "=_xlfn._xlws.FILTER(A1:A2,A1:A2>1)"])
@pytest.mark.parametrize("cached_value", [None, 0, 3, "calculated"])
def test_extract_text_xlsx_preserves_array_formula_content(formula, cached_value):
    """Array formula objects must yield cached values or their formula text."""
    file_bytes = _retype_b1_formula(
        _make_xlsx_bytes(cached_formula_value=cached_value),
        {"t": "array", "ref": "B1:B2"},
        formula.removeprefix("="),
    )

    text = extract_text(file_bytes, "xlsx")

    expected = formula if cached_value is None else str(cached_value)
    assert text.splitlines()[1] == f"1\t{expected}"
    assert "ArrayFormula object" not in text


@pytest.mark.offline
@pytest.mark.parametrize("cached_value", [None, 0, 3, "calculated"])
def test_extract_text_xlsx_never_indexes_data_table_formula_object(cached_value):
    """A data-table formula carries no text: cached value or an empty cell.

    openpyxl >= 3.1 reads it as a ``DataTableFormula`` object and older
    versions as a bare ``"="``; neither may reach the extracted text.
    """
    file_bytes = _retype_b1_formula(
        _make_xlsx_bytes(cached_formula_value=cached_value),
        {"t": "dataTable", "ref": "B1:B1", "dt2D": "0", "dtr": "0", "r1": "A1"},
        None,
    )

    text = extract_text(file_bytes, "xlsx")

    expected = "" if cached_value is None else str(cached_value)
    assert text.splitlines()[1] == f"1\t{expected}"
    assert "DataTableFormula" not in text
    assert " object at 0x" not in text


@pytest.mark.offline
@pytest.mark.parametrize("group_depth", [0, 1, 2])
def test_extract_text_pptx_preserves_grouped_text_and_order(group_depth):
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])

    def add_text(shapes, text):
        shape = shapes.add_textbox(0, 0, Inches(2), Inches(1))
        shape.text = text
        return shape

    add_text(slide.shapes, "Before")
    shapes = slide.shapes
    for _ in range(group_depth):
        shapes = shapes.add_group_shape().shapes
    add_text(shapes, "Grouped paragraph\nSecond paragraph\vSoft break")
    shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, Inches(1), Inches(1))
    shapes.add_group_shape()  # Empty groups must not add spurious newlines.
    add_text(shapes, "")  # Keep the existing empty-textbox newline behavior.
    # PowerPoint saves a shape whose text holds an equation in
    # mc:AlternateContent: the shape in mc:Choice, a picture of it in
    # mc:Fallback. The shape's text is read once; the equation is not.
    equation = add_text(shapes, "Energy:\nat rest")
    equation.element.xpath("./p:txBody/a:p/a:r")[0].addnext(
        parse_xml(
            '<a14:m xmlns:a14="http://schemas.microsoft.com/office/drawing/2010/main">'
            '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument'
            '/2006/math"><m:r><m:t>E=mc</m:t></m:r></m:oMath></a14:m>'
        )
    )
    picture = add_text(shapes, "Picture of the shape")
    wrap_alternate(equation.element, fallback=picture.element, requires="a14")
    # A group in the chosen branch is read, here from a wrapper inside another
    # wrapper's mc:Choice, and so is a lone mc:Fallback. An empty wrapper adds
    # nothing.
    wrapped_group = shapes.add_group_shape()
    add_text(wrapped_group.shapes, "Wrapped group")
    wrap_alternate(
        wrap_alternate(wrapped_group.element, requires="p14"), requires="a14"
    )
    wrap_alternate(fallback=add_text(shapes, "Only fallback").element)
    shapes.element.append(
        parse_xml(
            '<mc:AlternateContent xmlns:mc="http://schemas.openxmlformats.org'
            '/markup-compatibility/2006"/>'
        )
    )
    # Ink is a p:contentPart in mc:Choice. python-pptx fails on one at the top
    # of a slide, so it stays out, as when the wrapper was skipped.
    ink = parse_xml(
        '<p:contentPart xmlns:p="http://schemas.openxmlformats.org/presentationml'
        '/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument'
        '/2006/relationships" r:id="rId99"/>'
    )
    shapes.element.append(ink)
    wrap_alternate(ink, requires="p14")
    add_text(shapes, "Group sibling")
    # A text shape that is neither a text box nor has a geometry: python-pptx
    # cannot classify it, but its text must still be extracted. If the guard
    # below stops raising, this shape no longer pins that.
    unclassified = add_text(shapes, "Unclassified shape")
    del unclassified.element.xpath("./p:nvSpPr/p:cNvSpPr")[0].attrib["txBox"]
    unclassified.element.spPr.remove(unclassified.element.spPr.prstGeom)
    with pytest.raises(NotImplementedError):
        unclassified.shape_type
    add_text(slide.shapes, "After")
    next_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    add_text(next_slide.shapes, "Next slide")
    file_bytes = BytesIO()
    presentation.save(file_bytes)

    # The soft break comes out as "\n": the pipeline's sanitizer deletes "\v".
    assert extract_text(file_bytes.getvalue(), "pptx") == (
        "Before\nGrouped paragraph\nSecond paragraph\nSoft break\n\n"
        "Energy:\nat rest\nWrapped group\nOnly fallback\n"
        "Group sibling\nUnclassified shape\nAfter\nNext slide\n"
    )


def _add_diagram(slide, points: str, connections: str) -> Part:
    """Add a SmartArt frame to ``slide`` and return its data part."""
    namespaces = (
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:dgm="http://schemas.openxmlformats.org/drawingml/2006/diagram" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006'
        '/relationships"'
    )
    package = slide.part.package
    part = Part(
        PackURI(f"/ppt/diagrams/data{len(slide.part.rels)}.xml"),
        CT.DML_DIAGRAM_DATA,
        package,
        f"<dgm:dataModel {namespaces}><dgm:ptLst>{points}</dgm:ptLst>"
        f"<dgm:cxnLst>{connections}</dgm:cxnLst></dgm:dataModel>".encode(),
    )
    slide.shapes._spTree.append(
        parse_xml(
            f"<p:graphicFrame {namespaces}><p:nvGraphicFramePr>"
            '<p:cNvPr id="99" name="Diagram"/><p:cNvGraphicFramePr/><p:nvPr/>'
            "</p:nvGraphicFramePr><p:xfrm/><a:graphic><a:graphicData "
            'uri="http://schemas.openxmlformats.org/drawingml/2006/diagram">'
            f'<dgm:relIds r:dm="{slide.part.relate_to(part, RT.DIAGRAM_DATA)}"/>'
            "</a:graphicData></a:graphic></p:graphicFrame>"
        )
    )
    return part


def _diagram_point(model_id: str, *paragraphs: str, kind: str = "node") -> str:
    """A ``dgm:pt``; each vertical tab in a paragraph becomes a soft break."""
    body = "".join(
        "<a:p>"
        + "<a:br/>".join(f"<a:r><a:t>{run}</a:t></a:r>" for run in text.split("\v"))
        + "</a:p>"
        for text in paragraphs
    )
    return f'<dgm:pt modelId="{model_id}" type="{kind}"><dgm:t>{body}</dgm:t></dgm:pt>'


@pytest.mark.offline
def test_extract_text_pptx_reads_tables_charts_and_diagrams_in_shape_order():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(0, 0, Inches(2), Inches(1)).text = "Heading"

    table = slide.shapes.add_table(
        3, 3, Inches(0), Inches(1), Inches(4), Inches(2)
    ).table
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 0).text = "Metric"
    # PowerPoint hides text left in a spanned cell; it must not be extracted.
    table.cell(0, 1).text = "hidden"
    table.cell(0, 2).text = "Notes"
    table.cell(1, 0).text = "Latency"
    table.cell(1, 1).text = "12\tms"
    table.cell(1, 2).text = "p95\np99\vtail\\ref"
    # All-empty trailing row must not emit blank tab lines.

    # PowerPoint wraps a frame in mc:AlternateContent as well (a SmartArt
    # diagram that holds an equation, a chart of a newer kind); a table in the
    # chosen branch is read like any other.
    wrapped = slide.shapes.add_table(1, 1, Inches(0), Inches(3), Inches(2), Inches(1))
    wrapped.table.cell(0, 0).text = "Wrapped table"
    wrap_alternate(wrapped.element, requires="a14")

    empty_table = slide.shapes.add_table(
        1, 2, Inches(0), Inches(3), Inches(2), Inches(1)
    ).table
    empty_table.cell(0, 0).text = ""

    chart_data = CategoryChartData()
    chart_data.categories = ["Projected units"]
    chart_data.add_series("Units", [12])

    def add_chart():
        return slide.shapes.add_chart(
            XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(2), Inches(1), chart_data
        ).chart

    add_chart()  # A chart without a title contributes no line.
    add_chart().chart_title.text_frame.text = "Units sold\vQuarterly"
    linked = add_chart().chart_title
    linked.element.insert(
        0,
        parse_xml(
            '<c:tx xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            "<c:strRef><c:f>Sheet1!$A$2</c:f><c:strCache>"
            '<c:ptCount val="1"/><c:pt idx="0"><c:v>Projected units</c:v></c:pt>'
            "</c:strCache></c:strRef></c:tx>"
        ),
    )
    # Frames that do not resolve to a chart part contribute nothing, as before
    # charts were read: a dangling rId, an external target, no r:id at all, and
    # a relationship to a part that is not a chart.
    for broken in ("dangling", "external", "no-rid", "not-chart"):
        frame_chart = add_chart()
        frame_chart.chart_title.text_frame.text = "Unreachable"
        ref = slide.shapes[-1]._element.xpath(".//c:chart")[0]
        if broken == "dangling":
            ref.set(qn("r:id"), "rId999")
        elif broken == "external":
            ref.set(qn("r:id"), slide.part.relate_to("http://x/c", RT.CHART, True))
        elif broken == "no-rid":
            del ref.attrib[qn("r:id")]
        else:
            ref.set(
                qn("r:id"),
                slide.part.relate_to(slide.slide_layout.part, RT.SLIDE_LAYOUT),
            )

    # An organization chart whose points and connections are not listed in the
    # order it shows. ``srcOrd`` is a number ("10" comes after "9") and equal
    # ones keep the file's order, an assistant is a child like any other, a
    # connection's own points hold text, and layout points and connections are
    # not part of the hierarchy.
    _add_diagram(
        slide,
        _diagram_point("root", kind="doc")
        + _diagram_point("sales", "Head of sales")
        + _diagram_point("title", "Chief executive", kind="sibTrans")
        + _diagram_point("clerk", "Clerk")
        + _diagram_point("intern", "Intern")
        + _diagram_point("empty", "")
        + _diagram_point("link", "reports to", kind="parTrans")
        + _diagram_point("ceo", "Ada Smith", "Founder\vsince 1999")
        + _diagram_point("aide", "Assistant", kind="asst")
        + _diagram_point("layout", "Layout text", kind="pres"),
        '<dgm:cxn srcId="ceo" destId="sales" srcOrd="10" sibTransId="link"/>'
        '<dgm:cxn srcId="ceo" destId="aide" srcOrd="9" parTransId="link"/>'
        '<dgm:cxn srcId="sales" destId="clerk" srcOrd="0"/>'
        '<dgm:cxn srcId="sales" destId="intern" srcOrd="0"/>'
        '<dgm:cxn srcId="sales" destId="empty" srcOrd="1"/>'
        '<dgm:cxn srcId="ceo" destId="layout" srcOrd="0" type="presOf"/>'
        '<dgm:cxn srcId="root" destId="ceo" srcOrd="0" sibTransId="title"/>'
        # A loop must not hang the reader, nor a shared "link" repeat its text.
        '<dgm:cxn srcId="clerk" destId="ceo" srcOrd="0"/>',
    )
    # Some older files have the frame's relIds in the main DrawingML namespace.
    _add_diagram(
        slide,
        _diagram_point("root", kind="doc") + _diagram_point("a", "Older file"),
        '<dgm:cxn srcId="root" destId="a" srcOrd="0"/>',
    )
    frame = slide.shapes[-1]._element
    frame.getparent().replace(
        frame,
        parse_xml(etree.tostring(frame).replace(b"dgm:relIds", b"a:relIds")),
    )
    # Diagrams that do not resolve or parse contribute nothing, like charts.
    for broken in (
        "dangling",
        "external",
        "not-diagram",
        "not-xml",
        "bad-order",
        "bad-run",
    ):
        order = "first" if broken == "bad-order" else "0"
        part = _add_diagram(
            slide,
            _diagram_point("root", kind="doc")
            + _diagram_point("a", f"Unread {broken}"),
            f'<dgm:cxn srcId="root" destId="a" srcOrd="{order}"/>',
        )
        ref = next(
            slide.shapes[-1]._element.iter(
                "{http://schemas.openxmlformats.org/drawingml/2006/diagram}relIds"
            )
        )
        if broken == "dangling":
            ref.set(qn("r:dm"), "rId999")
        elif broken == "external":
            ref.set(
                qn("r:dm"), slide.part.relate_to("http://x/d", RT.DIAGRAM_DATA, True)
            )
        elif broken == "not-diagram":
            ref.set(qn("r:dm"), slide.part.relate_to(part, RT.DIAGRAM_LAYOUT))
        elif broken == "not-xml":
            part._blob = b"<dgm:dataModel"
        elif broken == "bad-run":
            part._blob = part.blob.replace(b"</a:p>", b"<a:r/></a:p>")
    slide.shapes.add_textbox(0, Inches(4), Inches(2), Inches(1)).text = "Footer"
    file_bytes = BytesIO()
    presentation.save(file_bytes)

    assert extract_text(file_bytes.getvalue(), "pptx") == (
        "Heading\n"
        "Metric\t\tNotes\n"
        "Latency\t12&emsp;&emsp;ms\tp95<br>p99<br>tail\\\\ref\n"
        "Wrapped table\n"
        "Units sold\nQuarterly\nProjected units\n"
        "Ada Smith\nFounder\nsince 1999\nChief executive\n"
        "reports to\nAssistant\nHead of sales\nClerk\nIntern\n"
        "Older file\n"
        "Footer\n"
    )


@pytest.mark.offline
@pytest.mark.parametrize("kind", ["chart", "diagram"])
def test_extract_text_pptx_counts_repeated_part_text_across_slides(monkeypatch, kind):
    def deck_bytes(references: int) -> bytes:
        deck = Presentation()
        first = deck.slides.add_slide(deck.slide_layouts[6])
        if kind == "chart":
            data = CategoryChartData()
            data.categories = ["May"]
            data.add_series("Orders", [12])
            frame = first.shapes.add_chart(
                XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(2), Inches(1), data
            )
            frame.chart.chart_title.text_frame.text = "Sales"
            part, reltype, attribute = frame.chart_part, RT.CHART, qn("r:id")
        else:
            part = _add_diagram(
                first,
                _diagram_point("root", kind="doc") + _diagram_point("a", "Sales"),
                '<dgm:cxn srcId="root" destId="a" srcOrd="0"/>',
            )
            reltype, attribute = RT.DIAGRAM_DATA, qn("r:dm")
        # Further frames on a second slide display the same part.
        second = deck.slides.add_slide(deck.slide_layouts[6])
        rid = second.part.relate_to(part, reltype)
        for _ in range(references - 1):
            copy = deepcopy(first.shapes[0]._element)
            next(e for e in copy.iter() if attribute in e.attrib).set(attribute, rid)
            second.shapes._spTree.append(copy)
        stream = BytesIO()
        deck.save(stream)
        return stream.getvalue()

    # The first text is paid for by its XML; only the repeats count.
    monkeypatch.setattr(
        "lightrag.constants.PPTX_MAX_REPEATED_PART_TEXT_CHARS", len("Sales\n")
    )
    assert extract_text(deck_bytes(2), "pptx") == "Sales\nSales\n"
    with pytest.raises(
        LegacyExtractionError, match="repeated chart titles and diagrams"
    ):
        extract_text(deck_bytes(3), "pptx")


@pytest.mark.offline
def test_extract_text_pptx_includes_speaker_notes_after_each_slide():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Q3 results"
    slide.placeholders[1].text = "Revenue up 12%"
    # The soft break comes out as "\n", as in slide text.
    slide.notes_slide.notes_text_frame.text = (
        "Growth came from the Pune launch,\vnot from pricing."
    )
    # A slide without notes (and one with an empty notes slide) adds nothing.
    bare = presentation.slides.add_slide(presentation.slide_layouts[6])
    bare.shapes.add_textbox(0, 0, Inches(2), Inches(1)).text = "No notes"
    empty = presentation.slides.add_slide(presentation.slide_layouts[6])
    empty.shapes.add_textbox(0, 0, Inches(2), Inches(1)).text = "Empty notes"
    empty.notes_slide.notes_text_frame.text = ""
    # Notes whose text holds an equation sit in mc:AlternateContent, as a
    # slide shape does; the chosen branch is read.
    wrapped = presentation.slides.add_slide(presentation.slide_layouts[6])
    wrapped.shapes.add_textbox(0, 0, Inches(2), Inches(1)).text = "Wrapped notes"
    wrapped.notes_slide.notes_text_frame.text = "Mass and energy"
    wrap_alternate(wrapped.notes_slide.notes_placeholder.element, requires="a14")
    file_bytes = BytesIO()
    presentation.save(file_bytes)

    assert extract_text(file_bytes.getvalue(), "pptx") == (
        "Q3 results\nRevenue up 12%\n"
        "Growth came from the Pune launch,\nnot from pricing.\n"
        "No notes\nEmpty notes\nWrapped notes\nMass and energy\n"
    )


def _docx_bytes(document) -> bytes:
    file_bytes = BytesIO()
    document.save(file_bytes)
    return file_bytes.getvalue()


@pytest.mark.offline
def test_extract_text_docx_keeps_horizontally_merged_cell_text_once():
    document = Document()
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).merge(table.cell(0, 2)).text = "Quarterly report"
    for column, text in enumerate(("Q1", "Q2", "Q3")):
        table.cell(1, column).text = text

    # The merged cell still takes three columns, so the rows stay aligned.
    assert extract_text(_docx_bytes(document), "docx") == (
        "Quarterly report\t\t\nQ1\tQ2\tQ3"
    )


@pytest.mark.offline
@pytest.mark.parametrize("wrapped", [False, True])
def test_extract_text_docx_repeats_vertically_merged_cell_text_per_row(wrapped):
    document = Document()
    table = document.add_table(rows=3, cols=2)
    table.cell(0, 0).merge(table.cell(2, 0)).text = "Region"
    table.cell(0, 1).text = "North"
    table.cell(1, 1).text = "South"
    table.cell(2, 1).text = "East"
    if wrapped:
        row = table.rows[1]._tr
        wrap_alternate(row.tc_lst[0])
        wrap_alternate(row)

    assert extract_text(_docx_bytes(document), "docx") == (
        "Region\tNorth\nRegion\tSouth\nRegion\tEast"
    )


@pytest.mark.offline
def test_extract_text_docx_block_merged_cell_text_is_once_per_row():
    document = Document()
    table = document.add_table(rows=2, cols=3)
    table.cell(0, 0).merge(table.cell(1, 1)).text = "Block"
    table.cell(0, 2).text = "A"
    table.cell(1, 2).text = "B"

    assert extract_text(_docx_bytes(document), "docx") == "Block\t\tA\nBlock\t\tB"


def _filled_table(document, rows: int, cols: int):
    table = document.add_table(rows=rows, cols=cols)
    for row in range(rows):
        for column in range(cols):
            table.cell(row, column).text = f"r{row}c{column}"
    return table


def _skip_grid_columns(row, *, before: int = 0, after: int = 0) -> None:
    """Drop cells from a row's ends and record them as gridBefore/gridAfter."""
    tr = row._tr
    for _ in range(before):
        tr.remove(tr.tc_lst[0])
    for _ in range(after):
        tr.remove(tr.tc_lst[-1])
    tr_pr = tr.get_or_add_trPr()
    for tag, count in (("w:gridBefore", before), ("w:gridAfter", after)):
        if count:
            node = OxmlElement(tag)
            node.set(qn("w:val"), str(count))
            tr_pr.append(node)


@pytest.mark.offline
def test_extract_text_docx_grid_before_row_keeps_cells_in_their_columns():
    document = Document()
    table = _filled_table(document, 3, 3)
    _skip_grid_columns(table.rows[1], before=1)

    assert extract_text(_docx_bytes(document), "docx") == (
        "r0c0\tr0c1\tr0c2\n\tr1c1\tr1c2\nr2c0\tr2c1\tr2c2"
    )


@pytest.mark.offline
def test_extract_text_docx_grid_after_row_keeps_trailing_columns():
    document = Document()
    table = _filled_table(document, 2, 3)
    _skip_grid_columns(table.rows[0], after=2)

    assert extract_text(_docx_bytes(document), "docx") == "r0c0\t\t\nr1c0\tr1c1\tr1c2"


@pytest.mark.offline
def test_extract_text_docx_vertical_merge_below_grid_before_row():
    document = Document()
    table = _filled_table(document, 2, 3)
    table.cell(0, 2).merge(table.cell(1, 2)).text = "Total"
    _skip_grid_columns(table.rows[0], before=1)

    # The continuation in row 2 sits under grid column 2, which row 1
    # reaches only after its skipped first column.
    assert extract_text(_docx_bytes(document), "docx") == (
        "\tr0c1\tTotal\nr1c0\tr1c1\tTotal"
    )


@pytest.mark.offline
def test_extract_text_docx_vertical_merge_continuation_without_cell_above():
    document = Document()
    table = _filled_table(document, 1, 2)
    v_merge = OxmlElement("w:vMerge")
    table.cell(0, 0)._tc.get_or_add_tcPr().append(v_merge)

    # A malformed continuation in the first row has nothing to repeat.
    assert extract_text(_docx_bytes(document), "docx") == "\tr0c1"


_W_URI = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W_DECL = f'xmlns:w="{_W_URI}"'


def _built_docx_bytes(build) -> bytes:
    """Save a python-docx document after ``build`` has added its content."""

    document = Document()
    build(document)
    out = BytesIO()
    document.save(out)
    return out.getvalue()


def _append_xml(document, xml: str) -> None:
    """Insert raw WordprocessingML before the body's closing ``w:sectPr``."""

    body = document.element.body
    body.insert(len(body) - 1, parse_xml(xml))


_M_DECL = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
_MC_DECL = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'


def _run(text: str) -> str:
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


@pytest.mark.offline
def test_extract_text_docx_reads_blocks_inside_content_controls_and_custom_xml():
    table = (
        "<w:tbl><w:tblPr/><w:tblGrid><w:gridCol/></w:tblGrid>"
        f"<w:tr><w:tc><w:p>{_run('Cell in a control')}</w:p></w:tc></w:tr></w:tbl>"
    )

    def build(document):
        document.add_paragraph("Before")
        _append_xml(
            document,
            f"<w:sdt {_W_DECL}><w:sdtPr/><w:sdtContent>"
            f"<w:p>{_run('In a control')}</w:p>{table}"
            "</w:sdtContent></w:sdt>",
        )
        _append_xml(
            document,
            f'<w:customXml {_W_DECL} w:element="clause">'
            f"<w:p>{_run('In custom XML')}</w:p></w:customXml>",
        )
        document.add_paragraph("After")

    assert extract_text(_built_docx_bytes(build), "docx") == (
        "Before\nIn a control\n\nCell in a control\n\nIn custom XML\nAfter"
    )


@pytest.mark.offline
def test_extract_text_docx_reads_runs_nested_in_a_paragraph():
    paragraphs = [
        _run("Signed by ")
        + f"<w:sdt><w:sdtPr/><w:sdtContent>{_run('Jane Doe')}</w:sdtContent></w:sdt>",
        _run("Dose: ")
        + f'<w:ins w:id="1" w:author="a">{_run("20 mg")}</w:ins>'
        + '<w:del w:id="2" w:author="a"><w:r><w:tab/><w:delText>10 mg</w:delText></w:r></w:del>',
        _run("Updated ")
        + f'<w:fldSimple w:instr="DATE">{_run("2024-05-01")}</w:fldSimple>',
        f'<w:smartTag w:uri="urn:x" w:element="place">{_run("Reutlingen")}</w:smartTag>',
        # Insert Symbol writes "≤" and "±" as w:sym, not w:t. The Symbol font is
        # read; another font's character has no known code page and stays out.
        '<w:r><w:t>p</w:t><w:sym w:font="Symbol" w:char="F0A3"/>'
        '<w:t>0.05 and A</w:t><w:sym w:font="Symbol" w:char="F0B1"/><w:t>B</w:t></w:r>',
        '<w:r><w:t>done </w:t><w:sym w:font="Wingdings" w:char="F0FC"/></w:r>',
        # An equation, inline or on its own line, is read as the LaTeX the
        # native walkers write, without their tag.
        _run("Energy ")
        + f"<m:oMath {_M_DECL}><m:r><m:t>E=m</m:t></m:r><m:sSup><m:e><m:r>"
        "<m:t>c</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>"
        "</m:oMath>" + _run(" holds"),
        # A control word is kept apart from the next run: by the converter's
        # own trailing space, or by one added after a bare control word.
        _run("a")
        + f"<m:oMath {_M_DECL}><m:r><m:t>\u2264</m:t></m:r></m:oMath>"
        + _run("b")
        + f"<m:oMath {_M_DECL}><m:r><m:t>\u225c</m:t></m:r></m:oMath>"
        + _run("c"),
        # Display equations go one per line, and a blank one adds no line. One
        # wrapped in mc:AlternateContent is read from the branch a reader
        # shows. Word-level content inside an equation is read in place: the
        # hyperlinked run is part of the formula.
        f"<m:oMathPara {_M_DECL} {_MC_DECL}><mc:AlternateContent>"
        '<mc:Choice Requires="w14"><m:oMath><m:r><m:t>x=2</m:t></m:r></m:oMath>'
        "</mc:Choice><mc:Fallback><m:oMath><m:r><m:t>FALLBACK</m:t></m:r>"
        "</m:oMath></mc:Fallback></mc:AlternateContent>"
        "<m:oMath/><m:oMath><m:r><m:t>x+</m:t></m:r>"
        f'<w:hyperlink w:anchor="eq">{_run("9")}</w:hyperlink>'
        "<m:r><m:t>=3</m:t></m:r></m:oMath>"
        "</m:oMathPara>",
    ]

    def build(document):
        for content in paragraphs:
            _append_xml(document, f"<w:p {_W_DECL}>{content}</w:p>")

    assert extract_text(_built_docx_bytes(build), "docx") == (
        "Signed by Jane Doe\nDose: 20 mg\nUpdated 2024-05-01\nReutlingen"
        "\np\u22640.05 and A\u00b1B\ndone "
        "\nEnergy E=m{c}^{2} holds"
        "\na\\leq b\\triangleq c"
        "\nx=2\nx+9=3"
    )


@pytest.mark.offline
def test_extract_text_docx_leaves_out_runs_that_are_not_the_paragraph_text():
    mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    content = (
        f'<w:moveFrom w:id="3" w:author="a">{_run("OLD PLACE")}</w:moveFrom>'
        f'<w:moveTo w:id="4" w:author="a">{_run("NEW PLACE")}</w:moveTo>'
        "<w:r><w:ruby><w:rubyPr/><w:rt><w:r><w:t>kan</w:t></w:r></w:rt>"
        "<w:rubyBase><w:r><w:t>漢</w:t></w:r></w:rubyBase></w:ruby></w:r>"
        f'<w:r><mc:AlternateContent xmlns:mc="{mc}"><mc:Choice Requires="wps">'
        f"<w:txbxContent><w:p>{_run('BOX')}</w:p></w:txbxContent></mc:Choice>"
        f"<mc:Fallback><w:pict><w:txbxContent><w:p>{_run('BOX COPY')}</w:p>"
        "</w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r>"
        f'<mc:AlternateContent xmlns:mc="{mc}"><mc:Choice Requires="w14">'
        f"{_run('CHOICE')}</mc:Choice><mc:Fallback>{_run('FALLBACK')}</mc:Fallback>"
        "</mc:AlternateContent>"
        # A nested complex field inside the IF's code: its cached PAGE result
        # (1) is code, not paragraph text; Word shows only the outer result.
        # The nested field sits under a generic inline container and an
        # AlternateContent choice, so the hidden set must be threaded through
        # both recursive walks; the trailing run stays after the outer result.
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> IF </w:instrText></w:r>"
        '<w:ins w:id="5" w:author="a">'
        f'<mc:AlternateContent xmlns:mc="{mc}"><mc:Choice Requires="w14">'
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> PAGE </w:instrText></w:r>"
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f"{_run('1')}"
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        f"</mc:Choice><mc:Fallback>{_run('fallback')}</mc:Fallback>"
        "</mc:AlternateContent>"
        "</w:ins>"
        '<w:r><w:instrText> = 1 "one" "many" </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f"{_run('one')}"
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        f"{_run(' tail')}"
        # The same with a display equation as the nested result, wrapped in
        # AlternateContent inside its m:oMathPara: the equation is hidden.
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> IF </w:instrText></w:r>"
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        "<w:r><w:instrText> REF a </w:instrText></w:r>"
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<m:oMathPara {_M_DECL}><mc:AlternateContent xmlns:mc="{mc}">'
        '<mc:Choice Requires="w14"><m:oMath><m:r><m:t>x=2</m:t></m:r></m:oMath>'
        "</mc:Choice></mc:AlternateContent></m:oMathPara>"
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        '<w:r><w:instrText> = 1 "two" "none" </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f"{_run(' two')}"
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
    )

    def build(document):
        _append_xml(document, f"<w:p {_W_DECL}>{content}</w:p>")

    assert extract_text(_built_docx_bytes(build), "docx") == (
        "NEW PLACE漢CHOICEone tail two"
    )


@pytest.mark.offline
def test_extract_text_docx_keeps_document_order_and_reads_one_alternate_branch():
    mc = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'

    def alternate(*branches: str) -> str:
        return f"<mc:AlternateContent {mc}>{''.join(branches)}</mc:AlternateContent>"

    paragraphs = [
        # Ruby text between two pieces of the same run.
        "<w:r><w:t>before</w:t><w:ruby><w:rubyPr/><w:rt><w:r><w:t>kan</w:t>"
        "</w:r></w:rt><w:rubyBase><w:r><w:t>漢</w:t></w:r></w:rubyBase></w:ruby>"
        "<w:t>after</w:t></w:r>",
        # Two choices: only the first is shown.
        alternate(
            f'<mc:Choice Requires="w14">{_run("5")}</mc:Choice>',
            f'<mc:Choice Requires="w15">{_run("5")}</mc:Choice>',
            f"<mc:Fallback>{_run('five')}</mc:Fallback>",
        ),
        # No choice: the fallback is what is shown.
        alternate(f"<mc:Fallback>{_run('only fallback')}</mc:Fallback>"),
    ]

    def build(document):
        for content in paragraphs:
            _append_xml(document, f"<w:p {_W_DECL}>{content}</w:p>")

        add_alternate_blocks(document)

    assert extract_text(_built_docx_bytes(build), "docx") == (
        "before漢after\n5\nonly fallback\nService every 500 hours\n\n35 kg\n\nFallback only"
    )


@pytest.mark.offline
def test_extract_text_docx_reads_nested_runs_and_tables_in_table_cells():
    def cell(text: str) -> str:
        return (
            f"<w:tc><w:p>{_run(text)}</w:p></w:tc>" if text else "<w:tc><w:p/></w:tc>"
        )

    # A table nested in a cell, with an empty row that is left out.
    nested_table = (
        f"<w:tbl {_W_DECL}><w:tblPr/><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid>"
        f"<w:tr>{cell('Born')}{cell('1990')}</w:tr>"
        f"<w:tr>{cell('')}{cell('')}</w:tr>"
        f"<w:tr>{cell('City')}{cell('Paris')}</w:tr></w:tbl>"
    )

    def build(document):
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Name"
        tc = table.cell(0, 1)._tc
        tc.p_lst[0].append(
            parse_xml(
                f"<w:sdt {_W_DECL}><w:sdtPr/>"
                f"<w:sdtContent>{_run('Jane Doe')}</w:sdtContent></w:sdt>"
            )
        )
        tc.append(
            parse_xml(
                f"<w:sdt {_W_DECL}><w:sdtPr/><w:sdtContent>"
                f"<w:p>{_run('second line')}</w:p></w:sdtContent></w:sdt>"
            )
        )
        tc.append(parse_xml(nested_table))
        tc.append(parse_xml(f"<w:p {_W_DECL}>{_run('last line')}</w:p>"))

    assert extract_text(_built_docx_bytes(build), "docx") == (
        "Name\tJane Doe<br>second line<br>Born&emsp;&emsp;1990"
        "<br>City&emsp;&emsp;Paris<br>last line"
    )


@pytest.mark.offline
def test_extract_text_docx_reads_a_plain_document_as_before():
    """Direct runs, a tab, a line break, a hyperlink and a table: unchanged."""

    def build(document):
        paragraph = document.add_paragraph("one\ttwo")
        paragraph.add_run().add_break()
        paragraph.add_run("three")
        _append_xml(
            document,
            f"<w:p {_W_DECL}>{_run('see ')}"
            f'<w:hyperlink w:anchor="x">{_run("the link")}</w:hyperlink></w:p>',
        )
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "A"
        table.cell(0, 1).text = "B"

    data = _built_docx_bytes(build)
    document = Document(BytesIO(data))
    assert [p.text for p in document.paragraphs] == ["one\ttwo\nthree", "see the link"]
    assert [c.text for c in document.tables[0].rows[0].cells] == ["A", "B"]
    assert extract_text(data, "docx") == "one\ttwo\nthree\nsee the link\n\nA\tB"


@pytest.mark.offline
def test_extract_text_docx_reads_rows_and_cells_inside_content_controls():
    def cell(text: str) -> str:
        return f"<w:tc><w:p>{_run(text)}</w:p></w:tc>"

    # The repeating section includes a tracked row deletion and insertion; a
    # deletion inside a cell (Apples: 2 -> 3) keeps its row.
    edited = (
        '<w:tc><w:p><w:del w:id="3" w:author="a"><w:r><w:delText>2</w:delText>'
        f"</w:r></w:del>{_run('3')}</w:p></w:tc>"
    )
    table = (
        f"<w:tbl {_W_DECL}><w:tblPr/>"
        "<w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid>"
        f'<w:tr>{cell("Item")}<w:customXml w:element="qty">{cell("Qty")}'
        "</w:customXml></w:tr>"
        f"<w:sdt><w:sdtPr/><w:sdtContent><w:tr>{cell('Apples')}{edited}</w:tr>"
        '<w:tr><w:trPr><w:del w:id="1" w:author="a"/></w:trPr>'
        f"{cell('Pears')}{cell('9')}</w:tr>"
        '<w:tr><w:trPr><w:ins w:id="2" w:author="a"/></w:trPr>'
        f"{cell('Pears')}{cell('5')}</w:tr></w:sdtContent></w:sdt>"
        "</w:tbl>"
    )

    def build(document):
        _append_xml(document, table)

    assert (
        extract_text(_built_docx_bytes(build), "docx")
        == "Item\tQty\nApples\t3\nPears\t5"
    )


@pytest.mark.offline
def test_extract_text_docx_hidden_cells_keep_their_grid_columns():
    def cell(text: str, span: int = 1) -> str:
        grid_span = f'<w:tcPr><w:gridSpan w:val="{span}"/></w:tcPr>' if span > 1 else ""
        return f"<w:tc>{grid_span}<w:p>{_run(text)}</w:p></w:tc>"

    placeholder = (
        "<w:sdt><w:sdtPr><w:showingPlcHdr/></w:sdtPr>"
        f"<w:sdtContent>{cell('Enter quantity', span=2)}</w:sdtContent></w:sdt>"
    )
    deleted = (
        '<w:tc><w:tcPr><w:gridSpan w:val="2"/><w:cellDel w:id="1" w:author="a"/>'
        f"</w:tcPr><w:p>{_run('Old quote')}</w:p></w:tc>"
    )
    table = (
        f"<w:tbl {_W_DECL}><w:tblPr/><w:tblGrid>{'<w:gridCol/>' * 4}</w:tblGrid>"
        f"<w:tr>{cell('Item')}{cell('Qty')}{cell('Price')}{cell('Note')}</w:tr>"
        f"<w:tr>{cell('Apples')}{placeholder}{cell('fresh')}</w:tr>"
        f"<w:tr>{cell('Pears')}{deleted}{cell('ripe')}</w:tr></w:tbl>"
    )

    def build(document):
        _append_xml(document, table)
        placeholder_cell = document.tables[0]._tbl.find(".//" + qn("w:sdtContent"))[0]
        wrap_alternate(fallback=placeholder_cell)

    # Both hidden cells span Qty and Price. The notes keep their column.
    assert extract_text(_built_docx_bytes(build), "docx") == (
        "Item\tQty\tPrice\tNote\nApples\t\t\tfresh\nPears\t\t\tripe"
    )


@pytest.mark.offline
def test_extract_text_docx_leaves_out_the_table_of_contents_control():
    def control(gallery: str, *texts: str) -> str:
        paragraphs = "".join(f"<w:p>{_run(text)}</w:p>" for text in texts)
        return (
            f"<w:sdt {_W_DECL}><w:sdtPr><w:docPartObj>"
            f'<w:docPartGallery w:val="{gallery}"/><w:docPartUnique/>'
            f"</w:docPartObj></w:sdtPr><w:sdtContent>{paragraphs}"
            "</w:sdtContent></w:sdt>"
        )

    def build(document):
        _append_xml(document, control("Cover Pages", "Annual report"))
        _append_xml(document, control("Table of Contents", "Contents", "Intro\t1"))
        document.add_paragraph("Intro")

    assert extract_text(_built_docx_bytes(build), "docx") == "Annual report\nIntro"


@pytest.mark.offline
def test_extract_text_docx_leaves_out_controls_showing_their_placeholder():
    def control(text: str, placeholder: str) -> str:
        return (
            f"<w:sdt><w:sdtPr>{placeholder}</w:sdtPr>"
            f"<w:sdtContent>{_run(text)}</w:sdtContent></w:sdt>"
        )

    def build(document):
        shown = "<w:showingPlcHdr/>"
        not_shown = '<w:showingPlcHdr w:val="0"/>'
        _append_xml(
            document,
            f"<w:p {_W_DECL}>{_run('Name: ')}"
            f"{control('Click or tap here to enter text.', shown)}</w:p>",
        )
        _append_xml(
            document,
            f"<w:p {_W_DECL}>{_run('Date: ')}{control('2024-05-01', not_shown)}</w:p>",
        )
        _append_xml(
            document,
            f"<w:sdt {_W_DECL}><w:sdtPr>{shown}</w:sdtPr><w:sdtContent>"
            f"<w:p>{_run('Type the summary here.')}</w:p></w:sdtContent></w:sdt>",
        )

    assert extract_text(_built_docx_bytes(build), "docx") == "Name: \nDate: 2024-05-01"


def _make_encrypted_pdf_bytes(
    text: str, *, password: str, algorithm: str, owner_password: str | None = None
) -> bytes:
    """Build a one-page PDF showing ``text`` and encrypt it with pypdf."""
    from pypdf import PdfReader, PdfWriter

    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
    ]
    out = BytesIO()
    out.write(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
        % (len(objects) + 1, xref)
    )

    writer = PdfWriter(clone_from=PdfReader(BytesIO(out.getvalue())))
    writer.encrypt(
        user_password=password, owner_password=owner_password, algorithm=algorithm
    )
    encrypted = BytesIO()
    writer.write(encrypted)
    return encrypted.getvalue()


@pytest.mark.offline
@pytest.mark.parametrize(
    ("algorithm", "user_password", "owner_password", "supplied", "in_subprocess"),
    [
        pytest.param("AES-128", "secret", None, "secret", True, id="AES-128"),
        pytest.param("AES-256", "secret", None, "secret", True, id="AES-256"),
        # Permission-only PDF: the empty user password opens it, and a
        # configured password that matches neither must not displace it. The
        # password logic lives in pdf_worker.extract, so no child is needed.
        pytest.param(
            "AES-128", "", "owner", "unrelated", False, id="empty-user-password"
        ),
    ],
)
def test_extract_text_pdf_decrypts_aes_encrypted_pdf(
    algorithm, user_password, owner_password, supplied, in_subprocess, monkeypatch
):
    # pypdf decrypts AES only through an installed crypto backend
    # (``cryptography``, else ``pycryptodome``); its pure-Python fallback raises
    # DependencyError. LightRAG ships ``cryptography`` for this, so this pins
    # that dropping it breaks encrypted-PDF uploads loudly here, not in prod.
    monkeypatch.setenv("PDF_EXTRACT_IN_SUBPROCESS", str(in_subprocess).lower())
    file_bytes = _make_encrypted_pdf_bytes(
        "Encrypted hello",
        password=user_password,
        owner_password=owner_password,
        algorithm=algorithm,
    )

    assert "Encrypted hello" in extract_text(file_bytes, "pdf", pdf_password=supplied)


@pytest.mark.offline
def test_extract_text_pdf_rejects_wrong_password():
    file_bytes = _make_encrypted_pdf_bytes(
        "Encrypted hello", password="secret", algorithm="AES-256"
    )

    with pytest.raises(Exception, match="Incorrect PDF password"):
        extract_text(file_bytes, "pdf", pdf_password="wrong")

    with pytest.raises(Exception, match="no password provided"):
        extract_text(file_bytes, "pdf")


_TEXTEDIT_RTF = rb"""{\rtf1\ansi\ansicpg1252\cocoartf2761
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\pardirnatural\partightenfactor0

\f0\fs24 \cf0 Name: \uc0\u24352 \u20255 \
Stadt: M\'fcnchen\
\pard\intbl\itap1\pardeftab720\partightenfactor0
\cf0 Alice\cell
\pard\intbl\itap1\pardeftab720\partightenfactor0
\cf0 Bob\cell \lastrow\row
}"""

_WORD_RTF = (
    rb"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0\fnil\fcharset0 Calibri;}}"
    rb"\viewkind4\uc1\pard\f0\fs22 Caf\'e9 \u8364?uro, \u-10179?\u-8704?!\par}"
)

_RTF_CASES = {
    # TextEdit: \uc0 Unicode, \'fc under ansicpg1252, a table, a font table first.
    "textedit": (_TEXTEDIT_RTF, "Name: 张伟\nStadt: München\nAlice\tBob"),
    # Word: \uc1 fallback "?" skipped, a surrogate pair split over two \u.
    "word_unicode": (_WORD_RTF, "Café €uro, \U0001f600!"),
    # \uc is inherited by a nested group and restored when one closes.
    "uc_scope": (
        rb"{\rtf1\uc2{\u8364ab}{\uc1\u8364?}\u8364abX}",
        "€€€X",
    ),
    "uc_counts_hex_bytes": (
        rb"{\rtf1\u8364\'80X}",
        "€X",
    ),
    # A control word in the fallback is skipped, not run: \uc0 must not apply.
    "uc_fallback_skips_controls": (rb"{\rtf1\uc1\u945\uc0\u946?Z}", "αβZ"),
    "gbk_in_fcharset134_font": (
        rb"{\rtf1\ansi\ansicpg1252\deff0{\fonttbl{\f0\froman\fcharset0 Times;}"
        rb"{\f1\fnil\fcharset134 SimSun;}}\f1\'d5\'c5\'ce\'b0\f0  ok\par}",
        "张伟 ok",
    ),
    # Cocoa writes fcharset0 bytes as CP1252 even when it declares
    # \ansicpg936; its own reader returns the accented letters, so the parser
    # must too instead of pairing them with the next byte as GBK.
    "cocoa_ansicpg936_latin1": (
        rb"{\rtf1\ansi\ansicpg936\cocoartf2761"
        rb"{\fonttbl\f0\fswiss\fcharset0 Helvetica;}"
        rb"\f0 caf\'e9 na\'efve fa\'e7ade \'80\'a5\'a9\'ae}",
        "café naïve façade €¥©®",
    ),
    # Without the Cocoa marker the document code page still governs, so the
    # same fcharset0 font keeps decoding a valid GBK pair as one character.
    "non_cocoa_fcharset0_uses_ansicpg": (
        rb"{\rtf1\ansi\ansicpg936{\fonttbl{\f0\fcharset0 Helvetica;}}"
        rb"\f0 \'d5\'c5}",
        "张",
    ),
    # An explicit \cpg on the font outranks even the Cocoa fcharset0 default.
    "cocoa_cpg_overrides_fcharset0": (
        rb"{\rtf1\ansi\ansicpg1252\cocoartf2761"
        rb"{\fonttbl{\f0\cpg936\fcharset0 Helvetica;}}\f0 \'d5\'c5}",
        "张",
    ),
    # \cpg outranks the font's \fcharset (134 = GBK would garble these bytes).
    "cpg_font_codepage": (
        rb"{\rtf1\ansi\deff0{\fonttbl{\f0\cpg1251\fcharset134 Arial;}}\'cf\'f0}",
        "Пр",
    ),
    "johab_fcharset130": (
        rb"{\rtf1\ansi\deff0{\fonttbl{\f0\fcharset130 Batang;}}\'d0\'65}",
        "한",
    ),
    # A \dbch run takes its \af font's code page; \loch returns to \f0.
    "dbch_associated_font": (
        rb"{\rtf1\ansi{\fonttbl{\f0\fcharset0 Arial;}{\f1\fcharset134 SimSun;}}"
        rb"\f0\dbch\af1\'d5\'c5\loch\'e9}",
        "张é",
    ),
    # Raw Shift-JIS: the trail byte of ソ and 表 is "\\"; that of 亜 (0x88 0x9f)
    # is also a lead byte value, so "\\par" after it is still a control word.
    # In a skipped header too: the trail byte of 本 is "{".
    "native_dbcs_trail_byte": (
        b"{\\rtf1\\ansicpg932{\\header "
        + "本}".encode("cp932")
        + "ソ表亜".encode("cp932")
        + b"\\par x}",
        "ソ表亜\nx",
    ),
    # A font name is read in its own \fcharset, and a skipped header in the
    # font it selects, not the document code page.
    "native_dbcs_font_name": (
        b"{\\rtf1{\\fonttbl{\\f0 Arial;}{\\f1\\fcharset128 "
        + "本;}}{\\header\\f1 本}".encode("cp932")
        + b"Body}",
        "Body",
    ),
    # A raw double-byte \u fallback (\uc2: ソ is 0x83 0x5c) is dropped whole.
    "native_dbcs_unicode_fallback": (
        b"{\\rtf1\\ansicpg932\\uc2\\u12477 " + "ソ".encode("cp932") + b"Body}",
        "ソBody",
    ),
    # An escaped lead byte with a raw trail byte: 亜 is 0x88 0x9f, and the
    # 0x9f must not read as a lead byte that takes the closing brace.
    "native_dbcs_escaped_lead": (
        b"{\\rtf1\\ansicpg932{\\header \\'88\x9f}\\'88\x9f}",
        "亜",
    ),
    # The scan follows the code page of each run: 0xaa is the lead byte of 猏
    # (0xaa 0x5c) in GBK but a whole character in Shift-JIS, the font table's
    # code page before it and the \f1 run's after it.
    "native_dbcs_font_switch": (
        b"{\\rtf1\\ansicpg936{\\fonttbl{\\f1\\fcharset128 S;}}"
        + "猏".encode("gbk")
        + b"\\f1 "
        + "ソ".encode("cp932")
        + b"x}",
        "猏ソx",
    ),
    "ansicpg1251": (
        rb"{\rtf1\ansi\ansicpg1251\'cf\'f0\'e8\'e2\'e5\'f2}",
        "Привет",
    ),
    "destinations_skipped": (
        # A destination word counts wherever it stands in its group: after a
        # space and a line break (fonttbl), after another control word (info).
        b"{\\rtf1\\ansi{ \r\n\\fonttbl{\\f0 Arial;}}{\\colortbl;\\red0\\green0\\blue0;}"
        rb"{\stylesheet{\s0 Normal;}}{\*\generator Msftedit 5.41}"
        rb"{\b\info{\title Secret}}{\header Page header}{\pict\wmetafile8 0102}"
        rb"{\*\unknown{\b nested}}Body{\footer Page footer}{\xe {Index}}{\tc Toc}}",
        "Body",
    ),
    "footnote_kept_apart": (rb"{\rtf1 a{\footnote {\i no}te}b}", "a note b"),
    # shptxt is read on lines of its own; shprslt (the same shape for other
    # readers) is not.
    "text_box_kept_once": (
        b"{\\rtf1 Body{\\shp{\\*\r\n\\shpinst{\\sp{\\sn fFilled}{\\sv 0}}{\\shptxt Box}}"
        b"{\\shprslt{\\pard Box\\par}}}After}",
        "Body\nBox\nAfter",
    ),
    "field_result_kept": (
        rb"{\rtf1{\field{\*\fldinst HYPERLINK \"http://x\"}{\fldrslt link}}}",
        "link",
    ),
    "whitespace_controls": (
        rb"{\rtf1 a\par b\line c\tab d\page e\cell f\row g\softline h\nestcell i"
        rb"\column j\softcol k\qmspace l\lbr1 m\lbr0\line n\zwnj o\zwj p}",
        "a\nb\nc\td\ne\tf\ng\nh\ti\nj\nk l\nm\nn\u200co\u200dp",
    ),
    "tracked_replacement": (
        rb"{\rtf1 Total: {\deleted 1{\b 2}\'30\u8364?\~\tab}{\revised 90} due}",
        "Total: 90 due",
    ),
    "deletion_toggle": (
        rb"{\rtf1 A\deleted old{\deleted0 B}more\deleted0 C\deleted1 x\plain D}",
        "ABCD",
    ),
    "hidden_price": (
        rb"{\rtf1 Price: \v 120{\b \'30\u8364?\~\tab}{\v0 90}old\v0  USD}",
        "Price: 90 USD",
    ),
    "hidden_and_deleted_toggle_independently": (
        rb"{\rtf1 A{\deleted\v\v0 old}{\v1\deleted\deleted0 draft\plain B}"
        rb"\u67\v D}",
        "ABCD",
    ),
    "hidden_text_keeps_table_marks": (
        rb"{\rtf1\trowd a{\v x\cell}b{\v y\nestcell}c\cell{\v z\row}d\cell\row}",
        "a\tb\tc\nd",
    ),
    "destination_word_as_unicode_fallback": (
        rb"{\rtf1 A\deleted\u66\shptxt\deleted0 B\deleted\u67\footnote\deleted0 C"
        rb"\u68\footnote E}",
        "ABCDE",
    ),
    "nested_groups": (rb"{\rtf1 a {\b b {\i c}} d}", "a b c d"),
    "escaped_specials": (rb"{\rtf1 \{x\} \\ end}", r"{x} \ end"),
    "unknown_controls_ignored": (rb"{\rtf1 \foo123 \bar-5 \zz text}", "text"),
    # IDs whose Python codec is not "cp<N>": Mac Roman (\'9f = ü), KOI8-R font.
    "codepage_id_names": (
        rb"{\rtf1\ansi\ansicpg10000{\fonttbl{\f1\cpg20866 X;}}M\'9fnchen "
        rb"{\f1\'d0\'d2\'c9}}",
        "München при",
    ),
    # GB18030 (54936) is double-byte too: the trail byte of 乗 is "\\".
    "codepage_gb18030_raw": (
        b"{\\rtf1\\ansicpg54936 " + "乗".encode("gb18030") + b"x}",
        "乗x",
    ),
    "unknown_ansicpg_falls_back": (rb"{\rtf1\ansicpg99999 M\'fcnchen}", "München"),
    "table_rows": (
        rb"{\rtf1 \intbl a\cell b\cell \row \intbl c\cell d\cell \row}",
        "a\tb\nc\td",
    ),
    "deff_font_charset": (
        rb"{\rtf1\deff1{\fonttbl{\f0 Times;}{\f1\fcharset134 SimSun;}}\'d5\'c5}",
        "张",
    ),
    # Either brace ends the fallback: X and Y are text, not fallback bytes.
    "brace_ends_unicode_fallback": (rb"{\rtf1 \u8364{X}{\u8364}Y}", "€X€Y"),
    "unbalanced_open": (rb"{\rtf1 {a {b", "a b"),
    # The document ends where its root group closes; the rest is not text.
    "text_after_root_group": (rb"{\rtf1 a} b", "a"),
    "utf8_bom": (b"\xef\xbb\xbf{\\rtf1 a}", "a"),
    "bin_data_is_skipped": (rb"{\rtf1 a{\*\foo\bin3 }}}hidden}b}", "ab"),
    # A negative count moved the scan backwards (by more than the token: forever).
    "bin_negative_count_ignored": (rb"{\rtf1 a\bin-5 b}", "ab"),
    # int() refuses over 4300 digits: a parameter stops at 10, the rest is text.
    "overlong_parameter_is_text": (
        b"{\\rtf1 a\\fs" + b"1" * 5000 + b" b}",
        "a" + "1" * 4990 + " b",
    ),
    "deep_nesting_is_iterative": (b"{\\rtf1" + b"{" * 200_000 + b"x", "x"),
}


def _notebook_bytes(cells: list, *, metadata: dict | None = None) -> bytes:
    """Serialize a minimal nbformat-4 notebook document around ``cells``."""
    notebook = {
        "cells": cells,
        "metadata": metadata if metadata is not None else {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook).encode("utf-8")


@pytest.mark.offline
def test_extract_text_ipynb_keeps_cell_sources_only():
    # Markdown and raw cells are verbatim, code cells are fenced, and the
    # cells are separated by blank lines. Exact equality also pins what must
    # stay out: execution counts, every output kind (stream, result text,
    # base64 image, error traceback) and cells with no text source.
    file_bytes = _notebook_bytes(
        [
            {"cell_type": "markdown", "metadata": {}, "source": "# Study notes"},
            {"cell_type": "code", "metadata": {}, "source": "", "outputs": []},
            {"cell_type": "markdown", "metadata": {}},
            "not-a-dict",
            {
                "cell_type": "code",
                "execution_count": 7,
                "metadata": {},
                # nbformat's list-of-lines source form.
                "source": ["fit = train(model)\n", "print(fit)"],
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": ["STREAM-ONLY-TOKEN\n"],
                    },
                    {
                        "output_type": "execute_result",
                        "execution_count": 7,
                        "metadata": {},
                        "data": {
                            "text/plain": ["RESULT-ONLY-TOKEN"],
                            "image/png": "aW1hZ2Utb25seS10b2tlbg==",
                        },
                    },
                    {
                        "output_type": "error",
                        "ename": "KeyError",
                        "evalue": "'TRACE-ONLY-TOKEN'",
                        "traceback": ["Traceback", "TRACE-ONLY-TOKEN"],
                    },
                ],
            },
            {"cell_type": "code", "metadata": {}, "source": [""]},
            {"cell_type": "raw", "metadata": {}, "source": "draft remark"},
            {
                "cell_type": "code",
                "metadata": {},
                # A fence inside the code must not close the cell's fence.
                "source": 'prompt = """\n```json\n{}\n```\n"""',
            },
        ]
    )

    assert extract_text(file_bytes, "ipynb") == (
        "# Study notes\n\n"
        "```python\nfit = train(model)\nprint(fit)\n```\n\n"
        "draft remark\n\n"
        '````python\nprompt = """\n```json\n{}\n```\n"""\n````'
    )


@pytest.mark.offline
@pytest.mark.parametrize(
    ("file_bytes", "expected"), _RTF_CASES.values(), ids=_RTF_CASES.keys()
)
def test_extract_text_rtf_decodes_text_instead_of_indexing_the_source(
    file_bytes, expected
):
    # No test of an rtf file existed: it was decoded as text, source and all.
    assert extract_text(file_bytes, "rtf") == expected


@pytest.mark.offline
@pytest.mark.parametrize(
    ("file_bytes", "message"),
    [
        (b"plain text, not rtf", "not an RTF document"),
        (b"{\\rtf1\\ansi{\\fonttbl{\\f0 Arial;}}}", "no content"),
        (b"{\\rtf1 \\par  \\tab }", "no content"),
        (
            rb"{\rtf1\deleted obsolete{\footnote\plain note}"
            rb"{\*\shpinst{\shptxt\plain box}}}",
            "no content",
        ),
        (
            rb"{\rtf1\v draft{\footnote\plain note}{\*\shpinst{\shptxt\plain box}}}",
            "no content",
        ),
    ],
)
def test_extract_text_rtf_rejects_input_without_text(file_bytes, message):
    with pytest.raises(LegacyExtractionError, match=message):
        extract_text(file_bytes, "rtf")


@pytest.mark.offline
@pytest.mark.parametrize(
    "metadata,expected_fence",
    [
        pytest.param(
            {"kernelspec": {"name": "julia-1.10", "language": "julia"}},
            "```julia",
            id="kernelspec-language",
        ),
        pytest.param(
            {"kernelspec": {"name": "ir"}, "language_info": {"name": "R"}},
            "```R",
            id="language-info-name",
        ),
        pytest.param(
            {"kernelspec": {"name": "x", "language": "   "}},
            "```python",
            id="blank-language-defaults-to-python",
        ),
    ],
)
def test_extract_text_ipynb_fence_language(metadata, expected_fence):
    file_bytes = _notebook_bytes(
        [{"cell_type": "code", "metadata": {}, "source": "pass", "outputs": []}],
        metadata=metadata,
    )

    assert extract_text(file_bytes, "ipynb") == f"{expected_fence}\npass\n```"


@pytest.mark.offline
def test_extract_text_ipynb_without_any_source_extracts_nothing():
    # The extractor returns ""; LegacyParser's "no usable text" guard then
    # fails the document (pinned by its whitespace-only extraction test).
    # A whitespace-only code cell must not be fenced into "text" either.
    file_bytes = _notebook_bytes(
        [
            {"cell_type": "code", "metadata": {}, "source": "", "outputs": []},
            {"cell_type": "code", "metadata": {}, "source": [" \n", "\t"]},
        ]
    )

    assert extract_text(file_bytes, "ipynb") == ""


@pytest.mark.offline
@pytest.mark.parametrize(
    "file_bytes,match",
    [
        pytest.param(b"{not json", "invalid Jupyter notebook JSON", id="invalid-json"),
        pytest.param(b"[1, 2, 3]", "JSON object", id="non-object-root"),
        pytest.param(b'{"cells": {"a": 1}}', "no 'cells' list", id="cells-not-a-list"),
    ],
)
def test_extract_text_ipynb_rejects_malformed(file_bytes, match):
    with pytest.raises(LegacyExtractionError, match=match):
        extract_text(file_bytes, "ipynb")


# Each case is (suffix, page source, expected text); the suffix is "htm" in one
# case so that both registered suffixes reach the extractor.
_HTML_CASES = {
    "markup_scripts_and_styles_are_left_out": (
        "html",
        "<html><head><title>Leave policy</title><style>.a{color:red}</style>"
        "<script>var tracker = '<p>x1</p>';</script></head><body>\n"
        "  <noscript><!-- <img src='a.png'>Enable JS</noscript>\n"
        "  <p>Staff get <b>24</b> days &amp;\n  2 floating holidays.</p>\n"
        "  <!-- draft -->"
        "<template><p>row</p></template></body></html>",
        "Leave policy\nStaff get 24 days & 2 floating holidays.",
    ),
    # A no-break space renders as a space; the ideographic space that indents
    # a CJK paragraph is text, not collapsible whitespace.
    "inline_tags_do_not_split_words": (
        "htm",
        "<p>a<i>b</i>c, <a href='x'>link</a>.<br>1 &lt; 2&nbsp;&nbsp;3</p>"
        "<p>\u3000\u3000\u6bb5\u3000\u843d</p>",
        "abc, link.\n1 < 2 3\n\u3000\u3000\u6bb5\u3000\u843d",
    ),
    "table_rows_keep_their_columns": (
        "html",
        "<table><tr><th>Name<th>Team<th>Note"
        "<tr><td>\n <p>Asha</p>\n </td>\n <td></td>\n <td><p>Lead</p></td></tr>"
        "<tr><td></td><td>Ops</td></tr></table><p>End",
        "Name\tTeam\tNote\nAsha\t\tLead\n\tOps\nEnd",
    ),
    # A merged cell keeps the columns it covers, up to the end of its row
    # group; rowspan="0" runs exactly that far. The group after </thead> has
    # no start tag, so the header's rowspan ends at the end tag.
    "merged_cells_hold_their_columns": (
        "html",
        "<table><thead><tr><th rowspan=2>Product<th>Status<th>Price</thead>"
        "<tr><td>Basic<td rowspan=9>In stock<td>10"
        "<tr><td>Plus<td>15<tr><td colspan=2>Total<td>25"
        "<tbody><tr><td>Pro<td rowspan=0>Sold out<td>20<tr><td>Max<td>30</tbody>"
        "<tfoot><tr><td>All<td>-<td>85</tfoot></table>",
        "Product\tStatus\tPrice\nBasic\tIn stock\t10\nPlus\t\t15\n"
        "Total\t\t25\nPro\tSold out\t20\nMax\t\t30\nAll\t-\t85",
    ),
    "nested_table_starts_its_own_rows": (
        "html",
        "<table><tr><td>L0<td>Left<table><tr><td>1</td><td>2</td></tr></table>more</td>"
        "<td>Right</td></tr></table>",
        "L0\tLeft\n1\t2\nmore\tRight",
    ),
    "nested_table_without_text_keeps_the_outer_columns": (
        "html",
        "<table><tr><td></td><td><table></table></td><td>15</td></tr>"
        "<tr><td>a<table><tr><td></table></td><td>16</td></tr></table>",
        "\t\t15\na\t16",
    ),
    # Raw text on every Python patch release, not only the newer ones.
    "embedded_fallbacks_are_left_out": (
        "html",
        "<iframe><!-- a</iframe><noembed><!-- b</noembed>"
        "<noframes><!-- c</noframes><xmp><!-- d</xmp><p>Body</p>",
        "<!-- d\nBody",
    ),
    # The newline right after <pre> is dropped, CR LF becomes LF, and the
    # page's first line keeps its indentation.
    "pre_keeps_its_whitespace": (
        "html",
        "<pre>\r\n  def f():\r\n    <b>return</b> 1</pre><p>Done</p>",
        "  def f():\n    return 1\nDone",
    ),
    # <title> and <textarea> content is text: references are decoded and a
    # tag or comment opener inside it stays literal.
    "title_and_textarea_are_text": (
        "html",
        "<title>A &amp; B &lt;x&gt; &amp;lt;</title>"
        "<textarea>t &amp; <p>u</p> <!-- v</textarea><p>after</p>",
        "A & B <x> &lt;\nt & <p>u</p> <!-- v\nafter",
    ),
    # html.unescape drops an invalid reference, which leaves no title text.
    "title_of_an_invalid_reference_is_empty": (
        "html",
        "<title>&#x0b;</title><p>Body</p>",
        "Body",
    ),
    "page_without_text": ("html", "<body><script>app()</script></body>", ""),
}


@pytest.mark.offline
@pytest.mark.parametrize(
    ("suffix", "source", "expected"), _HTML_CASES.values(), ids=_HTML_CASES.keys()
)
def test_extract_text_html_reads_the_page_text_only(suffix, source, expected):
    assert extract_text(source.encode("utf-8"), suffix) == expected


@pytest.mark.offline
def test_extract_text_json_decodes_non_ascii_escapes_only():
    """``json.dump`` escapes non-ASCII text by default; index the characters.

    Escapes that are JSON syntax (a quote, a C0 or C1 control character), an
    escaped backslash before ``u`` and a lone surrogate stay as written, in
    the case they were written in, and so does the file's layout.
    """
    data = {"title": "公司 Café 😀", "path": "C:\\u4f60", "n": [1.50, None]}
    file_bytes = json.dumps(data, indent=2).encode("utf-8")

    text = extract_text(file_bytes, "json")

    assert text == json.dumps(data, indent=2, ensure_ascii=False)
    kept = r'{"a": "\u0022\u000A\u009f\uD83D\\\u0041\ud83dx\u004a"}'
    assert extract_text(kept.encode("utf-8"), "json") == kept
    # U+00A0 is the first character decoded, and an upper-case pair is one.
    mixed = r'["\u009F\u00A0\uD83D\uDE00\uDE01"]'
    assert extract_text(mixed.encode("utf-8"), "json") == '["\\u009F\xa0😀\\uDE01"]'
