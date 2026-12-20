"""Legacy text extractors (moved from the API layer).

``extract_text`` dispatches on file suffix: office/pdf/notebook/HTML formats
use the dedicated ``_extract_*`` helpers; everything else is decoded as text
(UTF-8, or UTF-16 / UTF-32 with a byte order mark; see
:mod:`lightrag.parser.text_decoding`) with the same validation (empty /
binary-looking / undecodable) the API upload path used to enforce — now
raised as :class:`LegacyExtractionError` so a bad file fails the parse stage
instead of silently yielding an empty document.
"""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from io import BytesIO
from itertools import zip_longest

from lightrag.parser.text_decoding import TextDecodeError, decode_text_bytes


class LegacyExtractionError(ValueError):
    """Raised when legacy extraction cannot produce usable text."""


def _extract_pdf_pypdf(
    file_bytes: bytes, password: str | None = None, file_path: str = "pdf"
) -> str:
    """Extract PDF content using pypdf (synchronous).

    pypdf runs in a resource-limited child process, never here: see
    :mod:`lightrag.parser.legacy.pdf_budget`. Raises its
    ``PdfExtractionBudgetError`` when the document exceeds a ``PDF_MAX_*``
    limit, and ``LegacyExtractionError`` for any other failure.
    """
    from lightrag.parser.legacy.pdf_budget import extract_pdf_text

    return extract_pdf_text(file_bytes, password, file_path)


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DOCX_BLOCK_TAGS = frozenset({_W + "p", _W + "tbl"})
# A content control keeps its paragraphs, tables, rows or cells in
# w:sdtContent, and custom XML markup wraps them directly. Cover pages, the
# fields of a form template, whole template sections and repeating table rows
# are such controls.
_DOCX_BLOCK_WRAPPERS = frozenset({_W + "sdt", _W + "sdtContent", _W + "customXml"})
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
# Content below these is not text of its paragraph: deleted and moved-away
# revisions, the pronunciation guide of ruby text, and text boxes.
_DOCX_SKIPPED_INLINE = frozenset(
    {_W + "del", _W + "moveFrom", _W + "rt", _W + "txbxContent"}
)
# The children of a w:r that python-docx's run text is made of.
_DOCX_RUN_TEXT_TAGS = frozenset(
    _W + tag for tag in ("t", "tab", "br", "cr", "noBreakHyphen", "ptab")
)


def _is_skipped_docx_control(sdt) -> bool:
    """True for a ``w:sdt`` whose content is not document text.

    That is the control Word puts its built-in table of contents in, whose
    lines repeat the headings with page numbers, and a control still showing
    its placeholder ("Click or tap here to enter text."). Neither was ever
    read by this extractor.
    """
    sdt_pr = sdt.find(_W + "sdtPr")
    if sdt_pr is None:
        return False
    gallery = sdt_pr.find(f"{_W}docPartObj/{_W}docPartGallery")
    if gallery is not None and gallery.get(_W + "val") == "Table of Contents":
        return True
    placeholder = sdt_pr.find(_W + "showingPlcHdr")
    return placeholder is not None and placeholder.get(_W + "val") not in (
        "0",
        "false",
        "off",
    )


def _iter_docx_children(container, tags=_DOCX_BLOCK_TAGS):
    """Yield the children of ``container`` whose tag is in ``tags``, in order.

    Read through custom XML, visible content controls and the selected
    branch of each ``mc:AlternateContent``.
    """
    from lightrag.parser.docx.ooxml import iter_selected_children

    for child in iter_selected_children(container):
        if child.tag in tags:
            yield child
        elif child.tag in _DOCX_BLOCK_WRAPPERS and not (
            child.tag == _W + "sdt" and _is_skipped_docx_control(child)
        ):
            yield from _iter_docx_children(child, tags)


def _iter_docx_row_cells(container, hidden: bool = False):
    """Yield ``(w:tc, hidden)`` for each cell of a ``w:tr``, in order.

    Looks through the same wrappers as :func:`_iter_docx_children`. A deleted
    cell or one inside a control that :func:`_is_skipped_docx_control` names
    keeps its grid columns with ``hidden`` set so only its text is left out.
    """
    from lightrag.parser.docx.ooxml import is_deleted_table_cell, iter_selected_children

    for child in iter_selected_children(container):
        if child.tag == _W + "tc":
            yield child, hidden or is_deleted_table_cell(child)
        elif child.tag in _DOCX_BLOCK_WRAPPERS:
            yield from _iter_docx_row_cells(
                child,
                hidden or (child.tag == _W + "sdt" and _is_skipped_docx_control(child)),
            )


def _docx_paragraph_text(paragraph) -> str:
    """Text of a ``w:p`` element, including runs nested below the paragraph.

    ``Paragraph.text`` reads only direct runs and hyperlinks, so the text of an
    inline content control, a tracked insertion, a simple field's result or a
    smart tag is missing from it. Deleted text, and the controls
    :func:`_is_skipped_docx_control` names, stay out.

    Text comes out in document order, also when a run holds ruby text between
    its own pieces. Of an ``mc:AlternateContent``, only the branch a reader
    shows is read: the first ``mc:Choice``, or the ``mc:Fallback`` without one.
    A field nested inside another field's code has its cached result hidden:
    Word shows the outer result alone.
    """
    from lightrag.parser.docx.fields import nested_field_results

    parts: list[str] = []
    _collect_docx_inline_text(paragraph, parts, nested_field_results(paragraph))
    return "".join(parts)


def _collect_docx_inline_text(
    element, parts: list[str], hidden: frozenset = frozenset()
) -> None:
    for child in element:
        if child in hidden:
            continue
        tag = child.tag
        if tag in _DOCX_RUN_TEXT_TAGS:
            # A w:tab outside a run is a tab stop of the paragraph properties.
            if element.tag == _W + "r":
                parts.append(str(child))
        elif tag == _W + "sym":
            # What Word's Insert Symbol writes for "≤" or "±": a character in
            # a w:sym, not in a w:t. The native walkers read it the same way.
            if element.tag == _W + "r":
                from lightrag.parser.docx.ooxml import sym_text

                parts.append(sym_text(child))
        elif tag == _MC + "AlternateContent":
            from lightrag.parser.docx.ooxml import select_alternate_content_branch

            branch = select_alternate_content_branch(child)
            if branch is not None:
                _collect_docx_inline_text(branch, parts, hidden)
        elif tag in _DOCX_SKIPPED_INLINE or (
            tag == _W + "sdt" and _is_skipped_docx_control(child)
        ):
            continue
        else:
            _collect_docx_inline_text(child, parts, hidden)


def _docx_cell_text(tc, budget) -> str:
    """Text of a ``w:tc`` element, in document order: one line per paragraph,
    like ``_Cell.text``, and one line per non-empty row of a table nested in
    the cell, its cells joined by tabs."""
    lines: list[str] = []
    for block in _iter_docx_children(tc):
        if block.tag == _W + "p":
            lines.append(_docx_paragraph_text(block))
        else:
            lines.extend(
                "\t".join(row)
                for row in _docx_table_grid_rows(block, budget)
                if any(cell for cell in row)
            )
    return "\n".join(lines)


def _escape_table_cell(text: str) -> str:
    """Escape a DOCX or PPTX table cell so that its row stays one line.

    Doubles backslashes, writes a tab as ``&emsp;&emsp;`` and every line break
    as ``<br>``, including the ``\\v`` python-pptx reads a soft break as.
    """
    return (
        text.replace("\\", "\\\\")
        .replace("\t", "&emsp;&emsp;")
        .replace("\r\n", "<br>")
        .replace("\r", "<br>")
        .replace("\n", "<br>")
        .replace("\v", "<br>")
    )


def _extract_docx(file_bytes: bytes) -> str:
    """Extract DOCX content including tables in document order (synchronous)."""
    from docx import Document  # type: ignore

    from lightrag.parser.docx.zip_budget import DocxTableExpansionBudget

    docx_file = BytesIO(file_bytes)
    doc = Document(docx_file)
    budget = DocxTableExpansionBudget()

    content_parts = []
    in_table = False
    for element in _iter_docx_children(doc.element.body):
        if element.tag.endswith("p"):
            if in_table:
                content_parts.append("")
                in_table = False
            content_parts.append(_docx_paragraph_text(element))
        elif element.tag.endswith("tbl"):
            if content_parts and not in_table:
                content_parts.append("")
            in_table = True
            for row in _docx_table_grid_rows(element, budget):
                row_text = [_escape_table_cell(cell) for cell in row]
                if any(cell for cell in row_text):
                    content_parts.append("\t".join(row_text))
    return "\n".join(content_parts)


def _docx_empty_slots(count: int, budget) -> list[str]:
    """Return ``count`` empty slots, charged to ``budget`` before they exist."""
    budget.spend(count)
    return [""] * count


def _docx_grid_skip(tr, tag: str) -> int:
    """Return the ``w:gridBefore`` / ``w:gridAfter`` count of a ``w:tr``."""
    from docx.oxml.ns import qn  # type: ignore

    tr_pr = tr.find(qn("w:trPr"))
    node = tr_pr.find(qn(tag)) if tr_pr is not None else None
    if node is None:
        return 0
    try:
        return max(int(node.get(qn("w:val"), "0")), 0)
    except ValueError:
        return 0


def _docx_table_grid_rows(tbl, budget) -> Iterator[list[str]]:
    """Yield each row of a ``w:tbl`` element as one text slot per grid column.

    - A row that starts or ends late (``w:gridBefore`` / ``w:gridAfter``)
      gets an empty slot for each skipped grid column, so its cells stay
      under the columns they are drawn in.
    - A horizontally merged cell (``w:gridSpan``) puts its text in its first
      column and leaves the other spanned columns empty.
    - A vertically merged cell repeats the text of the row above at the same
      grid column; with no cell there, the slot is empty.
    - Rows and cells inside a content control, custom XML markup (a
      repeating section) or the selected branch of an ``mc:AlternateContent``
      count like direct ones. A cell inside a table of
      contents or placeholder control keeps its grid columns but no text.

    The two merge rules are the native table extractor's.

    ``budget`` is the document's ``DocxTableExpansionBudget``: every repeated
    text and empty slot is charged to it first, so a document whose tables
    expand past it is refused instead of exhausting memory.

    Walks the ``w:tr`` / ``w:tc`` XML instead of ``python-docx``'s
    ``row.cells``: that omits the ``w:gridBefore`` / ``w:gridAfter`` columns,
    and it raises ``ValueError`` on a vertical-merge continuation with no
    cell at the same grid column above, which would fail the whole document.
    """
    from docx.oxml.ns import qn  # type: ignore

    from lightrag.parser.docx.ooxml import is_deleted_table_row

    above: dict[int, str] = {}
    for tr in _iter_docx_children(tbl, frozenset({qn("w:tr")})):
        if is_deleted_table_row(tr):
            continue
        row = _docx_empty_slots(_docx_grid_skip(tr, "w:gridBefore"), budget)
        current: dict[int, str] = {}
        for tc, hidden in _iter_docx_row_cells(tr):
            column = len(row)
            if hidden:
                text = ""
            elif tc.vMerge == "continue":
                text = above.get(column, "")
                budget.spend(len(text))
            else:
                text = _docx_cell_text(tc, budget)
            span = max(tc.grid_span, 1)
            row.append(text)
            row.extend(_docx_empty_slots(span - 1, budget))
            current[column] = text
        row.extend(_docx_empty_slots(_docx_grid_skip(tr, "w:gridAfter"), budget))
        above = current
        yield row


# The shapes of a slide or group whose text the PPTX extractor reads: shapes
# with a text body, groups, and the frames of tables and charts. python-pptx
# also builds pictures and connectors, which hold no text, and fails on ink
# (p:contentPart) at the top of a slide.
_PPTX_TEXT_SHAPE_TAGS = frozenset(
    "{http://schemas.openxmlformats.org/presentationml/2006/main}" + tag
    for tag in ("sp", "grpSp", "graphicFrame")
)


def _unwrap_pptx_alternate_content(shape_tree) -> None:
    """Put the shapes of each ``mc:AlternateContent`` in ``shape_tree`` (a
    ``p:spTree`` or ``p:grpSp``) in the wrapper's place.

    python-pptx skips the wrapper, and PowerPoint saves a shape whose text
    holds an equation in one: the shape in ``mc:Choice``, a picture of it in
    ``mc:Fallback``. As in a DOCX paragraph, only the branch a reader shows is
    read: the first ``mc:Choice``, or the ``mc:Fallback`` without one. Of its
    shapes, only those in ``_PPTX_TEXT_SHAPE_TAGS`` are kept. Edits the tree
    in place, so call it on a deck loaded for this extraction only.
    """
    from lightrag.parser.docx.ooxml import (
        MC_ALTERNATE_CONTENT,
        iter_selected_children,
        select_alternate_content_branch,
    )

    for alternate in shape_tree.findall(MC_ALTERNATE_CONTENT):
        branch = select_alternate_content_branch(alternate)
        if branch is not None:
            for shape in list(iter_selected_children(branch)):
                if shape.tag in _PPTX_TEXT_SHAPE_TAGS:
                    alternate.addprevious(shape)
        shape_tree.remove(alternate)


def _extract_pptx(file_bytes: bytes) -> str:
    """Extract slide text, including tables and stored chart titles, in shape order.

    A table yields one line per row that has text, its cells joined by tabs
    and escaped by :func:`_escape_table_cell`. A merged cell keeps its text in
    its first cell and every cell it spans is an empty slot, so the cells after
    it stay under their columns; text a spanned cell still carries (PowerPoint
    hides it) is left out. Unlike the DOCX extractor, a vertically merged cell
    is not repeated on the rows it spans: the output would then grow with the
    row count rather than with the XML, and no budget bounds it here.

    Read a chart title from its rich text or cached cell value. Do not open
    the source workbook or infer a title from the series data. Repeated
    references to one chart count toward a document-wide title expansion limit.
    A chart frame that does not resolve to a chart part (no relationship, an
    external or non-chart target) contributes no text, as before charts were
    read: PowerPoint repairs such a frame rather than refusing the deck.

    A shape inside ``mc:AlternateContent``, where PowerPoint saves one whose
    text holds an equation, is read from the branch a reader shows (see
    :func:`_unwrap_pptx_alternate_content`). The equation itself is not read,
    as the DOCX extractor does not read one either.
    """
    from pptx import Presentation  # type: ignore
    from pptx.exc import InvalidXmlError
    from pptx.parts.chart import ChartPart
    from pptx.shapes.group import GroupShape
    from pptx.shapes.shapetree import GroupShapes, SlideShapes

    from lightrag.constants import PPTX_MAX_REPEATED_CHART_TITLE_CHARS

    pptx_file = BytesIO(file_bytes)
    prs = Presentation(pptx_file)
    title_lines: dict[ChartPart, str] = {}
    remaining = PPTX_MAX_REPEATED_CHART_TITLE_CHARS

    def chart_title_line(part: ChartPart) -> str:
        nonlocal remaining
        if part in title_lines:
            line = title_lines[part]
            remaining -= len(line)
            if remaining < 0:
                raise LegacyExtractionError(
                    "PPTX repeated chart titles exceed the text limit"
                )
            return line

        text = ""
        if part.chart.has_title:
            title = part.chart.chart_title
            if title.has_text_frame:
                text = title.text_frame.text
            else:
                text = title.element.xpath("string(c:tx/c:strRef/c:strCache/c:pt/c:v)")
        line = text.replace("\v", "\n") + "\n" if text else ""
        title_lines[part] = line
        return line

    def iter_text(shapes: SlideShapes | GroupShapes) -> Iterator[str]:
        _unwrap_pptx_alternate_content(shapes.element)
        for shape in shapes:
            # Groups have no text of their own; their children can include groups.
            # Test the class, not ``shape_type``: python-pptx raises
            # NotImplementedError from that property for a shape it cannot
            # classify, such as a text shape that declares no geometry.
            if isinstance(shape, GroupShape):
                yield from iter_text(shape.shapes)
            elif getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    row_text = [
                        "" if cell.is_spanned else _escape_table_cell(cell.text)
                        for cell in row.cells
                    ]
                    if any(cell for cell in row_text):
                        yield "\t".join(row_text) + "\n"
            elif shape.has_chart:
                try:
                    part = shape.chart_part
                except (KeyError, ValueError, InvalidXmlError):
                    continue
                if isinstance(part, ChartPart):
                    yield chart_title_line(part)
            elif hasattr(shape, "text"):
                # python-pptx reads a soft break (Shift+Enter) as "\v", which
                # the pipeline's sanitizer deletes, gluing the words together.
                yield shape.text.replace("\v", "\n") + "\n"

    return "".join(text for slide in prs.slides for text in iter_text(slide.shapes))


def _xlsx_empty_cached_formula_cells(sheet) -> set[tuple[int, int]]:
    """``(row, column)`` of the formula cells whose cached result is empty text.

    Excel stores a formula that evaluates to ``""`` (``=IF(A1,"x","")``) as an
    empty ``<v/>`` on a ``t="str"`` cell. openpyxl reads that as no value at
    all, the same as a formula the producer never calculated (which writes an
    empty ``<v/>`` too, but on an untyped cell), and only the sheet XML tells
    the two apart. A row or cell without an ``r`` reference is numbered after
    the one before it, as openpyxl numbers it, so the coordinates match
    ``iter_rows()`` after ``reset_dimensions()``.

    Costs one more pass over the sheet XML: call it only once a cell actually
    needs the formula-text fallback.
    """
    from defusedxml.ElementTree import iterparse  # type: ignore
    from openpyxl.utils.cell import coordinate_to_tuple

    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    cells: set[tuple[int, int]] = set()
    row_number = 0
    source = sheet._get_source()
    try:
        for _, element in iterparse(source):
            if element.tag != main + "row":
                continue
            row_ref = element.get("r")
            row_number = int(float(row_ref)) if row_ref else row_number + 1
            column = 0
            for cell in element.findall(main + "c"):
                cell_ref = cell.get("r")
                if cell_ref:
                    row, column = coordinate_to_tuple(cell_ref)
                else:
                    row, column = row_number, column + 1
                value = cell.find(main + "v")
                if (
                    cell.get("t") == "str"
                    and cell.find(main + "f") is not None
                    and value is not None
                    and not value.text
                ):
                    cells.add((row, column))
            element.clear()
    finally:
        source.close()
    return cells


def _extract_xlsx(file_bytes: bytes) -> str:
    """Extract XLSX content in tab-delimited format with sheet separators.

    Formula cells are indexed by their cached calculated value when the workbook
    carries one, falling back to the formula text when it does not. A formula
    whose cached result is empty text is an empty cell, not an uncalculated one
    (see :func:`_xlsx_empty_cached_formula_cells`). openpyxl
    fixes ``data_only`` at load time, so the workbook is deliberately loaded
    twice -- ``data_only=True`` for values, ``data_only=False`` for formulas.

    A workbook with no cell content, or with only whitespace cells, returns an
    empty string: sheet titles, separators and whitespace are formatting, and
    the parser's no-usable-text guard fails such a document instead of
    persisting them as body text.

    Both workbooks are opened ``read_only``, so rows stream from the sheet XML
    instead of becoming one object per cell, and both are closed on every exit.
    Three rules keep that mode equal to the normal one:

    - Call ``reset_dimensions()`` before iterating. A read-only sheet otherwise
      trusts the ``<dimension>`` its producer declared: one that is too small
      silently drops the cells outside it, one that is too large pads every
      row out to it.
    - Never read ``max_row`` / ``max_column``: they are ``None`` once the
      dimensions are reset.
    - Rows arrive ragged, each as wide as its own last cell. Content rows are
      padded to the widest row of the sheet once it has been read, and rows
      after the last cell are dropped.

    One difference from the normal mode is accepted: a merged range reaching
    past the last cell of the sheet no longer widens or lengthens it, so such a
    sheet loses trailing tabs or trailing blank lines, never content.
    """
    from openpyxl import load_workbook  # type: ignore

    def escape_cell(cell_value: str | int | float | None) -> str:
        if cell_value is None:
            return ""
        text = str(cell_value)
        return (
            text.replace("\\", "\\\\")
            .replace("\t", "\\t")
            .replace("\r\n", "\\n")
            .replace("\r", "\\n")
            .replace("\n", "\\n")
        )

    def escape_sheet_title(title: str) -> str:
        return str(title).replace("\n", " ").replace("\t", " ").replace("\r", " ")

    def formula_fallback(formula_value: object) -> str | None:
        """Formula text to index for a cell that carries no cached value.

        Only reached when the values view is empty, so ``formula_value`` is
        ``None``, a formula string, or an openpyxl formula object. openpyxl
        >= 3.1 reads array formulas as ``ArrayFormula`` (text in ``.text``) and
        data-table formulas as ``DataTableFormula`` (no text at all); older
        versions return strings, a data-table master being a bare ``"="``.
        Anything that is not formula text becomes an empty cell, so an object
        repr -- which embeds a memory address and would make the dedup content
        hash differ on every parse -- never reaches the index.
        """
        text = getattr(formula_value, "text", formula_value)
        if not isinstance(text, str) or text == "=":
            return None
        return text

    content_parts: list[str] = []
    sheet_separator = "=" * 20
    # Sheet titles, separators and whitespace-only cells are formatting, not
    # body text: a workbook with nothing else must reach LegacyParser's "no
    # usable text" guard rather than persist them.
    has_content = False
    with ExitStack() as stack:
        wb_values = load_workbook(BytesIO(file_bytes), data_only=True, read_only=True)
        stack.callback(wb_values.close)
        wb_formulas = load_workbook(
            BytesIO(file_bytes), data_only=False, read_only=True
        )
        stack.callback(wb_formulas.close)

        for idx, sheet in enumerate(wb_values):
            if idx > 0:
                content_parts.append("")
            safe_title = escape_sheet_title(sheet.title)
            content_parts.append(
                f"{sheet_separator} Sheet: {safe_title} {sheet_separator}"
            )
            formula_sheet = wb_formulas[sheet.title]
            sheet.reset_dimensions()
            formula_sheet.reset_dimensions()
            # One (line, width) pair per row. A row that holds no cell at all
            # is only counted until a later row proves it is not trailing: a
            # formatted empty row at the bottom of the sheet makes read-only
            # iteration emit every row above it.
            sheet_rows: list[tuple[str, int]] = []
            sheet_width = 0
            pending_empty_rows = 0
            # Read only once a cell needs the fallback: most sheets never do.
            empty_cached: set[tuple[int, int]] | None = None
            for row_number, (value_row, formula_row) in enumerate(
                zip_longest(
                    sheet.iter_rows(values_only=True),
                    formula_sheet.iter_rows(values_only=True),
                    fillvalue=(),
                ),
                start=1,
            ):
                width = max(len(value_row), len(formula_row))
                if width == 0:
                    pending_empty_rows += 1
                    continue
                if pending_empty_rows:
                    sheet_rows.extend([("", 0)] * pending_empty_rows)
                    pending_empty_rows = 0
                sheet_width = max(sheet_width, width)
                row_parts = []
                row_has_content = False
                for column, (cell_value, formula_value) in enumerate(
                    zip_longest(value_row, formula_row), start=1
                ):
                    if cell_value is None:
                        fallback = formula_fallback(formula_value)
                        if fallback is not None:
                            if empty_cached is None:
                                empty_cached = _xlsx_empty_cached_formula_cells(sheet)
                            if (row_number, column) not in empty_cached:
                                cell_value = fallback
                    # Judge usefulness before escaping: escaping turns a tab
                    # or newline into a visible backslash sequence, and a
                    # whitespace-only value is not body text either.
                    if cell_value is not None and str(cell_value).strip():
                        has_content = True
                    cell_text = escape_cell(cell_value)
                    row_parts.append(cell_text)
                    if cell_text:
                        row_has_content = True
                if row_has_content:
                    sheet_rows.append(("\t".join(row_parts), width))
                else:
                    sheet_rows.append(("", width))
            for line, width in sheet_rows:
                if line:
                    line += "\t" * (sheet_width - width)
                content_parts.append(line)
    if not has_content:
        return ""
    content_parts.append(sheet_separator)
    return "\n".join(content_parts)


# A parameter is at most 10 digits (spec: 16- or 32-bit); longer runs are text.
_RTF_TOKEN = re.compile(
    r"\\([a-zA-Z]+)(-?\d{1,10})? ?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|([^\\{}]+)",
    re.S,
)
# Destinations that are not body text. A group opened with ``\*`` is skipped too
# (RTF spec: a reader skips ignorable destinations it does not know), except a
# text box's ``shptxt`` inside ``\*\shpinst``. Headers and footers repeat on
# every page, index and TOC entries (``xe``, ``tc``) are not printed there, and
# ``shprslt`` repeats a shape for readers that skip ``shpinst``. Footnotes and
# field results (``fldrslt``) stay.
_RTF_SKIPPED_DESTINATIONS = frozenset(
    "fonttbl colortbl stylesheet info pict object listtable listoverridetable "
    "revtbl filetbl themedata colorschememapping datastore latentstyles rsidtbl "
    "generator fldinst upr header headerl headerr headerf footer footerl footerr "
    "footerf xe tc shprslt".split()
)
_RTF_TEXT_CONTROLS = {
    "par": "\n", "line": "\n", "sect": "\n", "page": "\n", "row": "\n",
    "softline": "\n", "softpage": "\n", "column": "\n", "softcol": "\n",
    "tab": "\t", "cell": "\t", "nestcell": "\t", "emspace": " ", "enspace": " ",
    "qmspace": " ",
    "emdash": "\u2014", "endash": "\u2013", "bullet": "\u2022",
    "lquote": "\u2018", "rquote": "\u2019", "ldblquote": "\u201c",
    "rdblquote": "\u201d", "zwnj": "\u200c", "zwj": "\u200d",
}  # fmt: skip
_RTF_SYMBOLS = {
    "\\": "\\",
    "{": "{",
    "}": "}",
    "~": " ",
    "_": "-",
    "\n": "\n",
    "\r": "\n",
}
# \fcharsetN of a font -> code page of its \'hh bytes (other values: the
# document's, except Cocoa's 0, which is CP1252).
_RTF_FONT_CODEPAGES = {
    77: "mac_roman", 128: "cp932", 129: "cp949", 130: "cp1361", 134: "cp936",
    136: "cp950",
    161: "cp1253", 162: "cp1254", 163: "cp1258", 177: "cp1255", 178: "cp1256",
    186: "cp1257", 204: "cp1251", 222: "cp874", 238: "cp1250",
}  # fmt: skip
_RTF_DOCUMENT_CODEPAGES = {"mac": "mac_roman", "pc": "cp437", "pca": "cp850"}
# Controls that select the font, and so the code page, of the text after them.
_RTF_FONT_CONTROLS = frozenset({"f", "plain", "dbch", "loch", "hich", "af"})
# Double-byte code pages: a trail byte may be "\\", "{" or "}" in raw text.
_RTF_DBCS_CODEPAGES = frozenset(
    {"cp932", "cp936", "cp949", "cp950", "cp1361", "gb18030"}
)
# Code page IDs whose Python codec is not named "cp<N>".
_RTF_CODEPAGE_NAMES = {
    10000: "mac_roman", 10006: "mac_greek", 10007: "mac_cyrillic",
    10029: "mac_latin2", 10079: "mac_iceland", 10081: "mac_turkish",
    20866: "koi8_r", 21866: "koi8_u", 20932: "euc_jp", 51932: "euc_jp",
    51949: "euc_kr", 54936: "gb18030", 28603: "iso8859_13", 28605: "iso8859_15",
    **{28590 + i: f"iso8859_{i}" for i in range(1, 10)},
}  # fmt: skip


def _rtf_codec(codepage_id: int) -> str | None:
    """Python codec for an RTF code page ID (``\\ansicpgN``, ``\\cpgN``), if any."""
    name = _RTF_CODEPAGE_NAMES.get(codepage_id, f"cp{codepage_id}")
    try:
        codecs.lookup(name)
    except LookupError:
        return None
    return name


@dataclass(slots=True)
class _RtfGroup:
    """The state a ``{`` saves and its ``}`` restores."""

    dest: str = ""  # skipped destination the group is inside ("": body text)
    uc: int = 1  # \ucN: fallback bytes that follow each \uN
    font: int | None = None  # \fN (None: the \deff font)
    dbch: bool = False  # a \dbch (double-byte) run is selected
    dbfont: int | None = None  # the \af font of that run
    deleted: bool = False  # \deleted marks a tracked deletion
    closer: str = ""  # separator to emit when this group closes


class _RtfReader:
    """One pass over the tokens of an RTF document; see ``_extract_rtf``.

    Each token kind has one handler. Every handler that reads text or changes
    the code page goes through ``_flush``, which is also where the double-byte
    scan restarts, so ``_take_text`` is the only place that looks at lead bytes.
    """

    def __init__(self, data: str, start: int) -> None:
        self.data = data
        self.pos = start
        self.out: list[str] = []
        self.pending = bytearray()  # body bytes of the current run, undecoded
        self.scan: codecs.IncrementalDecoder | None = None  # over that run
        self.group = _RtfGroup()
        self.stack: list[_RtfGroup] = []
        self.skip = 0  # \u fallback bytes still to drop
        self.doc_cp = "cp1252"
        self.cocoa = False  # written by Cocoa: its fcharset0 is CP1252
        self.deff = 0
        self.font_cp: dict[int, str] = {}  # font -> code page of its bytes
        self.defining = 0  # font the font table is describing
        self.lbr_at = -1  # len(out) right after a \lbr, which a \line repeats

    def read(self) -> str:
        data = self.data
        naming = False  # the previous token was "\*": this word names its group
        while self.pos < len(data) and (m := _RTF_TOKEN.match(data, self.pos)):
            self.pos = m.end()
            word, num, hexa, symbol, brace, text = m.groups()
            was_naming, naming = naming, False
            if brace == "{":
                self._open_group()
            elif brace:
                if self._close_group():
                    break  # the document ends where its root group closes
            elif text is not None:
                self._take_text(text)
                # A source line break between "\\*" and its word is no token.
                naming = was_naming and not text.strip("\r\n")
            elif hexa is not None:
                self._take_byte(int(hexa, 16))
            elif symbol == "*":
                if not self.group.dest:  # an ignorable destination: skip it
                    self.group.dest, naming = "*", True
            elif symbol is not None:
                self._take_symbol(symbol)
            else:
                self._take_word(word, int(num) if num else None, was_naming)
        self._flush()
        return "".join(self.out)

    def _codepage(self) -> str:
        group = self.group
        if group.dbch and group.dbfont is not None:
            return self.font_cp.get(group.dbfont, self.doc_cp)
        font = self.deff if group.font is None else group.font
        return self.font_cp.get(font, self.doc_cp)

    def _flush(self) -> None:
        """End the current run: decode it and restart the double-byte scan."""
        if self.pending:
            if not self.group.deleted:
                self.out.append(self.pending.decode(self._codepage(), errors="replace"))
            self.pending.clear()
        self.scan = None

    def _mid_character(self, raw: bytes) -> bool:
        """Feed ``raw`` to the run's scan; True when it ends on a lead byte."""
        codepage = self._codepage()
        if codepage not in _RTF_DBCS_CODEPAGES:
            return False
        if self.scan is None:
            self.scan = codecs.getincrementaldecoder(codepage)(errors="replace")
        self.scan.decode(raw)
        return bool(self.scan.getstate()[0])

    def _open_group(self) -> None:
        self._flush()
        group = self.group
        self.stack.append(group)
        self.group = _RtfGroup(
            group.dest, group.uc, group.font, group.dbch, group.dbfont, group.deleted
        )
        self.skip = 0

    def _close_group(self) -> bool:
        """Leave the group; True when it was the root group."""
        self._flush()
        if self.group.closer:
            self.out.append(self.group.closer)
        self.group = self.stack.pop()
        self.skip = 0
        return not self.stack

    def _take_text(self, text: str) -> None:
        raw = text.replace("\r", "").replace("\n", "").encode("latin-1")
        if not raw:
            return  # a source line break is not text
        data = self.data
        if (
            self._mid_character(raw)
            and self.pos < len(data)
            and data[self.pos] not in "\r\n"
        ):
            # Raw double-byte text that ends on a lead byte: the next byte is
            # its trail, even when it reads as "\\", "{" or "}". Skipped
            # groups are scanned too, or that byte would break their nesting.
            trail = data[self.pos].encode("latin-1")
            self.pos += 1
            self._mid_character(trail)
            raw += trail
        if self.group.dest:
            return
        if self.skip:  # \ucN counts bytes, so a fallback is dropped whole
            dropped, raw = raw[: self.skip], raw[self.skip :]
            self.skip -= len(dropped)
        self.pending += raw

    def _take_byte(self, byte: int) -> None:
        # An escaped lead byte may be followed by a raw trail byte.
        self._mid_character(bytes((byte,)))
        if self.group.dest:
            return
        if self.skip:
            self.skip -= 1
            return
        self.pending.append(byte)

    def _take_symbol(self, symbol: str) -> None:
        if self.group.dest:
            return
        if self.skip:
            self.skip -= 1
        elif not self.group.deleted and symbol in _RTF_SYMBOLS:
            self._flush()
            self.out.append(_RTF_SYMBOLS[symbol])

    def _take_word(self, word: str, n: int | None, naming: bool) -> None:
        group = self.group
        if group.dest == "fonttbl":
            if word == "f":
                self.defining = n or 0
            elif word == "cpg":  # an explicit code page outranks the charset
                if n and (codec := _rtf_codec(n)):
                    self.font_cp[self.defining] = codec
            elif word == "fcharset":
                codec = _RTF_FONT_CODEPAGES.get(n or 0)
                if codec is None and self.cocoa and not n:
                    # Cocoa's ANSI font is CP1252, whatever \ansicpg says.
                    codec = "cp1252"
                if codec:
                    self.font_cp.setdefault(self.defining, codec)
        # Binary data may hold braces: skip it, even in a skipped group. A
        # negative count must not move the scan backwards (endless loop).
        if word == "bin":
            self.pos += max(n or 0, 0)
        # A destination word counts wherever it stands in its group: writers
        # put spaces, line breaks and stray characters before it.
        if naming and group.dest == "*":
            group.dest = "*" + word
        elif word in _RTF_SKIPPED_DESTINATIONS and not group.dest:
            group.dest = word
        elif group.deleted and not self.skip and word in ("footnote", "shptxt"):
            # A deleted note or text box can reset formatting inside its own flow.
            group.dest = word
        elif word == "shptxt" and group.dest == "*shpinst":
            # A text box's text is body text, in a flow of its own.
            group.dest = ""
            self._flush()
            self.out.append("\n")
            group.closer = "\n"
            return
        elif word == "footnote" and not group.dest and not self.skip:
            self._flush()
            self.out.append(" ")  # keep the note off the word it is anchored to
            group.closer = " "
            return
        if word in _RTF_FONT_CONTROLS and (group.dest or not self.skip):
            # Also inside a skipped group: its double-byte scan needs the font.
            self._flush()
            if word == "f":
                group.font = n
            elif word == "plain":
                group.font, group.dbch, group.dbfont = None, False, None
                group.deleted = False
            elif word == "af":
                if group.dbch:
                    group.dbfont = n
            else:
                group.dbch = word == "dbch"
            return
        if group.dest:
            return
        if self.skip:
            self.skip -= 1  # a control word is a fallback character too
        elif word == "deleted":
            self._flush()
            group.deleted = n != 0
        elif word == "u" and n is not None:
            self._flush()
            if not group.deleted:
                self.out.append(chr((n + 0x10000) % 0x10000))
            self.skip = group.uc
        elif word == "uc":
            group.uc = n or 0
        elif word == "deff":
            self.deff = n or 0
        elif word == "ansicpg" and n and (codec := _rtf_codec(n)):
            self.doc_cp = codec
        elif word == "cocoartf":
            # Cocoa writes \'hh bytes under \fcharset0 as CP1252 even when it
            # declares another \ansicpg, and reads them back that way; see
            # _RTF_FONT_CODEPAGES.
            self.cocoa = True
        elif word in _RTF_DOCUMENT_CODEPAGES:
            self.doc_cp = _RTF_DOCUMENT_CODEPAGES[word]
        elif group.deleted:
            return
        elif word == "lbr":  # text-wrapping break; Word follows it with \line
            self._flush()
            self.out.append("\n")
            self.lbr_at = len(self.out)
        elif word in _RTF_TEXT_CONTROLS:
            self._flush()
            if not (word == "line" and self.lbr_at == len(self.out)):
                self.out.append(_RTF_TEXT_CONTROLS[word])


def _extract_rtf(file_bytes: bytes) -> str:
    """Extract the text of an RTF document (synchronous, no third-party parser).

    One pass over the tokens with an explicit group stack, so nesting depth costs
    memory, not Python recursion. Skips the destinations in
    ``_RTF_SKIPPED_DESTINATIONS`` and every ``\\*`` group, maps paragraph, line,
    tab and table controls to whitespace, and decodes ``\\'hh`` bytes (and raw
    high bytes) as runs with the code page of the current font (``\\cpg``, else
    ``\\fcharset``; in a ``\\dbch`` run its ``\\af`` font), else the document's
    (``\\ansicpg``, default 1252), so GBK pairs stay whole. A Cocoa document
    (``\\cocoartf``) decodes ``\\fcharset0`` bytes as CP1252 whatever its
    ``\\ansicpg`` says, as Cocoa's own reader does. Raw double-byte text keeps a
    trail byte that reads as ``\\``, ``{`` or ``}``.
    ``\\uN`` is a signed 16-bit code unit; the ``\\ucN`` fallback characters
    after it (default 1, scoped to the group) are dropped, control words
    included. Tracked deletions (``\\deleted``) are omitted and insertions stay.
    The document ends where its root group closes; an unclosed group
    is read to the end of the file. Spec: RTF 1.9.1, "Unicode RTF" and "Font
    Table".

    Best effort: it reads text, not layout. Not read, by design: the ``\\ud``
    Unicode destination (the ``\\uN`` text beside it is), list numbering
    definitions (the ``listtext`` a writer emits is), embedded object results,
    legacy drawing-object text (``\\do``) and a hyperlink's target (its shown
    text is). A missed control word drops only its formatting; extend the
    tables above when one carries text.
    """
    data = file_bytes.decode("latin-1")
    # Leading whitespace and a UTF-8 BOM (three Latin-1 characters here).
    start = len(data) - len(data.lstrip("\xef\xbb\xbf \t\r\n"))
    if not data.startswith("{\\rtf", start):
        raise LegacyExtractionError("File is not an RTF document")

    text = _RtfReader(data, start).read()
    # Re-join surrogate halves written as two \u escapes.
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    text = "\n".join(line.rstrip("\t") for line in text.split("\n")).strip()
    if not text:
        raise LegacyExtractionError("File contains no content or only whitespace")
    return text


def _ipynb_cell_source(cell: object) -> str:
    """One notebook cell's ``source`` as text; "" when the cell has none.

    nbformat stores a cell source either as a single string or as a list of
    lines (the split a producer wrote before saving); both normalize to one
    string here. A missing, empty or non-text source yields "" so the caller
    skips the cell instead of writing a placeholder for it.
    """
    if not isinstance(cell, dict):
        return ""
    source = cell.get("source")
    if isinstance(source, str):
        return source
    if isinstance(source, list):
        return "".join(line for line in source if isinstance(line, str))
    return ""


def _ipynb_code_language(notebook: dict) -> str:
    """Language to name on code-cell fences.

    Read from ``metadata.kernelspec.language``, then
    ``metadata.language_info.name`` (written by the kernel on save, so it is
    present on notebooks whose kernelspec was stripped), and only then
    defaulted to ``python``, the language a notebook carrying neither is
    almost always in.
    """
    metadata = notebook.get("metadata")
    if isinstance(metadata, dict):
        for section, key in (("kernelspec", "language"), ("language_info", "name")):
            entry = metadata.get(section)
            if isinstance(entry, dict):
                language = entry.get(key)
                if isinstance(language, str) and language.strip():
                    return language.strip()
    return "python"


_BACKTICK_RUN = re.compile(r"`+")


def _ipynb_code_fence(source: str) -> str:
    """A backtick fence longer than any backtick run inside ``source``.

    Code that itself holds a fence (a prompt template quoting a ```json
    block) would otherwise close a three-backtick fence early and turn the
    rest of the cell into prose.
    """
    longest = max((len(run) for run in _BACKTICK_RUN.findall(source)), default=0)
    return "`" * max(3, longest + 1)


def _extract_ipynb(file_bytes: bytes) -> str:
    """Extract Jupyter notebook content as plain text (suffix ``ipynb``).

    Only the cell SOURCES are kept — that is the text the notebook's author
    wrote. Markdown and raw cells are emitted verbatim; code cells are wrapped
    in a fenced code block naming the notebook's language, so the entity
    extractor sees the code as code and the prose as prose. Cell OUTPUTS are
    dropped whole: execution counts, stream prints, displayed results, error
    tracebacks and base64 image data are run-state noise that repeats or
    contradicts the sources (a stale output, a traceback of a since-fixed
    cell), and keeping them would make the same notebook extract differently
    depending on when it was last run.

    Malformed input (invalid JSON, a non-object root, a missing ``cells``
    list) raises :class:`LegacyExtractionError` so the document fails at the
    parse stage. A notebook whose cells all carry no source extracts to ""
    and the caller's empty-text guard fails it, like any other empty file.
    """
    try:
        notebook = json.loads(file_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise LegacyExtractionError(f"invalid Jupyter notebook JSON: {exc}") from exc

    if not isinstance(notebook, dict):
        raise LegacyExtractionError(
            "Jupyter notebook must be a JSON object at the top level"
        )

    cells = notebook.get("cells")
    if not isinstance(cells, list):
        raise LegacyExtractionError("Jupyter notebook has no 'cells' list")

    language = _ipynb_code_language(notebook)
    parts: list[str] = []
    for cell in cells:
        source = _ipynb_cell_source(cell)
        # A whitespace-only cell is skipped too: fenced, it would read as
        # text and slip a blank notebook past the parser's empty-text guard.
        if not source.strip():
            continue
        if isinstance(cell, dict) and cell.get("cell_type") == "code":
            fence = _ipynb_code_fence(source)
            parts.append(f"{fence}{language}\n{source}\n{fence}")
        else:
            parts.append(source)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

# Elements whose content is never document prose: scripts and stylesheets, the
# inert content of <template>, and the <noscript> fallback that repeats the
# scripted page. Their end tags are required, so a counter tracks how deep
# inside one the parser is.
_HTML_SKIPPED_ELEMENTS = frozenset({"script", "style", "template", "noscript"})

# Elements the HTML spec allows inside <head>; any other start tag ends the
# head even when </head> was omitted (it is optional), as a browser does.
_HTML_HEAD_ELEMENTS = frozenset(
    {
        "base",
        "basefont",
        "bgsound",
        "link",
        "meta",
        "noframes",
        "noscript",
        "script",
        "style",
        "template",
        "title",
    }
)

# RCDATA elements: HTMLParser reads their content verbatim (no tags inside),
# but does not resolve character references there, so the extractor does.
_HTML_RCDATA_ELEMENTS = frozenset({"title", "textarea"})

# Elements that open and close a line of text (paragraphs, headings, list
# items, table structure, <br>). Everything else (a, b, span, ...) is inline
# and stays on the line its block opened.
_HTML_BLOCK_ELEMENTS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "caption",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "legend",
        "li",
        "main",
        "nav",
        "ol",
        "option",
        "p",
        "pre",
        "section",
        "summary",
        "table",
        "tbody",
        "tfoot",
        "thead",
        "title",
        "ul",
    }
)
_HTML_CELL_ELEMENTS = frozenset({"td", "th"})

# Whitespace a browser collapses to one space in ordinary text; a non-breaking
# space renders as one too.
_HTML_WHITESPACE_RE = re.compile(r"[ \t\r\n\f\v\u00a0]+")

# Markers in the extractor's token stream; text arrives as ``(text, raw)``
# tuples, where ``raw`` text (from <pre>) keeps its whitespace.
_HTML_BREAK = object()
_HTML_ROW_START = object()
_HTML_ROW_END = object()
_HTML_CELL_START = object()
_HTML_CELL_END = object()


class _HtmlTextExtractor(HTMLParser):
    """Collect the visible text of an HTML document as a token stream.

    The standard library tokenizes the markup; this subclass decides which
    tokens are document text:

    - Everything inside <head> is dropped except <title>, which becomes its
      own line. An omitted </head> ends at the first element that cannot
      appear in a head.
    - <script>, <style>, <template> and <noscript> content is dropped.
    - Block elements break the line; <td>/<th> cells are joined by tabs on the
      row's line, as the DOCX and PPTX extractors join table cells.
    - Character references are decoded. HTMLParser resolves them in ordinary
      text but not in RCDATA elements (<title>, <textarea>), so those are
      unescaped here.
    - Whitespace collapses to one space as a browser collapses it, except
      inside <pre>, whose line breaks and indentation are kept.
    - Attributes, comments and declarations are never read: they are not
      document text.
    """

    # Without the RCDATA elements a literal ``<b>`` inside a title would be
    # tokenized as markup and a ``</title>`` inside it would end it early.
    CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + (
        "title",
        "textarea",
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tokens: list[object] = []
        self._skip_depth = 0
        self._head_depth = 0
        self._rcdata_element: str | None = None
        self._pre_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _HTML_SKIPPED_ELEMENTS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "head":
            self._head_depth += 1
            return
        if self._head_depth and tag not in _HTML_HEAD_ELEMENTS:
            # </head> is optional: the first body element ends the head.
            self._head_depth = 0
        if self._head_depth and tag != "title":
            # <meta>, <link>, <base>, ... are metadata, not document text.
            return
        if tag in _HTML_RCDATA_ELEMENTS:
            self._rcdata_element = tag
        if tag == "pre":
            self._pre_depth += 1
        if tag == "tr":
            self.tokens.append(_HTML_ROW_START)
        elif tag in _HTML_CELL_ELEMENTS:
            self.tokens.append(_HTML_CELL_START)
        elif tag in _HTML_BLOCK_ELEMENTS:
            self.tokens.append(_HTML_BREAK)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _HTML_SKIPPED_ELEMENTS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag == "head":
            self._head_depth = max(0, self._head_depth - 1)
            return
        if self._head_depth and tag != "title":
            return
        if tag in _HTML_RCDATA_ELEMENTS and self._rcdata_element == tag:
            self._rcdata_element = None
        if tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
        if tag == "tr":
            self.tokens.append(_HTML_ROW_END)
        elif tag in _HTML_CELL_ELEMENTS:
            self.tokens.append(_HTML_CELL_END)
        elif tag in _HTML_BLOCK_ELEMENTS:
            self.tokens.append(_HTML_BREAK)

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._head_depth and self._rcdata_element != "title":
            return
        if not data:
            return
        if self._pre_depth:
            # <pre> keeps its own line structure and indentation; block
            # breaks still separate its lines in the token stream.
            text = data.replace("\r\n", "\n").replace("\r", "\n")
            for index, line in enumerate(text.split("\n")):
                if index:
                    self.tokens.append(_HTML_BREAK)
                if line:
                    self.tokens.append((line, True))
            return
        if self._rcdata_element is not None:
            data = unescape(data)
        self.tokens.append((data, False))


def _render_html_pieces(pieces: list[tuple[str, bool]]) -> str:
    """Render one line's pieces, collapsing whitespace across piece borders.

    Ordinary text pieces collapse each whitespace run to one space, and a
    space already emitted at the end of the previous piece is not repeated
    (``<b>foo </b> bar`` is ``foo bar``, not ``foo  bar``). A raw piece
    (from <pre>) is appended verbatim and keeps its leading indentation.
    """
    out: list[str] = []
    raw_seen = False
    after_space = False
    for text, raw in pieces:
        if raw:
            raw_seen = True
            after_space = False
            out.append(text)
            continue
        collapsed = _HTML_WHITESPACE_RE.sub(" ", text)
        if after_space and collapsed.startswith(" "):
            collapsed = collapsed[1:]
        if collapsed:
            out.append(collapsed)
            after_space = collapsed.endswith(" ")
    rendered = "".join(out)
    return rendered.rstrip() if raw_seen else rendered.strip()


def _render_html_tokens(tokens: list[object]) -> str:
    """Turn the token stream into lines: blocks on lines, rows tab-joined."""
    lines: list[str] = []
    pieces: list[tuple[str, bool]] = []
    in_row = False
    cell_open = False
    row_cells: list[str] = []
    cell_blocks: list[str] = []

    def flush_line() -> None:
        line = _render_html_pieces(pieces)
        if line:
            lines.append(line)
        pieces.clear()

    def flush_cell_block() -> None:
        block = _render_html_pieces(pieces)
        if block:
            cell_blocks.append(block)
        pieces.clear()

    def close_cell() -> None:
        nonlocal cell_open
        flush_cell_block()
        # A cell stays on its row's line: newlines inside it become <br> and
        # tabs the DOCX/PPTX escaping, as those extractors do for a cell.
        row_cells.append(_escape_table_cell("\n".join(cell_blocks)))
        cell_blocks.clear()
        cell_open = False

    def close_row() -> None:
        nonlocal in_row
        if cell_open:
            close_cell()
        if any(row_cells):
            lines.append("\t".join(row_cells))
        row_cells.clear()
        in_row = False

    for token in tokens:
        if isinstance(token, tuple):
            pieces.append(token)
        elif token is _HTML_BREAK:
            if in_row and cell_open:
                flush_cell_block()
            elif not in_row:
                flush_line()
        elif token is _HTML_ROW_START:
            if in_row:
                close_row()
            flush_line()
            in_row = True
            cell_open = False
        elif token is _HTML_CELL_START:
            if not in_row:
                # A cell outside a row (its <tr> omitted): an implicit row.
                flush_line()
                in_row = True
                row_cells.clear()
                cell_open = False
            if cell_open:
                close_cell()
            else:
                flush_line()
            cell_open = True
        elif token is _HTML_CELL_END:
            if in_row and cell_open:
                close_cell()
        elif token is _HTML_ROW_END:
            if in_row:
                close_row()
    if in_row:
        close_row()
    flush_line()
    return "\n".join(lines)


def _extract_html(file_bytes: bytes) -> str:
    """Extract the visible text of an HTML page (suffixes ``html``/``htm``).

    Only the page's text is kept: the <head> content other than <title>,
    scripts, styles and the <template>/<noscript> fallbacks are left out, and
    character references are decoded. Block elements break lines, table rows
    become tab-separated lines with each cell escaped so the row stays one
    line (as the DOCX and PPTX extractors do), and whitespace collapses as a
    browser collapses it (<pre> keeps its own). Attributes, comments and
    declarations are not read. See :class:`_HtmlTextExtractor` for the rules.

    Bytes are decoded with :func:`decode_text_bytes` (UTF-8, or UTF-16/UTF-32
    with a BOM); an undecodable file raises :class:`LegacyExtractionError`
    like the plain-text path. A document with no visible text extracts to
    "" and the caller's empty-text guard fails it.
    """
    try:
        markup = decode_text_bytes(file_bytes)
    except TextDecodeError as e:
        raise LegacyExtractionError(str(e)) from e

    parser = _HtmlTextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception as exc:
        raise LegacyExtractionError(f"failed to parse HTML: {exc}") from exc
    return _render_html_tokens(parser.tokens)


# Suffixes (without dot) routed to a dedicated extractor instead of the
# plain-text decoder.
_BINARY_EXTRACTORS = {
    "pdf": _extract_pdf_pypdf,
    "docx": _extract_docx,
    "pptx": _extract_pptx,
    "xlsx": _extract_xlsx,
    "rtf": _extract_rtf,
    "ipynb": _extract_ipynb,
    "html": _extract_html,
    "htm": _extract_html,
}

# OPC/OOXML formats — all ZIP archives, all parsed locally by a library that
# materializes the uncompressed parts (python-docx / python-pptx / openpyxl).
# They share the decompression budget: guarding only .docx leaves .pptx and
# .xlsx (registered above, reachable by default routing) exposed to the same
# zip-bomb class (GHSA-2wpj-ffvv-2pq8) — .xlsx worse, since _extract_xlsx
# deliberately load_workbook()s the bytes twice.
_ZIP_OFFICE_SUFFIXES = frozenset({"docx", "pptx", "xlsx"})


def _decode_text(file_bytes: bytes) -> str:
    """Decode via ``decode_text_bytes`` and validate the text, raised on failure."""
    try:
        content = decode_text_bytes(file_bytes)
    except TextDecodeError as e:
        raise LegacyExtractionError(str(e)) from e
    if not content or len(content.strip()) == 0:
        raise LegacyExtractionError("File contains no content or only whitespace")
    return content


def extract_text(
    file_bytes: bytes,
    suffix: str,
    *,
    pdf_password: str | None = None,
    file_path: str | None = None,
) -> str:
    """Extract plain text from ``file_bytes`` based on ``suffix`` (no dot).

    Synchronous; callers run it in a thread.  Raises
    :class:`LegacyExtractionError` (or the extractor's own exception) on
    failure.

    ``file_path`` names the source in the decompression-budget error message;
    it falls back to the suffix so a direct caller that omits it still gets a
    usable message.
    """
    suffix = suffix.lower().lstrip(".")

    # Decompression budget for the OPC/OOXML formats, enforced BEFORE the
    # extractor library opens the archive (GHSA-2wpj-ffvv-2pq8). The native
    # engine guards .docx; the default routing (``*:native-teP,*:legacy-R``)
    # falls back here and reaches .pptx/.xlsx too, which native never handles,
    # so the guard belongs at this dispatcher rather than in one per-format
    # branch. Reads the ZIP central directory once and decompresses nothing.
    if suffix in _ZIP_OFFICE_SUFFIXES:
        from lightrag.parser.docx.zip_budget import enforce_docx_decompression_budget

        enforce_docx_decompression_budget(file_bytes, file_path or suffix)

    extractor = _BINARY_EXTRACTORS.get(suffix)
    if extractor is _extract_pdf_pypdf:
        return _extract_pdf_pypdf(file_bytes, pdf_password, file_path or suffix)
    if extractor is not None:
        return extractor(file_bytes)
    return _decode_text(file_bytes)
