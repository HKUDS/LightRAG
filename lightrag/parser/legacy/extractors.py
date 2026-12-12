"""Legacy text extractors (moved from the API layer).

``extract_text`` dispatches on file suffix: office/pdf/notebook formats use the
dedicated ``_extract_*`` helpers; everything else is decoded as text (UTF-8,
or UTF-16 / UTF-32 with a byte order mark; see
:mod:`lightrag.parser.text_decoding`) with the same validation (empty /
binary-looking / undecodable) the API upload path used to enforce — now
raised as :class:`LegacyExtractionError` so a bad file fails the parse stage
instead of silently yielding an empty document.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import ExitStack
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

    Unlike a loop over the container's own children, this includes the ones
    inside content controls and custom XML markup, except the controls
    :func:`_is_skipped_docx_control` names.
    """
    for child in container:
        if child.tag in tags:
            yield child
        elif child.tag in _DOCX_BLOCK_WRAPPERS and not (
            child.tag == _W + "sdt" and _is_skipped_docx_control(child)
        ):
            yield from _iter_docx_children(child, tags)


def _iter_docx_row_cells(container, hidden: bool = False):
    """Yield ``(w:tc, hidden)`` for each cell of a ``w:tr``, in order.

    Looks through the same wrappers as :func:`_iter_docx_children`, but a cell
    inside a control that :func:`_is_skipped_docx_control` names is still
    yielded, with ``hidden`` set: it takes its grid columns, so the cells after
    it keep theirs, and only its text is left out.
    """
    for child in container:
        if child.tag == _W + "tc":
            yield child, hidden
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
    """
    parts: list[str] = []
    _collect_docx_inline_text(paragraph, parts)
    return "".join(parts)


def _collect_docx_inline_text(element, parts: list[str]) -> None:
    for child in element:
        tag = child.tag
        if tag in _DOCX_RUN_TEXT_TAGS:
            # A w:tab outside a run is a tab stop of the paragraph properties.
            if element.tag == _W + "r":
                parts.append(str(child))
        elif tag == _MC + "AlternateContent":
            branch = child.find(_MC + "Choice")
            if branch is None:
                branch = child.find(_MC + "Fallback")
            if branch is not None:
                _collect_docx_inline_text(branch, parts)
        elif tag in _DOCX_SKIPPED_INLINE or (
            tag == _W + "sdt" and _is_skipped_docx_control(child)
        ):
            continue
        else:
            _collect_docx_inline_text(child, parts)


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
    - Rows and cells inside a content control or custom XML markup (a
      repeating section) count like direct ones. A cell inside a table of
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


def _extract_pptx(file_bytes: bytes) -> str:
    """Extract PPTX text and tables, including nested groups, in shape order (synchronous).

    A table yields one line per row that has text, its cells joined by tabs
    and escaped by :func:`_escape_table_cell`. A merged cell keeps its text in
    its first cell and every cell it spans is an empty slot, so the cells after
    it stay under their columns; text a spanned cell still carries (PowerPoint
    hides it) is left out. Unlike the DOCX extractor, a vertically merged cell
    is not repeated on the rows it spans: the output would then grow with the
    row count rather than with the XML, and no budget bounds it here.
    """
    from pptx import Presentation  # type: ignore
    from pptx.shapes.group import GroupShape
    from pptx.shapes.shapetree import GroupShapes, SlideShapes

    pptx_file = BytesIO(file_bytes)
    prs = Presentation(pptx_file)

    def iter_text(shapes: SlideShapes | GroupShapes) -> Iterator[str]:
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
    content_parts.append(sheet_separator)
    return "\n".join(content_parts)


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


# Suffixes (without dot) routed to a dedicated extractor instead of the
# plain-text decoder.
_BINARY_EXTRACTORS = {
    "pdf": _extract_pdf_pypdf,
    "docx": _extract_docx,
    "pptx": _extract_pptx,
    "xlsx": _extract_xlsx,
    "ipynb": _extract_ipynb,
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
