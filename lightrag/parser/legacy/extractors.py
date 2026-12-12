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

import codecs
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

    above: dict[int, str] = {}
    for tr in _iter_docx_children(tbl, frozenset({qn("w:tr")})):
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


def _extract_xlsx(file_bytes: bytes) -> str:
    """Extract XLSX content in tab-delimited format with sheet separators.

    Formula cells are indexed by their cached calculated value when the workbook
    carries one, falling back to the formula text when it does not. openpyxl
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
            for value_row, formula_row in zip_longest(
                sheet.iter_rows(values_only=True),
                formula_sheet.iter_rows(values_only=True),
                fillvalue=(),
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
                for cell_value, formula_value in zip_longest(value_row, formula_row):
                    if cell_value is None:
                        cell_value = formula_fallback(formula_value)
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
# \fcharsetN of a font -> code page of its \'hh bytes (other values: document's).
_RTF_FONT_CODEPAGES = {
    77: "mac_roman", 128: "cp932", 129: "cp949", 130: "cp1361", 134: "cp936",
    136: "cp950",
    161: "cp1253", 162: "cp1254", 163: "cp1258", 177: "cp1255", 178: "cp1256",
    186: "cp1257", 204: "cp1251", 222: "cp874", 238: "cp1250",
}  # fmt: skip
_RTF_DOCUMENT_CODEPAGES = {"mac": "mac_roman", "pc": "cp437", "pca": "cp850"}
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


def _ends_on_lead_byte(raw: bytes, codepage: str) -> bool:
    """Whether ``raw``, read from a character boundary, ends inside a character."""
    decoder = codecs.getincrementaldecoder(codepage)(errors="replace")
    decoder.decode(raw)
    return bool(decoder.getstate()[0])


def _rtf_codec(codepage_id: int) -> str | None:
    """Python codec for an RTF code page ID (``\\ansicpgN``, ``\\cpgN``), if any."""
    name = _RTF_CODEPAGE_NAMES.get(codepage_id, f"cp{codepage_id}")
    try:
        codecs.lookup(name)
    except LookupError:
        return None
    return name


def _extract_rtf(file_bytes: bytes) -> str:
    """Extract the text of an RTF document (synchronous, no third-party parser).

    One pass over the tokens with an explicit group stack, so nesting depth costs
    memory, not Python recursion. Skips the destinations in
    ``_RTF_SKIPPED_DESTINATIONS`` and every ``\\*`` group, maps paragraph, line,
    tab and table controls to whitespace, and decodes ``\\'hh`` bytes (and raw
    high bytes) as runs with the code page of the current font (``\\cpg``, else
    ``\\fcharset``; in a ``\\dbch`` run its ``\\af`` font), else the document's
    (``\\ansicpg``, default 1252), so GBK pairs stay whole. Raw double-byte text
    keeps a trail byte that reads as ``\\``, ``{`` or ``}``.
    ``\\uN`` is a signed 16-bit code unit; the ``\\ucN`` fallback characters
    after it (default 1, scoped to the group) are dropped, control words
    included. Unbalanced braces are tolerated. Spec: RTF 1.9.1, "Unicode RTF"
    and "Font Table".

    Best effort: it reads text, not layout. Not read, by design: the ``\\ud``
    Unicode destination (the ``\\uN`` text beside it is), list numbering
    definitions (the ``listtext`` a writer emits is), embedded object results,
    and legacy drawing-object text (``\\do``). A missed control word drops only
    its formatting; extend the tables above when one carries text.
    """
    data = file_bytes.decode("latin-1")
    if not data.lstrip("\ufeff \t\r\n").startswith("{\\rtf"):
        raise LegacyExtractionError("File is not an RTF document")

    out: list[str] = []
    pending = bytearray()  # \'hh bytes not yet decoded
    # Group state: destination, \uc, font, \dbch selected, its \af font.
    stack: list[tuple[str, int, int | None, bool, int | None]] = []
    dest, uc, font, dbch, dbfont = "", 1, None, False, None
    skip = 0  # \u fallback characters still to drop
    fresh = False  # just after "{": the next token may name the destination
    naming = False  # just after "{\*": the next word names the destination
    doc_cp, deff = "cp1252", 0
    font_cp: dict[int, str] = {}  # font -> code page of its \'hh bytes
    defining = 0
    checked = 0  # pending[:checked] ends on a character boundary (DBCS scan)
    # Group depth -> separator to emit when that group closes (a footnote or
    # text box is a separate text flow).
    apart: dict[int, str] = {}
    lbr_at = -1  # len(out) right after a \lbr break, which a \line repeats

    def codepage() -> str:
        if dbch and dbfont is not None:  # a DBCS run in its associated font
            return font_cp.get(dbfont, doc_cp)
        return font_cp.get(deff if font is None else font, doc_cp)

    def flush() -> None:
        nonlocal checked
        if pending:
            out.append(pending.decode(codepage(), errors="replace"))
            pending.clear()
        checked = 0

    def select_font(word: str, n: int | None) -> bool:
        """Apply a font selection control; True when ``word`` was one."""
        nonlocal font, dbch, dbfont
        if word == "f":
            font = n
        elif word == "plain":
            font, dbch, dbfont = None, False, None
        elif word in ("dbch", "loch", "hich"):
            dbch = word == "dbch"
        elif word == "af" and dbch:
            dbfont = n
        else:
            return False
        return True

    pos = 0
    while pos < len(data) and (m := _RTF_TOKEN.match(data, pos)):
        pos = m.end()
        word, num, hexa, symbol, brace, text = m.groups()
        if brace:
            flush()
            if brace == "{":
                stack.append((dest, uc, font, dbch, dbfont))
                fresh = True
            elif stack:
                if (sep := apart.pop(len(stack), None)) is not None:
                    out.append(sep)  # keep it off the text that follows
                dest, uc, font, dbch, dbfont = stack.pop()
            skip = 0
            continue
        if text is not None and not text.strip("\r\n"):
            continue  # a source line break is not text: keep the group-start state
        was_fresh, fresh = fresh, False
        was_naming, naming = naming, False
        if word in ("f", "fcharset", "cpg") and dest == "fonttbl":
            if word == "f":
                defining = int(num or 0)
            elif word == "cpg":  # an explicit code page outranks the charset
                if num and (codec := _rtf_codec(int(num))):
                    font_cp[defining] = codec
            elif int(num or 0) in _RTF_FONT_CODEPAGES:
                font_cp.setdefault(defining, _RTF_FONT_CODEPAGES[int(num or 0)])
        if was_fresh and (symbol == "*" or word in _RTF_SKIPPED_DESTINATIONS):
            if not dest:
                dest, naming = symbol or word, symbol == "*"
        elif was_naming and word:
            dest = "*" + word
        elif was_fresh and word == "shptxt" and dest == "*shpinst":
            dest = ""  # a text box's text is body text, a flow of its own
            flush()
            out.append("\n")
            apart[len(stack)] = "\n"
        elif was_fresh and word == "footnote" and not dest:
            flush()
            out.append(" ")  # keep the note off the word it is anchored to
            apart[len(stack)] = " "
        # Binary data may hold braces: skip it, even in a skipped group. A
        # negative count must not move the scan backwards (endless loop).
        if word == "bin":
            pos += max(int(num or 0), 0)
        if dest:
            # Skipped text is not decoded, but a raw double-byte character's
            # trail byte must still not read as "\\", "{" or "}": track the
            # group's font (group-scoped, so the font table's \f is harmless).
            if word is not None:
                select_font(word, int(num) if num else None)
            elif text is not None and pos < len(data) and data[pos] not in "\r\n":
                cp = font_cp.get(defining, doc_cp) if dest == "fonttbl" else codepage()
                raw = text.replace("\r", "").replace("\n", "").encode("latin-1")
                if cp in _RTF_DBCS_CODEPAGES and _ends_on_lead_byte(raw, cp):
                    pos += 1
            continue
        if text is not None:
            text = text.replace("\r", "").replace("\n", "")
            cp = codepage()
            if skip:
                dropped, text = text[:skip], text[skip:]
                skip = max(skip - len(dropped), 0)
                if cp in _RTF_DBCS_CODEPAGES and _ends_on_lead_byte(
                    dropped.encode("latin-1"), cp
                ):
                    # The fallback ends inside a character: its trail goes too.
                    if text:
                        text = text[1:]
                    elif pos < len(data) and data[pos] not in "\r\n":
                        pos += 1
                    skip = max(skip - 1, 0)
            pending.extend(text.encode("latin-1"))
            if (
                cp in _RTF_DBCS_CODEPAGES
                and pos < len(data)
                and data[pos] not in "\r\n"
            ):
                # Raw text ending on a lead byte: the next byte is its trail,
                # even when it reads as "\\", "{" or "}". Only the bytes since
                # the last boundary are decoded, so a long run stays linear.
                if _ends_on_lead_byte(bytes(pending[checked:]), cp):
                    pending.append(ord(data[pos]))
                    pos += 1
                checked = len(pending)
        elif hexa is not None:
            if skip:
                skip -= 1
            else:
                pending.append(int(hexa, 16))
        elif symbol is not None:
            if skip:
                skip -= 1
            elif symbol in _RTF_SYMBOLS:
                flush()
                out.append(_RTF_SYMBOLS[symbol])
        else:
            n = int(num) if num else None
            if skip:
                skip -= 1
                continue  # a control word is a fallback character too
            if word == "u" and n is not None:
                flush()
                out.append(chr((n + 0x10000) % 0x10000))
                skip = uc
            elif word == "uc":
                uc = n or 0
            elif word in ("f", "plain", "dbch", "loch", "hich", "af"):
                flush()
                select_font(word, n)
            elif word == "deff":
                deff = n or 0
            elif word == "ansicpg" and n and (codec := _rtf_codec(n)):
                doc_cp = codec
            elif word in _RTF_DOCUMENT_CODEPAGES:
                doc_cp = _RTF_DOCUMENT_CODEPAGES[word]
            elif word == "lbr":  # text-wrapping break; Word follows it with \line
                flush()
                out.append("\n")
                lbr_at = len(out)
            elif word in _RTF_TEXT_CONTROLS:
                flush()
                if not (word == "line" and lbr_at == len(out)):
                    out.append(_RTF_TEXT_CONTROLS[word])
    flush()

    # Re-join surrogate halves written as two \u escapes.
    text = "".join(out).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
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


# Suffixes (without dot) routed to a dedicated extractor instead of the
# plain-text decoder.
_BINARY_EXTRACTORS = {
    "pdf": _extract_pdf_pypdf,
    "docx": _extract_docx,
    "pptx": _extract_pptx,
    "xlsx": _extract_xlsx,
    "rtf": _extract_rtf,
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
