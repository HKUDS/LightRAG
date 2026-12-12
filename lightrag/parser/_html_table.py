"""Shared HTML-table parsing helpers for parser engines.

Pure functions that recover structural facts from an HTML ``<table>`` string
without a heavy dependency: row/column counts (colspan-aware), the verbatim
``<thead>`` substring, table-payload detection, and ``<html>/<body>`` wrapper
stripping. Originally private to the mineru IR builder; lifted into a leaf
module so the native markdown IR builder can reuse the exact same logic
(merged-cell semantics must survive identically across engines).

Leaf module with no parser-layer imports — safe for any engine to import.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from string import ascii_lowercase, ascii_uppercase

from lightrag.utils import logger

# HTML tag names are ASCII case-insensitive. Unicode lowercasing can expand
# characters such as U+0130, invalidating offsets into the original markup.
_ASCII_LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)


_ROW_GROUP_TAGS = frozenset({"thead", "tbody", "tfoot"})
_RCDATA_ELEMENTS = ("textarea", "title")


@dataclass
class HTMLTableInfo:
    num_rows: int = 0
    num_cols: int = 0


class _HTMLTableInfoParser(HTMLParser):
    """Count ``<tr>`` rows and their width, accounting for ``rowspan``.

    Cell and row end tags may be omitted; nested table rows do not contribute
    to the containing table's dimensions.

    A row may declare no cells of its own because every position is already
    occupied by a ``rowspan`` from a row above. Such a row still counts: the
    markup declares it, and its width comes from the cells carried into it.
    A ``<tr>`` with no cells and nothing carried into it is a stray empty row
    and is ignored, so it cannot inflate the dimensions.

    The contents of a ``<template>`` are inert, not part of the table, so no
    tag inside one opens, widens or ends a row.

    As in HTML, a ``rowspan`` ends with its row group (``<thead>`` /
    ``<tbody>`` / ``<tfoot>``) and with its table, however large its value.

    Used only to recover ``num_rows`` / ``num_cols`` when the engine did not
    supply them; the ``<thead>`` header itself is preserved verbatim by
    :func:`extract_thead_html`, not reconstructed here.
    """

    # As in ``_TopLevelTheadFinder``: HTMLParser's raw-text list omits the
    # RCDATA elements, so a literal ``<tbody>`` inside them would end the row.
    CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + _RCDATA_ELEMENTS

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # Width (cells owned or carried into it) for each counted top-level
        # ``<tr>``.
        self.row_col_counts: list[int] = []
        self._table_depth = 0
        self._template_depth = 0
        self._row_table_depth: int | None = None
        self._row_col_count = 0
        # Rows opened so far; the open row is the last.
        self._row_index = 0
        # Width that cells of earlier rows carry into the next one, and the
        # width that stops being carried at each row index. Kept as totals:
        # the cost must grow neither with a ``rowspan`` value nor with the
        # number of cells that span at once.
        self._carry_width = 0
        self._carry_ends: dict[int, int] = {}
        self._row_carry = 0
        # ``(rowspan, colspan)`` of the open row's own spanning cells.
        self._row_spans: list[tuple[int, int]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "template":
            self._template_depth += 1
            return
        if self._template_depth:
            return
        if tag == "table":
            self._table_depth += 1
            return
        if tag in _ROW_GROUP_TAGS:
            # The end tag of the previous group may have been omitted.
            self._end_row_group()
            return
        if tag == "tr":
            if (
                self._row_table_depth is not None
                and self._row_table_depth != self._table_depth
            ):
                return
            self._finish_row()
            self._row_table_depth = self._table_depth
            self._row_index += 1
            self._carry_width -= self._carry_ends.pop(self._row_index, 0)
            self._row_carry = self._carry_width
            return
        if tag in {"td", "th"} and self._row_table_depth == self._table_depth:
            # HTML permits cell end tags to be omitted before the next cell.
            colspan = _cell_span(attrs, "colspan")
            self._row_col_count += colspan
            rowspan = _cell_span(attrs, "rowspan")
            if rowspan > 1:
                self._row_spans.append((rowspan, colspan))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "template":
            self._template_depth = max(0, self._template_depth - 1)
            return
        if self._template_depth:
            return
        if tag == "table":
            if self._row_table_depth == self._table_depth:
                self._finish_row()
            if self._row_table_depth is None:
                self._drop_spans()
            self._table_depth = max(0, self._table_depth - 1)
        elif tag in _ROW_GROUP_TAGS:
            self._end_row_group()
        elif tag == "tr" and self._row_table_depth == self._table_depth:
            self._finish_row()

    def close(self) -> None:
        super().close()
        self._finish_row()

    def _end_row_group(self) -> None:
        """Close the open row and drop every span: none outlives its group.

        A row group tag of a nested table, met while a row of the containing
        table is open, ends nothing here.
        """
        if self._row_table_depth is None:
            self._drop_spans()
        elif self._row_table_depth == self._table_depth:
            self._finish_row()
            self._drop_spans()

    def _drop_spans(self) -> None:
        self._carry_width = 0
        self._carry_ends.clear()

    def _finish_row(self) -> None:
        if self._row_table_depth is None:
            return
        width = self._row_col_count + self._row_carry
        if width > 0:
            self.row_col_counts.append(width)
        for rowspan, colspan in self._row_spans:
            # Covers this row and the next ``rowspan - 1``.
            self._carry_width += colspan
            end = self._row_index + rowspan
            self._carry_ends[end] = self._carry_ends.get(end, 0) + colspan
        self._row_col_count = 0
        self._row_carry = 0
        self._row_spans = []
        self._row_table_depth = None


def _cell_span(attrs: list[tuple[str, str | None]], name: str) -> int:
    """Read a ``colspan``/``rowspan`` attribute as an int ``>= 1`` (default 1)."""
    for key, value in attrs:
        if key.lower() != name:
            continue
        try:
            return max(int(value or "1"), 1)
        except ValueError:
            return 1
    return 1


def extract_html_table_info(html: str) -> HTMLTableInfo:
    parser = _HTMLTableInfoParser()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception as exc:  # pragma: no cover - HTMLParser is forgiving.
        logger.debug("[html_table] failed to parse table HTML: %s", exc)
        return HTMLTableInfo()
    return HTMLTableInfo(
        num_rows=len(parser.row_col_counts),
        num_cols=max(parser.row_col_counts, default=0),
    )


def extract_thead_html(html: str) -> str | None:
    """Return the first top-level ``<thead …>…</thead>`` substring verbatim.

    The raw markup is kept so merged-cell semantics (``rowspan`` / ``colspan``)
    survive into ``tables.json`` and, later, into every repeated header chunk
    of a split table. Returns ``None`` when the table has no top-level
    ``<thead>`` or the ``<thead>`` carries no visible text (a blank spacer row,
    which would otherwise emit empty ``<th>`` headers). A ``<thead>`` of a
    nested table is never the outer table's header, nor does its
    ``</thead>`` end it. As the HTML standard permits, a ``</thead>`` omitted
    immediately before a sibling ``<tbody>`` / ``<tfoot>`` is implied; the
    returned fragment then gets its closing tag restored.
    """
    stripped = (html or "").strip()
    finder = _TopLevelTheadFinder()
    try:
        finder.feed(stripped)
        finder.close()
    except _TheadScanDone:
        pass
    except Exception as exc:  # pragma: no cover - HTMLParser is forgiving.
        logger.debug("[html_table] failed to scan table HTML for <thead>: %s", exc)
        return None
    if finder.start is None or finder.end is None:
        return None
    start = _pos_to_index(stripped, finder.start)
    end = _pos_to_index(stripped, finder.end)
    if finder.end_implied:
        # The HTML standard lets a ``<thead>`` omit its end tag when a
        # sibling ``<tbody>`` / ``<tfoot>`` immediately follows. ``end``
        # is that sibling's start, so the header ends just before it; the
        # closing tag is restored to keep the stored fragment well formed.
        thead = stripped[start:end].rstrip() + "</thead>"
    else:
        close_gt = stripped.find(">", end)
        if close_gt < 0:
            return None
        thead = stripped[start : close_gt + 1]
    # Blank check: drop a header whose cells hold no non-whitespace text.
    # Use the tokenizer rather than a ``<[^>]+>`` regex so a quoted ``>`` in an
    # attribute does not end the tag early and leak attribute text.
    if not _has_visible_text(thead):
        return None
    return thead


class _VisibleTextParser(HTMLParser):
    """Collect rendered text, resolving character references.

    HTMLParser resolves the references of ordinary text but never those of a
    raw-text element, so the text of an RCDATA element is resolved here. The
    contents of an inert element (``<template>``, ``<script>``, ``<style>``)
    are never rendered, so they are not visible text either.
    """

    # As in ``_TopLevelTheadFinder``: without the RCDATA elements a literal
    # ``<!--`` inside them would open a comment and swallow the cells after it.
    CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + _RCDATA_ELEMENTS

    # Not painted by the browser: template contents are inert, a script is code
    # and a stylesheet is CSS.
    _INERT_ELEMENTS = frozenset({"script", "style", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._in_rcdata = False
        self._inert_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._INERT_ELEMENTS:
            self._inert_depth += 1
            return
        if self._inert_depth:
            return
        self._in_rcdata = tag in _RCDATA_ELEMENTS

    def handle_endtag(self, tag: str) -> None:
        if tag in self._INERT_ELEMENTS:
            self._inert_depth = max(0, self._inert_depth - 1)
            return
        if self._inert_depth:
            return
        self._in_rcdata = False

    def handle_data(self, data: str) -> None:
        if self._inert_depth:
            return
        self.parts.append(unescape(data) if self._in_rcdata else data)


def _has_visible_text(markup: str) -> bool:
    parser = _VisibleTextParser()
    try:
        parser.feed(markup)
        parser.close()
    except Exception as exc:  # pragma: no cover - HTMLParser is forgiving.
        logger.debug("[html_table] failed to read header text: %s", exc)
        return False
    return bool("".join(parser.parts).strip())


class _TheadScanDone(Exception):
    """Stops :class:`_TopLevelTheadFinder` once the answer is known."""


class _TopLevelTheadFinder(HTMLParser):
    """Record where the first top-level ``<thead>`` starts and ends.

    Tokenization (quoted attributes, comments, raw-text elements) is left to
    the standard library, as in the markdown extractor's
    ``_HTMLTableBoundaryFinder``; this class only tracks ``<table>`` depth.
    The top level is the depth of the first table or table-section tag, so an
    unwrapped fragment (``<thead>…`` with no ``<table>``) works too. The
    contents of a ``<template>`` are inert, not part of the table, so no tag
    inside one starts or ends anything.
    """

    # As in ``_HTMLTableBoundaryFinder``: HTMLParser's raw-text list omits the
    # RCDATA elements, so a literal ``<table>`` inside them would count.
    CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + (
        "textarea",
        "title",
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._depth = 0
        self._top_depth: int | None = None
        self._template_depth = 0
        # ``getpos()`` (line, column) of the ``<thead`` / ``</thead`` tokens.
        self.start: tuple[int, int] | None = None
        self.end: tuple[int, int] | None = None
        # True when ``end`` is the start of the sibling that implies the
        # ``</thead>`` (no literal closing tag was present).
        self.end_implied = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "template":
            self._template_depth += 1
        elif self._template_depth:
            return
        elif tag == "table":
            if self._top_depth is None:
                self._top_depth = self._depth + 1
            self._depth += 1
        elif tag in {"thead", "tbody", "tfoot", "tr"}:
            if self._top_depth is None:
                self._top_depth = self._depth
            if tag == "thead" and self.start is None and self._at_top():
                self.start = self.getpos()
            elif (
                tag in {"tbody", "tfoot"}
                and self.start is not None
                and self.end is None
                and self._at_top()
            ):
                # A thead end tag may be omitted before a sibling tbody/tfoot.
                self.end = self.getpos()
                self.end_implied = True
                raise _TheadScanDone

    def handle_endtag(self, tag: str) -> None:
        if tag == "template":
            self._template_depth = max(0, self._template_depth - 1)
        elif self._template_depth:
            return
        elif tag == "table":
            self._depth = max(0, self._depth - 1)
            if (
                self.start is not None
                and self._top_depth is not None
                and self._depth < self._top_depth
            ):
                # The outer table ended inside its own, never closed, header.
                raise _TheadScanDone
        elif tag == "thead" and self.start is not None and self._at_top():
            self.end = self.getpos()
            raise _TheadScanDone

    def _at_top(self) -> bool:
        return self._depth == self._top_depth


def _pos_to_index(text: str, pos: tuple[int, int]) -> int:
    """Convert an ``HTMLParser.getpos()`` (1-based line, column) into an
    index of ``text``; HTMLParser counts lines by ``\\n`` only."""
    line, column = pos
    index = 0
    for _ in range(line - 1):
        index = text.index("\n", index) + 1
    return index + column


def looks_like_html_table_payload(body: str) -> bool:
    lower = (body or "").lstrip().lower()
    return any(
        starts_with_html_tag(lower, tag)
        for tag in ("table", "thead", "tbody", "tfoot", "tr", "html", "body")
    )


def unwrap_html_table(payload: str) -> str:
    """Strip a ``<html>/<body>`` document wrapper that a table model
    sometimes emits, returning the outermost ``<table…>…</table>`` span. Keeps
    a single clean ``<table>`` so the writer does not nest tables and the
    non-greedy ``TABLE_TAG_RE`` is not truncated at an inner ``</table>``.
    Falls back to the stripped payload when no ``<table>`` element exists.

    Bounds come from the HTML tokenizer, so a ``<table`` inside an HTML
    comment, a CDATA section, a ``<template>``, an attribute value or script
    text is never a boundary. When the tokenizer finds no complete table, or
    leaves one open (an unterminated ``<!--`` swallowing a ``</table>``, or
    ``a<b <table>`` reading ``<table`` as an attribute of ``<b``), the
    bounds fall back to a
    character search, so such input slices exactly as before tokenizing.
    Accepted residue: that fallback still takes a ``<table`` / ``</table>``
    inside a comment as a boundary."""
    stripped = (payload or "").strip()
    bounds = _table_bounds(stripped)
    if bounds is None:
        return stripped
    start, _, end = bounds
    return stripped[start:end]


class _TableTagParser(HTMLParser):
    """The first ``<table`` start and the last ``</table>`` end of a payload.

    Tokenizing tells a tag from the same characters inside a comment, an
    attribute value or script text. As in ``_TopLevelTheadFinder``, the
    contents of a ``<template>`` are inert, so no tag inside one counts.
    ``open_tables`` counts the tables still open where the input ends: with
    none open, the last end tag closes the outermost table, while one left
    open (a nested table's end followed by an unterminated ``<!--``) means
    the last end tag may be a nested one.
    """

    # As in ``_TopLevelTheadFinder``: HTMLParser's raw-text list omits the
    # RCDATA elements, so a literal ``<!--`` inside them would open a comment.
    CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + _RCDATA_ELEMENTS

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._template_depth = 0
        self.open_tables = 0
        # ``getpos()`` of the tags, converted once after parsing.
        self.first_start: tuple[int, int] | None = None
        self.last_end: tuple[int, int] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "template":
            self._template_depth += 1
        elif tag == "table" and not self._template_depth:
            self.open_tables += 1
            if self.first_start is None:
                self.first_start = self.getpos()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # A self-closing table opens nothing; as a slice start it is still
        # the tag a character search would have found. A self-closing
        # ``<template/>`` opens nothing either.
        if tag == "table" and not self._template_depth and self.first_start is None:
            self.first_start = self.getpos()

    def handle_endtag(self, tag: str) -> None:
        if tag == "template":
            self._template_depth = max(0, self._template_depth - 1)
        elif tag == "table" and not self._template_depth:
            self.open_tables = max(0, self.open_tables - 1)
            self.last_end = self.getpos()


def _table_bounds(text: str) -> tuple[int, int, int] | None:
    """``(start, close_start, end)`` of the outermost table in ``text``.

    ``start`` is the ``<`` of the first ``<table`` start tag, ``close_start``
    the ``<`` of the last ``</table>`` end tag, and ``end`` the index just past
    that tag's ``>``. When the tokenizer sees no complete table, or a table
    is still open where the input ends, the result of
    :func:`_search_table_bounds` instead. ``None`` when either tag is missing
    or they are out of order.
    """
    parser = _TableTagParser()
    try:
        parser.feed(text)
        parser.close()
    except Exception as exc:  # pragma: no cover - HTMLParser is forgiving.
        logger.debug("[html_table] failed to scan table HTML for bounds: %s", exc)
        return _search_table_bounds(text)
    if parser.first_start is None or parser.last_end is None or parser.open_tables:
        return _search_table_bounds(text)
    start = _pos_to_index(text, parser.first_start)
    close_start = _pos_to_index(text, parser.last_end)
    if close_start < start:
        return None
    close_end = text.find(">", close_start)
    if close_end < 0:
        return None
    return start, close_start, close_end + 1


def _search_table_bounds(text: str) -> tuple[int, int, int] | None:
    """:func:`_table_bounds` by character search: the first ``<table`` start
    tag and the last literal ``</table>``, comments and all."""
    lower = text.translate(_ASCII_LOWER)
    start = find_html_tag(lower, "table")
    close_start = lower.rfind("</table>")
    if start < 0 or close_start < start:
        return None
    return start, close_start, close_start + len("</table>")


def find_html_tag(lower: str, tag: str) -> int:
    """First index of a real ``<tag`` start tag (not e.g. ``<tablefoo`` for
    ``tag="table"``). ``lower`` must already be ASCII-lowercased with
    ``_ASCII_LOWER``, not ``str.lower()``, whenever the returned index is used
    to slice the original markup. Returns -1 when none is present."""
    needle = f"<{tag}"
    idx = 0
    while True:
        idx = lower.find(needle, idx)
        if idx < 0:
            return -1
        nxt = idx + len(needle)
        if nxt >= len(lower) or lower[nxt] in {" ", "\t", "\r", "\n", ">", "/"}:
            return idx
        idx = nxt


def starts_with_html_tag(lower: str, tag: str) -> bool:
    prefix = f"<{tag}"
    if not lower.startswith(prefix):
        return False
    if len(lower) == len(prefix):
        return True
    return lower[len(prefix)] in {" ", "\t", "\r", "\n", ">", "/"}


def html_table_inner_body(html: str) -> str:
    stripped = (html or "").strip()
    lower = stripped.translate(_ASCII_LOWER)
    if not starts_with_html_tag(lower, "table"):
        return stripped
    open_end = _open_tag_end(stripped)
    bounds = _table_bounds(stripped)
    if open_end < 0 or bounds is None or bounds[1] <= open_end:
        return stripped
    return stripped[open_end + 1 : bounds[1]].strip()


def _open_tag_end(html: str) -> int:
    """Index of the ``>`` closing the leading tag, skipping quoted attribute
    values so a ``>`` inside an attribute (e.g. ``<table data-x="a>b">``) does
    not terminate the tag early. Returns -1 when no closing ``>`` is found."""
    quote: str | None = None
    for idx, ch in enumerate(html):
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in {'"', "'"}:
            quote = ch
        elif ch == ">":
            return idx
    return -1


__all__ = [
    "HTMLTableInfo",
    "extract_html_table_info",
    "extract_thead_html",
    "looks_like_html_table_payload",
    "unwrap_html_table",
    "find_html_tag",
    "starts_with_html_tag",
    "html_table_inner_body",
]
