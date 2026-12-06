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

import re
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from string import ascii_lowercase, ascii_uppercase

from lightrag.utils import logger

# HTML tag names are ASCII case-insensitive. Unicode lowercasing can expand
# characters such as U+0130, invalidating offsets into the original markup.
_ASCII_LOWER = str.maketrans(ascii_uppercase, ascii_lowercase)


@dataclass
class HTMLTableInfo:
    num_rows: int = 0
    num_cols: int = 0


class _HTMLTableInfoParser(HTMLParser):
    """Count ``<tr>`` rows and their (colspan-aware) column widths.

    Cell and row end tags may be omitted; nested table rows do not contribute
    to the containing table's dimensions.

    Used only to recover ``num_rows`` / ``num_cols`` when the engine did not
    supply them; the ``<thead>`` header itself is preserved verbatim by
    :func:`extract_thead_html`, not reconstructed here.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # ``col_count`` (sum of colspans) for each completed top-level ``<tr>``.
        self.row_col_counts: list[int] = []
        self._table_depth = 0
        self._row_table_depth: int | None = None
        self._row_col_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self._table_depth += 1
            return
        if tag == "tr":
            if (
                self._row_table_depth is not None
                and self._row_table_depth != self._table_depth
            ):
                return
            self._finish_row()
            self._row_table_depth = self._table_depth
            return
        if tag in {"td", "th"} and self._row_table_depth == self._table_depth:
            # HTML permits cell end tags to be omitted before the next cell.
            self._row_col_count += _cell_span(attrs, "colspan")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table":
            if self._row_table_depth == self._table_depth:
                self._finish_row()
            self._table_depth = max(0, self._table_depth - 1)
        elif (
            tag in {"tr", "thead", "tbody", "tfoot"}
            and self._row_table_depth == self._table_depth
        ):
            self._finish_row()

    def close(self) -> None:
        super().close()
        self._finish_row()

    def _finish_row(self) -> None:
        if self._row_col_count > 0:
            self.row_col_counts.append(self._row_col_count)
        self._row_col_count = 0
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
    which would otherwise emit empty ``<th>`` headers).
    """
    stripped = (html or "").strip()
    lower = stripped.translate(_ASCII_LOWER)
    span = _find_top_level_thead_span(stripped, lower)
    if span is None:
        return None
    thead = stripped[span[0] : span[1]]
    # Blank check: drop a header whose cells hold no non-whitespace text.
    if not unescape(re.sub(r"<[^>]+>", "", thead)).strip():
        return None
    return thead


def _find_top_level_thead_span(stripped: str, lower: str) -> tuple[int, int] | None:
    """Locate the byte/char span of the first top-level ``<thead>...</thead>``.

    Tracks nested ``<table>`` depth so a ``<thead>`` or ``</thead>`` inside a
    nested table does not leak into or truncate the outer table's header.
    """
    n = len(lower)
    pos = 0
    table_depth = 0
    top_depth: int | None = None
    thead_start: int | None = None

    while pos < n:
        pos = lower.find("<", pos)
        if pos < 0:
            return None
        if lower.startswith("<!--", pos):
            comment_end = lower.find("-->", pos + 4)
            if comment_end < 0:
                return None
            pos = comment_end + 3
            continue

        cursor = pos + 1
        if cursor >= n:
            return None
        is_closing = lower[cursor] == "/"
        if is_closing:
            cursor += 1
        if cursor >= n or not ("a" <= lower[cursor] <= "z"):
            # A bare '<' (e.g. '1 < 2' inside cell text) is not an HTML tag.
            pos += 1
            continue

        tag_end = _open_tag_end(stripped, pos)
        if tag_end < 0:
            return None

        name_start = cursor
        while cursor < tag_end and (
            "a" <= lower[cursor] <= "z" or "0" <= lower[cursor] <= "9"
        ):
            cursor += 1
        tag = lower[name_start:cursor]

        is_self_closing = (
            not is_closing and tag_end > pos + 1 and stripped[tag_end - 1] == "/"
        )
        # After a tag name, closing tags only accept ASCII whitespace before '>'.
        valid_delim = (
            (
                lower[cursor] in {" ", "\t", "\r", "\n", ">"}
                if is_closing
                else lower[cursor] in {" ", "\t", "\r", "\n", ">", "/"}
            )
            if cursor < tag_end
            else True
        )
        if valid_delim:
            if tag == "table":
                if is_closing:
                    table_depth = max(0, table_depth - 1)
                    if (
                        thead_start is not None
                        and top_depth is not None
                        and table_depth < top_depth
                    ):
                        return None
                elif not is_self_closing:
                    if top_depth is None:
                        top_depth = 1
                    table_depth += 1
            elif tag in {"thead", "tbody", "tfoot", "tr"}:
                if top_depth is None and not is_closing:
                    top_depth = table_depth
                if (
                    tag == "thead"
                    and top_depth is not None
                    and table_depth == top_depth
                ):
                    if not is_closing and not is_self_closing:
                        if thead_start is None:
                            thead_start = pos
                    elif is_closing and thead_start is not None:
                        return (thead_start, tag_end + 1)

        pos = tag_end + 1

    return None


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
    Falls back to the stripped payload when no ``<table>`` element exists."""
    stripped = (payload or "").strip()
    lower = stripped.translate(_ASCII_LOWER)
    start = _find_table_open(lower)
    if start < 0:
        return stripped
    close = lower.rfind("</table>")
    if close < start:
        return stripped
    return stripped[start : close + len("</table>")]


def _find_table_open(lower: str) -> int:
    """First index of a real ``<table`` start tag (not e.g. ``<tablefoo``).
    Returns -1 when none is present."""
    return find_html_tag(lower, "table")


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
    close_start = lower.rfind("</table>")
    if open_end < 0 or close_start <= open_end:
        return stripped
    return stripped[open_end + 1 : close_start].strip()


def _open_tag_end(html: str, start: int = 0) -> int:
    """Index of the ``>`` closing the tag at ``start``, skipping quoted
    attribute values so a ``>`` inside an attribute (e.g. ``<table data-x="a>b">``)
    does not terminate the tag early. Returns -1 when no closing ``>`` is found."""
    quote: str | None = None
    for idx in range(start, len(html)):
        ch = html[idx]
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
