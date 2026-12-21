"""Shared helpers for parsing and re-emitting ``<table>`` markup.

These primitives are used by the paragraph-semantic chunker (TableRowSplit
oversized-table re-split) and by the native multimodal surrounding-context
extractor.  Both call sites need to:

* recognise a post-rewrite ``<table id="…" format="…">…</table>`` tag,
* decide whether the body is JSON or HTML,
* enumerate row-level units (JSON list items or HTML ``<tr>`` rows along
  with their ``<thead>`` / ``<tbody>`` / ``<tfoot>`` wrappers), and
* re-serialise a subset of rows while preserving the structural wrappers.

Keeping the regexes and helpers in one place avoids subtle drift when
either consumer evolves.
"""

from __future__ import annotations

import html as _html
import json
import re
from bisect import bisect_right
from typing import Any

# Strict regex for a post-rewrite table tag emitted by the sidecar
# writer (``lightrag.sidecar.writer``):
#   <table id="tb-…" format="json"[ caption="…"]>{rows_json}</table>
# blocks.jsonl invariants guarantee the tag has no embedded newlines.
#
# The body is matched non-greedily, as it is by every other reader of the tag,
# so a body must never hold the text ``</table>``. A JSON body keeps that
# promise through ``dumps_json_table_body`` below; write one no other way.
TABLE_TAG_RE = re.compile(
    r"<table\s+(?P<attrs>[^>]*)>(?P<body>.*?)</table>",
    re.DOTALL,
)

# The closing tag as it may appear inside a JSON body. Case-insensitive
# because some readers match the tag that way.
_CLOSING_TABLE_TAG_RE = re.compile(r"<(/table>)", re.IGNORECASE)

# Format detection regex inside the attrs string, e.g. format="json".
# Reject lookalikes such as data-format="json" or gridformat="json" (mirror _TABLE_ID_RE).
_TABLE_FORMAT_RE = re.compile(r"""(?<![\w-])format\s*=\s*["'](?P<fmt>[^"']+)["']""")

# ``id`` attribute extractor inside the attrs string, e.g. id="tb-…". Used to
# trace a (possibly row-split) ``<table>`` fragment back to its tables.json
# entry so consumers can recover per-table metadata (e.g. the repeating header).
# The negative lookbehind rejects ``id`` that is only the tail of another
# attribute name — both word-char prefixes (``grid``, ``valid``) and
# hyphen-joined ones (``data-id``) — so only a standalone ``id`` attribute hits.
_TABLE_ID_RE = re.compile(r"""(?<![\w-])id\s*=\s*["'](?P<id>[^"']+)["']""")

# HTML <tr>...</tr> row extractor.  Standard HTML disallows nested <tr>,
# so a non-greedy match is sufficient for well-formed input.
HTML_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.DOTALL | re.IGNORECASE)

# Combined scanner for row-grouping wrappers and rows themselves.  Used
# to attribute each <tr> to its surrounding <thead>/<tbody>/<tfoot> so
# the wrapper can be reconstructed around chunk boundaries instead of
# being silently dropped during row-level table splitting.
HTML_ROW_PARTS_RE = re.compile(
    r"(?P<wrap></?(?:thead|tbody|tfoot)\b[^>]*>)" r"|(?P<tr><tr\b[^>]*>.*?</tr>)",
    re.DOTALL | re.IGNORECASE,
)

# A nested table breaks both non-greedy patterns: ``TABLE_TAG_RE`` ends the
# outer body at the inner ``</table>`` (losing every row after it), and the
# row pattern pairs an outer ``<tr>`` with an inner ``</tr>``.  A body cut by
# ``TABLE_TAG_RE`` still holds the inner ``<table`` start tag, so
# ``split_html_rows`` returns ``None`` on it and its callers fall back to
# the whole original text instead of serializing truncated rows.
_HTML_NESTED_TABLE_RE = re.compile(r"<table\b", re.IGNORECASE)

# Where a tag may start in what follows the last complete row: a ``<tr>``
# start tag, a row-group tag or a comment. Only the opening is matched here;
# ``_tail_tags`` finds each closing ``>`` with ``str.find``.
_HTML_TAIL_TAG_OPEN_RE = re.compile(
    r"<(?:(?P<tr>tr)\b|/?(?:thead|tbody|tfoot)\b|(?P<comment>!--))", re.IGNORECASE
)
HTML_WRAPPER_TAG_RE = re.compile(
    r"<(?P<slash>/?)(?P<name>thead|tbody|tfoot)\b", re.IGNORECASE
)

# The start tags ``HTML_ROW_PARTS_RE`` opens with, and the row end tag on its
# own, spelled as there. ``split_html_rows`` pairs them itself, skipping
# comments: a search for the whole row from inside a comment would run to a
# ``</tr>`` far beyond it, once per comment, which is quadratic.
_HTML_ROW_START_RE = re.compile(
    r"(?P<wrap></?(?:thead|tbody|tfoot)\b[^>]*>)|(?P<tr><tr\b[^>]*>)",
    re.IGNORECASE,
)
_HTML_TR_END_RE = re.compile(r"</tr>", re.IGNORECASE)


def escape_json_table_body(body: str) -> str:
    """Make serialized JSON safe to use as the body of a ``<table>`` tag.

    Writes each ``</table>`` (any case) as ``<\\/table>``. In valid JSON that
    text can only occur inside a string, where ``\\/`` decodes back to ``/``,
    so ``json.loads`` returns the same value. Idempotent.

    Escape nothing else. Cells routinely hold balanced inner markup
    (``<sup>…</sup>``, ``<equation>…</equation>``) that other scanners pair up
    across the whole chunk; rewriting those closers would leave the openers
    to pair with a later, real tag.
    """
    return _CLOSING_TABLE_TAG_RE.sub(r"<\\\1", body)


def dumps_json_table_body(rows: Any) -> str:
    """Serialize ``rows`` as the body of a ``<table format="json">`` tag.

    Use this for every JSON body that is placed inside a ``<table>`` tag, and
    for measuring one: a bare ``json.dumps`` leaves a cell holding the text
    ``</table>`` as is, and that ends the tag early for every reader (see
    ``TABLE_TAG_RE``). Read the body back with ``json.loads`` as usual. Rows
    without that text are encoded exactly as ``json.dumps`` encodes them.
    """
    return escape_json_table_body(json.dumps(rows, ensure_ascii=False))


def detect_table_format(attrs: str, body: str) -> str | None:
    """Return ``"json"``, ``"html"`` or ``None`` for a parsed ``<table>`` tag.

    Prefers an explicit ``format="…"`` attribute.  When silent, sniffs
    the body: a leading ``[`` / ``{`` (after whitespace) implies JSON;
    the presence of any ``<tr`` tag implies HTML.  Anything else is
    unknown and the caller should fall back to character splitting.
    """
    match = _TABLE_FORMAT_RE.search(attrs or "")
    if match:
        fmt = match.group("fmt").strip().lower()
        if fmt in {"json", "html"}:
            return fmt
        return None
    stripped = (body or "").lstrip()
    if stripped.startswith(("[", "{")):
        return "json"
    if "<tr" in stripped.lower():
        return "html"
    return None


def header_grid_to_thead_html(grid: list[list[str]]) -> str:
    """Render a header grid (a 2-D string array) as an HTML ``<thead>``.

    Each row becomes a ``<tr>`` of HTML-escaped ``<th>`` cells inside a single
    ``<thead>``. Used by the sidecar writer to serialise an HTML table whose
    recovered header is only available as a grid (e.g. a docx HTML-fallback
    table) — note this cannot reconstruct ``rowspan``/``colspan`` that the grid
    already flattened. Returns ``""`` when no usable row is present.
    """
    trs: list[str] = []
    for row in grid:
        if not isinstance(row, list):
            continue
        cells = "".join(f"<th>{_html.escape(str(cell))}</th>" for cell in row)
        trs.append(f"<tr>{cells}</tr>")
    return f"<thead>{''.join(trs)}</thead>" if trs else ""


def extract_table_id(attrs: str) -> str | None:
    """Return the ``id`` attribute value from a ``<table>`` attrs string.

    ``None`` when the attrs carry no ``id`` (e.g. a header already stripped of
    identifiers, or a malformed tag).
    """
    match = _TABLE_ID_RE.search(attrs or "")
    if match:
        return match.group("id").strip() or None
    return None


def parse_table_tag(text: str) -> tuple[str, list[Any]] | None:
    """Parse a JSON ``<table …>{rows_json}</table>``.

    Returns ``(attrs_str, rows)`` or ``None`` if the tag is malformed
    (does not match ``TABLE_TAG_RE``, body is not JSON, or body decodes
    to something other than a list).
    """
    match = TABLE_TAG_RE.match((text or "").strip())
    if not match:
        return None
    body = match.group("body")
    try:
        rows = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(rows, list):
        return None
    return match.group("attrs"), rows


def _wrapper_after(current: str, tag_text: str) -> str:
    """Return the open row-group name once ``tag_text`` has been read."""
    tag = HTML_WRAPPER_TAG_RE.match(tag_text)
    if tag is None:
        return current
    name = tag.group("name").lower()
    if tag.group("slash") != "/":
        return name
    return "" if current == name else current


def _tail_tags(body: str, start: int):
    """Yield ``(kind, start, end)`` for each tag of ``body[start:]``, in order.

    ``kind`` is ``"tr"`` for a row start tag and ``"wrap"`` for a row-group
    tag, each ending at the first ``>`` as in ``HTML_ROW_PARTS_RE``, or
    ``"comment"`` for a whole ``<!-- ... -->``, inside which no tag is read.
    A comment with no end is text.
    Linear: a search that finds no closer is never repeated.
    """
    pos = start
    comments_end = True
    while (match := _HTML_TAIL_TAG_OPEN_RE.search(body, pos)) is not None:
        if match.group("comment") is not None:
            end = body.find("-->", match.end()) if comments_end else -1
            if end < 0:
                comments_end = False
                pos = match.end()
                continue
            yield "comment", match.start(), end + 3
            pos = end + 3
            continue
        end = body.find(">", match.end())
        if end < 0:
            return
        yield ("tr" if match.group("tr") else "wrap"), match.start(), end + 1
        pos = end + 1


# Inside a tag: the ``>`` that may end it, or the ``=`` that may open a
# quoted attribute value.
_TAG_END_OR_VALUE_RE = re.compile(r"[>=]")
_SPACES_RE = re.compile(r"\s*")


def _tag_end(body: str, lt: int) -> int:
    """Return the index of the ``>`` ending the tag at ``lt``, or ``-1``.

    A ``>`` inside a quoted attribute value does not end the tag, so a
    ``<!--`` after it in the same value is not read as a comment. A value
    whose quote never closes holds the rest of the body: ``-1``.
    """
    pos = lt + 1
    while (match := _TAG_END_OR_VALUE_RE.search(body, pos)) is not None:
        if match.group() == ">":
            return match.start()
        pos = _SPACES_RE.match(body, match.end()).end()
        quote = body[pos : pos + 1]
        if quote in ("'", '"'):
            close = body.find(quote, pos + 1)
            if close < 0:
                return -1
            pos = close + 1
    return -1


def _comment_spans(body: str) -> list[tuple[int, int]]:
    """Return the ``(start, end)`` span of each HTML comment in ``body``.

    A ``<!--`` inside a tag (an attribute value, quoted or not) opens no
    comment, and a comment with no ``-->`` is text. Spans are in order and
    do not overlap. A quote opens a value only right after ``=``, as in
    HTML; a misread tag end can still put a later value's ``<!--`` outside
    the tag, so keep tag ends exactly as ``_tag_end`` finds them.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    while (lt := body.find("<", pos)) >= 0:
        if body.startswith("<!--", lt):
            end = body.find("-->", lt + 4)
            if end < 0:
                break
            spans.append((lt, end + 3))
            pos = end + 3
            continue
        nxt = body[lt + 1 : lt + 2]
        if nxt.isalpha() or nxt in "/!?":
            gt = _tag_end(body, lt)
            if gt < 0:
                break
            pos = gt + 1
            continue
        pos = lt + 1
    return spans


def _comment_span_at(
    spans: list[tuple[int, int]], starts: list[int], pos: int
) -> tuple[int, int] | None:
    """Return the comment span holding ``pos``, or ``None``."""
    idx = bisect_right(starts, pos) - 1
    if idx >= 0 and pos < spans[idx][1]:
        return spans[idx]
    return None


def _tr_end_outside_comments(
    body: str, spans: list[tuple[int, int]], starts: list[int], pos: int
) -> int | None:
    """Return the end of the first ``</tr>`` at or after ``pos`` that no
    comment holds, or ``None`` when there is none."""
    while (match := _HTML_TR_END_RE.search(body, pos)) is not None:
        span = _comment_span_at(spans, starts, match.start())
        if span is None:
            return match.end()
        pos = span[1]
    return None


def split_html_rows(body: str) -> list[tuple[str, str]] | None:
    """Extract ``<tr>...</tr>`` rows tagged with their wrapper context.

    Returns a list of ``(wrapper_name, tr_str)`` tuples where
    ``wrapper_name`` is ``"thead"`` / ``"tbody"`` / ``"tfoot"`` (lower-
    cased) for rows that sit inside the corresponding wrapper, or ``""``
    for rows outside any of those wrappers.  ``None`` signals "no row
    found" so the caller falls through to character splitting.

    A row normally ends at its ``</tr>``.  Rows after the last ``</tr>`` of
    the body (a table whose final end tag is omitted, or whose markup was
    cut short) are kept too, without a ``</tr>`` in ``tr_str``: each runs to
    the next ``<tr>`` outside a comment or to the end of the body, less the
    row-group tags and whitespace it ends with.  Nothing else is cut from
    such a row, so a comment, or text after a row-group tag, stays in it;
    row-group tags followed only by comments still open or close the group
    for the rows after them.  An end
    tag omitted *before* a later ``</tr>`` is not recovered: those rows
    come back as one.

    Whitespace, captions, comments, ``<colgroup>`` and any other text
    outside the recognised row-wrappers is dropped — this is a regex
    extractor, not a full DOM parser.  Markup inside a comment is not
    read as rows or wrappers: a commented-out row stays dropped, a
    commented wrapper tag switches nothing, and a row ends at its first
    ``</tr>`` outside a comment.  Wrapper attributes (e.g.
    ``<thead class="…">``) are also dropped on re-emission; chunked
    output uses bare wrapper tags.

    A body containing a nested ``<table>`` returns ``None``: rows cut at an
    inner ``</tr>`` or ``</table>`` would silently drop the text after the
    inner table.  Callers treat ``None`` as "no safe row boundary" and work
    on the original table text instead (the paragraph-semantic chunker
    character-splits it).  The check must run on whatever body
    ``TABLE_TAG_RE`` returned, which for a nested table is already cut at
    the inner ``</table>``.
    """
    body = body or ""
    comments = _comment_spans(body)
    comment_starts = [start for start, _ in comments]
    if any(
        _comment_span_at(comments, comment_starts, match.start()) is None
        for match in _HTML_NESTED_TABLE_RE.finditer(body)
    ):
        return None
    rows: list[tuple[str, str]] = []
    current_wrapper = ""
    # Where the last complete row ended, and the row group open at that point.
    tail_start = 0
    tail_wrapper = ""
    pos = 0
    while (match := _HTML_ROW_START_RE.search(body, pos)) is not None:
        span = _comment_span_at(comments, comment_starts, match.start())
        if span is not None:
            pos = span[1]
            continue
        wrap = match.group("wrap")
        if wrap is not None:
            current_wrapper = _wrapper_after(current_wrapper, wrap)
            pos = match.end()
            continue
        # A row runs to its first ``</tr>`` outside a comment; with none left,
        # it and every row after it belong to the tail scan below.
        end = _tr_end_outside_comments(body, comments, comment_starts, match.end())
        if end is None:
            break
        rows.append((current_wrapper, body[match.start() : end]))
        tail_start = end
        tail_wrapper = current_wrapper
        pos = end

    # No ``<tr>`` start tag in the tail is followed by a ``</tr>``, or the
    # scan above would have taken it as a complete row.
    current_wrapper = tail_wrapper
    open_row: int | None = None
    # Two runs the open row may end with, each put back inside the row by
    # text after it. ``cut``: row-group tags and whitespace, removed from the
    # row. Nothing else is ever removed, so no cut can take cell text, however
    # a tag or a comment was misread. ``trail``: the same plus comments; its
    # row-group tags set the wrapper of the rows that follow.
    cut_start: int | None = None
    cut_end = 0
    trail_start: int | None = None
    trail_end = 0
    trail_wraps: list[str] = []

    def close_row(end: int) -> None:
        nonlocal current_wrapper
        cut = cut_start is not None and not body[cut_end:end].strip()
        row_end = cut_start if cut else end
        rows.append((current_wrapper, body[open_row:row_end].rstrip()))
        if trail_start is not None and not body[trail_end:end].strip():
            for wrap in trail_wraps:
                current_wrapper = _wrapper_after(current_wrapper, wrap)

    for kind, start, end in _tail_tags(body, tail_start):
        if kind == "tr":
            if open_row is not None:
                close_row(start)
            open_row = start
            cut_start = trail_start = None
        elif open_row is None:
            if kind == "wrap":
                current_wrapper = _wrapper_after(current_wrapper, body[start:end])
        else:
            if trail_start is None or body[trail_end:start].strip():
                trail_start = start
                trail_wraps = []
            trail_end = end
            if kind == "wrap":
                trail_wraps.append(body[start:end])
                if cut_start is None or body[cut_end:start].strip():
                    cut_start = start
                cut_end = end
    if open_row is not None:
        close_row(len(body))
    if not rows:
        return None
    return rows


def serialize_html_rows(rows: list[tuple[str, str]]) -> str:
    """Re-emit ``(wrapper, tr)`` rows grouped under their original
    ``<thead>`` / ``<tbody>`` / ``<tfoot>`` wrappers.

    Consecutive rows sharing the same wrapper name collapse into a
    single wrapper block; transitions emit a closing tag for the
    previous wrapper and an opening tag for the next.  Rows tagged with
    ``""`` (no wrapper) emit bare ``<tr>...</tr>``.
    """
    parts: list[str] = []
    current_wrapper = ""
    for wrapper, tr in rows:
        if wrapper != current_wrapper:
            if current_wrapper:
                parts.append(f"</{current_wrapper}>")
            if wrapper:
                parts.append(f"<{wrapper}>")
            current_wrapper = wrapper
        parts.append(tr)
    if current_wrapper:
        parts.append(f"</{current_wrapper}>")
    return "".join(parts)
