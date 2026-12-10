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

# Where a tag may start in what follows the last complete row: a ``<tr>``
# start tag or a row-group tag, or a comment that hides such tags. Only the opening is matched here;
# ``_tail_tags`` finds each closing ``>`` with ``str.find``.
_HTML_TAIL_TAG_OPEN_RE = re.compile(
    r"<(?:(?P<tr>tr)\b|/?(?:thead|tbody|tfoot)\b|(?P<comment>!--))", re.IGNORECASE
)
HTML_WRAPPER_TAG_RE = re.compile(
    r"<(?P<slash>/?)(?P<name>thead|tbody|tfoot)\b", re.IGNORECASE
)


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
    tag, each ending at the first ``>`` as in ``HTML_ROW_PARTS_RE``. No tag is
    read inside a whole ``<!-- ... -->``; a comment with no end is text.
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
            pos = end + 3
            continue
        end = body.find(">", match.end())
        if end < 0:
            return
        yield ("tr" if match.group("tr") else "wrap"), match.start(), end + 1
        pos = end + 1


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
    such a row, so a comment, or text after a row-group tag, stays in it.  An end
    tag omitted *before* a later ``</tr>`` is not recovered: those rows
    come back as one.

    Whitespace, captions, comments, ``<colgroup>`` and any other text
    outside the recognised row-wrappers is dropped — this is a regex
    extractor, not a full DOM parser.  Wrapper attributes (e.g.
    ``<thead class="…">``) are also dropped on re-emission; chunked
    output uses bare wrapper tags.
    """
    body = body or ""
    rows: list[tuple[str, str]] = []
    current_wrapper = ""
    # Where the last complete row ended, and the row group open at that point.
    tail_start = 0
    tail_wrapper = ""
    for match in HTML_ROW_PARTS_RE.finditer(body):
        wrap = match.group("wrap")
        if wrap is not None:
            current_wrapper = _wrapper_after(current_wrapper, wrap)
        else:
            rows.append((current_wrapper, match.group("tr")))
            tail_start = match.end()
            tail_wrapper = current_wrapper

    # No ``<tr>`` start tag in the tail is followed by a ``</tr>``, or the
    # scan above would have taken it as a complete row.
    current_wrapper = tail_wrapper
    open_row: int | None = None
    # The row-group tags the open row may end with: where that run starts and
    # ends. Text after the run puts it back inside the row. Only such a run
    # and whitespace are ever cut from a row, so no cut can remove cell text,
    # however a tag or a comment was misread.
    run_start: int | None = None
    run_end = 0
    run_wraps: list[str] = []

    def close_row(end: int) -> None:
        nonlocal current_wrapper
        if run_start is not None and not body[run_end:end].strip():
            rows.append((current_wrapper, body[open_row:run_start].rstrip()))
            for wrap in run_wraps:
                current_wrapper = _wrapper_after(current_wrapper, wrap)
        else:
            rows.append((current_wrapper, body[open_row:end].rstrip()))

    for kind, start, end in _tail_tags(body, tail_start):
        if kind == "tr":
            if open_row is not None:
                close_row(start)
            open_row = start
            run_start = None
        elif open_row is None:
            current_wrapper = _wrapper_after(current_wrapper, body[start:end])
        else:
            if run_start is None or body[run_end:start].strip():
                run_start = start
                run_wraps = []
            run_end = end
            run_wraps.append(body[start:end])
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
