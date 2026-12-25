"""Pure markdown → block-list extraction for the native markdown engine.

This is the engine-private counterpart of ``parser/docx/parse_document.py``:
it turns raw markdown text into the same shape the native IR builder consumes
(a list of heading-split block dicts whose ``content`` carries placeholder
markers), plus side tables describing the tables / equations / images those
markers stand for.

Placeholder protocol (two-stage, mirroring the docx parser):

- ``extract_markdown`` embeds **self-closing temporary markers** in block
  ``content`` — ``<mdtable ref="t0"/>`` / ``<mdequation ref="e0"/>`` /
  ``<mddrawing ref="d0"/>`` — and never builds IR objects itself.
- :class:`lightrag.parser.markdown.ir_builder.NativeMarkdownIRBuilder` later
  rewrites each marker into the IR placeholder token (``{{TBL:k}}`` /
  ``{{EQ:k}}`` / ``{{IMG:k}}``) and builds the matching IR item from the side
  tables.

The actual table/equation/image payloads live in side tables keyed by the
marker ref (NOT inside the marker string). This keeps a captured HTML
``<table>`` out of the content stream — so its inner ``</table>`` can never
truncate a naive ``<mdtable>…</mdtable>`` wrapper — and keeps image bytes off
the content string entirely.

Supported subset (NOT full CommonMark/GFM, by design — see the parser plan):
ATX headings, simple pipe tables (with a header row), block-level ``$$`` math,
inline ``![alt](src)`` images, HTML ``<table>`` blocks, and CommonMark
raw-text HTML blocks (types 1–5: ``pre``/``script``/``style``/``textarea``,
comments, processing instructions, declarations and CDATA; their image syntax
stays literal). An image destination's CommonMark backslash escapes and HTML
character references are decoded before it is resolved. Other raw HTML tags
keep existing extraction. Escaped pipes (``\\|``) inside a table cell
are unescaped into cell text. An escaped
``\\![`` and an image inside a single-line inline code span stay literal
text, and so do a block equation, a pipe/HTML table and an image on a line
CommonMark reads as indented code (see ``_indented_code_lines``).
Reference-style images, nested tables,
setext headings and list/quote-nested structures are left as verbatim text
rather than misrecognised. An ATX heading may be indented by up to three spaces, except
while a list may be open: there an indented ``#`` line stays text. A YAML
front matter block at the top of the file stays verbatim text in the preface:
see ``_front_matter_length``.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Protocol

from markdown_it import MarkdownIt
from markdown_it.common.utils import unescapeAll
from markdown_it.token import Token

from lightrag.parser._html_table import starts_with_html_tag
from lightrag.parser._markdown import render_heading_line

PREFACE_HEADING = "Preface/Uncategorized"

# --- placeholder marker protocol (shared with the IR builder) --------------
_TABLE_MARKER = '<mdtable ref="{ref}"/>'
_EQUATION_MARKER = '<mdequation ref="{ref}"/>'
_DRAWING_MARKER = '<mddrawing ref="{ref}"/>'

TABLE_MARKER_RE = re.compile(r'<mdtable ref="([^"]+)"/>')
EQUATION_MARKER_RE = re.compile(r'<mdequation ref="([^"]+)"/>')
DRAWING_MARKER_RE = re.compile(r'<mddrawing ref="([^"]+)"/>')

# --- markdown token patterns ----------------------------------------------
# Every pattern below runs on untrusted lines of unbounded length, so each must
# match in linear time: never put two quantifiers that can match the same
# character side by side (``.*?\s*$``, ``\s*\|?\s*``), and never let a search
# restart inside a run it has already scanned. A quadratic pattern here holds
# the GIL for the whole match and freezes the event loop with it. Possessive
# quantifiers (``*+``, ``++``) and atomic groups need Python 3.11, which is the
# supported floor.
#
# An ATX heading. As in CommonMark, up to three spaces may precede the opening
# ``#`` run; four (or a tab) make an indented code line, which stays text.
# The ``#`` run ends at whitespace or at the end of the line, so a bare ``#`` is
# an empty heading while ``#topic`` stays text. Group 2 is the text with
# surrounding whitespace dropped: it ends at the last non-space character, found
# by one backtrack of ``.*``.
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:\s+|$)((?:.*\S)?)\s*$")
# Trailing closing-hash run of an ATX heading (``## Foo ##`` → ``Foo``); a
# title that is only such a run (``# ###``) leaves an empty heading. The
# lookbehind starts a match only at the first space of a run, so a long run
# that is not followed by ``#`` is scanned once rather than once per position.
_HEADING_TRAILING_HASHES_RE = re.compile(r"(?:^|(?<!\s)\s++)#++\s*+$")
# A fence opener or closer, with its leading whitespace in group 1. As in
# CommonMark, the info string after a backtick run may not contain a backtick: a
# line holding only an inline code span such as ```pip install x``` is text, not
# a fence that swallows the rest of the file. Which indents open and close a
# fence is decided in ``extract_markdown``: see ``_FENCE_MAX_INDENT``.
_FENCE_RE = re.compile(r"^(\s*)(`{3,}(?=[^`]*$)|~{3,})(.*)$")
# A GFM delimiter row: one or more ``---`` cells with optional ``:`` alignment.
# Every quantifier is possessive: adjacent tokens never share a character, so
# giving one back can never help, and a whitespace-only line fails at once.
_DELIMITER_ROW_RE = re.compile(
    r"^\s*+\|?+\s*+:?+-++:?+\s*+(?:\|\s*+:?+-++:?+\s*+)*+\|?+\s*+$"
)
# A single delimiter cell (after splitting on ``|``): ``---`` with optional
# ``:`` alignment markers, nothing else.
_DELIMITER_CELL_RE = re.compile(r"^:?-+:?$")
# A list item marker (``-``, ``+``, ``*``, ``1.`` or ``1)``) at most three
# columns deep, followed by a space, a tab or the end of the line.
_LIST_ITEM_RE = re.compile(r"^ {0,3}(?:[-+*]|[0-9]{1,9}[.)])(?:[ \t]|$)")
# Cheap pre-filter for the raw-text HTML block types 1–5.  Plain prose
# comparison ``x < y``, autolinks, ``<br>`` and ordinary tags such as ``<div>``
# must not trigger a full block parse.
_HTML_BLOCK_CANDIDATE_RE = re.compile(r"(?i)<(?:pre|script|style|textarea)\b|<[!?]")
# First-line shapes of CommonMark HTML block types 1–5.  Only these really
# are raw text: types 6–7 (``<div>``, ``<center>``, ``<details>``, a standalone
# ``<img>``, ...) keep the extractor's previous behavior, including tables
# wrapped in a ``<div>``.
_HTML_LITERAL_BLOCK_RE = re.compile(
    r"^(?:"
    r"<(?i:pre|script|style|textarea)(?=[\s>]|$)"
    r"|<!--|<\?|<!\[CDATA\[|<![A-Z]"
    r")"
)
# A top-level YAML mapping key line: a key that starts with a word character
# or a quote, up to its first ``:``, which is followed by a space, a tab or the
# end of the line. Markdown block markers (``- ``, ``> ``, ``* ``) never start
# one; an ordered list item (``1. Step: x``) is ruled out by ``_LIST_ITEM_RE``.
_FRONT_MATTER_KEY_RE = re.compile(r"^[\w\"'][^:]*:(?:[ \t]|$)")


def _front_matter_length(lines: list[str]) -> int:
    """Return how many leading lines form a YAML front matter block, or 0.

    The block opens with ``---`` on the first line and closes at the next
    ``---`` or ``...`` line. A document may also open with a thematic break,
    so the block counts only when it reads as a top-level YAML mapping: every
    column-0 line that is not blank or a ``#`` comment is a ``key:`` line, and
    there is at least one. A thematic-break-led document whose lines between
    two breaks all look like ``Word: text`` is taken for front matter; that
    only stops heading detection there, the text is kept.
    """
    if not lines or lines[0].rstrip() != "---":
        return 0
    has_key = False
    for j in range(1, len(lines)):
        line = lines[j]
        if line.rstrip() in ("---", "..."):
            return j + 1 if has_key else 0
        if not line[:1].strip() or line[:1] == "#":
            continue
        if not _FRONT_MATTER_KEY_RE.match(line) or _LIST_ITEM_RE.match(line):
            return 0
        has_key = True
    return 0


def table_marker(ref: str) -> str:
    return _TABLE_MARKER.format(ref=ref)


def equation_marker(ref: str) -> str:
    return _EQUATION_MARKER.format(ref=ref)


def drawing_marker(ref: str) -> str:
    return _DRAWING_MARKER.format(ref=ref)


@dataclass
class ResolvedImage:
    """Outcome of resolving one ``![](src)`` reference.

    ``kind``:
      * ``"local"`` — bytes available; ``asset_ref`` is a stable identity used
        to deduplicate (same identity ⇒ one on-disk asset shared by every
        occurrence). ``data`` / ``suggested_name`` / ``fmt`` describe it.
      * ``"external"`` — keep as an external link; ``url`` is carried in the
        drawing's ``src`` while ``path`` stays empty (no bytes materialized).
      * ``"skip"`` — drop the image (resolver already logged / counted it).
    """

    kind: str
    asset_ref: str = ""
    data: bytes | None = None
    suggested_name: str = ""
    fmt: str = ""
    url: str = ""


class ImageResolver(Protocol):
    """Resolves a markdown image ``src`` to bytes / link / skip.

    Implementations own all I/O (base64 decode, HTTP download, textpack asset
    read) and any deduplication caching, plus bumping warning counters for
    skipped / failed images. ``extract_markdown`` stays pure and only records
    what the resolver returns.
    """

    def resolve(self, src: str) -> ResolvedImage: ...


@dataclass
class MarkdownExtraction:
    """Result of :func:`extract_markdown`.

    ``blocks`` mirrors the docx block-dict shape (``heading`` / ``level`` /
    ``parent_headings`` / ``content``). The side tables are keyed by marker
    ref; ``assets`` is keyed by :attr:`ResolvedImage.asset_ref` (deduped).
    """

    blocks: list[dict] = field(default_factory=list)
    tables: dict[str, dict] = field(default_factory=dict)
    equations: dict[str, str] = field(default_factory=dict)
    drawings: dict[str, dict] = field(default_factory=dict)
    assets: dict[str, dict] = field(default_factory=dict)


def _iter_row_cells(s: str) -> Iterator[str]:
    """Yield ``s`` split on its column separators, unescaping as it goes.

    The one statement of what a column separator is: ``\\|`` is cell content and
    ``\\\\`` is a literal backslash, so only a bare ``|`` splits. Always yields one
    cell more than ``s`` has separators, so a caller that only needs to know
    whether a separator exists may stop after the second."""
    buf: list[str] = []
    i = 0
    while i < len(s):
        char = s[i]
        if char == "\\" and i + 1 < len(s) and s[i + 1] in "\\|":
            buf.append(s[i + 1])
            i += 2
            continue
        if char == "|":
            yield "".join(buf)
            buf = []
            i += 1
            continue
        buf.append(char)
        i += 1
    yield "".join(buf)


def _has_unescaped_pipe(s: str) -> bool:
    """True iff ``s`` carries at least one column separator.

    Asked by the header gate, where no table exists yet and a raw ``|`` is not
    evidence of one: ``foo \\| bar`` over ``---`` is a paragraph, not a column.
    :func:`_consume_pipe_table` must NOT ask it — once the delimiter row has
    established the table, escaping is cell content and no longer decides
    structure, so a body row is admitted on a raw ``|``.
    Shares :func:`_iter_row_cells` with :func:`_split_pipe_row`, so the gate and
    the split can never disagree about a case such as ``\\\\|``."""
    if "|" not in s:
        return False
    cells = _iter_row_cells(s)
    next(cells, None)
    return next(cells, None) is not None


def _split_pipe_row(line: str) -> list[str]:
    """Split a pipe-table row into trimmed cells, honouring GFM escapes.

    ``\\|`` is cell content, not a column separator, and ``\\\\`` is a literal
    backslash; both are unescaped here so a cell carries the text the author
    wrote. A trailing unescaped ``|`` closes the last cell rather than opening
    an empty one, which keeps ``| a | b |`` and ``a | b`` at two columns."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    cells = [cell.strip() for cell in _iter_row_cells(s)]
    if len(cells) > 1 and not cells[-1]:
        cells.pop()
    return cells


def _is_pipe_table_delimiter(header_line: str, delim_line: str) -> bool:
    """True iff ``delim_line`` is a GFM delimiter row matching ``header_line``.

    Beyond the row-shape regex, every delimiter cell must be a bare ``---`` (no
    stray text) and the column count must equal the header's. This rejects a
    bare ``---`` (a thematic break or setext underline) sitting under a
    pipe-containing paragraph — that has one column versus the header's many, so
    it is not a table, matching GFM's column-count rule."""
    if not _DELIMITER_ROW_RE.match(delim_line):
        return False
    delim_cells = _split_pipe_row(delim_line)
    if not all(_DELIMITER_CELL_RE.match(cell) for cell in delim_cells):
        return False
    return len(delim_cells) == len(_split_pipe_row(header_line))


# Lenient bare image sources end in an image file extension the resolver can
# turn into an asset, followed by the tail the strict grammar requires
# (optional ``"title"``, then ``)``). The two are matched separately so that
# one candidate's tail can never hide the extension of another.
_LENIENT_IMAGE_EXTENSION_RE = re.compile(r"\.(?:png|jpe?g|gif|webp|svg)", re.IGNORECASE)
_IMAGE_TAIL_RE = re.compile(r'\s*\)|\s+"[^"]*"\s*\)')

_PAREN_RE = re.compile(r"[()]")

# The inline scanner's candidates: an image prefix, or a backtick run that may
# open a code span whose content stays verbatim.
_IMAGE_OR_CODE_RE = re.compile(r"`+|!\[")
_BACKTICK_RUN_RE = re.compile(r"`+")

# A bare image source that contains parentheses must close within this many
# characters. Matching pairs needs an index of the parentheses, and the bound
# keeps that index a fixed-size window however long the line is. Sources
# without parentheses (every base64 ``data:`` URL) are not limited.
_PAREN_SOURCE_MAX_CHARS = 4096


def _is_escaped_at(value: str, index: int) -> bool:
    """Whether an odd run of backslashes directly precedes ``index``."""
    run_start = index
    while run_start > 0 and value[run_start - 1] == "\\":
        run_start -= 1
    return (index - run_start) % 2 == 1


class _ForwardCharFinder:
    """:class:`_ForwardFinder` for one literal character, at C speed."""

    def __init__(self, line: str, char: str, *, skip_escaped: bool = False) -> None:
        self._line = line
        self._char = char
        self._skip_escaped = skip_escaped
        self._match = -1
        self._exhausted = False

    def find(self, start: int) -> int | None:
        if self._match >= start:
            return self._match
        if self._exhausted:
            return None
        position = start
        while True:
            position = self._line.find(self._char, position)
            if position < 0:
                self._exhausted = True
                self._match = -1
                return None
            if not (self._skip_escaped and _is_escaped_at(self._line, position)):
                self._match = position
                return position
            position += 1


class _ForwardFinder:
    """Cache a forward search over one monotonic query stream.

    Each finder belongs to one parser phase whose query starts advance
    left-to-right. Keeping its last answer lets malformed candidates share the
    scan that reached their common delimiter instead of each scanning the rest
    of a long line again.
    """

    def __init__(self, line: str, predicate: Callable[[str], bool]) -> None:
        self._line = line
        self._predicate = predicate
        self._match: int | None = None
        self._exhausted = False

    def find(self, start: int) -> int | None:
        if self._match is not None and self._match >= start:
            return self._match
        if self._exhausted:
            return None

        for index in range(start, len(self._line)):
            if self._predicate(self._line[index]):
                self._match = index
                return index

        self._exhausted = True
        return None


def _replace_inline_images(line: str, replace: Callable[[str], str]) -> str:
    """Replace supported inline images without retrying a regex at each ``![``.

    The native Markdown subset accepts ``![alt](src "optional title")`` with
    either an angle-bracketed or whitespace-free source; as in CommonMark, a
    whitespace-free source may contain balanced parentheses.  A global regular
    expression replacement tried the complete expression at every ``![``.
    Malformed input with many candidate prefixes consequently rescanned the
    same suffix quadratically. This scanner visits candidates left-to-right and
    keeps every cached forward search in its own monotonic parser phase,
    making its work linear in the line length while retaining the supported
    grammar.

    A candidate that grammar rejects gets one lenient retry: a bare source may
    also contain whitespace when it ends in an image file extension
    (``![alt](./my doc.assets/shot (1).png)``). Editors such as Typora write
    local paths that way. The strict grammar always wins, so the retry only
    ever turns text that was not an image into one.

    Literal examples stay text, as in CommonMark: ``\\![`` is escaped, and a
    code span (a backtick run closed by the next run of the same length on
    the line) is copied verbatim. A backslash escapes only the first backtick
    of a run. An image whose ``]`` is escaped, or lies inside a code span
    opened in the alt text, is rejected, because escapes and spans bind
    tighter. Unlike CommonMark, a code span never continues onto the next
    line, and a rejected ``]`` is not skipped in search of a later one, so
    such an image stays text.

    Extra memory stays bounded whatever the line holds: no per-line index is
    built, the code-span search keeps one entry per distinct backtick run
    length (fewer than 1,500 on a megabyte line), and a bare source with
    parentheses is limited to ``_PAREN_SOURCE_MAX_CHARS``.
    """

    if "![" not in line:
        return line

    close_bracket = _ForwardFinder(line, lambda char: char == "]")
    # MarkdownIt skips ``\`` + the next character while finding an angle
    # destination's closing ``>`` and while counting bare-destination parens.
    close_angle = _ForwardCharFinder(line, ">", skip_escaped=True)
    whitespace = _ForwardFinder(line, str.isspace)
    source_non_whitespace = _ForwardFinder(line, lambda char: not char.isspace())

    # The angle-bracket and bare-source alternatives inspect tails in a
    # different order. Title handling makes two non-whitespace queries per
    # alternative, so each phase needs its own monotonic cache as well.
    angle_tail_non_whitespace = _ForwardFinder(line, lambda char: not char.isspace())
    angle_after_title_non_whitespace = _ForwardFinder(
        line, lambda char: not char.isspace()
    )
    angle_quote = _ForwardFinder(line, lambda char: char == '"')
    bare_tail_non_whitespace = _ForwardFinder(line, lambda char: not char.isspace())
    bare_after_title_non_whitespace = _ForwardFinder(
        line, lambda char: not char.isspace()
    )
    bare_quote = _ForwardFinder(line, lambda char: char == '"')

    open_paren = _ForwardCharFinder(line, "(", skip_escaped=True)
    close_paren = _ForwardCharFinder(line, ")", skip_escaped=True)

    # Parenthesis index over a sliding window of the line: the position of
    # every parenthesis in it, the nesting depth in front of each (relative to
    # the window start), and the closing ones grouped by that depth. A window
    # spans twice the source limit and is rebuilt only once a source start has
    # moved past its first half, so rebuilding stays linear overall.
    window_start = -1
    window_end = -1
    window_positions: list[int] = []
    window_depths: list[int] = []
    window_closing: dict[int, list[int]] = {}

    def _load_window(source_start: int) -> None:
        """Make the window cover the source limit from ``source_start`` on."""

        nonlocal window_start, window_end
        needed_end = min(len(line), source_start + _PAREN_SOURCE_MAX_CHARS + 1)
        if window_start <= source_start and needed_end <= window_end:
            return
        window_start = source_start
        window_end = min(len(line), source_start + 2 * _PAREN_SOURCE_MAX_CHARS + 1)
        window_positions.clear()
        window_depths.clear()
        window_closing.clear()
        depth = 0
        for found in _PAREN_RE.finditer(line, window_start, window_end):
            position = found.start()
            if _escaped(position):
                continue
            window_positions.append(position)
            window_depths.append(depth)
            if line[position] == "(":
                depth += 1
            else:
                window_closing.setdefault(depth, []).append(position)
                depth -= 1

    def _paren_depth(index: int) -> int:
        """Nesting depth in front of ``index``, which the window covers."""

        previous = bisect_left(window_positions, index) - 1
        if previous < 0:
            return 0
        step = 1 if line[window_positions[previous]] == "(" else -1
        return window_depths[previous] + step

    def _closing_paren(source_start: int) -> int | None:
        """First ``)`` in the window, at or after ``source_start``, that no
        ``(`` in between opened, i.e. the one that would close the image."""

        closing = window_closing.get(_paren_depth(source_start))
        if not closing:
            return None
        candidate = bisect_left(closing, source_start)
        return closing[candidate] if candidate < len(closing) else None

    def _tail_end(
        source_end: int,
        *,
        tail_non_whitespace: _ForwardFinder,
        after_title_non_whitespace: _ForwardFinder,
        quote: _ForwardFinder,
    ) -> int | None:
        """Return the end of an optional title plus the required ``)``."""

        next_char = tail_non_whitespace.find(source_end)
        if next_char is None:
            return None
        if line[next_char] == ")":
            return next_char + 1

        # The title is optional, but when present it needs at least one
        # whitespace character before its opening quote.
        if next_char == source_end or line[next_char] != '"':
            return None
        title_end = quote.find(next_char + 1)
        if title_end is None:
            return None
        closing_paren = after_title_non_whitespace.find(title_end + 1)
        if closing_paren is not None and line[closing_paren] == ")":
            return closing_paren + 1
        return None

    def _match_end(start: int) -> tuple[int, str] | None:
        alt_end = close_bracket.find(start + 2)
        if alt_end is None or alt_end + 1 >= len(line) or line[alt_end + 1] != "(":
            return None
        source_start = source_non_whitespace.find(alt_end + 2)
        if source_start is None:
            return None

        # Preserve the original alternation order: a valid angle-bracketed
        # source wins over the bare-source fallback.
        if line[source_start] == "<":
            angle_end = close_angle.find(source_start + 1)
            if angle_end is not None:
                end = _tail_end(
                    angle_end + 1,
                    tail_non_whitespace=angle_tail_non_whitespace,
                    after_title_non_whitespace=angle_after_title_non_whitespace,
                    quote=angle_quote,
                )
                if end is not None:
                    return end, line[source_start : angle_end + 1]

        # A bare source ends at whitespace or at the ``)`` that closes the
        # image, whichever comes first; balanced pairs belong to the source.
        whitespace_end = whitespace.find(source_start)
        paren_end = close_paren.find(source_start)
        source_limit = min(
            len(line) if whitespace_end is None else whitespace_end,
            len(line) if paren_end is None else paren_end,
        )
        first_open = open_paren.find(source_start)
        has_pairs = first_open is not None and first_open < source_limit
        if has_pairs:
            # The first ``)`` may belong to a pair: ask the index instead.
            _load_window(source_start)
            longest_end = source_start + _PAREN_SOURCE_MAX_CHARS
            paren_end = _closing_paren(source_start)
            if paren_end is not None and paren_end > longest_end:
                paren_end = None
            if paren_end is None and (
                whitespace_end is None or whitespace_end > longest_end
            ):
                return None
        if paren_end is not None and (
            whitespace_end is None or paren_end < whitespace_end
        ):
            if paren_end == source_start:
                return None
            return paren_end + 1, line[source_start:paren_end]
        if whitespace_end is None:
            return None
        if has_pairs and _paren_depth(whitespace_end) != _paren_depth(source_start):
            # Whitespace inside an open pair: not a bare source.
            return None
        # Only whitespace-ended sources reach the tail finders, which keeps
        # their queries monotonic; a closing parenthesis found through the
        # index is not monotonic in the source start.
        end = _tail_end(
            whitespace_end,
            tail_non_whitespace=bare_tail_non_whitespace,
            after_title_non_whitespace=bare_after_title_non_whitespace,
            quote=bare_quote,
        )
        if end is not None:
            return end, line[source_start:whitespace_end]
        return None

    # Candidates nested in one alt text share a source start and arrive one
    # after the other, so remembering the last retry is a complete memo.
    lenient_source_start = -1
    lenient_result: tuple[int, str] | None = None

    def _lenient_match_end(start: int) -> tuple[int, str] | None:
        """Retry a rejected candidate with whitespace allowed in the source.

        A retry reads no further than the next ``![``, which no earlier source
        start can lie beyond, so the retries never overlap and stay linear in
        the line length together.
        """

        nonlocal lenient_source_start, lenient_result
        alt_end = close_bracket.find(start + 2)
        if alt_end is None or alt_end + 1 >= len(line) or line[alt_end + 1] != "(":
            return None
        source_start = source_non_whitespace.find(alt_end + 2)
        if source_start is None:
            return None
        if source_start != lenient_source_start:
            lenient_source_start = source_start
            lenient_result = _lenient_source_match(source_start)
        return lenient_result

    def _lenient_source_match(source_start: int) -> tuple[int, str] | None:
        region_end = line.find("![", source_start)
        if region_end < 0:
            region_end = len(line)
        depth = 0
        checked = source_start
        for found in _LENIENT_IMAGE_EXTENSION_RE.finditer(
            line, source_start, region_end
        ):
            source_end = found.end()
            if line.find('"', checked, source_end) >= 0:
                return None
            for paren in _PAREN_RE.finditer(line, checked, source_end):
                if _escaped(paren.start()):
                    continue
                if line[paren.start()] == "(":
                    depth += 1
                elif depth == 0:
                    # The parenthesis that closes this candidate: whatever
                    # follows belongs to the surrounding text.
                    return None
                else:
                    depth -= 1
            checked = source_end
            if depth == 0:
                tail = _IMAGE_TAIL_RE.match(line, source_end)
                if tail is not None:
                    return tail.end(), line[source_start:source_end]
        return None

    def _escaped(index: int) -> bool:
        return _is_escaped_at(line, index)

    # A closing backtick run is found the way cmark finds one: a forward scan
    # that remembers, per run length, the furthest run end it has seen. Once a
    # scan has reached the end of the line, an opener whose length was last
    # seen before it has no closer, so only one search ever fails by scanning,
    # and the memory kept is one entry per distinct run length. A later,
    # shorter search must never move an entry back: the entry would then
    # deny a closer that the exhausted scan did see.
    last_run_end: dict[int, int] = {}
    runs_exhausted = False

    def _closing_run_end(search_from: int, length: int) -> int | None:
        nonlocal runs_exhausted
        if runs_exhausted and last_run_end.get(length, -1) <= search_from:
            return None
        for run in _BACKTICK_RUN_RE.finditer(line, search_from):
            run_length = run.end() - run.start()
            if run.end() > last_run_end.get(run_length, -1):
                last_run_end[run_length] = run.end()
            if run_length == length:
                return run.end()
        runs_exhausted = True
        return None

    def _skip_backtick_run(run: re.Match[str]) -> int:
        """Return where scanning resumes after the backtick run ``run``: past
        the code span it opens, or past the run itself when it opens none."""
        opener_start = run.start()
        if _escaped(opener_start):
            # A backslash escapes one backtick; the rest may still open.
            opener_start += 1
        length = run.end() - opener_start
        if length:
            end = _closing_run_end(run.end(), length)
            if end is not None:
                return end
        return run.end()

    # The verdict on the last ``]`` checked. Candidates nested in one alt text
    # share its ``]`` and arrive one after the other; the scan never enters
    # a code span, so each of them reaches the verdict the first one did, and
    # this memo keeps their checks linear together.
    checked_alt_end = -1
    checked_literal = False

    def _alt_end_is_literal(start: int) -> bool:
        """Whether the ``]`` that ends the alt text is literal text.

        It is when a backslash escapes it, or when a code span opened in the
        alt text runs past it: code spans bind tighter than images. Checked
        before the source is matched, so a rejected candidate copies nothing.
        """

        nonlocal checked_alt_end, checked_literal
        alt_end = close_bracket.find(start + 2)
        if alt_end is None:
            return False
        if alt_end != checked_alt_end:
            checked_alt_end, checked_literal = alt_end, _escaped(alt_end)
            scan = start + 2
            while not checked_literal and (
                run := _BACKTICK_RUN_RE.search(line, scan, alt_end)
            ):
                scan = _skip_backtick_run(run)
                checked_literal = scan > alt_end
        return checked_literal

    parts: list[str] = []
    position = 0  # line[:position] is already in ``parts``
    cursor = 0  # the scan resumes here; skipped text is copied in one piece
    while (candidate := _IMAGE_OR_CODE_RE.search(line, cursor)) is not None:
        start = candidate.start()
        if candidate.group() != "![":
            cursor = _skip_backtick_run(candidate)
            continue
        if _escaped(start):
            # ``\![`` is a literal ``!`` followed by ``[``, never an image.
            cursor = start + 2
            continue
        matched = None
        if not _alt_end_is_literal(start):
            matched = _match_end(start) or _lenient_match_end(start)
        if matched is None:
            # No image begins at this prefix.  Advance only past ``![`` so a
            # nested, valid image remains visible to the next iteration.
            cursor = start + 2
            continue
        end, src = matched
        parts.append(line[position:start])
        parts.append(replace(src))
        position = cursor = end
    parts.append(line[position:])
    return "".join(parts)


def extract_markdown(
    text: str,
    *,
    image_resolver: ImageResolver,
) -> MarkdownExtraction:
    """Extract markdown ``text`` into heading-split blocks + side tables.

    Image I/O and any warning counting are delegated to ``image_resolver``;
    this function stays pure (no filesystem / network).
    """
    out = MarkdownExtraction()
    lines = text.splitlines()

    heading_stack: list[tuple[int, str]] = []  # (level, clean_text)
    counters = {"t": 0, "e": 0, "d": 0}
    # Author-written marker examples must never alias generated side-table refs,
    # including examples in later blocks or fenced code.
    source_refs = {
        match.group(1)
        for pattern in (TABLE_MARKER_RE, EQUATION_MARKER_RE, DRAWING_MARKER_RE)
        for match in pattern.finditer(text)
    }

    cur_heading = PREFACE_HEADING
    cur_level = 0
    cur_parents: list[str] = []
    cur_lines: list[str] = []
    has_block_payload = False  # any marker emitted in the current block

    def _flush() -> None:
        nonlocal cur_lines, has_block_payload
        content = "\n".join(cur_lines).strip()
        if not content and not has_block_payload:
            cur_lines = []
            has_block_payload = False
            return
        out.blocks.append(
            {
                "heading": cur_heading,
                "level": cur_level,
                "parent_headings": list(cur_parents),
                "content": "\n".join(cur_lines).rstrip(),
            }
        )
        cur_lines = []
        has_block_payload = False

    def _open(level: int, clean: str, raw: str, parents: list[str]) -> None:
        nonlocal cur_heading, cur_level, cur_parents
        cur_heading = clean
        cur_level = level
        cur_parents = parents
        cur_lines.append(render_heading_line(level, raw))

    def _next_ref(kind: str) -> str:
        while True:
            counters[kind] += 1
            ref = f"{kind}{counters[kind]}"
            if ref not in source_refs:
                return ref

    def _resolve_image(src: str) -> str:
        src = src.strip()
        if src.startswith("<") and src.endswith(">"):
            # Strip only a well-formed angle destination: the first unescaped
            # ``>`` must be the final character.  A bare-source fallback that
            # happens to end in ``>`` (e.g. ``<a\>b>c.png>``) is not an angle
            # destination; leave it intact so its backslash reaches the unsafe
            # path check instead of decoding to a path MarkdownIt never emits.
            angle_end = src.find(">")
            while angle_end >= 0 and _is_escaped_at(src, angle_end):
                angle_end = src.find(">", angle_end + 1)
            if angle_end == len(src) - 1:
                src = src[1:-1].strip()
        # One left-to-right pass, as CommonMark does: ``\(`` names ``(``
        # and ``\&amp;`` is an escaped ``&`` followed by ``amp;``, while a
        # backslash before a letter (a Windows path) stays literal for the
        # resolver's unsafe-path check.
        src = unescapeAll(src)
        resolved = image_resolver.resolve(src)
        if resolved.kind == "skip":
            # Resolver already warned/counted; drop the image, keep nothing.
            return ""
        # A base64 data URL carries no meaningful reference name and would
        # bloat the sidecar (the bytes are already materialized as an asset),
        # so it is not echoed into ``src``.
        display_src = "" if src.lower().startswith("data:") else src
        ref = _next_ref("d")
        if resolved.kind == "local":
            asset_ref = resolved.asset_ref
            if asset_ref not in out.assets:
                out.assets[asset_ref] = {
                    "suggested_name": resolved.suggested_name,
                    "data": resolved.data,
                    "fmt": resolved.fmt,
                }
            out.drawings[ref] = {
                "kind": "local",
                "asset_ref": asset_ref,
                "fmt": resolved.fmt,
                "src": display_src,
            }
        else:  # external
            out.drawings[ref] = {
                "kind": "external",
                "url": resolved.url or src,
                "fmt": resolved.fmt,
                "src": display_src,
            }
        return drawing_marker(ref)

    def _parse_heading(source: str) -> tuple[str, str]:
        # A skipped image can expose a literal # at the end of the heading.
        closing = _HEADING_TRAILING_HASHES_RE.search(source)
        raw = _replace_inline_images(source, _resolve_image)
        text = raw.removesuffix(closing[0]) if closing else raw
        # Keep author-written marker examples, removing only generated drawings.
        clean = DRAWING_MARKER_RE.sub(
            lambda m: "" if m.group(1) in out.drawings else m.group(0), text
        ).strip()
        return raw, clean

    def _emit_inline(line: str) -> None:
        nonlocal has_block_payload
        before = len(out.drawings)
        new_line = _replace_inline_images(line, _resolve_image)
        if len(out.drawings) != before:
            has_block_payload = True
        cur_lines.append(new_line)

    n = len(lines)
    i = 0
    fence: tuple[str, int, int] | None = None  # (char, length, indent columns)
    # Whether a list may still be open. An indented ``#`` line inside a list
    # item is list-nested content, left as text; telling it from an indented
    # top-level heading would need list parsing, so while a list may be open
    # every indented ``#`` line stays text, as it did before indented headings
    # were read. A column-0 heading or fence opener closes the list. Other
    # column-0 lines need a preceding blank line because they can be lazy
    # continuations of the item's paragraph.
    in_list = False
    # Front matter is metadata, not markdown: its ``# comment`` lines are no
    # headings. It stays verbatim at the start of the preface block.
    i = _front_matter_length(lines)
    cur_lines.extend(lines[:i])
    block_parse = _BlockParse(text, lines, i)
    code_lines = _indented_code_lines(text, lines, i, block_parse)
    html_block_ends = _html_block_ends(text, lines, i, block_parse)
    html_block_end = 0  # the line after the raw-text HTML block being read
    unclosed = _UnclosedScans()
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # --- fenced code blocks: verbatim, suppress all detection ----------
        fence_match = _FENCE_RE.match(line.rstrip())
        if fence is not None:
            # A closing fence is the same char, length >= opener, no info, and
            # at most three columns deeper than the opener.
            closes = (
                fence_match is not None
                and fence_match.group(2)[0] == fence[0]
                and len(fence_match.group(2)) >= fence[1]
                and not fence_match.group(3)
                and len(fence_match.group(1).expandtabs(4))
                <= fence[2] + _FENCE_MAX_INDENT
            )
            if fence[2] > _FENCE_MAX_INDENT and line[:1].strip():
                # An over-indented fence ends at column 0, even on a fence
                # marker: dispatch this line normally.
                fence = None
            else:
                cur_lines.append(line)
                if closes:
                    fence = None
                i += 1
                continue
        if fence_match:
            if not fence_match.group(1):
                in_list = False
            fence = (
                fence_match.group(2)[0],
                len(fence_match.group(2)),
                len(fence_match.group(1).expandtabs(4)),
            )
            cur_lines.append(line)
            i += 1
            continue

        # --- raw-text HTML block (CommonMark types 1–5) ---------------------
        # pre/script/style/textarea, comments, processing instructions,
        # declarations and CDATA: nothing that starts on their lines becomes
        # a heading, an equation, a table or an image.  This changes only
        # what is written out.  Every branch below still consumes the lines
        # it consumed before raw-text blocks were read, so the loop visits
        # the same lines and the fence and list states cannot drift from
        # what the rest of the loop expects; the consumed source is kept
        # verbatim instead of becoming a payload.  An equation or a table
        # that starts in the block and ends after it is read as before, with
        # the text after it.  Accepted: a fence marker inside such a block
        # still opens a fence, as it always did.
        #
        # A block counts only once this point is reached on its first line,
        # and then up to its own end.  When a fence, a ``$$`` equation or an
        # HTML table that the block parser does not know has consumed that
        # line, the parser's range for the block is wrong, and its lines are
        # read as usual.
        if i in html_block_ends:
            html_block_end = html_block_ends[i]
        in_html_block = i < html_block_end

        # --- ATX heading ---------------------------------------------------
        heading_match = _HEADING_RE.match(line)
        if _LIST_ITEM_RE.match(line):
            in_list = True
        elif line[:1].strip() and (heading_match or i == 0 or not lines[i - 1].strip()):
            in_list = False
        if heading_match and not (in_list and line[:1] == " "):
            if in_html_block:
                cur_lines.append(line)
                i += 1
                continue
            level = len(heading_match.group(1))
            raw, clean = _parse_heading(heading_match.group(2))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            parents = [h for _, h in heading_stack if h]
            heading_stack.append((level, clean))
            _flush()
            _open(level, clean, raw, parents)
            i += 1
            continue

        # --- block equation ($$ … $$) --------------------------------------
        if i not in code_lines and stripped.startswith("$$"):
            consumed, latex = _consume_block_equation(lines, i, unclosed)
            if consumed > 0:
                if i + consumed <= html_block_end:
                    cur_lines.extend(lines[i : i + consumed])
                else:
                    ref = _next_ref("e")
                    out.equations[ref] = latex
                    cur_lines.append(equation_marker(ref))
                    has_block_payload = True
                i += consumed
                continue

        # --- HTML <table> block --------------------------------------------
        if i not in code_lines and starts_with_html_tag(stripped.lower(), "table"):
            consumed, html, trailing = _consume_html_table(lines, i, unclosed)
            if consumed > 0:
                # Source of the lines overwritten below, for a table that
                # stays verbatim in a raw-text HTML block.
                source: dict[int, str] = {}
                found = [html]
                last_idx = i + consumed - 1
                # A second supported table can immediately follow on the
                # same line, e.g. "<table>A</table><table>B</table>" -- keep
                # consuming exactly that construct from the suffix. This
                # does NOT fall through to the general per-line dispatch:
                # re-queuing arbitrary suffix text as a "line" would let it
                # open a fence or start a heading it never was in the
                # source (e.g. "<table>A</table># literal" must not become
                # a real heading). `lines` is this function's own local
                # list; overwriting an already-consumed index is safe.
                while trailing and starts_with_html_tag(
                    trailing.strip().lower(), "table"
                ):
                    source.setdefault(last_idx, lines[last_idx])
                    lines[last_idx] = trailing
                    sub_consumed, sub_html, sub_trailing = _consume_html_table(
                        lines, last_idx, unclosed
                    )
                    if sub_consumed == 0:
                        # Not actually closed -- `trailing` keeps its
                        # pre-attempt value (already written into
                        # lines[last_idx]) so it falls through to the
                        # plain-text emit below instead of being lost.
                        break
                    found.append(sub_html)
                    last_idx += sub_consumed - 1
                    trailing = sub_trailing
                if last_idx < html_block_end:
                    cur_lines.extend(
                        source.get(k, lines[k]) for k in range(i, last_idx + 1)
                    )
                else:
                    for table_html in found:
                        ref = _next_ref("t")
                        out.tables[ref] = {"kind": "html", "html": table_html}
                        cur_lines.append(table_marker(ref))
                    has_block_payload = True
                    if trailing:
                        _emit_inline(trailing)
                i = last_idx + 1
                continue

        # --- pipe table ----------------------------------------------------
        if (
            i not in code_lines
            and _has_unescaped_pipe(line)
            and i + 1 < n
            and _is_pipe_table_delimiter(line, lines[i + 1])
        ):
            consumed, rows, header = _consume_pipe_table(lines, i, code_lines)
            if consumed > 0:
                if i + consumed <= html_block_end:
                    cur_lines.extend(lines[i : i + consumed])
                else:
                    ref = _next_ref("t")
                    out.tables[ref] = {"kind": "pipe", "rows": rows, "header": header}
                    cur_lines.append(table_marker(ref))
                    has_block_payload = True
                i += consumed
                continue

        # --- plain text line (inline images resolved here) -----------------
        if in_html_block or i in code_lines:
            # An image or block payload example in indented code or in a
            # raw-text HTML block stays literal.
            cur_lines.append(line)
        else:
            _emit_inline(line)
        i += 1

    _flush()
    return out


# Block structure only: inline parsing is the larger cost and is not needed.
# Pipe tables are on because this extractor reads them too, so the parser sees
# the same table blocks around an indented line.
_BLOCK_PARSER = MarkdownIt("commonmark").enable("table").disable("inline")


def _may_hold_indented_code_image(line: str) -> bool:
    """True when four spaces or a tab precede the line's first ``![``.

    Every line of indented code with an image passes, inside a quote or a
    list item too (``>     ![x](x.png)``): its indent is four columns past
    any container marker. ``str.find`` keeps this linear on long lines.
    """
    pos = line.find("![")
    if pos < 0:
        return False
    prefix = line[:pos]
    return "    " in prefix or "\t" in prefix


def _may_hold_indented_code_block(line: str) -> bool:
    """True when an indented line could open a block payload this extractor reads.

    A ``$$`` block, a line holding a pipe or an HTML ``<table>`` opening. The
    pipe check deliberately ignores escaping: an indented code line such as
    ``echo a \\| b`` is a candidate for the block parser, and the pipe-table
    row scan stops at it once it is confirmed as code. The block parser still
    decides whether the line is inside an indented code block; this only
    selects the lines that need the parse.
    """
    stripped = line.strip()
    if not stripped:
        return False
    leading = line[: len(line) - len(line.lstrip(" \t"))]
    if len(leading.expandtabs(4)) < 4:
        return False
    return (
        stripped.startswith("$$")
        or "|" in line
        or starts_with_html_tag(stripped.lower(), "table")
    )


def _commonmark_line_map(
    text: str, lines: list[str], start: int
) -> tuple[str, list[int]]:
    """Return post-front-matter source and split-line -> CommonMark line numbers.

    ``str.splitlines`` also breaks at U+2028, form feed and other separators
    that CommonMark keeps inside a line.  Walk only CR, LF and CRLF so parser
    token maps can be mapped back to the extractor's ``lines`` indexes.  The
    parser reads ``source`` (after the front matter), whose line numbers count
    from ``start``.
    """
    cm_lines: list[int] = []
    source_offset = cm_start = cm_line = position = 0
    for index in range(len(lines)):
        if index == start:
            source_offset, cm_start = position, cm_line
        if index >= start:
            cm_lines.append(cm_line - cm_start)
        position += len(lines[index])
        if text.startswith("\r\n", position):
            position += 2
            cm_line += 1
        else:
            if position < len(text) and text[position] in "\r\n":
                cm_line += 1
            position += 1
    return text[source_offset:], cm_lines


class _BlockParse:
    """One CommonMark block parse of ``text`` after ``start``, run on first use.

    ``_indented_code_lines`` and ``_html_block_ends`` share it, so a document
    that needs both scans is parsed once, and one that needs neither is never
    parsed.
    """

    def __init__(self, text: str, lines: list[str], start: int) -> None:
        self._text = text
        self._lines = lines
        self._start = start
        self._parsed: tuple[list[Token], list[int]] | None = None

    def lines_in(
        self, keep: Callable[[Token], bool], candidates: Iterable[int]
    ) -> tuple[frozenset[int], dict[int, int]]:
        """The ``candidates`` (indexes into ``lines``) inside a kept token.

        Also maps the first such candidate of each token to the index after
        the token's last one.
        """
        if self._parsed is None:
            source, cm_lines = _commonmark_line_map(
                self._text, self._lines, self._start
            )
            self._parsed = (_BLOCK_PARSER.parse(source), cm_lines)
        tokens, cm_lines = self._parsed
        ranges = [token.map for token in tokens if token.map and keep(token)]
        range_starts = [first for first, _ in ranges]
        found: set[int] = set()
        spans: dict[int, tuple[int, int]] = {}
        for index in candidates:
            line_number = cm_lines[index - self._start]
            k = bisect_right(range_starts, line_number) - 1
            if k >= 0 and line_number < ranges[k][1]:
                found.add(index)
                spans[k] = (spans.get(k, (index, 0))[0], index + 1)
        return frozenset(found), dict(spans.values())


def _is_literal_html_block(token: Token) -> bool:
    """Whether a token is an ``html_block`` of CommonMark's raw-text types.

    Types 1–5 (pre/script/style/textarea, comments, processing instructions,
    declarations and CDATA) are literal text.  Types 6–7 (``<div>``,
    ``<center>``, ``<details>``, standalone tags, ...) are deliberately not
    returned as literal: they keep the extractor's ordinary behavior, so a
    ``<div>``-wrapped ``<table>`` is still read by the table branch.
    """
    # After container de-indentation a blockquote token can start with a tab
    # (``>\t<pre>``); MarkdownIt already matched the start shape, so stripping
    # only container whitespace cannot pull a type 6–7 block into this set.
    return (
        token.type == "html_block"
        and _HTML_LITERAL_BLOCK_RE.match(token.content.lstrip(" \t")) is not None
    )


def _html_block_ends(
    text: str, lines: list[str], start: int, block_parse: _BlockParse | None = None
) -> dict[int, int]:
    """The raw-text ``html_block`` tokens MarkdownIt reads in ``lines``.

    Maps the index of each block's first line to the index after its last.

    Only CommonMark HTML block types 1–5 are returned.  Types 6–7 are left to
    the ordinary extractor (a table wrapped in a ``<div>`` still reaches the
    table branch; an image under ``<div>`` still resolves).  For the returned
    types the parser's ``token.map`` supplies the exact container-relative,
    closing-tag-based range (blockquotes/lists, unclosed blocks at EOF)
    instead of a line-prefix heuristic.  The parse runs only when some line
    could open such a block; a document with an HTML comment pays for it.
    """
    if not any(_HTML_BLOCK_CANDIDATE_RE.search(line) for line in lines[start:]):
        return {}
    if block_parse is None:
        block_parse = _BlockParse(text, lines, start)
    return block_parse.lines_in(_is_literal_html_block, range(start, len(lines)))[1]


def _indented_code_lines(
    text: str, lines: list[str], start: int, block_parse: _BlockParse | None = None
) -> frozenset[int]:
    """Indexes of ``lines[start:]`` that hold an image or block payload in code.

    Whether an indented line is code or the continuation of a paragraph, a
    list item or a quote depends on the block structure around it, which only
    a block parser gets right; the extractor's own line rules do not model it.
    ``lines`` must be ``text.splitlines()``. The parser runs only when some
    line holds an image or a block payload after four spaces or a tab, so a
    document without one is extracted exactly as before, and only those lines
    are returned. The parse costs time and memory linear in the document,
    roughly ten times what the extraction itself takes.

    ``str.splitlines`` also breaks at U+2028, form feed and other separators
    that CommonMark keeps inside a line, so the parser reads the original text
    and each candidate is mapped to the CommonMark line it starts in. A
    candidate that starts after such a separator is judged by that whole
    line; an image after the separator in an indented code line, with no
    indent of its own, is not a candidate and still resolves.
    """
    candidates = [
        index
        for index in range(start, len(lines))
        if _may_hold_indented_code_image(lines[index])
        or _may_hold_indented_code_block(lines[index])
    ]
    if not candidates:
        return frozenset()
    if block_parse is None:
        block_parse = _BlockParse(text, lines, start)
    code, _ = block_parse.lines_in(lambda token: token.type == "code_block", candidates)
    return code


# CommonMark indents a fence by at most three columns relative to its container
# (the document, or a list item's content column). This extractor has no list
# model, so it cannot know that column; the two rules below need only the
# opener's own indent, which is never left of it.
#
# - A closer may be at most three columns deeper than its opener. That accepts
#   every closer CommonMark accepts, and keeps a deeper marker inside the fence
#   literal: a fence example in a docstring no longer closes the block around it.
# - An opener indented four or more columns is either a list-nested fence or
#   the text of an indented code block. It is kept verbatim like a fence, but
#   also ends at the first non-blank line in column 0, which ends a list item
#   and an indented code block alike. An unclosed indented fence example thus
#   cannot swallow the rest of the document, and a later column-0 fence opens
#   a block of its own instead of closing it.
#
# Accepted residues, both from the missing list model:
# - After an unclosed indented example, lines indented one to three columns
#   stay verbatim up to the next column-0 line (CommonMark would parse them).
#   The direction is harmless: text is kept, only structure in them is missed.
# - Inside a top-level fence that is itself indented one to three columns, a
#   marker up to three columns deeper still closes it, because it cannot be told
#   apart from the valid closer of a list-nested fence. The real closer then
#   opens a fence of its own, so text up to the next marker is misread.
_FENCE_MAX_INDENT = 3


@dataclass
class _UnclosedScans:
    """What scans that found no close learned about the lines they read.

    Without it every opener that is never closed would read to the end of the
    document again. It is valid only while scans start at ever later lines and
    no line after the current one changes.
    """

    # No line between the last unclosed ``$$`` and this index closes one.
    equation_end: int = 0
    # Line index -> the lowest table depth any later end tag leaves, relative
    # to the depth in front of that line (``inf`` without a later end tag).
    table_floors: dict[int, float] = field(default_factory=dict)


def _consume_block_equation(
    lines: list[str], start: int, unclosed: _UnclosedScans
) -> tuple[int, str]:
    """Parse a ``$$``-delimited block equation starting at ``lines[start]``.

    Returns ``(lines_consumed, latex)``, or ``(0, "")`` when the line does not
    open a block: the ``$$`` is never closed, or it closes on the opening line
    with anything after it (prose, or a second ``$$`` span). The caller then
    keeps the line as plain text. Only paragraph-level math is recognised: the
    opening line's stripped text must start with ``$$``.
    """
    first = lines[start].strip()
    inner_first = first[2:]
    # Single-line ``$$ … $$``.
    if inner_first.rstrip().endswith("$$") and len(inner_first.rstrip()) >= 2:
        latex = inner_first.rstrip()[:-2].strip()
        # ``$$a$$ and $$b$$`` closes its first ``$$`` before the line ends:
        # two spans with prose between, not one block. A pair that opens with
        # an escaped dollar (``\$$p$`` inside ``\text{}``) is not a closer.
        closer = latex.find("$$")
        while closer >= 0:
            if not _is_escaped_at(latex, closer):
                return 0, ""
            closer = latex.find("$$", closer + 1)
        return 1, latex
    # ``$$ … $$`` followed by prose closes on its own line: not a block.
    if "$$" in inner_first:
        return 0, ""
    if start < unclosed.equation_end:
        return 0, ""
    # Multi-line: collect until a line whose stripped text ends with ``$$``.
    body: list[str] = []
    if inner_first.strip():
        body.append(inner_first.strip())
    j = start + 1
    while j < len(lines):
        # A backtick fence opener means the ``$$`` was never closed as a block
        # equation: backticks have no meaning in LaTeX. Consume nothing and let
        # the caller keep the ``$$`` line as text, so the fence opens instead
        # of being swallowed (and a ``$$`` inside it closing the equation).
        # A tilde run is not checked: ``~`` is a LaTeX non-breaking space, and
        # a body line such as ``~~~~&= c`` in an aligned environment cannot be
        # told apart from a tilde fence. Accepted residue: an unclosed ``$$``
        # followed by a ``~~~`` fence that contains ``$$`` still swallows it.
        fence_match = _FENCE_RE.match(lines[j].rstrip())
        if fence_match and fence_match.group(2)[0] == "`":
            break
        s = lines[j].strip()
        if s.endswith("$$"):
            tail = s[:-2].strip()
            if tail:
                body.append(tail)
            return (j - start + 1), "\n".join(body).strip()
        body.append(lines[j])
        j += 1
    unclosed.equation_end = j
    return 0, ""


class _HTMLTableBoundaryFinder(HTMLParser):
    """Tracks ``<table>`` nesting depth to find the matching outer close.

    All actual HTML tokenization -- quoted attributes, comments, CDATA,
    RCDATA/raw-text elements, tag-name rules -- is delegated to the standard
    library's tokenizer instead of being re-implemented by hand. This class
    only watches the ``table`` start/end tag events it already reports
    correctly. The contents of a ``<template>`` are inert, not part of the
    table, so no tag inside one opens or closes a table.
    """

    # HTMLParser's version-dependent raw-text compatibility list omits the
    # RCDATA elements textarea/title. Without adding them, a literal "<!--"
    # inside either element starts an HTML comment that can hide </table>.
    CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + (
        "textarea",
        "title",
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.depth = 0
        # Lowest depth an end tag has left; the caller may reset it.
        self.floor = math.inf
        self._template_depth = 0
        self.end_pos: tuple[int, int] | None = None

    def between_tokens(self) -> bool:
        """Whether only ``depth`` tells this parser from a new one.

        No token is half read, and no raw-text element or template is open, so
        both report the same tags for the same further input.
        """
        return not (self.rawdata or self.cdata_elem or self._template_depth)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "template":
            self._template_depth += 1
            return
        if self._template_depth:
            return
        if self.end_pos is None and tag == "table":
            self.depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # A self-closing "<table/>": open then immediately close, same as a
        # real browser would for an element that isn't actually void.
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "template":
            self._template_depth = max(0, self._template_depth - 1)
            return
        if self._template_depth:
            return
        if self.end_pos is None and tag == "table":
            self.depth -= 1
            self.floor = min(self.floor, self.depth)
            if self.depth == 0:
                self.end_pos = self.getpos()


def _consume_html_table(
    lines: list[str], start: int, unclosed: _UnclosedScans
) -> tuple[int, str, str]:
    """Collect a ``<table>…</table>`` block (line-spanning).

    Returns ``(consumed, html, trailing)`` or ``(0, "", "")`` when no closing
    ``</table>`` is found. Text after the closing tag remains in ``trailing``.

    ``html`` is always a verbatim slice of the source, located via
    ``HTMLParser.getpos()`` -- never a re-serialization of parsed tokens, so
    original casing, whitespace and attribute quoting survive untouched. The
    parser is fed one line at a time and stops as soon as the boundary is
    found, so a table that closes early in a large document costs only the
    lines actually consumed rather than the whole remaining text. A table that
    never closes is read only up to a line from which ``unclosed`` shows that no
    later end tag brings the depth back to zero.
    """
    finder = _HTMLTableBoundaryFinder()
    # (line, depth in front of it, lowest depth since the previous entry)
    passed: list[tuple[int, int, float]] = []
    for idx in range(start, len(lines)):
        if idx > start:
            finder.feed("\n")
            if finder.between_tokens():
                floor = finder.depth + unclosed.table_floors.get(idx, -math.inf)
                if floor > 0:
                    finder.floor = min(finder.floor, floor)
                    break
                passed.append((idx, finder.depth, finder.floor))
                finder.floor = math.inf
        finder.feed(lines[idx])
        if finder.end_pos is not None:
            break
    if finder.end_pos is None:
        floor = finder.floor
        for idx, depth, floor_before in reversed(passed):
            unclosed.table_floors[idx] = floor - depth
            floor = min(floor, floor_before)
        return 0, "", ""

    line, col = finder.end_pos  # 1-indexed line relative to what was fed
    # getpos() lands at the start of the closing tag ("</table" or a
    # case-varied/whitespace-padded equivalent); find its terminating ">" in
    # the consumed source rather than reconstructing the tag ourselves. The
    # parser can report a token's start only after receiving later input, so
    # search forward through the lines it consumed. Inputs for which
    # HTMLParser emits no end-tag event remain unsupported and fall back to
    # plain text.
    gt_line_idx = start + line - 1
    search_col = col
    gt = -1
    while gt_line_idx < len(lines):
        gt = lines[gt_line_idx].find(">", search_col)
        if gt != -1:
            break
        gt_line_idx += 1
        search_col = 0
    if gt == -1:
        return 0, "", ""
    end_col = gt + 1

    target_line = lines[gt_line_idx]
    html_lines = lines[start:gt_line_idx] + [target_line[:end_col]]
    html = "\n".join(html_lines).strip()
    trailing = target_line[end_col:]
    return (gt_line_idx - start + 1), html, trailing


def _consume_pipe_table(
    lines: list[str], start: int, code_lines: frozenset[int]
) -> tuple[int, list[list[str]], list[list[str]] | None]:
    """Parse a GFM pipe table whose header is ``lines[start]`` and delimiter is
    ``lines[start+1]``. Returns ``(consumed, body_rows, header_grid)``.

    A body row is a following line containing a ``|`` unless it starts an ATX
    heading or code fence recognized by ``extract_markdown``, or is one of the
    block parser's confirmed indented-code lines (``code_lines``): an indented
    table example after a real table is code, not more body rows. An escaped
    pipe counts as cell content once the table is established. This subset
    still requires a pipe in each body row and does not detect all GFM block
    types. Rows keep the cell count they were written with, shorter or longer
    than the header; the IR builder pads every row, header included, to the
    widest one."""
    header = _split_pipe_row(lines[start])
    body: list[list[str]] = []
    j = start + 2  # skip header + delimiter
    while j < len(lines):
        line = lines[j]
        if (
            j in code_lines
            or "|" not in line
            or _HEADING_RE.match(line)
            or _FENCE_RE.match(line.rstrip())
        ):
            break
        body.append(_split_pipe_row(line))
        j += 1
    return (j - start), body, [header] if header else None
