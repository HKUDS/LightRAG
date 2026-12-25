"""Unit tests for ``lightrag.parser.markdown.extract`` (pure extraction).

Locks in the supported-subset contract: ATX heading splitting, fenced-code
suppression, pipe / HTML table recognition with headers, block-level ``$$``
math (and inline ``$`` left alone), and inline image resolution via a stubbed
resolver.
"""

from __future__ import annotations

import itertools
import random
import re
import time
import tracemalloc
from collections.abc import Callable

import pytest

from lightrag.parser.markdown import extract as extract_module
from lightrag.parser.markdown.extract import (
    PREFACE_HEADING,
    ResolvedImage,
    _PAREN_SOURCE_MAX_CHARS,
    _has_unescaped_pipe,
    _replace_inline_images,
    _split_pipe_row,
    extract_markdown,
)
from lightrag.parser.markdown.parser import _svg_length_px


pytestmark = pytest.mark.offline


def _reference_tail_end(line: str, source_end: int) -> int | None:
    index = source_end
    while index < len(line) and line[index].isspace():
        index += 1
    if index < len(line) and line[index] == ")":
        return index + 1
    if index == source_end or index >= len(line) or line[index] != '"':
        return None
    index = line.find('"', index + 1)
    if index < 0:
        return None
    index += 1
    while index < len(line) and line[index].isspace():
        index += 1
    return index + 1 if index < len(line) and line[index] == ")" else None


def _reference_match(line: str, start: int) -> tuple[int, str] | None:
    alt_end = line.find("]", start + 2)
    if alt_end < 0 or line[alt_end + 1 : alt_end + 2] != "(":
        return None
    source_start = alt_end + 2
    while source_start < len(line) and line[source_start].isspace():
        source_start += 1
    if source_start >= len(line):
        return None
    if line[source_start] == "<":
        angle_end = line.find(">", source_start + 1)
        while angle_end >= 0 and _reference_escaped(line, angle_end):
            angle_end = line.find(">", angle_end + 1)
        if angle_end >= 0:
            end = _reference_tail_end(line, angle_end + 1)
            if end is not None:
                return end, line[source_start : angle_end + 1]
    depth = 0
    source_end = source_start
    while source_end < len(line) and not line[source_end].isspace():
        if not _reference_escaped(line, source_end):
            if line[source_end] == "(":
                depth += 1
            elif line[source_end] == ")":
                if depth == 0:
                    break
                depth -= 1
        source_end += 1
    if source_end == source_start or depth != 0:
        return None
    end = _reference_tail_end(line, source_end)
    return None if end is None else (end, line[source_start:source_end])


_REFERENCE_CANDIDATE_RE = re.compile(r"`+|!\[")
_REFERENCE_BACKTICKS_RE = re.compile(r"`+")


def _reference_escaped(line: str, index: int) -> bool:
    backslashes = len(line[:index]) - len(line[:index].rstrip("\\"))
    return backslashes % 2 == 1


def _reference_skip_backticks(line: str, run: re.Match[str]) -> int:
    opener_start = run.start() + _reference_escaped(line, run.start())
    length = run.end() - opener_start
    if length:
        for closer in _REFERENCE_BACKTICKS_RE.finditer(line, run.end()):
            if closer.end() - closer.start() == length:
                return closer.end()
    return run.end()


def _reference_alt_end_is_literal(line: str, start: int) -> bool:
    alt_end = line.find("]", start + 2)
    if alt_end < 0:
        return False
    if _reference_escaped(line, alt_end):
        return True
    scan = start + 2
    while run := _REFERENCE_BACKTICKS_RE.search(line, scan, alt_end):
        scan = _reference_skip_backticks(line, run)
        if scan > alt_end:
            return True
    return False


def _reference_replace_inline_images(line: str) -> str:
    """The strict image grammar, written naively (quadratic, no caches).

    It is the oracle for the scanner's cached searches, code spans and
    escapes included. It has no lenient retry, so it is only valid for lines
    without an image file extension.
    """
    parts: list[str] = []
    position = 0
    cursor = 0
    while candidate := _REFERENCE_CANDIDATE_RE.search(line, cursor):
        start = candidate.start()
        if candidate.group() != "![":
            cursor = _reference_skip_backticks(line, candidate)
            continue
        matched = None
        if not _reference_escaped(line, start) and not (
            _reference_alt_end_is_literal(line, start)
        ):
            matched = _reference_match(line, start)
        if matched is None:
            cursor = start + 2
            continue
        end, src = matched
        parts.append(line[position:start])
        parts.append(f"<{src}>")
        position = cursor = end
    parts.append(line[position:])
    return "".join(parts)


class _StubResolver:
    """Resolves ``http(s)`` → external link, everything else → local bytes."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def resolve(self, src: str) -> ResolvedImage:
        self.calls.append(src)
        if src.startswith(("http://", "https://")):
            return ResolvedImage(kind="external", url=src, fmt="png")
        return ResolvedImage(
            kind="local",
            asset_ref="sha:" + src,
            data=b"BYTES:" + src.encode(),
            suggested_name="img.png",
            fmt="png",
        )


def _scan_time_ratio(
    small: str,
    large: str,
    scan: Callable[[str], object] = lambda line: _replace_inline_images(
        line, lambda src: src
    ),
) -> float:
    """How much longer ``large`` takes to ``scan`` than ``small``.

    Timing on a shared machine is noisy in one direction only: a scan can be
    delayed, never sped up. So each line is timed by its fastest scan, and the
    lowest ratio of a few attempts is returned. An eightfold input that
    scanned quadratically would still give about 64 every time.
    """

    def fastest(line: str) -> float:
        best = float("inf")
        for _ in range(5):
            started = time.perf_counter()
            scan(line)
            best = min(best, time.perf_counter() - started)
        return best

    ratio = float("inf")
    for _ in range(3):
        ratio = min(ratio, fastest(large) / max(fastest(small), 1e-9))
        if ratio < 12:
            break
    return ratio


def _extract(md: str):
    return extract_markdown(md, image_resolver=_StubResolver())


@pytest.mark.parametrize(
    "indent",
    [
        pytest.param("", id="column-0"),
        # CommonMark allows up to three spaces before the opening ``#``.
        pytest.param(" ", id="one-space"),
        pytest.param("   ", id="three-spaces"),
    ],
)
def test_headings_split_blocks_and_track_parents(indent):
    md = (
        f"{indent}# A\nintro\n{indent}## B\nbody\n"
        # Four spaces make an indented code line, never a heading.
        "    # not a heading\n"
        f"{indent}### C\ndeep\n{indent}# D\nlast"
    )
    ex = _extract(md)
    summary = [(b["heading"], b["level"], b["parent_headings"]) for b in ex.blocks]
    assert summary == [
        ("A", 1, []),
        ("B", 2, ["A"]),
        ("C", 3, ["A", "B"]),
        ("D", 1, []),
    ]
    # Heading line is rendered into the block body (markdown-style).
    assert ex.blocks[0]["content"].startswith("# A")
    assert "    # not a heading" in ex.blocks[1]["content"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # An indented ``#`` line inside a list item is list-nested text, and
        # the paragraph after the list stays under the outer heading.
        pytest.param(
            "- item\n\n  # Nested\n\nTail\n", [("Main", [])], id="item-after-blank"
        ),
        # A column-0 line right after an item can be a lazy continuation of
        # its paragraph, so the list stays open.
        pytest.param(
            "1. step\nlazy line\n   # comment\n", [("Main", [])], id="lazy-continuation"
        ),
        # A column-0 paragraph after a blank line closes the list.
        pytest.param(
            "- item\n\nAfter the list.\n  ## Next\nbody\n",
            [("Main", []), ("Next", ["Main"])],
            id="closed-by-paragraph",
        ),
        # A column-0 fence can interrupt the item's paragraph, too.
        pytest.param(
            "- step\n```py\n# code\n```\n  ## Next\nbody\n",
            [("Main", []), ("Next", ["Main"])],
            id="closed-by-fence",
        ),
        pytest.param(
            "- step\n\n  ~~~\n  code\n  ~~~\n  ## Nested\n",
            [("Main", [])],
            id="list-nested-fence",
        ),
        # A column-0 heading closes the list without a blank line.
        pytest.param(
            "- item\n## Sub\n  ### Deep\nbody\n",
            [("Main", []), ("Sub", ["Main"]), ("Deep", ["Main", "Sub"])],
            id="closed-by-heading",
        ),
    ],
)
def test_indented_heading_inside_a_list_stays_text(body, expected):
    ex = _extract(f"# Main\n\n{body}")
    assert [(b["heading"], b["parent_headings"]) for b in ex.blocks] == expected
    # Every source line survives in some block's content.
    content = "\n".join(b["content"] for b in ex.blocks)
    assert all(line.strip() in content for line in body.splitlines())


_FRONT_MATTER = "---\ntitle: Guide\n# draft: true\ntags:\n  # tag list\n\n  - a\n"


@pytest.mark.parametrize(
    ("md", "headings", "preface"),
    [
        # YAML comments, column 0 or indented, are no headings; the block stays
        # verbatim, blank line included, at the start of the preface.
        pytest.param(
            _FRONT_MATTER + "---\n# Intro\ntext\n",
            ["Intro"],
            _FRONT_MATTER + "---",
            id="front-matter",
        ),
        pytest.param(
            _FRONT_MATTER + "...\n# Intro\ntext\n",
            ["Intro"],
            _FRONT_MATTER + "...",
            id="dots-closer",
        ),
        # A document may open with a thematic break: a line that is no
        # ``key:`` line, such as a quote or a list item holding a colon, means
        # the block is no front matter.
        pytest.param(
            "---\n# Intro\n> Phase: production\n---\n## Details\nBody\n",
            ["Intro", "Details"],
            "---",
            id="thematic-break",
        ),
        pytest.param(
            "---\n# Intro\n1. Step: deploy\n---\nBody\n",
            ["Intro"],
            "---",
            id="ordered-list-item",
        ),
        # Comments alone are no mapping.
        pytest.param(
            "---\n# Only a comment\n---\nbody\n",
            ["Only a comment"],
            "---",
            id="no-key",
        ),
        pytest.param(
            "---\ntitle: Guide\n# Real heading\n",
            ["Real heading"],
            "---\ntitle: Guide",
            id="unclosed",
        ),
        pytest.param(
            "intro\ntitle: Guide\n# Real heading\n---\n",
            ["Real heading"],
            "intro\ntitle: Guide",
            id="not-on-first-line",
        ),
    ],
)
def test_front_matter_stays_verbatim_preface_text(md, headings, preface):
    ex = _extract(md)
    assert [b["heading"] for b in ex.blocks] == [PREFACE_HEADING, *headings]
    assert ex.blocks[0]["content"] == preface


@pytest.mark.parametrize("heading", ["#", "# ", "# ###"])
def test_empty_heading_ends_the_previous_section(heading):
    ex = _extract(f"# Old\nintro\n{heading}\nnew section\n## Child\nbody")
    assert [b["heading"] for b in ex.blocks] == ["Old", "", "Child"]
    assert ex.blocks[1]["content"].endswith("new section")
    assert ex.blocks[2]["parent_headings"] == []


def test_skipped_heading_levels_keep_same_level_headings_as_siblings():
    ex = _extract("# A\n### B\n### C")
    summary = [(b["heading"], b["parent_headings"]) for b in ex.blocks]
    assert summary == [
        ("A", []),
        ("B", ["A"]),
        ("C", ["A"]),
    ]


def test_content_before_first_heading_is_preface():
    ex = _extract("loose intro line\n\n# Real")
    assert ex.blocks[0]["heading"] == PREFACE_HEADING
    assert ex.blocks[0]["level"] == 0
    assert "loose intro line" in ex.blocks[0]["content"]


@pytest.mark.parametrize(
    ("lead", "opener", "inner", "closer"),
    [
        pytest.param("", "", "", "", id="top-level"),
        # Three columns is still an ordinary fence: column-0 lines stay inside.
        pytest.param("", "   ", "", "", id="three-spaces"),
        # List-nested fences. The extractor has no list model, so the closer
        # may sit deeper than the opener, and an opener indented past three
        # columns may have its body and closer at the list content column.
        pytest.param("- Example:\n\n", "   ", "  ", "     ", id="list-deep-closer"),
        pytest.param("- Example:\n\n", "    ", "  ", "  ", id="list-ragged"),
    ],
)
def test_fenced_code_suppresses_all_detection(lead, opener, inner, closer):
    # Every marker that must not end the fence is followed by a line that
    # would become a payload if it did: the opener (by the table rows), a
    # shorter run (by the equation), the other char (by the heading) and an
    # info string (by the image).
    body = [
        "| not | table |",
        "| --- | --- |",
        "```",
        "$$ not eq $$",
        "~~~~",
        "# not a heading",
        "````text",
        "![x](no.png)",
    ]
    # The list item goes on after the fence: its image is a real payload.
    tail = "\n    ![after](after.png)\n" if lead else ""
    md = (
        f"# H\n{lead}{opener}````python\n"
        + "".join(f"{inner}{line}\n" for line in body)
        + f"{closer}````\n{tail}# After\n"
    )
    ex = _extract(md)
    # Only the real headings produced blocks: the fence closed before ``After``
    # and its content stayed verbatim.
    assert [block["heading"] for block in ex.blocks] == ["H", "After"]
    assert not ex.tables and not ex.equations
    assert [d["src"] for d in ex.drawings.values()] == (["after.png"] if lead else [])
    assert "# not a heading" in ex.blocks[0]["content"]
    assert "$$ not eq $$" in ex.blocks[0]["content"]


@pytest.mark.parametrize(
    ("md", "expected_srcs", "expected_headings"),
    [
        pytest.param(
            "<pre>\n# fake\n![pic](a.png)\n</pre>\n# Real\n![real](b.png)",
            ["b.png"],
            ["Preface/Uncategorized", "Real"],
            id="heading-and-image-after-block",
        ),
        pytest.param(
            "<pre>\n![pic](unclosed.png)",
            [],
            ["Preface/Uncategorized"],
            id="unclosed-pre-consumes-to-eof",
        ),
        pytest.param(
            ">\t<pre>\n>\t![pic](tabbed.png)\n>\t</pre>",
            [],
            ["Preface/Uncategorized"],
            id="tab-indented-blockquote-pre",
        ),
        pytest.param(
            "x\u2028y\n\n<pre>\n</pre>![pic](a.png)\n",
            [],
            ["Preface/Uncategorized"],
            id="separator-before-html-block",
        ),
        pytest.param(
            "---\ntitle: x\n  <pre>\n---\n# Heading\nx < y\n![real](b.png)\n",
            ["b.png"],
            ["Preface/Uncategorized", "Heading"],
            id="front-matter-block-scalar-not-html-block",
        ),
        pytest.param(
            # The <div> block holds the first marker, so the block parser sees
            # no fence and reads the <pre> as open to the end.  To the
            # extractor that <pre> is fenced code, so it opens no block.
            "<div>\n```\n\n<pre>\n```\n\n# Real\n![real](real.png)\n",
            ["real.png"],
            ["Preface/Uncategorized", "Real"],
            id="opener-inside-extractor-fence",
        ),
        pytest.param(
            # The equation consumes the <pre> opener the block parser saw.
            "$$\n<pre>\n$$\n\n# Real\n![real](real.png)\n",
            ["real.png"],
            ["Preface/Uncategorized", "Real"],
            id="opener-consumed-by-equation",
        ),
        pytest.param(
            # The fence the first block opens runs over the second opener;
            # the first block's range must not carry on into the second's.
            "<pre>\n~~~\n</pre>\n\n<pre>\n~~~\n\n# Real\n![real](real.png)\n",
            ["real.png"],
            ["Preface/Uncategorized", "Real"],
            id="block-ends-inside-its-own-fence",
        ),
        pytest.param(
            # An equation, an HTML table and a pipe table inside the block are
            # still consumed whole: the fence markers in the first two open
            # no fence, and the table row opens no list.
            "<pre>\n$$\n~~~~~\n$$\n<table><tr><td>\n```\n</td></tr></table>\n"
            "| a | b |\n| --- | --- |\n- item | x\n</pre>\n  ## Real\n![real](real.png)\n",
            ["real.png"],
            ["Preface/Uncategorized", "Real"],
            id="payloads-inside-block-are-still-consumed",
        ),
        pytest.param(
            # A heading line inside the block is kept as one line: it must not
            # become the header of a pipe table that swallows the list item.
            "<!--\n# a | b\n| --- | --- |\n- item | x\n-->\n  ## Next\n",
            [],
            ["Preface/Uncategorized"],
            id="heading-inside-block-starts-no-table",
        ),
        pytest.param(
            # A table that starts in the block and closes after it is read as
            # before, and so is the text after it on the closing line.
            "<!--\n<table><tr><td>a\n-->\n</td></tr></table>![real](real.png)\n",
            ["real.png"],
            ["Preface/Uncategorized"],
            id="table-running-past-block-end",
        ),
    ],
)
def test_literal_html_block_boundaries_keep_real_content(
    md, expected_srcs, expected_headings
):
    ex = _extract(md)
    assert [d["src"] for d in ex.drawings.values()] == expected_srcs
    assert [block["heading"] for block in ex.blocks] == expected_headings


@pytest.mark.parametrize(
    ("md", "expected_srcs", "expected_tables"),
    [
        pytest.param(
            "<div>\n<table><tr><td>Engine</td><td>native</td></tr></table>\n</div>",
            [],
            1,
            id="div-wrapped-table",
        ),
        pytest.param(
            '<div align="center">\n![logo](logo.png)\n</div>',
            ["logo.png"],
            0,
            id="image-inside-div",
        ),
        pytest.param(
            "<preview>\n![pic](preview.png)\n</preview>",
            ["preview.png"],
            0,
            id="preview-is-not-pre",
        ),
    ],
)
def test_html_block_types_six_and_seven_keep_existing_extraction(
    md, expected_srcs, expected_tables
):
    """Types 6–7 are not raw text: their images/tables keep resolving as before."""
    # The comment makes the document a block-parse candidate, so the type of
    # each html_block decides, not the cheap pre-filter.
    ex = _extract(md + "\n\n<!-- note -->\n")
    assert [d["src"] for d in ex.drawings.values()] == expected_srcs
    assert len(ex.tables) == expected_tables


@pytest.mark.parametrize("indent", ["    ", "\t"], ids=["four-spaces", "tab"])
def test_deeper_fence_markers_stay_inside_a_fence(indent):
    """A fence example in a docstring does not close the block around it."""
    md = (
        "# API\n\n"
        "```python\n"
        "def f():\n"
        f'{indent}"""Run it.\n\n'
        f"{indent}```\n"
        f"{indent}| a | b |\n"
        f"{indent}| --- | --- |\n"
        f"{indent}```\n"
        f'{indent}"""\n\n'
        "# a comment, not a heading\n"
        "```\n\n"
        "# Changelog\n\n"
        "| Version | Note |\n"
        "| --- | --- |\n"
        "| 1.0 | first |\n"
    )
    ex = _extract(md)
    assert [block["heading"] for block in ex.blocks] == ["API", "Changelog"]
    assert "# a comment, not a heading" in ex.blocks[0]["content"]
    (table,) = ex.tables.values()
    assert table["rows"] == [["1.0", "first"]]


def test_tilde_fence_supported():
    md = "# H\n~~~\n## still code\n~~~\nafter"
    ex = _extract(md)
    assert len(ex.blocks) == 1
    assert "## still code" in ex.blocks[0]["content"]


def test_one_line_backtick_code_span_does_not_open_a_fence():
    """A backtick run followed by text holding a backtick is an inline code
    span, not a fence opener, so it must not swallow the rest of the file."""
    md = "# Install\n```pip install lightrag```\n## Usage\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    ex = _extract(md)
    assert [b["heading"] for b in ex.blocks] == ["Install", "Usage"]
    assert "```pip install lightrag```" in ex.blocks[0]["content"]
    assert len(ex.tables) == 1


@pytest.mark.parametrize(
    "indent",
    [
        pytest.param("    ", id="four-spaces"),
        # A tab reaches column four, so it over-indents the opener too.
        pytest.param("\t", id="tab"),
    ],
)
def test_indented_fence_example_preserves_later_heading_and_table(indent):
    md = (
        "# Installation\n\n"
        f"{indent}```python\n"
        f"{indent}import lightrag\n"
        f"{indent}| a | b |\n"
        f"{indent}| --- | --- |\n"
        f"{indent}![example](missing.png)\n\n"
        # A column-0 fence is a block of its own, not the example's closer.
        "```\n## not a heading\n```\n\n"
        "## Usage\n\n"
        "| Mode | Value |\n"
        "| --- | --- |\n"
        "| Engine | native |\n"
    )
    ex = _extract(md)
    assert [block["heading"] for block in ex.blocks] == ["Installation", "Usage"]
    # The example stays verbatim up to the dedent: no payload from it.
    assert f"{indent}```python\n{indent}import lightrag" in ex.blocks[0]["content"]
    assert f"{indent}![example](missing.png)" in ex.blocks[0]["content"]
    assert not ex.drawings
    (table,) = ex.tables.values()
    assert table["rows"] == [["Engine", "native"]]


@pytest.mark.parametrize(
    ("md", "rows", "header", "literals"),
    [
        # CRLF line ends, and an indented image right after the last row: the
        # block parser reads tables as this extractor does, so the line is
        # indented code, not a paragraph continuation, and stays literal.
        # Counting CRLF as two line ends would misplace it. The indented lines
        # between them are code as well, so none may become a body row of the
        # real table: the first holds only an escaped pipe, which must still
        # stop the row scan, and the indented table example after it must not
        # become a table.
        pytest.param(
            "| Name | Age |\r\n|------|-----|\r\n| Bob | 30 |\r\n| Sue | 25 |\r\n"
            "    echo a \\| b\r\n"
            "    | foo | bar |\r\n"
            "    | --- | --- |\r\n"
            "    | 3 | 4 |\r\n"
            "    ![t](t.png)\r\n",
            [["Bob", "30"], ["Sue", "25"]],
            [["Name", "Age"]],
            (
                "    echo a \\| b",
                "    | foo | bar |",
                "    | --- | --- |",
                "    | 3 | 4 |",
                "    ![t](t.png)",
            ),
            id="indented-code-after-table",
        ),
        # Real docs put a table under a numbered item; the block parser reads
        # it as a table inside the list, not as indented code, so the guard
        # keeps it.
        pytest.param(
            "6. **Server-side request limits**:\n\n"
            "     | Route | Ceiling |\n"
            "     |---|---|\n"
            "     | a | b |\n",
            [["a", "b"]],
            [["Route", "Ceiling"]],
            (),
            id="indented-table-in-list",
        ),
    ],
)
def test_pipe_table_with_header(md, rows, header, literals):
    resolver = _StubResolver()
    ex = extract_markdown(md, image_resolver=resolver)
    assert len(ex.tables) == 1
    (table,) = ex.tables.values()
    assert table["kind"] == "pipe"
    assert table["rows"] == rows
    assert table["header"] == header
    assert resolver.calls == []
    for literal in literals:
        assert literal in ex.blocks[0]["content"]


@pytest.mark.parametrize(
    ("fence", "heading_indent"),
    [
        pytest.param("", "", id="heading"),
        # An indented ATX heading ends the table too.
        pytest.param("", "  ", id="indented-heading"),
        pytest.param("```", "", id="backtick-fence"),
        pytest.param("~~~", "", id="tilde-fence"),
    ],
)
def test_pipe_table_stops_at_heading_or_fence_with_pipe(fence, heading_indent):
    code_block = f"{fence}text title=day|night\none | two\n{fence}\n" if fence else ""
    md = (
        "# Regional inventory\n"
        "| Item | Quantity |\n"
        "| --- | --- |\n"
        "| # Available | 2 |\n"
        f"{code_block}"
        f"{heading_indent}## Delivery | Next steps\n"
        "Confirm the shipment date.\n"
    )
    ex = _extract(md)

    (table,) = ex.tables.values()
    assert table["rows"] == [["# Available", "2"]]
    assert [block["heading"] for block in ex.blocks] == [
        "Regional inventory",
        "Delivery | Next steps",
    ]
    assert ex.blocks[1]["parent_headings"] == ["Regional inventory"]
    if code_block:
        assert code_block.rstrip() in ex.blocks[0]["content"]
    assert "Confirm the shipment date." in ex.blocks[1]["content"]


def test_pipe_table_requires_delimiter_row():
    # A pipe-containing line with no delimiter row underneath is plain text.
    md = "| just | text |\nnot a delimiter\n"
    ex = _extract(md)
    assert not ex.tables


def test_pipe_line_over_thematic_break_is_not_a_table():
    # A pipe-containing paragraph followed by a bare ``---`` (thematic break /
    # setext underline) has mismatched column counts (2 vs 1) and so is NOT a
    # GFM table — it must stay plain text rather than be misrecognised.
    md = "foo | bar\n---\nnext paragraph\n"
    ex = _extract(md)
    assert not ex.tables
    assert "foo | bar" in ex.blocks[0]["content"]


def test_pipe_table_column_count_must_match_header():
    # Delimiter row column count differs from the header → not a table.
    md = "| a | b | c |\n| --- | --- |\n| 1 | 2 | 3 |\n"
    ex = _extract(md)
    assert not ex.tables


def test_pipe_table_escaped_pipe_is_cell_text():
    # ``\|`` is content, not a column separator, so the row keeps the header's
    # column count instead of silently shifting values under the wrong header.
    md = "| h1 | h2 |\n| --- | --- |\n| a \\| b | c |\n"
    ex = _extract(md)
    (table,) = ex.tables.values()
    assert table["header"] == [["h1", "h2"]]
    assert table["rows"] == [["a | b", "c"]]


def test_pipe_table_escaped_pipe_in_header_keeps_table():
    # An escaped pipe in the header must not inflate its column count, or the
    # delimiter row stops matching and the table is not recognised at all.
    md = "| a \\| b | h2 |\n| --- | --- |\n| 1 | 2 |\n"
    ex = _extract(md)
    (table,) = ex.tables.values()
    assert table["header"] == [["a | b", "h2"]]
    assert table["rows"] == [["1", "2"]]


def test_escaped_pipe_only_line_over_thematic_break_is_not_a_table():
    # With no unescaped ``|`` the line has no column separator at all, so it is
    # a paragraph, even though its single cell matches the one-cell ``---``.
    md = "foo \\| bar\n---\nnext paragraph\n"
    ex = _extract(md)
    assert not ex.tables
    assert "foo \\| bar" in ex.blocks[0]["content"]


def test_escaped_pipe_only_line_stays_in_the_table_body():
    # Escaping is content-level. Once the delimiter row has established the
    # table, a line whose only pipe is escaped is still a body row -- GFM keeps
    # it, as one cell padded to the header width. Requiring an unescaped ``|``
    # here would move table data out into a paragraph; only the header gate,
    # where no table is established yet, may demand structural evidence.
    md = "| h1 | h2 |\n| --- | --- |\n| a | b |\ntail \\| text\n"
    ex = _extract(md)
    (table,) = ex.tables.values()
    assert table["rows"] == [["a", "b"], ["tail | text"]]
    assert "tail \\| text" not in ex.blocks[0]["content"]


def test_escaped_backslash_body_row_splits_into_two_cells():
    # ``\\|`` is an escaped backslash followed by a real separator, so the row
    # carries two cells and the backslash stays in the first one.
    md = "| h1 | h2 |\n| --- | --- |\n| a | b |\nc \\\\| d\n"
    ex = _extract(md)
    (table,) = ex.tables.values()
    assert table["rows"] == [["a", "b"], ["c \\", "d"]]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("foo", False),
        ("a | b", True),
        ("| foo |", True),  # a one-column table still carries separators
        ("a \\| b", False),  # escaped pipe: cell content, no separator
        ("a \\\\| b", True),  # escaped backslash, then a real separator
        ("a \\\\\\| b", False),  # escaped backslash, then an escaped pipe
    ],
)
def test_has_unescaped_pipe_agrees_with_the_row_splitter(line, expected):
    # The table gate and the row splitter read one scan, so they cannot
    # disagree about what an escape is; this pins the rule both of them see.
    # The prepended ``|`` absorbs the splitter's opening-pipe strip, leaving a
    # cell count that reflects exactly the separators in ``line``.
    assert _has_unescaped_pipe(line) is expected
    assert (len(_split_pipe_row("|" + line)) > 1) is expected


def test_html_table_captured_verbatim_spanning_lines():
    md = (
        "<table>\n"
        "<thead><tr><th>K</th></tr></thead>\n"
        "<tbody><tr><td>a</td></tr></tbody>\n"
        "</table>\n"
    )
    ex = _extract(md)
    assert len(ex.tables) == 1
    (table,) = ex.tables.values()
    assert table["kind"] == "html"
    assert "<thead>" in table["html"] and "</table>" in table["html"]


def test_html_table_preserves_same_line_trailing_text():
    ex = _extract("<table><tr><td>a</td></tr></table> trailing prose")

    (table,) = ex.tables.values()
    assert table["html"] == "<table><tr><td>a</td></tr></table>"
    assert ex.blocks[0]["content"].endswith(" trailing prose")


def test_html_table_preserves_trailing_text_after_multiline_close():
    ex = _extract("<table>\n<tr><td>a</td></tr>\n</table> trailing prose")

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert ex.blocks[0]["content"].endswith(" trailing prose")


def test_html_table_preserves_trailing_text_after_unicode_content():
    ex = _extract("<table><tr><td>İ</td></tr></table>tail")

    (table,) = ex.tables.values()
    assert table["html"] == "<table><tr><td>İ</td></tr></table>"
    assert ex.blocks[0]["content"].endswith("tail")


def test_html_table_ignores_closing_tag_text_inside_attribute():
    ex = _extract('<table data-note="</table>"><tr><td>a</td></tr></table> tail')

    (table,) = ex.tables.values()
    assert table["html"] == ('<table data-note="</table>"><tr><td>a</td></tr></table>')
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_ignores_quotes_inside_comments():
    ex = _extract("<table><!-- don't remove --><tr><td>a</td></tr></table> tail")

    (table,) = ex.tables.values()
    assert table["html"] == ("<table><!-- don't remove --><tr><td>a</td></tr></table>")
    assert ex.blocks[0]["content"].endswith(" tail")


@pytest.mark.parametrize(
    "html",
    [
        # A </table> inside an inert <template> closes no table.
        "<table><tr><td><template></table></template></td></tr></table>",
        # A <table> inside one opens no nested table, so the outer one still
        # closes at its own </table> instead of staying open forever.
        "<table><tr><td><template><table></template></td></tr></table>",
        # The </table> follows an inner </template> but is still inside the
        # outer one: only a depth counter keeps it inert.
        "<table><tr><td><template><template>x</template></table></template>"
        "</td></tr></table>",
    ],
    ids=["inert-close", "inert-open", "nested-template"],
)
def test_html_table_ignores_tags_inside_inert_template(html):
    ex = _extract(html + " tail")

    (table,) = ex.tables.values()
    assert table["html"] == html
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_processes_inline_image_in_trailing_text():
    resolver = _StubResolver()
    ex = extract_markdown(
        "<table><tr><td>a</td></tr></table> ![plot](plot.png)",
        image_resolver=resolver,
    )

    assert len(ex.drawings) == 1
    assert resolver.calls == ["plot.png"]
    assert "![plot](plot.png)" not in ex.blocks[0]["content"]


def test_html_table_ignores_unmatched_quote_inside_textarea():
    """Codex finding: an apostrophe inside RCDATA content (textarea/title)
    must not be tracked as an attribute quote -- it previously left the
    parser's quote-tracking state open indefinitely, swallowing the real
    </table> that followed."""
    ex = _extract(
        "<table>\n<tr><td><textarea>x<y's value</textarea></td></tr>\n</table> tail"
    )

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert "<y's value</textarea>" in table["html"]
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_raw_mode_waits_for_opening_tag_to_close():
    """A decoy closing sequence inside the textarea's own opening-tag
    attributes (still ordinary markup, quote-tracked as normal) must not be
    mistaken for the real content boundary -- raw mode must not begin until
    that opening tag's own unquoted ">" is reached."""
    ex = _extract(
        '<table><textarea data-note="</textarea>">x<y\'s value</textarea></table> tail'
    )

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert 'data-note="</textarea>">x<y\'s value</textarea>' in table["html"]
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_raw_mode_closing_tag_split_across_lines():
    """A raw-text closing tag broken by a line break, e.g. </textarea then a
    bare > on the next line, is still valid HTML and must still be found --
    a per-line search would miss it and lose the rest of the document."""
    ex = _extract("<table><textarea>x</textarea\n>\n</table> tail")

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_tag_name_split_across_lines_is_not_recognized():
    """A line break inside a tag NAME itself (as opposed to the whitespace
    before ">") is not valid HTML -- a real tokenizer has no "</textarea"
    substring to match here, so the element never closes and the table is
    left as plain text, same as any other genuinely unclosed table."""
    ex = _extract("<table><textarea>x</texta\nrea></table> tail")

    assert not ex.tables
    assert ex.blocks[0]["content"] == "<table><textarea>x</texta\nrea></table> tail"


def test_html_table_ignores_closing_tag_text_inside_cdata():
    """Codex finding: a bare ">" inside foreign-content CDATA (e.g. an <svg>
    cell) must not end a fake in_tag state and expose a literal
    "</table>"-shaped string inside the payload as the real close."""
    ex = _extract(
        "<table><tr><td><svg><![CDATA[x > </table> y]]></svg></td></tr></table> tail"
    )

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert "<![CDATA[x > </table> y]]>" in table["html"]
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_tracks_nested_same_line_table_depth():
    """Codex finding: a same-line nested table's inner </table> must not be
    accepted as the outer block's close. The nested table's own structure is
    never separately parsed -- it stays verbatim inside the captured html,
    same as everything else this parser doesn't specially understand."""
    ex = _extract("<table><tr><td><table>x</table></td></tr></table> tail")

    (table,) = ex.tables.values()
    assert table["html"] == "<table><tr><td><table>x</table></td></tr></table>"
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_requires_boundary_after_raw_element_name():
    """Codex finding: a custom/namespaced tag like <textarea:widget> must not
    trigger raw mode just because its name starts with a known raw-mode
    element name -- only a real boundary (whitespace, "/" or ">") after the
    matched name counts."""
    ex = _extract("<table><textarea:widget>x</textarea:widget></table> tail")

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_ignores_tag_like_text_inside_script():
    """RCDATA/raw-text elements (script here) must not have their content
    scanned for tags either -- a literal </table>-shaped string inside
    <script> content must not be mistaken for the real closing tag."""
    ex = _extract(
        '<table><tr><td><script>if (a < b) { x.close("</table>"); }</script>'
        "</td></tr></table> tail"
    )

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert 'x.close("</table>")' in table["html"]
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_ignores_quote_inside_style():
    """Same unmatched-quote hazard as textarea, for the other raw-text
    element (style)."""
    ex = _extract(
        '<table><tr><td><style>content: "it\'s";</style></td></tr></table> tail'
    )

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert 'content: "it\'s";' in table["html"]
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_recognizes_second_same_line_table():
    """Codex finding: a second supported table on the same line as the
    first's close must not be swallowed as inline prose -- the targeted
    table-only suffix retry gives it its own entry too."""
    ex = _extract("<table>A</table><table>B</table>")

    assert [t["html"] for t in ex.tables.values()] == [
        "<table>A</table>",
        "<table>B</table>",
    ]
    (ref1, ref2) = ex.tables.keys()
    assert (
        ex.blocks[0]["content"] == f'<mdtable ref="{ref1}"/>\n<mdtable ref="{ref2}"/>'
    )


def test_html_table_ignores_non_ascii_tag_open():
    """Codex finding: a non-ASCII letter after "<" (e.g. "<é") must not
    be treated as a tag opener -- Python's str.isalpha() is true for it, but
    real HTML tag names start with an ASCII letter only. Before the fix this
    entered a fake in_tag state, mistook the following apostrophe for a
    quote, and swallowed the real closing tag."""
    ex = _extract("<table><td>x <é's text</td></table> tail")

    (table,) = ex.tables.values()
    assert table["html"] == "<table><td>x <é's text</td></table>"
    assert ex.blocks[0]["content"].endswith(" tail")


def test_html_table_trailing_suffix_does_not_gain_line_anchored_semantics():
    """Codex finding: re-queuing the suffix as a "line" must not let it open
    a fence or start a heading it never was in the source -- only another
    same-line table gets the special-cased retry; everything else goes
    through plain inline-image resolution like before."""
    ex = _extract("<table>A</table># literal")
    assert ex.blocks[0]["heading"] == PREFACE_HEADING
    assert ex.blocks[0]["content"].endswith("# literal")
    assert len(ex.blocks) == 1  # no second, heading-split block

    ex2 = _extract("<table>A</table>```\n# actual heading")
    assert ex2.blocks[0]["heading"] == PREFACE_HEADING
    assert ex2.blocks[0]["content"].endswith("```")
    assert ex2.blocks[1]["heading"] == "actual heading"  # not swallowed by a fence


@pytest.mark.parametrize("tag", ["textarea", "title"])
def test_html_table_ignores_comment_marker_inside_rcdata(tag: str):
    """RCDATA content must not be scanned for HTML comments either -- a
    literal <!-- must stay text rather than open a never-closing comment."""
    ex = _extract(
        f"<table><tr><td><{tag}>a <!-- not a comment</{tag}></td></tr></table> tail"
    )

    (table,) = ex.tables.values()
    assert table["html"].endswith("</table>")
    assert f"<!-- not a comment</{tag}>" in table["html"]
    assert ex.blocks[0]["content"].endswith(" tail")


def test_block_equation_single_and_multiline():
    # The tilde line is LaTeX spacing, not a fence: it stays equation body.
    md = (
        "$$ E = mc^2 $$\n\ntext\n\n$$\n\\sum x\n$$\n\n"
        "$$\na &= b \\\\\n~~~~&= c\n$$\n\n"
        # An escaped dollar before inline math is not a second ``$$`` span.
        "$$\\text{price: \\$$p$}$$\n\n# Next\n"
    )
    ex = _extract(md)
    latexes = list(ex.equations.values())
    assert len(latexes) == 4
    assert "\\text{price: \\$$p$}" in latexes
    assert "E = mc^2" in latexes
    assert "\\sum x" in latexes
    assert "a &= b \\\\\n~~~~&= c" in latexes
    assert ex.blocks[-1]["content"] == "# Next"


def test_inline_dollar_not_recognized_as_equation():
    ex = _extract("cost is $5 and $10 today")
    assert not ex.equations
    assert "$5" in ex.blocks[0]["content"]


@pytest.mark.parametrize(
    "line",
    [
        "$$E = mc^2$$ relates mass and energy.",
        # Ends in ``$$`` like a one-line block, but closes the first span
        # before that: the prose must not become LaTeX.
        "$$E = mc^2$$ and $$p = mv$$",
    ],
    ids=["prose-after", "second-span-after"],
)
def test_display_math_followed_by_prose_does_not_open_a_block(line):
    md = f"# A\n{line}\n## B\n$$\np = mv\n$$\n"
    ex = _extract(md)
    assert [b["heading"] for b in ex.blocks] == ["A", "B"]
    assert list(ex.equations.values()) == ["p = mv"]
    assert ex.blocks[0]["content"] == f"# A\n{line}"


@pytest.mark.parametrize(
    "md",
    [
        "$$\nE = mc^2\nno closing",
        # A closing fence after the `$$` opener: the fence must open, not be
        # consumed as equation body that closes on the `$$` inside it.
        "$$ orphan\n\n```text\n$$\n```\n",
    ],
    ids=["no-closing", "fence-before-closing"],
)
def test_unclosed_block_equation_is_plain_text(md):
    ex = _extract(md)

    assert not ex.equations
    assert ex.blocks[0]["content"] == md.strip()


@pytest.mark.parametrize(
    ("md", "payloads"),
    [
        pytest.param("<table><tr><td>a</td></tr>\n\n" * 200, 0, id="tables"),
        # Only the last opener is closed; the others stay text.
        pytest.param("<table>\n<tr>\n" * 200 + "</table>", 1, id="late-close"),
        pytest.param("<table>a</table><table>\n" * 200, 200, id="same-line-suffix"),
        # The first scan reads these tables as inert template content. Their
        # own scans must not take its word that nothing closes them.
        pytest.param(
            "<table><template>\n" + "<table>a\n</table>\n" * 200, 200, id="template"
        ),
        pytest.param("$$ x\n" * 400, 0, id="equations"),
        # The scan ends at the fence, so it says nothing about the last equation.
        pytest.param(
            "$$ x\n" * 400 + "```\n$$\n```\n$$\ny\n$$", 1, id="equations-then-fence"
        ),
    ],
)
def test_unclosed_openers_do_not_rescan_the_document(monkeypatch, md, payloads):
    """Each unclosed opener used to read every line up to the end again."""
    reads = 0
    finder = extract_module._HTMLTableBoundaryFinder
    feed, fence_re = finder.feed, extract_module._FENCE_RE

    def _counting_feed(self, data):
        nonlocal reads
        reads += 1
        feed(self, data)

    class _CountingFenceRe:
        """Counts the lines the main loop and the equation scan look at."""

        def match(self, line):
            nonlocal reads
            reads += 1
            return fence_re.match(line)

    monkeypatch.setattr(finder, "feed", _counting_feed)
    monkeypatch.setattr(extract_module, "_FENCE_RE", _CountingFenceRe())

    ex = _extract(md)

    assert len(ex.tables) + len(ex.equations) == payloads
    lines = len(md.splitlines())
    assert lines <= reads <= 8 * lines


def test_inline_image_local_and_external_and_dedup():
    md = "![a](one.png) and ![b](one.png) and ![c](http://x/y.png)"
    resolver = _StubResolver()
    ex = extract_markdown(md, image_resolver=resolver)
    # Three occurrences → three drawings; same local src deduped to one asset.
    assert len(ex.drawings) == 3
    assert len(ex.assets) == 1
    kinds = sorted(d["kind"] for d in ex.drawings.values())
    assert kinds == ["external", "local", "local"]
    # Asset dedup is by ``asset_ref`` in extract (the resolver itself owns any
    # per-src call caching), so the stub sees one call per occurrence.
    assert resolver.calls.count("one.png") == 2


def test_base64_src_not_echoed_into_drawing_src():
    md = "![x](data:image/png;base64,QUJD)"

    class _B64:
        def resolve(self, src):
            return ResolvedImage(
                kind="local",
                asset_ref="sha:b64",
                data=b"ABC",
                suggested_name="image.png",
                fmt="png",
            )

    ex = extract_markdown(md, image_resolver=_B64())
    (drawing,) = ex.drawings.values()
    assert drawing["src"] == ""


def test_reference_style_image_not_recognized():
    # ``![alt][id]`` reference-style is out of the supported subset.
    ex = _extract("![alt][id]\n\n[id]: real.png")
    assert not ex.drawings


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("before ![alt](image.png) after", "before <image.png> after"),
        ('![alt](<a b.png> "caption")', "<<a b.png>>"),
        ("![](<a>suffix)", "<<a>suffix>"),
        ("![broken ![nested](ok.png)", "<ok.png>"),
    ],
)
def test_inline_image_scanner_preserves_supported_image_grammar(line, expected):
    assert _replace_inline_images(line, lambda src: f"<{src}>") == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # Typora-style local path: spaces, no angle brackets.
        ("![alt](./my doc.assets/a.png)", "<./my doc.assets/a.png>"),
        ("a ![x](my doc/a b.JPG) b", "a <my doc/a b.JPG> b"),
        ('![x](my doc/a.png "the caption")', "<my doc/a.png>"),
        ("![x](  my doc/a.webp  )", "<my doc/a.webp>"),
        # Balanced parentheses inside such a path.
        ("![x](shots/shot (1).png)", "<shots/shot (1).png>"),
        # The first extension is followed by more path, so the source runs on.
        ("![x](a.png copy.png)", "<a.png copy.png>"),
        ("![x](pics (old.png) new.svg)", "<pics (old.png) new.svg>"),
        ("![x](a b.png) and ![y](c d.gif)", "<a b.png> and <c d.gif>"),
        ("![broken ![nested](a b.png)", "<a b.png>"),
    ],
)
def test_inline_image_scanner_accepts_bare_source_with_spaces(line, expected):
    assert _replace_inline_images(line, lambda src: f"<{src}>") == expected


@pytest.mark.parametrize(
    "line",
    [
        # No image extension: still not an image.
        "![alt](some words here)",
        "![alt](my doc/readme.md)",
        # The candidate's own parenthesis closes before any image extension,
        # so a later parenthetical or link is not swallowed into its source.
        "![alt](not an image) see (figure one.png)",
        "![alt](two words) and [a link](my pic.png)",
        # Unbalanced parentheses and quotes are not paths.
        "![alt](shot (1.png)",
        '![alt](my "doc".png)',
        '![alt](a b.png "unterminated)',
        # The extension must end the source.
        "![alt](my doc.png?raw=1 x)",
        "![alt](my doc.png extra)",
    ],
)
def test_inline_image_scanner_lenient_retry_leaves_non_images_alone(line):
    assert _replace_inline_images(line, lambda src: f"<{src}>") == line


def test_lenient_retry_sees_an_image_inside_an_earlier_tail():
    # Codex finding: ``old.png "...")`` is itself a valid source end plus
    # quoted title, and that title spans the real image. Looking for source
    # ends with one non-overlapping scan of the line hid the image's own end.
    line = '(old.png "![x](my pic.png)")'
    assert _replace_inline_images(line, lambda src: f"<{src}>") == (
        '(old.png "<my pic.png>")'
    )
    ex = _extract(line)
    (drawing,) = ex.drawings.values()
    assert drawing["src"] == "my pic.png"


def test_lenient_retry_does_not_reach_into_the_next_candidate():
    # The first candidate is rejected; its retry must stop at the next ``![``
    # so the second image is matched on its own, by the strict grammar.
    line = "![a](two words ![b](ok.png)"
    assert _replace_inline_images(line, lambda src: f"<{src}>") == (
        "![a](two words <ok.png>"
    )


def test_strict_grammar_wins_over_the_lenient_retry():
    # ``a.png`` already is a complete image; the retry must not extend it.
    line = "![x](a.png) trailing (b c.png)"
    assert _replace_inline_images(line, lambda src: f"<{src}>") == (
        "<a.png> trailing (b c.png)"
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # CommonMark: a bare destination may hold balanced parentheses.
        ("![x](shot(1).png)", "<shot(1).png>"),
        ("see ![x](a(b(c))d) end", "see <a(b(c))d> end"),
        ('![x](shot(1).png "caption")', "<shot(1).png>"),
        (
            "![x](https://en.wikipedia.org/wiki/File:Foo_(bar).svg) tail)",
            "<https://en.wikipedia.org/wiki/File:Foo_(bar).svg> tail)",
        ),
        ("(![x](a(1).png))", "(<a(1).png>)"),
        ("![x](a.png)(b)", "<a.png>(b)"),
        # Unbalanced: not an image (CommonMark asks for escapes or <...>).
        ("![x](foo(and(bar))", "![x](foo(and(bar))"),
        ('![x](foo(bar "title")', '![x](foo(bar "title")'),
        ("![x]()", "![x]()"),
    ],
)
def test_inline_image_scanner_keeps_balanced_parentheses_in_source(line, expected):
    assert _replace_inline_images(line, lambda src: f"<{src}>") == expected


def test_image_path_with_spaces_becomes_a_drawing():
    resolver = _StubResolver()
    ex = extract_markdown(
        "Intro\n\n![shot](./my doc.assets/shot (1).png)\n", image_resolver=resolver
    )
    assert resolver.calls == ["./my doc.assets/shot (1).png"]
    (drawing,) = ex.drawings.values()
    assert drawing["src"] == "./my doc.assets/shot (1).png"
    assert "my doc.assets" not in ex.blocks[0]["content"]


@pytest.mark.parametrize(
    ("md", "expected_srcs"),
    [
        pytest.param(
            r"![x](assets/plot\(1.png)",
            [r"assets/plot(1.png"],
            id="escaped-open-unbalanced",
        ),
        pytest.param(
            r"![x](assets/plot\)1.png)",
            [r"assets/plot)1.png"],
            id="escaped-close-unbalanced",
        ),
        pytest.param(
            r"![x](assets/a\(b(c).png)",
            [r"assets/a(b(c).png"],
            id="escaped-open-with-raw-pair",
        ),
        pytest.param(
            r"![x](assets/a\(b).png)",
            [r"assets/a(b"],
            id="escaped-open-then-raw-close",
        ),
        pytest.param(
            r"![x](assets/plot(1\)1.png)",
            [],
            id="raw-open-then-escaped-close",
        ),
        # An escaped ``>`` does not close an angle destination, so the space
        # after it stays inside the destination.
        pytest.param(
            r"![x](<assets/a\> b.png>)",
            [r"assets/a> b.png"],
            id="angle-escaped-closer",
        ),
    ],
)
def test_backslash_escapes_keep_markdownit_boundaries(md, expected_srcs):
    # The scanner must skip a backslash-escaped paren or angle closer while
    # finding the destination boundary, matching MarkdownIt.  Decoding after a
    # backslash-unaware slice would wrongly accept assets/a(b).png or
    # assets/plot(1)1.png, or miss plot(1.png and plot)1.png.
    ex = _extract(md)
    assert [d["src"] for d in ex.drawings.values()] == expected_srcs


def test_parenthesised_source_is_limited_in_length():
    limit = _PAREN_SOURCE_MAX_CHARS
    fits = "a(1)" + "x" * (limit - 4)
    assert len(fits) == limit
    assert _replace_inline_images(f"![x]({fits})", lambda src: f"<{src}>") == (
        f"<{fits}>"
    )
    assert _replace_inline_images(f'![x]({fits} "t")', lambda src: "<>") == "<>"
    too_long = f"![x]({fits}x)"
    assert _replace_inline_images(too_long, lambda src: "<>") == too_long
    too_long = f'![x]({fits}x "t")'
    assert _replace_inline_images(too_long, lambda src: "<>") == too_long
    # The limit is on sources WITH parentheses only: a base64 data URL has
    # none and may be any length.
    data_url = "data:image/png;base64," + "QUJD" * limit
    assert _replace_inline_images(f"![x]({data_url})", lambda src: "<>") == "<>"


@pytest.mark.parametrize(
    "line",
    [
        # Codex finding: a whole-line parenthesis index grew one entry per
        # depth for a suffix no image could ever reach (230 MiB for 1 MB).
        "![x](a.png) " + ")" * 1_000_000,
        "![x](a(1).png) " + ")" * 1_000_000,
        # These two are slow under tracemalloc, so they are shorter: an index
        # over the whole line still takes about 4x the bound at this length.
        "![x](" + "(" * 250_000,
        "![x](a(" + "()" * 125_000 + ")",
        "![x](a b" + ".png)" * 200_000,
        "![x](a (b" + ".png) " * 200_000,
        # Code spans are skipped, never indexed: a whole-line list of backtick
        # runs took 48 MiB for the first line at twice this length. Halved for
        # speed, the list still takes 1.5x the bound or more.
        "![x](a.png) " + "`a" * 100_000,
        "![x](a.png) " + "``a`" * 50_000,
        "![x](a.png) " + "".join("`" * k + " " for k in range(1, 1_400)),
    ],
    # Explicit IDs: pytest before 9.2 builds the ID from the whole value, and a
    # node ID this long overflows the 32767-character limit Windows puts on
    # PYTEST_CURRENT_TEST, so the cases fail in setup there.
    ids=[
        "unmatched-trailing-parens",
        "parenthesized-source-trailing-parens",
        "unclosed-paren-index",
        "balanced-nested-parens",
        "repeated-png-suffix",
        "repeated-spaced-png-suffix",
        "closed-backtick-runs",
        "open-backtick-runs",
        "growing-backtick-runs",
    ],
)
def test_inline_image_scanner_memory_stays_bounded(line):
    tracemalloc.start()
    try:
        _replace_inline_images(line, lambda src: "")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The output is a copy of (most of) the line; allow that and a fixed
    # overhead, far below what any per-character index would take.
    assert peak < 2 * len(line) + 4_000_000


@pytest.mark.parametrize(
    "unit",
    [
        "![](a(",
        "![](a)",
        "![](a(b)",
        "![]((",
        "![](a (",
    ],
)
def test_parenthesis_matching_scales_linearly_for_malformed_candidates(
    unit, monkeypatch
):
    # A small window, so that both sizes span many windows and their cost
    # per candidate is comparable.
    monkeypatch.setattr(extract_module, "_PAREN_SOURCE_MAX_CHARS", 64)
    assert _scan_time_ratio(unit * 1_024, unit * 8_192) < 16


def test_parenthesis_window_rebuilds_scale_linearly():
    # Every candidate lies beyond the previous window, so each one rebuilds it.
    unit = "![](a(" + "x" * 5_000
    assert _scan_time_ratio(unit * 32, unit * 256) < 16


@pytest.mark.parametrize(
    "unit",
    [
        "![](a b",  # no extension anywhere near
        "![](a b.png",  # extension, never closed
        "![](a (b.png) ",  # closed at the wrong depth
        '![](a b.png "',  # dangling titles
        "![",  # candidates nested in one alt text ...
    ],
)
def test_lenient_retry_scales_linearly_for_malformed_candidates(unit):
    # ... which all share the source start after this suffix.
    suffix = "](a ( b.png)"
    assert _scan_time_ratio(unit * 1_024 + suffix, unit * 8_192 + suffix) < 16


@pytest.mark.parametrize(
    ("unit", "suffix"),
    [
        ("`a", ""),  # closed spans
        ("``a`", ""),  # openers that never close
        ("\\``a", ""),  # escaped openers
        ("![", "`](x.png)`"),  # nested candidates, alt ends inside a span
        ("![ `a` ", "`](x.png)`"),  # ... after spans closed in the alt text
        ("![", "\\](x.png)"),  # nested candidates, escaped alt end
    ],
)
def test_code_span_and_escape_checks_scale_linearly(unit, suffix):
    def line_with(count: int) -> str:
        return "![x](a.png) " + unit * count + suffix

    assert _scan_time_ratio(line_with(1_024), line_with(8_192)) < 16


def test_escape_check_on_a_shared_alt_end_scales_linearly():
    # Every nested candidate ends its alt text at one ``]`` behind a long odd
    # backslash run; counting that run once per candidate was quadratic.
    def line_with(count: int) -> str:
        return "![" * count + "\\" * (2 * count + 1) + "](x.png)"

    assert _scan_time_ratio(line_with(1_024), line_with(8_192)) < 16


@pytest.mark.parametrize(
    ("scan", "line_with"),
    [
        # A pipe header, then a whitespace-only line tried as its delimiter row.
        pytest.param(
            lambda md: extract_markdown(md, image_resolver=_StubResolver()),
            lambda n: "a | b\n" + " " * n + "\n",
            id="delimiter-row",
        ),
        # Through both heading patterns: the match, then the closing-hash
        # search over its text.
        pytest.param(
            lambda md: extract_markdown(md, image_resolver=_StubResolver()),
            lambda n: "# x" + " " * n + "x\n",
            id="heading",
        ),
        pytest.param(_svg_length_px, lambda n: "1" * n + "!", id="svg-length"),
    ],
)
def test_line_patterns_scale_linearly_on_long_runs(scan, line_with):
    assert _scan_time_ratio(line_with(1_024), line_with(8_192), scan=scan) < 16


class _CopyCountingLine(str):
    """A line that counts the characters its slices copy."""

    copied = 0

    def __getitem__(self, key):
        if isinstance(key, slice):
            self.copied += len(range(*key.indices(len(self))))
        return str.__getitem__(self, key)


@pytest.mark.parametrize("alt_end", ["\\]", "`]", " `a` `]"])
@pytest.mark.parametrize("source", ["<" + "a" * 4_096 + ">", "a" * 4_096])
def test_rejected_alt_text_does_not_copy_the_source_per_candidate(alt_end, source):
    # Nested candidates share one literal ``]`` and a long source. Matching
    # the source before rejecting copied it once per candidate.
    line = _CopyCountingLine("![" * 2_048 + alt_end + "(" + source + ") `")
    assert _replace_inline_images(line, lambda src: "<>") == line
    assert line.copied <= 2 * len(line)


def test_inline_image_scanner_matches_reference_grammar_for_short_inputs():
    # The first case previously exposed a cache query that fell back to an
    # earlier start after a title search. The generated short corpora protect
    # the title, alternate-source and parenthesis grammar without a timing
    # dependency.
    lines = (
        'srcb"bb![a]( ![a]( " "title")<![a](>',
        '![a](src "title") ![b](other "caption")',
        '![a](<a b> "title") ![b](<c>d)',
        '![a](x(y)z) ![b]((x) "t") ![c](a(b c)',
    )
    pieces = ("![a](", "![", "]", "(", ")", "<", ">", " ", '"', "title", "src")
    paren_pieces = ("![a](", "(", ")", " ", "x", '"')
    corpus = itertools.chain(
        lines,
        ("".join(parts) for parts in itertools.product(pieces, repeat=4)),
        ("".join(parts) for parts in itertools.product(paren_pieces, repeat=6)),
    )
    for line in corpus:
        assert _replace_inline_images(
            line, lambda src: f"<{src}>"
        ) == _reference_replace_inline_images(line), line


def test_code_spans_and_escapes_match_reference_for_short_inputs():
    # The cached closing-run search once moved its per-length memory back to
    # an earlier run, which hid a later closer from every following opener.
    pieces = ("`", "``", "\\", "![a](", "![", "]", "(", ")", "x", " ")
    corpus = itertools.chain(
        (
            "``x `a` `b ![i](i) ` `",
            "``u `a` `in ``` t` ![r](r) ```",
        ),
        ("".join(parts) for parts in itertools.product(pieces, repeat=5)),
    )
    for line in corpus:
        assert _replace_inline_images(
            line, lambda src: f"<{src}>"
        ) == _reference_replace_inline_images(line), line


def test_code_spans_and_escapes_match_reference_for_random_lines():
    pieces = ("`", "``", "```", "\\", "![a](b)", "![", "](c)", "]", " ", "x")
    rng = random.Random(4133)
    for _ in range(20_000):
        line = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 24)))
        assert _replace_inline_images(
            line, lambda src: f"<{src}>"
        ) == _reference_replace_inline_images(line), line


def test_inline_image_scanner_scales_linearly_for_malformed_candidates():
    def elapsed(repetitions: int) -> float:
        line = "![](" * repetitions
        started = time.perf_counter()
        for _ in range(5):
            assert _replace_inline_images(line, lambda src: src) == line
        return time.perf_counter() - started

    small = elapsed(1_024)
    large = elapsed(8_192)
    # Eight times more input must not become the old quadratic 64x workload.
    assert large / max(small, 1e-9) < 16
