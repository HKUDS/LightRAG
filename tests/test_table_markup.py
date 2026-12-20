"""The JSON body of a ``<table>`` tag must never end the tag early.

Every reader finds a table with a non-greedy ``<table …>(.*?)</table>``, so a
cell holding the text ``</table>`` cut the body short wherever the rows were
written with a bare ``json.dumps``. These tests pin the shared encoder.
"""

from __future__ import annotations

import json
import random

import pytest

from lightrag.table_markup import (
    TABLE_TAG_RE,
    detect_table_format,
    dumps_json_table_body,
    escape_json_table_body,
    extract_table_id,
    parse_table_tag,
    split_html_rows,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "cell",
    [
        "</table>",
        "</TABLE>",
        "a</table>b</table>c",
        "\\</table>",  # a backslash right before the tag
        '"</table>"',
        "表格</table>结束",
    ],
)
def test_closing_tag_in_a_cell_is_escaped_and_parses_back(cell: str) -> None:
    rows = [["Tag", "Meaning"], [cell, "x"], ["tail", cell]]
    body = dumps_json_table_body(rows)
    tag = f'<table id="tb-1" format="json">{body}</table>'

    assert "</table>" not in body.lower()
    assert json.loads(body) == rows
    match = TABLE_TAG_RE.match(tag)
    assert match is not None
    assert match.end() == len(tag)  # the first "</table>" is the real one
    assert parse_table_tag(tag) == ('id="tb-1" format="json"', rows)


@pytest.mark.parametrize(
    "cell",
    [
        "25 m<sup>2</sup>",
        "CO<sub>2</sub>",
        "<equation>E = mc^2</equation>",
        '<cite type="table" refid="tb-9">Table 9</cite>',
        "<table>",  # an opening tag alone ends nothing
        "</table >",  # no reader accepts this as a closing tag
        "</tables>",
        "a/b </ c",
        "<\\/table>",  # text that already looks escaped
        "<<//table>>",
        "",
    ],
)
def test_only_the_closing_table_tag_is_rewritten(cell: str) -> None:
    """Everything but ``</table>`` keeps the encoding it always had.

    Cells routinely hold balanced inner markup; other scanners pair those
    tags up across the whole chunk, so their closers must stay as written.
    """
    rows = [["a", cell], [{"k": cell}, 3]]

    assert dumps_json_table_body(rows) == json.dumps(rows, ensure_ascii=False)


def test_inner_markup_next_to_a_closing_table_tag_is_left_alone() -> None:
    body = dumps_json_table_body([["m<sup>2</sup></table><equation>x</equation>"]])

    assert body == '[["m<sup>2</sup><\\/table><equation>x</equation>"]]'


def test_random_cells_round_trip() -> None:
    """Differential check against ``json.loads`` over the hazard alphabet.

    Also pins that the escape is idempotent on its own output.
    """
    rng = random.Random(4450)
    alphabet = [
        "<",
        "/",
        "\\",
        '"',
        ">",
        "table>",
        "TABLE>",
        "</table>",
        "t",
        " ",
        "表",
    ]
    mismatches = []
    for _ in range(2000):
        rows = [
            ["".join(rng.choices(alphabet, k=rng.randint(0, 12))) for _ in range(3)]
            for _ in range(rng.randint(1, 3))
        ]
        body = dumps_json_table_body(rows)
        if (
            "</table>" in body.lower()
            or json.loads(body) != rows
            or escape_json_table_body(body) != body
        ):
            mismatches.append(rows)
    assert mismatches == []


def test_cell_markup_does_not_capture_a_later_real_tag() -> None:
    """Inner markup in a cell stays balanced, so the extraction cleaner still
    reaches the real tags that follow the table.

    Escaping every ``</`` in the body left a cell's ``<equation>`` opener
    without its closer; the cleaner then paired it with the next real
    ``</equation>`` and that equation kept its internal ``id``.
    """
    from lightrag.chunk_schema import strip_internal_multimodal_markup_for_extraction

    rows = [
        ["E", "<equation>x</equation>"],
        ["area", "25 m<sup>2</sup>"],
        ["</table>", "closes a table"],
    ]
    chunk = (
        f'<table id="tb-doc-0001" format="json">{dumps_json_table_body(rows)}</table>\n'
        '<equation id="eq-doc-0001" format="latex">y</equation>\n'
        'see <cite type="table" refid="tb-doc-0002">Table 2</cite>'
    )

    table_line, equation_line, cite_line = (
        strip_internal_multimodal_markup_for_extraction(chunk).split("\n")
    )

    assert equation_line == '<equation format="latex">y</equation>'
    assert cite_line == "see Table 2"
    assert parse_table_tag(table_line) == ('format="json"', rows)


def test_detect_table_format_explicit_attr() -> None:
    assert detect_table_format('id="t1" format="json"', "[]") == "json"
    assert detect_table_format("format='html'", "<tr></tr>") == "html"
    # Unknown formats fall through (force the caller to use char fallback).
    assert detect_table_format('format="markdown"', "...") is None
    # A standalone ``format`` still wins after a lookalike attribute.
    assert (
        detect_table_format('data-format="html" format="json"', "<tr>x</tr>") == "json"
    )


def test_detect_table_format_sniff_when_attrs_silent() -> None:
    assert detect_table_format("", '[{"a":1}]') == "json"
    assert detect_table_format("", ' {"a":1}') == "json"
    assert detect_table_format("", "<tr><td>x</td></tr>") == "html"
    # ``format`` that is only the tail of another attribute name is not an
    # explicit format — neither hyphen-joined (``data-format``) nor a word-char
    # prefix (``gridformat``) — so the body is sniffed.
    assert detect_table_format('data-format="json" id="tb-1"', "<tr>x</tr>") == "html"
    assert detect_table_format('gridformat="json"', "<tr>x</tr>") == "html"
    # Body that doesn't look like JSON or HTML → unknown.
    assert detect_table_format("", "plain text rows") is None


def test_split_html_rows_no_tr_returns_none() -> None:
    assert split_html_rows("just text, no rows") is None
    assert split_html_rows("") is None


_CLOSED = "<tr><td>A</td></tr>"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            # Each row carries its parent wrapper so the chunk serialiser can
            # rebuild <thead>/<tbody> instead of dropping them silently.
            f"<thead><tr><th>h</th></tr></thead><tbody>{_CLOSED}<tr><td>b</td></tr></tbody>",
            [
                ("thead", "<tr><th>h</th></tr>"),
                ("tbody", _CLOSED),
                ("tbody", "<tr><td>b</td></tr>"),
            ],
            id="every-row-closed",
        ),
        pytest.param(
            f"<tbody>{_CLOSED}<tr><td>T</td></tbody>",
            [("tbody", _CLOSED), ("tbody", "<tr><td>T</td>")],
            id="before-group-end",
        ),
        pytest.param(
            # Trailing whitespace belongs to neither the row nor the group.
            f"<TBODY>{_CLOSED}<TR><td>T</td> \n</TBODY >\n",
            [("tbody", _CLOSED), ("tbody", "<TR><td>T</td>")],
            id="whitespace-and-case",
        ),
        pytest.param(
            # Each row keeps the group it sits in; the tags between two rows
            # belong to neither.
            f"<tbody>{_CLOSED}<tr><td>B</td></tbody>\n<tfoot><tr><td>F</td></tfoot>",
            [
                ("tbody", _CLOSED),
                ("tbody", "<tr><td>B</td>"),
                ("tfoot", "<tr><td>F</td>"),
            ],
            id="one-per-group",
        ),
        pytest.param(
            # A row start ends the row before it, as it does in HTML.
            "<tbody><tr><td>A<tr><td>B<tr><td>C</tbody>",
            [("tbody", "<tr><td>A"), ("tbody", "<tr><td>B"), ("tbody", "<tr><td>C")],
            id="no-end-tag-at-all",
        ),
        pytest.param(
            # The body ends inside a cell; its trailing whitespace is not kept.
            f"{_CLOSED}<tr><td>B</td><td>half ce\n",
            [("", _CLOSED), ("", "<tr><td>B</td><td>half ce")],
            id="markup-cut-short",
        ),
        pytest.param(
            # Only a trailing run of tags is cut: a tag followed by text may
            # be an attribute value, and the text after it must not be lost.
            f"<tbody>{_CLOSED}<tr><td title='</tbody>'>T</td></tbody>"
            "<tfoot><tr><td title='</tfoot>'>U</td>",
            [
                ("tbody", _CLOSED),
                ("tbody", "<tr><td title='</tbody>'>T</td>"),
                ("tfoot", "<tr><td title='</tfoot>'>U</td>"),
            ],
            id="group-tag-inside-the-row",
        ),
        pytest.param(
            # A row start tag ends at the first ``>``, as in a closed row. A
            # comment starts no row and is never cut: what looks like one may
            # be an attribute value with cell text after it.
            "<tbody><tr title='1 < 2'><td>A<!-- <tr><td>old -->"
            "<tr><td title='<!--'>B</td></tbody><!-- c -->",
            [
                ("tbody", "<tr title='1 < 2'><td>A<!-- <tr><td>old -->"),
                ("tbody", "<tr><td title='<!--'>B</td></tbody><!-- c -->"),
            ],
            id="angle-bracket-in-tag-and-comment",
        ),
        pytest.param(
            # Group tags that a comment keeps inside the row still switch
            # the group for the rows after it.
            "<thead><tr><th>H</thead><tbody><!-- rows --><tr><td>A<tr><td>B</tbody>",
            [
                ("thead", "<tr><th>H</thead><tbody><!-- rows -->"),
                ("tbody", "<tr><td>A"),
                ("tbody", "<tr><td>B"),
            ],
            id="comment-between-groups",
        ),
        pytest.param(
            # A commented-out row is dropped, not resurrected as a live row.
            f"<tbody>{_CLOSED}<!-- <tr><td>old</td></tr> -->"
            "<tr><td>B</td></tr></tbody>",
            [("tbody", _CLOSED), ("tbody", "<tr><td>B</td></tr>")],
            id="commented-out-row",
        ),
        pytest.param(
            # Commented wrapper tags switch nothing: the row after them
            # keeps the group it sits in.
            f"<tbody>{_CLOSED}<!-- </tbody><tfoot> --><tr><td>B</td></tr></tbody>",
            [("tbody", _CLOSED), ("tbody", "<tr><td>B</td></tr>")],
            id="commented-wrapper-tags",
        ),
        pytest.param(
            # A row ends at its first ``</tr>`` outside a comment; the
            # comment itself stays in the row.
            "<tr><td>A<!-- </tr> --></td></tr><tr><td>B</td></tr>",
            [
                ("", "<tr><td>A<!-- </tr> --></td></tr>"),
                ("", "<tr><td>B</td></tr>"),
            ],
            id="commented-end-tag",
        ),
        pytest.param(
            # A commented-out nested table is not a nested table: the
            # rows still split instead of falling back.
            f"{_CLOSED}<!-- <table> -->",
            [("", _CLOSED)],
            id="commented-nested-table",
        ),
        pytest.param(
            # Rows that exist only inside a comment are no rows at all.
            "<!-- <tr><td>old</td></tr> -->",
            None,
            id="only-commented-rows",
        ),
        pytest.param(
            # A ``<!--`` inside a tag is an attribute value, not a comment
            # opener: the row it sits in is read whole, and the real
            # comment after it still drops.
            "<tr><td title='<!--'>A</td></tr><!-- c -->",
            [("", "<tr><td title='<!--'>A</td></tr>")],
            id="comment-opener-inside-a-tag",
        ),
        pytest.param(
            # A comment with no ``-->`` is text, as in the tail scan: the
            # rows after it are read normally.
            f"{_CLOSED}<!-- <tr><td>B</td></tr>",
            [("", _CLOSED), ("", "<tr><td>B</td></tr>")],
            id="unterminated-comment-is-text",
        ),
        pytest.param(
            # Not recovered: an end tag omitted before a later ``</tr>``.
            f"<thead><tr><th>H</thead><tbody>{_CLOSED}</tbody>",
            [("thead", f"<tr><th>H</thead><tbody>{_CLOSED}")],
            id="omitted-before-a-later-end-tag",
        ),
        pytest.param(
            # A nested table would make the non-greedy row match stop at the
            # inner ``</tr>``, dropping the text after it. Return None so the
            # caller falls back to the whole table. Upper case: the tag check
            # must ignore case (the lower-case path is pinned by the chunker's
            # ``nested-table`` case).
            "<tr><td>before<TABLE><tr><td>inner</td></tr></TABLE>after</td>"
            "<td>tail</td></tr>",
            None,
            id="nested-table-uppercase-falls-back",
        ),
    ],
)
def test_split_html_rows_returns_each_row_with_its_wrapper(
    body: str, expected: list[tuple[str, str]]
) -> None:
    assert split_html_rows(body) == expected


def test_extract_table_id_variants() -> None:
    assert extract_table_id('id="tb-1" format="json"') == "tb-1"
    assert extract_table_id("format='html' id='tb-h'") == "tb-h"
    assert extract_table_id('format="json"') is None
    assert extract_table_id("") is None
    # ``id`` that is only the tail of another attribute name must not match —
    # neither a hyphen-joined one (``data-id``) nor a word-char prefix
    # (``grid``); a standalone ``id`` alongside such an attribute still wins.
    assert extract_table_id('data-id="x"') is None
    assert extract_table_id('grid="y"') is None
    assert extract_table_id('data-id="x" id="tb-9"') == "tb-9"
