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


_MARKUP_ROWS = [
    ['attribute-like text a="1" > in a body', "stays"],
    ["E", "<equation>x</equation>"],
    ["area", "25 m<sup>2</sup>"],
    ["</table>", "closes a table"],
]


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        # Markup inside a JSON cell, the closing ``</table>`` text included,
        # leaves the body as written and the real tags after it cleaned.
        pytest.param(
            f'<table id="tb-doc-0001" format="json">'
            f"{dumps_json_table_body(_MARKUP_ROWS)}</table>\n"
            '<equation id="eq-doc-0001" format="latex">y</equation>\n'
            'see <cite type="table" refid="tb-doc-0002">Table 2</cite>',
            f'<table format="json">{dumps_json_table_body(_MARKUP_ROWS)}</table>\n'
            '<equation format="latex">y</equation>\n'
            "see Table 2",
            id="markup-in-json-cells",
        ),
        # An unclosed opener must not pair with a later caption-less drawing,
        # which would drop the prose between them.
        pytest.param(
            "Figures use a <drawing tag.\n\nRevenue grew 12%.\n\n"
            '<drawing id="im-doc-0001" caption=" " path="a.png" />',
            "Figures use a <drawing tag.\n\nRevenue grew 12%.\n\n",
            id="unclosed-drawing-opener",
        ),
        # A literal opener must not swallow a later real equation, which would
        # keep that equation's internal id.
        pytest.param(
            "Equations are written as <equation> tags.\n\n"
            '<equation id="eq-doc-0001" format="latex">E=mc^2</equation>',
            "Equations are written as <equation> tags.\n\n"
            '<equation format="latex">E=mc^2</equation>',
            id="literal-equation-opener",
        ),
        # The same for tables and cites.
        pytest.param(
            "Use <table tags.\n\nRevenue grew 12%.\n\n"
            '<table id="tb-doc-0001" format="json">[[1]]</table>',
            "Use <table tags.\n\nRevenue grew 12%.\n\n"
            '<table format="json">[[1]]</table>',
            id="unclosed-table-opener",
        ),
        pytest.param(
            "HTML uses <table> tags.\n\n"
            '<table id="tb-doc-0001" format="json">[[1]]</table>',
            'HTML uses <table> tags.\n\n<table format="json">[[1]]</table>',
            id="literal-table-opener",
        ),
        pytest.param(
            'HTML uses <cite> tags.\n\nSee <cite type="table" refid="tb-1">'
            "Table 1</cite>.",
            "HTML uses <cite> tags.\n\nSee Table 1.",
            id="literal-cite-opener",
        ),
        # A literal opener takes no later text for its attributes: neither
        # prose up to a ``>`` or ``/>``, nor the cells that follow it. A real
        # tag quoted inside a JSON cell is still cleaned, and keeps its format
        # and caption.
        pytest.param(
            "Use <table tags when x > 3, a <drawing with a 16/9 ratio />, "
            "a <cite closed by > and </cite>, or an empty <drawing />.\n\n"
            '<table id="tb-doc-0001" format="json">'
            + dumps_json_table_body(
                [
                    ["<equation", "Revenue grew 12%", ">"],
                    ['<equation id="eq-doc-0002" format="latex">z</equation>'],
                    ['a <table class="q" caption="Revenue grew 12%"> opener'],
                ]
            )
            + "</table>",
            "Use <table tags when x > 3, a <drawing with a 16/9 ratio />, "
            "a <cite closed by > and </cite>, or an empty <drawing />.\n\n"
            '<table format="json">'
            + dumps_json_table_body(
                [
                    ["<equation", "Revenue grew 12%", ">"],
                    ['<equation format="latex">z</equation>'],
                    ['a <table caption="Revenue grew 12%"> opener'],
                ]
            )
            + "</table>",
            id="literal-opener-before-a-closing-bracket",
        ),
        # In a JSON body a plain quote delimits cells and is no attribute quote,
        # and a cell's own tag may hold JSON escapes (the Windows path).
        pytest.param(
            '<table id="tb-doc-0001" format="json">'
            + dumps_json_table_body(
                [
                    ["<table id=", ">12%", "<equation id="],
                    [">2025", '<drawing id="1" src="C:\\img\\a.png" />', "logo"],
                ]
            )
            + "</table>",
            '<table format="json">'
            + dumps_json_table_body(
                [
                    ["<table id=", ">12%", "<equation id="],
                    [">2025", "", "logo"],
                ]
            )
            + "</table>",
            id="json-cell-delimiters-and-escapes",
        ),
        # Attributes go one by one: a malformed one stays where it is and does
        # not keep the internal ones around it.
        pytest.param(
            '<drawing id="im-doc-0001" format="png" name=Pic caption="Fig 1" src="a" />',
            '<drawing name=Pic caption="Fig 1" />',
            id="malformed-attribute-among-real-ones",
        ),
        # Opener-like text inside a real body must not keep the real tag's
        # id either: a nested table whose own id looks writer-assigned, and
        # LaTeX that spells the tag out.
        pytest.param(
            '<table id="tb-doc-0001" format="html"><tr><td>'
            '<table id="tb-summary"><tr><td>x</td></tr></table>'
            "</td></tr></table>",
            '<table format="html"><tr><td>'
            "<table><tr><td>x</td></tr></table></td></tr></table>",
            id="nested-table-with-id",
        ),
        pytest.param(
            r'<equation id="eq-doc-0001" format="latex">\text{<equation>}</equation>',
            r'<equation format="latex">\text{<equation>}</equation>',
            id="equation-text-in-latex",
        ),
        # A cite whose label spells the tag out is still unwrapped; one that
        # never closes does not take the next cite's label for its own.
        pytest.param(
            '<cite type="table" refid="tb-1">The <cite> tag</cite>, '
            '<cite type="table">open, <cite type="table" refid="tb-2">Table 2</cite>.',
            'The <cite> tag, <cite type="table">open, Table 2.',
            id="cite-text-in-label",
        ),
    ],
)
def test_cleaner_does_not_pair_markup_with_a_later_real_tag(
    chunk: str, expected: str
) -> None:
    """Neither prose nor a tag body is escaped, so opener-like text can sit
    anywhere. The extraction cleaner must strip every real tag's internal id
    and drop no prose, whatever precedes the tag or sits inside it.
    """
    from lightrag.chunk_schema import strip_internal_multimodal_markup_for_extraction

    assert strip_internal_multimodal_markup_for_extraction(chunk) == expected


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        pytest.param(
            'Pass refid="order-42" to API and see '
            '<cite type="table" refid="tb-1">Table 1</cite>.',
            'Pass refid="order-42" to API and see <cite type="table">Table 1</cite>.',
            id="preserves-prose-refid",
        ),
        pytest.param(
            '<table id="tb-1" format="json">'
            + dumps_json_table_body([["use refid=", "next cell"]])
            + "</table>",
            '<table format="json">'
            + dumps_json_table_body([["use refid=", "next cell"]])
            + "</table>",
            id="preserves-json-cell-boundary",
        ),
        pytest.param(
            '<table id="tb-1" format="json">'
            + dumps_json_table_body([["<cite refid=", ">2025"]])
            + "</table>",
            '<table format="json">'
            + dumps_json_table_body([["<cite refid=", ">2025"]])
            + "</table>",
            id="preserves-json-cell-after-cite-opener",
        ),
        pytest.param(
            '<table id="tb-1" format="json">'
            + dumps_json_table_body(
                [['See <cite type="table" refid="tb-2">Table 2</cite>']]
            )
            + "</table>",
            '<table format="json">'
            + dumps_json_table_body([['See <cite type="table">Table 2</cite>']])
            + "</table>",
            id="strips-json-escaped-cite-refid",
        ),
        pytest.param(
            "Use <cite for notes.\n"
            '<cite data-refid="keep" type="table" refid="tb-1">Table 1</cite>',
            'Use <cite for notes.\n<cite data-refid="keep" type="table">Table 1</cite>',
            id="skips-stray-opener-and-keeps-data-refid",
        ),
        pytest.param(
            'Use <cite for notes. Pass refid="order-42" when x > 3.',
            'Use <cite for notes. Pass refid="order-42" when x > 3.',
            id="stray-cite-does-not-strip-prose-refid-before-gt",
        ),
        pytest.param(
            '<table id="tb-1" format="json">'
            + dumps_json_table_body(
                [["Use <cite here", 'Pass refid="order-42" when x > 3']]
            )
            + "</table>",
            '<table format="json">'
            + dumps_json_table_body(
                [["Use <cite here", 'Pass refid="order-42" when x > 3']]
            )
            + "</table>",
            id="stray-cite-does-not-strip-refid-in-next-json-cell",
        ),
    ],
)
def test_cleaner_keep_cite_tag_scopes_refid_to_cite_openers(
    chunk: str, expected: str
) -> None:
    from lightrag.chunk_schema import strip_internal_multimodal_markup_for_extraction

    assert (
        strip_internal_multimodal_markup_for_extraction(chunk, keep_cite_tag=True)
        == expected
    )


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
            # Row markup in a comment before the last ``</tr>`` declines the
            # body: read as live, the commented-out row would come back.
            f"<tbody>{_CLOSED}<!-- <tr><td>old</td></tr> -->"
            "<tr><td>B</td></tr></tbody>",
            None,
            id="commented-out-row-falls-back",
        ),
        pytest.param(
            # ... the row after commented group tags would change group.
            f"<tbody>{_CLOSED}<!-- </tbody><tfoot> --><tr><td>B</td></tr></tbody>",
            None,
            id="commented-group-tags-fall-back",
        ),
        pytest.param(
            # ... the row would end at the commented ``</tr>``.
            "<tr><td>A<!-- </tr> --> more</td></tr><tr><td>B</td></tr>",
            None,
            id="commented-end-tag-falls-back",
        ),
        pytest.param(
            # A comment with no ``-->`` runs to the end of the body.
            f"{_CLOSED}<!-- <tr><td>B</td></tr>",
            None,
            id="unterminated-comment-falls-back",
        ),
        pytest.param(
            # ``<!-->`` is a whole, empty comment, so row B is not inside one.
            f"<tbody>{_CLOSED}<!--><tr><td>B</td></tr><!-- c --></tbody>",
            [("tbody", _CLOSED), ("tbody", "<tr><td>B</td></tr>")],
            id="empty-comment-holds-no-rows",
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
