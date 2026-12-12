"""HTML slicing must retain offsets into the original Unicode text."""

import pytest

from lightrag.parser._html_table import (
    extract_thead_html,
    html_table_inner_body,
    unwrap_html_table,
)

pytestmark = pytest.mark.offline


# "x<y " makes the tokenizer read "<TABLE" as an attribute of "<y", so the
# bounds come from the character-search fallback.
@pytest.mark.parametrize("prefix", ["", "<p>İstanbul</p>", "x<y "])
@pytest.mark.parametrize("tag", ["table", "TABLE"])
def test_unwrap_preserves_unicode_and_complete_closing_tag(prefix, tag):
    table = f'<{tag} data-city="İstanbul"><tr><td>İzmir</td></tr></{tag}>'
    assert unwrap_html_table(f"<html><body>{prefix}{table}</body></html>") == table


_REAL = "<table><tr><td>real</td></tr></table>"


@pytest.mark.parametrize(
    "payload, table, inner",
    [
        # A decoy table inside a comment before the real one.
        ("<!-- <table>decoy</table> -->" + _REAL, _REAL, "<tr><td>real</td></tr>"),
        # A comment after the table that still holds a closing tag.
        (_REAL + "<!-- </table> -->", _REAL, "<tr><td>real</td></tr>"),
        # Inert template contents before the real table.
        (
            "<template><table>decoy</table></template>" + _REAL,
            _REAL,
            "<tr><td>real</td></tr>",
        ),
        # An unterminated comment hides the closing tag from the tokenizer;
        # the character-search fallback still finds it.
        (
            "<html><body><table><tr><td>a<!-- b</td></tr></table></body></html>",
            "<table><tr><td>a<!-- b</td></tr></table>",
            "<tr><td>a<!-- b</td></tr>",
        ),
    ],
    ids=["comment-before", "comment-after", "template-before", "unterminated"],
)
def test_table_bounds_ignore_inert_markup(payload, table, inner):
    assert unwrap_html_table(payload) == table
    # From the table's start on, so a trailing comment reaches the inner body.
    assert html_table_inner_body(payload[payload.index(table) :]) == inner


@pytest.mark.parametrize("tag", ["thead", "THEAD"])
def test_header_slice_preserves_unicode_before_and_inside_header(tag):
    header = f"<{tag}><tr><th>İstanbul</th></tr></{tag}>"
    assert extract_thead_html(f'<table title="İzmir">{header}</table>') == header


def test_inner_body_does_not_include_part_of_closing_tag():
    body = "<tr><td>İstanbul</td></tr>"
    assert html_table_inner_body(f'<TABLE title="İzmir">{body}</TABLE>') == body
