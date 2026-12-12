"""HTML slicing must retain offsets into the original Unicode text."""

import pytest

from lightrag.parser._html_table import (
    extract_thead_html,
    html_table_inner_body,
    unwrap_html_table,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("prefix", ["", "<p>İstanbul</p>"])
@pytest.mark.parametrize("tag", ["table", "TABLE"])
def test_unwrap_preserves_unicode_and_complete_closing_tag(prefix, tag):
    table = f'<{tag} data-city="İstanbul"><tr><td>İzmir</td></tr></{tag}>'
    assert unwrap_html_table(f"<html><body>{prefix}{table}</body></html>") == table


@pytest.mark.parametrize(
    "payload",
    [
        # A decoy table inside a comment before the real one.
        "<!-- <table>decoy</table> --><table><tr><td>real</td></tr></table>",
        # A comment after the table that still holds a closing tag.
        "<table><tr><td>real</td></tr></table><!-- </table> -->",
        # An abrupt empty comment ends at its '>', with no '-->' to find.
        "<!---><table><tr><td>real</td></tr></table>",
    ],
    ids=["comment-before", "comment-after", "abrupt-empty-comment"],
)
def test_unwrap_ignores_tags_inside_comments(payload):
    table = "<table><tr><td>real</td></tr></table>"
    assert unwrap_html_table(payload) == table


def test_unwrap_ignores_a_comment_marker_inside_an_attribute():
    payload = (
        '<html><body><table data-note="<!--"><tr><td>real</td></tr></table>'
        "</body></html>"
    )
    table = '<table data-note="<!--"><tr><td>real</td></tr></table>'
    assert unwrap_html_table(payload) == table
    assert html_table_inner_body(table) == "<tr><td>real</td></tr>"


@pytest.mark.parametrize("tag", ["thead", "THEAD"])
def test_header_slice_preserves_unicode_before_and_inside_header(tag):
    header = f"<{tag}><tr><th>İstanbul</th></tr></{tag}>"
    assert extract_thead_html(f'<table title="İzmir">{header}</table>') == header


def test_inner_body_does_not_include_part_of_closing_tag():
    body = "<tr><td>İstanbul</td></tr>"
    assert html_table_inner_body(f'<TABLE title="İzmir">{body}</TABLE>') == body
