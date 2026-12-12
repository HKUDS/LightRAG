"""HTML slicing must retain offsets into the original Unicode text."""

import pytest

from lightrag.parser._html_table import (
    extract_thead_html,
    html_table_inner_body,
    unwrap_html_table,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "prefix, cell, suffix, tag",
    [
        pytest.param("", "İzmir", "", "table", id="bare"),
        pytest.param("<p>İstanbul</p>", "İzmir", "", "TABLE", id="unicode-prefix"),
        # The tokenizer reads "<TABLE" as an attribute of "<y": the bounds
        # come from the character-search fallback.
        pytest.param("İ<y ", "İzmir", "", "TABLE", id="fallback-prefix"),
        pytest.param(
            "<!-- <table>decoy</table> -->", "İzmir", "", "table", id="comment-before"
        ),
        pytest.param(
            "<template><table>decoy</table></template>",
            "İzmir",
            "",
            "table",
            id="template-before",
        ),
        pytest.param("", "İzmir", "<!-- </table> -->", "table", id="comment-after"),
        # An unterminated comment leaves the outer table open after the
        # nested one closes: the fallback, not the nested end, bounds it.
        pytest.param(
            "",
            "<table><tr><td>i</td></tr></table>x<!-- y",
            "",
            "table",
            id="nested-then-unterminated-comment",
        ),
    ],
)
def test_unwrap_preserves_unicode_and_complete_closing_tag(prefix, cell, suffix, tag):
    table = f'<{tag} data-city="İstanbul"><tr><td>{cell}</td></tr></{tag}>'
    assert (
        unwrap_html_table(f"<html><body>{prefix}{table}{suffix}</body></html>") == table
    )
    assert html_table_inner_body(table + suffix) == f"<tr><td>{cell}</td></tr>"


@pytest.mark.parametrize("tag", ["thead", "THEAD"])
def test_header_slice_preserves_unicode_before_and_inside_header(tag):
    header = f"<{tag}><tr><th>İstanbul</th></tr></{tag}>"
    assert extract_thead_html(f'<table title="İzmir">{header}</table>') == header


def test_inner_body_does_not_include_part_of_closing_tag():
    body = "<tr><td>İstanbul</td></tr>"
    assert html_table_inner_body(f'<TABLE title="İzmir">{body}</TABLE>') == body
