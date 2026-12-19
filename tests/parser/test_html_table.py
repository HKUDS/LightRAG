"""HTML table dimensions must not depend on optional cell/row end tags."""

from __future__ import annotations

import pytest

from lightrag.parser._html_table import extract_html_table_info

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        (
            "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>",
            (2, 2),
        ),
        (
            "<table><tr><td>a<td>b</tr><tr><td>c<td>d</tr></table>",
            (2, 2),
        ),
        (
            "<table><tr><td>a</td><td>b</td><tr><td>c</td><td>d</td></table>",
            (2, 2),
        ),
        ("<table><tr><td>a<td>b<tr><td>c<td>d</table>", (2, 2)),
        (
            "<table><thead><tr><th>A<th>B</thead><tbody><tr><td>a<td>b</tbody></table>",
            (2, 2),
        ),
        (
            '<table><tr><th colspan="3">Heading<tr><td>a<td>b<td>c</table>',
            (2, 3),
        ),
        (
            '<table><tbody><tr><td rowspan="0" colspan="2">A<tr><tr>'
            "<tbody><tr><td>b<td>c</table>",
            (4, 2),
        ),
        ("<tr><td>a<td>b<tr><td>c<td>d", (2, 2)),
        (
            "<table><tr><td>outer<table><tr><td>nested-a<td>nested-b"
            "</table><td>peer</table>",
            (1, 2),
        ),
        (
            "<table><tr><td>outer<table><tr><td>nested-a</td>"
            "<td>nested-b</td></tr></table></td><td>peer</td></tr></table>",
            (1, 2),
        ),
        ("<table><tr></tr><tr><td>a</td></tr></table>", (1, 1)),
        (
            '<table><tbody><tr><td rowspan="2">North</td>'
            '<td rowspan="2">42</td></tr><tr></tr></tbody></table>',
            (2, 2),
        ),
        # A row's width is its own cells plus those carried into it, each
        # carried cell with its full colspan; a span that has run out carries
        # into no further row.
        (
            '<table><tr><td rowspan="2">A</td></tr>'
            "<tr><td>b</td><td>c</td></tr><tr></tr></table>",
            (2, 3),
        ),
        (
            '<table><tr><td colspan="2" rowspan="2">A</td></tr>'
            "<tr><td>b</td><td>c</td></tr></table>",
            (2, 4),
        ),
        (
            '<table><tr><td colspan="2" rowspan="3">North</td></tr>'
            "<tr></tr><tr></tr></table>",
            (3, 2),
        ),
        # A rowspan ends with its row group, whether or not the group's end
        # tag is written, and with its table: it widens no later row and
        # revives no stray empty row.
        (
            '<table><thead><tr><th rowspan="3">H</th></tr></thead>'
            "<tbody><tr></tr><tr><td>a</td></tr><tr><td>b</td></tr></tbody></table>",
            (3, 1),
        ),
        (
            '<table><thead><tr><th rowspan="2">H<tbody><tr><td>a</td></tr></table>',
            (2, 1),
        ),
        (
            '<table><tr><td rowspan="3">a</td></tr></table>'
            "<table><tr></tr><tr><td>b</td></tr></table>",
            (2, 1),
        ),
        # A nested table's row groups end nothing in the containing table.
        (
            '<table><tr><td rowspan="2">a</td><td><table><tbody><tr><td>n</td></tr>'
            "</tbody></table></td></tr><tr><td>b</td></tr></table>",
            (2, 2),
        ),
        # A row group tag written as text in an RCDATA element ends no row.
        (
            "<table><tr><td><textarea><tbody></textarea></td><td>b</td></tr></table>",
            (1, 2),
        ),
        # Nor does any tag inside an inert <template>.
        (
            "<table><tr><td><template><tbody><tr><td>x</td><td>y</td><td>z</td></tr>"
            "</tbody></template></td><td>b</td></tr></table>",
            (1, 2),
        ),
        # The cost must not grow with the rowspan value: expanding it per row
        # would take minutes and gigabytes here instead of failing.
        (
            '<table><tr><td rowspan="100000000">a</td></tr><tr><td>b</td></tr></table>',
            (2, 2),
        ),
    ],
)
def test_table_dimensions_with_optional_end_tags(html, expected):
    info = extract_html_table_info(html)
    assert (info.num_rows, info.num_cols) == expected
