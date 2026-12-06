"""Blank HTML header detection must use rendered character references."""

import pytest

from lightrag.parser._html_table import extract_thead_html
from lightrag.parser.markdown.extract import table_marker
from lightrag.parser.markdown.ir_builder import NativeMarkdownIRBuilder

pytestmark = pytest.mark.offline


# Tag removal happens before entity decoding; the ordinary header is
# tests/parser/markdown/test_ir_builder.py::test_html_table_becomes_html_irtable_with_thead_and_dims.
@pytest.mark.parametrize("text", ["&lt;ID&gt;"])
def test_visible_headers_keep_their_original_markup(text: str) -> None:
    header = f"<thead><tr><th colspan='2'>{text}</th></tr></thead>"

    assert extract_thead_html(f"<table>{header}</table>") == header


def test_markdown_ir_keeps_the_table_but_not_a_blank_header() -> None:
    html = (
        "<table><thead><tr><th>&nbsp;</th></tr></thead>"
        "<tbody><tr><td>42</td></tr></tbody></table>"
    )
    ir = NativeMarkdownIRBuilder().normalize(
        [{"content": table_marker("t1")}],
        document_name="table.md",
        asset_dir_name="table.blocks.assets",
        parse_metadata={"md_tables": {"t1": {"kind": "html", "html": html}}},
    )
    (table,) = ir.blocks[0].tables

    assert table.table_header is None
    assert table.html == html
    assert table.body_override and "<td>42</td>" in table.body_override
    assert (table.num_rows, table.num_cols) == (2, 1)


_OUTER = "<thead><tr><th>Outer</th></tr></thead>"
_INNER = "<table><thead><tr><th>Inner</th></tr></thead></table>"


@pytest.mark.parametrize(
    "html, expected",
    [
        pytest.param(
            f"<table><tbody><tr><td>{_INNER}</td></tr></tbody></table>",
            None,
            id="nested-header-is-not-the-outer-header",
        ),
        pytest.param(
            f"<tbody><tr><td>{_INNER}</td></tr></tbody>",
            None,
            id="nested-header-in-unwrapped-fragment",
        ),
        pytest.param(
            f"<table><tbody><tr><td>{_INNER}</td></tr></tbody>{_OUTER}</table>",
            _OUTER,
            id="scan-continues-past-nested-header",
        ),
        pytest.param(
            f"<table><thead><tr><th>{_INNER}Outer</th></tr></thead></table>",
            f"<thead><tr><th>{_INNER}Outer</th></tr></thead>",
            id="outer-header-holding-nested-table-is-not-truncated",
        ),
        pytest.param(
            "<table><thead><tr><th>A</th></tr></table>"
            "<table><thead><tr><th>B</th></tr></thead></table>",
            None,
            id="header-never-closed-before-its-table",
        ),
        pytest.param(
            f"<table><!-- <thead><tr><th>Old</th></tr></thead> -->{_OUTER}</table>",
            _OUTER,
            id="commented-out-header",
        ),
        pytest.param(
            '<table><thead><tr><th title="a>b</thead>c">H</th></tr></thead></table>',
            '<thead><tr><th title="a>b</thead>c">H</th></tr></thead>',
            id="quoted-gt-and-close-tag-in-attribute",
        ),
        pytest.param(
            "<table><thead><tr><th>Outer</th></tr></thead ></table>",
            "<thead><tr><th>Outer</th></tr></thead >",
            id="whitespace-in-close-tag",
        ),
        pytest.param(
            '<table><thead><tr><th>height < 2"</th></tr></thead>'
            '<tbody><tr><td>3"</td></tr></tbody></table>',
            '<thead><tr><th>height < 2"</th></tr></thead>',
            id="bare-lt-before-inch-mark-is-text",
        ),
        pytest.param(
            "<table><thead><tr><th>a<b's</th></tr></thead></table>",
            "<thead><tr><th>a<b's</th></tr></thead>",
            id="unbalanced-quote-after-unescaped-lt",
        ),
    ],
)
def test_extract_thead_returns_only_the_top_level_header(html, expected) -> None:
    assert extract_thead_html(html) == expected
