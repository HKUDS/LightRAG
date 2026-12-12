"""Blank HTML header detection must use rendered character references."""

import pytest

from lightrag.parser._html_table import extract_thead_html
from lightrag.parser.markdown.extract import extract_markdown
from lightrag.parser.markdown.ir_builder import NativeMarkdownIRBuilder

pytestmark = pytest.mark.offline


# Character references decode to text, exactly once (``&amp;nbsp;`` renders as
# the visible text ``&nbsp;``) and by the HTML rules (``&Tab`` without its
# semicolon is no reference), and a bare ``<`` that opens no tag is text too,
# so each of these headers is kept; the ordinary header is
# tests/parser/markdown/test_ir_builder.py::test_html_table_becomes_html_irtable_with_thead_and_dims.
@pytest.mark.parametrize("text", ["&lt;ID&gt;", "&amp;", "&amp;nbsp;", "&Tab", "< 5"])
def test_visible_headers_keep_their_original_markup(text: str) -> None:
    header = f"<thead><tr><th colspan='2'>{text}</th></tr></thead>"

    assert extract_thead_html(f"<table>{header}</table>") == header


@pytest.mark.parametrize(
    ("cell", "attr"),
    [
        pytest.param("&nbsp;", "", id="nbsp-no-attribute"),
        pytest.param(" ", ' data-rule="1 > 0"', id="space-quoted-gt-in-attribute"),
        pytest.param("<textarea>&nbsp;</textarea>", "", id="nbsp-in-rcdata-element"),
    ],
)
def test_markdown_ir_keeps_the_table_but_not_a_blank_header(cell, attr) -> None:
    html = (
        f"<table><thead><tr><th{attr}>{cell}</th></tr></thead>"
        "<tbody><tr><td>42</td></tr></tbody></table>"
    )
    extraction = extract_markdown(html, image_resolver=None)
    ir = NativeMarkdownIRBuilder().normalize(
        extraction.blocks,
        document_name="table.md",
        asset_dir_name="table.blocks.assets",
        parse_metadata={"md_tables": extraction.tables},
    )
    (table,) = ir.blocks[0].tables

    assert table.table_header is None
    assert table.html == html
    assert table.body_override and "<td>42</td>" in table.body_override
    assert (table.num_rows, table.num_cols) == (2, 1)


# Multi-line, so the line/column to index conversion is exercised.
_OUTER = "<thead>\n<tr><th>Outer</th></tr>\n</thead>"
_INNER = "<table><thead><tr><th>Inner</th></tr></thead></table>"
_TEMPLATE_HEAD = (
    "<thead><template><tbody></tbody></thead></template><tr><th>Year</th></tr></thead>"
)
_OMITTED_INNER = (
    "<table><thead><tr><th>In</th></tr><tbody><tr><td>i</td></tr></tbody></table>"
)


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
            f"<table>\n<tbody><tr><td>{_INNER}</td></tr></tbody>\n{_OUTER}</table>",
            _OUTER,
            id="scan-continues-past-nested-header",
        ),
        pytest.param(
            f"<table><thead><tr><th><table><tr><td>{_INNER}</td></tr></table>"
            "Outer</th></tr></thead></table>",
            f"<thead><tr><th><table><tr><td>{_INNER}</td></tr></table>"
            "Outer</th></tr></thead>",
            id="outer-header-holding-nested-table-is-not-truncated",
        ),
        pytest.param(
            "<table><thead><tr><th>A</th></tr></table>"
            "<table><thead><tr><th>B</th></tr></thead></table>",
            None,
            id="header-never-closed-before-its-table",
        ),
        pytest.param(
            '<table><thead><tr><th title="a>b</thead>c">H</th></tr></thead></table>',
            '<thead><tr><th title="a>b</thead>c">H</th></tr></thead>',
            id="quoted-gt-and-close-tag-in-attribute",
        ),
        pytest.param(
            "<table><thead><tr><th>a<b's</th></tr></thead>"
            "<tbody><tr><td>Jane's</td></tr></tbody></table>",
            "<thead><tr><th>a<b's</th></tr></thead>",
            id="apostrophes-in-text-are-not-attribute-quotes",
        ),
        pytest.param(
            "<table><thead><tr><th>H<textarea><table></textarea></th></tr></thead></table>",
            "<thead><tr><th>H<textarea><table></textarea></th></tr></thead>",
            id="table-tag-inside-rcdata-element-is-text",
        ),
        pytest.param(
            "<table><thead><tr><th><textarea><!--</textarea></th><th>Price</th></tr>"
            "</thead></table>",
            "<thead><tr><th><textarea><!--</textarea></th><th>Price</th></tr></thead>",
            id="comment-opener-inside-rcdata-element-hides-no-cell",
        ),
        pytest.param(
            "<table><thead><tr><th>Year</th></tr><tbody><tr><td>2026</td></tr></tbody></table>",
            "<thead><tr><th>Year</th></tr></thead>",
            id="thead-end-tag-omitted-before-tbody",
        ),
        pytest.param(
            "<table><thead><tr><th>Year</th></tr>\n<tfoot><tr><td>n</td></tr></tfoot></table>",
            "<thead><tr><th>Year</th></tr></thead>",
            id="thead-end-tag-omitted-before-tfoot",
        ),
        pytest.param(
            # The nested <tbody> sits deeper, so it does not end the outer header.
            f"<table><thead><tr><th>{_OMITTED_INNER}</th></tr><tbody></tbody></table>",
            f"<thead><tr><th>{_OMITTED_INNER}</th></tr></thead>",
            id="nested-tbody-does-not-imply-the-outer-thead-end",
        ),
        pytest.param(
            # A header whose only text sits in an inert <template> renders
            # nothing, so it is not a header.
            "<table><thead><template><tr><td>Ghost</td></tr></template></thead>"
            "<tbody><tr><td>1</td></tr></tbody></table>",
            None,
            id="template-only-header-is-not-visible-text",
        ),
        pytest.param(
            # <script> content is code, not rendered text.
            "<table><thead><script>var x = 1</script></thead>"
            "<tbody><tr><td>1</td></tr></tbody></table>",
            None,
            id="script-only-header-is-not-visible-text",
        ),
        pytest.param(
            # <style> content is CSS, not rendered text.
            "<table><thead><style>.a{color:red}</style></thead>"
            "<tbody><tr><td>1</td></tr></tbody></table>",
            None,
            id="style-only-header-is-not-visible-text",
        ),
        pytest.param(
            # Depth, not a flag: text after the inner </template> is still
            # inside the outer one, so it is still inert.
            "<table><thead><template><template>Inner</template>Ghost</template>"
            "</thead><tbody><tr><td>1</td></tr></tbody></table>",
            None,
            id="nested-template-header-is-not-visible-text",
        ),
        pytest.param(
            # The shape a generated page actually has: a header holding the
            # row template plus the script and stylesheet that fill it.
            '<table class="grid"><thead><template><tr><th>Ghost</th></tr>'
            "</template><script>render()</script><style>.grid{}</style></thead>"
            "<tbody><tr><td>1</td></tr></tbody></table>",
            None,
            id="generated-page-header-with-inert-content",
        ),
        pytest.param(
            # Template contents are inert: neither tag in it ends the header.
            f"<table>{_TEMPLATE_HEAD}<tbody><tr><td>1</td></tr></tbody></table>",
            _TEMPLATE_HEAD,
            id="section-tags-inside-a-template-do-not-end-the-header",
        ),
    ],
)
def test_extract_thead_returns_only_the_top_level_header(html, expected) -> None:
    assert extract_thead_html(html) == expected
