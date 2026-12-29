"""Literal examples must not trigger image resolution or become blocks."""

import pytest

from lightrag.parser.markdown import extract as extract_module
from lightrag.parser.markdown.extract import (
    ResolvedImage,
    _indented_code_lines,
    _replace_inline_images,
    extract_markdown,
)

pytestmark = pytest.mark.offline


def _resolved(line: str) -> tuple[list[str], str]:
    calls: list[str] = []
    out = _replace_inline_images(line, lambda src: calls.append(src) or "<img>")
    return calls, out


@pytest.mark.parametrize(
    "literal",
    [
        r"\![example](example.png)",
        "`![example](example.png)`",
        "``a ` tick ![example](example.png)``",
        "``![example](example.png)` still code``",
        # A backslash escapes one backtick; the rest of the run still opens.
        r"\``![example](example.png)`",
        # The code span opened in the alt text swallows its ``]``.
        "![a `b](example.png)`",
        # An escaped ``]`` never ends the alt text.
        r"![a\](example.png)",
        # Indented code, which the ``" and"`` line after the blank line ends.
        "    ![code](code.png)\n\n",
        "\t![tab](tab.png)\n\n",
        # Code in a quote: the indent follows the container marker.
        ">     ![q](q.png)\n\n",
        # The quote continues after the fence, with a real image.
        "> ```md\n> ![example](example.png)\n> ```\n>",
        # A list inside the quote, with the quote end closing the fence.
        "> - ~~~md\n>   ![example](example.png)\n\n",
        # U+2028 splits the extractor's lines, but not the quoted source line.
        "> ~~~md\n> prefix\u2028![example](example.png)\n> ~~~\n\n",
        # Front matter is skipped, so the parser's line numbers are offset.
        "---\ntitle: x\n---\n\n    ![fm](fm.png)\n\n",
        # Block payload examples in indented code stay code, not an equation
        # or a table.
        "    $$x^2 + y^2 = z^2$$\n\n",
        "    | Name | Age |\n    | --- | --- |\n    | Bob | 30 |\n\n",
        "    <table><tr><td>Engine</td><td>native</td></tr></table>\n\n",
        "\t$$x^2$$\n\n",
        "- Example:\n\n      $$x^2$$\n\n",
        # Raw-text HTML blocks (CommonMark types 1–5): image syntax inside
        # is literal text and no payload inside may materialize.
        "<pre>\n# not a heading\n$$x^2$$\n| a | b |\n| --- | --- |\n"
        "<table><tr><td>Engine</td></tr></table><table><tr><td>B</td></tr></table>\n"
        "![example](example.png)\n</pre>\n\n",
        "<script>![example](example.png)</script>\n\n",
        "<style>![example](example.png)</style>\n\n",
        "<textarea>![example](example.png)</textarea>\n\n",
        "<!--\n![example](example.png)\n-->\n\n",
        "<?php\n![example](example.png)\n?>\n\n",
        "<!DOCTYPE\n![example](example.png)>\n\n",
        "<![CDATA[\n![example](example.png)\n]]>\n\n",
    ],
)
def test_literal_examples_are_preserved_without_resolving(literal):
    calls = []

    class Resolver:
        def resolve(self, src):
            calls.append(src)
            return ResolvedImage(kind="external", url=src)

    result = extract_markdown(
        literal + " and ![real](real.png)", image_resolver=Resolver()
    )
    assert calls == ["real.png"]
    assert len(result.drawings) == 1
    assert not result.equations
    assert not result.tables
    assert literal.replace("\u2028", "\n") in result.blocks[0]["content"]


@pytest.mark.parametrize(
    "prefix",
    [
        r"\\",  # an escaped backslash escapes nothing after it
        "`unclosed ",  # an unclosed run protects nothing
        r"\`",  # an escaped single backtick opens nothing
        r"`a\`",  # a backslash does not escape a closing run
        "``a`` ",  # a closed span ends before the image
        # An indented line that CommonMark does not read as code.
        "Paragraph\n    ",  # a lazy paragraph continuation
        # Lines the extractor takes as a table, but CommonMark as paragraph text.
        "para\n    | a | b |\n    |---|---|\n    ",
    ],
)
def test_escaped_backslash_or_unclosed_code_does_not_hide_image(prefix):
    calls = []

    class Resolver:
        def resolve(self, src):
            calls.append(src)
            return ResolvedImage(kind="external", url=src)

    result = extract_markdown(prefix + "![real](real.png)", image_resolver=Resolver())
    assert calls == ["real.png"]
    assert len(result.drawings) == 1


@pytest.mark.parametrize(
    "line",
    [
        "![a `b` c](real.png)",  # a span closed inside the alt text
        r"![a\\](real.png)",  # an escaped backslash before ``]``
        '![a ``b`` c](real.png "title")',
    ],
)
def test_code_and_escapes_closed_inside_alt_text_keep_the_image(line):
    calls, out = _resolved(line)
    assert calls == ["real.png"]
    assert out == "<img>"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # After the unclosed ``x`` run scans the whole line, the closed `a`
        # span must not make the later `b ...` span look unclosed.
        ("``x `a` `b ![i](i.png)` `", []),
        ("``x `a` `in ``` t` ![real](real.png) ```", ["real.png"]),
    ],
)
def test_a_closed_span_does_not_hide_a_later_closer(line, expected):
    calls, _ = _resolved(line)
    assert calls == expected


def test_skipped_code_spans_are_copied_verbatim():
    line = "`a` ``b ` c`` ![x](x.png) `![y](y.png)` tail"
    calls, out = _resolved(line)
    assert calls == ["x.png"]
    assert out == "`a` ``b ` c`` <img> `![y](y.png)` tail"


def test_a_document_without_an_indented_image_is_not_block_parsed(monkeypatch):
    parsed = []

    class Parser:
        def parse(self, text):
            parsed.append(text)
            raise AssertionError("block parser called")

    monkeypatch.setattr(extract_module, "_BLOCK_PARSER", Parser())
    calls = []

    class Resolver:
        def resolve(self, src):
            calls.append(src)
            return ResolvedImage(kind="external", url=src)

    # Prose comparisons, autolinks and non-literal tags (types 6–7) must not
    # trigger the block parser; indented lines and images alone must not either.
    extract_markdown(
        "x < y\n<div>text</div>\n<https://example.com>\n<br>\n"
        "Para ![a](a.png)\n\n    code\n\n  ![b](b.png)    ![c](c.png)\n",
        image_resolver=Resolver(),
    )
    assert parsed == []
    assert calls == ["a.png", "b.png", "c.png"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # ``str.splitlines`` breaks at U+2028 and form feed, CommonMark does
        # not: ``x``/``y`` are one line, so the extractor's fourth line is
        # CommonMark's third, the code line.
        pytest.param("x\u2028y\n\n    ![c](c.png)\n", {3}, id="separator-before-code"),
        # One CommonMark line, a paragraph: the indented part is no code
        # (the reproducer of the old ``"\\n".join(lines)`` parse).
        pytest.param(
            "para\u2028\u2028    ![real](real.png)\n",
            set(),
            id="separator-in-paragraph",
        ),
    ],
)
def test_indented_code_lines_follow_commonmark_line_ends(text, expected):
    assert _indented_code_lines(text, text.splitlines(), 0) == expected
