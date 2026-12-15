"""Literal image examples must not trigger image resolution."""

import pytest

from lightrag.parser.markdown.extract import (
    ResolvedImage,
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
    ],
)
def test_literal_images_are_preserved_without_resolving(literal):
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
    assert literal in result.blocks[0]["content"]


@pytest.mark.parametrize(
    "prefix",
    [
        r"\\",  # an escaped backslash escapes nothing after it
        "`unclosed ",  # an unclosed run protects nothing
        r"\`",  # an escaped single backtick opens nothing
        r"`a\`",  # a backslash does not escape a closing run
        "``a`` ",  # a closed span ends before the image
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


def _extract_with_calls(markdown: str):
    calls: list[str] = []

    class Resolver:
        def resolve(self, src):
            calls.append(src)
            return ResolvedImage(kind="external", url=src)

    return calls, extract_markdown(markdown, image_resolver=Resolver())


@pytest.mark.parametrize(
    ("markdown", "literal"),
    [
        pytest.param(
            "# Guide\n\nExample:\n\n    ![logo](logo.png)\n\nEnd\n",
            "    ![logo](logo.png)",
            id="after-paragraph-blank",
        ),
        # CommonMark starts an indented code block after any block that is not
        # a paragraph, with or without a blank line in between.
        pytest.param("# H\n    ![a](a.png)\n", "    ![a](a.png)", id="after-heading"),
        pytest.param(
            "```\ncode\n```\n    ![f](f.png)\n",
            "    ![f](f.png)",
            id="after-fence",
        ),
        pytest.param("\t![t](t.png)\n", "\t![t](t.png)", id="tab"),
        # A thematic break ends a paragraph too, so the indented line is code.
        # The spaces between the marks make ``* * *`` and ``- - -`` list-item
        # shaped; the break still wins over the list-marker reading.
        pytest.param(
            "Intro\n\n---\n    ![hr](hr.png)\n",
            "    ![hr](hr.png)",
            id="after-thematic-break",
        ),
        pytest.param(
            "Intro\n\n* * *\n    ![hr](hr.png)\n",
            "    ![hr](hr.png)",
            id="after-star-thematic-break",
        ),
        pytest.param(
            "Intro\n\n- - -\n    ![hr](hr.png)\n",
            "    ![hr](hr.png)",
            id="after-spaced-dash-thematic-break",
        ),
        # A column-0 break ends an open list, so the indented line is code.
        pytest.param(
            "- item\n* * *\n    ![code](code.png)\n",
            "    ![code](code.png)",
            id="thematic-break-ends-list",
        ),
        # A setext underline turns the paragraph above into a heading, which
        # ends it; ``--`` is no thematic break, so it reaches the setext rule.
        pytest.param(
            "Title\n===\n    ![h1](h1.png)\n",
            "    ![h1](h1.png)",
            id="after-setext-equals",
        ),
        pytest.param(
            "Title\n--\n    ![h2](h2.png)\n",
            "    ![h2](h2.png)",
            id="after-setext-dashes",
        ),
    ],
)
def test_indented_code_keeps_image_syntax_literal(markdown, literal):
    calls, result = _extract_with_calls(markdown)

    assert calls == []
    assert not result.drawings
    assert literal in result.blocks[0]["content"]


def test_image_after_an_indented_code_block_still_resolves():
    calls, result = _extract_with_calls("    ![code](code.png)\n\n![real](real.png)\n")

    assert calls == ["real.png"]
    assert "    ![code](code.png)" in result.blocks[0]["content"]
    assert [d["src"] for d in result.drawings.values()] == ["real.png"]


@pytest.mark.parametrize(
    ("markdown", "src"),
    [
        pytest.param("- item\n    ![list](l.png)\n", "l.png", id="list-continuation"),
        pytest.param("- item\n\n    ![list](l.png)\n", "l.png", id="list-after-blank"),
        pytest.param(
            "Paragraph\n    ![cont](c.png)\n", "c.png", id="paragraph-continuation"
        ),
        # An indented break stays inside the list, so the indented image is
        # list content, not an indented code block.
        pytest.param(
            "- item\n  * * *\n    ![inside](i.png)\n",
            "i.png",
            id="thematic-break-inside-list",
        ),
        # An unquoted ``===`` cannot underline a blockquote paragraph, even
        # after a lazy line: it continues that paragraph, and so does the
        # indented line.
        pytest.param(
            "> quote\nlazy\n===\n    ![q](q.png)\n",
            "q.png",
            id="equals-after-blockquote",
        ),
        # An over-indented fence after a paragraph is no fence: its lines
        # continue the paragraph, and so does the image after it.
        pytest.param(
            "para\n    ~~~\n    ~~~\n    ![real](real.png)\n",
            "real.png",
            id="over-indented-fence-continues-paragraph",
        ),
        # Inside an over-indented fence (indented code), a shallower line is
        # paragraph text in CommonMark, which the image then continues.
        pytest.param(
            "* * *\n    ~~~\n  text\n    ~~~\n    ![t](t.png)\n",
            "t.png",
            id="paragraph-inside-over-indented-fence",
        ),
    ],
)
def test_indented_image_outside_an_indented_code_block_resolves(markdown, src):
    calls, result = _extract_with_calls(markdown)

    assert calls == [src]
    assert len(result.drawings) == 1
