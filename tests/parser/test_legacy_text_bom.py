"""A UTF-8 signature is encoding metadata, not document content."""

import codecs

import pytest

from lightrag.parser.legacy.extractors import LegacyExtractionError, extract_text

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("suffix", ["txt", ".TXT"])
def test_utf8_bom_is_not_included_in_extracted_text(suffix):
    text = "中文 document\nsecond line"
    assert extract_text(codecs.BOM_UTF8 + text.encode(), suffix) == text


@pytest.mark.parametrize("content", [b"", b" \r\n\t"])
def test_bom_only_or_whitespace_file_is_rejected(content):
    with pytest.raises(LegacyExtractionError, match="no content or only whitespace"):
        extract_text(codecs.BOM_UTF8 + content, "txt")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("first\ufeffsecond", id="inner-bom"),
        # Text that merely looks like a Python bytes literal is still content.
        pytest.param("b'cos I love you", id="bytes-prefix-single-quote"),
        pytest.param('b"Hello" is a bytes literal', id="bytes-prefix-double-quote"),
    ],
)
def test_text_content_round_trips(text):
    assert extract_text(text.encode(), "txt") == text


def test_invalid_utf8_remains_an_error():
    with pytest.raises(LegacyExtractionError, match="not valid UTF-8"):
        extract_text(codecs.BOM_UTF8 + b"\xff", "txt")
