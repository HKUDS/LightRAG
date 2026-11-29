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


@pytest.mark.parametrize("text", ["b'cos I love you", 'b"Hello" is a bytes literal'])
def test_text_starting_with_a_bytes_literal_prefix_is_content(text):
    """Lyrics or a source file may begin with ``b'``/``b"``; that is valid text."""
    assert extract_text(text.encode(), "txt") == text


def test_inner_bom_character_is_preserved():
    text = "first\ufeffsecond"
    assert extract_text(text.encode(), "txt") == text


def test_invalid_utf8_remains_an_error():
    with pytest.raises(LegacyExtractionError, match="not valid UTF-8"):
        extract_text(codecs.BOM_UTF8 + b"\xff", "txt")
