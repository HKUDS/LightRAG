"""Pin the web search demo's selection parsing and document naming.

Both helpers are pure, so they are loaded on their own; importing the demo
would pull in the web search client and the Ollama binding.
"""

import hashlib
import re
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

from tests.examples._demo_source import load_demo_definition

pytestmark = pytest.mark.offline

DEMO = "unofficial-sample/lightrag_web_search_demo.py"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", [0, 1, 2, 3]),
        ("ALL", [0, 1, 2, 3]),
        ("3,1", [2, 0]),
        ("2 2, 9 0 x 4", [1, 3]),
    ],
)
def test_parse_selection(text, expected):
    parse_selection = load_demo_definition(DEMO, "parse_selection", {"re": re})
    assert parse_selection(text, 4) == expected


def test_source_file_path_is_unique_per_url_and_keeps_the_host():
    source_file_path = load_demo_definition(
        DEMO,
        "source_file_path",
        {"re": re, "hashlib": hashlib, "urlparse": urlparse},
    )
    first = source_file_path(SimpleNamespace(url="https://docs.python.org/3/a.html"))
    second = source_file_path(SimpleNamespace(url="https://docs.python.org/3/b.html"))

    assert first.startswith("docs.python.org-") and first.endswith(".md")
    assert first != second
    assert "/" not in first
