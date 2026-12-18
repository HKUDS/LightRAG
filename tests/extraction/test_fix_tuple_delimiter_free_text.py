"""Regression: delimiter repair must not forge separators inside free text."""

import pytest

from lightrag.operate import (
    _handle_single_entity_extraction,
)
from lightrag.utils import fix_tuple_delimiter_corruption, split_string_by_multi_markers

pytestmark = pytest.mark.offline

_DELIM = "<|#|>"
_CORE = "#"


@pytest.mark.parametrize(
    ("description", "marker"),
    [
        pytest.param(
            "Documents the shell redirect form a <|> b used in pipelines",
            "<|>",
            id="angle-pipe",
        ),
        pytest.param(
            "pgvector orders rows by a <#> b, the negative inner product",
            "<#>",
            id="bare-core",
        ),
    ],
)
def test_spaced_angle_pipe_in_description_does_not_split_entity(description, marker):
    """Prose that mentions ``<|>`` or a bare ``<#>`` must stay one description field."""
    record = f"entity{_DELIM}ShellRedirect{_DELIM}concept{_DELIM}{description}"
    fixed = fix_tuple_delimiter_corruption(record, _CORE, _DELIM)
    attrs = split_string_by_multi_markers(fixed, [_DELIM])
    assert len(attrs) == 4
    entity = _handle_single_entity_extraction(attrs, "chunk-1", 1, "docs.md")
    assert entity is not None
    assert entity["entity_name"] == "ShellRedirect"
    assert marker in entity["description"]


def test_spaced_double_pipe_in_description_does_not_split_entity():
    """Prose/code that mentions ``<||`` must not become an extra delimiter."""
    description = "Pseudocode guard: if (x <|| y) then skip"
    record = f"entity{_DELIM}Guard{_DELIM}concept{_DELIM}{description}"
    fixed = fix_tuple_delimiter_corruption(record, _CORE, _DELIM)
    attrs = split_string_by_multi_markers(fixed, [_DELIM])
    assert len(attrs) == 4
    entity = _handle_single_entity_extraction(attrs, "chunk-2", 1, "docs.md")
    assert entity is not None
    assert "<||" in entity["description"]


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(
            "entity<|>ShellRedirect<|>concept<|>Kept description", id="no-core"
        ),
        pytest.param(
            "entity<#>ShellRedirect<#>concept<#> Kept description", id="no-pipes"
        ),
        pytest.param(
            "entity<#|>ShellRedirect<|#>concept<#|> Kept description",
            id="one-pipe-spaced",
        ),
    ],
)
def test_glued_missing_core_delimiter_still_repaired(broken):
    """LLM field separators missing the core or pipes still repair."""
    fixed = fix_tuple_delimiter_corruption(broken, _CORE, _DELIM)
    attrs = split_string_by_multi_markers(fixed, [_DELIM])
    assert attrs == [
        "entity",
        "ShellRedirect",
        "concept",
        "Kept description",
    ]
    entity = _handle_single_entity_extraction(attrs, "chunk-3", 1, "docs.md")
    assert entity is not None
    assert entity["description"] == "Kept description"
