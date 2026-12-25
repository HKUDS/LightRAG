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
        pytest.param(">190 mg/dL is severe", ">190", id="leading-greater-than"),
        pytest.param(">= $5M in revenue", ">= $5M", id="leading-greater-equal"),
    ],
)
def test_spaced_angle_pipe_in_description_does_not_split_entity(description, marker):
    """Prose that mentions ``<|>`` or a bare ``<#>`` must stay one description field.

    A comparison that opens the description keeps its ``>`` too: next to the
    delimiter it reads like a doubled closing bracket.
    """
    record = f"entity{_DELIM}ShellRedirect{_DELIM}concept{_DELIM}{description}"
    fixed = fix_tuple_delimiter_corruption(record, _CORE, _DELIM)
    attrs = split_string_by_multi_markers(fixed, [_DELIM])
    assert len(attrs) == 4
    entity = _handle_single_entity_extraction(attrs, "chunk-1", 1, "docs.md")
    assert entity is not None
    assert entity["entity_name"] == "ShellRedirect"
    assert marker in entity["description"]


@pytest.mark.parametrize(
    "description",
    [
        pytest.param("Pseudocode guard: if (x <|| y) then skip", id="double-pipe"),
        pytest.param(
            ">100 units, guard if (x <|| y)", id="leading-greater-than-double-pipe"
        ),
    ],
)
def test_spaced_double_pipe_in_description_does_not_split_entity(description):
    """Prose/code that mentions ``<||`` must not become an extra delimiter.

    Nor does it end the last field: a comparison before it keeps its ``>``.
    """
    record = f"entity{_DELIM}Guard{_DELIM}concept{_DELIM}{description}"
    fixed = fix_tuple_delimiter_corruption(record, _CORE, _DELIM)
    attrs = split_string_by_multi_markers(fixed, [_DELIM])
    assert len(attrs) == 4
    entity = _handle_single_entity_extraction(attrs, "chunk-2", 1, "docs.md")
    assert entity is not None
    assert "<||" in entity["description"]
    assert attrs[3] == description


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
        pytest.param(
            "entity<|#|>>ShellRedirect<|#|>>concept<|#|>>Kept description",
            id="doubled-closer",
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


@pytest.mark.parametrize(
    "after_name",
    [
        pytest.param(_DELIM, id="healthy-delimiter"),
        pytest.param("<||", id="glued-double-pipe"),
    ],
)
def test_leading_greater_than_in_a_name_is_still_dropped(after_name):
    """Stored names were parsed without the ``>``; keeping it would split them."""
    record = f"entity{_DELIM}>90% uptime{after_name}concept{_DELIM}>99% is the goal"
    fixed = fix_tuple_delimiter_corruption(record, _CORE, _DELIM)
    attrs = split_string_by_multi_markers(fixed, [_DELIM])
    assert attrs == ["entity", "90% uptime", "concept", ">99% is the goal"]
