"""``chunk_expand_neighbors`` on QueryRequest: omitted/null inherits, int passes.

The field rides the existing ``to_query_params`` model_dump with no special
casing: ``exclude_none=True`` drops an omitted or null field so ``QueryParam``
supplies its default 0 (= inherit the server configuration), while an explicit
integer passes through unchanged. ``ge=0`` rejects negatives at the boundary.

Like ``test_query_user_prompt_prefix_field``, this validates the model rather
than driving HTTP: ``QueryRequest`` is what the three query routes share.
"""

from __future__ import annotations

import importlib
import sys

import pytest
from pydantic import ValidationError

# lightrag.api.config parses argv at import time, so the import has to be guarded
# the way the rest of the API tests guard it.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_query_routes = importlib.import_module("lightrag.api.routers.query_routes")
sys.argv = _original_argv

QueryRequest = _query_routes.QueryRequest

pytestmark = pytest.mark.offline


def _build(**overrides) -> QueryRequest:
    payload = {"query": "what is this about"}
    payload.update(overrides)
    return QueryRequest(**payload)


@pytest.mark.parametrize(
    "overrides,expected",
    [
        pytest.param({}, 0, id="omitted-inherits"),
        pytest.param({"chunk_expand_neighbors": None}, 0, id="null-inherits"),
        pytest.param({"chunk_expand_neighbors": 0}, 0, id="explicit-zero-inherits"),
        pytest.param({"chunk_expand_neighbors": 3}, 3, id="explicit-int-passes"),
    ],
)
def test_expansion_field_reaches_queryparam(overrides, expected):
    param = _build(**overrides).to_query_params(is_stream=False)
    assert param.chunk_expand_neighbors == expected


def test_negative_expansion_is_rejected():
    with pytest.raises(ValidationError):
        _build(chunk_expand_neighbors=-1)
