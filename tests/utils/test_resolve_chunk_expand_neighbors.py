"""Unit tests for ``resolve_chunk_expand_neighbors`` — the expansion knob rule.

One rule, one place: the effective value is the first positive of (request,
config), else 0. A request of 0 inherits the config, so a request cannot force
expansion off when the operator configured it on; non-positive values on
either side mean off. Sibling host: ``test_resolve_user_prompt.py``.
"""

from __future__ import annotations

import pytest

from lightrag.base import QueryParam
from lightrag.utils import resolve_chunk_expand_neighbors

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "request_n,config,expected",
    [
        pytest.param(0, {}, 0, id="both-off"),
        pytest.param(2, {}, 2, id="request-only"),
        pytest.param(0, {"chunk_expand_neighbors": 3}, 3, id="request-0-inherits"),
        pytest.param(2, {"chunk_expand_neighbors": 3}, 2, id="request-wins"),
        pytest.param(5, {"chunk_expand_neighbors": 0}, 5, id="config-0-no-block"),
        pytest.param(-1, {"chunk_expand_neighbors": 3}, 3, id="negative-inherits"),
        pytest.param(0, {"chunk_expand_neighbors": -2}, 0, id="negative-config-off"),
        pytest.param(-1, {"chunk_expand_neighbors": -2}, 0, id="both-negative-off"),
    ],
)
def test_resolution_priority(request_n, config, expected):
    param = QueryParam(chunk_expand_neighbors=request_n)
    assert resolve_chunk_expand_neighbors(param, config) == expected


@pytest.mark.parametrize(
    "config,expected",
    [
        pytest.param({}, 0, id="no-config"),
        pytest.param({"chunk_expand_neighbors": 4}, 4, id="config"),
    ],
)
def test_param_without_the_attribute_falls_back_to_config(config, expected):
    assert resolve_chunk_expand_neighbors(object(), config) == expected
