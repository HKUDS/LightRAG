"""``exact_entity_match`` is a three-state field on the shared QueryRequest."""

from __future__ import annotations

import importlib
import sys

import pytest

from lightrag.base import QueryParam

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


def test_omitted_exact_entity_match_uses_the_queryparam_default():
    request = _build()
    assert request.exact_entity_match is None
    param = request.to_query_params(is_stream=False)
    assert getattr(param, "exact_entity_match", None) is QueryParam().exact_entity_match


@pytest.mark.parametrize("value", [True, False])
def test_explicit_exact_entity_match_is_forwarded(value):
    param = _build(exact_entity_match=value).to_query_params(is_stream=False)
    assert getattr(param, "exact_entity_match", None) is value


def test_queryparam_exposes_the_option_at_the_end_of_the_dataclass():
    import dataclasses

    names = [field.name for field in dataclasses.fields(QueryParam)]
    assert names[-1] == "exact_entity_match"
    assert QueryParam().exact_entity_match is False
