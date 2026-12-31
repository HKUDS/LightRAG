"""initialize_lmdeploy_pipeline must honor the log_level it is given."""

import sys
from types import SimpleNamespace

import pytest

from lightrag.llm.lmdeploy import initialize_lmdeploy_pipeline

pytestmark = pytest.mark.offline


@pytest.fixture
def pipeline_kwargs(monkeypatch):
    """A fake lmdeploy whose pipeline() records the kwargs it is called with."""
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(
        sys.modules,
        "lmdeploy",
        SimpleNamespace(
            pipeline=fake_pipeline,
            ChatTemplateConfig=lambda **_kwargs: SimpleNamespace(),
            TurbomindEngineConfig=lambda **_kwargs: SimpleNamespace(),
        ),
    )
    initialize_lmdeploy_pipeline.cache_clear()
    yield captured
    initialize_lmdeploy_pipeline.cache_clear()


@pytest.mark.parametrize("log_level", ["INFO", "WARNING"])
def test_log_level_is_forwarded_to_pipeline(pipeline_kwargs, log_level):
    """log_level is part of the initializer's signature and cache key; the
    pipeline must be built with the requested level instead of a hardcoded one."""
    initialize_lmdeploy_pipeline("model", log_level=log_level)

    assert pipeline_kwargs["log_level"] == log_level
