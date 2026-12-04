"""Adjacent-chunk expansion must partition the answer cache by EFFECTIVE value.

``chunk_expand_neighbors`` widens the context around every retrieved chunk, so
an answer cached without expansion must not be served once expansion is on.
The key component is conditional -- present only when the resolved value is
positive -- which is what keeps every default-off entry written before this
feature hitting, with no ``_ANSWER_CACHE_POLICY_VERSION`` bump.

The component carries the EFFECTIVE value (first positive of request, config),
not the raw request: request 0 under config 2 and request 2 under config 0
build the same context and must share one entry, while a request override keys
on the override. The cache row's ``queryparam`` metadata records the same
effective value for observability; it is not hashed.

Pattern host: ``test_query_cache_keyword_fallback.py`` (conditional component,
shared helpers imported from ``test_query_cache_user_prompt_prefix.py``).
"""

import pytest

from .test_query_cache_user_prompt_prefix import (
    _answer_cache_keys,
    _FakeKVStorage,
    _kg_param,
    _naive_param,
    _preprefix_answer_cache_key,
    _query_global_config,
    _RecordingModel,
    _run_kg,
    _run_naive,
    stub_query_context,  # noqa: F401  (pytest fixture)
)

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param,keywords",
    [(_run_naive, _naive_param, None), (_run_kg, _kg_param, ("", "Tesla"))],
)
async def test_expansion_keys_on_the_effective_value(
    runner,
    param,
    keywords,
    stub_query_context,  # noqa: F811
):
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model)

    # Default off: the written key is the historical one, bit for bit, and the
    # metadata records 0. This is the cache-continuity regression pin.
    await runner(param(), cfg, cache)
    (default_key,) = _answer_cache_keys(cache)
    assert default_key == _preprefix_answer_cache_key(param(), cfg, keywords=keywords)
    assert cache._store[default_key]["queryparam"]["chunk_expand_neighbors"] == 0

    # Config on, request 0 inherits it: a new key, metadata records the
    # effective 2 rather than the raw request 0.
    cfg["chunk_expand_neighbors"] = 2
    inherited = await runner(param(), cfg, cache)
    assert inherited.content == "answer-2"
    (config_key,) = [k for k in _answer_cache_keys(cache) if k != default_key]
    assert cache._store[config_key]["queryparam"]["chunk_expand_neighbors"] == 2

    # Request 2 with config off resolves to the same effective value: the two
    # requests build the same context and share the entry.
    del cfg["chunk_expand_neighbors"]
    shared = await runner(param(chunk_expand_neighbors=2), cfg, cache)
    assert shared.content == "answer-2"
    assert model.calls == 2
    assert len(_answer_cache_keys(cache)) == 2

    # Request 3 overrides config 2: keys on the override, not the config.
    cfg["chunk_expand_neighbors"] = 2
    override = await runner(param(chunk_expand_neighbors=3), cfg, cache)
    assert override.content == "answer-3"
    assert model.calls == 3
    assert len(_answer_cache_keys(cache)) == 3
    (override_key,) = [
        k for k in _answer_cache_keys(cache) if k not in (default_key, config_key)
    ]
    assert cache._store[override_key]["queryparam"]["chunk_expand_neighbors"] == 3
