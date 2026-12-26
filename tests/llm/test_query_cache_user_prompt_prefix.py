"""The server-side ``user_prompt_prefix`` must partition the answer cache.

``USER_PROMPT_PREFIX`` lets an operator prepend global instructions to every
request's ``QueryParam.user_prompt``. It changes the generated text, so it has
to reach the answer-cache key: otherwise an operator who edits the prefix keeps
being served answers written under the old one.

The key component was changed in place -- ``query_param.user_prompt or ""``
became the COMPOSED text -- rather than appended as a new component. That is
what keeps ``_ANSWER_CACHE_POLICY_VERSION`` at v2: with no prefix configured
the composed text is byte-identical to the old value, so an entry with
compatible retrieval settings still hits. These tests pin both halves.

``disable_user_prompt_prefix`` is deliberately NOT a key component of its own:
it acts only through the composed text, so a disabled request with a prefix
configured must share an entry with a request that never had one.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.base import QueryContextResult, QueryParam
from lightrag.operate import kg_query, naive_query
from lightrag.prompt import PROMPTS
from lightrag.utils import (
    Tokenizer,
    compute_args_hash,
    get_llm_cache_identity,
    serialize_llm_cache_identity,
)


class _FakeTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def _FakeTokenizer() -> Tokenizer:
    return Tokenizer("fake", _FakeTokenizerImpl())


class _FakeKVStorage:
    def __init__(self):
        self.global_config = {"enable_llm_cache": True}
        self._store = {}

    async def get_by_id(self, key):
        return self._store.get(key)

    async def upsert(self, entries):
        self._store.update(entries)


class _FakeChunksVDB:
    cosine_better_than_threshold = 0.2

    async def query(self, *_args, **_kwargs):
        return [
            {
                "id": "chunk-1",
                "content": "User prompt prefix cache partitioning test chunk.",
                "file_path": "test.md",
            }
        ]


class _RecordingModel:
    """Counts calls and records the system prompt each call received."""

    def __init__(self):
        self.calls = 0
        self.system_prompts = []

    async def __call__(self, *_args, **kwargs):
        self.calls += 1
        self.system_prompts.append(kwargs.get("system_prompt"))
        return f"answer-{self.calls}"


QUERY = "who is Tesla?"
PREFIX_A = "Always answer in Chinese.\n\n"
PREFIX_B = "Always answer in French.\n\n"
USER_PROMPT = "Reply in one sentence."


def _query_global_config(llm_func, prefix=None) -> dict:
    cfg = {
        "tokenizer": _FakeTokenizer(),
        "role_llm_funcs": {"query": llm_func},
        "addon_params": {"language": "en"},
        "min_rerank_score": 0.0,
        "max_total_tokens": 4096,
    }
    if prefix is not None:
        cfg["user_prompt_prefix"] = prefix
    return cfg


def _answer_cache_keys(cache: _FakeKVStorage) -> list[str]:
    return [key for key in cache._store if ":query:" in key]


def _preprefix_answer_cache_key(
    param: QueryParam,
    cfg: dict,
    *,
    keywords: tuple[str, str] | None = None,
    kg_total_budget: bool = True,
    cosine_threshold: bool = True,
    vector_evidence: bool = True,
    naive_chunk: tuple[str, str] = (
        "User prompt prefix cache partitioning test chunk.",
        "test.md",
    ),
) -> str:
    """Frozen snapshot of the answer-cache key as composed BEFORE this feature.

    Deliberately duplicates the historical argument list rather than reusing
    production code: the point is to prove an entry written by the old code is
    still served when no prefix is configured. Do NOT refresh this when new key
    fields are added -- if a later change makes this miss, that change costs
    every deployment its warm answer cache and must be a deliberate decision.

    Refreshed ONCE, deliberately, in PR #3877: the KG chunk-selection settings
    (``related_chunk_number`` / ``kg_chunk_pick_method``) joined the key because
    changing either changes the retrieved context, and serving an answer cached
    under the previous setting is a wrong answer. That retires every KG answer
    entry written before it; a stale answer is worse than a cold cache. The
    naive branch is untouched -- it does not carry these components. The
    defaults below are written as literals on purpose: if ``DEFAULT_*`` ever
    moves, this snapshot must go red again rather than follow it silently.

    Refreshed a second time, deliberately, in PR #4221: ``max_total_tokens``
    started capping the whole rendered KG context, so a request may now keep
    fewer graph records or chunks than the context an older entry was written
    from, and that entry's citations would point at references the new list
    no longer has. The unconditional ``kg_total_budget`` component retires
    every KG answer entry written before it; pass ``kg_total_budget=False`` to
    get the key the code before that change wrote. Naive is untouched again.

    Refreshed a third time, deliberately, for the per-workspace corpus version:
    the answer key now folds in the token an entry was written under, so every
    entry written before the corpus version existed is unreachable. An empty
    token is what a workspace that has never moved uses, and the test config
    has no configuration storage, so this snapshot carries the same empty
    component the production code uses here.

    Refreshed a fourth time, deliberately: every key now carries the cosine
    threshold of the vector stores it searched (naive: the chunk store; KG:
    entity, relationship and chunk stores), because raising one drops evidence
    a cached answer still cites. The threshold an older entry was retrieved
    under is unknown, so every entry written before must miss; pass
    ``cosine_threshold=False`` to get the key the code before that change
    wrote. The values are literals for the same reason as the defaults above.

    KG vector selection now includes the rendered context from stub_query_context.
    Older entries may cite chunks selected during a vector read failure.

    Naive answers without reranking now carry the rendered vector evidence
    too. Older entries cannot identify the chunks their citations referred
    to. Pass vector_evidence=False to reconstruct such a key.
    """
    args = [
        "query-answer-cache-v2",
        param.mode,
        QUERY,
        param.response_type,
        param.top_k,
        param.chunk_top_k,
        param.max_entity_tokens,
        param.max_relation_tokens,
        param.max_total_tokens,
    ]
    if keywords is not None:
        args.extend(keywords)
    args.extend(
        [
            param.user_prompt or "",
            param.enable_rerank,
            cfg.get("enable_content_headings", False),
        ]
    )
    if keywords is not None:
        args.extend(
            [
                "\n<kg_chunk_selection>\n",
                cfg.get("related_chunk_number", 5),
                cfg.get("kg_chunk_pick_method", "VECTOR"),
            ]
        )
        if kg_total_budget:
            args.append("\n<kg_total_budget>\n")
        if cosine_threshold:
            args.extend(["\n<cosine_threshold>\n", 0.3, 0.4, 0.2])
        if vector_evidence:
            args.extend(["\n<vector_evidence>\n", "KG CONTEXT"])
    else:
        if cosine_threshold:
            args.extend(["\n<cosine_threshold>\n", 0.2])
        if vector_evidence:
            content, path = naive_chunk
            context = PROMPTS["naive_query_context"].format(
                text_chunks_str=json.dumps({"reference_id": "1", "content": content}),
                reference_list_str=f"[1] {path}",
            )
            args.extend(["\n<vector_evidence>\n", context])
    args.extend(
        [
            "\n<corpus_version>\n",
            "",
            "\n<llm_identity>\n",
            serialize_llm_cache_identity(get_llm_cache_identity(cfg, "query")),
        ]
    )
    return f"{param.mode}:query:{compute_args_hash(*args)}"


@pytest.fixture
def stub_query_context(monkeypatch):
    """Skip retrieval: kg_query only forwards its storage args into this call."""

    async def _fake_build_query_context(*_args, **_kwargs):
        return QueryContextResult(context="KG CONTEXT", raw_data={})

    monkeypatch.setattr(
        "lightrag.operate._build_query_context", _fake_build_query_context
    )


def _naive_param(**overrides) -> QueryParam:
    return QueryParam(mode="naive", enable_rerank=False, **overrides)


def _kg_param(**overrides) -> QueryParam:
    return QueryParam(
        mode="local", enable_rerank=False, ll_keywords=["Tesla"], **overrides
    )


async def _run_naive(param, cfg, cache, system_prompt=None):
    return await naive_query(
        QUERY,
        _FakeChunksVDB(),
        param,
        cfg,
        hashing_kv=cache,
        system_prompt=system_prompt,
    )


async def _run_kg(param, cfg, cache, system_prompt=None):
    # Unequal thresholds, so a key that swaps or drops a store goes red.
    return await kg_query(
        QUERY,
        None,
        SimpleNamespace(cosine_better_than_threshold=0.3),
        SimpleNamespace(cosine_better_than_threshold=0.4),
        None,
        param,
        cfg,
        hashing_kv=cache,
        system_prompt=system_prompt,
        chunks_vdb=_FakeChunksVDB(),
    )


# ---------------------------------------------------------------------------
# The prefix reaches the model.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
@pytest.mark.parametrize("user_prompt", [USER_PROMPT, None, ""])
async def test_prefix_is_prepended_into_the_system_prompt(
    runner, param, user_prompt, stub_query_context
):
    """With or without a request user_prompt, the prefix reaches the model.

    ``""`` is not hypothetical -- it is the literal default the WebUI ships in
    its query settings, so treating it as "suppress the prefix" would silently
    disable the operator's policy for every WebUI user.
    """
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model, prefix=PREFIX_A)

    await runner(param(user_prompt=user_prompt), cfg, cache)

    sys_prompt = model.system_prompts[0]
    assert f"{PREFIX_A}{user_prompt or ''}" in sys_prompt
    # The "no instructions" placeholder must be gone once anything is composed.
    assert "n/a" not in sys_prompt


# ---------------------------------------------------------------------------
# Cache partitioning.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param,prompt_a,prompt_b",
    [
        (
            _run_naive,
            _naive_param,
            "Policy A\n{content_data}\n{response_type}\n{user_prompt}",
            "Policy B\n{content_data}\n{response_type}\n{user_prompt}",
        ),
        (
            _run_kg,
            _kg_param,
            "Policy A\n{context_data}\n{response_type}\n{user_prompt}",
            "Policy B\n{context_data}\n{response_type}\n{user_prompt}",
        ),
    ],
)
async def test_system_prompt_partitions_the_cache(
    runner, param, prompt_a, prompt_b, stub_query_context
):
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model)

    # A whitespace-only response_type renders the default in both query paths
    # and shares the default's cache entry on the follow-up call.
    first = await runner(param(response_type="   "), cfg, cache, system_prompt=prompt_a)
    again = await runner(param(), cfg, cache, system_prompt=prompt_a)
    changed = await runner(param(), cfg, cache, system_prompt=prompt_b)

    assert "Multiple Paragraphs" in model.system_prompts[0]
    assert first.content == again.content == "answer-1"
    assert changed.content == "answer-2"
    assert model.calls == 2
    assert len(_answer_cache_keys(cache)) == 2


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_prefix_partitions_the_cache(runner, param, stub_query_context):
    """The prefix must reach the key, and partitioning must not degenerate
    into never caching."""
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg_a = _query_global_config(model, PREFIX_A)

    # None response_type also keys as the default in both naive_query and kg_query.
    first = await runner(
        param(user_prompt=USER_PROMPT, response_type=None), cfg_a, cache
    )
    again = await runner(param(user_prompt=USER_PROMPT), cfg_a, cache)
    changed = await runner(
        param(user_prompt=USER_PROMPT), _query_global_config(model, PREFIX_B), cache
    )

    assert "Multiple Paragraphs" in model.system_prompts[0]
    assert first.content == again.content == "answer-1"
    assert changed.content == "answer-2"
    assert model.calls == 2
    assert len(_answer_cache_keys(cache)) == 2


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_prefix_and_user_prompt_do_not_collide_across_the_boundary(
    runner, param, stub_query_context
):
    """Two splits that compose the same text share one entry.

    ``"ab" + "c"`` and ``"a" + "bc"`` are different configurations, but they
    produce the SAME prompt, so they SHOULD share an entry. This pins that the
    composed text -- not the raw fields -- is what the key reflects.
    """
    cache = _FakeKVStorage()
    model = _RecordingModel()

    first = await runner(
        param(user_prompt="c"), _query_global_config(model, "ab"), cache
    )
    second = await runner(
        param(user_prompt="bc"), _query_global_config(model, "a"), cache
    )

    assert first.content == second.content == "answer-1"
    assert model.calls == 1


# ---------------------------------------------------------------------------
# The opt-out switch is not itself a key component.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_disabled_prefix_is_kept_out_and_shares_the_unprefixed_entry(
    runner, param, stub_query_context
):
    cache = _FakeKVStorage()
    model = _RecordingModel()

    disabled = await runner(
        param(
            user_prompt=USER_PROMPT,
            response_type="  Bullet Points  ",
            disable_user_prompt_prefix=True,
        ),
        _query_global_config(model, PREFIX_A),
        cache,
    )
    sys_prompt = model.system_prompts[0]
    assert PREFIX_A.strip() not in sys_prompt
    assert USER_PROMPT in sys_prompt
    assert "  Bullet Points  " in sys_prompt

    unprefixed = await runner(
        param(user_prompt=USER_PROMPT, response_type="  Bullet Points  "),
        _query_global_config(model),
        cache,
    )
    assert disabled.content == unprefixed.content == "answer-1"
    assert model.calls == 1
    assert len(_answer_cache_keys(cache)) == 1


# ---------------------------------------------------------------------------
# The invariant: an unconfigured prefix invalidates nothing.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param,keywords,stored_threshold,expected_answer,expected_calls",
    [
        (_run_naive, _naive_param, None, False, "answer-1", 1),
        (_run_naive, _naive_param, None, True, "PRE-PREFIX-ANSWER", 0),
        (_run_kg, _kg_param, ("", "Tesla"), False, "answer-1", 1),
        (_run_kg, _kg_param, ("", "Tesla"), True, "PRE-PREFIX-ANSWER", 0),
    ],
    ids=[
        "naive-legacy",
        "naive-matching-threshold",
        "kg-legacy",
        "kg-matching-thresholds",
    ],
)
async def test_unprefixed_answer_cache_compatibility(
    runner,
    param,
    keywords,
    stored_threshold,
    expected_answer,
    expected_calls,
    stub_query_context,
):
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model)
    # Non-blank response_type with outer spaces must stay verbatim so existing
    # warm entries keep hitting.
    p = param(user_prompt=USER_PROMPT, response_type="  Bullet Points  ")

    # Even at the default threshold, a row written before the key carried it
    # could have been generated at a different setting.
    key = _preprefix_answer_cache_key(
        p, cfg, keywords=keywords, cosine_threshold=stored_threshold
    )
    cache._store[key] = {
        "return": "PRE-PREFIX-ANSWER",
        "create_time": 1,
    }

    result = await runner(p, cfg, cache)
    assert result.content == expected_answer
    assert model.calls == expected_calls


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param,keywords,missing",
    [
        (_run_kg, _kg_param, ("", "Tesla"), "kg_total_budget"),
        (_run_kg, _kg_param, ("", "Tesla"), "vector_evidence"),
        (_run_naive, _naive_param, None, "vector_evidence"),
    ],
    ids=["kg-budget", "kg-vector-evidence", "naive-vector-evidence"],
)
async def test_entry_missing_context_component_misses(
    stub_query_context, runner, param, keywords, missing
):
    """Either omission can pair an old answer with different references."""
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model)
    p = param(user_prompt=USER_PROMPT)

    old_key = _preprefix_answer_cache_key(p, cfg, keywords=keywords, **{missing: False})
    cache._store[old_key] = {"return": "STALE-ANSWER", "create_time": 1}

    result = await runner(p, cfg, cache)
    assert result.content == "answer-1"
    assert model.calls == 1


@pytest.mark.offline
@pytest.mark.asyncio
async def test_naive_entry_written_before_the_rendered_budget_check_misses():
    """A naive answer cached before max_total_tokens was checked against the
    rendered prompt was written from every chunk the chunk limit admitted. When
    that check now drops a chunk, the reference list is rebuilt, so the old
    entry's citations no longer match it and it must not be served. Include
    the current threshold and retained evidence in the seeded key to isolate
    the budget check.
    """
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model)
    # Both chunks pass the chunk limit, which ignores their 1000-character
    # paths; rendered with the reference list, only the first one fits.
    param = _naive_param(max_total_tokens=6200)
    chunks_vdb = _FakeChunksVDB()
    chunks_vdb.query = AsyncMock(
        return_value=[
            {"id": name, "content": name * 1000, "file_path": name * 1000}
            for name in ("a", "b")
        ]
    )
    key = _preprefix_answer_cache_key(param, cfg, naive_chunk=("a" * 1000, "a" * 1000))
    cache._store[key] = {
        "return": "PRE-BUDGET-ANSWER",
        "create_time": 1,
    }

    result = await naive_query(QUERY, chunks_vdb, param, cfg, hashing_kv=cache)

    assert result.content == "answer-1"
    assert len(result.raw_data["data"]["chunks"]) == 1


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_configured_prefix_does_not_serve_a_pre_prefix_entry(
    runner, param, stub_query_context
):
    """The other side of the invariant: once a prefix exists, old entries miss."""
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model, prefix=PREFIX_A)
    p = param(user_prompt=USER_PROMPT)

    keywords = ("", "Tesla") if p.mode == "local" else None
    cache._store[_preprefix_answer_cache_key(p, cfg, keywords=keywords)] = {
        "return": "PRE-PREFIX-ANSWER",
        "create_time": 1,
    }

    # Without a prefix, an empty response_type still hits the historical default
    # entry (pins both warm default-key survival and "" -> default resolution).
    hit = await runner(
        param(user_prompt=USER_PROMPT, response_type=""),
        _query_global_config(model),
        cache,
    )
    assert hit.content == "PRE-PREFIX-ANSWER"
    assert model.calls == 0

    result = await runner(p, cfg, cache)
    assert result.content == "answer-1"
    assert model.calls == 1


# ---------------------------------------------------------------------------
# Transparency: the prefix must not leak into cache metadata.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_cache_metadata_records_the_raw_request_user_prompt(
    runner, param, stub_query_context
):
    """``queryparam`` mirrors the REQUEST; the operator prefix is not part of it."""
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model, prefix=PREFIX_A)

    await runner(param(user_prompt=USER_PROMPT, response_type="   "), cfg, cache)

    entry = cache._store[_answer_cache_keys(cache)[0]]
    queryparam = entry["queryparam"]
    assert queryparam["user_prompt"] == USER_PROMPT
    assert queryparam["response_type"] == "   "
    assert PREFIX_A not in str(queryparam)


# ---------------------------------------------------------------------------
# The prefix is counted against the context token budget.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
async def test_chunk_budget_charges_exactly_the_prefix_the_template_renders(
    monkeypatch,
):
    """``_build_context_str`` sizes ``available_chunk_tokens`` against the
    template that will be sent, with the composed user prompt.

    - A configured prefix moves the budget by exactly its length, and not at
      all when the request opts out.
    - A custom template without ``{user_prompt}`` renders no prefix, so it is
      charged nothing, and it is budgeted at its own size, not the default's.
    - ``only_need_context`` budgets exactly like a real query: the debug
      switches PREVIEW the real request, so skipping the charge would report
      more chunks than the live path delivers.
    """
    import lightrag.operate as operate

    limits = []
    original = operate.process_chunks_unified

    async def _spy(**kwargs):
        limits.append(kwargs["chunk_token_limit"])
        return await original(**kwargs)

    monkeypatch.setattr(operate, "process_chunks_unified", _spy)

    entities = [{"entity": "Scrooge", "description": "A miser."}]
    relations = [{"src": "Scrooge", "tgt": "Marley", "description": "Partners."}]
    chunks = [
        {"chunk_id": f"c{i}", "content": f"Chunk {i}.", "file_path": "a.md"}
        for i in range(5)
    ]
    template_without_slot = (
        "Custom template. Context: {context_data} Type: {response_type}"
    )
    prefix = "P" * 3000  # the fake tokenizer is 1 char == 1 token

    async def _budget(
        prefix_value,
        *,
        disable=False,
        template=None,
        preview=False,
        response_type="Multiple Paragraphs",
    ):
        cfg = {
            "tokenizer": _FakeTokenizer(),
            "max_total_tokens": 30000,
            "user_prompt_prefix": prefix_value,
        }
        param = QueryParam(
            mode="hybrid",
            enable_rerank=False,
            user_prompt=USER_PROMPT,
            response_type=response_type,
            disable_user_prompt_prefix=disable,
            only_need_context=preview,
        )
        await operate._build_context_str(
            entities, relations, chunks, QUERY, param, cfg, system_prompt=template
        )
        return limits.pop()

    baseline = await _budget("")
    assert await _budget("", response_type="   ") == baseline
    assert await _budget(prefix) == baseline - len(prefix)
    assert await _budget(prefix, disable=True) == baseline
    assert await _budget(prefix, preview=True) == baseline - len(prefix)

    custom_baseline = await _budget("", template=template_without_slot)
    assert await _budget(prefix, template=template_without_slot) == custom_baseline
    assert custom_baseline != baseline


# ---------------------------------------------------------------------------
# Debug switches preview the REAL request.
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
@pytest.mark.parametrize("user_prompt", ["Reply in one sentence.", ""])
async def test_only_need_prompt_returns_the_composed_prefix(
    runner, param, user_prompt, stub_query_context
):
    """The debug prompt must show what the model would actually receive.

    Covers the empty-``user_prompt`` case on this exit too: the prefix alone
    becomes the instructions, exactly as it does on the path that reaches the
    model. Previously only the LLM-bound ``system_prompt`` was asserted, not
    what this switch hands back to the caller.
    """
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model, prefix=PREFIX_A)

    result = await runner(
        param(
            user_prompt=user_prompt,
            response_type="   ",
            only_need_prompt=True,
        ),
        cfg,
        cache,
    )

    assert PREFIX_A.strip() in result.content
    assert "Multiple Paragraphs" in result.content
    assert "n/a" not in result.content
    if user_prompt:
        assert user_prompt in result.content
    # A debug preview must not have consulted the model.
    assert model.calls == 0


# ---------------------------------------------------------------------------
# The workspace's corpus version partitions the answer cache.
# ---------------------------------------------------------------------------


class _CorpusVersionConfig:
    """Configuration storage double holding one workspace's corpus version."""

    supports_strict_point_reads = True

    def __init__(self, token, *, read_error=None):
        self.token = token
        self.read_error = read_error
        self.reads = []

    async def get_by_id_strict(self, key):
        self.reads.append(key)
        if self.read_error is not None:
            raise self.read_error
        return {
            "schema_version": 1,
            "workspace": "ws",
            "updated_at": "2026-12-03T00:00:00+00:00",
            "updated_by": "test",
            "value": {"token": self.token},
        }


def _versioned_config(model, corpus) -> dict:
    cfg = _query_global_config(model)
    cfg["workspace"] = "ws"
    cfg["configuration_storage"] = corpus
    return cfg


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_corpus_version_partitions_the_answer_cache(
    runner, param, stub_query_context
):
    """An answer cached before the corpus changed is never served after it
    (#4082): the workspace's corpus version is part of the answer key."""
    cache = _FakeKVStorage()
    model = _RecordingModel()
    corpus = _CorpusVersionConfig("version-1")
    cfg = _versioned_config(model, corpus)

    first = await runner(param(), cfg, cache)
    again = await runner(param(), cfg, cache)
    corpus.token = "version-2"  # an insert run or a deletion finished
    changed = await runner(param(), cfg, cache)

    assert first.content == again.content == "answer-1"
    assert changed.content == "answer-2"
    # Each row records the version it was computed against, and each request
    # read the version exactly once, by the workspace's own key.
    assert sorted(
        cache._store[key]["queryparam"]["corpus_version"]
        for key in _answer_cache_keys(cache)
    ) == ["version-1", "version-2"]
    assert corpus.reads == ["ws/corpus_version"] * 3


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner,param", [(_run_naive, _naive_param), (_run_kg, _kg_param)]
)
async def test_an_unreadable_corpus_version_bypasses_the_answer_cache(
    runner, param, stub_query_context, lightrag_log_records
):
    """A read that fails is not the empty token of a workspace with no record:
    taking it for one would serve answers cached before the first write. The
    query still answers; it just neither reads nor writes the answer cache."""
    cache = _FakeKVStorage()
    model = _RecordingModel()
    corpus = _CorpusVersionConfig("version-1")
    cfg = _versioned_config(model, corpus)
    await runner(param(), cfg, cache)  # an answer cached while readable
    cached_keys = _answer_cache_keys(cache)

    corpus.read_error = ConnectionError("configuration storage is down")
    during_outage = await runner(param(), cfg, cache)

    assert during_outage.content == "answer-2"  # no lookup
    assert _answer_cache_keys(cache) == cached_keys  # no write
    warnings = [
        r.getMessage() for r in lightrag_log_records if r.levelname == "WARNING"
    ]
    assert len(warnings) == 1 and "corpus version" in warnings[0]


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "param_overrides, llm_cache_enabled",
    [
        pytest.param(
            {"conversation_history": [{"role": "user", "content": "hi"}]},
            True,
            id="conversation-history",
        ),
        pytest.param({"only_need_context": True}, True, id="context-preview"),
        pytest.param({"only_need_prompt": True}, True, id="prompt-preview"),
        pytest.param({}, False, id="llm-cache-disabled"),
    ],
)
async def test_a_request_outside_the_answer_cache_does_not_read_the_corpus_version(
    param_overrides, llm_cache_enabled
):
    cache = _FakeKVStorage()
    cache.global_config["enable_llm_cache"] = llm_cache_enabled
    corpus = _CorpusVersionConfig("version-1")
    cfg = _versioned_config(_RecordingModel(), corpus)

    await _run_naive(_naive_param(**param_overrides), cfg, cache)

    assert corpus.reads == []
    assert _answer_cache_keys(cache) == []


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("placeholder", ["context_data", "content_data"])
async def test_kg_custom_template_renders_context_under_either_placeholder(
    placeholder, stub_query_context
):
    """A template copied from the naive default renders in graph modes too.

    The naive side of the same rule is pinned by the ``graph-mode-placeholder``
    case of ``test_naive_prompt_stays_within_max_total_tokens``.
    """
    template = "Ctx[{" + placeholder + "}] Type[{response_type}] Ask[{user_prompt}]"
    cfg = _query_global_config(_RecordingModel())

    context = (
        await _run_kg(
            _kg_param(only_need_context=True),
            cfg,
            _FakeKVStorage(),
            system_prompt=template,
        )
    ).content
    result = await _run_kg(
        _kg_param(user_prompt=USER_PROMPT, only_need_prompt=True),
        cfg,
        _FakeKVStorage(),
        system_prompt=template,
    )

    assert context
    assert result.content == (
        f"Ctx[{context}] Type[Multiple Paragraphs] Ask[\n\n{USER_PROMPT}]"
        f"\n\n---User Query---\n\n{QUERY}"
    )
