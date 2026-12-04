"""``process_chunks_unified``'s two-stage token truncation.

Counting a chunk list's tokens against the stored chunk dicts (the old,
single-stage approach) undercounts: what actually reaches the LLM is the
``{reference_id, content, content_headings?}`` projection built by
``generate_reference_list_from_chunks`` / ``render_chunks_context_text`` --
and ``reference_id`` itself is recomputed from each survivor's ``file_path``
frequency, which changes with the exact set of chunks kept. These tests
construct a case where truncation changes which ``file_path`` is most
frequent (and therefore its ``reference_id``), and pin that the truncation
returned by ``process_chunks_unified`` is verified against the REAL rendered
text, not an approximation -- plus that the whole two-stage flow is still one
executor submission.
"""

from __future__ import annotations

import json
import logging

import pytest

from lightrag.base import QueryParam
from lightrag.utils import (
    Tokenizer,
    TokenizerInterface,
    generate_reference_list_from_chunks,
    render_chunks_context_text,
    process_chunks_unified,
)

pytestmark = pytest.mark.offline


class _CharTokenizer(TokenizerInterface):
    """One token per character -- makes the exact truncation boundary
    predictable so the test can construct a precise frequency-shift case."""

    def encode(self, content: str) -> list[int]:
        return [0] * len(content)

    def decode(self, tokens: list[int]) -> str:
        return "x" * len(tokens)


def _tok() -> Tokenizer:
    return Tokenizer("char", _CharTokenizer())


async def _run(
    chunks,
    chunk_token_limit,
    tokenizer,
    *,
    text_chunks_db=None,
    config_extra=None,
    **param_fields,
):
    global_config = {"tokenizer": tokenizer, **(config_extra or {})}
    query_param = QueryParam(enable_rerank=False, chunk_top_k=None, **param_fields)
    # Forward the storage handle only when given, so callers that predate the
    # expansion parameter keep exercising the original signature.
    storage_kwarg = {} if text_chunks_db is None else {"text_chunks_db": text_chunks_db}
    return await process_chunks_unified(
        query="",
        unique_chunks=chunks,
        query_param=query_param,
        global_config=global_config,
        chunk_token_limit=chunk_token_limit,
        **storage_kwarg,
    )


@pytest.mark.asyncio
async def test_truncation_result_matches_the_real_renderer_exactly():
    """The frequency-shift case: file_path "rare.txt" appears once, early;
    "common.txt" appears twice, but its second occurrence is the very last
    (largest) chunk -- the one truncation is likely to cut. If truncation is
    verified only against an approximation (not the real renderer with
    reference_id recomputed on the SURVIVING set), the returned text can
    silently drift from what really gets sent downstream.
    """
    chunks = [
        {"content": "A" * 10, "file_path": "common.txt", "chunk_id": "c1"},
        {"content": "B" * 10, "file_path": "rare.txt", "chunk_id": "c2"},
        # Large trailing chunk from common.txt again -- truncation should cut
        # this one under a tight budget, changing common.txt's frequency
        # count (2 -> 1) and therefore the reference_id assignment.
        {"content": "C" * 200, "file_path": "common.txt", "chunk_id": "c3"},
    ]
    tokenizer = _tok()

    # Budget fits chunk 1 + 2 comfortably but not chunk 3 as well.
    result = await _run(chunks, chunk_token_limit=150, tokenizer=tokenizer)

    kept_ids = {c["chunk_id"] for c in result}
    assert "c3" not in kept_ids  # the oversized trailing chunk was dropped
    assert {"c1", "c2"} <= kept_ids

    # The REAL renderer, run independently on the exact same survivor list,
    # must fit the budget -- this is what process_chunks_unified promised.
    _, rendered = generate_reference_list_from_chunks(
        [{k: v for k, v in c.items() if k != "id"} for c in result]
    )
    text = render_chunks_context_text(rendered)
    assert len(tokenizer.encode(text)) <= 150


@pytest.mark.asyncio
async def test_all_chunks_kept_when_they_fit():
    chunks = [
        {"content": "hello", "file_path": "a.txt", "chunk_id": "c1"},
        {"content": "world", "file_path": "b.txt", "chunk_id": "c2"},
    ]
    result = await _run(chunks, chunk_token_limit=1000, tokenizer=_tok())
    assert len(result) == 2


@pytest.mark.asyncio
async def test_empty_input_returns_empty():
    result = await _run([], chunk_token_limit=100, tokenizer=_tok())
    assert result == []


@pytest.mark.asyncio
async def test_the_two_stage_flow_is_a_single_executor_submission(monkeypatch):
    """Both truncation stages (approximate K, then real-renderer re-verify +
    K-decrement) must run inside ONE synchronous call submitted ONCE --
    otherwise the K-decrement loop's re-encodes would run back on the event
    loop, one of the exact failure modes this refactor exists to avoid."""
    import lightrag.utils as lr_utils

    submissions = 0
    real_executor = lr_utils.get_tokenizer_executor()

    class _CountingProxy:
        def submit(self, fn, /, *args, **kwargs):
            nonlocal submissions
            submissions += 1
            return real_executor.submit(fn, *args, **kwargs)

    monkeypatch.setattr(lr_utils, "get_tokenizer_executor", lambda: _CountingProxy())

    chunks = [
        {"content": "X" * 20, "file_path": f"f{i}.txt", "chunk_id": f"c{i}"}
        for i in range(30)
    ]
    await _run(chunks, chunk_token_limit=100, tokenizer=_tok())

    assert submissions == 1


@pytest.mark.asyncio
async def test_content_headings_are_preserved_in_the_final_render():
    chunks = [
        {
            "content": "hello",
            "content_headings": "Intro > Section 1",
            "file_path": "a.txt",
            "chunk_id": "c1",
        },
    ]
    result = await _run(chunks, chunk_token_limit=1000, tokenizer=_tok())
    _, rendered = generate_reference_list_from_chunks(result)
    text = render_chunks_context_text(rendered)
    parsed = [json.loads(line) for line in text.splitlines()]
    assert parsed[0]["content_headings"] == "Intro > Section 1"


def _budget_warnings(records):
    return [
        record.getMessage()
        for record in records
        if record.levelno == logging.WARNING
        and "Token budget left no room" in record.getMessage()
    ]


@pytest.mark.parametrize("source_type", ["vector", "mix"])
async def test_budget_that_drops_every_chunk_is_logged(
    lightrag_log_records, source_type
):
    chunks = [{"content": "x" * 200, "file_path": "a.md"}]
    result = await process_chunks_unified(
        query="",
        unique_chunks=chunks,
        query_param=QueryParam(enable_rerank=False, chunk_top_k=None),
        global_config={"tokenizer": _tok()},
        source_type=source_type,
        chunk_token_limit=50,
    )
    assert result == []
    warnings = _budget_warnings(lightrag_log_records)
    assert len(warnings) == 1
    assert "any of 1 retrieved chunks" in warnings[0]
    assert ("max_entity_tokens" in warnings[0]) == (source_type != "vector")


@pytest.mark.parametrize("limit", [-5, 0])
async def test_non_positive_budget_is_logged(lightrag_log_records, limit):
    assert await _run([{"content": "x", "file_path": "a.md"}], limit, _tok()) == []
    assert len(_budget_warnings(lightrag_log_records)) == 1


async def test_partial_truncation_logs_no_budget_warning(lightrag_log_records):
    chunks = [
        {"content": "a" * 20, "file_path": "a.md"},
        {"content": "b" * 400, "file_path": "b.md"},
    ]
    result = await _run(chunks, 120, _tok())
    assert len(result) == 1
    assert _budget_warnings(lightrag_log_records) == []


async def test_rerank_filter_emptying_the_list_is_not_a_budget_warning(
    lightrag_log_records,
):
    chunks = [{"content": "x", "file_path": "a.md", "rerank_score": 0.1}]

    async def _rerank(**kwargs):
        return [{"index": 0, "relevance_score": 0.1}]

    result = await process_chunks_unified(
        query="q",
        unique_chunks=chunks,
        query_param=QueryParam(enable_rerank=True, chunk_top_k=None),
        global_config={
            "tokenizer": _tok(),
            "rerank_model_func": _rerank,
            "min_rerank_score": 0.5,
        },
        chunk_token_limit=1000,
    )
    assert result == []
    assert _budget_warnings(lightrag_log_records) == []


class _RecordingChunksDB:
    """text_chunks KV stand-in: stored rows plus recorded get_by_ids batches.

    get_by_ids is positionally aligned with None on miss, like the real
    backends; the recorded batches prove which lookups actually ran.
    """

    def __init__(self, rows, global_config=None):
        self.rows = rows
        self.global_config = {} if global_config is None else global_config
        self.batches = []

    async def get_by_ids(self, ids):
        self.batches.append(list(ids))
        return [self.rows.get(key) for key in ids]


def _doc_rows(doc_id, count, *, file_path="reports/alpha.md", content=None):
    """Positional rows exactly as ingestion writes them (full_doc_id + order)."""
    return {
        f"{doc_id}-chunk-{order:03d}": {
            "content": content(order) if content else f"{doc_id} segment {order}",
            "file_path": file_path,
            "full_doc_id": doc_id,
            "chunk_order_index": order,
        }
        for order in range(count)
    }


def _seed_of(rows, key):
    row = rows[key]
    return {"content": row["content"], "file_path": row["file_path"], "chunk_id": key}


@pytest.mark.parametrize(
    "seed_order,expand_n,expected_orders,doc_size",
    [
        pytest.param(2, 1, [1, 3], 5, id="plus-minus-one"),
        pytest.param(2, 2, [0, 1, 3, 4], 5, id="offsets-ascending"),
        pytest.param(0, 2, [1, 2], 5, id="negative-order-guard"),
        pytest.param(1, 2, [0, 2, 3], 5, id="partial-negative-guard"),
        pytest.param(3, 2, [1, 2, 4], 5, id="document-end-miss"),
        pytest.param(999, 2, [997, 998, 1000, 1001], 1002, id="order-beyond-999"),
    ],
)
async def test_expansion_fetches_positional_neighbors_in_derivation_order(
    seed_order, expand_n, expected_orders, doc_size
):
    rows = _doc_rows("docA", doc_size)
    # Same orders in another document: derivation must never cross documents.
    rows.update(_doc_rows("docB", doc_size))
    db = _RecordingChunksDB(rows)
    seed_key = f"docA-chunk-{seed_order:03d}"

    result = await _run(
        [_seed_of(rows, seed_key)],
        100000,
        _tok(),
        text_chunks_db=db,
        chunk_expand_neighbors=expand_n,
    )

    expected_keys = [seed_key] + [f"docA-chunk-{o:03d}" for o in expected_orders]
    assert [c["chunk_id"] for c in result] == expected_keys
    assert [c["id"] for c in result] == [
        f"DC{i + 1}" for i in range(len(expected_keys))
    ]
    # One recovery batch (the seeds), then ONE neighbor batch in derivation
    # order -- including keys that miss (document end), proving the miss was
    # fetched and skipped rather than never attempted.
    derived_keys = [
        f"docA-chunk-{seed_order + offset:03d}"
        for offset in range(-expand_n, expand_n + 1)
        if offset != 0 and seed_order + offset >= 0
    ]
    assert db.batches == [[seed_key], derived_keys]
    for chunk in result[1:]:
        assert set(chunk) == {"content", "file_path", "chunk_id", "id"}
        assert chunk["content"] == rows[chunk["chunk_id"]]["content"]
        assert chunk["file_path"] == "reports/alpha.md"


async def test_expansion_dedups_by_chunk_id_first_wins():
    rows = _doc_rows("docA", 6)
    db = _RecordingChunksDB(rows)
    seeds = [_seed_of(rows, "docA-chunk-001"), _seed_of(rows, "docA-chunk-003")]

    result = await _run(
        seeds, 100000, _tok(), text_chunks_db=db, chunk_expand_neighbors=2
    )

    # Seeds keep their rank order; 003 is a seed so never re-added as 001's
    # neighbor; 002 is derived from 001 (+1) before 003 (-1) and appears once.
    assert [c["chunk_id"] for c in result] == [
        "docA-chunk-001",
        "docA-chunk-003",
        "docA-chunk-000",
        "docA-chunk-002",
        "docA-chunk-004",
        "docA-chunk-005",
    ]
    assert db.batches[1] == [
        "docA-chunk-000",
        "docA-chunk-002",
        "docA-chunk-004",
        "docA-chunk-005",
    ]


@pytest.mark.parametrize(
    "chunk_id,order",
    [
        pytest.param("docA-custom-section", 0, id="explicit-id"),
        pytest.param(
            "chunk-0123456789abcdef0123456789abcdef", None, id="mdhash-fallback"
        ),
        pytest.param(
            "chunk-fedcba9876543210fedcba9876543210", 1, id="collision-downgrade"
        ),
    ],
)
async def test_non_derivable_seeds_render_without_neighbors(chunk_id, order):
    rows = _doc_rows("docA", 3)
    content = f"non-derivable {chunk_id}"
    rows[chunk_id] = {
        "content": content,
        "file_path": "custom.md",
        "full_doc_id": "docA",
        "chunk_order_index": order,
    }
    if isinstance(order, int):
        # The positional key a pseudo-derivation would hit exists, with
        # DIFFERENT content: fetching it would inject an unrelated chunk.
        assert rows[f"docA-chunk-{order:03d}"]["content"] != content
    db = _RecordingChunksDB(rows)
    seed = {"content": content, "file_path": "custom.md", "chunk_id": chunk_id}

    result = await _run(
        [seed], 100000, _tok(), text_chunks_db=db, chunk_expand_neighbors=2
    )

    assert [c["chunk_id"] for c in result] == [chunk_id]
    assert result[0]["content"] == content
    # Recovery ran (the seed was looked up) and derived NOTHING: no second
    # batch, so no positional key was ever pseudo-derived for these classes.
    assert db.batches == [[chunk_id]]


@pytest.mark.parametrize("guard", ["missing-row", "falsy-id"])
async def test_unrecoverable_seeds_render_without_neighbors(guard):
    rows = _doc_rows("docA", 3)
    db = _RecordingChunksDB(rows)
    if guard == "missing-row":
        # Positional id whose row vanished between retrieval and expansion.
        seed = {
            "content": "docA segment 7",
            "file_path": "reports/alpha.md",
            "chunk_id": "docA-chunk-007",
        }
    else:
        seed = {"content": "no id", "file_path": "x.md"}

    result = await _run(
        [seed], 100000, _tok(), text_chunks_db=db, chunk_expand_neighbors=2
    )

    assert len(result) == 1
    assert result[0]["content"] == seed["content"]
    if guard == "missing-row":
        assert db.batches == [["docA-chunk-007"]]


@pytest.mark.parametrize(
    "param_fields,config_extra,with_db",
    [
        pytest.param({}, {}, True, id="default-off"),
        pytest.param(
            {"chunk_expand_neighbors": 0},
            {"chunk_expand_neighbors": 0},
            True,
            id="explicit-zero",
        ),
        pytest.param({"chunk_expand_neighbors": 2}, {}, False, id="no-storage-handle"),
    ],
)
async def test_expansion_inert_when_off_or_storage_missing(
    param_fields, config_extra, with_db
):
    rows = _doc_rows("docA", 5)
    db = _RecordingChunksDB(rows)

    result = await _run(
        [_seed_of(rows, "docA-chunk-002")],
        100000,
        _tok(),
        text_chunks_db=db if with_db else None,
        config_extra=config_extra,
        **param_fields,
    )

    assert [c["chunk_id"] for c in result] == ["docA-chunk-002"]
    # Default-off pays nothing: not even the recovery lookup runs.
    assert db.batches == []


async def test_config_knob_expands_when_request_is_zero():
    rows = _doc_rows("docA", 5)
    db = _RecordingChunksDB(rows)

    result = await _run(
        [_seed_of(rows, "docA-chunk-002")],
        100000,
        _tok(),
        text_chunks_db=db,
        config_extra={"chunk_expand_neighbors": 1},
    )

    assert [c["chunk_id"] for c in result] == [
        "docA-chunk-002",
        "docA-chunk-001",
        "docA-chunk-003",
    ]


@pytest.mark.parametrize(
    "keep,headings_on",
    [
        pytest.param(1, False, id="seed-only"),
        pytest.param(2, False, id="first-neighbor-fits"),
        pytest.param(2, True, id="headings-counted"),
    ],
)
async def test_neighbors_count_against_chunk_budget_and_drop_first(keep, headings_on):
    rows = _doc_rows("docA", 5, content=lambda order: ("S" if order == 2 else "N") * 40)
    if headings_on:
        for key, row in rows.items():
            row["heading"] = {
                "level": 1,
                "heading": f"H{key}",
                "parent_headings": [f"Parent {key}"],
            }
    db = _RecordingChunksDB(rows)
    seed = _seed_of(rows, "docA-chunk-002")
    config_extra = {"enable_content_headings": True} if headings_on else {}

    full = await _run(
        [seed],
        100000,
        _tok(),
        text_chunks_db=db,
        config_extra=config_extra,
        chunk_expand_neighbors=2,
    )
    assert len(full) == 5
    if headings_on:
        assert full[1]["content_headings"] == "Parent docA-chunk-000"

    # Independent oracle: the REAL renderer on the exact kept prefix gives the
    # budget at which exactly that prefix fits -- neighbors included.
    full_keys = [{k: v for k, v in c.items() if k != "id"} for c in full]
    _, rendered = generate_reference_list_from_chunks(full_keys[:keep])
    budget = len(_tok().encode(render_chunks_context_text(rendered)))

    tight = await _run(
        [seed],
        budget,
        _tok(),
        text_chunks_db=db,
        config_extra=config_extra,
        chunk_expand_neighbors=2,
    )
    assert [c["chunk_id"] for c in tight] == [c["chunk_id"] for c in full[:keep]]


@pytest.mark.parametrize("headings_on", [True, False], ids=["on", "off"])
async def test_neighbor_headings_match_seed_treatment(headings_on):
    rows = _doc_rows("docA", 5)
    rows["docA-chunk-001"]["heading"] = {
        "level": 2,
        "heading": "Leaf",
        "parent_headings": ["Top", "Mid"],
    }
    # 40 levels x 8 chars + separators > the 256-token section budget: the
    # breadcrumb must collapse to first -> ... -> last, exactly as seeds do.
    deep = [f"Level {i:02d}" for i in range(40)]
    rows["docA-chunk-003"]["heading"] = {
        "level": 40,
        "heading": "Deep leaf",
        "parent_headings": deep,
    }
    db = _RecordingChunksDB(rows)
    config_extra = {"enable_content_headings": True} if headings_on else {}

    result = await _run(
        [_seed_of(rows, "docA-chunk-002")],
        100000,
        _tok(),
        text_chunks_db=db,
        config_extra=config_extra,
        chunk_expand_neighbors=2,
    )

    by_id = {c["chunk_id"]: c for c in result}
    if headings_on:
        assert by_id["docA-chunk-001"]["content_headings"] == "Top → Mid"
        assert by_id["docA-chunk-003"]["content_headings"] == "Level 00 → … → Level 39"
    else:
        assert all("content_headings" not in c for c in result)
    # Rows without headings get no field; the helper never touches seeds.
    assert "content_headings" not in by_id["docA-chunk-000"]
    assert "content_headings" not in by_id["docA-chunk-002"]


async def test_expansion_logs_one_debug_summary(lightrag_caplog):
    rows = _doc_rows("docA", 4)
    del rows["docA-chunk-002"]  # a derived key that will miss
    rows["docA-custom"] = {
        "content": "explicit",
        "file_path": "c.md",
        "full_doc_id": "docA",
        "chunk_order_index": 0,
    }
    db = _RecordingChunksDB(rows)
    seeds = [
        _seed_of(rows, "docA-chunk-001"),
        {"content": "explicit", "file_path": "c.md", "chunk_id": "docA-custom"},
    ]

    with lightrag_caplog.at_level(logging.DEBUG, logger="lightrag"):
        result = await _run(
            seeds, 100000, _tok(), text_chunks_db=db, chunk_expand_neighbors=1
        )

    assert [c["chunk_id"] for c in result] == [
        "docA-chunk-001",
        "docA-custom",
        "docA-chunk-000",
    ]
    summaries = [
        record.getMessage()
        for record in lightrag_caplog.records
        if "Adjacent-chunk expansion" in record.getMessage()
    ]
    assert len(summaries) == 1
    assert "1 seeds expanded" in summaries[0]
    assert "1 seeds skipped" in summaries[0]
    assert "1 neighbors fetched" in summaries[0]
    assert "1 neighbor keys missing" in summaries[0]
