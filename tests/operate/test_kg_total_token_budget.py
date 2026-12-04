"""The total KG budget constrains graph records and the rendered references."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import operate
from lightrag.base import QueryParam
from lightrag.prompt import PROMPTS
from lightrag.utils import Tokenizer, TiktokenTokenizer, resolve_user_prompt
from tests.llm.test_process_chunks_unified_two_stage_truncation import (
    _RecordingChunksDB,
    _doc_rows,
    _seed_of,
)

pytestmark = pytest.mark.offline

QUERY = "Who knows Alice?"
TEMPLATE = "Evidence:\n{context_data}\nInstructions:{user_prompt}"


class _Characters:
    def encode(self, content):
        return list(map(ord, content))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


def _config(tokenizer=None):
    return {"tokenizer": tokenizer or Tokenizer("characters", _Characters())}


def _entity(name, description="short evidence"):
    return {
        "entity_name": name,
        "entity_type": "person",
        "description": description,
        "source_id": f"chunk-{name}",
    }


def _relation(source, target, description="short relationship"):
    return {
        "src_id": source,
        "tgt_id": target,
        "description": description,
        "source_id": f"chunk-{source}-{target}",
    }


def _search(entities, relations, chunks=None):
    return {
        "final_entities": entities,
        "final_relations": relations,
        "vector_chunks": chunks or [],
        "chunk_tracking": {chunk["chunk_id"]: {} for chunk in chunks or []},
        "query_embedding": None,
    }


def _prompt_tokens(context, param, config, template=TEMPLATE, response_type=None):
    prompt = template.format(
        context_data=context,
        response_type=param.response_type if response_type is None else response_type,
        user_prompt=resolve_user_prompt(
            param.user_prompt,
            config.get("user_prompt_prefix", ""),
            param.disable_user_prompt_prefix,
        ).slot,
    )
    tokenizer = config["tokenizer"]
    return len(tokenizer.encode(prompt)) + len(tokenizer.encode(QUERY))


async def _build(
    monkeypatch, search, param, config, template=TEMPLATE, text_chunks_db=None
):
    monkeypatch.setattr(operate, "_perform_kg_search", AsyncMock(return_value=search))
    merge = AsyncMock(return_value=search["vector_chunks"])
    monkeypatch.setattr(operate, "_merge_all_chunks", merge)
    result = await operate._build_query_context(
        QUERY,
        "Alice",
        "knows",
        None,
        None,
        None,
        SimpleNamespace(global_config=config)
        if text_chunks_db is None
        else text_chunks_db,
        param,
        system_prompt=template,
    )
    return result, merge


@pytest.mark.parametrize("mode", ["local", "global", "hybrid", "mix"])
@pytest.mark.parametrize("kind", ["entity", "relation", "both"])
async def test_total_budget_filters_graph_before_chunk_selection(
    monkeypatch, mode, kind
):
    entities = [_entity("Alice"), _entity("Bob", "e" * 3000)]
    relations = [_relation("Alice", "Carol"), _relation("Bob", "Carol", "r" * 3000)]
    if kind == "entity":
        relations = []
    if kind == "relation":
        entities = []
    config = _config()
    param = QueryParam(
        mode=mode,
        max_total_tokens=1000,
        max_entity_tokens=6000,
        max_relation_tokens=8000,
        enable_rerank=False,
    )
    result, merge = await _build(
        monkeypatch, _search(entities, relations), param, config
    )
    assert result is not None
    assert _prompt_tokens(result.context, param, config) <= param.max_total_tokens
    selected = merge.call_args.kwargs
    assert selected["filtered_entities"] == entities[:1]
    assert selected["filtered_relations"] == relations[:1]
    data = result.raw_data["data"]
    assert [row["entity_name"] for row in data["entities"]] == [
        row["entity_name"] for row in selected["filtered_entities"]
    ]
    assert [(row["src_id"], row["tgt_id"]) for row in data["relationships"]] == [
        (row["src_id"], row["tgt_id"]) for row in selected["filtered_relations"]
    ]
    assert all(row["source_id"] for row in data["entities"] + data["relationships"])


async def test_oversized_entity_does_not_starve_fitting_relationship(monkeypatch):
    config = _config()
    param = QueryParam(max_total_tokens=1000, enable_rerank=False)
    relationship = _relation("Alice", "Bob")
    result, merge = await _build(
        monkeypatch,
        _search([_entity("Alice", "e" * 3000)], [relationship]),
        param,
        config,
    )
    assert result is not None
    assert merge.call_args.kwargs["filtered_entities"] == []
    assert merge.call_args.kwargs["filtered_relations"] == [relationship]
    assert _prompt_tokens(result.context, param, config) <= 1000


async def _rerank_reverse(query, documents, top_n=None):
    return [
        {"index": i, "relevance_score": 0.5 + i / 10} for i in range(len(documents))
    ]


async def _rerank_raises(query, documents, top_n=None):
    raise RuntimeError("reranker unavailable")


async def _rerank_empty(query, documents, top_n=None):
    return []


async def _rerank_unusable(query, documents, top_n=None):
    return [{"index": len(documents), "relevance_score": 0.9}]


async def _rerank_no_format(query, documents, top_n=None):
    return [{"relevance_score": 0.9}]


@pytest.mark.parametrize(
    "reranker,applied,order",
    [
        pytest.param(_rerank_reverse, True, ["c2", "c1"], id="reranked"),
        pytest.param(_rerank_raises, False, ["c1", "c2"], id="raises"),
        pytest.param(_rerank_empty, False, ["c1", "c2"], id="empty"),
        pytest.param(_rerank_unusable, False, ["c1", "c2"], id="unusable"),
        pytest.param(_rerank_no_format, False, ["c1", "c2"], id="no-format"),
    ],
)
async def test_processing_info_reports_whether_chunks_were_reranked(
    monkeypatch, reranker, applied, order
):
    """kg_query keys the answer cache on processing_info["rerank_applied"]."""
    config = {**_config(), "rerank_model_func": reranker, "min_rerank_score": 0.0}
    chunks = [
        {"chunk_id": cid, "content": f"Evidence {cid}.", "file_path": f"{cid}.md"}
        for cid in ("c1", "c2")
    ]
    search = {**_search([_entity("Alice")], [], chunks), "chunk_tracking": {}}
    result, _ = await _build(
        monkeypatch,
        search,
        QueryParam(mode="mix", max_total_tokens=4000, enable_rerank=True),
        config,
    )
    assert [c["chunk_id"] for c in result.raw_data["data"]["chunks"]] == order
    info = result.raw_data["metadata"]["processing_info"]
    assert info["rerank_applied"] is applied
    assert info["final_chunks_count"] == 2


async def test_only_retained_graph_records_supply_chunks(monkeypatch):
    config = _config()
    param = QueryParam(mode="hybrid", max_total_tokens=1000, enable_rerank=False)
    entities = [_entity("Alice"), _entity("Bob", "e" * 3000)]
    monkeypatch.setattr(
        operate, "_perform_kg_search", AsyncMock(return_value=_search(entities, []))
    )

    async def related_chunks(records, *args, **kwargs):
        return [
            {
                "chunk_id": record["source_id"],
                "content": f"Evidence for {record['entity_name']}",
                "file_path": f"{record['entity_name']}.txt",
            }
            for record in records
        ]

    source_selection = AsyncMock(side_effect=related_chunks)
    monkeypatch.setattr(
        operate, "_find_related_text_unit_from_entities", source_selection
    )
    result = await operate._build_query_context(
        QUERY,
        "Alice",
        "knows",
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        param,
        system_prompt=TEMPLATE,
    )
    assert result is not None
    assert source_selection.call_args.args[0] == entities[:1]
    assert [chunk["chunk_id"] for chunk in result.raw_data["data"]["chunks"]] == [
        "chunk-Alice"
    ]
    assert "Evidence for Bob" not in result.context
    assert _prompt_tokens(result.context, param, config) <= 1000


@pytest.mark.parametrize(
    "template,response_type,expected_response_type",
    [
        pytest.param(
            TEMPLATE, "Multiple Paragraphs", "Multiple Paragraphs", id="test-template"
        ),
        # Whitespace-only response_type must be budgeted at the defaulted text.
        pytest.param(
            "{context_data}{context_data}{response_type}{user_prompt}",
            "   ",
            "Multiple Paragraphs",
            id="repeated-context-blank-response-type",
        ),
    ],
)
async def test_graph_only_exact_boundary_and_zero_capacity(
    template, response_type, expected_response_type
):
    config = _config()
    entities = [{"entity": "Alice", "type": "person", "description": "e" * 300}]
    param = QueryParam(
        max_total_tokens=10000, response_type=response_type, enable_rerank=False
    )
    context, raw = await operate._build_context_str(
        entities, [], [], QUERY, param, config, system_prompt=template
    )
    assert raw["status"] == "success"
    required = _prompt_tokens(
        context, param, config, template, response_type=expected_response_type
    )
    param.max_total_tokens = required
    same, raw = await operate._build_context_str(
        entities, [], [], QUERY, param, config, system_prompt=template
    )
    assert same == context
    assert len(raw["data"]["entities"]) == 1
    param.max_total_tokens = required - 1
    empty, raw = await operate._build_context_str(
        entities, [], [], QUERY, param, config, system_prompt=template
    )
    assert empty == ""
    assert raw["metadata"]["token_budget_exceeded"] is True


async def test_long_reference_paths_are_charged_and_reference_ids_rebuilt():
    config = _config()
    param = QueryParam(mode="mix", max_total_tokens=1800, enable_rerank=False)
    chunks = [
        {"chunk_id": "first", "content": "first evidence", "file_path": "a.md"},
        {"chunk_id": "last", "content": "last evidence", "file_path": "z" * 2000},
    ]
    context, raw = await operate._build_context_str(
        [], [], chunks, QUERY, param, config, system_prompt=TEMPLATE
    )
    assert _prompt_tokens(context, param, config) <= param.max_total_tokens
    assert [chunk["chunk_id"] for chunk in raw["data"]["chunks"]] == ["first"]
    assert raw["data"]["references"] == [{"reference_id": "1", "file_path": "a.md"}]
    assert '"reference_id": "1"' in context
    assert "last evidence" not in context


@pytest.mark.parametrize("limit", [1, 650])
async def test_budget_exhaustion_never_calls_answer_model(monkeypatch, limit):
    config = _config()
    model = AsyncMock(return_value="answer")
    config["role_llm_funcs"] = {"query": model}
    param = QueryParam(
        mode="hybrid",
        max_total_tokens=limit,
        enable_rerank=False,
        hl_keywords=["knows"],
        ll_keywords=["Alice"],
    )
    search = _search([_entity("Alice", "e" * 3000)], [])
    monkeypatch.setattr(operate, "_perform_kg_search", AsyncMock(return_value=search))
    result = await operate.kg_query(
        QUERY,
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        param,
        config,
        system_prompt=TEMPLATE,
    )
    assert result is None
    model.assert_not_awaited()


async def test_real_tokenizer_default_prompt_and_user_instructions(monkeypatch):
    config = _config(TiktokenTokenizer())
    config["user_prompt_prefix"] = "Use the evidence. " * 10
    param = QueryParam(
        mode="mix", max_total_tokens=1000, user_prompt="Be brief.", enable_rerank=False
    )
    result, merge = await _build(
        monkeypatch,
        _search([_entity("Alice"), _entity("Bob", "Coherent evidence. " * 1200)], []),
        param,
        config,
        template=PROMPTS["rag_response"],
    )
    assert result is not None
    assert (
        _prompt_tokens(result.context, param, config, PROMPTS["rag_response"]) <= 1000
    )
    assert len(merge.call_args.kwargs["filtered_entities"]) == 1
    assert len(result.raw_data["data"]["entities"]) == 1


async def test_repeated_context_placeholder_counts_rendered_chunks():
    config = _config()
    param = QueryParam(mode="mix", max_total_tokens=2300, enable_rerank=False)
    template = "{context_data}{context_data}"
    chunks = [
        {"chunk_id": str(i), "content": str(i) * 500, "file_path": f"{i}.txt"}
        for i in range(2)
    ]
    context, raw = await operate._build_context_str(
        [], [], chunks, QUERY, param, config, system_prompt=template
    )
    assert raw["status"] == "success"
    assert len(raw["data"]["chunks"]) == 1
    assert _prompt_tokens(context, param, config, template) <= 2300


async def test_mix_vector_only_budget_exhaustion_does_not_call_answer(monkeypatch):
    config = _config()
    model = AsyncMock(return_value="answer")
    config["role_llm_funcs"] = {"query": model}
    param = QueryParam(
        mode="mix", max_total_tokens=650, hl_keywords=["knows"], enable_rerank=False
    )
    chunks = [{"chunk_id": "chunk", "content": "e" * 1000, "file_path": "e.txt"}]
    monkeypatch.setattr(
        operate, "_perform_kg_search", AsyncMock(return_value=_search([], [], chunks))
    )
    result = await operate.kg_query(
        QUERY,
        None,
        None,
        None,
        SimpleNamespace(global_config=config),
        param,
        config,
        system_prompt=TEMPLATE,
    )
    assert result is None
    model.assert_not_awaited()


async def test_live_prefix_overrides_storage_snapshot_for_budget_only(monkeypatch):
    storage_config = _config()
    storage_config["user_prompt_prefix"] = ""
    live_config = {**storage_config, "user_prompt_prefix": "P" * 2000}
    model = AsyncMock(return_value="answer")
    live_config["role_llm_funcs"] = {"query": model}
    param = QueryParam(
        mode="hybrid", max_total_tokens=1000, hl_keywords=["knows"], enable_rerank=False
    )
    monkeypatch.setattr(
        operate,
        "_perform_kg_search",
        AsyncMock(return_value=_search([_entity("Alice")], [])),
    )
    source_selection = AsyncMock(return_value=[])
    monkeypatch.setattr(operate, "_merge_all_chunks", source_selection)
    result = await operate.kg_query(
        QUERY,
        None,
        None,
        None,
        SimpleNamespace(global_config=storage_config),
        param,
        live_config,
        system_prompt=TEMPLATE,
    )
    assert result is None
    source_selection.assert_not_awaited()
    model.assert_not_awaited()
    assert storage_config["user_prompt_prefix"] == ""


async def test_live_prefix_does_not_replace_chunk_selection_snapshot(monkeypatch):
    storage_config = _config()
    storage_config.update(user_prompt_prefix="", related_chunk_number=7)
    live_config = {
        **storage_config,
        "user_prompt_prefix": "Live instructions.",
        "related_chunk_number": 2,
    }
    model = AsyncMock(return_value="answer")
    live_config["role_llm_funcs"] = {"query": model}
    param = QueryParam(
        mode="hybrid", max_total_tokens=1000, hl_keywords=["knows"], enable_rerank=False
    )
    monkeypatch.setattr(
        operate,
        "_perform_kg_search",
        AsyncMock(return_value=_search([_entity("Alice")], [])),
    )
    source_selection = AsyncMock(return_value=[])
    monkeypatch.setattr(operate, "_merge_all_chunks", source_selection)
    result = await operate.kg_query(
        QUERY,
        None,
        None,
        None,
        SimpleNamespace(global_config=storage_config),
        param,
        live_config,
        system_prompt=TEMPLATE,
    )
    assert result is not None
    selected_config = source_selection.call_args.kwargs["text_chunks_db"].global_config
    assert selected_config is storage_config
    assert selected_config["related_chunk_number"] == 7
    prompt = model.call_args.kwargs["system_prompt"]
    assert "Live instructions." in prompt
    assert len(storage_config["tokenizer"].encode(prompt)) + len(QUERY) <= 1000


def _no_chunk_room_warnings(records):
    return [
        record.getMessage()
        for record in records
        if record.levelno == logging.WARNING
        and "Token budget left no room" in record.getMessage()
    ]


async def test_graph_filling_the_budget_warns_and_answers_from_graph(
    lightrag_log_records,
):
    config = _config()
    param = QueryParam(mode="mix", max_total_tokens=1000, enable_rerank=False)
    entities = [{"entity": "Alice", "type": "person", "description": "e" * 300}]
    chunks = [{"chunk_id": "c", "content": "c" * 500, "file_path": "c.md"}]
    context, raw = await operate._build_context_str(
        entities, [], chunks, QUERY, param, config, system_prompt=TEMPLATE
    )
    assert raw["status"] == "success"
    assert len(raw["data"]["entities"]) == 1
    assert raw["data"]["chunks"] == []
    assert _prompt_tokens(context, param, config) <= param.max_total_tokens
    warnings = _no_chunk_room_warnings(lightrag_log_records)
    assert len(warnings) == 1
    assert "max_entity_tokens" in warnings[0]


async def test_reference_list_dropping_every_chunk_warns(lightrag_log_records):
    config = _config()
    param = QueryParam(mode="mix", max_total_tokens=1800, enable_rerank=False)
    entities = [{"entity": "Alice", "type": "person", "description": "short"}]
    chunks = [{"chunk_id": "z", "content": "z evidence", "file_path": "z" * 2000}]
    context, raw = await operate._build_context_str(
        entities, [], chunks, QUERY, param, config, system_prompt=TEMPLATE
    )
    assert raw["status"] == "success"
    assert raw["data"]["chunks"] == []
    assert "z evidence" not in context
    warnings = _no_chunk_room_warnings(lightrag_log_records)
    assert len(warnings) == 1
    assert "rendered into the prompt" in warnings[0]
    assert "graph context only" in warnings[0]


async def test_vector_only_budget_exhaustion_warns(lightrag_log_records):
    config = _config()
    param = QueryParam(mode="mix", max_total_tokens=650, enable_rerank=False)
    chunks = [{"chunk_id": "chunk", "content": "e" * 1000, "file_path": "e.txt"}]
    context, raw = await operate._build_context_str(
        [], [], chunks, QUERY, param, config, system_prompt=TEMPLATE
    )
    assert context == ""
    assert raw["status"] == "failure"
    warnings = _no_chunk_room_warnings(lightrag_log_records)
    assert len(warnings) == 1
    assert "no result" in warnings[0]


async def test_chunks_that_fit_log_no_budget_warning(lightrag_log_records):
    config = _config()
    param = QueryParam(mode="mix", max_total_tokens=10000, enable_rerank=False)
    entities = [{"entity": "Alice", "type": "person", "description": "short"}]
    chunks = [{"chunk_id": "c", "content": "evidence", "file_path": "c.md"}]
    _, raw = await operate._build_context_str(
        entities, [], chunks, QUERY, param, config, system_prompt=TEMPLATE
    )
    assert len(raw["data"]["chunks"]) == 1
    assert _no_chunk_room_warnings(lightrag_log_records) == []


async def test_kg_expansion_neighbors_drop_first_under_rendered_budget():
    config = _config()
    rows = _doc_rows("docA", 5, content=lambda order: "s" if order == 2 else "n")
    # Tiny content passes the first (content-approx) truncation; the long
    # unique reference paths are what the rendered fit charges, so trailing
    # neighbors are the first casualties of the rendered budget.
    for order in (0, 1, 3, 4):
        rows[f"docA-chunk-{order:03d}"]["file_path"] = "z" * 300 + f"-{order}.md"
    db = _RecordingChunksDB(rows)
    seed = _seed_of(rows, "docA-chunk-002")
    param = QueryParam(
        mode="mix",
        max_total_tokens=10000,
        enable_rerank=False,
        chunk_expand_neighbors=2,
    )

    full_ctx, full_raw = await operate._build_context_str(
        [], [], [seed], QUERY, param, config, system_prompt=TEMPLATE, text_chunks_db=db
    )
    full_ids = [c["chunk_id"] for c in full_raw["data"]["chunks"]]
    assert full_ids == [
        "docA-chunk-002",
        "docA-chunk-000",
        "docA-chunk-001",
        "docA-chunk-003",
        "docA-chunk-004",
    ]
    assert any("z" * 300 in r["file_path"] for r in full_raw["data"]["references"])

    tight_param = QueryParam(
        mode="mix", max_total_tokens=1000, enable_rerank=False, chunk_expand_neighbors=2
    )
    tight_ctx, tight_raw = await operate._build_context_str(
        [],
        [],
        [seed],
        QUERY,
        tight_param,
        config,
        system_prompt=TEMPLATE,
        text_chunks_db=db,
    )
    tight_ids = [c["chunk_id"] for c in tight_raw["data"]["chunks"]]
    # Neighbors dropped, seeds keep the prefix, rendered budget holds.
    assert 0 < len(tight_ids) < len(full_ids)
    assert tight_ids == full_ids[: len(tight_ids)]
    assert tight_ids[0] == "docA-chunk-002"
    assert _prompt_tokens(tight_ctx, tight_param, config) <= 1000


async def test_expansion_recovers_answer_spanning_adjacent_chunks():
    config = _config()
    halves = {
        0: "The coolant pump failed because",
        1: "the impeller shaft seized after 4000 hours.",
        2: "Maintenance logs confirm the bearing wear.",
    }
    rows = _doc_rows(
        "docA", 3, file_path="incident-report.md", content=lambda order: halves[order]
    )
    db = _RecordingChunksDB(rows)
    seed = _seed_of(rows, "docA-chunk-000")
    param = QueryParam(
        mode="mix",
        max_total_tokens=10000,
        enable_rerank=False,
        chunk_expand_neighbors=1,
    )

    ctx, raw = await operate._build_context_str(
        [], [], [seed], QUERY, param, config, system_prompt=TEMPLATE, text_chunks_db=db
    )

    # The answer-bearing half lives in the NEXT chunk: expansion brings it in.
    assert "the impeller shaft seized after 4000 hours." in ctx
    assert [c["chunk_id"] for c in raw["data"]["chunks"]] == [
        "docA-chunk-000",
        "docA-chunk-001",
    ]
    assert raw["data"]["references"] == [
        {"reference_id": "1", "file_path": "incident-report.md"}
    ]

    off_param = QueryParam(mode="mix", max_total_tokens=10000, enable_rerank=False)
    off_ctx, off_raw = await operate._build_context_str(
        [],
        [],
        [seed],
        QUERY,
        off_param,
        config,
        system_prompt=TEMPLATE,
        text_chunks_db=db,
    )
    assert "impeller shaft seized" not in off_ctx
    assert [c["chunk_id"] for c in off_raw["data"]["chunks"]] == ["docA-chunk-000"]


async def test_build_query_context_threads_chunk_storage_into_expansion(monkeypatch):
    config = _config()
    rows = _doc_rows("docA", 5)
    db = _RecordingChunksDB(rows, global_config=config)
    seed = _seed_of(rows, "docA-chunk-002")
    search = {
        **_search([], [], [seed]),
        "chunk_tracking": {
            "docA-chunk-002": {"source": "C", "frequency": 1, "order": 1}
        },
    }
    param = QueryParam(
        mode="mix",
        max_total_tokens=10000,
        enable_rerank=False,
        chunk_expand_neighbors=1,
    )

    result, _ = await _build(monkeypatch, search, param, config, text_chunks_db=db)

    assert result is not None
    assert [c["chunk_id"] for c in result.raw_data["data"]["chunks"]] == [
        "docA-chunk-002",
        "docA-chunk-001",
        "docA-chunk-003",
    ]
