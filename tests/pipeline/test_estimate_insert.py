"""Offline tests for ``LightRAG.aestimate_insert`` and ``estimate_insert``.

Verifies dry-run indexing cost estimation:
- exact alignment with pipeline doc IDs, deduplication (stored + in-batch),
  deterministic chunkers (F / R), embedding hard-split, and entity-extraction
  prompt rendering (text + JSON modes);
- strict zero side effects: 0 LLM calls, 0 embedding calls, and 0 storage writes;
- rejection of non-deterministic/unsupported chunking strategies and bad inputs.
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from uuid import uuid4

import pytest

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.operate import (
    build_entity_extraction_prompt_context,
    render_entity_extraction_user_prompt,
)
from lightrag.utils import EmbeddingFunc, Tokenizer, compute_mdhash_id
from lightrag.utils_pipeline import compute_text_content_hash

pytestmark = pytest.mark.offline


class _WordTokenizerImpl:
    """Deterministic whitespace tokenizer for exact offline token accounting."""

    def encode(self, content: str) -> list[int]:
        if not content:
            return []
        return [idx for idx, _ in enumerate(content.split())]

    def decode(self, tokens: list[int]) -> str:
        return " ".join(f"t{t}" for t in tokens)


class _StrictNeverCalledModels:
    """Fake LLM/embedding callables that both record calls and raise."""

    def __init__(self) -> None:
        self.llm_calls: list[tuple[tuple, dict]] = []
        self.embedding_calls: list[list[str]] = []

    async def llm(self, *args, **kwargs) -> str:
        self.llm_calls.append((args, kwargs))
        raise AssertionError("LLM must never be called during dry-run estimation")

    async def embed(self, texts: list[str]):
        self.embedding_calls.append(list(texts))
        raise AssertionError("Embedding must never be called during dry-run estimation")


@pytest.fixture(autouse=True)
def _shared_storage():
    initialize_share_data()
    yield
    finalize_share_data()


async def _make_rag(
    tmp_path: Path,
    *,
    models: _StrictNeverCalledModels | None = None,
    chunk_token_size: int = 80,
    chunk_overlap_token_size: int = 10,
    entity_extract_max_gleaning: int = 1,
    entity_extraction_use_json: bool = False,
    embedding_max_token_size: int = 8192,
    chunking_func=None,
) -> tuple[LightRAG, _StrictNeverCalledModels]:
    tracker = models or _StrictNeverCalledModels()
    kwargs = dict(
        working_dir=str(tmp_path / f"wd-{uuid4().hex[:8]}"),
        workspace=f"est-{uuid4().hex[:8]}",
        llm_model_func=tracker.llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=embedding_max_token_size,
            func=tracker.embed,
        ),
        tokenizer=Tokenizer("word-test-tokenizer", _WordTokenizerImpl()),
        chunk_token_size=chunk_token_size,
        chunk_overlap_token_size=chunk_overlap_token_size,
        entity_extract_max_gleaning=entity_extract_max_gleaning,
        entity_extraction_use_json=entity_extraction_use_json,
    )
    if chunking_func is not None:
        kwargs["chunking_func"] = chunking_func
    rag = LightRAG(**kwargs)
    await rag.initialize_storages()
    return rag, tracker


def _snapshot_storage_state(rag: LightRAG) -> dict[str, object]:
    """Capture in-memory and on-disk storage state to prove zero writes."""
    wd = Path(rag.working_dir)
    disk_files = sorted(
        str(p.relative_to(wd)) for p in wd.rglob("*") if p.is_file()
    )
    disk_state = {
        str(p.relative_to(wd)): p.read_bytes()
        for p in sorted(wd.rglob("*"))
        if p.is_file() and p.suffix != ".lock"
    }
    return {
        "disk_files": disk_files,
        "disk": disk_state,
        "doc_status": copy.deepcopy(dict(rag.doc_status._data)),
        "full_docs": copy.deepcopy(dict(rag.full_docs._data)),
        "text_chunks": copy.deepcopy(dict(rag.text_chunks._data)),
        "llm_response_cache": copy.deepcopy(dict(rag.llm_response_cache._data)),
        "graph_nodes": list(rag.chunk_entity_relation_graph._graph.nodes),
        "graph_edges": list(rag.chunk_entity_relation_graph._graph.edges),
    }


def _arm_write_guards(rag: LightRAG, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record and fail on any write call across doc_status, KV, vector, and graph stores."""
    writes: list[str] = []
    targets = (
        ("doc_status", rag.doc_status, ("upsert", "delete", "update_doc_status_fields", "index_done_callback")),
        ("full_docs", rag.full_docs, ("upsert", "delete", "index_done_callback")),
        ("text_chunks", rag.text_chunks, ("upsert", "delete", "index_done_callback")),
        ("chunks_vdb", rag.chunks_vdb, ("upsert", "delete", "index_done_callback")),
        ("entities_vdb", rag.entities_vdb, ("upsert", "delete", "index_done_callback")),
        ("relationships_vdb", rag.relationships_vdb, ("upsert", "delete", "index_done_callback")),
        ("graph", rag.chunk_entity_relation_graph, ("upsert_node", "upsert_edge", "delete_node", "index_done_callback")),
    )
    for label, storage, methods in targets:
        for method_name in methods:
            if not hasattr(storage, method_name):
                continue

            async def _forbid(*args, _sig=f"{label}.{method_name}", **kwargs):
                writes.append(_sig)
                raise AssertionError(f"Dry-run estimation must never write: {_sig}")

            monkeypatch.setattr(storage, method_name, _forbid)
    return writes


def _words(n: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


@pytest.mark.parametrize(
    "process_options,expected_strategy,use_json",
    [
        ("F", "fixed_token", False),
        ("R", "recursive_character", False),
        ("F", "fixed_token", True),
    ],
    ids=["fixed_text", "recursive_text", "fixed_json"],
)
def test_aestimate_insert_dry_run_and_prompt_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    process_options: str,
    expected_strategy: str,
    use_json: bool,
):
    async def _run():
        rag, models = await _make_rag(
            tmp_path,
            chunk_token_size=64,
            chunk_overlap_token_size=8,
            entity_extract_max_gleaning=1,
            entity_extraction_use_json=use_json,
        )
        try:
            doc_text = f"{_words(45, 'alpha')}\n\n{_words(45, 'beta')}"
            before = _snapshot_storage_state(rag)
            writes = _arm_write_guards(rag, monkeypatch)

            result = await rag.aestimate_insert(
                doc_text,
                file_paths="report.txt",
                process_options=process_options,
            )

            assert models.llm_calls == []
            assert models.embedding_calls == []
            assert writes == []
            assert _snapshot_storage_state(rag) == before

            assert result["chunking_strategy"] == expected_strategy
            assert result["tokenizer"] == "word-test-tokenizer"
            assert any("tokenizer" in c.lower() for c in result["caveats"])
            assert any("output tokens" in c.lower() for c in result["caveats"])

            assert len(result["documents"]) == 1
            item = result["documents"][0]
            assert item["doc_id"] == compute_mdhash_id("report.txt", prefix="doc-")
            assert item["file_path"] == "report.txt"
            assert item["duplicate_of"] is None
            assert item["content_tokens"] == 90
            assert item["chunk_count"] >= 2
            assert 0 < item["min_chunk_tokens"] <= item["max_chunk_tokens"]
            assert item["extraction_calls"] == item["chunk_count"]
            assert item["max_gleaning_calls"] == item["chunk_count"]
            assert item["embedding_tokens"] >= 90

            # Verify prompt token counts match operate.py's shared prompt renderer.
            global_config = rag._build_global_config()
            context_base, sys_prompt, json_flag = build_entity_extraction_prompt_context(
                global_config
            )
            assert json_flag is use_json
            expected_sys_tokens = len(rag.tokenizer.encode(sys_prompt))
            assert result["system_prompt_tokens"] == expected_sys_tokens
            assert (
                item["cacheable_prompt_tokens"]
                == item["extraction_calls"] * expected_sys_tokens
            )
            assert item["extraction_input_tokens"] > item["cacheable_prompt_tokens"]

            # Sanity-check single-chunk prompt parity with render_entity_extraction_user_prompt.
            short_res = await rag.aestimate_insert(
                "Alice met Bob in Paris.",
                file_paths="short.txt",
                process_options=process_options,
            )
            short_item = short_res["documents"][0]
            assert short_item["chunk_count"] == 1
            rendered_user, _ = render_entity_extraction_user_prompt(
                {"content": "Alice met Bob in Paris."},
                context_base,
                use_json_extraction=use_json,
                tokenizer=rag.tokenizer,
            )
            assert short_item["extraction_input_tokens"] == (
                expected_sys_tokens + len(rag.tokenizer.encode(rendered_user))
            )

            # Totals mirror the single non-duplicate document.
            totals = result["totals"]
            assert totals == {
                "document_count": 1,
                "new_document_count": 1,
                "duplicate_document_count": 0,
                "content_tokens": item["content_tokens"],
                "chunk_count": item["chunk_count"],
                "extraction_calls": item["extraction_calls"],
                "max_gleaning_calls": item["max_gleaning_calls"],
                "extraction_input_tokens": item["extraction_input_tokens"],
                "cacheable_prompt_tokens": item["cacheable_prompt_tokens"],
                "embedding_tokens": item["embedding_tokens"],
            }
        finally:
            monkeypatch.undo()
            await rag.finalize_storages()

    asyncio.run(_run())


def test_aestimate_insert_deduplicates_stored_and_batch_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    async def _run():
        rag, models = await _make_rag(tmp_path)
        try:
            stored_by_path_id = compute_mdhash_id("existing.md", prefix="doc-")
            stored_by_hash_text = "Exact content already indexed elsewhere."
            stored_by_hash_id = compute_mdhash_id("archived.md", prefix="doc-")

            async with rag.doc_status._storage_lock:
                rag.doc_status._data[stored_by_path_id] = {
                    "status": DocStatus.PROCESSED,
                    "content_summary": "old",
                    "content_length": 10,
                    "file_path": "existing.md",
                    "content_hash": compute_text_content_hash("different old text"),
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "updated_at": "2026-01-01T00:00:00+00:00",
                    "chunks_list": [],
                    "metadata": {},
                }
                rag.doc_status._data[stored_by_hash_id] = {
                    "status": DocStatus.PENDING,
                    "content_summary": "archived",
                    "content_length": len(stored_by_hash_text),
                    "file_path": "archived.md",
                    "content_hash": compute_text_content_hash(stored_by_hash_text),
                    "created_at": "2026-01-02T00:00:00+00:00",
                    "updated_at": "2026-01-02T00:00:00+00:00",
                    "chunks_list": [],
                    "metadata": {},
                }

            before = _snapshot_storage_state(rag)
            writes = _arm_write_guards(rag, monkeypatch)
            fresh_text = "Fresh unique document text for indexing."

            result = await rag.aestimate_insert(
                [
                    fresh_text,
                    "Updated body under existing file path.",
                    stored_by_hash_text,
                    "Different body reusing fresh batch file path.",
                    fresh_text,
                ],
                file_paths=[
                    "fresh.md",
                    "existing.[native-iet].md",
                    "renamed_copy.md",
                    "fresh.md",
                    "second_copy.md",
                ],
            )

            assert models.llm_calls == []
            assert models.embedding_calls == []
            assert writes == []
            assert _snapshot_storage_state(rag) == before

            docs = result["documents"]
            assert len(docs) == 5

            # 0: fresh admitted document
            assert docs[0]["duplicate_of"] is None
            assert docs[0]["chunk_count"] == 1
            assert docs[0]["extraction_calls"] == 1

            # 1: stored file_path duplicate (parser hint canonicalized)
            assert docs[1]["duplicate_of"] == {
                "doc_id": stored_by_path_id,
                "status": DocStatus.PROCESSED.value,
                "match_kind": "file_path",
            }
            # 2: stored content_hash duplicate under different filename
            assert docs[2]["duplicate_of"] == {
                "doc_id": stored_by_hash_id,
                "status": DocStatus.PENDING.value,
                "match_kind": "content_hash",
            }
            # 3: in-batch file_path duplicate
            assert docs[3]["duplicate_of"] == {
                "doc_id": docs[0]["doc_id"],
                "status": "batch_duplicate",
                "match_kind": "file_path",
            }
            # 4: in-batch content_hash duplicate
            assert docs[4]["duplicate_of"] == {
                "doc_id": docs[0]["doc_id"],
                "status": "batch_duplicate",
                "match_kind": "content_hash",
            }

            for dup_doc in docs[1:]:
                assert dup_doc["chunk_count"] == 0
                assert dup_doc["min_chunk_tokens"] == 0
                assert dup_doc["max_chunk_tokens"] == 0
                assert dup_doc["extraction_calls"] == 0
                assert dup_doc["max_gleaning_calls"] == 0
                assert dup_doc["extraction_input_tokens"] == 0
                assert dup_doc["cacheable_prompt_tokens"] == 0
                assert dup_doc["embedding_tokens"] == 0

            # Totals include only the single non-duplicate document.
            totals = result["totals"]
            assert totals["document_count"] == 5
            assert totals["new_document_count"] == 1
            assert totals["duplicate_document_count"] == 4
            assert totals["content_tokens"] == docs[0]["content_tokens"]
            assert totals["chunk_count"] == docs[0]["chunk_count"]
            assert totals["extraction_calls"] == docs[0]["extraction_calls"]
            assert (
                totals["extraction_input_tokens"] == docs[0]["extraction_input_tokens"]
            )
            assert (
                totals["cacheable_prompt_tokens"] == docs[0]["cacheable_prompt_tokens"]
            )
            assert totals["embedding_tokens"] == docs[0]["embedding_tokens"]
        finally:
            monkeypatch.undo()
            await rag.finalize_storages()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "max_gleaning,process_options,expect_extraction,expect_gleaning",
    [
        (0, "F", True, False),
        (2, "F", True, True),
        (1, "!F", False, False),
    ],
    ids=["gleaning_off", "gleaning_capped_at_one_per_chunk", "skip_kg"],
)
def test_aestimate_insert_gleaning_and_skip_kg(
    tmp_path: Path,
    max_gleaning: int,
    process_options: str,
    expect_extraction: bool,
    expect_gleaning: bool,
):
    async def _run():
        rag, models = await _make_rag(
            tmp_path,
            chunk_token_size=64,
            chunk_overlap_token_size=0,
            entity_extract_max_gleaning=max_gleaning,
        )
        try:
            res = await rag.aestimate_insert(
                _words(130, "tok"),
                file_paths="g.txt",
                process_options=process_options,
            )
            assert models.llm_calls == []
            assert models.embedding_calls == []
            item = res["documents"][0]
            assert item["chunk_count"] >= 2
            assert item["embedding_tokens"] > 0
            if expect_extraction:
                assert item["extraction_calls"] == item["chunk_count"]
                assert item["extraction_input_tokens"] > 0
                assert item["cacheable_prompt_tokens"] > 0
            else:
                assert item["extraction_calls"] == 0
                assert item["extraction_input_tokens"] == 0
                assert item["cacheable_prompt_tokens"] == 0
            expected_gleaning = item["chunk_count"] if expect_gleaning else 0
            assert item["max_gleaning_calls"] == expected_gleaning
        finally:
            await rag.finalize_storages()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "process_options,chunk_options,file_paths,custom_chunker",
    [
        ("V", None, None, False),
        ("P", None, None, False),
        ("C", None, None, False),
        ("C", None, None, True),
        ("X", None, None, False),
        ("FR", None, None, False),
        ("", None, None, True),
        ("F", {"fixed_token": {"chunk_token_size": 10}}, None, False),
        ("F", None, ["only-one.txt"], False),
    ],
    ids=[
        "semantic_vector",
        "paragraph_semantic",
        "custom_default",
        "custom_injected",
        "unknown_option",
        "multiple_chunkers",
        "implicit_custom_callback",
        "chunk_size_below_min",
        "mismatched_file_paths",
    ],
)
def test_aestimate_insert_rejects_unsupported_and_invalid_inputs(
    tmp_path: Path,
    process_options: str,
    chunk_options: dict | None,
    file_paths: list[str] | None,
    custom_chunker: bool,
):
    async def _run():
        custom_cb = (lambda *args, **kwargs: []) if custom_chunker else None
        rag, models = await _make_rag(tmp_path, chunking_func=custom_cb)
        try:
            with pytest.raises(ValueError):
                await rag.aestimate_insert(
                    ["doc one", "doc two"],
                    file_paths=file_paths,
                    process_options=process_options,
                    chunk_options=chunk_options,
                )
            assert models.llm_calls == []
            assert models.embedding_calls == []
        finally:
            await rag.finalize_storages()

    asyncio.run(_run())


def test_aestimate_insert_applies_embedding_hard_split_without_calling_embed(
    tmp_path: Path,
):
    async def _run():
        rag, models = await _make_rag(
            tmp_path,
            chunk_token_size=100,
            chunk_overlap_token_size=0,
            embedding_max_token_size=40,
        )
        try:
            res = await rag.aestimate_insert(
                _words(90, "piece"),
                file_paths="hard_split.txt",
            )
            assert models.llm_calls == []
            assert models.embedding_calls == []
            item = res["documents"][0]
            assert item["chunk_count"] >= 3
            assert item["max_chunk_tokens"] <= 40
            assert item["extraction_calls"] == item["chunk_count"]
        finally:
            await rag.finalize_storages()

    asyncio.run(_run())


def test_estimate_insert_sync_wrapper_and_running_loop_guard(tmp_path: Path):
    async def _setup():
        return await _make_rag(tmp_path)

    rag, models = asyncio.run(_setup())
    try:
        sync_res = rag.estimate_insert("Hello dry run world.", file_paths="sync.txt")
        assert sync_res["totals"]["new_document_count"] == 1
        assert sync_res["totals"]["chunk_count"] == 1
        assert models.llm_calls == []
        assert models.embedding_calls == []

        async def _call_inside_loop():
            with pytest.raises(RuntimeError, match="aestimate_insert"):
                rag.estimate_insert("Blocked inside loop.")

        asyncio.run(_call_inside_loop())
    finally:
        asyncio.run(rag.finalize_storages())
