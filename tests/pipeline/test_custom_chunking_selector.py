"""End-to-end contract for the explicit ``C`` custom-chunking selector.

The legacy no-selector path remains backward compatible.  ``C`` is the
explicit, persisted opt-in that routes to the same six-argument callback while
making custom success and fixed-token fallback observable.
"""

import asyncio
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lightrag import LightRAG, QueryParam, ROLES, RoleLLMConfig
from lightrag.base import DocStatus
from lightrag.chunker import chunking_by_token_size
from lightrag.chunker import ChunkingContext, accepts_chunking_context
from lightrag.utils import EmbeddingFunc, Tokenizer


def _registered_callback(monkeypatch, callback, name="acme", version="1", **kwargs):
    from lightrag.chunker import registry

    # Model a freshly installed deployment without leaking registrations.
    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.setattr(registry, "_DUPLICATES", set())
    monkeypatch.setitem(
        sys.modules, "custom_chunker_test_impl", SimpleNamespace(chunk=callback)
    )
    registry.register_chunker(
        registry.ChunkerSpec(
            name, "custom_chunker_test_impl:chunk", version, "Test chunker", **kwargs
        )
    )
    return registry.resolve_chunker(name)


@pytest.mark.offline
@pytest.mark.parametrize("options", ["C!", "!"])
@pytest.mark.parametrize("executor_safe", [False, True])
def test_registered_chunker_records_identity_and_preserves_six_args(
    tmp_path, monkeypatch, options, executor_safe
):
    calls = []
    threads = []

    def callback(*args):
        calls.append(args)
        threads.append(threading.get_ident())
        return [{"tokens": len(args[1]), "content": args[1], "chunk_order_index": 0}]

    async def run():
        bound = _registered_callback(monkeypatch, callback, executor_safe=executor_safe)
        rag = _new_rag(tmp_path, chunking_func=bound)
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="registered", process_options=options)
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert len(calls) == 1 and len(calls[0]) == 6
        assert (threads[0] != threading.get_ident()) is executor_safe
        assert _metadata(row)["custom_chunker"] == {
            "name": "acme",
            "version": "1",
            "authoritative": False,
        }
        assert _metadata(row)["chunk_method"] == (
            "custom_chunking_func" if options == "C!" else "legacy_chunking_func"
        )

    asyncio.run(run())


@pytest.mark.offline
@pytest.mark.parametrize("options", ["C!", "!"])
def test_constructor_callback_can_receive_document_context(tmp_path, options):
    seen = {}

    @accepts_chunking_context
    def callback(tokenizer, content, *args, context):
        seen["context"] = context
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def run():
        rag = _new_rag(tmp_path, chunking_func=callback)
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="context-aware", process_options=options)
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.PROCESSED

    asyncio.run(run())
    assert seen["context"] == ChunkingContext(
        doc_id="context-aware",
        file_path="context-aware.txt",
        sidecar_location=None,
        parse_format="raw",
        parse_engine=None,
        process_options=options,
    )


@pytest.mark.offline
@pytest.mark.parametrize(
    "options, first_id, second_id",
    [("C!", "2025-Q1", "Q1"), ("!", "report-2025-Q1", "report-2025-Q1")],
)
@pytest.mark.asyncio
async def test_custom_chunk_ids_are_local_to_the_document(
    creation_rag, options, first_id, second_id
):
    """Both documents used to write report-2025-Q1, even with a prefixed ID."""
    rag = creation_rag

    def callback(tokenizer, content, *args):
        return [
            {
                "tokens": len(content),
                "content": content,
                "chunk_order_index": 0,
                "chunk_id": first_id if content == "first" else second_id,
            }
        ]

    rag.chunking_func = callback
    first = await _ingest(rag, doc_id="report", process_options=options, body="first")
    second = await _ingest(
        rag, doc_id="report-2025", process_options=options, body="second"
    )
    assert first["status"] == second["status"] == DocStatus.PROCESSED
    (a,) = first["chunks_list"]
    (b,) = second["chunks_list"]
    assert a != b
    row = await rag.text_chunks.get_by_id(a)
    assert row["full_doc_id"] == "report" and row["chunk_id"] == first_id
    assert row["content"] == "first"

    result = await rag.adelete_by_doc_id("report")
    assert result.status_code == 200, result.message
    assert await rag.text_chunks.get_by_id(a) is None
    assert (await rag.text_chunks.get_by_id(b))["full_doc_id"] == "report-2025"
    assert await rag.chunk_kg_refs.get_by_id(b) is not None
    found = await rag.aquery_data(
        "second", QueryParam(mode="naive", doc_ids=["report-2025"], enable_rerank=False)
    )
    assert [c["content"] for c in found["data"]["chunks"]] == ["second"]


@pytest.mark.offline
@pytest.mark.asyncio
async def test_old_custom_chunk_claim_blocks_overwrite_and_purge(creation_rag):
    rag = creation_rag
    # An older callback returned "2025-chunk-000" for "report".
    key = "report-2025-chunk-000"
    manifest = {"status": DocStatus.PROCESSED, "chunks_list": [key], "chunks_count": 1}
    await rag.apipeline_enqueue_documents(
        "first", ids=["report"], file_paths=["report.txt"]
    )
    await rag.doc_status.update_doc_status_fields("report", manifest)
    await rag.text_chunks.upsert({key: {"full_doc_id": "report", "content": "first"}})

    other = await _ingest(
        rag, doc_id="report-2025", process_options="F!", body="second"
    )
    assert other["status"] == DocStatus.FAILED and key in other["error_msg"]
    assert not other.get("chunks_list")
    assert (await rag.text_chunks.get_by_id(key))["content"] == "first"

    # On an already affected workspace either manifest can start a purge.
    await rag.doc_status.update_doc_status_fields("report-2025", manifest)
    first = await rag.adelete_by_doc_id("report")
    second = await rag.adelete_by_doc_id("report-2025")
    assert first.status_code == second.status_code == 409
    assert key in first.message and key in second.message
    assert (await rag.text_chunks.get_by_id(key))["content"] == "first"


@pytest.mark.offline
def test_constructor_callback_receives_durable_nonlocal_sidecar_uri(tmp_path):
    seen = {}

    @accepts_chunking_context
    def callback(tokenizer, content, *args, context):
        seen["context"] = context
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def run():
        rag = _new_rag(tmp_path, chunking_func=callback)
        await rag.initialize_storages()
        try:
            await rag.apipeline_enqueue_documents(
                "body text",
                ids=["sidecar-context"],
                file_paths=["sidecar-context.txt"],
                track_id="track-sidecar-context",
                process_options="C!",
            )
            record = await rag.full_docs.get_by_id("sidecar-context")
            assert record is not None
            record["sidecar_location"] = "s3://bucket/sidecar-context.parsed/"
            await rag.full_docs.upsert({"sidecar-context": record})
            await rag.full_docs.index_done_callback()
            await rag.apipeline_process_enqueue_documents()
        finally:
            await rag.finalize_storages()

    asyncio.run(run())
    assert seen["context"].sidecar_location == "s3://bucket/sidecar-context.parsed/"


@pytest.mark.offline
@pytest.mark.parametrize(
    "selector,method",
    [
        ("F", "chunking_by_fixed_token"),
        ("R", "chunking_by_recursive_character"),
        ("V", "chunking_by_semantic_vector"),
        ("P", "chunking_by_paragraph_semantic"),
    ],
)
def test_registered_callback_does_not_intercept_builtins(
    tmp_path, monkeypatch, selector, method
):
    import lightrag.chunker as chunker_pkg

    builtins = []

    def custom(*args):
        pytest.fail("explicit built-in dispatched to a registered custom callback")

    def builtin(tokenizer, content, *args, **kwargs):
        builtins.append(selector)
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def async_builtin(*args, **kwargs):
        return builtin(*args, **kwargs)

    monkeypatch.setattr(
        chunker_pkg, method, async_builtin if selector == "V" else builtin
    )

    async def run():
        rag = _new_rag(
            tmp_path, chunking_func=_registered_callback(monkeypatch, custom)
        )
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="builtin", process_options=f"{selector}!")
            assert DocStatus(row["status"]) is DocStatus.PROCESSED
            assert "custom_chunker" not in _metadata(row)
            assert builtins == [selector]
        finally:
            await rag.finalize_storages()

    asyncio.run(run())


@pytest.mark.offline
def test_registered_sync_factory_can_return_a_task(tmp_path, monkeypatch):
    def callback(tokenizer, content, *args):
        async def result():
            return [
                {"tokens": len(content), "content": content, "chunk_order_index": 0}
            ]

        return asyncio.get_running_loop().create_task(result())

    async def run():
        rag = _new_rag(
            tmp_path, chunking_func=_registered_callback(monkeypatch, callback)
        )
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="task-factory", process_options="C!")
            assert DocStatus(row["status"]) is DocStatus.PROCESSED
            assert _metadata(row)["custom_chunker"]["name"] == "acme"
        finally:
            await rag.finalize_storages()

    asyncio.run(run())


@pytest.mark.offline
# Both selectors that consult the callback drift-check. "!" is the no-selector
# path -- the DEFAULT one, where chunk_method stays "legacy_chunking_func" for
# built-in and plugin alike and no fallback warning exists, so this warning is
# the only signal that the document's chunking changed between attempts.
@pytest.mark.parametrize("options", ["C!", "!"])
@pytest.mark.parametrize(
    "next_name,next_version",
    [("next", "1"), ("acme", "2"), (None, None), ("acme", "1")],
)
def test_registered_identity_survives_reset_and_warns_once_on_drift(
    tmp_path, monkeypatch, next_name, next_version, options
):
    from lightrag.utils_pipeline import doc_status_reset_metadata

    def callback(tokenizer, content, *args):
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def run():
        rag = _new_rag(
            tmp_path, chunking_func=_registered_callback(monkeypatch, callback)
        )
        await rag.initialize_storages()
        handler = _ListHandler()
        logger = logging.getLogger("lightrag")
        try:
            first = await _ingest(rag, doc_id="drift", process_options=options)
            prior = _metadata(first)["custom_chunker"]
            pending = dict(
                first,
                status=DocStatus.PENDING.value,
                metadata=doc_status_reset_metadata(first),
            )
            assert pending["metadata"]["custom_chunker"] == prior
            await rag.doc_status.upsert({"drift": pending})
            rag.chunking_func = (
                _registered_callback(monkeypatch, callback, next_name, next_version)
                if next_name
                else chunking_by_token_size
            )
            logger.addHandler(handler)
            await rag.apipeline_process_enqueue_documents()
            second = await rag.doc_status.get_by_id("drift")
            warnings = [
                r.getMessage()
                for r in handler.records
                if "Custom chunker identity changed" in r.getMessage()
            ]
            assert len(warnings) == (
                0 if (next_name, next_version) == ("acme", "1") else 1
            )
            if warnings:
                assert "acme" in warnings[0] and "current configuration" in warnings[0]
            assert DocStatus(second["status"]) is DocStatus.PROCESSED
            assert _metadata(second)["custom_chunker"] == {
                "name": next_name,
                "version": next_version,
                "authoritative": False,
            }
        finally:
            logger.removeHandler(handler)
            await rag.finalize_storages()

    asyncio.run(run())


@pytest.mark.offline
def test_explicit_builtin_attempt_does_not_manufacture_drift(tmp_path, monkeypatch):
    """An F/R/V/P attempt between two C attempts must not invent a drift.

    Regression: an explicit built-in attempt never consults ``chunking_func``,
    yet it used to overwrite ``custom_chunker`` with a null observation. The
    next C attempt then compared against that null and warned
    ``None@None -> 'acme'@'1'`` on a deployment whose configuration had never
    changed.
    """
    from lightrag.utils_pipeline import doc_status_reset_metadata

    def callback(tokenizer, content, *args):
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def requeue(rag: LightRAG, doc_id: str, process_options: str) -> None:
        """Re-run the document under a different persisted selector.

        The chunker dispatch reads ``process_options`` from ``full_docs``, not
        from doc_status, so both have to move for the re-run to take the other
        branch — the same pair a re-enqueue with new options would rewrite.
        """
        persisted = await rag.full_docs.get_by_id(doc_id)
        await rag.full_docs.upsert(
            {doc_id: dict(persisted, process_options=process_options)}
        )
        row = await rag.doc_status.get_by_id(doc_id)
        metadata = doc_status_reset_metadata(row)
        metadata["process_options"] = process_options
        await rag.doc_status.upsert(
            {doc_id: dict(row, status=DocStatus.PENDING.value, metadata=metadata)}
        )
        await rag.apipeline_process_enqueue_documents()

    async def run():
        rag = _new_rag(
            tmp_path, chunking_func=_registered_callback(monkeypatch, callback)
        )
        await rag.initialize_storages()
        handler = _ListHandler()
        logger = logging.getLogger("lightrag")
        try:
            first = await _ingest(rag, doc_id="interleaved", process_options="C!")
            recorded = _metadata(first)["custom_chunker"]
            assert recorded == {
                "name": "acme",
                "version": "1",
                "authoritative": False,
            }

            logger.addHandler(handler)
            # Explicit built-in strategy: observes nothing, so it must leave
            # the previous observation alone rather than blank it.
            await requeue(rag, "interleaved", "F!")
            builtin_row = await rag.doc_status.get_by_id("interleaved")
            assert _metadata(builtin_row)["chunk_method"] == "fixed_token"
            assert _metadata(builtin_row)["custom_chunker"] == recorded

            # Back to C under the SAME configuration: nothing drifted.
            await requeue(rag, "interleaved", "C!")
            final = await rag.doc_status.get_by_id("interleaved")
            assert DocStatus(final["status"]) is DocStatus.PROCESSED
            assert _metadata(final)["chunk_method"] == "custom_chunking_func"
            assert _metadata(final)["custom_chunker"] == recorded
            assert [
                r.getMessage()
                for r in handler.records
                if "Custom chunker identity changed" in r.getMessage()
            ] == []
        finally:
            logger.removeHandler(handler)
            await rag.finalize_storages()

    asyncio.run(run())


@pytest.mark.offline
def test_registered_async_failure_records_attempt_without_fallback(
    tmp_path, monkeypatch
):
    async def callback(*args):
        raise RuntimeError("registered chunker failed")

    async def run():
        rag = _new_rag(
            tmp_path, chunking_func=_registered_callback(monkeypatch, callback)
        )
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="failed-registered", process_options="C!")
            assert DocStatus(row["status"]) is DocStatus.FAILED
            assert "registered chunker failed" in row["error_msg"]
            assert _metadata(row)["custom_chunker"]["name"] == "acme"
        finally:
            await rag.finalize_storages()

    asyncio.run(run())


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


async def _mock_embedding(texts: list[str]) -> np.ndarray:
    return np.random.rand(len(texts), 32)


async def _mock_llm(prompt, **kwargs):
    return '{"name":"x","summary":"s","detail_description":"d"}'


_ROLE_FIELD_SUFFIXES = (
    ("_llm_model_func", "func"),
    ("_llm_model_kwargs", "kwargs"),
    ("_llm_model_max_async", "max_async"),
    ("_llm_timeout", "timeout"),
)


def _new_rag(tmp_path: Path, **kwargs) -> LightRAG:
    role_configs: dict[str, RoleLLMConfig] = {}
    for spec in ROLES:
        bucket = {}
        for suffix, target in _ROLE_FIELD_SUFFIXES:
            key = f"{spec.name}{suffix}"
            if key in kwargs:
                bucket[target] = kwargs.pop(key)
        if bucket:
            role_configs[spec.name] = RoleLLMConfig(**bucket)
    if role_configs:
        kwargs["role_llm_configs"] = role_configs

    return LightRAG(
        working_dir=str(tmp_path),
        workspace=f"custom-selector-{tmp_path.name}",
        llm_model_func=_mock_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=32,
            max_token_size=4096,
            func=_mock_embedding,
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        **kwargs,
    )


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _metadata(row: dict) -> dict:
    metadata = row.get("metadata")
    assert isinstance(metadata, dict)
    return metadata


async def _ingest(
    rag: LightRAG,
    *,
    doc_id: str,
    process_options: str,
    body: str = "Body for explicit custom chunking.",
    chunk_options: dict | None = None,
) -> dict:
    await rag.apipeline_enqueue_documents(
        body,
        ids=[doc_id],
        file_paths=[f"{doc_id}.txt"],
        track_id=f"track-{doc_id}",
        process_options=process_options,
        chunk_options=chunk_options,
    )
    await rag.apipeline_process_enqueue_documents()
    row = await rag.doc_status.get_by_id(doc_id)
    assert isinstance(row, dict)
    return row


def _force_blocks_path(monkeypatch, blocks_path: Path) -> None:
    """Inject a process-stage sidecar path without standing up a parser."""
    import lightrag.pipeline as pipeline_mod

    original = pipeline_mod._PipelineMixin.process_single_document

    async def _patched(self, *, doc_id, status_doc, parsed_data, ctx):
        parsed_data["blocks_path"] = str(blocks_path)
        return await original(
            self,
            doc_id=doc_id,
            status_doc=status_doc,
            parsed_data=parsed_data,
            ctx=ctx,
        )

    monkeypatch.setattr(
        pipeline_mod._PipelineMixin,
        "process_single_document",
        _patched,
    )


@pytest.mark.offline
def test_c_invokes_sync_custom_chunker_with_legacy_args_and_no_bypass_warning(
    tmp_path,
):
    captured: dict = {"calls": 0}

    def _custom(tokenizer, content, split_by, split_only, overlap, size):
        captured.update(
            {
                "calls": captured["calls"] + 1,
                "loop": asyncio.get_running_loop(),
                "content": content,
                "split_by": split_by,
                "split_only": split_only,
                "overlap": overlap,
                "size": size,
            }
        )
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def _run():
        rag = _new_rag(tmp_path, chunking_func=_custom)
        await rag.initialize_storages()
        handler = _ListHandler()
        logger = logging.getLogger("lightrag")
        logger.addHandler(handler)
        try:
            row = await _ingest(
                rag,
                doc_id="doc-custom-sync",
                process_options="C!",
                chunk_options={
                    "chunk_token_size": 1200,
                    "fixed_token": {
                        "chunk_token_size": 256,
                        "split_by_character": "\n",
                        "split_by_character_only": True,
                        "chunk_overlap_token_size": 7,
                    },
                },
            )
            full_doc = await rag.full_docs.get_by_id("doc-custom-sync")
        finally:
            logger.removeHandler(handler)
            await rag.finalize_storages()

        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert captured == {
            "calls": 1,
            "loop": asyncio.get_running_loop(),
            "content": "Body for explicit custom chunking.",
            "split_by": "\n",
            "split_only": True,
            "overlap": 7,
            "size": 256,
        }
        assert isinstance(full_doc, dict)
        assert full_doc["process_options"] == "C!"
        assert _metadata(row)["chunk_method"] == "custom_chunking_func"
        assert not any(
            "Custom chunking_func bypassed" in record.getMessage()
            for record in handler.records
        )

    asyncio.run(_run())


@pytest.mark.offline
def test_c_awaits_async_custom_chunker_on_the_event_loop(tmp_path):
    captured: dict = {"calls": 0}

    async def _custom(tokenizer, content, split_by, split_only, overlap, size):
        captured["calls"] += 1
        captured["loop"] = asyncio.get_running_loop()
        await asyncio.sleep(0)
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def _run():
        rag = _new_rag(tmp_path, chunking_func=_custom)
        await rag.initialize_storages()
        try:
            running_loop = asyncio.get_running_loop()
            row = await _ingest(
                rag,
                doc_id="doc-custom-async",
                process_options="C!",
            )
        finally:
            await rag.finalize_storages()

        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert captured == {"calls": 1, "loop": running_loop}
        assert _metadata(row)["chunk_method"] == "custom_chunking_func"

    asyncio.run(_run())


@pytest.mark.offline
def test_c_without_custom_chunker_warns_once_and_runs_exact_f_fallback(
    tmp_path, monkeypatch
):
    import lightrag.chunker as chunker_pkg
    import lightrag.sidecar as sidecar_mod

    fixed_calls: list[dict] = []
    backfill_calls: list[str] = []

    def _fixed(tokenizer, content, size, **kwargs):
        fixed_calls.append({"content": content, "size": size, **kwargs})
        return [
            {
                "tokens": len(content),
                "content": content,
                "chunk_order_index": 0,
                "_source_span": {"start": 0, "end": len(content)},
            }
        ]

    def _backfill(chunking_result, blocks_path):
        backfill_calls.append(blocks_path)

    monkeypatch.setattr(chunker_pkg, "chunking_by_fixed_token", _fixed)
    monkeypatch.setattr(sidecar_mod, "backfill_chunk_sidecars", _backfill)
    blocks_path = tmp_path / "fallback.blocks.jsonl"
    _force_blocks_path(monkeypatch, blocks_path)

    async def _run():
        rag = _new_rag(tmp_path)
        await rag.initialize_storages()
        handler = _ListHandler()
        logger = logging.getLogger("lightrag")
        logger.addHandler(handler)
        try:
            row = await _ingest(
                rag,
                doc_id="doc-custom-fallback",
                process_options="C!",
            )
        finally:
            logger.removeHandler(handler)
            await rag.finalize_storages()

        warnings = [
            record.getMessage()
            for record in handler.records
            if record.levelno == logging.WARNING
            and "Custom chunking_func unavailable for selector C" in record.getMessage()
        ]
        assert len(warnings) == 1
        assert "doc-custom-fallback" in warnings[0]
        assert len(fixed_calls) == 1
        assert fixed_calls[0]["_emit_source_span"] is True
        assert backfill_calls == [str(blocks_path)]
        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        method = _metadata(row)["chunk_method"]
        assert method == "custom_chunking_fallback_fixed_token"
        assert method != "fixed_token_fallback"

    asyncio.run(_run())


@pytest.mark.offline
def test_c_callback_failure_fails_document_without_fallback(tmp_path, monkeypatch):
    import lightrag.chunker as chunker_pkg

    fixed_calls = 0

    def _fixed(*args, **kwargs):
        nonlocal fixed_calls
        fixed_calls += 1
        return []

    def _custom(*args, **kwargs):
        raise RuntimeError("custom chunker exploded")

    monkeypatch.setattr(chunker_pkg, "chunking_by_fixed_token", _fixed)

    async def _run():
        rag = _new_rag(tmp_path, chunking_func=_custom)
        await rag.initialize_storages()
        try:
            row = await _ingest(
                rag,
                doc_id="doc-custom-failure",
                process_options="C!",
            )
        finally:
            await rag.finalize_storages()

        assert DocStatus(row["status"]) is DocStatus.FAILED
        assert "C custom chunking_func failed" in row["error_msg"]
        assert "custom chunker exploded" in row["error_msg"]
        assert fixed_calls == 0

    asyncio.run(_run())


@pytest.mark.offline
def test_c_combines_with_multimodal_flags_without_enabling_backfill(
    tmp_path, monkeypatch
):
    import lightrag.pipeline as pipeline_mod
    import lightrag.sidecar as sidecar_mod

    captured: dict = {"custom_calls": 0, "builder_options": None}

    def _custom(tokenizer, content, split_by, split_only, overlap, size):
        captured["custom_calls"] += 1
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    def _mm_builder(self, **kwargs):
        captured["builder_options"] = kwargs["process_options"]
        base = kwargs["base_order_index"]
        return [
            {
                "tokens": 1,
                "content": f"modality-{index}",
                "chunk_order_index": base + index,
            }
            for index in range(3)
        ]

    def _unexpected_backfill(*args, **kwargs):
        raise AssertionError("custom callback output must not be sidecar-backfilled")

    monkeypatch.setattr(
        pipeline_mod._PipelineMixin,
        "_build_mm_chunks_from_sidecars",
        _mm_builder,
    )
    monkeypatch.setattr(sidecar_mod, "backfill_chunk_sidecars", _unexpected_backfill)
    _force_blocks_path(monkeypatch, tmp_path / "multimodal.blocks.jsonl")

    async def _run():
        rag = _new_rag(tmp_path, chunking_func=_custom)
        await rag.initialize_storages()
        try:
            row = await _ingest(
                rag,
                doc_id="doc-custom-multimodal",
                process_options="Cite!",
            )
        finally:
            await rag.finalize_storages()

        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert captured == {"custom_calls": 1, "builder_options": "Cite!"}
        assert row["chunks_count"] == 4
        assert _metadata(row)["mm_chunks"] == 3
        assert _metadata(row)["chunk_method"] == "custom_chunking_func"

    asyncio.run(_run())


@pytest.mark.offline
def test_reprocess_persisted_c_after_callback_removal_uses_observable_fallback(
    tmp_path,
):
    custom_calls = 0

    def _custom(tokenizer, content, split_by, split_only, overlap, size):
        nonlocal custom_calls
        custom_calls += 1
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def _run():
        rag = _new_rag(tmp_path, chunking_func=_custom)
        await rag.initialize_storages()
        try:
            first = await _ingest(
                rag,
                doc_id="doc-custom-reprocess",
                process_options="C!",
            )
            assert _metadata(first)["chunk_method"] == "custom_chunking_func"

            persisted = await rag.full_docs.get_by_id("doc-custom-reprocess")
            assert isinstance(persisted, dict)
            assert persisted["process_options"] == "C!"

            rag.chunking_func = chunking_by_token_size
            pending = dict(first)
            pending["status"] = DocStatus.PENDING.value
            await rag.doc_status.upsert({"doc-custom-reprocess": pending})
            await rag.doc_status.index_done_callback()

            handler = _ListHandler()
            logger = logging.getLogger("lightrag")
            logger.addHandler(handler)
            try:
                await rag.apipeline_process_enqueue_documents()
            finally:
                logger.removeHandler(handler)

            second = await rag.doc_status.get_by_id("doc-custom-reprocess")
            assert isinstance(second, dict)
            warnings = [
                record.getMessage()
                for record in handler.records
                if "Custom chunking_func unavailable for selector C"
                in record.getMessage()
            ]
        finally:
            await rag.finalize_storages()

        assert custom_calls == 1
        assert DocStatus(second["status"]) is DocStatus.PROCESSED
        assert _metadata(second)["chunk_method"] == (
            "custom_chunking_fallback_fixed_token"
        )
        assert len(warnings) == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Document context: where it is built, and what absent values arrive as
# ---------------------------------------------------------------------------


def _context_recorder(seen: list):
    """A declared plugin implementation that records every context it sees."""

    def callback(tokenizer, content, *args, context=None):
        seen.append(context)
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    return callback


def _no_context_allowed(monkeypatch, built: list) -> None:
    """Fail the run if the pipeline constructs a ChunkingContext at all.

    Watching the constructor the pipeline actually calls is what pins a branch
    that must not build one; assuming it does not is not a test.
    """
    import lightrag.pipeline as pipeline_mod

    def _forbidden(**kwargs):
        built.append(kwargs)
        raise AssertionError(
            "a ChunkingContext was built for a branch that runs no user code"
        )

    monkeypatch.setattr(pipeline_mod, "ChunkingContext", _forbidden)


async def _ingest_with_persisted_row(
    rag: LightRAG,
    *,
    doc_id: str,
    process_options: str,
    row_extra: dict,
    body: str = "Body for explicit custom chunking.",
) -> dict:
    """Enqueue, rewrite the ``full_docs`` row, then process.

    ``apipeline_enqueue_documents`` has no ``sidecar_location`` parameter, and
    the chunker dispatch reads the persisted row, so a document modelling a
    parsed artifact has to have that row written before processing starts.
    """
    await rag.apipeline_enqueue_documents(
        body,
        ids=[doc_id],
        file_paths=[f"{doc_id}.txt"],
        track_id=f"track-{doc_id}",
        process_options=process_options,
    )
    persisted = await rag.full_docs.get_by_id(doc_id)
    assert isinstance(persisted, dict)
    await rag.full_docs.upsert({doc_id: {**persisted, **row_extra}})
    await rag.full_docs.index_done_callback()
    await rag.apipeline_process_enqueue_documents()
    row = await rag.doc_status.get_by_id(doc_id)
    assert isinstance(row, dict)
    return row


@pytest.mark.offline
@pytest.mark.parametrize(
    "persisted,expected_sidecar,expected_engine",
    [
        ({}, None, None),
        ({"sidecar_location": "unknown_source"}, None, None),
        (
            {"sidecar_location": "file:///tmp/doc.parsed/", "parse_engine": "docx"},
            "file:///tmp/doc.parsed/",
            "docx",
        ),
    ],
)
def test_context_reports_absent_persisted_values_as_none(
    tmp_path, monkeypatch, persisted, expected_sidecar, expected_engine
):
    """Absent, empty and the unknown-source sentinel all read as no value.

    Anything else is handed over verbatim: the context resolves nothing.
    """
    from lightrag.utils_pipeline import SIDECAR_LOCATION_UNKNOWN

    assert SIDECAR_LOCATION_UNKNOWN == "unknown_source"
    seen: list = []

    async def run():
        bound = _registered_callback(
            monkeypatch, _context_recorder(seen), accepts_context=True
        )
        rag = _new_rag(tmp_path, chunking_func=bound)
        await rag.initialize_storages()
        try:
            row = await _ingest_with_persisted_row(
                rag,
                doc_id="ctx-absent",
                process_options="C!",
                row_extra=persisted,
            )
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert len(seen) == 1
        assert seen[0].sidecar_location == expected_sidecar
        assert seen[0].parse_engine == expected_engine

    asyncio.run(run())


@pytest.mark.offline
def test_context_reports_the_persisted_format_and_engine_for_a_lightrag_doc(
    tmp_path, monkeypatch
):
    """A lightrag row reports its own format, and its engine verbatim.

    ``parse_engine`` is the persisted value, NOT the doc_status resolver's
    synthesized ``native`` / ``legacy``: that synthesis is an observability
    default, not a fact about the document.
    """
    from lightrag.constants import FULL_DOCS_FORMAT_LIGHTRAG
    from lightrag.utils_pipeline import make_lightrag_doc_content

    body = "Body for explicit custom chunking."
    seen: list = []

    async def run():
        bound = _registered_callback(
            monkeypatch, _context_recorder(seen), accepts_context=True
        )
        rag = _new_rag(tmp_path, chunking_func=bound)
        await rag.initialize_storages()
        try:
            row = await _ingest_with_persisted_row(
                rag,
                doc_id="ctx-lightrag",
                process_options="C!",
                body=body,
                row_extra={
                    "content": make_lightrag_doc_content(body),
                    "parse_format": FULL_DOCS_FORMAT_LIGHTRAG,
                    "parse_engine": "mineru",
                    "sidecar_location": "file:///tmp/ctx-lightrag.parsed/",
                },
            )
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert len(seen) == 1
        context = seen[0]
        assert context.parse_format == FULL_DOCS_FORMAT_LIGHTRAG
        assert context.parse_engine == "mineru"
        assert context.sidecar_location == "file:///tmp/ctx-lightrag.parsed/"
        assert _metadata(row)["parse_format"] == FULL_DOCS_FORMAT_LIGHTRAG
        assert _metadata(row)["parse_engine"] == "mineru"

    asyncio.run(run())


@pytest.mark.offline
@pytest.mark.parametrize("selector", ["F", "R", "V", "P"])
def test_explicit_builtin_selectors_build_no_context(tmp_path, monkeypatch, selector):
    """An explicit built-in runs no user code, so it constructs no context."""
    import lightrag.chunker as chunker_pkg

    built: list = []

    def builtin(tokenizer, content, *args, **kwargs):
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def async_builtin(*args, **kwargs):
        return builtin(*args, **kwargs)

    method = {
        "F": "chunking_by_fixed_token",
        "R": "chunking_by_recursive_character",
        "V": "chunking_by_semantic_vector",
        "P": "chunking_by_paragraph_semantic",
    }[selector]
    monkeypatch.setattr(
        chunker_pkg, method, async_builtin if selector == "V" else builtin
    )

    def unreachable(tokenizer, content, *args, context=None):
        pytest.fail("explicit built-in dispatched to the custom callback")

    async def run():
        bound = _registered_callback(monkeypatch, unreachable, accepts_context=True)
        rag = _new_rag(tmp_path, chunking_func=bound)
        _no_context_allowed(monkeypatch, built)
        await rag.initialize_storages()
        try:
            row = await _ingest(
                rag, doc_id="ctx-builtin", process_options=f"{selector}!"
            )
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert built == []

    asyncio.run(run())


@pytest.mark.offline
@pytest.mark.parametrize(
    "options,method",
    [
        ("C!", "custom_chunking_fallback_fixed_token"),
        ("!", "legacy_chunking_func"),
    ],
)
def test_builtin_default_callback_builds_no_context(
    tmp_path, monkeypatch, options, method
):
    """The C fallback and the no-selector built-in run no user code either."""
    built: list = []

    async def run():
        rag = _new_rag(tmp_path, chunking_func=chunking_by_token_size)
        _no_context_allowed(monkeypatch, built)
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="ctx-default", process_options=options)
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.PROCESSED
        assert _metadata(row)["chunk_method"] == method
        assert built == []

    asyncio.run(run())


@pytest.mark.offline
def test_reprocessing_a_persisted_c_under_a_new_declared_plugin_rebuilds_context(
    tmp_path, monkeypatch
):
    """The context follows the CURRENT configuration, never a persisted one.

    A document first chunked by an undeclared plugin and re-run under a
    declared one gets a context on the second attempt, built from its own
    persisted row, and the first callback is not called again.
    """
    from lightrag.utils_pipeline import doc_status_reset_metadata

    legacy_calls: list = []
    seen: list = []

    def legacy(tokenizer, content, split_by, split_only, overlap, size):
        legacy_calls.append(size)
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    async def run():
        rag = _new_rag(
            tmp_path,
            chunking_func=_registered_callback(
                monkeypatch, legacy, "acme", "1", accepts_context=False
            ),
        )
        await rag.initialize_storages()
        try:
            first = await _ingest(rag, doc_id="ctx-reprocess", process_options="C!")
            assert DocStatus(first["status"]) is DocStatus.PROCESSED
            assert len(legacy_calls) == 1

            rag.chunking_func = _registered_callback(
                monkeypatch,
                _context_recorder(seen),
                "acme",
                "2",
                accepts_context=True,
            )
            await rag.doc_status.upsert(
                {
                    "ctx-reprocess": dict(
                        first,
                        status=DocStatus.PENDING.value,
                        metadata=doc_status_reset_metadata(first),
                    )
                }
            )
            await rag.apipeline_process_enqueue_documents()
            second = await rag.doc_status.get_by_id("ctx-reprocess")
        finally:
            await rag.finalize_storages()

        assert DocStatus(second["status"]) is DocStatus.PROCESSED
        assert len(legacy_calls) == 1
        assert len(seen) == 1
        assert seen[0].doc_id == "ctx-reprocess"
        assert seen[0].process_options == "C!"
        assert seen[0].parse_format == "raw"
        assert _metadata(second)["custom_chunker"]["version"] == "2"

    asyncio.run(run())


@pytest.mark.offline
def test_c_context_build_failure_is_not_reported_as_a_callback_failure(
    tmp_path, monkeypatch
):
    """The context is built OUTSIDE the C try, so its failure keeps its own name.

    Wrapping the build in the same try would blame a callback that never ran
    for an error it did not raise.
    """
    import lightrag.pipeline as pipeline_mod

    calls: list = []

    def callback(tokenizer, content, *args, context=None):
        calls.append(context)
        return [{"tokens": len(content), "content": content, "chunk_order_index": 0}]

    def _exploding_context(**kwargs):
        raise RuntimeError("context build exploded")

    async def run():
        bound = _registered_callback(monkeypatch, callback, accepts_context=True)
        rag = _new_rag(tmp_path, chunking_func=bound)
        monkeypatch.setattr(pipeline_mod, "ChunkingContext", _exploding_context)
        await rag.initialize_storages()
        try:
            row = await _ingest(rag, doc_id="ctx-build-fail", process_options="C!")
        finally:
            await rag.finalize_storages()
        assert DocStatus(row["status"]) is DocStatus.FAILED
        assert "context build exploded" in row["error_msg"]
        assert "C custom chunking_func failed" not in row["error_msg"]
        assert calls == []

    asyncio.run(run())
