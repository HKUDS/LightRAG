"""End-to-end offline tests for the analyze_multimodal pipeline.

Covers the contract introduced by the LR2 multimodal rewrite:

1. Drawings route to the VLM role; tables/equations route to the EXTRACT
   role. ``VLM_PROCESS_ENABLE=False`` (or a missing VLM role) is a hard
   failure for image-enabled documents.
2. ``llm_analyze_result`` uses the new ``status / message / analyze_time``
   shape with modality-specific required fields
   (``name/type/description`` for images, ``name/description`` for tables,
   ``name/equation/description`` for equations).
3. Each VLM/EXTRACT call carries ``_priority=DEFAULT_MM_ANALYSIS_PRIORITY``
   and ``image_inputs`` (not legacy ``messages``).
4. Analysis cache ids are written back to the sidecar item's
   ``llm_cache_list`` so document deletion can clean them up.
5. Images smaller than ``VLM_MIN_IMAGE_PIXEL`` (32 px) and unsupported
   formats are pre-emptively flagged ``status="skipped"`` without an LLM
   call.
6. Invalid model JSON is a hard failure — the sidecar carries
   ``status="failure"`` and :class:`MultimodalAnalysisError` propagates.
"""

from __future__ import annotations

import base64
import asyncio
import json
import logging
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from lightrag import LightRAG, ROLES, RoleLLMConfig
from lightrag.exceptions import MultimodalAnalysisError, PipelineCancelledException
from lightrag.utils import (
    EmbeddingFunc,
    LLM_TRUNCATION_METADATA_KEY,
    Tokenizer,
)


pytestmark = pytest.mark.offline


def _png_bytes(width: int, height: int) -> bytes:
    """Build a minimal but parser-accepted PNG with the given dimensions."""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_payload = struct.pack(">II", width, height) + b"\x08\x06\x00\x00\x00"
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_payload).to_bytes(4, "big")
    ihdr = struct.pack(">I", len(ihdr_payload)) + b"IHDR" + ihdr_payload + ihdr_crc
    idat_raw = b"\x00" * (width * height * 4 + height)
    idat_compressed = zlib.compress(idat_raw)
    idat_crc = zlib.crc32(b"IDAT" + idat_compressed).to_bytes(4, "big")
    idat = (
        struct.pack(">I", len(idat_compressed)) + b"IDAT" + idat_compressed + idat_crc
    )
    iend = b"\x00\x00\x00\x00IEND\xaeB`\x82"
    return signature + ihdr + idat + iend


PNG_BYTES = _png_bytes(64, 64)
TINY_PNG_BYTES = _png_bytes(8, 8)
TINY_JPEG_BYTES = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8U"
    "HRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAAIAAgBAREA"
    "/8QAFAABAAAAAAAAAAAAAAAAAAAAB//EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8Af3//2Q=="
)


class _SimpleTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _mock_embedding(texts: list[str]) -> np.ndarray:
    return np.random.rand(len(texts), 8)


def _make_vlm_mock(call_log: list[dict]):
    async def vlm_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        return json.dumps(
            {
                "name": "fig-1",
                "type": "Chart",
                "description": "concise figure description",
            }
        )

    return vlm_func


def _make_extract_mock(call_log: list[dict]):
    async def extract_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        return json.dumps(
            {
                "name": "tbl-1",
                "description": "table summary",
            }
        )

    return extract_func


def _build_rag(
    tmp_path: Path,
    *,
    vlm_process_enable: bool = True,
    vlm_func=None,
    extract_func=None,
) -> LightRAG:
    role_configs = {}
    for spec in ROLES:
        if spec.name == "vlm" and vlm_func is not None:
            role_configs[spec.name] = RoleLLMConfig(func=vlm_func)
        elif spec.name == "extract" and extract_func is not None:
            role_configs[spec.name] = RoleLLMConfig(func=extract_func)
        else:
            role_configs[spec.name] = RoleLLMConfig()
    base_func = vlm_func or extract_func
    return LightRAG(
        working_dir=str(tmp_path),
        workspace=f"vlm-pipeline-{tmp_path.name}",
        llm_model_func=base_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=1024,
            func=_mock_embedding,
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        vlm_process_enable=vlm_process_enable,
        role_llm_configs=role_configs,
    )


def _write_sidecar_fixtures(tmp_path: Path) -> tuple[str, dict, Path]:
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()

    image_path = parsed_dir / "fig1.png"
    image_path.write_bytes(PNG_BYTES)

    blocks_path = parsed_dir / "doc.blocks.jsonl"
    blocks_path.write_text(
        json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
        encoding="utf-8",
    )

    sidecar_path = parsed_dir / "doc.drawings.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "drawings": {
                    "im-001": {
                        "caption": "Figure 1",
                        "path": str(image_path),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    parsed_data = {"blocks_path": str(blocks_path)}
    return "doc-1", parsed_data, sidecar_path


@pytest.mark.asyncio
async def test_vlm_process_enable_false_hard_fails_for_images(
    tmp_path, caplog, lightrag_caplog
):
    """With i opted-in but VLM disabled, analyze_multimodal must hard-fail
    the document rather than silently skipping."""
    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=False, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        with pytest.raises(MultimodalAnalysisError):
            await rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="i",
            )
        # VLM mock must not be invoked when the master switch is off.
        assert call_log == []
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        item = payload["drawings"]["im-001"]
        assert item["llm_analyze_result"]["status"] == "failure"
        assert "VLM" in item["llm_analyze_result"]["message"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_vlm_disabled_then_enabled_reprocesses_item(tmp_path):
    """After the first run hard-failed under VLM=disabled, flipping the
    switch must re-invoke the VLM and overwrite the persisted failure."""
    call_log: list[dict] = []
    vlm_func = _make_vlm_mock(call_log)

    rag_off = _build_rag(tmp_path, vlm_process_enable=False, vlm_func=vlm_func)
    await rag_off.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        with pytest.raises(MultimodalAnalysisError):
            await rag_off.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="i",
            )
        assert call_log == []
    finally:
        await rag_off.finalize_storages()

    rag_on = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag_on.initialize_storages()
    try:
        await rag_on.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["type"] == "Chart"
        assert result["description"] == "concise figure description"
        assert "analyze_time" in result
    finally:
        await rag_on.finalize_storages()


@pytest.mark.asyncio
async def test_vlm_call_carries_image_inputs(tmp_path):
    """Sanity check the call kwargs: image_inputs (not legacy `messages`)
    must be present.  The ``_priority`` argument is consumed by the role
    wrapper before reaching the raw model func, so it is not observable on
    the mock — see ``priority_limit_async_func_call`` in lightrag.utils."""
    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, _ = _write_sidecar_fixtures(tmp_path)
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1
        kwargs = call_log[0]["kwargs"]
        assert kwargs.get("stream") is False
        assert kwargs.get("image_inputs") is not None
        assert kwargs.get("response_format") == {"type": "json_object"}
        assert "messages" not in kwargs
        # _priority is consumed by the wrapper (see lightrag.utils
        # priority_limit_async_func_call); not observable on the raw mock.
        assert "_priority" not in kwargs
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_vlm_cache_hit_on_second_run(tmp_path):
    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)

        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1
        cache_file = (
            Path(rag.working_dir) / rag.workspace / "kv_store_llm_response_cache.json"
        )
        cache_blob = json.loads(cache_file.read_text(encoding="utf-8"))
        analysis_keys = [
            k for k in cache_blob.keys() if k.startswith("default:analysis:")
        ]
        assert len(analysis_keys) == 1
        cache_id = analysis_keys[0]
        entry = cache_blob[cache_id]
        original_prompt = entry["original_prompt"]
        assert "<vlm_images>" in original_prompt
        # Raw base64 must NOT be embedded in the audit block.
        raw_b64 = base64.b64encode(PNG_BYTES).decode("ascii")
        assert raw_b64 not in original_prompt

        # Cache id was written back to the sidecar item for delete-time cleanup.
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert cache_id in payload["drawings"]["im-001"]["llm_cache_list"]

        # Re-run: analyze_multimodal always recomputes for enabled modalities,
        # but the cache key matches so the VLM is not called again.
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_image_path_resolved_relative_to_sidecar_dir(tmp_path):
    """Sidecar paths are parsed_dir-relative; the pipeline must resolve
    them against the sidecar directory before falling back to skipped."""
    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()

        assets_dir = parsed_dir / "doc.blocks.assets"
        assets_dir.mkdir()
        (assets_dir / "image1.png").write_bytes(PNG_BYTES)

        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
            encoding="utf-8",
        )
        sidecar_path = parsed_dir / "doc.drawings.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "drawings": {
                        "im-001": {
                            "caption": "Figure 1",
                            "path": "doc.blocks.assets/image1.png",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        await rag.analyze_multimodal(
            doc_id="doc-1",
            file_path="fixture.pdf",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="i",
        )

        assert len(call_log) == 1
        assert call_log[0]["kwargs"].get("image_inputs") is not None

        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "success"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_unsupported_vector_format_writes_skipped(tmp_path):
    """WMF/EMF/SVG and other non-raster formats short-circuit to
    status=skipped without calling the VLM."""
    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()

        wmf_path = parsed_dir / "image1.wmf"
        wmf_path.write_bytes(b"WMF\x00fake-content-bytes")

        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
            encoding="utf-8",
        )
        sidecar_path = parsed_dir / "doc.drawings.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "drawings": {
                        "im-001": {
                            "caption": "vector diagram",
                            "path": str(wmf_path),
                            "format": "wmf",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        await rag.analyze_multimodal(
            doc_id="doc-1",
            file_path="fixture.docx",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="i",
        )

        assert call_log == []
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "skipped"
        assert "unsupported image format" in result["message"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extension", "metadata_segments"),
    # One ``dims[0] < min_image_pixel`` branch; the JPEG segment scan is
    # tests/llm/test_vlm_image_inputs.py::test_jpeg_dimensions_after_metadata.
    [("png", 0), ("jpg", 0)],
)
async def test_tiny_image_writes_skipped_without_vlm_call(
    tmp_path, extension, metadata_segments
):
    """Image smaller than VLM_MIN_IMAGE_PIXEL (32px) is decorative; skip
    without calling VLM."""
    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        img_path = parsed_dir / f"tiny.{extension}"
        image_bytes = TINY_PNG_BYTES if extension == "png" else TINY_JPEG_BYTES
        if metadata_segments:
            # Legal JPEG comments can put the frame header beyond the first 64 KiB.
            comment = b"\xff\xfe\xff\xff" + b"x" * 65533
            image_bytes = (
                image_bytes[:20] + comment * metadata_segments + image_bytes[20:]
            )
        img_path.write_bytes(image_bytes)

        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
            encoding="utf-8",
        )
        sidecar_path = parsed_dir / "doc.drawings.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "drawings": {
                        "im-001": {
                            "caption": "tiny icon",
                            "path": str(img_path),
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        await rag.analyze_multimodal(
            doc_id="doc-1",
            file_path="fixture.pdf",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="i",
        )
        assert call_log == []
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "skipped"
        assert "smaller than" in result["message"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_invalid_vlm_response_retries_once_then_succeeds(tmp_path):
    """A transient malformed VLM JSON response should be retried once in the
    item analysis layer, then persist the successful second response."""
    call_log: list[dict] = []

    async def vlm_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if len(call_log) == 1:
            return "not-json"
        return json.dumps(
            {
                "name": "retry-fig",
                "type": "Chart",
                "description": "valid after retry",
            }
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 2
        assert all(
            call["kwargs"].get("response_format") == {"type": "json_object"}
            for call in call_log
        )
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["name"] == "retry-fig"
        assert result["description"] == "valid after retry"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_malformed_cached_analysis_bypassed_and_overwritten(tmp_path):
    """A malformed analysis cache entry (e.g. persisted by an older version)
    is served on the first attempt, bypassed on the retry, and the fresh
    successful response overwrites the same cache key."""
    call_log: list[dict] = []

    async def vlm_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        name = "seed-fig" if len(call_log) == 1 else "fresh-fig"
        return json.dumps(
            {
                "name": name,
                "type": "Chart",
                "description": "concise figure description",
            }
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)

        # First run populates the analysis cache with a valid response.
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1

        # Corrupt the cache entry in place: same key, malformed body.
        # JsonKVStorage shares one in-process store per (namespace,
        # workspace), so go through the storage API rather than the file.
        await rag.llm_response_cache.index_done_callback()
        cache_file = (
            Path(rag.working_dir) / rag.workspace / "kv_store_llm_response_cache.json"
        )
        cache_blob = json.loads(cache_file.read_text(encoding="utf-8"))
        analysis_keys = [k for k in cache_blob if k.startswith("default:analysis:")]
        assert len(analysis_keys) == 1
        cache_key = analysis_keys[0]
        corrupted_entry = dict(cache_blob[cache_key])
        corrupted_entry["return"] = "not-json"
        await rag.llm_response_cache.upsert({cache_key: corrupted_entry})

        # Re-run: the first attempt consumes the malformed cache entry
        # without a model call; the retry bypasses the cache and calls the
        # VLM exactly once.
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 2
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["name"] == "fresh-fig"

        # The fresh response overwrote the malformed entry under the same key.
        overwritten = await rag.llm_response_cache.get_by_id(cache_key)
        assert overwritten is not None
        assert json.loads(overwritten["return"])["name"] == "fresh-fig"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_invalid_vlm_response_hard_fails(tmp_path):
    """Invalid model JSON propagates MultimodalAnalysisError and lands a
    status=failure marker after one retry so re-runs don't silently
    consume the failure."""
    call_log: list[dict] = []

    async def vlm_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        return "not-json"

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        with pytest.raises(MultimodalAnalysisError):
            await rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="i",
            )
        assert len(call_log) == 2
        await rag.llm_response_cache.index_done_callback()
        cache_file = (
            Path(rag.working_dir) / rag.workspace / "kv_store_llm_response_cache.json"
        )
        if cache_file.exists():
            cache_blob = json.loads(cache_file.read_text(encoding="utf-8"))
            analysis_keys = [
                k for k in cache_blob.keys() if k.startswith("default:analysis:")
            ]
            assert analysis_keys == [], (
                f"invalid VLM response was cached: {analysis_keys}"
            )
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        item = payload["drawings"]["im-001"]
        assert item["llm_analyze_result"]["status"] == "failure"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_response",
    [
        json.dumps({"description": "missing name"}),
        json.dumps(
            [
                {"name": "first", "description": "first result"},
                {"name": "second", "description": "second result"},
            ]
        ),
    ],
    ids=[
        "missing-required-field",
        "top-level-array",
    ],
)
async def test_table_extract_json_conformance_retry_succeeds(tmp_path, first_response):
    """Table analysis retries once for invalid JSON object conformance
    (missing required field, or any top-level array shape)."""
    extract_log: list[dict] = []
    vlm_log: list[dict] = []

    async def extract_func(prompt, **kwargs):
        extract_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if len(extract_log) == 1:
            return first_response
        return json.dumps(
            {
                "name": "retry-table",
                "description": "valid table summary",
            }
        )

    rag = _build_rag(
        tmp_path,
        vlm_process_enable=True,
        vlm_func=_make_vlm_mock(vlm_log),
        extract_func=extract_func,
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
            encoding="utf-8",
        )
        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {
                    "tables": {
                        "tb-001": {
                            "caption": "Table 1",
                            "format": "html",
                            "content": "<table><tr><td>A</td></tr></table>",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        await rag.analyze_multimodal(
            doc_id="doc-1",
            file_path="fixture.pdf",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="t",
        )
        assert vlm_log == []
        assert len(extract_log) == 2
        assert all(
            call["kwargs"].get("response_format") == {"type": "json_object"}
            for call in extract_log
        )
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        result = payload["tables"]["tb-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["name"] == "retry-table"
        assert result["description"] == "valid table summary"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_latex_escape_damage_repaired_before_sidecar_write(tmp_path):
    """Regression: a VLM that under-escapes LaTeX in its JSON response
    (``"\\frac"`` — valid JSON meaning form feed + ``rac``) must not leave
    control characters in the persisted ``llm_analyze_result``.
    ``_json_extract`` repairs the parsed values via
    ``repair_vlm_json_escape_damage`` so the sidecar carries the intact
    ``\\frac`` command."""
    call_log: list[dict] = []

    async def vlm_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        # Raw response text exactly as a sloppy model emits it: \frac
        # single-escaped (decodes to \x0c + "rac"), \times correctly
        # double-escaped — mirrors the mixed escaping observed in the wild.
        return (
            '{"name": "cost-formula", "type": "Chart", '
            '"description": "calls $\\frac{610 \\\\times 1000}{C}$ '
            'on $\\tau^2$ shown"}'
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["description"] == (
            "calls $\\frac{610 \\times 1000}{C}$ on $\\tau^2$ shown"
        )
        assert "\x0c" not in result["description"]
        assert "\t" not in result["description"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_table_routes_to_extract_role_not_vlm(tmp_path):
    """Per design §3.1 tables (and equations) must hit the EXTRACT role,
    not VLM. The mocks below assert exactly that."""
    extract_log: list[dict] = []
    vlm_log: list[dict] = []
    rag = _build_rag(
        tmp_path,
        vlm_process_enable=True,
        vlm_func=_make_vlm_mock(vlm_log),
        extract_func=_make_extract_mock(extract_log),
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        # The sidecar writer keeps Unicode separators inside a JSON string.
        blocks_path.write_text(
            json.dumps(
                {"type": "meta", "doc_id": "doc-1", "doc_title": "Sales\u2028Q1"},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {
                    "tables": {
                        "tb-001": {
                            "caption": "Table 1",
                            "format": "html",
                            "content": "<table><tr><td>A</td></tr></table>",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        await rag.analyze_multimodal(
            doc_id="doc-1",
            file_path="fixture.pdf",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="t",
        )
        assert vlm_log == []
        assert len(extract_log) == 1
        kwargs = extract_log[0]["kwargs"]
        assert kwargs.get("response_format") == {"type": "json_object"}
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        result = payload["tables"]["tb-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert "default:analysis:" in payload["tables"]["tb-001"]["llm_cache_list"][0]
    finally:
        await rag.finalize_storages()


def _write_equation_fixture(tmp_path: Path, latex: str) -> tuple[str, dict, Path]:
    """Write a minimal equation sidecar fixture and return (doc_id, parsed_data, path)."""
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    blocks_path = parsed_dir / "doc.blocks.jsonl"
    blocks_path.write_text(
        json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
        encoding="utf-8",
    )
    equations_path = parsed_dir / "doc.equations.json"
    equations_path.write_text(
        json.dumps(
            {
                "equations": {
                    "eq-001": {
                        "id": "eq-001",
                        "blockid": "blk-1",
                        "heading": "",
                        "parent_headings": [],
                        "format": "latex",
                        "content": latex,
                        "caption": "",
                        "footnotes": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return "doc-1", {"blocks_path": str(blocks_path)}, equations_path


@pytest.mark.asyncio
async def test_equation_omitted_field_falls_back_to_sidecar_latex(
    tmp_path, caplog, lightrag_caplog
):
    """Regression #3502: when the model omits the `equation` field entirely,
    the analysis must fall back to the sidecar's authoritative LaTeX instead
    of aborting the whole document — and must say so in the log, since the
    fallback silently trades the prompt-mandated normalization for source
    LaTeX and no conformance retry fires any more."""
    extract_log: list[dict] = []

    async def extract_func(prompt, **kwargs):
        extract_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        # Model returns valid name/description but omits `equation` entirely.
        return json.dumps(
            {
                "name": "sample-quantile",
                "description": "Defines the p-th sample quantile.",
            }
        )

    rag = _build_rag(
        tmp_path,
        vlm_process_enable=True,
        vlm_func=_make_vlm_mock([]),
        extract_func=extract_func,
    )
    await rag.initialize_storages()
    try:
        sidecar_latex = r"x_p = \left\{ \begin{array}{ll} x_{(k)} & \text{if } p = k \end{array} \right."
        doc_id, parsed_data, equations_path = _write_equation_fixture(
            tmp_path, sidecar_latex
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="lightrag"):
            await rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="e",
            )
        assert len(extract_log) == 1
        payload = json.loads(equations_path.read_text(encoding="utf-8"))
        result = payload["equations"]["eq-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["name"] == "sample-quantile"
        # The equation field must be recovered from the sidecar LaTeX.
        assert result["equation"] == sidecar_latex
        # Operators must be able to see that their model returns off-schema
        # JSON: the fallback is the only remaining signal (the JSON
        # conformance retry no longer fires for this response).
        assert [
            r
            for r in caplog.records
            if "equation/eq-001" in r.getMessage()
            and "unnormalized source LaTeX" in r.getMessage()
        ]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_equation_equ_alias_accepted(tmp_path, caplog, lightrag_caplog):
    """Regression #3502: when the model returns the equation under a
    semantically equivalent key such as `equ`, it must be accepted (and
    logged — an accepted alias shadows the sidecar's authoritative LaTeX)."""
    extract_log: list[dict] = []

    async def extract_func(prompt, **kwargs):
        extract_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        # Model returns the equation under the alias key `equ`.
        return json.dumps(
            {
                "name": "sample-quantile",
                "description": "Defines the p-th sample quantile.",
                "equ": r"x_p = x_{(k)}",
            }
        )

    rag = _build_rag(
        tmp_path,
        vlm_process_enable=True,
        vlm_func=_make_vlm_mock([]),
        extract_func=extract_func,
    )
    await rag.initialize_storages()
    try:
        sidecar_latex = r"x_p = \left\{ \begin{array}{ll} x_{(k)} \end{array} \right."
        doc_id, parsed_data, equations_path = _write_equation_fixture(
            tmp_path, sidecar_latex
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="lightrag"):
            await rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="e",
            )
        assert len(extract_log) == 1
        payload = json.loads(equations_path.read_text(encoding="utf-8"))
        result = payload["equations"]["eq-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        # The `equ` alias value is used (preferred over the sidecar fallback).
        assert result["equation"] == r"x_p = x_{(k)}"
        assert [
            r
            for r in caplog.records
            if "equation/eq-001" in r.getMessage()
            and "off-schema key 'equ'" in r.getMessage()
        ]
        # The sidecar fallback must NOT be reported when the alias supplied a
        # usable body.
        assert not [
            r for r in caplog.records if "unnormalized source LaTeX" in r.getMessage()
        ]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        # The prose-prefix shapes are tolerant_load_json_dict's, pinned in
        # test_tolerant_load_json_dict.py; this path needs one repairable case.
        '{"name": "fig-1", "type": "Chart", "description": "ok",}',
    ],
    ids=["trailing-comma"],
)
async def test_repairable_json_is_accepted_without_retry(tmp_path, response):
    """Repairable / prose-wrapped VLM JSON must not unnecessarily trigger a
    conformance retry — mirrors the extraction-side recovery contract in
    operate._process_json_extraction_result."""
    call_log: list[dict] = []

    async def vlm_func(prompt, **kwargs):
        call_log.append({"prompt": prompt, "kwargs": dict(kwargs)})
        return response

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        result = payload["drawings"]["im-001"]["llm_analyze_result"]
        assert result["status"] == "success"
        assert result["name"] == "fig-1"
        assert result["type"] == "Chart"
        assert result["description"] == "ok"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_analyze_worker_marks_doc_failed_on_multimodal_error(tmp_path):
    """When analyze_multimodal raises MultimodalAnalysisError, the worker
    must upsert DocStatus.FAILED with a diagnostic error_msg instead of
    letting the document stay stuck in ANALYZING."""
    import asyncio
    from dataclasses import asdict
    from lightrag.base import DocProcessingStatus, DocStatus
    from lightrag.pipeline import _BatchRunContext
    from lightrag.parser.registry import parser_specs_snapshot

    async def vlm_func(prompt, **kwargs):
        return ""

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id = "doc-fail-1"
        file_path = "demo.pdf"
        status_doc = DocProcessingStatus(
            content_summary="",
            content_length=0,
            file_path=file_path,
            status=DocStatus.PENDING,
            created_at="2026-05-14T00:00:00Z",
            updated_at="2026-05-14T00:00:00Z",
            track_id="t",
            content_hash="h",
        )
        await rag.doc_status.upsert({doc_id: asdict(status_doc)})

        async def _raise_mm_error(**_kwargs):
            from lightrag.exceptions import MultimodalAnalysisError

            raise MultimodalAnalysisError("forced failure for test")

        # Patch instance method so the worker's call site picks the mock.
        rag.analyze_multimodal = _raise_mm_error  # type: ignore[assignment]

        ctx = _BatchRunContext(
            pipeline_status={
                "latest_message": "",
                "history_messages": [],
                "cancellation_requested": False,
            },
            pipeline_status_lock=asyncio.Lock(),
            semaphore=asyncio.Semaphore(1),
            total_files=1,
            parse_queues={
                "native": asyncio.Queue(),
                "mineru": asyncio.Queue(),
                "docling": asyncio.Queue(),
            },
            parser_specs=parser_specs_snapshot(),
            q_analyze=asyncio.Queue(),
            q_process=asyncio.Queue(),
        )
        worker = asyncio.create_task(rag._analyze_worker(ctx))
        await ctx.q_analyze.put((doc_id, status_doc, {"content": "body"}))
        await ctx.q_analyze.join()
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass

        refreshed = await rag.doc_status.get_by_id(doc_id)
        # doc_status backends return either a dict or a dataclass-style obj.
        if not isinstance(refreshed, dict):
            refreshed = asdict(refreshed)
        assert refreshed["status"] == DocStatus.FAILED
        assert "forced failure for test" in (refreshed.get("error_msg") or "")
        # The worker must NOT advance to q_process when the analyze step
        # raises — otherwise process_single_document would run on a
        # half-baked document.
        assert ctx.q_process.empty()
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_analysis_cache_respects_disabled_flag(tmp_path):
    """When enable_llm_cache_for_entity_extract is False, analyze_multimodal
    must NOT persist the analysis response and MUST NOT attach a cache id
    to sidecar item.llm_cache_list — otherwise document deletion would try
    to clean up cache entries that were never written."""
    call_log: list[dict] = []
    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"vlm-pipeline-cache-{tmp_path.name}",
        llm_model_func=_make_vlm_mock(call_log),
        embedding_func=EmbeddingFunc(
            embedding_dim=8,
            max_token_size=1024,
            func=_mock_embedding,
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizerImpl()),
        vlm_process_enable=True,
        # Disable the analysis cache (same flag handle_cache uses for mode="default").
        enable_llm_cache_for_entity_extract=False,
        role_llm_configs={
            spec.name: (
                RoleLLMConfig(func=_make_vlm_mock(call_log))
                if spec.name == "vlm"
                else RoleLLMConfig()
            )
            for spec in ROLES
        },
    )
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        await rag.llm_response_cache.index_done_callback()
        cache_file = (
            Path(rag.working_dir) / rag.workspace / "kv_store_llm_response_cache.json"
        )
        if cache_file.exists():
            cache_blob = json.loads(cache_file.read_text(encoding="utf-8"))
            assert not any(
                k.startswith("default:analysis:") for k in cache_blob.keys()
            ), "analysis cache must not be written when the flag is off"
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        item = payload["drawings"]["im-001"]
        # Analysis still succeeded — only the cache side-effects are gated.
        assert item["llm_analyze_result"]["status"] == "success"
        # No cache id may be attached when nothing was written.
        assert item.get("llm_cache_list", []) == []
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_oversized_table_content_truncated_to_extract_budget(tmp_path):
    """A sidecar table whose ``content`` alone exceeds the EXTRACT input
    cap must be trimmed before reaching the LLM.  The captured prompt
    must (a) fit within ``DEFAULT_MAX_EXTRACT_INPUT_TOKENS``, (b) still
    wrap the trimmed body in a ``<table>`` tag, and (c) include the
    truncation marker so the LLM is told the body is incomplete.
    """
    from lightrag.constants import DEFAULT_MAX_EXTRACT_INPUT_TOKENS

    extract_log: list[dict] = []
    rag = _build_rag(
        tmp_path,
        vlm_process_enable=False,
        extract_func=_make_extract_mock(extract_log),
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-big"}) + "\n",
            encoding="utf-8",
        )

        # Build a JSON-format table whose total token count is well above
        # DEFAULT_MAX_EXTRACT_INPUT_TOKENS so the trim path must engage.
        # Each row is small; the row count is the lever.
        rows = [[f"r{i}c0", f"r{i}c1"] for i in range(8000)]
        big_table = '<table id="tb-big" format="json">' + json.dumps(rows) + "</table>"
        original_tokens = len(rag.tokenizer.encode(big_table))
        assert original_tokens > DEFAULT_MAX_EXTRACT_INPUT_TOKENS

        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {
                    "tables": {
                        "tb-big": {
                            "caption": "huge table",
                            "format": "json",
                            "content": big_table,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        await rag.analyze_multimodal(
            doc_id="doc-big",
            file_path="fixture.pdf",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="t",
        )
        assert len(extract_log) == 1
        sent_prompt = extract_log[0]["prompt"]
        prompt_tokens = len(rag.tokenizer.encode(sent_prompt))

        # Whole prompt fits within the EXTRACT input cap.
        assert prompt_tokens <= DEFAULT_MAX_EXTRACT_INPUT_TOKENS, (
            f"prompt of {prompt_tokens} tokens exceeds "
            f"{DEFAULT_MAX_EXTRACT_INPUT_TOKENS}"
        )

        # Truncation marker present, <table> tag still closed inside the
        # CONTENT section.
        assert (
            "<!-- content truncated from " in sent_prompt
            and "head preserved -->" in sent_prompt
        )
        # Head rows preserved, last rows dropped.
        assert "r0c0" in sent_prompt
        assert "r7999c0" not in sent_prompt

        # Analysis still succeeded — trimming is transparent to status.
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        assert payload["tables"]["tb-big"]["llm_analyze_result"]["status"] == "success"
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_max_extract_input_tokens_env_var_lowers_cap_and_logs_warning(
    tmp_path, caplog, lightrag_caplog, monkeypatch
):
    """``MAX_EXTRACT_INPUT_TOKENS`` env var overrides the compile-time
    default, and any truncation emits a WARNING-level log line so
    operators see when sidecar bodies are being cut for the EXTRACT call.
    """
    # Cap well below the default 20480 so a modest table triggers trimming,
    # but still comfortably above the ~3980-char prompt template frame so
    # `content_budget` stays positive.
    monkeypatch.setenv("MAX_EXTRACT_INPUT_TOKENS", "8000")

    extract_log: list[dict] = []
    rag = _build_rag(
        tmp_path,
        vlm_process_enable=False,
        extract_func=_make_extract_mock(extract_log),
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-mid"}) + "\n",
            encoding="utf-8",
        )

        # Table sized comfortably between the env cap (8000) and the
        # compile-time default (20480) — would NOT trim under the default,
        # MUST trim under the env override.
        rows = [[f"r{i}c0", f"r{i}c1"] for i in range(800)]
        mid_table = '<table id="tb-mid" format="json">' + json.dumps(rows) + "</table>"
        original_tokens = len(rag.tokenizer.encode(mid_table))
        assert 8000 < original_tokens < 20480

        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {
                    "tables": {
                        "tb-mid": {
                            "caption": "mid table",
                            "format": "json",
                            "content": mid_table,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING, logger="lightrag.pipeline"):
            await rag.analyze_multimodal(
                doc_id="doc-mid",
                file_path="fixture.pdf",
                parsed_data={"blocks_path": str(blocks_path)},
                process_options="t",
            )
        assert len(extract_log) == 1
        sent_prompt = extract_log[0]["prompt"]
        # Env cap honored.
        assert len(rag.tokenizer.encode(sent_prompt)) <= 8000
        assert "<!-- content truncated from " in sent_prompt

        # WARNING-level log line was emitted naming this item.
        warning_records = [
            r
            for r in caplog.records
            if r.levelname == "WARNING"
            and "[analyze_multimodal]" in r.getMessage()
            and "tb-mid" in r.getMessage()
            and "content trimmed" in r.getMessage()
        ]
        assert warning_records, (
            "expected a WARNING-level log line announcing content truncation"
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_extract_cap_below_prompt_frame_fails_item_without_llm_call(
    tmp_path, monkeypatch
):
    """When ``MAX_EXTRACT_INPUT_TOKENS`` sits below the prompt template's
    own ``frame_tokens + SAFETY_BUFFER``, ``content_budget`` goes
    non-positive — no content trim can bring the request under the cap
    because the frame itself overflows.  The pipeline must refuse to
    invoke the LLM and fail this item via :class:`MultimodalAnalysisError`,
    so the sidecar records ``status="failure"`` and operators get a clear
    actionable signal (raise the cap).  Guards the P1 regression where
    marker-replacement merely shrank ``content`` while leaving the
    over-cap frame intact."""
    # The table_analysis prompt frame is ~3980 chars; pick a cap small
    # enough that the frame alone overflows.
    monkeypatch.setenv("MAX_EXTRACT_INPUT_TOKENS", "1000")

    extract_log: list[dict] = []
    rag = _build_rag(
        tmp_path,
        vlm_process_enable=False,
        extract_func=_make_extract_mock(extract_log),
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-tight"}) + "\n",
            encoding="utf-8",
        )
        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {
                    "tables": {
                        "tb-tight": {
                            "format": "json",
                            "content": (
                                '<table id="tb-tight" format="json">[["A","B"]]</table>'
                            ),
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(MultimodalAnalysisError) as excinfo:
            await rag.analyze_multimodal(
                doc_id="doc-tight",
                file_path="fixture.pdf",
                parsed_data={"blocks_path": str(blocks_path)},
                process_options="t",
            )

        # Critical: the LLM mock must NOT have been invoked — we refused
        # to send an over-cap prompt rather than letting the provider
        # reject it with context_length_exceeded.
        assert extract_log == [], (
            f"EXTRACT must not be called when frame exceeds cap; "
            f"got {len(extract_log)} call(s)"
        )

        msg = str(excinfo.value)
        assert "table/tb-tight" in msg
        assert "MAX_EXTRACT_INPUT_TOKENS" in msg
        assert "1000" in msg

        # Sidecar records status=failure for the item, so operators can
        # spot it and re-run after raising the cap.
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        item = payload["tables"]["tb-tight"]
        assert item["llm_analyze_result"]["status"] == "failure"
        assert "MAX_EXTRACT_INPUT_TOKENS" in item["llm_analyze_result"]["message"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_content_budget_below_floor_fails_item_without_llm_call(
    tmp_path, monkeypatch
):
    """A *positive* content budget that still falls below
    ``MM_EXTRACT_CONTENT_MIN_TOKENS`` must fail the item without an LLM call.

    Distinct from the ``content_budget <= 0`` case: here the frame fits and
    some room remains, but too little to ground a useful analysis — trimming
    would hand the LLM a near-empty stub.  The cap (8000) sits comfortably
    above the ~4k-char template frame so ``content_budget`` (~3.7k) is
    positive, while the floor is raised to 7000 so that budget lands *below*
    it, isolating the new guard from the non-positive-budget path.
    """
    monkeypatch.setenv("MAX_EXTRACT_INPUT_TOKENS", "8000")
    monkeypatch.setenv("MM_EXTRACT_CONTENT_MIN_TOKENS", "7000")

    extract_log: list[dict] = []
    rag = _build_rag(
        tmp_path,
        vlm_process_enable=False,
        extract_func=_make_extract_mock(extract_log),
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-floor"}) + "\n",
            encoding="utf-8",
        )
        # Big enough that the full prompt exceeds the 8000 cap so the budget
        # path engages.
        rows = [[f"r{i}c0", f"r{i}c1"] for i in range(800)]
        big_table = (
            '<table id="tb-floor" format="json">' + json.dumps(rows) + "</table>"
        )
        assert len(rag.tokenizer.encode(big_table)) > 8000

        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {"tables": {"tb-floor": {"format": "json", "content": big_table}}}
            ),
            encoding="utf-8",
        )

        with pytest.raises(MultimodalAnalysisError) as excinfo:
            await rag.analyze_multimodal(
                doc_id="doc-floor",
                file_path="fixture.pdf",
                parsed_data={"blocks_path": str(blocks_path)},
                process_options="t",
            )

        # No LLM call — we refused to send a meaningless stub.
        assert extract_log == [], (
            f"EXTRACT must not be called when content budget is below the "
            f"floor; got {len(extract_log)} call(s)"
        )

        msg = str(excinfo.value)
        assert "table/tb-floor" in msg
        assert "content budget" in msg
        assert "7000" in msg  # the configured floor
        assert "MM_EXTRACT_CONTENT_MIN_TOKENS" in msg

        # Sidecar records status=failure so operators can re-run after
        # widening the budget.
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        item = payload["tables"]["tb-floor"]
        assert item["llm_analyze_result"]["status"] == "failure"
        assert "content budget" in item["llm_analyze_result"]["message"]
    finally:
        await rag.finalize_storages()


def test_structurally_starved_config_warns_once(caplog, lightrag_caplog):
    """``_warn_content_budget_structurally_starved`` emits a single WARNING
    per unique config, and stays silent for a comfortable config."""
    from lightrag.pipeline import _warn_content_budget_structurally_starved

    # SURROUNDING caps (2000+2000) + reserve alone overrun a 3000 cap → warn,
    # and only once despite repeated calls (lru_cache on the config tuple).
    _warn_content_budget_structurally_starved.cache_clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="lightrag"):
        for _ in range(3):
            _warn_content_budget_structurally_starved(
                max_extract=3000,
                leading_cap=2000,
                trailing_cap=2000,
                frame_reserve=256,
                content_min=100,
            )
    starved = [
        r
        for r in caplog.records
        if "leaves only" in r.getMessage()
        and "MAX_EXTRACT_INPUT_TOKENS=3000" in r.getMessage()
    ]
    assert len(starved) == 1, "must fire exactly once despite repeats"

    # A comfortable cap leaves ample room → no warning at all.
    _warn_content_budget_structurally_starved.cache_clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="lightrag"):
        _warn_content_budget_structurally_starved(
            max_extract=20480,
            leading_cap=2000,
            trailing_cap=2000,
            frame_reserve=256,
            content_min=100,
        )
    assert not [r for r in caplog.records if "leaves only" in r.getMessage()]


@pytest.mark.asyncio
async def test_cap_disabled_skips_starvation_warning_and_analyzes(
    tmp_path, caplog, lightrag_caplog, monkeypatch
):
    """``MAX_EXTRACT_INPUT_TOKENS=0`` opts out of the input cap: enforcement is
    bypassed, so the structural-starvation warning must NOT fire (it would be
    false — no item can fail) and analysis proceeds uncapped.

    With the default SURROUNDING caps (2000 + 2000) the config would look
    "starved" (static room < floor); the guard hinges on the cap being
    disabled, not on the caps looking healthy.
    """
    monkeypatch.setenv("MAX_EXTRACT_INPUT_TOKENS", "0")

    extract_log: list[dict] = []
    rag = _build_rag(
        tmp_path,
        vlm_process_enable=False,
        extract_func=_make_extract_mock(extract_log),
    )
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-uncapped"}) + "\n",
            encoding="utf-8",
        )
        table = '<table id="tb-uncapped" format="json">[["A","B"],["c","d"]]</table>'
        tables_path = parsed_dir / "doc.tables.json"
        tables_path.write_text(
            json.dumps(
                {"tables": {"tb-uncapped": {"format": "json", "content": table}}}
            ),
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING, logger="lightrag"):
            await rag.analyze_multimodal(
                doc_id="doc-uncapped",
                file_path="fixture.pdf",
                parsed_data={"blocks_path": str(blocks_path)},
                process_options="t",
            )

        # No false starvation warning for the disabled cap.
        assert not [r for r in caplog.records if "leaves only" in r.getMessage()], (
            "starvation warning must not fire when the cap is disabled"
        )

        # Analysis proceeds uncapped: the LLM was called and the item succeeded.
        assert len(extract_log) == 1
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        item = payload["tables"]["tb-uncapped"]
        assert item["llm_analyze_result"]["status"] == "success"
    finally:
        await rag.finalize_storages()


# ---------------------------------------------------------------------------
# Table content-format declaration (prompt tells the LLM html vs json).
# ---------------------------------------------------------------------------


def test_table_content_format_label_html_and_json():
    from lightrag.prompt_multimodal import table_content_format_label

    html_label = table_content_format_label("html")
    assert "HTML" in html_label
    assert "rowspan" in html_label and "colspan" in html_label
    assert "<thead>" in html_label

    json_label = table_content_format_label("JSON")  # case-insensitive
    assert "JSON" in json_label
    assert "2-D" in json_label and "row" in json_label


@pytest.mark.parametrize("bad", [None, "csv"])  # one KeyError branch
def test_table_content_format_label_rejects_unknown(bad):
    from lightrag.prompt_multimodal import table_content_format_label

    with pytest.raises(ValueError):
        table_content_format_label(bad)


async def _capture_table_prompt(tmp_path, *, fmt, content):
    """Run analyze_multimodal on a single table item and return the rendered
    EXTRACT prompt captured by the mock."""
    extract_log: list[dict] = []
    rag = _build_rag(tmp_path, extract_func=_make_extract_mock(extract_log))
    await rag.initialize_storages()
    try:
        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        blocks_path = parsed_dir / "doc.blocks.jsonl"
        blocks_path.write_text(
            json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
            encoding="utf-8",
        )
        item: dict = {"caption": "Table 1", "content": content}
        if fmt is not None:
            item["format"] = fmt
        (parsed_dir / "doc.tables.json").write_text(
            json.dumps({"tables": {"tb-001": item}}),
            encoding="utf-8",
        )
        await rag.analyze_multimodal(
            doc_id="doc-1",
            file_path="fixture.pdf",
            parsed_data={"blocks_path": str(blocks_path)},
            process_options="t",
        )
        return extract_log
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_table_prompt_declares_html_format(tmp_path):
    """The EXTRACT prompt for an HTML table must state it is HTML."""
    extract_log = await _capture_table_prompt(
        tmp_path,
        fmt="html",
        content="<table><tr><td>A</td></tr></table>",
    )
    assert len(extract_log) == 1
    prompt = extract_log[0]["prompt"]
    assert "in HTML format —" in prompt
    assert "rowspan/colspan" in prompt


@pytest.mark.asyncio
async def test_table_prompt_declares_json_format(tmp_path):
    """The EXTRACT prompt for a JSON table must state it is JSON."""
    extract_log = await _capture_table_prompt(
        tmp_path,
        fmt="json",
        content='[["A","B"],["1","2"]]',
    )
    assert len(extract_log) == 1
    prompt = extract_log[0]["prompt"]
    assert "in JSON format —" in prompt
    assert "2-D array" in prompt


@pytest.mark.asyncio
async def test_table_missing_format_hard_fails(tmp_path):
    """A table item without a valid ``format`` is a corrupt sidecar — the
    worker must raise MultimodalAnalysisError, not guess the format."""
    with pytest.raises(MultimodalAnalysisError) as excinfo:
        await _capture_table_prompt(
            tmp_path,
            fmt=None,
            content="<table><tr><td>A</td></tr></table>",
        )
    assert "tb-001" in str(excinfo.value)


@pytest.mark.asyncio
async def test_truncated_vlm_response_not_cached_and_recomputed(tmp_path):
    """A token-limit-truncated VLM analysis is used but never cached.

    Even when the truncated payload still parses as valid analysis JSON, the
    cache write must be skipped (no entry, no ``llm_cache_list`` write-back)
    so a later run re-invokes the VLM instead of replaying the partial result.
    """
    from lightrag.utils import TruncatedResponse

    call_log: list[int] = []

    async def truncated_vlm(prompt, **kwargs):
        call_log.append(1)
        return TruncatedResponse(
            json.dumps(
                {
                    "name": "fig-1",
                    "type": "Chart",
                    "description": "partial but parseable description",
                }
            )
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=truncated_vlm)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)

        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 1

        # The salvaged partial analysis is still used for this run...
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        item = payload["drawings"]["im-001"]
        assert item["llm_analyze_result"]["status"] == "success"
        # ...but no cache entry exists and no cache id was written back.
        assert not item.get("llm_cache_list")
        cache_file = (
            Path(rag.working_dir) / rag.workspace / "kv_store_llm_response_cache.json"
        )
        if cache_file.exists():
            cache_blob = json.loads(cache_file.read_text(encoding="utf-8"))
            assert not [
                k for k in cache_blob.keys() if k.startswith("default:analysis:")
            ]

        # Re-run: no cache hit, so the VLM must be invoked again.
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert len(call_log) == 2
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_truncated_analysis_is_recorded_on_the_handoff_dict(tmp_path):
    """Codex review (PR #3607): an accepted-but-truncated analysis feeds a
    partial description into KG extraction, so it must reach the document's
    durable metadata — not just the server log. The analyze stage records it
    on the hand-off dict; the process stage merges it at the terminal write
    (a doc_status stamp here would die at the PROCESSING transition, the key
    being per-attempt rather than carried over)."""
    from lightrag.utils import TruncatedResponse

    async def truncated_vlm(prompt, **kwargs):
        return TruncatedResponse(
            json.dumps(
                {
                    "name": "fig-1",
                    "type": "Chart",
                    "description": "partial but parseable description",
                }
            )
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=truncated_vlm)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, _sidecar_path = _write_sidecar_fixtures(tmp_path)

        analyzed = await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )

        summary = analyzed.get("llm_truncation")
        assert summary is not None, (
            "an accepted truncated analysis left no record on the hand-off dict"
        )
        assert summary["stages"] == {"multimodal": 1}
        assert summary["samples"] == ["drawings/im-001"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_truncation_is_recorded_even_with_the_analysis_cache_disabled(
    tmp_path, monkeypatch
):
    """The old marker check lived inside the cache-write guard, so with
    enable_llm_cache_for_entity_extract off it never ran at all — the same
    gap issue #3601 point 3 describes for extraction."""
    from lightrag.utils import TruncatedResponse

    async def truncated_vlm(prompt, **kwargs):
        return TruncatedResponse(
            json.dumps({"name": "f", "type": "Chart", "description": "partial"})
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=truncated_vlm)
    rag.enable_llm_cache_for_entity_extract = False
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, _sidecar_path = _write_sidecar_fixtures(tmp_path)

        analyzed = await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )

        assert analyzed.get("llm_truncation") is not None
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_clean_analysis_leaves_no_truncation_record(tmp_path):
    async def clean_vlm(prompt, **kwargs):
        return json.dumps({"name": "fig-1", "type": "Chart", "description": "complete"})

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=clean_vlm)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, _sidecar_path = _write_sidecar_fixtures(tmp_path)

        analyzed = await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )

        assert "llm_truncation" not in analyzed
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_fail_fast_exit_still_hands_over_the_truncation_record(tmp_path):
    """Codex review (PR #3607): sidecar groups run sequentially, so a drawing
    whose truncated analysis was accepted (and written to the sidecar) can be
    followed by a failing table whose fail-fast raise used to skip the
    success-only hand-off — the recorded event never left the stage. The
    hand-off must happen on every exit."""
    from lightrag.utils import TruncatedResponse

    async def truncated_vlm(prompt, **kwargs):
        return TruncatedResponse(
            json.dumps(
                {
                    "name": "fig-1",
                    "type": "Chart",
                    "description": "partial but parseable description",
                }
            )
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=truncated_vlm)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        # A table with no ``format`` hard-fails deterministically (no LLM
        # call), AFTER the drawings group has fully completed.
        (sidecar_path.parent / "doc.tables.json").write_text(
            json.dumps(
                {
                    "tables": {
                        "tb-001": {
                            "caption": "Table 1",
                            "content": "<table><tr><td>A</td></tr></table>",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(MultimodalAnalysisError):
            await rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="it",
            )

        summary = parsed_data.get("llm_truncation")
        assert summary is not None, (
            "the fail-fast exit dropped the accepted truncated analysis: its "
            "partial result is in the sidecar but the record never left the "
            "analyze stage"
        )
        assert summary["stages"] == {"multimodal": 1}
        assert summary["samples"] == ["drawings/im-001"]
        # The accepted partial analysis really did persist.
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert payload["drawings"]["im-001"]["llm_analyze_result"]["status"] == (
            "success"
        )
    finally:
        await rag.finalize_storages()


async def test_external_cancellation_cancels_the_running_item_tasks(tmp_path):
    """The analyze stage fans its items out as tasks and waits on them with
    ``asyncio.wait``, which never cancels what it waits on. Cancelling the
    stage from outside (server shutdown) therefore used to leave the item
    tasks running: the VLM call carried on for a document already abandoned.
    The stage must cancel them, and wait for them, before it unwinds."""
    entered = asyncio.Event()
    release = asyncio.Event()
    outcome = {"cancelled": 0, "finished": 0}

    async def parked_vlm(prompt, **kwargs):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            outcome["cancelled"] += 1
            raise
        outcome["finished"] += 1
        return json.dumps(
            {"name": "fig-1", "type": "Chart", "description": "late description"}
        )

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=parked_vlm)
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, _ = _write_sidecar_fixtures(tmp_path)
        analyze = asyncio.create_task(
            rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="i",
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        analyze.cancel()
        with pytest.raises(asyncio.CancelledError):
            await analyze

        # Already true when analyze_multimodal returns: nothing is left behind.
        assert outcome == {"cancelled": 1, "finished": 0}
        # An item task still running would finish its VLM call now.
        release.set()
        await asyncio.sleep(0.05)
        assert outcome == {"cancelled": 1, "finished": 0}
    finally:
        release.set()
        await rag.finalize_storages()


def _make_worker_ctx():
    import asyncio
    from lightrag.pipeline import _BatchRunContext
    from lightrag.parser.registry import parser_specs_snapshot

    return _BatchRunContext(
        pipeline_status={
            "latest_message": "",
            "history_messages": [],
            "cancellation_requested": False,
        },
        pipeline_status_lock=asyncio.Lock(),
        semaphore=asyncio.Semaphore(1),
        total_files=1,
        parse_queues={
            "native": asyncio.Queue(),
            "mineru": asyncio.Queue(),
            "docling": asyncio.Queue(),
        },
        parser_specs=parser_specs_snapshot(),
        q_analyze=asyncio.Queue(),
        q_process=asyncio.Queue(),
    )


async def _run_analyze_worker_once(rag, ctx, doc_id, status_doc):
    import asyncio

    worker = asyncio.create_task(rag._analyze_worker(ctx))
    await ctx.q_analyze.put((doc_id, status_doc, {"content": "body"}))
    await ctx.q_analyze.join()
    worker.cancel()
    try:
        await worker
    except asyncio.CancelledError:
        pass


def _pending_status_doc(file_path: str):
    from lightrag.base import DocProcessingStatus, DocStatus

    return DocProcessingStatus(
        content_summary="",
        content_length=0,
        file_path=file_path,
        status=DocStatus.PENDING,
        created_at="2026-05-14T00:00:00Z",
        updated_at="2026-05-14T00:00:00Z",
        track_id="t",
        content_hash="h",
    )


@pytest.mark.parametrize(
    "raise_exc",
    [
        MultimodalAnalysisError("forced failure for test"),
        PipelineCancelledException("cancelled mid-VLM for test"),
    ],
    ids=["fail-fast", "cancelled"],
)
@pytest.mark.asyncio
async def test_analyze_worker_stamps_truncation_on_the_failed_row(tmp_path, raise_exc):
    """Codex review (PR #3607): a document that fails (or is cancelled) at
    the analyze stage never reaches the process stage's terminal writes, so
    the analyze worker's own FAILED transition must stamp the handed-over
    truncation record — otherwise an accepted truncated analysis whose
    partial result is already in the sidecar leaves no durable trace."""
    from dataclasses import asdict
    from lightrag.base import DocStatus

    async def vlm_func(prompt, **kwargs):
        return ""

    rag = _build_rag(tmp_path, vlm_process_enable=True, vlm_func=vlm_func)
    await rag.initialize_storages()
    try:
        doc_id = "doc-fail-trunc-1"
        status_doc = _pending_status_doc("demo.pdf")
        await rag.doc_status.upsert({doc_id: asdict(status_doc)})

        handed_over = {
            "events": 1,
            "affected": 1,
            "stages": {"multimodal": 1},
            "samples": ["drawings/im-001"],
        }

        async def _record_then_raise(**kwargs):
            # What analyze_multimodal's every-exit finally does: the record
            # is on the hand-off dict by the time the exception escapes.
            kwargs["parsed_data"]["llm_truncation"] = dict(handed_over)
            raise raise_exc

        rag.analyze_multimodal = _record_then_raise  # type: ignore[assignment]

        ctx = _make_worker_ctx()
        await _run_analyze_worker_once(rag, ctx, doc_id, status_doc)

        refreshed = await rag.doc_status.get_by_id(doc_id)
        if not isinstance(refreshed, dict):
            refreshed = asdict(refreshed)
        assert refreshed["status"] == DocStatus.FAILED
        record = (refreshed.get("metadata") or {}).get(LLM_TRUNCATION_METADATA_KEY)
        assert record == handed_over, (
            "the analyze-stage FAILED transition dropped the truncation "
            "record handed over by analyze_multimodal"
        )
        assert ctx.q_process.empty()
    finally:
        await rag.finalize_storages()


class _FakeCacheBackendError(RuntimeError):
    """Stand-in for a storage-backend failure raised by a multimodal cache
    read or by the ``full_docs`` read of the modality opt-ins — e.g. redis-py
    ``MaxConnectionsError`` surfacing through a retry wrapper. Deliberately
    NOT a :class:`MultimodalAnalysisError`, so it exercises the fail-fast
    pass's wrapping of an unexpected item error rather than the existing
    hard-failure contract for model-contract violations."""


async def _explode_on_cache_read(*_args, **_kwargs):
    raise _FakeCacheBackendError(
        "Too many connections against the LLM response cache backend"
    )


async def _explode_on_options_read(*_args, **_kwargs):
    raise _FakeCacheBackendError("Too many connections against the full_docs backend")


@pytest.mark.parametrize(
    ("failing_read", "expected_in_error"),
    [
        ("cache", ("drawings/im-001", "_FakeCacheBackendError")),
        ("process_options", ()),
    ],
)
@pytest.mark.asyncio
async def test_analyze_worker_fails_document_with_original_backend_error(
    tmp_path, monkeypatch, failing_read, expected_in_error
):
    """End-to-end worker view of the same defect: the document must be failed
    with the *original* backend error and must not be handed to the process
    stage, rather than advancing to extraction and reporting a cancelled
    sibling.

    ``process_options``: the full_docs read of the modality opt-ins failing
    used to read as "no options", so analysis was skipped and the document
    went on to be indexed without its images."""
    import asyncio
    from dataclasses import asdict

    import lightrag.pipeline as pipeline_mod
    from lightrag.base import DocProcessingStatus, DocStatus
    from lightrag.pipeline import _BatchRunContext
    from lightrag.parser.registry import parser_specs_snapshot

    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        doc_id = "doc-cache-fail-1"
        _, parsed_data, _sidecar_path = _write_sidecar_fixtures(tmp_path)
        file_path = "demo.pdf"
        status_doc = DocProcessingStatus(
            content_summary="",
            content_length=0,
            file_path=file_path,
            status=DocStatus.PENDING,
            created_at="2026-05-14T00:00:00Z",
            updated_at="2026-05-14T00:00:00Z",
            track_id="t",
            content_hash="h",
        )
        await rag.doc_status.upsert({doc_id: asdict(status_doc)})
        # analyze_multimodal reads the per-document modality opt-ins from
        # full_docs when the caller passes no explicit process_options — the
        # parse worker is what normally writes this record.
        await rag.full_docs.upsert(
            {doc_id: {"content": "body", "process_options": "i"}}
        )

        if failing_read == "cache":
            monkeypatch.setattr(pipeline_mod, "handle_cache", _explode_on_cache_read)
        else:
            monkeypatch.setattr(rag.full_docs, "get_by_id", _explode_on_options_read)

        ctx = _BatchRunContext(
            pipeline_status={
                "latest_message": "",
                "history_messages": [],
                "cancellation_requested": False,
            },
            pipeline_status_lock=asyncio.Lock(),
            semaphore=asyncio.Semaphore(1),
            total_files=1,
            parse_queues={
                "native": asyncio.Queue(),
                "mineru": asyncio.Queue(),
                "docling": asyncio.Queue(),
            },
            parser_specs=parser_specs_snapshot(),
            q_analyze=asyncio.Queue(),
            q_process=asyncio.Queue(),
        )
        worker = asyncio.create_task(rag._analyze_worker(ctx))
        await ctx.q_analyze.put((doc_id, status_doc, dict(parsed_data)))
        await ctx.q_analyze.join()
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass

        refreshed = await rag.doc_status.get_by_id(doc_id)
        if not isinstance(refreshed, dict):
            refreshed = asdict(refreshed)
        assert refreshed["status"] == DocStatus.FAILED
        error_msg = refreshed.get("error_msg") or ""
        assert "Too many connections" in error_msg, (
            f"the analyze-stage FAILED transition lost the original backend "
            f"error; error_msg={error_msg!r}"
        )
        # The worker logs no traceback, so error_msg is all an operator gets:
        # it must name the failing item and the exception type, not only the
        # bare message (a tenacity RetryError or a KeyError says almost
        # nothing on its own).
        for fragment in expected_in_error:
            assert fragment in error_msg, error_msg
        assert "cancelled" not in error_msg.lower(), (
            "the reported error still names a cancelled sibling instead of "
            "the backend failure that actually occurred"
        )
        assert ctx.q_process.empty()
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_generic_cache_failure_among_siblings_records_origin(
    tmp_path, monkeypatch
):
    """A generic cache-read failure, with one sibling already done and one
    still blocked, must fail the document with the ORIGINATING error.

    Ported from #4244. The other read-failure tests either use a single-item
    fixture or stop at ``analyze_multimodal``, and the multi-item fail-fast
    test in ``test_pipeline_cancellation.py`` raises
    ``MultimodalAnalysisError`` itself -- so the wrapping of an unexpected
    item error had never been exercised through the worker alongside a
    completed result and a blocked sibling, which is the shape #4243 reports.

    Ordering note: ``handle_cache`` receives no item identifier, so the three
    behaviours are assigned by call order rather than by item id. The
    assertions below therefore check the *set* of outcomes, never which item
    got which role.
    """
    import asyncio
    from dataclasses import asdict

    import lightrag.pipeline as pipeline_mod
    from lightrag.base import DocProcessingStatus, DocStatus
    from lightrag.pipeline import _BatchRunContext
    from lightrag.parser.registry import parser_specs_snapshot

    # Three drawings so the fail-fast loop has something to cancel.
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    for letter in ("A", "B", "C"):
        (parsed_dir / f"im-{letter}.png").write_bytes(PNG_BYTES)
    blocks_path = parsed_dir / "doc.blocks.jsonl"
    blocks_path.write_text(
        json.dumps({"type": "meta", "doc_id": "doc-1"}) + "\n",
        encoding="utf-8",
    )
    sidecar_path = parsed_dir / "doc.drawings.json"
    sidecar_path.write_text(
        json.dumps(
            {
                "drawings": {
                    f"im-{letter}": {
                        "caption": letter,
                        "path": str(parsed_dir / f"im-{letter}.png"),
                    }
                    for letter in ("A", "B", "C")
                }
            }
        ),
        encoding="utf-8",
    )
    parsed_data = {"blocks_path": str(blocks_path)}

    call_count = {"n": 0}
    call_lock = asyncio.Lock()
    # How long the failing read waits for the two preconditions before giving
    # up. Generous on purpose: this is a deadlock guard, not a synchronisation
    # mechanism -- the ordering itself is enforced by the events, not by time.
    precondition_timeout = 5.0
    release_blocked = asyncio.Event()
    successful_done = asyncio.Event()
    blocked_entered = asyncio.Event()
    blocked_exited = asyncio.Event()
    blocked_completed = asyncio.Event()

    async def _ordered_cache_read(*_args, **_kwargs):
        """Call 1 misses and lets its item finish; call 2 fails for a backend
        reason (an unexpected, non-model error); call 3 blocks until
        cancellation."""
        async with call_lock:
            call_count["n"] += 1
            seq = call_count["n"]
        if seq == 1:
            return None
        if seq == 2:
            # Wait for both preconditions rather than sleeping: the document
            # must contain a completed sibling AND a still-blocked one when the
            # failure lands. Ordering is enforced here, not by a clock, so the
            # test cannot flake on a slow machine nor pass on a fast one.
            await asyncio.wait_for(blocked_entered.wait(), timeout=precondition_timeout)
            await asyncio.wait_for(successful_done.wait(), timeout=precondition_timeout)
            raise _FakeCacheBackendError(
                "Too many connections against the LLM response cache backend"
            )
        # blocked_entered: the sibling is now inside its read and cannot finish.
        # blocked_exited: it left this frame, whether by completion or by the
        # cancellation under test -- which is what makes teardown observable.
        # blocked_completed: normal completion only, and the test asserts it is
        # NOT set, so a `finally` here would invert the assertion.
        blocked_entered.set()
        try:
            await release_blocked.wait()
            blocked_completed.set()
        finally:
            blocked_exited.set()

    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )

    # The successful item's task is finished once its cache write returns --
    # that is the last awaited storage call before it hands back its result.
    # Signalling from the VLM call instead would fire while the item was still
    # working, and fail-fast would cancel it before it recorded a success.
    _real_save_to_cache = pipeline_mod.save_to_cache
    write_count = {"n": 0}

    async def _save_tracking_completion(*args, **kwargs):
        result = await _real_save_to_cache(*args, **kwargs)
        write_count["n"] += 1
        if write_count["n"] == 1:
            successful_done.set()
        return result

    await rag.initialize_storages()
    try:
        doc_id = "doc-mixed-siblings-1"
        file_path = "demo.pdf"
        status_doc = DocProcessingStatus(
            content_summary="",
            content_length=0,
            file_path=file_path,
            status=DocStatus.PENDING,
            created_at="2026-05-14T00:00:00Z",
            updated_at="2026-05-14T00:00:00Z",
            track_id="t",
            content_hash="h",
        )
        await rag.doc_status.upsert({doc_id: asdict(status_doc)})
        await rag.full_docs.upsert(
            {doc_id: {"content": "body", "process_options": "i"}}
        )

        monkeypatch.setattr(pipeline_mod, "handle_cache", _ordered_cache_read)
        monkeypatch.setattr(pipeline_mod, "save_to_cache", _save_tracking_completion)

        ctx = _BatchRunContext(
            pipeline_status={
                "latest_message": "",
                "history_messages": [],
                "cancellation_requested": False,
            },
            pipeline_status_lock=asyncio.Lock(),
            semaphore=asyncio.Semaphore(1),
            total_files=1,
            parse_queues={
                "native": asyncio.Queue(),
                "mineru": asyncio.Queue(),
                "docling": asyncio.Queue(),
            },
            parser_specs=parser_specs_snapshot(),
            q_analyze=asyncio.Queue(),
            q_process=asyncio.Queue(),
        )
        worker = asyncio.create_task(rag._analyze_worker(ctx))
        await ctx.q_analyze.put((doc_id, status_doc, dict(parsed_data)))
        await ctx.q_analyze.join()
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass

        # (1) The blocked sibling was cancelled and drained rather than waited
        # on: the worker returned at all, and the mock never ran to completion.
        assert not blocked_completed.is_set(), (
            "the blocked sibling ran to completion; fail-fast must cancel it "
            "instead of waiting for it"
        )
        # Teardown is directly observable: the blocked read left its frame by the
        # time join returned, rather than the worker merely moving on.
        assert blocked_exited.is_set(), (
            "the blocked cache read never exited; fail-fast must cancel and "
            "drain the pending sibling"
        )
        assert call_count["n"] == 3, (
            f"expected all three items to start, saw {call_count['n']} cache reads"
        )

        # (3) + (4) The document carries the originating error and never reaches
        # the process stage.
        refreshed = await rag.doc_status.get_by_id(doc_id)
        if not isinstance(refreshed, dict):
            refreshed = asdict(refreshed)
        assert refreshed["status"] == DocStatus.FAILED
        error_msg = refreshed.get("error_msg") or ""
        assert "Too many connections" in error_msg, (
            f"the originating backend error was lost; error_msg={error_msg!r}"
        )
        assert "cancelled" not in error_msg.lower(), (
            "the reported error names a cancelled sibling instead of the "
            "failure that actually occurred"
        )
        assert ctx.q_process.empty()

        # (2) The sibling that finished before the failure keeps its result.
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        results = {
            item_id: item.get("llm_analyze_result") or {}
            for item_id, item in sidecar["drawings"].items()
        }
        # A cancelled sibling also reports status="failure", so the message is
        # what distinguishes it from the failing item. Which item got which
        # role is call-order dependent, so assert on the set of roles, never
        # on a hard-coded item id.
        succeeded = [k for k, v in results.items() if v.get("status") == "success"]
        cancelled = [
            k
            for k, v in results.items()
            if str(v.get("message", "")).startswith("cancelled")
        ]
        failed = [
            k
            for k, v in results.items()
            if "Too many connections" in str(v.get("message"))
        ]
        assert succeeded, f"no sibling kept its successful result: {results}"
        assert cancelled, f"no sibling was recorded as cancelled: {results}"
        assert len(failed) == 1, f"expected one originating failure: {results}"
        assert len(succeeded) + len(cancelled) + len(failed) == len(results), (
            f"every item must fall into exactly one role: {results}"
        )
        # The document error and every cancelled sibling name the item whose
        # failure actually stopped the analysis.
        assert f"drawings/{failed[0]}" in error_msg, error_msg
        for item_id in cancelled:
            assert (
                f"sibling drawings/{failed[0]} failed" in results[item_id]["message"]
            ), results[item_id]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_truncated_blocks_file_does_not_fail_document(tmp_path):
    """A blocks file left half-written by a killed parse run is tolerated the
    same way an empty one already is: analysis is skipped, the document is not
    failed. Pins that propagating item-task failures does not also turn a
    recoverable blocks-file problem into a document failure."""
    import asyncio
    from dataclasses import asdict

    from lightrag.base import DocProcessingStatus, DocStatus
    from lightrag.pipeline import _BatchRunContext
    from lightrag.parser.registry import parser_specs_snapshot

    _doc_id, parsed_data, _sidecar_path = _write_sidecar_fixtures(tmp_path)
    blocks_path = parsed_data["blocks_path"]
    Path(blocks_path).write_text('{"type": "meta", "doc_id"', encoding="utf-8")

    call_log: list[dict] = []
    rag = _build_rag(
        tmp_path, vlm_process_enable=True, vlm_func=_make_vlm_mock(call_log)
    )
    await rag.initialize_storages()
    try:
        doc_id = "doc-truncated-blocks-1"
        status_doc = DocProcessingStatus(
            content_summary="",
            content_length=0,
            file_path="demo.pdf",
            status=DocStatus.PENDING,
            created_at="2026-05-14T00:00:00Z",
            updated_at="2026-05-14T00:00:00Z",
            track_id="t",
            content_hash="h",
        )
        await rag.doc_status.upsert({doc_id: asdict(status_doc)})
        await rag.full_docs.upsert(
            {doc_id: {"content": "body", "process_options": "i"}}
        )

        ctx = _BatchRunContext(
            pipeline_status={
                "latest_message": "",
                "history_messages": [],
                "cancellation_requested": False,
            },
            pipeline_status_lock=asyncio.Lock(),
            semaphore=asyncio.Semaphore(1),
            total_files=1,
            parse_queues={
                "native": asyncio.Queue(),
                "mineru": asyncio.Queue(),
                "docling": asyncio.Queue(),
            },
            parser_specs=parser_specs_snapshot(),
            q_analyze=asyncio.Queue(),
            q_process=asyncio.Queue(),
        )
        worker = asyncio.create_task(rag._analyze_worker(ctx))
        await ctx.q_analyze.put((doc_id, status_doc, dict(parsed_data)))
        await ctx.q_analyze.join()
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass

        refreshed = await rag.doc_status.get_by_id(doc_id)
        if not isinstance(refreshed, dict):
            refreshed = asdict(refreshed)
        assert refreshed["status"] != DocStatus.FAILED, (
            "a truncated blocks file must not fail the document; "
            f"error_msg={refreshed.get('error_msg')!r}"
        )
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_analyze_rewrite_keeps_lf_line_endings(
    tmp_path, emulate_windows_newlines
):
    """Rewriting a modality sidecar must not use the platform line ending.

    ``analyze_multimodal`` re-serializes the sidecar with ``indent=2`` after
    every run, so each interior line break is a byte it can translate:
    ``Path.write_text`` writes CRLF on Windows unless ``newline`` is passed.
    The sidecar format's canonical bytes are LF (the golden fixtures under
    ``tests/parser/docx/golden/`` are compared byte-for-byte), so a rewrite
    that used the platform ending would make the artifact platform-dependent
    again right after the writer had produced it correctly.
    ``emulate_windows_newlines`` applies that translation on Linux as well,
    so this test goes red in CI if the pin is dropped.
    """
    call_log: list[dict] = []
    rag = _build_rag(tmp_path, vlm_func=_make_vlm_mock(call_log))
    await rag.initialize_storages()
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        assert call_log, "the rewrite only follows a real analysis"

        raw = sidecar_path.read_bytes()
        assert b"llm_analyze_result" in raw  # the rewrite really happened
        assert b"\n" in raw
        assert b"\r\n" not in raw, "analyze rewrote the sidecar with CRLF"
    finally:
        await rag.finalize_storages()


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX-only")
@pytest.mark.asyncio
async def test_failed_sidecar_rewrite_keeps_previous_sidecar(tmp_path, monkeypatch):
    """A rewrite that fails part-way must not destroy the sidecar.

    ``RLIMIT_FSIZE`` makes ``write()`` fail with ``EFBIG`` after a partial
    write, the way ENOSPC / EDQUOT do on a full disk. The rewrite error is only
    logged, and a retry restarts from the analysis stage and reads this very
    file, so an in-place truncating write would turn one failed write into a
    ``failed to read sidecar`` failure on every retry.
    """
    import resource
    import signal

    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # no .pyc under the limit
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    rag = _build_rag(tmp_path, vlm_func=_make_vlm_mock([]))
    await rag.initialize_storages()
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    try:
        doc_id, parsed_data, sidecar_path = _write_sidecar_fixtures(tmp_path)
        before = sidecar_path.read_bytes()
        resource.setrlimit(resource.RLIMIT_FSIZE, (len(before) + 100, hard))
        try:
            await rag.analyze_multimodal(
                doc_id=doc_id,
                file_path="fixture.pdf",
                parsed_data=parsed_data,
                process_options="i",
            )
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

        json.loads(sidecar_path.read_bytes())  # still parseable, not truncated
        assert not list(sidecar_path.parent.glob("*.tmp.*")), "tmp file left behind"

        # The retry reads the sidecar again and now has room to finish.
        await rag.analyze_multimodal(
            doc_id=doc_id,
            file_path="fixture.pdf",
            parsed_data=parsed_data,
            process_options="i",
        )
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert (
            payload["drawings"]["im-001"]["llm_analyze_result"]["status"] == "success"
        )
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, old_handler)
        await rag.finalize_storages()
