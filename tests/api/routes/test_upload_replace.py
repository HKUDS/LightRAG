"""``POST /documents/upload`` with ``replace=true``.

A same-name upload used to be refused with 409 whatever it held, so keeping a
workspace in step with a changing folder meant deleting each changed document
by id first, and finding out which ones changed on the client side. With
``replace=true`` the server decides:

* the stored source has the same bytes -> ``status="unchanged"``, nothing runs;
* the bytes differ -> the old document is deleted with its file but not its
  LLM extraction cache, and the new file is indexed, so only the chunks whose
  text changed reach the LLM.

The end-to-end cases run the real pipeline on the file-backed storages with a
stub LLM that answers from markers in the chunk text, so the cache keys, the
deletion and the reindex behave as in production.
"""

from __future__ import annotations

import asyncio
import importlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import (
    finalize_share_data,
    get_namespace_data,
    get_namespace_lock,
    initialize_share_data,
)
from lightrag.utils import EmbeddingFunc, Tokenizer

# ``lightrag.api.config`` parses argv at import time; hide pytest's flags.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

DocumentManager = _document_routes.DocumentManager
REPLACE_STAGING_DIR_NAME = _document_routes.REPLACE_STAGING_DIR_NAME
publish_staged_upload = _document_routes.publish_staged_upload
stored_source_matches_upload = _document_routes.stored_source_matches_upload

pytestmark = pytest.mark.offline

# One paragraph per chunk: the chunk size equals the paragraph length, so a
# paragraph that does not change keeps its chunk text and its cache key.
PARAGRAPH = 64
CHUNK_TOKENS = PARAGRAPH


def _paragraph(marker: str) -> str:
    text = f"{marker} paragraph about {marker.lower()}."
    return text.ljust(PARAGRAPH, ".")


V1 = _paragraph("ALPHA") + _paragraph("BETA")
V2 = _paragraph("ALPHA") + _paragraph("GAMMA")
MARKERS = ("ALPHA", "BETA", "GAMMA")


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


class _StubLLM:
    """Answers an extraction prompt with one entity named after its marker."""

    def __init__(self):
        self.calls: list[str] = []

    async def __call__(
        self, prompt, system_prompt=None, history_messages=None, **kwargs
    ):
        for marker in MARKERS:
            if f"{marker} paragraph" in prompt:
                self.calls.append(marker)
                return (
                    f"entity<|#|>{marker.title()}<|#|>concept<|#|>"
                    f"{marker.title()} is described in the {marker} paragraph.\n"
                    "<|COMPLETE|>"
                )
        raise AssertionError(f"unexpected LLM prompt: {prompt[:200]!r}")


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data()
    yield
    finalize_share_data()


@pytest.fixture
def _no_upload_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _document_routes, "global_args", SimpleNamespace(max_upload_size=None)
    )
    # The parse worker finds an uploaded source through INPUT_DIR.
    monkeypatch.setenv("INPUT_DIR", str(tmp_path / "inputs"))


async def _make_rag(tmp_path: Path, llm: _StubLLM) -> LightRAG:
    rag = LightRAG(
        working_dir=str(tmp_path / "wd"),
        workspace=f"replace_{uuid4().hex[:8]}",
        llm_model_func=llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        chunk_token_size=CHUNK_TOKENS,
        chunk_overlap_token_size=0,
        entity_extract_max_gleaning=0,
        max_parallel_insert=1,
    )
    await rag.initialize_storages()
    return rag


def _upload_endpoint(rag, doc_manager):
    router = _document_routes.create_document_routes(rag, doc_manager)
    return [
        route.endpoint
        for route in router.routes
        if getattr(route, "name", "") == "upload_to_input_dir"
    ][-1]


def _file(name: str, text: str) -> UploadFile:
    return UploadFile(
        io.BytesIO(text.encode()),
        filename=name,
        headers=Headers({"content-type": "text/plain"}),
    )


async def _upload(endpoint, name: str, text: str, **kwargs):
    """Call the endpoint and wait for the background work it started."""
    tasks: set = set()
    response = await endpoint(managed_tasks=tasks, file=_file(name, text), **kwargs)
    while tasks:
        await asyncio.gather(*list(tasks))
    return response


async def _only_doc(rag: LightRAG) -> tuple[str, dict]:
    docs = await rag.doc_status.get_docs_by_statuses([DocStatus.PROCESSED])
    assert len(docs) == 1, docs
    doc_id, status = next(iter(docs.items()))
    return doc_id, status


def _staged(doc_manager) -> list[Path]:
    """What replace uploads left in the staging area (must be nothing)."""
    staging = doc_manager.input_dir / REPLACE_STAGING_DIR_NAME
    return sorted(staging.iterdir()) if staging.exists() else []


async def _entity_names(rag: LightRAG) -> set[str]:
    labels = await rag.chunk_entity_relation_graph.get_all_labels()
    return set(labels)


async def test_identical_bytes_are_unchanged_and_plain_reupload_still_409(
    tmp_path, _no_upload_limit
):
    llm = _StubLLM()
    rag = await _make_rag(tmp_path, llm)
    doc_manager = DocumentManager(str(tmp_path / "inputs"), workspace=rag.workspace)
    endpoint = _upload_endpoint(rag, doc_manager)
    try:
        first = await _upload(endpoint, "notes.txt", V1)
        doc_id, stored = await _only_doc(rag)
        assert llm.calls == ["ALPHA", "BETA"]

        again = await _upload(endpoint, "notes.txt", V1, replace=True)

        assert again.status == "unchanged"
        assert again.track_id == first.track_id
        assert llm.calls == ["ALPHA", "BETA"]
        assert await _only_doc(rag) == (doc_id, stored)
        assert _staged(doc_manager) == []

        with pytest.raises(HTTPException) as refused:
            await _upload(endpoint, "notes.txt", V2)
        assert refused.value.status_code == 409
        assert "replace=true" in refused.value.detail
    finally:
        await rag.finalize_storages()


async def test_changed_bytes_replace_the_document_and_reuse_the_cache(
    tmp_path, _no_upload_limit
):
    llm = _StubLLM()
    rag = await _make_rag(tmp_path, llm)
    doc_manager = DocumentManager(str(tmp_path / "inputs"), workspace=rag.workspace)
    endpoint = _upload_endpoint(rag, doc_manager)
    try:
        first = await _upload(endpoint, "notes.txt", V1)
        old_id, _ = await _only_doc(rag)
        assert await _entity_names(rag) == {"Alpha", "Beta"}

        replaced = await _upload(endpoint, "notes.txt", V2, replace=True)

        assert replaced.status == "success"
        assert replaced.track_id != first.track_id
        new_id, status = await _only_doc(rag)
        assert status.track_id == replaced.track_id
        assert (await rag.full_docs.get_by_id(new_id))["content"] == V2
        # Beta came only from the deleted paragraph; Gamma from the new one.
        assert await _entity_names(rag) == {"Alpha", "Gamma"}
        # ALPHA's chunk text did not change, so its extraction came from the
        # cache the deletion kept: only the new paragraph reached the LLM.
        assert llm.calls == ["ALPHA", "BETA", "GAMMA"]
        stored = doc_manager.input_dir / _document_routes.PARSED_DIR_NAME / "notes.txt"
        assert stored.read_text() == V2
        assert _staged(doc_manager) == []
        assert old_id == new_id  # the id derives from the file name
    finally:
        await rag.finalize_storages()


async def test_replace_waits_for_a_busy_pipeline(tmp_path, _no_upload_limit):
    """The deletion needs the destructive slot: a busy pipeline is a 409, and
    the refused request leaves nothing staged and no reservation behind."""
    llm = _StubLLM()
    rag = await _make_rag(tmp_path, llm)
    doc_manager = DocumentManager(str(tmp_path / "inputs"), workspace=rag.workspace)
    endpoint = _upload_endpoint(rag, doc_manager)
    try:
        await _upload(endpoint, "notes.txt", V1)
        doc_id, stored = await _only_doc(rag)
        pipeline_status = await get_namespace_data(
            "pipeline_status", workspace=rag.workspace
        )
        async with get_namespace_lock("pipeline_status", workspace=rag.workspace):
            pipeline_status["busy"] = True

        with pytest.raises(HTTPException) as refused:
            await _upload(endpoint, "notes.txt", V2, replace=True)

        assert refused.value.status_code == 409
        assert "Retry once the pipeline is idle" in refused.value.detail
        assert await _only_doc(rag) == (doc_id, stored)
        assert pipeline_status.get("pending_enqueues", 0) == 0
        assert not pipeline_status.get("destructive_busy")
        assert _staged(doc_manager) == []
    finally:
        await rag.finalize_storages()


class _PendingDocStatus:
    """doc_status holding one same-name document that is still being processed."""

    def __init__(self, status: str):
        self.status = status

    async def get_doc_by_file_basename(self, basename):
        return "doc-x", {"status": self.status, "file_path": basename}


@pytest.mark.parametrize(
    "form, expected",
    [
        pytest.param({}, "upload it with replace=true", id="no-replace"),
        pytest.param({"replace": "false"}, "upload it with replace=true", id="false"),
        pytest.param({"replace": "true"}, "is still in the pipeline", id="true"),
    ],
)
def test_replace_is_read_from_the_form_and_spares_an_unfinished_document(
    tmp_path, _no_upload_limit, form, expected
):
    """Over HTTP, so FastAPI's own form parsing is what reads ``replace``. A
    same-name document still being processed is never replaced."""
    rag = SimpleNamespace(workspace=f"pending_{uuid4().hex[:8]}")
    rag.doc_status = _PendingDocStatus(DocStatus.PROCESSING.value)
    doc_manager = DocumentManager(str(tmp_path / "inputs"))
    app = FastAPI()
    app.state.background_tasks = set()
    app.include_router(
        _document_routes.create_document_routes(rag, doc_manager, api_key="k")
    )

    response = TestClient(app).post(
        "/documents/upload",
        headers={"X-API-Key": "k"},
        files={"file": ("notes.txt", V2.encode(), "text/plain")},
        data=form,
    )

    assert response.status_code == 409
    assert expected in response.json()["detail"]
    assert "(Status: processing)" in response.json()["detail"]
    assert list(doc_manager.input_dir.iterdir()) == []


async def test_a_refused_deletion_keeps_the_old_document_and_drops_the_upload(
    tmp_path, monkeypatch
):
    """When the deletion does not remove the old record, the new file must
    not be published: it would sit next to a document it was meant to
    replace, and the next scan would ingest it as a second copy."""
    deleted: list[str] = []

    async def _refusing_delete(rag, doc_manager, doc_ids, **kwargs):
        deleted.extend(doc_ids)

    monkeypatch.setattr(
        _document_routes, "background_delete_documents", _refusing_delete
    )

    class _DocStatus:
        async def get_by_id(self, doc_id):
            return {"status": DocStatus.PROCESSED.value}

    rag = SimpleNamespace(
        workspace=f"refused_{uuid4().hex[:8]}", doc_status=_DocStatus()
    )
    input_dir = tmp_path / "inputs"
    staging = input_dir / REPLACE_STAGING_DIR_NAME / "token"
    staging.mkdir(parents=True)
    staged = staging / "notes.txt"
    staged.write_text(V2)

    await _document_routes.background_replace_document(
        rag,
        DocumentManager(str(input_dir)),
        "doc-x",
        staged,
        input_dir / "notes.txt",
        "track",
        "token",
    )

    assert deleted == ["doc-x"]
    assert not (input_dir / "notes.txt").exists()
    assert not staging.exists()


def test_stored_source_matches_only_identical_bytes(tmp_path):
    parsed = tmp_path / _document_routes.PARSED_DIR_NAME
    parsed.mkdir()
    (parsed / "notes.txt").write_text(V1)
    uploaded = tmp_path / "upload.txt"

    uploaded.write_text(V1)
    assert stored_source_matches_upload(tmp_path, {"notes.txt"}, uploaded)

    # Same length, different bytes: the size check alone must not decide.
    uploaded.write_text(V1.replace("BETA", "BETO"))
    assert not stored_source_matches_upload(tmp_path, {"notes.txt"}, uploaded)

    # No stored copy at all reads as changed.
    uploaded.write_text(V1)
    assert not stored_source_matches_upload(tmp_path, {"other.txt"}, uploaded)


@pytest.mark.parametrize("hard_links", [True, False], ids=["link", "copy"])
def test_publish_never_overwrites_and_falls_back_to_a_copy(
    tmp_path, monkeypatch, hard_links
):
    if not hard_links:

        def _no_links(*args, **kwargs):
            raise PermissionError("filesystem has no hard links")

        monkeypatch.setattr(_document_routes.os, "link", _no_links)
    staged = tmp_path / "staged.txt"
    staged.write_text(V2)
    final = tmp_path / "notes.txt"

    publish_staged_upload(staged, final)
    assert final.read_text() == V2

    final.write_text("someone else's file")
    with pytest.raises(FileExistsError):
        publish_staged_upload(staged, final)
    assert final.read_text() == "someone else's file"
