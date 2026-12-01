"""NFC and NFD spellings of the same document file name share one identity.

macOS clients commonly send NFD names (e.g. files created on HFS+), whereas
Windows and Linux send NFC. Without Unicode NFC canonicalization at the
filename normalization and upload boundaries, the same visible filename is
accepted twice and stored as two separate documents (issue #4804).
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys
import unicodedata
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest

# Importing document_routes resolves server config, which parses sys.argv.
_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

from lightrag.base import DocStatus  # noqa: E402
from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage  # noqa: E402
from lightrag.kg.json_kv_impl import JsonKVStorage  # noqa: E402
from lightrag.kg.shared_storage import (  # noqa: E402
    finalize_share_data,
    initialize_pipeline_status,
    initialize_share_data,
)
from lightrag.chunker.token_size import chunking_by_token_size  # noqa: E402
from lightrag.pipeline import _PipelineMixin  # noqa: E402
from lightrag.utils_pipeline import normalize_document_file_path  # noqa: E402

DocumentManager = _document_routes.DocumentManager
InsertTextRequest = _document_routes.InsertTextRequest
InsertTextsRequest = _document_routes.InsertTextsRequest
create_document_routes = _document_routes.create_document_routes
delete_file_variants_by_file_path = _document_routes.delete_file_variants_by_file_path
find_existing_file_by_file_path = _document_routes.find_existing_file_by_file_path
normalize_file_path = _document_routes.normalize_file_path
sanitize_filename = _document_routes.sanitize_filename

pytestmark = pytest.mark.offline

NFC_NAME = unicodedata.normalize("NFC", "école.txt")
NFD_NAME = unicodedata.normalize("NFD", "école.txt")
assert NFC_NAME != NFD_NAME

NFC_HINTED = unicodedata.normalize("NFC", "école.[native].txt")
NFD_HINTED = unicodedata.normalize("NFD", "école.[native].txt")
assert NFC_HINTED != NFD_HINTED


class _InMemoryDocStatus:
    def __init__(self, rows: dict[str, dict]):
        self.rows = rows

    async def get_doc_by_file_basename(self, basename: str):
        for doc_id, row in self.rows.items():
            if row.get("file_path") == basename and not (row.get("metadata") or {}).get(
                "is_duplicate"
            ):
                return doc_id, row
        return None


class _UploadRag:
    def __init__(self, docs_by_id: dict[str, dict] | None = None):
        self.doc_status = _InMemoryDocStatus(docs_by_id or {})
        self.workspace = f"nfc-upload-{uuid4().hex}"
        self.chunking_func = chunking_by_token_size
        self.addon_params = {}


class _DummyPipeline(_PipelineMixin):
    def __init__(self, doc_status: JsonDocStatusStorage, full_docs: JsonKVStorage):
        self.doc_status = doc_status
        self.full_docs = full_docs
        self.workspace = doc_status.workspace
        self.chunk_token_size = 1200
        self.chunk_overlap_token_size = 100
        self.addon_params = {}
        self.chunking_func = chunking_by_token_size
        self.max_pending_documents = 0


class TestNormalizationHelpers:
    def test_normalize_document_file_path_maps_nfd_and_nfc_to_nfc(self):
        assert normalize_document_file_path(NFC_NAME) == NFC_NAME
        assert normalize_document_file_path(NFD_NAME) == NFC_NAME
        assert normalize_document_file_path(f"/tmp/uploads/{NFD_NAME}") == NFC_NAME
        assert normalize_document_file_path(NFD_HINTED) == NFC_NAME
        assert (
            normalize_document_file_path(normalize_document_file_path(NFD_NAME))
            == NFC_NAME
        )

    def test_normalize_file_path_maps_nfd_and_nfc_to_nfc(self):
        assert normalize_file_path(NFC_NAME) == NFC_NAME
        assert normalize_file_path(NFD_NAME) == NFC_NAME
        assert normalize_file_path(f"/tmp/uploads/{NFD_NAME}") == NFC_NAME
        assert normalize_file_path(NFD_HINTED) == NFC_NAME

    def test_text_requests_normalize_file_source_to_nfc(self):
        single = InsertTextRequest(text="hello", file_source=NFD_NAME)
        assert single.file_source == NFC_NAME

        batch = InsertTextsRequest(
            texts=["hello", "world"],
            file_sources=[NFC_NAME, NFD_NAME],
        )
        assert batch.file_sources == [NFC_NAME, NFC_NAME]

    def test_sanitize_filename_normalizes_nfd_to_nfc_and_preserves_hint(self, tmp_path):
        assert sanitize_filename(NFD_NAME, tmp_path) == NFC_NAME
        assert sanitize_filename(NFD_HINTED, tmp_path) == NFC_HINTED

    def test_sanitize_filename_still_rejects_unsafe_nfd_names(self, tmp_path):
        with pytest.raises(_document_routes.HTTPException) as excinfo:
            sanitize_filename(f"../{NFD_NAME}", tmp_path)
        assert excinfo.value.status_code == 400

        with pytest.raises(_document_routes.HTTPException) as excinfo:
            sanitize_filename(f"{NFD_NAME}\x00", tmp_path)
        assert excinfo.value.status_code == 400


class TestUploadAndFilesystemPaths:
    @pytest.mark.asyncio
    async def test_upload_writes_nfd_filename_as_nfc_on_disk(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            _document_routes, "global_args", SimpleNamespace(max_upload_size=None)
        )
        indexed_paths = []

        async def _fake_pipeline_index_file(
            rag, file_path, track_id, admission_token=None
        ):
            indexed_paths.append(file_path)

        monkeypatch.setattr(
            _document_routes, "pipeline_index_file", _fake_pipeline_index_file
        )

        doc_manager = DocumentManager(str(tmp_path))
        rag = _UploadRag()
        initialize_share_data(workers=1)
        try:
            await initialize_pipeline_status(workspace=rag.workspace)
            router = create_document_routes(rag, doc_manager)
            upload_endpoint = [
                route.endpoint
                for route in router.routes
                if getattr(route, "name", "") == "upload_to_input_dir"
            ][-1]

            managed_tasks: set[asyncio.Task] = set()
            upload_file = _document_routes.UploadFile(
                filename=NFD_NAME,
                file=BytesIO(b"bonjour"),
            )
            response = await upload_endpoint(managed_tasks, upload_file)
            if managed_tasks:
                await asyncio.gather(*managed_tasks)

            assert response.status == "success"
            # Verify the exact codepoints written to disk (on ext4/NTFS, os.listdir
            # preserves the spelling passed to open()).
            written_names = [
                name for name in os.listdir(tmp_path) if (tmp_path / name).is_file()
            ]
            assert written_names == [NFC_NAME]
            assert indexed_paths == [tmp_path / NFC_NAME]
        finally:
            finalize_share_data()

    @pytest.mark.asyncio
    async def test_upload_rejects_nfd_duplicate_of_nfc_doc_status(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            _document_routes, "global_args", SimpleNamespace(max_upload_size=None)
        )
        doc_manager = DocumentManager(str(tmp_path))
        rag = _UploadRag(
            {
                "doc-nfc": {
                    "status": DocStatus.PROCESSED.value,
                    "file_path": NFC_NAME,
                    "track_id": "track-nfc",
                }
            }
        )
        initialize_share_data(workers=1)
        try:
            await initialize_pipeline_status(workspace=rag.workspace)
            router = create_document_routes(rag, doc_manager)
            upload_endpoint = [
                route.endpoint
                for route in router.routes
                if getattr(route, "name", "") == "upload_to_input_dir"
            ][-1]

            upload_file = _document_routes.UploadFile(
                filename=NFD_NAME,
                file=BytesIO(b"different content"),
            )
            with pytest.raises(_document_routes.HTTPException) as excinfo:
                await upload_endpoint(set(), upload_file)

            assert excinfo.value.status_code == 409
            assert NFC_NAME in excinfo.value.detail
            assert list(tmp_path.iterdir()) == []
        finally:
            finalize_share_data()

    @pytest.mark.asyncio
    async def test_upload_rejects_nfc_when_nfd_file_exists_in_input_dir(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            _document_routes, "global_args", SimpleNamespace(max_upload_size=None)
        )
        (tmp_path / NFD_NAME).write_bytes(b"existing on disk")
        doc_manager = DocumentManager(str(tmp_path))
        rag = _UploadRag()
        initialize_share_data(workers=1)
        try:
            await initialize_pipeline_status(workspace=rag.workspace)
            router = create_document_routes(rag, doc_manager)
            upload_endpoint = [
                route.endpoint
                for route in router.routes
                if getattr(route, "name", "") == "upload_to_input_dir"
            ][-1]

            upload_file = _document_routes.UploadFile(
                filename=NFC_NAME,
                file=BytesIO(b"second upload"),
            )
            with pytest.raises(_document_routes.HTTPException) as excinfo:
                await upload_endpoint(set(), upload_file)

            assert excinfo.value.status_code == 409
        finally:
            finalize_share_data()

    def test_find_and_delete_match_across_nfc_and_nfd(self, tmp_path):
        nfd_file = tmp_path / NFD_NAME
        nfd_file.write_bytes(b"legacy nfd file")

        found = find_existing_file_by_file_path(tmp_path, NFC_NAME)
        assert found is not None
        assert found.name == nfd_file.name

        deleted, errors = delete_file_variants_by_file_path(tmp_path, NFC_NAME)
        assert errors == []
        assert len(deleted) == 1
        assert not nfd_file.exists()


class TestSdkEnqueueDuplicateDetection:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first_name, second_name",
        [
            pytest.param(NFC_NAME, NFD_NAME, id="nfc-then-nfd"),
            pytest.param(NFD_NAME, NFC_NAME, id="nfd-then-nfc"),
        ],
    )
    async def test_sequential_enqueue_treats_nfc_and_nfd_as_duplicate(
        self, tmp_path, first_name, second_name
    ):
        workspace = f"nfc-sdk-{uuid4().hex}"
        initialize_share_data(workers=1)
        try:
            await initialize_pipeline_status(workspace=workspace)
            global_config = {"working_dir": str(tmp_path)}
            doc_status = JsonDocStatusStorage(
                namespace="doc_status",
                workspace=workspace,
                global_config=global_config,
                embedding_func=None,
            )
            full_docs = JsonKVStorage(
                namespace="full_docs",
                workspace=workspace,
                global_config=global_config,
                embedding_func=None,
            )
            await doc_status.initialize()
            await full_docs.initialize()
            try:
                rag = _DummyPipeline(doc_status, full_docs)

                await rag.apipeline_enqueue_documents(
                    input="Alice met Bob at the school.",
                    file_paths=[first_name],
                    track_id="track-1",
                )
                await rag.apipeline_enqueue_documents(
                    input="Carol met Dave at the school.",
                    file_paths=[second_name],
                    track_id="track-2",
                )

                all_docs = dict(doc_status._data)
                primaries = [
                    row
                    for row in all_docs.values()
                    if not (row.get("metadata") or {}).get("is_duplicate")
                ]
                duplicates = [
                    row
                    for row in all_docs.values()
                    if (row.get("metadata") or {}).get("is_duplicate")
                ]

                assert len(primaries) == 1
                assert primaries[0]["file_path"] == NFC_NAME
                assert primaries[0]["status"] == DocStatus.PENDING.value

                assert len(duplicates) == 1
                assert duplicates[0]["file_path"] == NFC_NAME
                assert duplicates[0]["status"] == DocStatus.FAILED.value
                assert "File name already exists" in (
                    duplicates[0].get("error_msg") or ""
                )
            finally:
                await doc_status.finalize()
                await full_docs.finalize()
        finally:
            finalize_share_data()

    @pytest.mark.asyncio
    async def test_batch_enqueue_treats_nfc_and_nfd_as_duplicate(self, tmp_path):
        workspace = f"nfc-batch-{uuid4().hex}"
        initialize_share_data(workers=1)
        try:
            await initialize_pipeline_status(workspace=workspace)
            global_config = {"working_dir": str(tmp_path)}
            doc_status = JsonDocStatusStorage(
                namespace="doc_status",
                workspace=workspace,
                global_config=global_config,
                embedding_func=None,
            )
            full_docs = JsonKVStorage(
                namespace="full_docs",
                workspace=workspace,
                global_config=global_config,
                embedding_func=None,
            )
            await doc_status.initialize()
            await full_docs.initialize()
            try:
                rag = _DummyPipeline(doc_status, full_docs)

                await rag.apipeline_enqueue_documents(
                    input=[
                        "Alice met Bob at the school.",
                        "Carol met Dave at the school.",
                    ],
                    file_paths=[NFC_NAME, NFD_NAME],
                    track_id="track-batch",
                )

                all_docs = dict(doc_status._data)
                primaries = [
                    row
                    for row in all_docs.values()
                    if not (row.get("metadata") or {}).get("is_duplicate")
                ]
                duplicates = [
                    row
                    for row in all_docs.values()
                    if (row.get("metadata") or {}).get("is_duplicate")
                ]

                assert len(primaries) == 1
                assert primaries[0]["file_path"] == NFC_NAME
                assert len(duplicates) == 1
                assert duplicates[0]["file_path"] == NFC_NAME
                assert duplicates[0]["status"] == DocStatus.FAILED.value
            finally:
                await doc_status.finalize()
                await full_docs.finalize()
        finally:
            finalize_share_data()
