"""HTTP contract for ``POST /documents/source_check``.

The route answers, per file name and SHA-256, what a folder sync must do:
upload (``new``), nothing (``unchanged``), delete then upload (``changed`` /
``failed``), or skip (``in_progress`` / ``pending_file``). Its ``new`` must
agree with the upload route's same-name 409, so both go through
``find_existing_upload_name``; the input-directory half of that agreement is
pinned here with a parser-hinted file on disk.
"""

import asyncio
import hashlib
import importlib
import sys
import unicodedata
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.base import SourceAbsent, SourceConflict, SourceUnique
from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

_HEADERS = {"X-API-Key": "test-key"}
_LOCAL = b"local bytes"
_LOCAL_SHA = hashlib.sha256(_LOCAL).hexdigest()
_OTHER_SHA = hashlib.sha256(b"other bytes").hexdigest()


class _DocStatus:
    """Primary rows keyed by stored (canonical) file_path, exact spelling."""

    def __init__(self, rows: dict[str, dict]):
        self.rows = rows

    def _matches(self, basename: str) -> list[tuple[str, dict]]:
        return [(i, r) for i, r in self.rows.items() if r["file_path"] == basename]

    async def get_doc_by_file_basename(self, basename: str):
        # Best effort, like the Redis backend: any one of several primaries.
        matches = self._matches(basename)
        return matches[-1] if matches else None

    async def resolve_doc_source_strict(self, canonical_source_key: str):
        matches = self._matches(canonical_source_key)
        if not matches:
            return SourceAbsent()
        if len(matches) == 1:
            return SourceUnique(*matches[0])
        return SourceConflict(
            candidate_count=len(matches),
            sample_doc_ids=tuple(doc_id for doc_id, _ in matches),
        )

    supports_strict_point_reads = True

    async def get_by_id(self, doc_id: str):
        # Best effort, like OpenSearch: a read error looks like a miss.
        return None

    async def get_by_id_strict(self, doc_id: str):
        return self.rows.get(doc_id)


def _row(status: str, file_path: str = "report.pdf", **metadata) -> dict:
    return {
        "status": status,
        "file_path": file_path,
        "track_id": "upload_1",
        "metadata": metadata,
    }


def _dated(document_date: str | None) -> dict:
    """A processed row whose recorded bytes are the local ones."""
    metadata = {"source_sha256": _LOCAL_SHA, "source_size": len(_LOCAL)}
    if document_date is not None:
        metadata["document_date"] = document_date
    return _row("processed", **metadata)


def _check(tmp_path, rows, files, *, storage=None):
    doc_manager = _document_routes.DocumentManager(str(tmp_path))
    app = FastAPI()
    app.include_router(
        _document_routes.create_document_routes(
            SimpleNamespace(
                doc_status=storage if storage is not None else _DocStatus(rows)
            ),
            doc_manager,
            api_key="test-key",
        )
    )
    with TestClient(app) as client:
        return client.post(
            "/documents/source_check", json={"files": files}, headers=_HEADERS
        )


def _parsed(tmp_path, name: str, data: bytes = _LOCAL) -> None:
    parsed = tmp_path / _document_routes.PARSED_DIR_NAME
    parsed.mkdir(exist_ok=True)
    (parsed / name).write_bytes(data)


@pytest.mark.parametrize(
    ("row", "setup", "expected", "sent_date"),
    [
        pytest.param(None, None, {"state": "new"}, None, id="new"),
        pytest.param(
            None,
            # A hinted file waiting for a scan holds the canonical name, as
            # it does for the upload route's input-directory 409.
            lambda d: (d / "report.[native].pdf").write_bytes(b"x"),
            {"state": "pending_file"},
            None,
            id="pending_file-hinted-on-disk",
        ),
        pytest.param(
            None,
            # The upload's O_NOFOLLOW opener refuses a dangling symlink under
            # the exact name, so it is not "new" either.
            lambda d: (d / "report.pdf").symlink_to(d / "elsewhere.pdf"),
            {"state": "pending_file"},
            None,
            id="pending_file-dangling-symlink",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX"),
        ),
        pytest.param(
            _row("failed", source_sha256=_LOCAL_SHA),
            None,
            {"state": "failed", "doc_id": "doc-1", "doc_status": "failed"},
            None,
            id="failed-even-when-hash-equal",
        ),
        pytest.param(
            _row("parsing"), None, {"state": "in_progress"}, None, id="in_progress"
        ),
        pytest.param(
            _row("deleting"), None, {"state": "in_progress"}, None, id="deleting"
        ),
        pytest.param(
            _row("processed", source_sha256=_LOCAL_SHA, source_size=len(_LOCAL)),
            None,
            {"state": "unchanged", "basis": "recorded", "track_id": "upload_1"},
            None,
            id="recorded-unchanged",
        ),
        pytest.param(
            # Same size, different bytes.
            _row("processed", source_sha256=_OTHER_SHA, source_size=len(_LOCAL)),
            None,
            {"state": "changed", "basis": "recorded"},
            None,
            id="recorded-changed",
        ),
        pytest.param(
            # A recorded digest outranks an archived file with the local bytes.
            _row("processed", source_file="report.pdf", source_sha256=_OTHER_SHA),
            lambda d: _parsed(d, "report.pdf"),
            {"state": "changed", "basis": "recorded"},
            None,
            id="recorded-outranks-archive",
        ),
        pytest.param(
            _row("processed", source_file="report.[native].pdf"),
            lambda d: _parsed(d, "report.[native].pdf"),
            {"state": "unchanged", "basis": "stored_file"},
            None,
            id="legacy-archive-by-source_file",
        ),
        pytest.param(
            _row("processed", source_file="report.pdf"),
            lambda d: _parsed(d, "report.pdf", b"older bytes"),
            {"state": "changed", "basis": "stored_file"},
            None,
            id="legacy-archive-differs",
        ),
        pytest.param(
            # No source_file: e.g. a text insert reusing the name of a deleted
            # upload whose archive was kept. That archive is not its source.
            _row("processed"),
            lambda d: _parsed(d, "report.pdf"),
            {"state": "changed", "basis": "none"},
            None,
            id="no-provenance-ignores-archive",
        ),
        pytest.param(
            _row("processed", source_file="report.pdf"),
            None,
            {"state": "changed", "basis": "none"},
            None,
            id="legacy-no-archive",
        ),
        pytest.param(
            # Two primaries own the name: neither may be offered for deletion,
            # whichever one the best-effort lookup happens to return.
            [_row("processed"), _row("failed")],
            None,
            {
                "state": "source_conflict",
                "doc_id": None,
                "conflict_doc_ids": ["doc-1", "doc-2"],
            },
            None,
            id="source-conflict",
        ),
        pytest.param(
            # A scan archived an edited same-name file of the processed
            # document without reindexing it: the processed copy cannot be
            # told from it, whichever is newer.
            _row("processed", source_file="report.pdf"),
            lambda d: (
                _parsed(d, "report.pdf", b"processed"),
                _parsed(d, "report_001.pdf"),
            ),
            {"state": "changed", "basis": "none", "warning": "cannot be told"},
            None,
            id="legacy-several-copies",
        ),
        pytest.param(
            # A leftover file of a document named report_001.pdf is one of
            # the possible copies too: safe direction, a needless replace.
            _row("processed", source_file="report.pdf"),
            lambda d: (_parsed(d, "report.pdf"), _parsed(d, "report_1700000000.pdf")),
            {"state": "changed", "basis": "none", "warning": "2 files"},
            None,
            id="legacy-timestamp-copy",
        ),
        pytest.param(
            _row("processed", source_file="report.pdf"),
            lambda d: _parsed(d, "report_002.pdf"),
            {"state": "changed", "basis": "none", "warning": "cannot be told"},
            None,
            id="legacy-only-a-numbered-copy",
        ),
        pytest.param(
            # Archiving this record's source failed: an archive under its name is
            # an earlier document's, whatever its bytes.
            _row("processed", source_file="report.pdf"),
            lambda d: (_parsed(d, "report.pdf"), (d / "report.pdf").write_bytes(b"x")),
            {"state": "changed", "basis": "none", "warning": "input directory"},
            None,
            id="legacy-source-still-in-input",
        ),
        # The bytes match in each case below, so only the date decides: it is
        # part of what was extracted, and a sync must replace a document whose
        # date changed. ``None`` omits the field; ``""`` asserts "no date".
        pytest.param(
            _dated("2018-10"),
            None,
            {"state": "unchanged", "basis": "recorded", "document_date": "2018-10"},
            None,
            id="date-omitted-compares-bytes-only",
        ),
        pytest.param(
            _dated("2018-10"),
            None,
            {"state": "unchanged", "basis": "recorded", "document_date": "2018-10"},
            "2018-10",
            id="date-same",
        ),
        pytest.param(
            _dated("2018-10"),
            None,
            {"state": "changed", "basis": "recorded", "document_date": "2018-10"},
            "2018",
            id="date-other-precision",
        ),
        pytest.param(
            _dated("2018-10"),
            None,
            {"state": "changed", "basis": "recorded", "document_date": "2018-10"},
            "",
            id="date-client-has-none",
        ),
        pytest.param(
            _dated(None),
            None,
            {"state": "unchanged", "basis": "recorded", "document_date": None},
            "",
            id="date-both-undated",
        ),
        pytest.param(
            _dated(None),
            None,
            {"state": "changed", "basis": "recorded", "document_date": None},
            "2018-10",
            id="date-document-has-none",
        ),
    ],
)
def test_source_check_states(tmp_path, row, setup, expected, sent_date):
    if setup is not None:
        setup(tmp_path)
    row_list = row if isinstance(row, list) else [row] if row is not None else []
    rows = {f"doc-{i}": r for i, r in enumerate(row_list, start=1)}
    entry = {"name": "report.pdf", "sha256": _LOCAL_SHA, "size": len(_LOCAL)}
    if sent_date is not None:
        entry["document_date"] = sent_date
    resp = _check(tmp_path, rows, [entry])
    assert resp.status_code == 200, resp.text
    (result,) = resp.json()["files"]
    assert result["name"] == "report.pdf"
    assert result["canonical_name"] == "report.pdf"
    expected = dict(expected)
    warning = expected.pop("warning", None)
    assert {key: result[key] for key in expected} == expected
    if warning is None:
        assert result["warning"] is None
    else:
        assert warning in result["warning"]
    if expected["state"] not in ("unchanged", "changed"):
        assert result["basis"] is None


def test_source_check_lists_archives_once_per_request(tmp_path, monkeypatch):
    """Several legacy records in one request share one ``__parsed__`` listing."""
    calls: list = []
    original = _document_routes._archive_index

    def counting_index(parsed_dir):
        calls.append(parsed_dir)
        return original(parsed_dir)

    hashes = []
    original_hash = _document_routes._hash_archive_copy

    def counting_hash(path):
        hashes.append(path.name)
        return original_hash(path)

    monkeypatch.setattr(_document_routes, "_hash_archive_copy", counting_hash)
    monkeypatch.setattr(_document_routes, "_archive_index", counting_index)
    rows = {
        "doc-1": _row("processed", source_file="report.pdf"),
        "doc-2": _row("processed", file_path="notes.pdf", source_file="notes.pdf"),
    }
    _parsed(tmp_path, "report.pdf")
    _parsed(tmp_path, "notes.pdf")
    files = [{"name": n, "sha256": _LOCAL_SHA} for n in ("report.pdf", "notes.pdf")]
    files.append({"name": "report.[native].pdf", "sha256": _OTHER_SHA})
    resp = _check(tmp_path, rows, files)
    assert resp.status_code == 200, resp.text
    assert [r["basis"] for r in resp.json()["files"]] == ["stored_file"] * 3
    assert [r["state"] for r in resp.json()["files"]] == [
        "unchanged",
        "unchanged",
        "changed",
    ]
    assert len(calls) == 1
    assert hashes == ["report.pdf", "notes.pdf"]

    # Another request must read the archive again.
    _parsed(tmp_path, "report.pdf", b"other bytes")
    assert _check(tmp_path, rows, files[-1:]).json()["files"][0]["state"] == "unchanged"


def test_source_check_storage_error_is_not_read_as_absent(tmp_path, monkeypatch):
    """A failed lookup must surface, not turn an indexed file into ``new``."""

    async def failing(self, canonical_source_key):
        raise RuntimeError("doc_status unavailable")

    monkeypatch.setattr(_DocStatus, "resolve_doc_source_strict", failing)
    resp = _check(tmp_path, {}, [{"name": "report.pdf", "sha256": _LOCAL_SHA}])
    assert resp.status_code == 500


def test_source_check_row_read_error_is_not_read_as_changed(tmp_path, monkeypatch):
    """After the name resolves, the row (with its recorded digest) is read with
    the strict point read: an error must surface, not drop the digest and
    send an unchanged file to be replaced."""

    async def failing(self, doc_id):
        raise RuntimeError("doc_status unavailable")

    monkeypatch.setattr(_DocStatus, "get_by_id_strict", failing)
    rows = {"doc-1": _row("processed", source_sha256=_LOCAL_SHA)}
    resp = _check(tmp_path, rows, [{"name": "report.pdf", "sha256": _LOCAL_SHA}])
    assert resp.status_code == 500


class _Rows(dict):
    """A JSON status map that counts full scans."""

    scans = 0

    def items(self):
        self.scans += 1
        return super().items()


def _json_status(tmp_path, rows: dict) -> JsonDocStatusStorage:
    status = JsonDocStatusStorage(
        namespace="doc_status",
        workspace="",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=None,
    )
    status._storage_lock = asyncio.Lock()
    status._data = rows
    return status


def test_source_check_batches_json_status_scans(tmp_path):
    """Unlike test_source_check_hint_unicode_and_duplicates_resolve_to_one_record,
    exercise the JSON resolver and count its full scans.
    """
    rows = _Rows(
        {
            "marker": _row("failed", is_duplicate=True),
            "primary": _row("processed", source_sha256=_LOCAL_SHA),
            "a": _row("processed", "two.pdf"),
            "b": _row("failed", "two.pdf"),
            "c": _row("processed", "two.pdf"),
            "accent": _row("processed", "café.pdf", source_sha256=_LOCAL_SHA),
        }
    )
    status = _json_status(tmp_path, rows)
    names = ["report.pdf", "two.pdf", "new.pdf", "report.[native].pdf", "café.pdf"]
    files = [{"name": name, "sha256": _LOCAL_SHA} for name in names]
    response = _check(tmp_path, rows, files, storage=status)
    assert response.status_code == 200, response.text
    result = response.json()["files"]
    assert [r["name"] for r in result] == names
    assert [r["state"] for r in result] == [
        "unchanged",
        "source_conflict",
        "new",
        "unchanged",
        "unchanged",
    ]
    assert result[0]["doc_id"] == "primary"
    assert result[1]["conflict_doc_ids"] == ["a", "b"]
    assert rows.scans == 1

    # Spelling fallbacks are batched only for exact misses. An exact NFD
    # match takes precedence over NFC, even if both spellings are indexed.
    del rows["primary"]
    nfd = unicodedata.normalize("NFD", "café.pdf")
    rows["native"] = _row("failed", nfd)
    rows["other"] = _row(
        "processed", unicodedata.normalize("NFD", "naïve.pdf"), source_sha256=_LOCAL_SHA
    )
    more = ["report.pdf", nfd, "café.pdf", "naïve.pdf", "olé.pdf"]
    rows.scans = 0
    response = _check(
        tmp_path,
        rows,
        [{"name": n, "sha256": _LOCAL_SHA} for n in more],
        storage=status,
    )
    assert response.status_code == 200, response.text
    result = response.json()["files"]
    assert [r["state"] for r in result] == [
        "new",
        "failed",
        "unchanged",
        "unchanged",
        "new",
    ]
    assert rows.scans == 2


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(None, id="deleted"),
        pytest.param({"metadata": {"is_duplicate": True}}, id="demoted-to-duplicate"),
        pytest.param({"file_path": "renamed.pdf"}, id="renamed"),
    ],
)
def test_source_check_rechecks_a_row_changed_after_the_batch_scan(tmp_path, change):
    """A row the batch scan selected but that a delete or a conflict repair
    changed before its point read is resolved again, never offered as the
    name's document."""

    class ChangedOnRead(_Rows):
        def get(self, key, default=None):
            if change is None:
                self.pop(key, None)
            else:
                self[key] = {**self[key], **change}
            return super().get(key, default)

    rows = ChangedOnRead({"gone": _row("processed", source_sha256=_LOCAL_SHA)})
    files = [{"name": n, "sha256": _LOCAL_SHA} for n in ("report.pdf", "new.pdf")]
    response = _check(tmp_path, {}, files, storage=_json_status(tmp_path, rows))
    assert response.status_code == 200, response.text
    assert [r["state"] for r in response.json()["files"]] == ["new", "new"]


def test_source_check_hint_unicode_and_duplicates_resolve_to_one_record(tmp_path):
    """Hinted and NFD spellings resolve to the stored NFC canonical record, and
    names sharing a canonical name are each answered, not refused: telling
    them apart is the client's job, by ``canonical_name``."""
    nfc = unicodedata.normalize("NFC", "café.pdf")
    nfd = unicodedata.normalize("NFD", "café.pdf")
    rows = {"doc-1": _row("processed", file_path=nfc, source_sha256=_LOCAL_SHA)}
    files = [
        {"name": "café.[native].pdf", "sha256": _LOCAL_SHA},
        {"name": nfd, "sha256": _LOCAL_SHA.upper()},
        {"name": nfc, "sha256": _OTHER_SHA},
    ]
    resp = _check(tmp_path, rows, files)
    assert resp.status_code == 200, resp.text
    results = resp.json()["files"]
    assert [r["name"] for r in results] == [f["name"] for f in files]
    assert [r["state"] for r in results] == ["unchanged", "unchanged", "changed"]
    assert {r["doc_id"] for r in results} == {"doc-1"}
    # One conflict key for every spelling, whatever was sent.
    assert {r["canonical_name"] for r in results} == {nfc}


@pytest.mark.parametrize(
    ("files", "status"),
    [
        pytest.param([{"name": "../x.pdf", "sha256": _LOCAL_SHA}], 400, id="path"),
        pytest.param([{"name": "x.pdf", "sha256": "zz"}], 422, id="bad-sha"),
        pytest.param(
            [{"name": "x.pdf", "sha256": _LOCAL_SHA, "document_date": "2018-13"}],
            422,
            id="bad-date",
        ),
        pytest.param([], 422, id="empty"),
        pytest.param(
            [{"name": f"{i}.pdf", "sha256": _LOCAL_SHA} for i in range(1001)],
            422,
            id="over-limit",
        ),
    ],
)
def test_source_check_rejects_malformed_requests(tmp_path, files, status):
    resp = _check(tmp_path, {}, files)
    assert resp.status_code == status
