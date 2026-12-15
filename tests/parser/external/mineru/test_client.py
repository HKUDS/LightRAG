"""``MinerURawClient.download_into`` integration tests.

Uses an in-process fake httpx client so the upload / poll / result fetch
choreography is exercised end-to-end without a live MinerU server. After
the call, the raw dir contains:

- ``content_list.json``
- ``images/`` for any ``img_path`` references
- ``_manifest.json`` whose hashes match the on-disk bytes
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from lightrag.parser.external.mineru import is_bundle_valid
from lightrag.parser.external.mineru.cache import compute_size_and_hash
from lightrag.parser.external.mineru.client import MinerURawClient
from tests.parser.external.mineru._v1_fixtures import (
    V1_IMAGE_BYTES,
    V1_IMAGE_REL,
    v1_middle_json,
    v1_result_zip,
)


# ---------------------------------------------------------------------------
# Minimal httpx mock framework
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        text: str = "",
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self.content = content or text.encode("utf-8")
        self.headers = headers or {}

    def json(self) -> Any:
        return json.loads(self.text) if self.text else {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    async def aiter_bytes(self):
        yield self.content


class _FakeStreamContext:
    """Async context manager mirroring ``httpx.AsyncClient.stream()``."""

    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _FakeResponse:
        return self._response

    async def __aexit__(self, *_: Any) -> None:
        pass


class _FakeAsyncClient:
    """Routes calls through a per-test dispatcher."""

    def __init__(self, *_: Any, **__: Any) -> None:
        self.posts: list[dict] = []
        self.gets: list[str] = []
        # Models httpx client-level default headers (merged into every request).
        self.headers: dict[str, str] = {}

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        pass

    def _merge_headers(self, headers: Any) -> dict[str, str]:
        # httpx merges client default headers under per-request headers on
        # EVERY request (per-request wins). Modeled here so a credential leaked
        # into client.headers before a request is visible to the dispatcher.
        return {**self.headers, **(headers or {})}

    async def post(
        self,
        url: str,
        content: Any = None,
        files: Any = None,
        json: Any = None,
        data: Any = None,
        headers: Any = None,
    ) -> _FakeResponse:
        merged = self._merge_headers(headers)
        self.posts.append(
            {
                "url": url,
                "content": content,
                "files": files,
                "json": json,
                "data": data,
                "headers": merged,
            }
        )
        return _CURRENT.dispatcher.post(
            url, content=content, files=files, json=json, data=data, headers=merged
        )

    async def put(
        self,
        url: str,
        data: Any = None,
        content: Any = None,
        headers: Any = None,
    ) -> _FakeResponse:
        return _CURRENT.dispatcher.put(
            url, data=data, content=content, headers=self._merge_headers(headers)
        )

    async def get(
        self, url: str, params: Any = None, headers: Any = None
    ) -> _FakeResponse:
        self.gets.append(url)
        return _CURRENT.dispatcher.get(
            url, params=params, headers=self._merge_headers(headers)
        )

    def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamContext:
        assert method == "GET", f"unexpected stream method {method}"
        # Delegates to the same dispatcher.get() every existing test fixture
        # already implements, rather than requiring every _Dispatcher
        # subclass to separately implement streaming.
        self.gets.append(url)
        kwargs["headers"] = self._merge_headers(kwargs.get("headers"))
        return _FakeStreamContext(_CURRENT.dispatcher.get(url, **kwargs))


class _Dispatcher:
    def post(self, url: str, **_: Any) -> _FakeResponse:  # pragma: no cover
        raise NotImplementedError

    def get(self, url: str, **_: Any) -> _FakeResponse:  # pragma: no cover
        raise NotImplementedError

    def put(self, url: str, **_: Any) -> _FakeResponse:  # pragma: no cover
        raise NotImplementedError


class _CURRENT:  # set per-test via monkeypatch
    dispatcher: _Dispatcher | None = None


async def _collect_async_bytes(stream: Any) -> bytes:
    chunks = []
    async for chunk in stream:
        chunks.append(chunk)
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# Common monkeypatch helpers
# ---------------------------------------------------------------------------


class _FakeRequestError(Exception):
    """Stand-in for ``httpx.RequestError`` (transport-level base)."""


class _FakeConnectError(_FakeRequestError):
    """Stand-in for ``httpx.ConnectError``."""


@pytest.fixture
def fake_httpx(monkeypatch: pytest.MonkeyPatch) -> type:
    import lightrag.parser.external.mineru.client as mod

    fake = type(
        "FakeHttpx",
        (),
        {
            "AsyncClient": _FakeAsyncClient,
            "Timeout": lambda *a, **k: None,
            "RequestError": _FakeRequestError,
            "ConnectError": _FakeConnectError,
        },
    )
    monkeypatch.setattr(mod, "httpx", fake)

    async def _instant_sleep(_t: float) -> None:
        return None

    # MinerURawClient uses asyncio.sleep directly; patch via module ref.
    import asyncio

    monkeypatch.setattr(asyncio, "sleep", _instant_sleep)
    return fake


def _nested_mineru_zip(stem: str = "demo") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            f"{stem}/auto/{stem}_content_list.json",
            json.dumps(
                [
                    {"type": "text", "text": "nested"},
                    {"type": "image", "img_path": "images/img_001.png"},
                ],
                ensure_ascii=False,
            ),
        )
        zf.writestr(f"{stem}/auto/images/img_001.png", b"\x89PNGnested")
        zf.writestr(f"{stem}/auto/{stem}.md", "# Nested\n")
    return buf.getvalue()


def _flat_mineru_zip() -> bytes:
    """Zip whose root already contains the canonical layout — normalization
    should be a no-op."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "content_list.json",
            json.dumps(
                [
                    {"type": "text", "text": "flat"},
                    {"type": "image", "img_path": "images/img_002.png"},
                ],
                ensure_ascii=False,
            ),
        )
        zf.writestr("images/img_002.png", b"\x89PNGflat")
    return buf.getvalue()


def _multi_doc_mineru_zip() -> bytes:
    """Zip carrying two parse subtrees; only the entry matching the source
    stem should be picked as the canonical content_list."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "other/auto/other_content_list.json",
            json.dumps([{"type": "text", "text": "other"}], ensure_ascii=False),
        )
        zf.writestr(
            "demo/auto/demo_content_list.json",
            json.dumps(
                [
                    {"type": "text", "text": "the right one"},
                    {"type": "image", "img_path": "images/img_001.png"},
                ],
                ensure_ascii=False,
            ),
        )
        zf.writestr("demo/auto/images/img_001.png", b"\x89PNGmulti")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# official mode: signed upload + batch poll + full_zip_url
# ---------------------------------------------------------------------------


class _OfficialDispatcher(_Dispatcher):
    def __init__(self) -> None:
        self.polls = 0
        self.uploaded = False
        self.apply_payload: dict[str, Any] | None = None
        self.upload_content: Any = None
        self.upload_headers: dict[str, str] | None = None

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        if url == "https://mineru.net/api/v4/file-urls/batch":
            headers = kwargs.get("headers") or {}
            assert headers["Authorization"] == "Bearer token-123"
            self.apply_payload = kwargs.get("json")
            return _FakeResponse(
                text=json.dumps(
                    {
                        "code": 0,
                        "msg": "ok",
                        "data": {
                            "batch_id": "B-1",
                            "file_urls": ["https://upload.example/demo.pdf"],
                        },
                    }
                )
            )
        raise AssertionError(f"unexpected POST {url}")

    def put(self, url: str, **kwargs: Any) -> _FakeResponse:
        if url == "https://upload.example/demo.pdf":
            self.upload_content = kwargs.get("content")
            self.upload_headers = kwargs.get("headers")
            assert not isinstance(self.upload_content, bytes)
            assert hasattr(self.upload_content, "__aiter__")
            self.uploaded = True
            return _FakeResponse(status_code=200)
        raise AssertionError(f"unexpected PUT {url}")

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        if url == "https://mineru.net/api/v4/extract-results/batch/B-1":
            headers = kwargs.get("headers") or {}
            assert headers["Authorization"] == "Bearer token-123"
            self.polls += 1
            state = "running" if self.polls == 1 else "done"
            result = {
                "file_name": "demo.pdf",
                "state": state,
            }
            if state == "done":
                result["full_zip_url"] = "https://download.example/full.zip"
            return _FakeResponse(
                text=json.dumps({"code": 0, "data": {"extract_result": [result]}})
            )
        if url == "https://download.example/full.zip":
            return _FakeResponse(
                content=_nested_mineru_zip(),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_official_mode_round_trip(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token-123")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("MINERU_MAX_POLLS", "5")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _OfficialDispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    assert dispatcher.uploaded is True
    assert dispatcher.upload_headers == {"Content-Length": str(src.stat().st_size)}
    assert await _collect_async_bytes(dispatcher.upload_content) == src.read_bytes()
    assert dispatcher.apply_payload
    assert dispatcher.apply_payload["files"][0]["name"] == "demo.pdf"
    assert dispatcher.apply_payload["model_version"] == "vlm"
    assert manifest.task_id == "B-1"
    assert manifest.api_mode == "official"
    assert manifest.endpoint_signature == "https://mineru.net"
    assert (raw / "content_list.json").is_file()
    assert (raw / "images" / "img_001.png").read_bytes() == b"\x89PNGnested"
    assert is_bundle_valid(raw, src) is True


@pytest.mark.offline
async def test_client_official_upload_name_overrides_source_basename(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token-123")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.[mineru-iet].pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _OfficialDispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(
        raw,
        src,
        upload_name="demo.pdf",
    )

    assert dispatcher.apply_payload
    assert dispatcher.apply_payload["files"][0]["name"] == "demo.pdf"
    assert manifest.source_filename_at_parse == "demo.pdf"


# ---------------------------------------------------------------------------
# local mode: /tasks + /tasks/{id} + /tasks/{id}/result
# ---------------------------------------------------------------------------


class _LocalDispatcher(_Dispatcher):
    def __init__(self, zip_stem: str = "demo") -> None:
        self.zip_stem = zip_stem
        self.content: Any = None
        self.form_data: dict[str, Any] | None = None
        self.files: Any = None
        self.headers: dict[str, str] | None = None
        self.upload_filename: str | None = None
        self.upload_payload: bytes | None = None
        self.upload_content_type: str | None = None

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            self.content = kwargs.get("content")
            self.form_data = kwargs.get("data")
            self.files = kwargs.get("files")
            self.headers = kwargs.get("headers")
            assert self.content is None
            assert self.files and "files" in self.files
            name, payload, ctype = self.files["files"]
            assert hasattr(payload, "read")
            assert not isinstance(payload, bytes)
            self.upload_filename = name
            self.upload_payload = payload.read()
            self.upload_content_type = ctype
            return _FakeResponse(text=json.dumps({"task_id": "L-1"}))
        raise AssertionError(f"unexpected POST {url}")

    def get(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks/L-1":
            return _FakeResponse(
                text=json.dumps({"task_id": "L-1", "status": "completed"})
            )
        if url == "http://127.0.0.1:8000/tasks/L-1/result":
            return _FakeResponse(
                content=_nested_mineru_zip(self.zip_stem),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
# "auto" names the document after its parse method, so the bundle nests as
# auto/auto/: the single top-level dir has a child sharing its name.
@pytest.mark.parametrize("stem", ["demo", "auto"])
async def test_client_local_mode_round_trip(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
    stem: str,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / f"{stem}.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / f"{stem}.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalDispatcher(zip_stem=stem)
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    assert dispatcher.headers == {}
    assert dispatcher.form_data
    assert dispatcher.form_data["backend"] == "hybrid-auto-engine"
    assert dispatcher.form_data["parse_method"] == "auto"
    assert dispatcher.form_data["image_analysis"] == "false"
    assert dispatcher.form_data["response_format_zip"] == "true"
    assert dispatcher.form_data["return_content_list"] == "true"
    assert dispatcher.form_data["return_images"] == "true"
    assert dispatcher.upload_filename == f"{stem}.pdf"
    assert dispatcher.upload_content_type == "application/octet-stream"
    assert dispatcher.upload_payload == src.read_bytes()
    assert manifest.task_id == "L-1"
    assert manifest.api_mode == "local"
    assert manifest.endpoint_signature == "http://127.0.0.1:8000"
    assert manifest.options_signature.startswith("sha256:")
    assert (raw / "content_list.json").is_file()
    assert (raw / "images" / "img_001.png").read_bytes() == b"\x89PNGnested"
    assert sorted(p.name for p in raw.iterdir() if p.is_dir()) == ["images"]


@pytest.mark.offline
async def test_client_local_upload_name_overrides_multipart_filename(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.[mineru-R!].pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalDispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(
        raw,
        src,
        upload_name="demo.pdf",
    )

    assert dispatcher.content is None
    assert dispatcher.upload_filename == "demo.pdf"
    assert dispatcher.upload_payload == src.read_bytes()
    assert manifest.source_filename_at_parse == "demo.pdf"


class _OfficialBadRequestDispatcher(_Dispatcher):
    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "https://mineru.net/api/v4/file-urls/batch":
            return _FakeResponse(
                status_code=401,
                text=json.dumps({"code": 401, "msg": "invalid api token"}),
            )
        raise AssertionError(f"unexpected POST {url}")


@pytest.mark.offline
async def test_client_official_bad_request_preserves_response_body(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token-123")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _OfficialBadRequestDispatcher()
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)

    message = str(exc_info.value)
    assert "MinerU official upload URL request" in message
    assert "HTTP 401" in message
    assert "invalid api token" in message


class _OfficialFailedDispatcher(_OfficialDispatcher):
    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        if url == "https://mineru.net/api/v4/extract-results/batch/B-1":
            headers = kwargs.get("headers") or {}
            assert headers["Authorization"] == "Bearer token-123"
            return _FakeResponse(
                text=json.dumps(
                    {
                        "code": 0,
                        "data": {
                            "extract_result": [
                                {
                                    "file_name": "demo.pdf",
                                    "state": "failed",
                                    "err_msg": "bad pdf",
                                }
                            ]
                        },
                    }
                )
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_official_failed_state_raises(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token-123")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _OfficialFailedDispatcher()
    with pytest.raises(RuntimeError, match="bad pdf"):
        await MinerURawClient().download_into(raw, src)


class _LocalFailedDispatcher(_Dispatcher):
    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            return _FakeResponse(text=json.dumps({"task_id": "L-bad"}))
        raise AssertionError(f"unexpected POST {url}")

    def get(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks/L-bad":
            return _FakeResponse(
                text=json.dumps(
                    {"task_id": "L-bad", "status": "failed", "error": "bad pdf"}
                )
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_local_failed_state_raises(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalFailedDispatcher()
    with pytest.raises(RuntimeError, match="bad pdf"):
        await MinerURawClient().download_into(raw, src)


class _LocalRedirectDispatcher(_Dispatcher):
    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            # Proxy/CDN misconfig: redirect with httpx default
            # ``follow_redirects=False`` would otherwise fall through and
            # break with a confusing "missing task_id" downstream.
            return _FakeResponse(
                status_code=302,
                headers={"Location": "http://alt.example/tasks"},
            )
        raise AssertionError(f"unexpected POST {url}")


@pytest.mark.offline
async def test_client_local_redirect_treated_as_error(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalRedirectDispatcher()
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)

    message = str(exc_info.value)
    assert "MinerU local task submission" in message
    assert "HTTP 302" in message


class _LocalBadRequestDispatcher(_Dispatcher):
    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            return _FakeResponse(
                status_code=400,
                text=json.dumps(
                    {
                        "detail": "unsupported file type: .xlsx extension does not match payload"
                    }
                ),
            )
        raise AssertionError(f"unexpected POST {url}")


@pytest.mark.offline
async def test_client_local_bad_request_preserves_response_body(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")

    src = tmp_path / "demo.xlsx"
    src.write_bytes(b"not-really-xlsx")
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalBadRequestDispatcher()
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)

    message = str(exc_info.value)
    assert "MinerU local task submission" in message
    assert "HTTP 400" in message
    assert "unsupported file type" in message
    assert "demo.xlsx" in message


class _LocalConnectErrorDispatcher(_Dispatcher):
    """Backend is down: every request fails at the transport layer."""

    def __init__(self, message: str) -> None:
        self.message = message

    def post(self, url: str, **_: Any) -> _FakeResponse:
        raise _FakeConnectError(self.message)


@pytest.mark.offline
async def test_client_connection_error_is_wrapped_with_engine_context(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transport-level failure (e.g. backend restart) must surface as a
    RuntimeError that names MinerU + the endpoint, so the doc_status error_msg
    is attributable instead of an opaque ``All connection attempts failed``."""
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalConnectErrorDispatcher("All connection attempts failed")
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)

    message = str(exc_info.value)
    assert "MinerU local backend request failed" in message
    assert "http://127.0.0.1:8000" in message
    assert "_FakeConnectError" in message
    assert "All connection attempts failed" in message


@pytest.mark.offline
async def test_client_connection_error_with_empty_message_stays_non_empty(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Some transport errors stringify to an empty message; the wrapped
    RuntimeError must still carry the exception class name and context."""
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalConnectErrorDispatcher("")
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)

    message = str(exc_info.value)
    assert message.strip()
    assert "MinerU local backend request failed" in message
    assert "_FakeConnectError" in message


@pytest.mark.offline
def test_client_mode_specific_endpoint_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.delenv("MINERU_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="MINERU_API_TOKEN"):
        MinerURawClient()

    monkeypatch.setenv("MINERU_API_TOKEN", "x")
    monkeypatch.setenv("MINERU_OFFICIAL_ENDPOINT", "https://mineru.net/api/v4")
    with pytest.raises(ValueError, match="MINERU_OFFICIAL_ENDPOINT"):
        MinerURawClient()

    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.delenv("MINERU_LOCAL_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="MINERU_LOCAL_ENDPOINT"):
        MinerURawClient()

    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000/tasks")
    with pytest.raises(ValueError, match="MINERU_LOCAL_ENDPOINT"):
        MinerURawClient()

    monkeypatch.setenv("MINERU_API_MODE", "custom")
    with pytest.raises(ValueError, match="MINERU_API_MODE"):
        MinerURawClient()


@pytest.mark.offline
@pytest.mark.parametrize(
    ("env_name", "raw_value", "attribute", "expected", "expected_warned_names"),
    [
        ("MINERU_MAX_POLLS", "", "max_polls", 600, set()),
        ("MINERU_MAX_POLLS", "abc", "max_polls", 600, {"MINERU_MAX_POLLS"}),
        ("MINERU_MAX_POLLS", "0", "max_polls", 600, set()),
        ("MINERU_MAX_POLLS", "-3", "max_polls", 600, set()),
        (
            "MINERU_POLL_INTERVAL_SECONDS",
            "",
            "poll_interval",
            2.0,
            set(),
        ),
        (
            "MINERU_POLL_INTERVAL_SECONDS",
            "x",
            "poll_interval",
            2.0,
            {"MINERU_POLL_INTERVAL_SECONDS"},
        ),
        ("MINERU_POLL_INTERVAL_SECONDS", "0", "poll_interval", 0.0, set()),
        ("MINERU_POLL_INTERVAL_SECONDS", "-5", "poll_interval", 2.0, set()),
        (
            "MINERU_POLL_INTERVAL_SECONDS",
            "1e400",
            "poll_interval",
            2.0,
            {"MINERU_POLL_INTERVAL_SECONDS"},
        ),
    ],
)
def test_client_poll_settings_fall_back_without_clamping_zero_interval(
    monkeypatch: pytest.MonkeyPatch,
    lightrag_log_records: list[logging.LogRecord],
    env_name: str,
    raw_value: str,
    attribute: str,
    expected: int | float,
    expected_warned_names: set[str],
) -> None:
    poll_env_names = {"MINERU_MAX_POLLS", "MINERU_POLL_INTERVAL_SECONDS"}
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    for name in poll_env_names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(env_name, raw_value)

    client = MinerURawClient()

    assert getattr(client, attribute) == expected
    warned_names = {
        name
        for record in lightrag_log_records
        if record.levelno == logging.WARNING
        for name in poll_env_names
        if name in record.getMessage()
    }
    assert warned_names == expected_warned_names


# ---------------------------------------------------------------------------
# Manifest is *atomic*: presence implies fully written
# ---------------------------------------------------------------------------


@pytest.mark.offline
async def test_client_manifest_written_atomically(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"X" * 16)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalDispatcher()
    await MinerURawClient().download_into(raw, src)

    # No leftover .tmp marker; only the final _manifest.json should exist.
    leftovers = list(raw.glob("_manifest*"))
    assert leftovers == [raw / "_manifest.json"]


# ---------------------------------------------------------------------------
# Bundle normalization: flat-zip fast path / multi-doc disambiguation
# ---------------------------------------------------------------------------


class _LocalFlatZipDispatcher(_Dispatcher):
    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            return _FakeResponse(text=json.dumps({"task_id": "L-flat"}))
        raise AssertionError(f"unexpected POST {url}")

    def get(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks/L-flat":
            return _FakeResponse(
                text=json.dumps({"task_id": "L-flat", "status": "completed"})
            )
        if url == "http://127.0.0.1:8000/tasks/L-flat/result":
            return _FakeResponse(
                content=_flat_mineru_zip(),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_flat_zip_normalize_is_noop(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zip whose root already has content_list.json + images/ stays flat.
    The manifest must only record the two real files, not a duplicate."""
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDF" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalFlatZipDispatcher()
    manifest = await MinerURawClient().download_into(raw, src)

    assert (raw / "content_list.json").is_file()
    assert (raw / "images" / "img_002.png").read_bytes() == b"\x89PNGflat"
    # Only one image listed in manifest files; no nested duplicate.
    file_paths = sorted(f.path for f in manifest.files)
    assert file_paths == ["images/img_002.png"]


class _LocalMultiDocDispatcher(_Dispatcher):
    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            return _FakeResponse(text=json.dumps({"task_id": "L-multi"}))
        raise AssertionError(f"unexpected POST {url}")

    def get(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks/L-multi":
            return _FakeResponse(
                text=json.dumps({"task_id": "L-multi", "status": "completed"})
            )
        if url == "http://127.0.0.1:8000/tasks/L-multi/result":
            return _FakeResponse(
                content=_multi_doc_mineru_zip(),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_multi_doc_zip_picks_source_stem(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two parse subtrees in the zip: the one whose stem matches the source
    file wins, and the rival's content_list.json must NOT bleed into root."""
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDF" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalMultiDocDispatcher()
    await MinerURawClient().download_into(raw, src)

    content_list = json.loads((raw / "content_list.json").read_text())
    assert content_list[0]["text"] == "the right one"
    # Hoist removes the demo subtree; the unrelated 'other' subtree is left
    # untouched (still nested, no false root content_list).
    assert (raw / "images" / "img_001.png").read_bytes() == b"\x89PNGmulti"
    assert not (raw / "demo").exists()
    assert (raw / "other" / "auto" / "other_content_list.json").is_file()


# ---------------------------------------------------------------------------
# Official mode: multiple non-terminal poll rounds before "done"
# ---------------------------------------------------------------------------


class _OfficialSlowDispatcher(_OfficialDispatcher):
    """Returns pending → running → done across three polls."""

    def get(self, url: str, **_: Any) -> _FakeResponse:
        if url == "https://mineru.net/api/v4/extract-results/batch/B-1":
            self.polls += 1
            if self.polls == 1:
                state = "pending"
            elif self.polls == 2:
                state = "running"
            else:
                state = "done"
            result: dict[str, Any] = {"file_name": "demo.pdf", "state": state}
            if state == "done":
                result["full_zip_url"] = "https://download.example/full.zip"
            return _FakeResponse(
                text=json.dumps({"code": 0, "data": {"extract_result": [result]}})
            )
        if url == "https://download.example/full.zip":
            return _FakeResponse(
                content=_nested_mineru_zip(),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_official_polls_through_non_terminal_states(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token-123")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("MINERU_MAX_POLLS", "5")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDF" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _OfficialSlowDispatcher()
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)
    assert dispatcher.polls == 3
    assert (raw / "content_list.json").is_file()


# ---------------------------------------------------------------------------
# Security: service-returned ids are encoded into a single URL path segment
# (CWE-116). A crafted batch_id / task_id must not break out of the intended
# path or append a query string to the poll/result request.
# ---------------------------------------------------------------------------


class _OfficialInjectionDispatcher(_Dispatcher):
    BATCH_ID = "../batch?x=1"

    def __init__(self) -> None:
        self.seen_get_urls: list[str] = []

    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "https://mineru.net/api/v4/file-urls/batch":
            return _FakeResponse(
                text=json.dumps(
                    {
                        "code": 0,
                        "msg": "ok",
                        "data": {
                            "batch_id": self.BATCH_ID,
                            "file_urls": ["https://upload.example/demo.pdf"],
                        },
                    }
                )
            )
        raise AssertionError(f"unexpected POST {url}")

    def put(self, url: str, **_: Any) -> _FakeResponse:
        if url == "https://upload.example/demo.pdf":
            return _FakeResponse(status_code=200)
        raise AssertionError(f"unexpected PUT {url}")

    def get(self, url: str, **_: Any) -> _FakeResponse:
        self.seen_get_urls.append(url)
        encoded = quote(self.BATCH_ID, safe="")
        if url == f"https://mineru.net/api/v4/extract-results/batch/{encoded}":
            return _FakeResponse(
                text=json.dumps(
                    {
                        "code": 0,
                        "data": {
                            "extract_result": [
                                {
                                    "file_name": "demo.pdf",
                                    "state": "done",
                                    "full_zip_url": "https://download.example/full.zip",
                                }
                            ]
                        },
                    }
                )
            )
        if url == "https://download.example/full.zip":
            return _FakeResponse(
                content=_nested_mineru_zip(),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_official_encodes_batch_id_into_url_path_segment(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token-123")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("MINERU_MAX_POLLS", "5")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _OfficialInjectionDispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    poll_urls = [u for u in dispatcher.seen_get_urls if "extract-results" in u]
    assert poll_urls
    for url in poll_urls:
        assert "..%2Fbatch%3Fx%3D1" in url
        assert "?" not in url
    # The manifest preserves the real, unencoded id for downstream attribution.
    assert manifest.task_id == _OfficialInjectionDispatcher.BATCH_ID


class _LocalInjectionDispatcher(_Dispatcher):
    TASK_ID = "../admin?x=1"

    def __init__(self) -> None:
        self.seen_get_urls: list[str] = []

    def post(self, url: str, **_: Any) -> _FakeResponse:
        if url == "http://127.0.0.1:8000/tasks":
            return _FakeResponse(text=json.dumps({"task_id": self.TASK_ID}))
        raise AssertionError(f"unexpected POST {url}")

    def get(self, url: str, **_: Any) -> _FakeResponse:
        self.seen_get_urls.append(url)
        encoded = quote(self.TASK_ID, safe="")
        if url == f"http://127.0.0.1:8000/tasks/{encoded}":
            return _FakeResponse(
                text=json.dumps({"task_id": self.TASK_ID, "status": "completed"})
            )
        if url == f"http://127.0.0.1:8000/tasks/{encoded}/result":
            return _FakeResponse(
                content=_nested_mineru_zip(),
                headers={"Content-Type": "application/zip"},
            )
        raise AssertionError(f"unexpected GET {url}")


@pytest.mark.offline
async def test_client_local_encodes_task_id_into_url_path_segments(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalInjectionDispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    # Both the poll URL and the result URL must carry the encoded segment.
    assert dispatcher.seen_get_urls
    for url in dispatcher.seen_get_urls:
        assert "..%2Fadmin%3Fx%3D1" in url
        assert "?" not in url
        assert "/admin" not in url
    assert manifest.task_id == _LocalInjectionDispatcher.TASK_ID


@pytest.mark.offline
async def test_client_local_result_bundle_entry_budget_is_enforced(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MinerU's result bundle must go through the shared zip-bomb budget.

    _download_zip previously hand-rolled ZipFile.extractall with only a
    path-traversal check, so a compromised/misbehaving endpoint (the default
    MINERU_ENDPOINT is the remote mineru.net API) could expand a bundle
    unbounded onto disk. It now routes through safe_extract_zip with the
    result_bundle_limits() budget; a low PARSER_RESULT_BUNDLE_MAX_ENTRIES
    trips before anything is written.
    """
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("PARSER_RESULT_BUNDLE_MAX_ENTRIES", "1")  # flat zip has 2

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDF" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalFlatZipDispatcher()
    with pytest.raises(RuntimeError, match="entries"):
        await MinerURawClient().download_into(raw, src)

    # Nothing from the bundle was extracted.
    assert not (raw / "content_list.json").exists()


@pytest.mark.offline
async def test_client_local_result_bundle_byte_budget_is_enforced(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The uncompressed-size gate is live-read too."""
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv(
        "PARSER_RESULT_BUNDLE_MAX_TOTAL_BYTES", "1"
    )  # any real zip trips

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDF" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalFlatZipDispatcher()
    # stream_capped_get has its own separate PARSER_RESULT_BUNDLE_DOWNLOAD_MAX_BYTES
    # budget (unset here, so it stays at its generous default) and does not
    # consult this uncompressed-size cap -- only safe_extract_zip's
    # declared-size check below sees it.
    with pytest.raises(RuntimeError, match="uncompressed size"):
        await MinerURawClient().download_into(raw, src)
    assert not (raw / "content_list.json").exists()


# ---------------------------------------------------------------------------
# content_list candidate selection: an unreadable candidate is skipped
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.parametrize("bad", [b"\xff\xfe", b"[{"], ids=["not_utf8", "malformed"])
def test_select_content_list_candidate_skips_unreadable_candidate(
    tmp_path: Path, bad: bytes
) -> None:
    # Invalid UTF-8 raises UnicodeDecodeError (a ValueError, not an OSError)
    # before json.loads runs. It must be skipped like malformed JSON so the
    # readable candidate wins, instead of aborting the download.
    from lightrag.parser.external.mineru.client import (
        _select_content_list_candidate,
    )

    raw = tmp_path / "demo.mineru_raw"
    broken = raw / "demo" / "auto" / "demo_content_list.json"
    readable = raw / "demo" / "ocr" / "demo_content_list.json"
    broken.parent.mkdir(parents=True)
    readable.parent.mkdir(parents=True)
    broken.write_bytes(bad)
    readable.write_text(json.dumps([{"type": "text", "text": "readable"}]))

    assert _select_content_list_candidate(raw, tmp_path / "demo.pdf") == readable


# ---------------------------------------------------------------------------
# local_v1 mode: MinerU 4.0 V1 uploads -> parse jobs -> files
# ---------------------------------------------------------------------------

_V1_ENDPOINT = "http://127.0.0.1:8000"
_V1_UPLOAD_URL = f"{_V1_ENDPOINT}/v1/uploads/up-1/content"
_V1_COMPLETE_URL = f"{_V1_ENDPOINT}/v1/uploads/up-1/complete"
_V1_JOBS_URL = f"{_V1_ENDPOINT}/v1/parse/jobs"
_V1_POLL_URL = f"{_V1_ENDPOINT}/v1/parse/jobs/job-1"
_V1_FILE_URL = f"{_V1_ENDPOINT}/v1/files/zip-1/content"


class _LocalV1Dispatcher(_Dispatcher):
    """Records every call and asserts API-call auth so a swallowed
    AssertionError cannot hide. PUT/download headers are recorded for the
    test to assert (same-origin vs cross-origin vs anonymous)."""

    def __init__(
        self,
        *,
        token: str | None = "token-v1",
        upload_url: str = _V1_UPLOAD_URL,
        zip_bytes: bytes | None = None,
        dedup: bool = False,
    ) -> None:
        self.token = token
        self.upload_url = upload_url
        self.zip_bytes = v1_result_zip() if zip_bytes is None else zip_bytes
        self.dedup = dedup
        self.calls: list[tuple[str, str]] = []
        self.upload_json: dict | None = None
        self.put_content: Any = None
        self.put_headers: dict | None = None
        self.complete_json: dict | None = None
        self.job_json: dict | None = None
        self.download_headers: dict | None = None
        self.polls = 0
        self.put_status = 200
        self.complete_status = "completed"
        self.poll_states = ["queued", "running", "completed"]
        self.zip_file_id: str | None = "zip-1"
        self.job_error: dict | None = None

    def _check_api_auth(self, headers: Any) -> None:
        headers = headers or {}
        if self.token:
            assert headers.get("Authorization") == f"Bearer {self.token}", headers
        else:
            assert "Authorization" not in headers, headers

    def _poll_response(self) -> _FakeResponse:
        state = self.poll_states[min(self.polls - 1, len(self.poll_states) - 1)]
        file_entry: dict[str, Any] = {
            "file_id": "file-1",
            "name": "demo.pdf",
            "status": state,
        }
        if state in ("completed", "partial") and self.zip_file_id:
            file_entry["output_files"] = {
                "zip": {"file_id": self.zip_file_id, "bytes": len(self.zip_bytes)}
            }
        if self.job_error is not None:
            file_entry["error"] = self.job_error
        return _FakeResponse(
            text=json.dumps({"job_id": "job-1", "status": state, "files": [file_entry]})
        )

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(("POST", url))
        headers = kwargs.get("headers")
        if url == f"{_V1_ENDPOINT}/v1/uploads":
            self._check_api_auth(headers)
            self.upload_json = kwargs.get("json")
            if self.dedup:
                return _FakeResponse(
                    text=json.dumps(
                        {"id": "up-1", "status": "completed", "file": {"id": "file-1"}}
                    )
                )
            return _FakeResponse(
                text=json.dumps(
                    {
                        "id": "up-1",
                        "status": "pending",
                        "upload_url": self.upload_url,
                        "upload_method": "PUT",
                        "upload_headers": {"Content-Type": "application/pdf"},
                    }
                )
            )
        if url == _V1_COMPLETE_URL:
            self._check_api_auth(headers)
            self.complete_json = kwargs.get("json")
            file_rec = {"id": "file-1"} if self.complete_status == "completed" else None
            return _FakeResponse(
                text=json.dumps(
                    {"id": "up-1", "status": self.complete_status, "file": file_rec}
                )
            )
        if url == _V1_JOBS_URL:
            self._check_api_auth(headers)
            self.job_json = kwargs.get("json")
            return _FakeResponse(
                text=json.dumps({"job_id": "job-1", "status": "queued"})
            )
        raise AssertionError(f"unexpected POST {url}")

    def put(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(("PUT", url))
        assert url == self.upload_url, url
        self.put_content = kwargs.get("content")
        self.put_headers = kwargs.get("headers")
        return _FakeResponse(status_code=self.put_status)

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(("GET", url))
        headers = kwargs.get("headers")
        if url == _V1_POLL_URL:
            self._check_api_auth(headers)
            self.polls += 1
            return self._poll_response()
        if url == _V1_FILE_URL:
            self.download_headers = headers
            return _FakeResponse(
                content=self.zip_bytes, headers={"Content-Type": "application/zip"}
            )
        raise AssertionError(f"unexpected GET {url}")


def _set_local_v1_env(
    monkeypatch: pytest.MonkeyPatch, *, token: str | None = "token-v1"
):
    monkeypatch.setenv("MINERU_API_MODE", "local_v1")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", _V1_ENDPOINT)
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("MINERU_MAX_POLLS", "5")
    if token is None:
        monkeypatch.delenv("MINERU_API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("MINERU_API_TOKEN", token)


@pytest.mark.offline
async def test_client_local_v1_round_trip(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    monkeypatch.setenv("MINERU_V1_TIER", "standard")
    monkeypatch.setenv("MINERU_V1_OCR_MODE", "txt")
    monkeypatch.setenv("MINERU_PAGE_RANGES", "1-5,8")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    _, prefixed_hash = compute_size_and_hash(src)
    sha256sum = prefixed_hash.removeprefix("sha256:")
    assert dispatcher.upload_json == {
        "filename": "demo.pdf",
        "bytes": src.stat().st_size,
        "mime_type": "application/pdf",
        "purpose": "parse",
        "sha256sum": sha256sum,
    }
    # PUT streams the raw bytes with Content-Length + server Content-Type +
    # same-origin Bearer.
    assert await _collect_async_bytes(dispatcher.put_content) == src.read_bytes()
    assert dispatcher.put_headers["Content-Length"] == str(src.stat().st_size)
    assert dispatcher.put_headers["Content-Type"] == "application/pdf"
    assert dispatcher.put_headers["Authorization"] == "Bearer token-v1"
    assert dispatcher.complete_json == {"sha256sum": sha256sum}
    # Exact job JSON; forbidden legacy keys must be absent (server extra=forbid).
    assert dispatcher.job_json == {
        "files": [
            {
                "source": {"type": "file_id", "file_id": "file-1"},
                "page_range": "1-5,8",
            }
        ],
        "tier": "standard",
        "ocr_mode": "txt",
        "output_formats": ["zip"],
    }
    for forbidden in (
        "language",
        "enable_table",
        "enable_formula",
        "model_version",
        "is_ocr",
        "backend",
        "parse_method",
        "image_analysis",
        "callback",
    ):
        assert forbidden not in dispatcher.job_json
    assert dispatcher.polls == 3
    assert dispatcher.download_headers["Authorization"] == "Bearer token-v1"

    assert manifest.task_id == "job-1"
    assert manifest.api_mode == "local_v1"
    assert manifest.endpoint_signature == _V1_ENDPOINT
    assert manifest.options_signature.startswith("sha256:")
    content_list = json.loads((raw / "content_list.json").read_text(encoding="utf-8"))
    assert content_list[0]["text"] == "1 Introduction"
    assert content_list[0]["text_level"] == 1
    assert (raw / V1_IMAGE_REL).read_bytes() == V1_IMAGE_BYTES
    assert is_bundle_valid(raw, src) is True


@pytest.mark.offline
async def test_client_local_v1_omits_empty_tier_and_page_range(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    monkeypatch.delenv("MINERU_V1_TIER", raising=False)
    monkeypatch.delenv("MINERU_PAGE_RANGES", raising=False)

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher()
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)

    assert dispatcher.job_json == {
        "files": [{"source": {"type": "file_id", "file_id": "file-1"}}],
        "ocr_mode": "auto",
        "output_formats": ["zip"],
    }
    assert "tier" not in dispatcher.job_json
    assert "page_range" not in dispatcher.job_json["files"][0]


@pytest.mark.offline
async def test_client_local_v1_dedup_skips_put_and_complete(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher(dedup=True)
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    assert not any(method == "PUT" for method, _ in dispatcher.calls)
    assert _V1_COMPLETE_URL not in [url for _, url in dispatcher.calls]
    assert dispatcher.put_content is None
    assert dispatcher.complete_json is None
    assert manifest.task_id == "job-1"
    assert (raw / "content_list.json").is_file()


@pytest.mark.offline
async def test_client_local_v1_cross_origin_upload_url_strips_token(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher(upload_url="https://cdn.example.com/presigned/up-1")
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)

    # Cross-origin pre-signed PUT never receives the credential...
    assert "Authorization" not in dispatcher.put_headers
    assert dispatcher.put_headers["Content-Type"] == "application/pdf"
    # ...while same-origin API calls (asserted in-dispatcher) and the download do.
    assert dispatcher.download_headers["Authorization"] == "Bearer token-v1"


@pytest.mark.offline
async def test_client_local_v1_anonymous_sends_no_authorization(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch, token=None)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher(token=None)
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)

    assert "Authorization" not in (dispatcher.put_headers or {})
    assert "Authorization" not in (dispatcher.download_headers or {})


@pytest.mark.offline
@pytest.mark.parametrize(
    ("poll_states", "zip_file_id", "job_error", "max_polls", "exc", "needle"),
    [
        (["failed"], "zip-1", {"message": "bad pdf"}, "5", RuntimeError, "bad pdf"),
        (
            ["canceled"],
            "zip-1",
            {"message": "cancelled by user"},
            "5",
            RuntimeError,
            "cancelled by user",
        ),
        (
            ["partial"],
            None,
            {"message": "no zip produced"},
            "5",
            RuntimeError,
            "no zip produced",
        ),
        (["completed"], None, None, "5", RuntimeError, "completed without a zip"),
        (["running"], "zip-1", None, "2", TimeoutError, "polling timeout"),
    ],
    ids=["failed", "canceled", "partial_no_zip", "completed_missing_zip", "timeout"],
)
async def test_client_local_v1_poll_error_paths(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
    poll_states: list[str],
    zip_file_id: str | None,
    job_error: dict | None,
    max_polls: str,
    exc: type[Exception],
    needle: str,
) -> None:
    _set_local_v1_env(monkeypatch)
    monkeypatch.setenv("MINERU_MAX_POLLS", max_polls)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher()
    dispatcher.poll_states = poll_states
    dispatcher.zip_file_id = zip_file_id
    dispatcher.job_error = job_error
    _CURRENT.dispatcher = dispatcher
    with pytest.raises(exc, match=needle):
        await MinerURawClient().download_into(raw, src)


class _LocalV1UnauthorizedDispatcher(_LocalV1Dispatcher):
    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        if url == f"{_V1_ENDPOINT}/v1/uploads":
            return _FakeResponse(
                status_code=401,
                text=json.dumps(
                    {"error": {"code": "invalid_api_key", "message": "invalid api key"}}
                ),
            )
        return super().post(url, **kwargs)


@pytest.mark.offline
async def test_client_local_v1_unauthorized_surfaces_detail(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalV1UnauthorizedDispatcher()
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)
    message = str(exc_info.value)
    assert "MinerU local_v1 upload create" in message
    assert "HTTP 401" in message
    assert "invalid api key" in message


@pytest.mark.offline
@pytest.mark.parametrize(
    ("attr", "value", "needle"),
    [
        ("put_status", 500, "MinerU local_v1 file upload"),
        (
            "complete_status",
            "pending",
            "upload complete did not return a completed file",
        ),
    ],
    ids=["put_non_2xx", "complete_not_completed"],
)
async def test_client_local_v1_upload_error_paths(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
    attr: str,
    value: Any,
    needle: str,
) -> None:
    _set_local_v1_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalV1Dispatcher()
    setattr(dispatcher, attr, value)
    _CURRENT.dispatcher = dispatcher
    with pytest.raises(RuntimeError, match=needle):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
async def test_client_local_v1_missing_middle_json_raises(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("markdown.md", "# no middle json")
    _CURRENT.dispatcher = _LocalV1Dispatcher(zip_bytes=buf.getvalue())
    with pytest.raises(RuntimeError, match="missing middle_json.json"):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
async def test_client_local_v1_unsupported_schema_version_raises(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_v1_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    middle = v1_middle_json()
    middle["schema_version"] = "1.0"
    _CURRENT.dispatcher = _LocalV1Dispatcher(zip_bytes=v1_result_zip(middle))
    with pytest.raises(RuntimeError, match="schema_version"):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({}, "MINERU_LOCAL_ENDPOINT"),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/v1"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/v1/uploads"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": _V1_ENDPOINT, "MINERU_V1_TIER": "premium"},
            "MINERU_V1_TIER",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": _V1_ENDPOINT, "MINERU_V1_OCR_MODE": "fast"},
            "MINERU_V1_OCR_MODE",
        ),
    ],
    ids=["missing_endpoint", "v1_suffix", "uploads_suffix", "bad_tier", "bad_ocr_mode"],
)
def test_client_local_v1_construction_validation(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], match: str
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local_v1")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=match):
        MinerURawClient()


# ---------------------------------------------------------------------------
# local_tasks mode: MinerU 4.1+ /v1/tasks JSON manifest -> PUT -> poll -> result_url
# ---------------------------------------------------------------------------

_TASKS_ENDPOINT = "http://127.0.0.1:8000"
_TASKS_CREATE_URL = f"{_TASKS_ENDPOINT}/v1/tasks"
_TASKS_TASK_ID = "job-t1"
_TASKS_UPLOAD_URL = f"{_TASKS_ENDPOINT}/v1/tasks/job-t1/uploads/file-t1"
_TASKS_POLL_URL = f"{_TASKS_ENDPOINT}/v1/tasks/job-t1"
_TASKS_RESULT_URL = f"{_TASKS_ENDPOINT}/v1/files/file-t1/content"


class _LocalTasksDispatcher(_Dispatcher):
    """Records every call and asserts API-call auth so a swallowed
    AssertionError cannot hide. PUT/download headers are recorded for the
    test to assert (same-origin vs cross-origin vs anonymous). Mirrors
    _LocalV1Dispatcher but speaks the 4.1+ tasks protocol: one create POST,
    an optional per-file PUT (no complete call), poll, absolute result_url."""

    def __init__(
        self,
        *,
        token: str | None = "token-tasks",
        upload_url: str = _TASKS_UPLOAD_URL,
        result_url: str = _TASKS_RESULT_URL,
        zip_bytes: bytes | None = None,
        dedup: bool = False,
    ) -> None:
        self.token = token
        self.upload_url = upload_url
        self.result_url = result_url
        self.zip_bytes = v1_result_zip() if zip_bytes is None else zip_bytes
        self.dedup = dedup
        self.calls: list[tuple[str, str]] = []
        self.create_json: dict | None = None
        self.create_kwargs: dict | None = None
        self.put_content: Any = None
        self.put_headers: dict | None = None
        self.download_headers: dict | None = None
        self.polls = 0
        self.create_status = 202
        self.create_error_body: dict | None = None
        self.put_status = 200
        self.put_error_body: dict | None = None
        self.poll_states = ["waiting-file", "pending", "running", "completed"]
        self.result_url_enabled = True
        self.partial_file_status = "failed"
        self.file_error: dict | None = None
        self.task_error: dict | None = None

    def _check_api_auth(self, headers: Any) -> None:
        headers = headers or {}
        if self.token:
            assert headers.get("Authorization") == f"Bearer {self.token}", headers
        else:
            assert "Authorization" not in headers, headers

    def _poll_response(self) -> _FakeResponse:
        state = self.poll_states[min(self.polls - 1, len(self.poll_states) - 1)]
        file_state = self.partial_file_status if state == "partial" else state
        file_entry: dict[str, Any] = {
            "file_id": "file-t1",
            "file_name": "demo.pdf",
            "status": file_state,
        }
        if file_state == "completed" and self.result_url_enabled:
            file_entry["result_url"] = self.result_url
        if self.file_error is not None:
            file_entry["error"] = self.file_error
        payload: dict[str, Any] = {
            "task_id": _TASKS_TASK_ID,
            "status": state,
            "created_at": "2026-12-15T00:00:00+00:00",
            "output_formats": ["default"],
            "progress": {
                "completed": 1 if file_state == "completed" else 0,
                "failed": 1 if file_state == "failed" else 0,
                "total": 1,
            },
            "files": [file_entry],
        }
        if self.task_error is not None:
            payload["error"] = self.task_error
        return _FakeResponse(text=json.dumps(payload))

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(("POST", url))
        if url == _TASKS_CREATE_URL:
            self._check_api_auth(kwargs.get("headers"))
            self.create_json = kwargs.get("json")
            self.create_kwargs = kwargs
            if self.create_status != 202:
                return _FakeResponse(
                    status_code=self.create_status,
                    text=json.dumps(self.create_error_body or {}),
                )
            file_entry: dict[str, Any] = {
                "file_id": "file-t1",
                "file_name": "demo.pdf",
                "status": "pending" if self.dedup else "waiting-file",
            }
            if not self.dedup:
                file_entry["upload"] = {
                    "url": self.upload_url,
                    "headers": {"Content-Type": "application/octet-stream"},
                    "expires_at": 1800003600,
                }
            return _FakeResponse(
                status_code=202,
                text=json.dumps(
                    {
                        "task_id": _TASKS_TASK_ID,
                        "status": "pending" if self.dedup else "waiting-file",
                        "files": [file_entry],
                    }
                ),
            )
        raise AssertionError(f"unexpected POST {url}")

    def put(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(("PUT", url))
        assert url == self.upload_url, url
        self.put_content = kwargs.get("content")
        self.put_headers = kwargs.get("headers")
        if self.put_status != 200:
            return _FakeResponse(
                status_code=self.put_status,
                text=json.dumps(self.put_error_body or {}),
            )
        return _FakeResponse(
            text=json.dumps(
                {"task_id": _TASKS_TASK_ID, "file_id": "file-t1", "status": "pending"}
            )
        )

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.calls.append(("GET", url))
        headers = kwargs.get("headers")
        if url == _TASKS_POLL_URL:
            self._check_api_auth(headers)
            self.polls += 1
            return self._poll_response()
        if url == self.result_url:
            self.download_headers = headers
            return _FakeResponse(
                content=self.zip_bytes, headers={"Content-Type": "application/zip"}
            )
        raise AssertionError(f"unexpected GET {url}")


def _set_local_tasks_env(
    monkeypatch: pytest.MonkeyPatch, *, token: str | None = "token-tasks"
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local_tasks")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", _TASKS_ENDPOINT)
    monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("MINERU_MAX_POLLS", "5")
    if token is None:
        monkeypatch.delenv("MINERU_API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("MINERU_API_TOKEN", token)


@pytest.mark.offline
async def test_client_local_tasks_round_trip(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    monkeypatch.setenv("MINERU_V1_TIER", "standard")
    monkeypatch.setenv("MINERU_V1_OCR_MODE", "txt")
    monkeypatch.setenv("MINERU_PAGE_RANGES", "1-5,8")

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 200)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher()
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    _, prefixed_hash = compute_size_and_hash(src)
    sha256sum = prefixed_hash.removeprefix("sha256:")
    # Exact create JSON; forbidden keys absent (server extra=forbid → 400).
    assert dispatcher.create_json == {
        "files": [
            {
                "file_name": "demo.pdf",
                "bytes": src.stat().st_size,
                "sha256sum": sha256sum,
                "page_range": "1-5,8",
            }
        ],
        "tier": "standard",
        "ocr_mode": "txt",
        "output_formats": ["default"],
    }
    for forbidden in (
        "source",
        "file_id",
        "client_file_id",
        "callback",
        "url",
        "language",
        "enable_table",
        "enable_formula",
        "model_version",
        "is_ocr",
        "backend",
        "parse_method",
        "image_analysis",
    ):
        assert forbidden not in dispatcher.create_json
        assert forbidden not in dispatcher.create_json["files"][0]
    # JSON body path (httpx json= sets Content-Type: application/json), no
    # form/multipart/raw bytes, and no query params on the create URL.
    assert dispatcher.create_kwargs["json"] is not None
    assert dispatcher.create_kwargs["data"] is None
    assert dispatcher.create_kwargs["content"] is None
    assert dispatcher.create_kwargs["files"] is None
    assert dispatcher.calls[0] == ("POST", _TASKS_CREATE_URL)
    assert "?" not in dispatcher.calls[0][1]
    # PUT streams raw bytes with Content-Length + server upload.headers +
    # same-origin Bearer.
    assert await _collect_async_bytes(dispatcher.put_content) == src.read_bytes()
    assert dispatcher.put_headers["Content-Length"] == str(src.stat().st_size)
    assert dispatcher.put_headers["Content-Type"] == "application/octet-stream"
    assert dispatcher.put_headers["Authorization"] == "Bearer token-tasks"
    # waiting-file -> pending -> running -> completed.
    assert dispatcher.polls == 4
    assert dispatcher.download_headers["Authorization"] == "Bearer token-tasks"
    # Exactly one POST (create): NO complete call after the PUT.
    assert sum(1 for method, _ in dispatcher.calls if method == "POST") == 1

    assert manifest.task_id == _TASKS_TASK_ID
    assert manifest.api_mode == "local_tasks"
    assert manifest.endpoint_signature == _TASKS_ENDPOINT
    assert manifest.options_signature.startswith("sha256:")
    content_list = json.loads((raw / "content_list.json").read_text(encoding="utf-8"))
    assert content_list[0]["text"] == "1 Introduction"
    assert content_list[0]["text_level"] == 1
    assert (raw / V1_IMAGE_REL).read_bytes() == V1_IMAGE_BYTES
    assert is_bundle_valid(raw, src) is True


@pytest.mark.offline
async def test_client_local_tasks_omits_empty_tier_and_page_range(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    monkeypatch.delenv("MINERU_V1_TIER", raising=False)
    monkeypatch.delenv("MINERU_PAGE_RANGES", raising=False)

    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher()
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)

    _, prefixed_hash = compute_size_and_hash(src)
    assert dispatcher.create_json == {
        "files": [
            {
                "file_name": "demo.pdf",
                "bytes": src.stat().st_size,
                "sha256sum": prefixed_hash.removeprefix("sha256:"),
            }
        ],
        "ocr_mode": "auto",
        "output_formats": ["default"],
    }
    assert "tier" not in dispatcher.create_json
    assert "page_range" not in dispatcher.create_json["files"][0]


@pytest.mark.offline
async def test_client_local_tasks_dedup_skips_put(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher(dedup=True)
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    # sha256 dedup hit: create returns files[0] pending WITHOUT upload → zero PUT.
    assert not any(method == "PUT" for method, _ in dispatcher.calls)
    assert dispatcher.put_content is None
    assert dispatcher.put_headers is None
    assert manifest.task_id == _TASKS_TASK_ID
    assert (raw / "content_list.json").is_file()


@pytest.mark.offline
async def test_client_local_tasks_cross_origin_upload_and_result_strip_token(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher(
        upload_url="https://cdn.example.com/presigned/t1",
        result_url="https://cdn.example.com/results/t1.zip",
    )
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)

    # Cross-origin signed upload AND result URLs never receive the credential...
    assert "Authorization" not in dispatcher.put_headers
    assert dispatcher.put_headers["Content-Type"] == "application/octet-stream"
    assert "Authorization" not in dispatcher.download_headers
    # ...while same-origin API calls do (asserted in-dispatcher on create/poll).
    assert dispatcher.polls >= 1


@pytest.mark.offline
async def test_client_local_tasks_anonymous_sends_no_authorization(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch, token=None)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher(token=None)
    _CURRENT.dispatcher = dispatcher
    await MinerURawClient().download_into(raw, src)

    assert "Authorization" not in (dispatcher.put_headers or {})
    assert "Authorization" not in (dispatcher.download_headers or {})


@pytest.mark.offline
@pytest.mark.parametrize(
    (
        "poll_states",
        "result_url_enabled",
        "file_error",
        "task_error",
        "max_polls",
        "exc",
        "needle",
    ),
    [
        (
            ["failed"],
            True,
            {"code": "parse_failed", "message": "bad pdf"},
            None,
            "5",
            RuntimeError,
            "parse_failed: bad pdf",
        ),
        (
            ["canceled"],
            True,
            {"code": "canceled", "message": "cancelled by user"},
            None,
            "5",
            RuntimeError,
            "canceled: cancelled by user",
        ),
        (
            ["failed"],
            True,
            None,
            {"code": "internal_error", "message": "server fault"},
            "5",
            RuntimeError,
            "internal_error: server fault",
        ),
        (
            ["partial"],
            False,
            {"code": "parse_failed", "message": "no result produced"},
            None,
            "5",
            RuntimeError,
            "no result produced",
        ),
        (
            ["completed"],
            False,
            None,
            None,
            "5",
            RuntimeError,
            "completed without a result_url",
        ),
        (["running"], True, None, None, "2", TimeoutError, "polling timeout"),
    ],
    ids=[
        "failed",
        "canceled",
        "failed_top_level_error",
        "partial_no_result",
        "completed_missing_result_url",
        "timeout",
    ],
)
async def test_client_local_tasks_poll_error_paths(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
    poll_states: list[str],
    result_url_enabled: bool,
    file_error: dict | None,
    task_error: dict | None,
    max_polls: str,
    exc: type[Exception],
    needle: str,
) -> None:
    _set_local_tasks_env(monkeypatch)
    monkeypatch.setenv("MINERU_MAX_POLLS", max_polls)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher()
    dispatcher.poll_states = poll_states
    dispatcher.result_url_enabled = result_url_enabled
    dispatcher.file_error = file_error
    dispatcher.task_error = task_error
    _CURRENT.dispatcher = dispatcher
    with pytest.raises(exc, match=needle):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("poll_states", "partial_file_status", "expected_polls"),
    [
        # Parent "partial" but files[0] completed with a result_url → use it.
        (["partial"], "completed", 1),
        # An unrecognized parent state must continue, not fail or hang.
        (["some-future-state", "completed"], "failed", 2),
    ],
    ids=["partial_success", "unknown_state_continue"],
)
async def test_client_local_tasks_poll_success_paths(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
    poll_states: list[str],
    partial_file_status: str,
    expected_polls: int,
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher()
    dispatcher.poll_states = poll_states
    dispatcher.partial_file_status = partial_file_status
    _CURRENT.dispatcher = dispatcher
    manifest = await MinerURawClient().download_into(raw, src)

    assert dispatcher.polls == expected_polls
    assert manifest.task_id == _TASKS_TASK_ID
    assert manifest.api_mode == "local_tasks"
    content_list = json.loads((raw / "content_list.json").read_text(encoding="utf-8"))
    assert content_list[0]["text"] == "1 Introduction"
    assert content_list[0]["text_level"] == 1
    assert (raw / V1_IMAGE_REL).read_bytes() == V1_IMAGE_BYTES
    assert is_bundle_valid(raw, src) is True


@pytest.mark.offline
async def test_client_local_tasks_unauthorized_surfaces_detail(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher()
    dispatcher.create_status = 401
    dispatcher.create_error_body = {
        "error": {"code": "invalid_api_key", "message": "invalid api key"}
    }
    _CURRENT.dispatcher = dispatcher
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)
    message = str(exc_info.value)
    assert "MinerU local_tasks task create" in message
    assert "HTTP 401" in message
    assert "invalid api key" in message


@pytest.mark.offline
@pytest.mark.parametrize(
    ("put_status", "put_error_body", "needle"),
    [
        (
            410,
            {"error": {"code": "upload_expired", "message": "upload window expired"}},
            "upload_expired",
        ),
        (
            400,
            {
                "error": {
                    "code": "upload_size_mismatch",
                    "message": "declared bytes differ",
                }
            },
            "upload_size_mismatch",
        ),
        (500, None, "MinerU local_tasks file upload"),
    ],
    ids=["upload_expired_410", "size_mismatch_400", "put_non_2xx"],
)
async def test_client_local_tasks_upload_error_paths(
    tmp_path: Path,
    fake_httpx: type,
    monkeypatch: pytest.MonkeyPatch,
    put_status: int,
    put_error_body: dict | None,
    needle: str,
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    dispatcher = _LocalTasksDispatcher()
    dispatcher.put_status = put_status
    dispatcher.put_error_body = put_error_body
    _CURRENT.dispatcher = dispatcher
    with pytest.raises(RuntimeError) as exc_info:
        await MinerURawClient().download_into(raw, src)
    message = str(exc_info.value)
    assert needle in message
    assert f"HTTP {put_status}" in message
    # No retry: the failed PUT is the only upload attempt.
    assert sum(1 for method, _ in dispatcher.calls if method == "PUT") == 1


@pytest.mark.offline
async def test_client_local_tasks_missing_middle_json_raises(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("markdown.md", "# no middle json")
    _CURRENT.dispatcher = _LocalTasksDispatcher(zip_bytes=buf.getvalue())
    with pytest.raises(RuntimeError, match="missing middle_json.json"):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
async def test_client_local_tasks_unsupported_schema_version_raises(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    middle = v1_middle_json()
    middle["schema_version"] = "1.0"
    _CURRENT.dispatcher = _LocalTasksDispatcher(zip_bytes=v1_result_zip(middle))
    with pytest.raises(RuntimeError, match="schema_version"):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
@pytest.mark.parametrize("upload_name", ["..", "x" * 1025], ids=["dotdot", "too_long"])
async def test_client_local_tasks_rejects_bad_file_name(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch, upload_name: str
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"PDFBYTES" * 50)
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalTasksDispatcher()
    with pytest.raises(ValueError, match="file_name"):
        await MinerURawClient().download_into(raw, src, upload_name=upload_name)


@pytest.mark.offline
async def test_client_local_tasks_empty_file_raises(
    tmp_path: Path, fake_httpx: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_local_tasks_env(monkeypatch)
    src = tmp_path / "demo.pdf"
    src.write_bytes(b"")
    raw = tmp_path / "demo.mineru_raw"
    raw.mkdir()

    _CURRENT.dispatcher = _LocalTasksDispatcher()
    with pytest.raises(ValueError, match="empty"):
        await MinerURawClient().download_into(raw, src)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({}, "MINERU_LOCAL_ENDPOINT"),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/v1"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/v1/tasks"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/tasks"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/file_parse"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": "http://127.0.0.1:8000/health"},
            "MINERU_LOCAL_ENDPOINT",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": _TASKS_ENDPOINT, "MINERU_V1_TIER": "premium"},
            "MINERU_V1_TIER",
        ),
        (
            {"MINERU_LOCAL_ENDPOINT": _TASKS_ENDPOINT, "MINERU_V1_OCR_MODE": "fast"},
            "MINERU_V1_OCR_MODE",
        ),
    ],
    ids=[
        "missing_endpoint",
        "v1_suffix",
        "tasks_suffix",
        "legacy_tasks_suffix",
        "file_parse_suffix",
        "health_suffix",
        "bad_tier",
        "bad_ocr_mode",
    ],
)
def test_client_local_tasks_construction_validation(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], match: str
) -> None:
    monkeypatch.setenv("MINERU_API_MODE", "local_tasks")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=match):
        MinerURawClient()
