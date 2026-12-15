"""MinerU raw bundle downloader.

Supports MinerU's official cloud and self-hosted API protocols and lands the
final parser bundle on disk under ``raw_dir/``:

- ``official`` — MinerU precision API v4: apply for signed upload URL, PUT the
  local file, poll batch results, download ``full_zip_url``.
- ``local`` — self-hosted ``mineru-api`` / ``mineru-router``: submit
  ``POST /tasks``, poll ``GET /tasks/{task_id}``, download
  ``GET /tasks/{task_id}/result``.
- ``local_v1`` — self-hosted MinerU 4.0.x V1 API: ``POST /v1/uploads``
  (sha256 dedup or PUT + complete), ``POST /v1/parse/jobs``, poll
  ``GET /v1/parse/jobs/{job_id}``, download ``GET /v1/files/{id}/content``.
  The 4.0 zip carries no ``content_list.json``; it is rendered locally from
  ``middle_json.json`` (see :func:`_render_v1_content_list`). 4.1 removed
  these routes; use ``local_tasks`` for 4.1+.
- ``local_tasks`` — self-hosted MinerU 4.1–4.4.x Tasks API: ``POST /v1/tasks``
  (JSON manifest, sha256 dedup), per-file ``PUT`` to the returned upload URL
  (no complete call), poll ``GET /v1/tasks/{task_id}``, download the absolute
  ``files[0].result_url``. The zip likewise carries no ``content_list.json``;
  it is rendered locally from ``middle_json.json`` via the same
  :func:`_render_v1_content_list` helper (middle schema 2.0 is stable across
  4.0→4.4). A 4.4.x ``pagination/`` directory is tolerated and bookkept.

Each mode requests a zip result bundle. Archives are extracted under
``raw_dir/`` and normalized so the adapter can read a root-level
``content_list.json``.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import shutil
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlparse

from lightrag.parser.external._common import (
    download_deadline_seconds,
    download_max_bytes,
    download_timeout,
    env_float,
    env_int,
    raise_for_status_with_detail,
    stream_capped_get,
)
from lightrag.parser.external._zip import result_bundle_limits, safe_extract_zip
from lightrag.parser.external.mineru.cache import (
    MinerUParserOptions,
    compute_size_and_hash,
)
from lightrag.parser.external.mineru.content_list_v1 import render_content_list_v1
from lightrag.parser.external.mineru.manifest import (
    Manifest,
    ManifestFile,
    write_manifest,
)
from lightrag.utils import logger

if TYPE_CHECKING:
    import httpx
else:
    try:
        import httpx
    except ImportError:  # pragma: no cover
        httpx = None

CONTENT_LIST_FILENAME = "content_list.json"
DEFAULT_MINERU_API_MODE = "local"
DEFAULT_MINERU_OFFICIAL_ENDPOINT = "https://mineru.net"
DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_MAX_POLLS = 600
VALID_MINERU_API_MODES = {"official", "local", "local_v1", "local_tasks"}
OFFICIAL_DONE_STATES = {"done"}
OFFICIAL_FAILED_STATES = {"failed"}
LOCAL_DONE_STATES = {"completed"}
LOCAL_FAILED_STATES = {"failed"}
LOCAL_V1_FAILED_STATES = {"failed", "canceled"}
LOCAL_TASKS_FAILED_STATES = {"failed", "canceled"}
UPLOAD_CHUNK_SIZE = 1024 * 1024


def _get_by_path(payload: Any, path: str) -> Any:
    """Walk a dotted path through a nested dict; returns None if any segment
    is missing or non-dict."""
    if not path:
        return None
    cur = payload
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _strip_trailing_slash(url: str) -> str:
    return url.rstrip("/")


def _resolve_upload_name(upload_name: str | None, source_file_path: Path) -> str:
    candidate = Path(str(upload_name or "")).name
    return candidate or source_file_path.name


async def _iter_file_bytes(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as fh:
        while True:
            chunk = await asyncio.to_thread(fh.read, UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            yield chunk


def _validate_base_url(
    name: str, endpoint: str, forbidden_segments: tuple[str, ...]
) -> None:
    parsed = urlparse(endpoint)
    path = (parsed.path or "").rstrip("/")
    for segment in forbidden_segments:
        if path.endswith(segment) or f"{segment}/" in path:
            raise ValueError(
                f"{name} must be a base URL, not an API path: {endpoint!r}"
            )


class MinerURawClient:
    """Downloads MinerU bundles into ``raw_dir``.

    Construct once per call (cheap). Reads ``MINERU_*`` env vars at
    construction time. Methods are async and use a single shared httpx
    client across all calls in :meth:`download_into`.

    Implements the MinerU-specific upload + poll + zip download flow
    inline; bundle handling needs the ``result_url`` *and* the
    ``Content-Type`` of the response, which a generic protocol helper
    cannot expose without leaking abstractions.
    """

    def __init__(self, *, overrides: "Mapping[str, Any] | None" = None) -> None:
        self._overrides = overrides or {}
        self.api_mode = (
            os.getenv("MINERU_API_MODE", DEFAULT_MINERU_API_MODE).strip().lower()
        )
        if self.api_mode not in VALID_MINERU_API_MODES:
            allowed = ", ".join(sorted(VALID_MINERU_API_MODES))
            raise ValueError(
                f"MINERU_API_MODE must be one of {allowed}, got {self.api_mode!r}"
            )

        self.official_endpoint = _strip_trailing_slash(
            os.getenv(
                "MINERU_OFFICIAL_ENDPOINT", DEFAULT_MINERU_OFFICIAL_ENDPOINT
            ).strip()
            or DEFAULT_MINERU_OFFICIAL_ENDPOINT
        )
        self.local_endpoint = _strip_trailing_slash(
            os.getenv("MINERU_LOCAL_ENDPOINT", "").strip()
        )
        self.api_token = os.getenv("MINERU_API_TOKEN", "").strip()
        if self.api_mode == "official":
            if not self.api_token:
                raise ValueError(
                    "MINERU_API_TOKEN is required when MINERU_API_MODE=official"
                )
            _validate_base_url(
                "MINERU_OFFICIAL_ENDPOINT",
                self.official_endpoint,
                ("/api/v4", "/api/v4/file-urls/batch", "/api/v4/extract/task"),
            )
            self.endpoint = self.official_endpoint
        elif self.api_mode == "local":
            if not self.local_endpoint:
                raise ValueError(
                    "MINERU_LOCAL_ENDPOINT is required when MINERU_API_MODE=local"
                )
            _validate_base_url(
                "MINERU_LOCAL_ENDPOINT",
                self.local_endpoint,
                ("/tasks", "/file_parse", "/health"),
            )
            self.endpoint = self.local_endpoint
        elif self.api_mode == "local_v1":
            if not self.local_endpoint:
                raise ValueError(
                    "MINERU_LOCAL_ENDPOINT is required when MINERU_API_MODE=local_v1"
                )
            _validate_base_url(
                "MINERU_LOCAL_ENDPOINT",
                self.local_endpoint,
                (
                    "/v1",
                    "/v1/uploads",
                    "/v1/parse/jobs",
                    "/v1/files",
                    "/v1/tasks",
                    "/v1/file_parse",
                    "/v1/health",
                ),
            )
            self.endpoint = self.local_endpoint
        elif self.api_mode == "local_tasks":
            if not self.local_endpoint:
                raise ValueError(
                    "MINERU_LOCAL_ENDPOINT is required when MINERU_API_MODE=local_tasks"
                )
            # Union of the legacy local + local_v1 base-URL guards (D2).
            # "/v1" already rejects every /v1/* subpath; the explicit entries
            # keep parity with the two legacy branches' guard lists.
            _validate_base_url(
                "MINERU_LOCAL_ENDPOINT",
                self.local_endpoint,
                (
                    "/v1",
                    "/v1/uploads",
                    "/v1/parse/jobs",
                    "/v1/files",
                    "/v1/tasks",
                    "/v1/file_parse",
                    "/v1/health",
                    "/tasks",
                    "/file_parse",
                    "/health",
                ),
            )
            self.endpoint = self.local_endpoint
        # 0 is valid (poll without sleeping); a negative interval is not.
        poll_interval = env_float(
            "MINERU_POLL_INTERVAL_SECONDS", DEFAULT_POLL_INTERVAL_SECONDS
        )
        self.poll_interval = (
            poll_interval if poll_interval >= 0 else DEFAULT_POLL_INTERVAL_SECONDS
        )
        # 600 * 2s client-side sleep ≈ 20 min worst case; raise for very large PDFs.
        max_polls = env_int("MINERU_MAX_POLLS", DEFAULT_MAX_POLLS)
        self.max_polls = max_polls if max_polls > 0 else DEFAULT_MAX_POLLS
        self.engine_version = os.getenv("MINERU_ENGINE_VERSION", "").strip()

        options = MinerUParserOptions.from_env(
            api_mode=self.api_mode, overrides=self._overrides
        )
        self._parser_options = options
        self.model_version = options.model_version
        self.language = options.language
        self.enable_table = options.enable_table
        self.enable_formula = options.enable_formula
        self.is_ocr = options.is_ocr
        self.page_ranges = options.page_ranges
        self.local_backend = options.local_backend
        self.local_parse_method = options.local_parse_method
        self.local_image_analysis = options.local_image_analysis
        self.local_start_page_id = options.local_start_page_id
        self.local_end_page_id = options.local_end_page_id
        self.v1_tier = options.v1_tier
        self.v1_ocr_mode = options.v1_ocr_mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def download_into(
        self,
        raw_dir: Path,
        source_file_path: Path,
        *,
        upload_name: str | None = None,
    ) -> Manifest:
        """Download a fresh bundle and write the manifest.

        Pre-condition: caller cleared ``raw_dir`` contents (recommended via
        :func:`clear_dir_contents`). This method does NOT clean the
        directory itself — leaving that to the caller keeps cache miss
        semantics explicit at the parse_mineru entry point.

        Returns the :class:`Manifest` describing the bundle.
        """
        if httpx is None:
            raise RuntimeError("httpx is required for MinerU parsing but not installed")
        raw_dir.mkdir(parents=True, exist_ok=True)
        resolved_upload_name = _resolve_upload_name(upload_name, source_file_path)

        timeout = httpx.Timeout(120.0, connect=30.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                if self.api_mode == "official":
                    task_id = await self._download_official(
                        client, source_file_path, raw_dir, resolved_upload_name
                    )
                elif self.api_mode == "local_v1":
                    task_id = await self._download_local_v1(
                        client, source_file_path, raw_dir, resolved_upload_name
                    )
                elif self.api_mode == "local_tasks":
                    task_id = await self._download_local_tasks(
                        client, source_file_path, raw_dir, resolved_upload_name
                    )
                else:
                    task_id = await self._download_local(
                        client, source_file_path, raw_dir, resolved_upload_name
                    )
        except httpx.RequestError as exc:
            # Transport-level failures (connection refused/reset, server
            # disconnect, read/connect timeout) bubble up from httpx with an
            # opaque, sometimes empty message like "All connection attempts
            # failed" that gives no hint the parse engine was MinerU. HTTP
            # status errors and protocol errors already raise context-rich
            # RuntimeErrors via raise_for_status_with_detail, so they stay
            # untouched. Re-raise with the engine + endpoint and the exception
            # class name so the doc_status error_msg is always non-empty and
            # clearly attributable to the MinerU backend.
            raise RuntimeError(
                f"MinerU {self.api_mode} backend request failed "
                f"(endpoint={self.endpoint}): {type(exc).__name__}: {exc}"
            ) from exc

        self._normalize_raw_bundle(raw_dir, source_file_path, resolved_upload_name)
        return self._build_and_write_manifest(
            raw_dir, source_file_path, task_id, resolved_upload_name
        )

    # ------------------------------------------------------------------
    # Upload + poll
    # ------------------------------------------------------------------

    def _official_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_token}",
        }

    def _official_payload(self, upload_name: str) -> dict[str, Any]:
        file_entry: dict[str, Any] = {"name": upload_name}
        if self.is_ocr:
            file_entry["is_ocr"] = True
        if self.page_ranges:
            file_entry["page_ranges"] = self.page_ranges
        return {
            "files": [file_entry],
            "model_version": self.model_version,
            "language": self.language,
            "enable_table": self.enable_table,
            "enable_formula": self.enable_formula,
        }

    async def _download_official(
        self,
        client: "httpx.AsyncClient",
        source_file_path: Path,
        raw_dir: Path,
        upload_name: str,
    ) -> str:
        apply_url = f"{self.official_endpoint}/api/v4/file-urls/batch"
        resp = await client.post(
            apply_url,
            headers=self._official_headers(),
            json=self._official_payload(upload_name),
        )
        raise_for_status_with_detail(resp, "MinerU official upload URL request")
        payload = resp.json() if resp.text else {}
        self._raise_if_official_error(payload, "MinerU official upload URL request")
        data = payload.get("data") if isinstance(payload, dict) else {}
        batch_id = str((data or {}).get("batch_id") or "")
        file_urls = (data or {}).get("file_urls") or []
        if not batch_id or not isinstance(file_urls, list) or not file_urls:
            raise RuntimeError(
                f"MinerU official upload URL response missing batch_id/file_urls: "
                f"{payload}"
            )

        first_file_url = file_urls[0]
        if isinstance(first_file_url, dict):
            upload_url = str(
                first_file_url.get("url") or first_file_url.get("file_url") or ""
            )
        else:
            upload_url = str(first_file_url)
        if not upload_url:
            raise RuntimeError(
                f"MinerU official upload URL response had an empty upload URL: "
                f"{payload}"
            )
        upload_resp = await client.put(
            upload_url,
            content=_iter_file_bytes(source_file_path),
            headers={"Content-Length": str(source_file_path.stat().st_size)},
        )
        raise_for_status_with_detail(upload_resp, "MinerU official file upload")

        result_url = await self._poll_official_batch(client, batch_id, upload_name)
        await self._download_zip(client, result_url, raw_dir)
        return batch_id

    async def _poll_official_batch(
        self,
        client: "httpx.AsyncClient",
        batch_id: str,
        upload_name: str,
    ) -> str:
        encoded_batch_id = quote(batch_id, safe="")
        poll_url = (
            f"{self.official_endpoint}/api/v4/extract-results/batch/{encoded_batch_id}"
        )
        for _ in range(self.max_polls):
            await asyncio.sleep(self.poll_interval)
            resp = await client.get(poll_url, headers=self._official_headers())
            raise_for_status_with_detail(resp, "MinerU official batch poll")
            payload = resp.json() if resp.text else {}
            self._raise_if_official_error(payload, "MinerU official batch poll")
            results = _get_by_path(payload, "data.extract_result")
            if isinstance(results, dict):
                results = [results]
            if not isinstance(results, list):
                continue

            selected = _select_official_extract_result(results, upload_name)
            if selected is None:
                continue
            state = str(selected.get("state") or "").lower()
            if state in OFFICIAL_DONE_STATES:
                full_zip_url = str(selected.get("full_zip_url") or "")
                if not full_zip_url:
                    raise RuntimeError(
                        f"MinerU official batch {batch_id} is done but has no "
                        f"full_zip_url: {selected}"
                    )
                return full_zip_url
            if state in OFFICIAL_FAILED_STATES:
                err = selected.get("err_msg") or selected.get("error") or selected
                raise RuntimeError(
                    f"MinerU official parse failed for batch {batch_id}: {err}"
                )

        raise TimeoutError(f"MinerU official batch polling timeout: {batch_id}")

    def _raise_if_official_error(self, payload: Any, operation: str) -> None:
        if not isinstance(payload, dict):
            raise RuntimeError(f"{operation} returned non-object payload: {payload!r}")
        code = payload.get("code", 0)
        if code not in (0, "0", None):
            raise RuntimeError(
                f"{operation} failed: code={code} msg={payload.get('msg')!r}"
            )

    def _local_form_data(self) -> dict[str, str]:
        return {
            "lang_list": self.language,
            "backend": self.local_backend,
            "parse_method": self.local_parse_method,
            "formula_enable": _bool_form(self.enable_formula),
            "table_enable": _bool_form(self.enable_table),
            "image_analysis": _bool_form(self.local_image_analysis),
            "return_md": "true",
            "return_middle_json": "true",
            "return_model_output": "true",
            "return_content_list": "true",
            "return_images": "true",
            "response_format_zip": "true",
            "return_original_file": "true",
            "start_page_id": str(self.local_start_page_id),
            "end_page_id": str(self.local_end_page_id),
        }

    async def _download_local(
        self,
        client: "httpx.AsyncClient",
        source_file_path: Path,
        raw_dir: Path,
        upload_name: str,
    ) -> str:
        submit_url = f"{self.local_endpoint}/tasks"
        # Keep data as a Mapping so httpx 0.28 builds an async MultipartStream
        # and reads the file handle in chunks instead of buffering the payload.
        with source_file_path.open("rb") as fh:
            files = {"files": (upload_name, fh, "application/octet-stream")}
            resp = await client.post(
                submit_url,
                data=self._local_form_data(),
                files=files,
            )
        raise_for_status_with_detail(
            resp,
            f"MinerU local task submission for {upload_name!r}",
        )
        payload = resp.json() if resp.text else {}
        task_id = str(payload.get("task_id") or "")
        if not task_id:
            raise RuntimeError(
                f"MinerU local /tasks response missing task_id: {payload}"
            )

        await self._poll_local_task(client, task_id)
        await self._download_zip(
            client,
            f"{self.local_endpoint}/tasks/{quote(task_id, safe='')}/result",
            raw_dir,
        )
        return task_id

    async def _poll_local_task(
        self,
        client: "httpx.AsyncClient",
        task_id: str,
    ) -> None:
        # ``task_id`` is service-returned; encode it as a single path segment so
        # a crafted value can't break out of ``/tasks/{id}``. The raw value is
        # kept for the error/timeout messages below where the real ID matters.
        poll_url = f"{self.local_endpoint}/tasks/{quote(task_id, safe='')}"
        for _ in range(self.max_polls):
            await asyncio.sleep(self.poll_interval)
            resp = await client.get(poll_url)
            raise_for_status_with_detail(resp, "MinerU local task poll")
            payload = resp.json() if resp.text else {}
            status = str(payload.get("status") or "").lower()
            if status in LOCAL_DONE_STATES:
                return
            if status in LOCAL_FAILED_STATES:
                err = payload.get("error") or payload.get("message") or payload
                raise RuntimeError(
                    f"MinerU local parse failed for task {task_id}: {err}"
                )

        raise TimeoutError(f"MinerU local task polling timeout: {task_id}")

    # ------------------------------------------------------------------
    # local_v1: MinerU 4.0.x V1 upload -> parse job -> file download
    # ------------------------------------------------------------------

    def _local_v1_headers(self) -> dict[str, str]:
        if self.api_token:
            return {"Authorization": f"Bearer {self.api_token}"}
        return {}

    async def _download_local_v1(
        self,
        client: "httpx.AsyncClient",
        source_file_path: Path,
        raw_dir: Path,
        upload_name: str,
    ) -> str:
        size, prefixed_hash = compute_size_and_hash(source_file_path)
        sha256sum = prefixed_hash.removeprefix("sha256:")
        resp = await client.post(
            f"{self.endpoint}/v1/uploads",
            headers=self._local_v1_headers(),
            json={
                "filename": upload_name,
                "bytes": size,
                "mime_type": mimetypes.guess_type(upload_name)[0]
                or "application/octet-stream",
                "purpose": "parse",
                "sha256sum": sha256sum,
            },
        )
        raise_for_status_with_detail(resp, "MinerU local_v1 upload create")
        upload_payload = resp.json() if resp.text else {}
        file_id = await self._local_v1_upload_file(
            client, upload_payload, source_file_path, size, sha256sum
        )
        job_id = await self._local_v1_create_job(client, file_id)
        zip_file_id = await self._poll_local_v1_job(client, job_id)
        await self._download_local_v1_zip(client, zip_file_id, raw_dir)
        _render_v1_content_list(raw_dir)
        return job_id

    async def _local_v1_upload_file(
        self,
        client: "httpx.AsyncClient",
        upload_payload: dict[str, Any],
        source_file_path: Path,
        size: int,
        sha256sum: str,
    ) -> str:
        status = str(upload_payload.get("status") or "")
        if status == "completed":
            # sha256 dedup hit: the server already holds the blob and minted a
            # new FileRecord over it — no PUT, no complete.
            file_id = str((upload_payload.get("file") or {}).get("id") or "")
            if not file_id:
                raise RuntimeError(
                    "MinerU local_v1 upload completed without a file id: "
                    f"{upload_payload}"
                )
            return file_id
        if status != "pending":
            raise RuntimeError(
                f"MinerU local_v1 upload create returned unexpected status "
                f"{status!r}: {upload_payload}"
            )
        upload_url = str(upload_payload.get("upload_url") or "")
        upload_id = str(upload_payload.get("id") or "")
        if not upload_url or not upload_id:
            raise RuntimeError(
                "MinerU local_v1 upload create response missing upload_url/id: "
                f"{upload_payload}"
            )
        headers = dict(upload_payload.get("upload_headers") or {})
        # D8: forward the Bearer token only to a same-origin upload URL; a
        # cross-origin pre-signed URL must never receive the credential.
        if self.api_token and _url_origin(upload_url) == _url_origin(self.endpoint):
            headers["Authorization"] = f"Bearer {self.api_token}"
        headers["Content-Length"] = str(size)
        put_resp = await client.put(
            upload_url,
            content=_iter_file_bytes(source_file_path),
            headers=headers,
        )
        raise_for_status_with_detail(put_resp, "MinerU local_v1 file upload")
        complete_resp = await client.post(
            f"{self.endpoint}/v1/uploads/{quote(upload_id, safe='')}/complete",
            headers=self._local_v1_headers(),
            json={"sha256sum": sha256sum},
        )
        raise_for_status_with_detail(complete_resp, "MinerU local_v1 upload complete")
        complete_payload = complete_resp.json() if complete_resp.text else {}
        file_id = str((complete_payload.get("file") or {}).get("id") or "")
        if complete_payload.get("status") != "completed" or not file_id:
            raise RuntimeError(
                "MinerU local_v1 upload complete did not return a completed file: "
                f"{complete_payload}"
            )
        return file_id

    async def _local_v1_create_job(
        self,
        client: "httpx.AsyncClient",
        file_id: str,
    ) -> str:
        # The 4.0 job model is extra="forbid": send ONLY files/tier/ocr_mode/
        # output_formats. language/enable_table/enable_formula/model_version/
        # backend/parse_method/callback do not exist and would 400.
        file_entry: dict[str, Any] = {
            "source": {"type": "file_id", "file_id": file_id}
        }
        if self.page_ranges:
            file_entry["page_range"] = self.page_ranges
        payload: dict[str, Any] = {"files": [file_entry]}
        if self.v1_tier:
            payload["tier"] = self.v1_tier
        payload["ocr_mode"] = self.v1_ocr_mode
        payload["output_formats"] = ["zip"]
        resp = await client.post(
            f"{self.endpoint}/v1/parse/jobs",
            headers=self._local_v1_headers(),
            json=payload,
        )
        raise_for_status_with_detail(resp, "MinerU local_v1 parse job create")
        body = resp.json() if resp.text else {}
        job_id = str(body.get("job_id") or "")
        if not job_id:
            raise RuntimeError(
                f"MinerU local_v1 /v1/parse/jobs response missing job_id: {body}"
            )
        return job_id

    async def _poll_local_v1_job(
        self,
        client: "httpx.AsyncClient",
        job_id: str,
    ) -> str:
        poll_url = f"{self.endpoint}/v1/parse/jobs/{quote(job_id, safe='')}"
        for _ in range(self.max_polls):
            await asyncio.sleep(self.poll_interval)
            resp = await client.get(poll_url, headers=self._local_v1_headers())
            raise_for_status_with_detail(resp, "MinerU local_v1 parse job poll")
            payload = resp.json() if resp.text else {}
            status = str(payload.get("status") or "").lower()
            files = payload.get("files") or []
            first = (
                files[0]
                if isinstance(files, list) and files and isinstance(files[0], dict)
                else {}
            )
            if status in ("completed", "partial"):
                zip_file_id = str(_get_by_path(first, "output_files.zip.file_id") or "")
                if zip_file_id:
                    return zip_file_id
                if status == "completed":
                    raise RuntimeError(
                        f"MinerU local_v1 job {job_id} completed without a zip "
                        f"output: {first}"
                    )
                err = first.get("error") or first.get("message") or first
                raise RuntimeError(
                    f"MinerU local_v1 parse failed for job {job_id} (partial): {err}"
                )
            if status in LOCAL_V1_FAILED_STATES:
                err = (
                    first.get("error")
                    or payload.get("error")
                    or payload.get("message")
                    or payload
                )
                raise RuntimeError(
                    f"MinerU local_v1 parse failed for job {job_id}: {err}"
                )
            # queued / running / unknown -> keep polling.

        raise TimeoutError(f"MinerU local_v1 parse job polling timeout: {job_id}")

    async def _download_local_v1_zip(
        self,
        client: "httpx.AsyncClient",
        zip_file_id: str,
        raw_dir: Path,
    ) -> None:
        url = f"{self.endpoint}/v1/files/{quote(zip_file_id, safe='')}/content"
        if not self.api_token:
            await self._download_zip(client, url, raw_dir)
            return
        # stream_capped_get builds its own request headers, so the shared
        # client's default headers are the only seam to carry Bearer into the
        # existing _download_zip without touching _common.py. Scoped to this
        # same-origin download: set here, removed in finally, never present
        # during the (possibly cross-origin) upload PUT.
        client.headers["Authorization"] = f"Bearer {self.api_token}"
        try:
            await self._download_zip(client, url, raw_dir)
        finally:
            del client.headers["Authorization"]

    # ------------------------------------------------------------------
    # local_tasks: MinerU 4.1+ /v1/tasks JSON manifest -> PUT -> poll -> result_url
    # ------------------------------------------------------------------

    async def _download_local_tasks(
        self,
        client: "httpx.AsyncClient",
        source_file_path: Path,
        raw_dir: Path,
        upload_name: str,
    ) -> str:
        size, prefixed_hash = compute_size_and_hash(source_file_path)
        if size <= 0:
            raise ValueError(
                f"MinerU local_tasks source file is empty: {source_file_path}"
            )
        sha256sum = prefixed_hash.removeprefix("sha256:")
        file_name = Path(upload_name).name
        if file_name in ("", ".", "..") or len(file_name) > 1024:
            raise ValueError(
                "MinerU local_tasks file_name must be a basename of 1-1024 "
                f"characters (not '.'/'..'), got {file_name!r}"
            )
        task_id, first_file = await self._local_tasks_create(
            client, file_name, size, sha256sum
        )
        await self._local_tasks_upload_file(client, first_file, source_file_path, size)
        result_url = await self._poll_local_tasks(client, task_id)
        await self._download_local_tasks_zip(client, result_url, raw_dir)
        _render_v1_content_list(raw_dir)
        return task_id

    async def _local_tasks_create(
        self,
        client: "httpx.AsyncClient",
        file_name: str,
        size: int,
        sha256sum: str,
    ) -> tuple[str, dict[str, Any]]:
        # 4.1+ create is extra="forbid" JSON: send ONLY files/tier/ocr_mode/
        # output_formats. source/file_id/client_file_id/callback/url/language/
        # enable_table/enable_formula/model_version do not exist and would 400.
        # output_formats is fixed ["default"] — the only format yielding the
        # middle_json bundle the renderer consumes. httpx json= sets
        # Content-Type: application/json; no query params are sent.
        file_entry: dict[str, Any] = {
            "file_name": file_name,
            "bytes": size,
            "sha256sum": sha256sum,
        }
        if self.page_ranges:
            file_entry["page_range"] = self.page_ranges
        payload: dict[str, Any] = {"files": [file_entry]}
        if self.v1_tier:
            payload["tier"] = self.v1_tier
        payload["ocr_mode"] = self.v1_ocr_mode
        payload["output_formats"] = ["default"]
        resp = await client.post(
            f"{self.endpoint}/v1/tasks",
            headers=self._local_v1_headers(),
            json=payload,
        )
        raise_for_status_with_detail(resp, "MinerU local_tasks task create")
        body = resp.json() if resp.text else {}
        task_id = str(body.get("task_id") or "")
        files = body.get("files") or []
        first = (
            files[0]
            if isinstance(files, list) and files and isinstance(files[0], dict)
            else {}
        )
        if not task_id or not first:
            raise RuntimeError(
                f"MinerU local_tasks /v1/tasks response missing task_id/files: {body}"
            )
        return task_id, first

    async def _local_tasks_upload_file(
        self,
        client: "httpx.AsyncClient",
        first_file: dict[str, Any],
        source_file_path: Path,
        size: int,
    ) -> None:
        upload = first_file.get("upload")
        if not isinstance(upload, dict) or not upload:
            # sha256 dedup hit (file already pending) or server-side preparing:
            # no upload action offered, so there is nothing to PUT.
            return
        upload_url = str(upload.get("url") or "")
        if not upload_url:
            raise RuntimeError(
                f"MinerU local_tasks upload descriptor missing url: {first_file}"
            )
        headers = dict(upload.get("headers") or {})
        # D7: Bearer only to a same-origin upload URL; a cross-origin signed
        # URL must never receive the credential.
        if self.api_token and _url_origin(upload_url) == _url_origin(self.endpoint):
            headers["Authorization"] = f"Bearer {self.api_token}"
        headers["Content-Length"] = str(size)
        put_resp = await client.put(
            upload_url,
            content=_iter_file_bytes(source_file_path),
            headers=headers,
        )
        raise_for_status_with_detail(put_resp, "MinerU local_tasks file upload")
        # No complete call: a successful PUT auto-queues the file
        # (waiting-file -> pending); the receipt status may already be running.

    async def _poll_local_tasks(
        self,
        client: "httpx.AsyncClient",
        task_id: str,
    ) -> str:
        poll_url = f"{self.endpoint}/v1/tasks/{quote(task_id, safe='')}"
        for _ in range(self.max_polls):
            await asyncio.sleep(self.poll_interval)
            resp = await client.get(poll_url, headers=self._local_v1_headers())
            raise_for_status_with_detail(resp, "MinerU local_tasks task poll")
            payload = resp.json() if resp.text else {}
            status = str(payload.get("status") or "").lower()
            files = payload.get("files") or []
            first = (
                files[0]
                if isinstance(files, list) and files and isinstance(files[0], dict)
                else {}
            )
            if status == "completed":
                result_url = str(first.get("result_url") or "")
                if not result_url:
                    raise RuntimeError(
                        f"MinerU local_tasks task {task_id} completed without a "
                        f"result_url: {first}"
                    )
                return result_url
            if status == "partial":
                if str(first.get("status") or "").lower() == "completed":
                    result_url = str(first.get("result_url") or "")
                    if result_url:
                        return result_url
                err = _tasks_error_text(first.get("error")) or first
                raise RuntimeError(
                    f"MinerU local_tasks parse failed for task {task_id} "
                    f"(partial): {err}"
                )
            if status in LOCAL_TASKS_FAILED_STATES:
                err = (
                    _tasks_error_text(first.get("error"))
                    or _tasks_error_text(payload.get("error"))
                    or payload
                )
                raise RuntimeError(
                    f"MinerU local_tasks parse failed for task {task_id}: {err}"
                )
            # waiting-file / pending / running / unknown -> keep polling.

        raise TimeoutError(f"MinerU local_tasks task polling timeout: {task_id}")

    async def _download_local_tasks_zip(
        self,
        client: "httpx.AsyncClient",
        result_url: str,
        raw_dir: Path,
    ) -> None:
        # result_url is absolute and fetched as-is (never appended to base).
        # D7: Bearer only when same-origin; a cross-origin signed result URL
        # must never receive the credential. The scoped client.headers seam
        # mirrors _download_local_v1_zip (stream_capped_get builds its own
        # request headers, so client defaults are the only way to carry Bearer
        # into the existing _download_zip without touching _common.py).
        if not self.api_token or _url_origin(result_url) != _url_origin(self.endpoint):
            await self._download_zip(client, result_url, raw_dir)
            return
        client.headers["Authorization"] = f"Bearer {self.api_token}"
        try:
            await self._download_zip(client, result_url, raw_dir)
        finally:
            del client.headers["Authorization"]

    async def _download_zip(
        self,
        client: "httpx.AsyncClient",
        result_url: str,
        raw_dir: Path,
        resp: Any = None,
    ) -> None:
        """Download (or re-use already-fetched response) and extract."""
        max_entries, max_total_bytes = result_bundle_limits()
        if resp is None or not hasattr(resp, "content"):
            # Stream-capped, not client.get(): a plain get() fully buffers
            # the response before returning regardless of size, so a
            # compromised/misbehaving endpoint could hold an arbitrarily
            # large body in memory before safe_extract_zip's checks below
            # ever run. Streaming lets an oversized response be rejected
            # mid-download. Wrapped in a wall-clock deadline too — the
            # per-read httpx.Timeout(120.0, ...) set around this client only
            # bounds a single socket operation, so a peer trickling one byte
            # per interval can reset it indefinitely; the deadline bounds
            # the whole download regardless of how it stalls.
            try:
                async with download_timeout(download_deadline_seconds()):
                    resp, body = await stream_capped_get(
                        client,
                        result_url,
                        max_bytes=download_max_bytes(),
                        operation="MinerU result bundle download",
                    )
            except asyncio.TimeoutError as exc:
                # No result_url here (or below in raise_for_status_with_detail's
                # operation label) -- an official-mode full_zip_url is a
                # cloud-storage link that may carry a signed access token in
                # its query string, and this text can end up persisted into
                # doc_status.error_msg or logs.
                raise RuntimeError(
                    "MinerU result bundle download exceeded its wall-clock deadline"
                ) from exc
            raise_for_status_with_detail(
                resp, "MinerU result bundle download", body=body
            )
        else:
            body = resp.content
        # Safe-extract with the shared result-bundle budget: refuse path
        # traversal / absolute entries AND cap declared entry count / total
        # uncompressed size. The default MINERU_ENDPOINT is the remote
        # mineru.net API, so a compromised or misbehaving endpoint returning a
        # zip declaring gigabytes must not expand unbounded onto disk — the same
        # defense-in-depth the docling path applies.
        safe_extract_zip(
            body,
            raw_dir,
            max_entries=max_entries,
            max_total_bytes=max_total_bytes,
        )

        # Normalize: if the zip nested everything under a single top-level
        # dir, hoist its contents up so content_list.json sits at raw_dir
        # root. This matches the common MinerU bundle layout.
        self._maybe_hoist_single_subdir(raw_dir)

    def _maybe_hoist_single_subdir(self, raw_dir: Path) -> None:
        entries = [p for p in raw_dir.iterdir() if p.name != "_manifest.json"]
        if len(entries) != 1 or not entries[0].is_dir():
            return
        sub = entries[0]
        # MinerU nests output as <doc>/<parse_method>/, so a document named
        # after its parse method (auto.pdf -> auto/auto/) has a child sharing
        # sub's name, which cannot be renamed onto sub itself. Leave such a
        # bundle nested: _normalize_raw_bundle hoists the parse directory.
        if (sub / sub.name).exists():
            return
        for child in list(sub.iterdir()):
            child.rename(raw_dir / child.name)
        try:
            sub.rmdir()
        except OSError:
            pass

    def _normalize_raw_bundle(
        self,
        raw_dir: Path,
        source_file_path: Path,
        upload_name: str | None = None,
    ) -> None:
        """Ensure a downloaded bundle has root-level ``content_list.json``.

        Official and local MinerU zip archives commonly place parser outputs at
        ``<doc>/<parse_method>/<doc>_content_list.json``. The adapter consumes a
        canonical root ``content_list.json`` plus optional root ``images/``.

        After hoisting we delete the nested originals so the manifest does not
        bookkeep two copies (and disk usage doesn't double for big bundles).
        Sibling artifacts of the parse subdir (``*.md``, ``middle.json`` etc.)
        are also hoisted to ``raw_dir`` root for easier diagnostics.
        """
        if (raw_dir / CONTENT_LIST_FILENAME).is_file():
            return

        candidate = _select_content_list_candidate(
            raw_dir, source_file_path, upload_name
        )
        if candidate is None:
            return

        source_dir = candidate.parent
        target_root = raw_dir.resolve()
        # Guard: never hoist from above raw_dir (defensive — candidate already
        # comes from rglob inside raw_dir, but cheap to verify).
        try:
            source_dir.resolve().relative_to(target_root)
        except ValueError:
            shutil.copy2(candidate, raw_dir / CONTENT_LIST_FILENAME)
            return

        # Move the critical file first; then hoist sibling files/dirs that
        # don't already exist at raw_dir root.
        shutil.move(str(candidate), str(raw_dir / CONTENT_LIST_FILENAME))
        for entry in list(source_dir.iterdir()):
            target = raw_dir / entry.name
            if target.exists():
                continue
            shutil.move(str(entry), str(target))

        # Best-effort cleanup of the now-empty parse subtree.
        cursor = source_dir
        while cursor != raw_dir and cursor.is_dir():
            try:
                cursor.rmdir()
            except OSError:
                break
            cursor = cursor.parent

    # ------------------------------------------------------------------
    # Manifest construction
    # ------------------------------------------------------------------

    def _build_and_write_manifest(
        self,
        raw_dir: Path,
        source_file_path: Path,
        task_id: str,
        upload_name: str,
    ) -> Manifest:
        source_size, source_hash = compute_size_and_hash(source_file_path)

        # Critical file — required.
        crit_path = raw_dir / CONTENT_LIST_FILENAME
        if not crit_path.is_file():
            raise RuntimeError(
                f"MinerU bundle missing required {CONTENT_LIST_FILENAME} "
                f"after download (raw_dir={raw_dir})"
            )
        crit_size, crit_hash = compute_size_and_hash(crit_path)

        # Other files.
        others: list[ManifestFile] = []
        total = crit_size
        for p in sorted(raw_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.name == "_manifest.json":
                continue
            rel = p.relative_to(raw_dir).as_posix()
            if rel == CONTENT_LIST_FILENAME:
                continue
            size = p.stat().st_size
            others.append(ManifestFile(path=rel, size=size))
            total += size

        manifest = Manifest(
            source_content_hash=source_hash,
            source_size_bytes=source_size,
            source_filename_at_parse=upload_name,
            critical_file=ManifestFile(
                path=CONTENT_LIST_FILENAME,
                size=crit_size,
                sha256=crit_hash,
            ),
            files=others,
            total_size_bytes=total,
            task_id=task_id,
            api_mode=self.api_mode,
            engine_version=self.engine_version,
            endpoint_signature=self.endpoint,
            options_signature=self._options_signature(),
            downloaded_at=datetime.now(timezone.utc).isoformat(),
        )
        write_manifest(raw_dir, manifest)
        return manifest

    def _options_signature(self) -> str:
        return self._parser_options.signature()


def _url_origin(url: str) -> tuple[str, str, int]:
    """(scheme, host, port) with default ports normalized, for same-origin checks."""
    parsed = urlparse(url)
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return (parsed.scheme, parsed.hostname or "", port)


def _tasks_error_text(error: Any) -> str:
    """Format a 4.1+ error envelope ``{code, message, param?}`` (no type field).

    Returns "" for a missing/empty error so callers fall back to the next
    source. Reads code/message only — never parses free text or a type field.
    """
    if isinstance(error, dict):
        code = str(error.get("code") or "")
        message = str(error.get("message") or "")
        if code and message:
            return f"{code}: {message}"
        return code or message
    return str(error) if error else ""


def _render_v1_content_list(raw_dir: Path) -> None:
    """Render the V1-family zip's ``middle_json.json`` into root ``content_list.json``.

    Shared by local_v1 (4.0) and local_tasks (4.1+): neither zip carries a
    content_list, but the IR builder consumes one, so we render it locally from
    the middle envelope (schema 2.0 is stable across both). The renderer's
    RuntimeError (unsupported schema/version, malformed envelope) propagates
    unchanged.
    """
    middle_path = raw_dir / "middle_json.json"
    if not middle_path.is_file():
        raise RuntimeError(
            f"MinerU V1 bundle missing middle_json.json (raw_dir={raw_dir})"
        )
    try:
        middle = json.loads(middle_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"MinerU V1 middle_json.json is not readable JSON: {exc}"
        ) from exc
    items = render_content_list_v1(middle)
    (raw_dir / CONTENT_LIST_FILENAME).write_text(
        json.dumps(items, ensure_ascii=False), encoding="utf-8"
    )


def _find_content_list(payload: Any, content_field: str) -> list[dict] | None:
    """Heuristic content_list extractor.

    Tries (in order):

    1. The provided dotted path if it lands on a list of dicts.
    2. Direct ``content_list`` / ``content`` / ``items`` / ``result`` keys.
    3. Recursive descent.
    """
    if isinstance(payload, list):
        if payload and all(isinstance(x, dict) for x in payload):
            return payload
        return None
    if not isinstance(payload, dict):
        return None

    via_field = _get_by_path(payload, content_field)
    candidate = _find_content_list(via_field, content_field)
    if candidate is not None:
        return candidate

    for key in ("content_list", "content", "items", "result"):
        value = payload.get(key)
        candidate = _find_content_list(value, content_field)
        if candidate is not None:
            return candidate

    for value in payload.values():
        candidate = _find_content_list(value, content_field)
        if candidate is not None:
            return candidate
    return None


def _bool_form(value: bool) -> str:
    return "true" if value else "false"


def _select_official_extract_result(
    results: list[Any],
    source_filename: str,
) -> dict[str, Any] | None:
    """Pick the extract_result entry that matches the file we uploaded.

    Invariant: :meth:`MinerURawClient._download_official` always submits a
    single-file batch, so a non-matching ``file_name`` from the API would
    indicate either a server response we don't understand or a future
    multi-file extension. We fall back to ``dict_results[0]`` to remain
    forward-compatible but log a warning so the mismatch is visible.
    """
    dict_results = [item for item in results if isinstance(item, dict)]
    if not dict_results:
        return None
    source_name = Path(source_filename).name
    source_stem = Path(source_filename).stem
    for item in dict_results:
        file_name = str(item.get("file_name") or item.get("name") or "")
        if Path(file_name).name == source_name or Path(file_name).stem == source_stem:
            return item
    logger.warning(
        "[mineru_raw] official extract_result did not contain a match for "
        "%r; falling back to the first entry (%r). This is unexpected for "
        "a single-file batch.",
        source_name,
        str(dict_results[0].get("file_name") or dict_results[0].get("name") or ""),
    )
    return dict_results[0]


def _select_content_list_candidate(
    raw_dir: Path,
    source_file_path: Path,
    upload_name: str | None = None,
) -> Path | None:
    source_stem = Path(upload_name or source_file_path.name).stem
    candidates: list[tuple[int, int, str, Path]] = []
    for path in raw_dir.rglob("*.json"):
        if not path.is_file():
            continue
        if path.name != CONTENT_LIST_FILENAME and not path.name.endswith(
            "_content_list.json"
        ):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            # An undecodable candidate is skipped like a malformed one, so a
            # readable rival can still win instead of aborting the download.
            continue
        content_list = _find_content_list(payload, "content")
        if content_list is None:
            continue

        score = 10
        if path.name == CONTENT_LIST_FILENAME:
            score = 0
        elif path.name == f"{source_stem}_content_list.json":
            score = 1
        elif path.stem.endswith("_content_list"):
            score = 2
        depth = len(path.relative_to(raw_dir).parts)
        candidates.append((score, depth, path.as_posix(), path))

    if not candidates:
        return None
    candidates.sort()
    return candidates[0][3]


__all__ = ["MinerURawClient", "CONTENT_LIST_FILENAME"]
