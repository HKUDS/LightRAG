"""PaddleOCR-VL raw bundle downloader.

Talks to a PaddleOCR-VL service (PaddleX basic serving of the ``PaddleOCR-VL``
pipeline) over HTTP:

- ``POST {PADDLEOCR_VL_ENDPOINT}/layout-parsing`` with the file base64-encoded.
  The call is synchronous: the response arrives when every page is parsed.

The response is stored as ``<stem>.json`` (the critical file) with each page's
``markdown.images`` payload decoded to ``images/p<page>/<name>`` and replaced
by that relative path, plus ``_manifest.json``.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lightrag.parser.external._common import (
    compute_size_and_hash,
    download_max_bytes,
    download_timeout,
    env_float,
    raise_for_status_with_detail,
    response_error_detail,
)
from lightrag.parser.registry import _PADDLEOCR_VL_SUFFIXES
from lightrag.parser.external._manifest import (
    MANIFEST_FILENAME,
    Manifest,
    ManifestFile,
    write_manifest,
)
from lightrag.parser.external.paddleocr_vl import MANIFEST_ENGINE
from lightrag.parser.external.paddleocr_vl.cache import (
    FIXED_REQUEST_CONSTANTS,
    compute_options_signature,
    current_endpoint_signature,
    snapshot_tunable_env,
)

if TYPE_CHECKING:
    import httpx
else:
    try:
        import httpx
    except ImportError:  # pragma: no cover
        httpx = None

LAYOUT_PARSING_PATH = "/layout-parsing"
# The service's ``fileType``: 0 = PDF, 1 = image.
_PDF_SUFFIXES = frozenset({"pdf"})
# One source of truth with the registry, so routing never sends a file here
# that the client then refuses.
IMAGE_SUFFIXES = _PADDLEOCR_VL_SUFFIXES - _PDF_SUFFIXES
# The whole document is parsed in one request, and a page takes minutes on a
# CPU (3-4 on a laptop), so the default is generous.
DEFAULT_TIMEOUT_SECONDS = 1800.0
IMAGES_DIRNAME = "images"
_SAFE_IMAGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _file_type(source_file_path: Path) -> int:
    suffix = source_file_path.suffix.lower().lstrip(".")
    if suffix in _PDF_SUFFIXES:
        return 0
    if suffix in IMAGE_SUFFIXES:
        return 1
    raise ValueError(
        f"PaddleOCR-VL cannot parse {source_file_path.name!r}: expected a PDF or "
        f"an image ({', '.join(sorted(IMAGE_SUFFIXES))})"
    )


class PaddleOCRVLRawClient:
    """Construct once per parse call; reads ``PADDLEOCR_VL_*`` env at init."""

    def __init__(self, *, overrides: Mapping[str, Any] | None = None) -> None:
        self.endpoint = current_endpoint_signature()
        if not self.endpoint:
            raise ValueError("PADDLEOCR_VL_ENDPOINT is required for PaddleOCR-VL")
        self.overrides = dict(overrides or {})
        timeout = env_float("PADDLEOCR_VL_TIMEOUT", DEFAULT_TIMEOUT_SECONDS)
        # Non-positive disables the limit, like the other parser timeouts.
        self.timeout_seconds: float | None = timeout if timeout > 0 else None
        self.engine_version = os.getenv("PADDLEOCR_VL_ENGINE_VERSION", "").strip()

    def request_payload(self, source_file_path: Path) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "file": base64.b64encode(source_file_path.read_bytes()).decode("ascii"),
            "fileType": _file_type(source_file_path),
        }
        payload.update(FIXED_REQUEST_CONSTANTS)
        payload.update(snapshot_tunable_env(self.overrides))
        return payload

    async def download_into(
        self,
        raw_dir: Path,
        source_file_path: Path,
        *,
        upload_name: str | None = None,
    ) -> Manifest:
        """Parse ``source_file_path`` and write the bundle into ``raw_dir``.

        The caller clears ``raw_dir`` first (cache-miss path of
        ``ExternalParserBase.parse``).
        """
        if httpx is None:
            raise RuntimeError(
                "httpx is required for PaddleOCR-VL parsing but not installed"
            )
        recorded_name = upload_name or source_file_path.name
        payload = self.request_payload(source_file_path)
        url = self.endpoint + LAYOUT_PARSING_PATH
        timeout = httpx.Timeout(self.timeout_seconds, connect=30.0)
        try:
            async with download_timeout(self.timeout_seconds):
                async with httpx.AsyncClient(timeout=timeout) as client:
                    body = await self._post(client, url, payload, recorded_name)
        except httpx.TimeoutException as exc:
            # A ReadTimeout is a RequestError too; catch it first so a slow
            # service (a CPU, a long document) gets the actionable message.
            raise TimeoutError(
                f"PaddleOCR-VL did not answer within {self.timeout_seconds}s "
                f"for {recorded_name!r} (endpoint={self.endpoint}); raise "
                "PADDLEOCR_VL_TIMEOUT for long documents on slow hardware"
            ) from exc
        except httpx.RequestError as exc:
            # Transport errors carry an opaque message; name the engine and
            # endpoint so doc_status.error_msg is attributable.
            raise RuntimeError(
                f"PaddleOCR-VL request failed (endpoint={self.endpoint}): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        except TimeoutError as exc:
            raise TimeoutError(
                f"PaddleOCR-VL did not answer within {self.timeout_seconds}s "
                f"for {recorded_name!r} (endpoint={self.endpoint}); raise "
                "PADDLEOCR_VL_TIMEOUT for long documents on slow hardware"
            ) from exc

        result = _extract_result(body, recorded_name)
        raw_dir.mkdir(parents=True, exist_ok=True)
        _store_page_images(result, raw_dir)
        main_json = raw_dir / f"{Path(recorded_name).stem}.json"
        main_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self._write_manifest(
            raw_dir,
            source_file_path,
            main_json,
            recorded_name,
            log_id=str(body.get("logId") or ""),
        )

    async def _post(
        self,
        client: "httpx.AsyncClient",
        url: str,
        payload: dict[str, Any],
        recorded_name: str,
    ) -> dict[str, Any]:
        operation = f"PaddleOCR-VL layout parsing for {recorded_name!r}"
        max_bytes = download_max_bytes()
        async with client.stream("POST", url, json=payload) as resp:
            chunks: list[bytes] = []
            received = 0
            async for chunk in resp.aiter_bytes():
                received += len(chunk)
                if max_bytes is not None and received > max_bytes:
                    raise RuntimeError(
                        f"{operation}: response exceeds "
                        f"PARSER_RESULT_BUNDLE_DOWNLOAD_MAX_BYTES ({max_bytes})"
                    )
                chunks.append(chunk)
            raw = b"".join(chunks)
            raise_for_status_with_detail(resp, operation, body=raw)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{operation}: response is not JSON: "
                f"{response_error_detail(resp, body=raw)}"
            ) from exc
        if not isinstance(body, dict):
            raise RuntimeError(f"{operation}: response is not a JSON object")
        return body

    def _write_manifest(
        self,
        raw_dir: Path,
        source_file_path: Path,
        main_json: Path,
        recorded_name: str,
        *,
        log_id: str,
    ) -> Manifest:
        crit_size, crit_hash = compute_size_and_hash(main_json)
        critical = ManifestFile(path=main_json.name, size=crit_size, sha256=crit_hash)
        others = [
            ManifestFile(
                path=path.relative_to(raw_dir).as_posix(), size=path.stat().st_size
            )
            for path in sorted(raw_dir.rglob("*"))
            if path.is_file()
            and path != main_json
            and not path.name.startswith(MANIFEST_FILENAME)
        ]
        source_size, source_hash = compute_size_and_hash(source_file_path)
        manifest = Manifest(
            engine=MANIFEST_ENGINE,
            source_content_hash=source_hash,
            source_size_bytes=source_size,
            source_filename_at_parse=recorded_name,
            critical_file=critical,
            files=others,
            total_size_bytes=crit_size + sum(f.size for f in others),
            task_id=log_id,
            engine_version=self.engine_version,
            endpoint_signature=self.endpoint,
            options_signature=compute_options_signature(self.overrides),
            downloaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            extras={"fixed_constants": dict(FIXED_REQUEST_CONSTANTS)},
        )
        write_manifest(raw_dir, manifest)
        return manifest


def _extract_result(body: dict[str, Any], recorded_name: str) -> dict[str, Any]:
    """Return ``body["result"]``, or raise with the service's own error."""
    error_code = body.get("errorCode")
    if error_code not in (0, None):
        raise RuntimeError(
            f"PaddleOCR-VL failed on {recorded_name!r}: errorCode={error_code} "
            f"errorMsg={body.get('errorMsg')!r}"
        )
    result = body.get("result")
    pages = result.get("layoutParsingResults") if isinstance(result, dict) else None
    if not isinstance(pages, list) or not pages:
        raise RuntimeError(
            f"PaddleOCR-VL returned no pages for {recorded_name!r} "
            f"(keys={sorted(body)})"
        )
    return result


def _store_page_images(result: dict[str, Any], raw_dir: Path) -> None:
    """Decode each page's ``markdown.images`` to files under ``images/``.

    Image keys come from the service, so only their basename is used, and a
    basename that is not a plain file name is skipped: nothing is written
    outside ``raw_dir``. The page's ``markdown.images`` becomes a map from the
    service key to the stored path relative to ``raw_dir``.
    """
    for page_number, page in enumerate(result["layoutParsingResults"], start=1):
        if not isinstance(page, dict):
            continue
        # Visualizations are not requested; drop them if a service sends them.
        page.pop("outputImages", None)
        page.pop("inputImage", None)
        markdown = page.get("markdown")
        images = markdown.get("images") if isinstance(markdown, dict) else None
        if not isinstance(images, dict):
            continue
        stored: dict[str, str] = {}
        page_dir = raw_dir / IMAGES_DIRNAME / f"p{page_number}"
        for key, encoded in images.items():
            name = Path(str(key)).name
            if not _SAFE_IMAGE_NAME.match(name) or not isinstance(encoded, str):
                continue
            try:
                data = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError):
                continue
            page_dir.mkdir(parents=True, exist_ok=True)
            (page_dir / name).write_bytes(data)
            stored[str(key)] = f"{IMAGES_DIRNAME}/p{page_number}/{name}"
        markdown["images"] = stored
