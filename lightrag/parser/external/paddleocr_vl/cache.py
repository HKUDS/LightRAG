"""Cache validation for ``*.paddleocr_vl_raw/`` bundles.

A bundle is reused only when all of these hold (any failure is a miss; the
caller wipes the directory and downloads again):

1. ``_manifest.json`` exists, parses and names this engine.
2. The source file's size, then its sha256, match the manifest.
3. ``PADDLEOCR_VL_ENGINE_VERSION``, when set on both sides, matches.
4. The endpoint, when set on both sides, matches: a bundle produced by a
   different PaddleOCR-VL service is not reused.
5. The options signature (tunable env + fixed request constants) matches.
6. The main JSON matches its recorded size and sha256; other files match
   their recorded size.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lightrag.parser.external._common import compute_size_and_hash, env_bool
from lightrag.parser.external._manifest import load_manifest
from lightrag.parser.external.paddleocr_vl import MANIFEST_ENGINE

# Request fields the client always sends. They change what the service
# returns, so they are part of the options signature: changing one in code
# invalidates existing bundles without anyone having to bump a version.
FIXED_REQUEST_CONSTANTS: dict[str, object] = {
    "visualize": False,
    "returnMarkdownImages": True,
    "restructurePages": False,
}

# Env-tunable request switches: env name -> (request field, default).
TUNABLE_ENVS: dict[str, tuple[str, bool]] = {
    "PADDLEOCR_VL_USE_CHART_RECOGNITION": ("useChartRecognition", False),
    "PADDLEOCR_VL_USE_DOC_ORIENTATION_CLASSIFY": ("useDocOrientationClassify", False),
    "PADDLEOCR_VL_USE_DOC_UNWARPING": ("useDocUnwarping", False),
}


def current_endpoint_signature() -> str:
    """The configured service base URL, trimmed (``""`` when unset)."""
    return os.getenv("PADDLEOCR_VL_ENDPOINT", "").strip().rstrip("/")


def snapshot_tunable_env(
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, bool]:
    """Effective request switches, keyed by request field.

    ``overrides`` carries per-file engine params by request field name and
    wins over the env, so the override feeds both the request and the cache
    signature.
    """
    overrides = overrides or {}
    values: dict[str, bool] = {}
    for env_name, (field, default) in TUNABLE_ENVS.items():
        if field in overrides:
            values[field] = bool(overrides[field])
        else:
            values[field] = env_bool(env_name, default)
    return values


def compute_options_signature(overrides: Mapping[str, Any] | None = None) -> str:
    payload = json.dumps(
        {"env": snapshot_tunable_env(overrides), "fixed": FIXED_REQUEST_CONSTANTS},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_bundle_valid(
    raw_dir: Path,
    source_file: Path,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> bool:
    """Return True iff the bundle matches the current source and settings."""
    if not raw_dir.is_dir():
        return False
    manifest = load_manifest(raw_dir, expected_engine=MANIFEST_ENGINE)
    if manifest is None:
        return False

    try:
        if source_file.stat().st_size != int(manifest.source_size_bytes):
            return False
    except OSError:
        return False
    _, source_hash = compute_size_and_hash(source_file)
    if source_hash != manifest.source_content_hash:
        return False

    engine_version = os.getenv("PADDLEOCR_VL_ENGINE_VERSION", "").strip()
    if (
        engine_version
        and manifest.engine_version
        and engine_version != manifest.engine_version
    ):
        return False

    endpoint = current_endpoint_signature()
    if (
        endpoint
        and manifest.endpoint_signature
        and endpoint != manifest.endpoint_signature
    ):
        return False

    if manifest.options_signature != compute_options_signature(overrides):
        return False

    critical = manifest.critical_file
    critical_path = raw_dir / critical.path
    try:
        if critical_path.stat().st_size != int(critical.size):
            return False
    except OSError:
        return False
    if critical.sha256:
        _, actual = compute_size_and_hash(critical_path)
        if actual != critical.sha256:
            return False

    for entry in manifest.files:
        try:
            if (raw_dir / entry.path).stat().st_size != int(entry.size):
                return False
        except OSError:
            return False
    return True
