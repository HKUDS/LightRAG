"""PaddleOCR-VL raw-bundle cache validity (``is_bundle_valid``).

Each case changes one input a reused bundle must match; the baseline case
proves the same bundle is a hit before the change. No test existed for this
engine; the MinerU and Docling cache tests check their own manifests and
option signatures, which this engine does not share.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lightrag.parser.external._common import compute_size_and_hash
from lightrag.parser.external._manifest import Manifest, ManifestFile, write_manifest
from lightrag.parser.external.paddleocr_vl import is_bundle_valid
from lightrag.parser.external.paddleocr_vl.cache import compute_options_signature

pytestmark = pytest.mark.offline


def _bundle(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    monkeypatch.setenv("PADDLEOCR_VL_ENDPOINT", "http://paddle.test:8080")
    monkeypatch.delenv("PADDLEOCR_VL_USE_CHART_RECOGNITION", raising=False)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.5 original")
    raw_dir = tmp_path / "paper.paddleocr_vl_raw"
    raw_dir.mkdir()
    main = raw_dir / "paper.json"
    main.write_text('{"layoutParsingResults": []}', encoding="utf-8")
    crit_size, crit_hash = compute_size_and_hash(main)
    src_size, src_hash = compute_size_and_hash(source)
    write_manifest(
        raw_dir,
        Manifest(
            engine="paddleocr_vl",
            source_content_hash=src_hash,
            source_size_bytes=src_size,
            source_filename_at_parse="paper.pdf",
            critical_file=ManifestFile(
                path="paper.json", size=crit_size, sha256=crit_hash
            ),
            files=[],
            total_size_bytes=crit_size,
            endpoint_signature="http://paddle.test:8080",
            options_signature=compute_options_signature(),
        ),
    )
    return raw_dir, source


def _change_source(raw_dir, source, monkeypatch):
    source.write_bytes(b"%PDF-1.5 edited!")  # same size, different content


def _change_option(raw_dir, source, monkeypatch):
    monkeypatch.setenv("PADDLEOCR_VL_USE_CHART_RECOGNITION", "true")


def _change_endpoint(raw_dir, source, monkeypatch):
    monkeypatch.setenv("PADDLEOCR_VL_ENDPOINT", "http://other.test:8080")


def _corrupt_critical_file(raw_dir, source, monkeypatch):
    (raw_dir / "paper.json").write_text('{"layoutParsingResults": [1]}')


@pytest.mark.parametrize(
    "change, expected",
    [
        (None, True),
        (_change_source, False),
        (_change_option, False),
        (_change_endpoint, False),
        (_corrupt_critical_file, False),
    ],
    ids=["unchanged", "source", "option", "endpoint", "critical-file"],
)
def test_bundle_reuse_requires_matching_inputs(tmp_path, monkeypatch, change, expected):
    raw_dir, source = _bundle(tmp_path, monkeypatch)
    if change is not None:
        assert is_bundle_valid(raw_dir, source)
        change(raw_dir, source, monkeypatch)

    assert is_bundle_valid(raw_dir, source) is expected
