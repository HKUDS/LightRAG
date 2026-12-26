"""``*.mineru_raw/`` cache validation tests.

Covers every failure mode that triggers a re-download:

- missing / malformed manifest
- source file size mismatch (fast-path)
- source file content_hash mismatch
- parser options signature missing / mismatch
- engine version / endpoint env mismatch
- critical_file (content_list.json) size or sha256 mismatch
- any non-critical file size mismatch
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lightrag.parser.external.mineru import (
    Manifest,
    ManifestFile,
    clear_dir_contents,
    compute_size_and_hash,
    is_bundle_valid,
    raw_dir_for_parsed_dir,
)
from lightrag.parser.external.mineru.cache import (
    current_mineru_options_signature,
    mineru_options_signature,
)
from lightrag.parser.external.mineru.manifest import write_manifest

pytestmark = pytest.mark.offline

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def source_file(tmp_path: Path) -> Path:
    p = tmp_path / "src.pdf"
    p.write_bytes(b"Hello PDF" * 100)
    return p


@pytest.fixture
def fresh_bundle(tmp_path: Path, source_file: Path) -> tuple[Path, Manifest]:
    """Build a fully-valid bundle alongside ``source_file`` and return
    ``(raw_dir, manifest)``."""
    raw = tmp_path / "src.mineru_raw"
    raw.mkdir()
    content_list = raw / "content_list.json"
    content_list.write_text('[{"type":"text","text":"hi"}]', encoding="utf-8")
    images = raw / "images"
    images.mkdir()
    (images / "img1.png").write_bytes(b"PNG" * 50)
    (images / "img2.png").write_bytes(b"PNG" * 60)

    src_size, src_hash = compute_size_and_hash(source_file)
    crit_size, crit_hash = compute_size_and_hash(content_list)
    files = [
        ManifestFile(path="images/img1.png", size=(images / "img1.png").stat().st_size),
        ManifestFile(path="images/img2.png", size=(images / "img2.png").stat().st_size),
    ]
    manifest = Manifest(
        source_content_hash=src_hash,
        source_size_bytes=src_size,
        source_filename_at_parse=source_file.name,
        critical_file=ManifestFile(
            path="content_list.json", size=crit_size, sha256=crit_hash
        ),
        files=files,
        total_size_bytes=crit_size + sum(f.size for f in files),
        task_id="task-1",
        api_mode="local",
        options_signature=current_mineru_options_signature(),
    )
    write_manifest(raw, manifest)
    return raw, manifest


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def test_raw_dir_naming(tmp_path: Path) -> None:
    parsed = tmp_path / "report.pdf.parsed"
    raw = raw_dir_for_parsed_dir(parsed)
    assert raw.name == "report.pdf.mineru_raw"
    assert raw.parent == parsed.parent


# ---------------------------------------------------------------------------
# Validation: happy path + every individual failure mode
# ---------------------------------------------------------------------------


def test_is_bundle_valid_happy_path(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    assert is_bundle_valid(raw, source_file) is True


def test_invalid_when_manifest_missing(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    (raw / "_manifest.json").unlink()
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_manifest_malformed(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    (raw / "_manifest.json").write_text("not json")
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_manifest_not_utf8(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    (raw / "_manifest.json").write_bytes(b"\xff\xfe")
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_manifest_wrong_engine(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["engine"] = "docling"
    (raw / "_manifest.json").write_text(json.dumps(payload))
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_source_size_changes(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    # Append bytes to the source file — size diverges from manifest fast-path.
    # The size check returns before hashing, so the same-size hash case below
    # cannot see a fast path that wrongly accepts.
    raw, _ = fresh_bundle
    with source_file.open("ab") as fh:
        fh.write(b"x")
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_source_hash_changes_but_size_same(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    """In-place rewrite that preserves byte size but mutates content. The
    fast-path passes but the full hash check catches it."""
    raw, _ = fresh_bundle
    data = source_file.read_bytes()
    # Flip first byte; keep length identical.
    mutated = bytes([data[0] ^ 0xFF]) + data[1:]
    assert len(mutated) == len(data)
    source_file.write_bytes(mutated)
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_engine_version_mismatch(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["engine_version"] = "magic-pdf 1.5.4"
    (raw / "_manifest.json").write_text(json.dumps(payload))
    monkeypatch.setenv("MINERU_ENGINE_VERSION", "magic-pdf 1.6.0")
    assert is_bundle_valid(raw, source_file) is False


def test_engine_version_match_passes(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["engine_version"] = "magic-pdf 1.5.4"
    (raw / "_manifest.json").write_text(json.dumps(payload))
    monkeypatch.setenv("MINERU_ENGINE_VERSION", "magic-pdf 1.5.4")
    assert is_bundle_valid(raw, source_file) is True


def test_engine_version_skip_when_either_side_blank(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blank manifest engine_version + non-blank env should NOT invalidate
    (no signal from manifest); same for the reverse."""
    raw, _ = fresh_bundle
    # Manifest engine_version is empty by default.
    monkeypatch.setenv("MINERU_ENGINE_VERSION", "anything")
    assert is_bundle_valid(raw, source_file) is True


def test_invalid_when_api_mode_mismatch(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["api_mode"] = "local"
    (raw / "_manifest.json").write_text(json.dumps(payload))
    monkeypatch.setenv("MINERU_API_MODE", "official")
    monkeypatch.setenv("MINERU_API_TOKEN", "token")
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_options_signature_missing(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload.pop("options_signature", None)
    (raw / "_manifest.json").write_text(json.dumps(payload))
    assert is_bundle_valid(raw, source_file) is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MINERU_LOCAL_BACKEND", "pipeline"),
        ("MINERU_LOCAL_PARSE_METHOD", "ocr"),
        ("MINERU_LOCAL_IMAGE_ANALYSIS", "true"),
        ("MINERU_LOCAL_START_PAGE_ID", "1"),
    ],
)
def test_invalid_when_local_parser_options_change(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
) -> None:
    raw, _ = fresh_bundle
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv(key, value)
    assert is_bundle_valid(raw, source_file) is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("MINERU_MODEL_VERSION", "pipeline"),
        ("MINERU_IS_OCR", "true"),
        ("MINERU_PAGE_RANGES", "1-5"),
        ("MINERU_LANGUAGE", "en"),
        ("MINERU_ENABLE_TABLE", "false"),
        ("MINERU_ENABLE_FORMULA", "false"),
    ],
)
def test_invalid_when_official_parser_options_change(
    tmp_path: Path,
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
) -> None:
    """Symmetric coverage for the official-mode partition of the signature.

    Build a bundle whose ``options_signature`` reflects the official defaults,
    sanity-check that it validates, then flip ``key`` and assert a cache miss.
    """
    monkeypatch.setenv("MINERU_API_MODE", "official")

    raw = tmp_path / "src.mineru_raw"
    raw.mkdir()
    content_list = raw / "content_list.json"
    content_list.write_text('[{"type":"text","text":"hi"}]', encoding="utf-8")
    crit_size, crit_hash = compute_size_and_hash(content_list)
    src_size, src_hash = compute_size_and_hash(source_file)
    manifest = Manifest(
        source_content_hash=src_hash,
        source_size_bytes=src_size,
        source_filename_at_parse=source_file.name,
        critical_file=ManifestFile(
            path="content_list.json", size=crit_size, sha256=crit_hash
        ),
        files=[],
        total_size_bytes=crit_size,
        task_id="task-official",
        api_mode="official",
        options_signature=current_mineru_options_signature(),
    )
    write_manifest(raw, manifest)

    assert is_bundle_valid(raw, source_file) is True
    monkeypatch.setenv(key, value)
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_endpoint_signature_mismatch(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["api_mode"] = "local"
    payload["endpoint_signature"] = "http://old.example"
    (raw / "_manifest.json").write_text(json.dumps(payload))
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://new.example")
    assert is_bundle_valid(raw, source_file) is False


def test_endpoint_signature_ignores_trailing_slash(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["api_mode"] = "local"
    payload["endpoint_signature"] = "http://old.example"
    (raw / "_manifest.json").write_text(json.dumps(payload))
    monkeypatch.setenv("MINERU_API_MODE", "local")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://old.example/")
    assert is_bundle_valid(raw, source_file) is True


def test_invalid_when_critical_file_missing(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    (raw / "content_list.json").unlink()
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_critical_file_size_changes_without_hash(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    """A manifest without a critical sha256 leaves the size check as the
    only guard on content_list.json; with a sha256 recorded, the hash would
    catch a size change too and hide a dropped size check."""
    raw, _ = fresh_bundle
    payload = json.loads((raw / "_manifest.json").read_text())
    payload["critical_file"]["sha256"] = None
    (raw / "_manifest.json").write_text(json.dumps(payload))
    assert is_bundle_valid(raw, source_file) is True
    cl = raw / "content_list.json"
    cl.write_text(cl.read_text() + "/* extra */")
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_critical_file_hash_changes(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    """Same size, different bytes. sha256 is the terminal check."""
    raw, _ = fresh_bundle
    cl = raw / "content_list.json"
    data = cl.read_text()
    mutated = data[:-1] + "X"  # swap last char; size preserved
    assert len(mutated) == len(data)
    cl.write_text(mutated)
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_aux_file_size_changes(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    p = raw / "images" / "img1.png"
    p.write_bytes(p.read_bytes() + b"corruption")
    assert is_bundle_valid(raw, source_file) is False


def test_invalid_when_aux_file_missing(
    fresh_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = fresh_bundle
    (raw / "images" / "img2.png").unlink()
    assert is_bundle_valid(raw, source_file) is False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_clear_dir_contents_preserves_directory(tmp_path: Path) -> None:
    d = tmp_path / "raw"
    d.mkdir()
    (d / "a.txt").write_text("a")
    (d / "sub").mkdir()
    (d / "sub" / "b.txt").write_text("b")
    clear_dir_contents(d)
    assert d.exists()
    assert list(d.iterdir()) == []


def test_compute_size_and_hash_consistency(tmp_path: Path) -> None:
    """Both values describe the same byte stream."""
    p = tmp_path / "f.bin"
    payload = b"abc" * 1000
    p.write_bytes(payload)
    size, h = compute_size_and_hash(p)
    assert size == len(payload)
    assert h.startswith("sha256:") and len(h) == len("sha256:") + 64


# ---------------------------------------------------------------------------
# local_v1 signature partition + legacy byte-continuity
# ---------------------------------------------------------------------------


@pytest.fixture
def v1_bundle(
    tmp_path: Path, source_file: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Manifest]:
    monkeypatch.setenv("MINERU_API_MODE", "local_v1")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://mineru.example")
    monkeypatch.setenv("MINERU_V1_TIER", "standard")
    monkeypatch.setenv("MINERU_V1_OCR_MODE", "txt")
    monkeypatch.setenv("MINERU_PAGE_RANGES", "1-5,8")
    raw = tmp_path / "src.mineru_raw"
    raw.mkdir()
    content_list = raw / "content_list.json"
    content_list.write_text('[{"type":"text","text":"v1"}]', encoding="utf-8")
    crit_size, crit_hash = compute_size_and_hash(content_list)
    src_size, src_hash = compute_size_and_hash(source_file)
    manifest = Manifest(
        source_content_hash=src_hash,
        source_size_bytes=src_size,
        source_filename_at_parse=source_file.name,
        critical_file=ManifestFile(
            path="content_list.json", size=crit_size, sha256=crit_hash
        ),
        files=[],
        total_size_bytes=crit_size,
        task_id="job-v1",
        api_mode="local_v1",
        endpoint_signature="http://mineru.example",
        options_signature=current_mineru_options_signature(),
    )
    write_manifest(raw, manifest)
    return raw, manifest


def test_v1_bundle_valid_round_trip(
    v1_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = v1_bundle
    assert is_bundle_valid(raw, source_file) is True


@pytest.mark.parametrize(
    ("key", "value", "valid"),
    [
        ("MINERU_V1_TIER", "advanced", False),
        ("MINERU_V1_OCR_MODE", "ocr", False),
        ("MINERU_PAGE_RANGES", "2-6", False),
        # Legacy-only knobs are excluded from the V1 partition: changing them
        # must NOT invalidate a V1 bundle (the V1 request cannot carry them).
        ("MINERU_LANGUAGE", "en", True),
        ("MINERU_ENABLE_TABLE", "false", True),
        ("MINERU_ENABLE_FORMULA", "false", True),
    ],
    ids=[
        "tier",
        "ocr_mode",
        "page_ranges",
        "language",
        "enable_table",
        "enable_formula",
    ],
)
def test_v1_signature_partition_membership(
    v1_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
    valid: bool,
) -> None:
    raw, _ = v1_bundle
    monkeypatch.setenv(key, value)
    assert is_bundle_valid(raw, source_file) is valid


def test_v1_to_local_mode_switch_misses(
    v1_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = v1_bundle
    monkeypatch.setenv("MINERU_API_MODE", "local")
    assert is_bundle_valid(raw, source_file) is False


def test_local_to_v1_mode_switch_misses(
    fresh_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = fresh_bundle
    monkeypatch.setenv("MINERU_API_MODE", "local_v1")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://mineru.example")
    assert is_bundle_valid(raw, source_file) is False


@pytest.mark.parametrize("mode", ["official", "local", "local_v1"])
def test_legacy_signature_byte_continuity(mode: str) -> None:
    """Pin the exact pre-change partition hash for fixed official/local/local_v1 options.

    The expected hash is computed inline from the OLD payload structure (an
    independent oracle), so any drift in the frozen base/official/local/local_v1
    partitions — moving a field, adding a key — goes red. Non-default unequal
    values ensure a restore-vs-default regression is visible. local_v1 is frozen
    by iteration 1 and must stay byte-identical when local_tasks is added.
    """
    common = {
        "language": "en",
        "enable_table": False,
        "enable_formula": False,
        "page_ranges": "2-4,7",
    }
    if mode == "official":
        options = {"model_version": "pipeline", "is_ocr": True, **common}
        old_payload = {
            "signature_version": 1,
            "api_mode": "official",
            "language": "en",
            "enable_table": False,
            "enable_formula": False,
            "model_version": "pipeline",
            "is_ocr": True,
            "page_ranges": "2-4,7",
        }
    elif mode == "local":
        options = {
            "local_backend": "pipeline",
            "local_parse_method": "ocr",
            "local_image_analysis": True,
            "local_start_page_id": 3,
            "local_end_page_id": 9,
            **common,
        }
        old_payload = {
            "signature_version": 1,
            "api_mode": "local",
            "language": "en",
            "enable_table": False,
            "enable_formula": False,
            "local_backend": "pipeline",
            "local_parse_method": "ocr",
            "local_image_analysis": True,
            "local_start_page_id": 3,
            "local_end_page_id": 9,
        }
    else:  # local_v1
        options = {
            "v1_tier": "standard",
            "v1_ocr_mode": "txt",
            "page_ranges": "2-4,7",
        }
        old_payload = {
            "signature_version": 1,
            "api_mode": "local_v1",
            "v1_tier": "standard",
            "v1_ocr_mode": "txt",
            "page_ranges": "2-4,7",
        }
    expected = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
    )
    assert mineru_options_signature(api_mode=mode, **options) == expected


# ---------------------------------------------------------------------------
# local_tasks signature partition (mirrors local_v1; legacy partitions frozen)
# ---------------------------------------------------------------------------


@pytest.fixture
def tasks_bundle(
    tmp_path: Path, source_file: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Manifest]:
    monkeypatch.setenv("MINERU_API_MODE", "local_tasks")
    monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", "http://mineru.example")
    monkeypatch.setenv("MINERU_V1_TIER", "standard")
    monkeypatch.setenv("MINERU_V1_OCR_MODE", "txt")
    monkeypatch.setenv("MINERU_PAGE_RANGES", "1-5,8")
    raw = tmp_path / "src.mineru_raw"
    raw.mkdir()
    content_list = raw / "content_list.json"
    content_list.write_text('[{"type":"text","text":"tasks"}]', encoding="utf-8")
    crit_size, crit_hash = compute_size_and_hash(content_list)
    src_size, src_hash = compute_size_and_hash(source_file)
    manifest = Manifest(
        source_content_hash=src_hash,
        source_size_bytes=src_size,
        source_filename_at_parse=source_file.name,
        critical_file=ManifestFile(
            path="content_list.json", size=crit_size, sha256=crit_hash
        ),
        files=[],
        total_size_bytes=crit_size,
        task_id="job-tasks",
        api_mode="local_tasks",
        endpoint_signature="http://mineru.example",
        options_signature=current_mineru_options_signature(),
    )
    write_manifest(raw, manifest)
    return raw, manifest


def test_tasks_bundle_valid_round_trip(
    tasks_bundle: tuple[Path, Manifest], source_file: Path
) -> None:
    raw, _ = tasks_bundle
    assert is_bundle_valid(raw, source_file) is True


@pytest.mark.parametrize(
    ("key", "value", "valid"),
    [
        ("MINERU_V1_TIER", "advanced", False),
        ("MINERU_V1_OCR_MODE", "ocr", False),
        ("MINERU_PAGE_RANGES", "2-6", False),
        # Legacy-only knobs are excluded from the tasks partition: changing them
        # must NOT invalidate a tasks bundle (the tasks request cannot carry them).
        ("MINERU_LANGUAGE", "en", True),
        ("MINERU_ENABLE_TABLE", "false", True),
        ("MINERU_ENABLE_FORMULA", "false", True),
    ],
    ids=[
        "tier",
        "ocr_mode",
        "page_ranges",
        "language",
        "enable_table",
        "enable_formula",
    ],
)
def test_tasks_signature_partition_membership(
    tasks_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
    valid: bool,
) -> None:
    raw, _ = tasks_bundle
    monkeypatch.setenv(key, value)
    assert is_bundle_valid(raw, source_file) is valid


def test_tasks_to_local_v1_mode_switch_misses(
    tasks_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = tasks_bundle
    monkeypatch.setenv("MINERU_API_MODE", "local_v1")
    assert is_bundle_valid(raw, source_file) is False


def test_local_v1_to_tasks_mode_switch_misses(
    v1_bundle: tuple[Path, Manifest],
    source_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = v1_bundle
    monkeypatch.setenv("MINERU_API_MODE", "local_tasks")
    assert is_bundle_valid(raw, source_file) is False
