"""Tests for ``lightrag-download-cache --hf-tokenizers`` (the files the Docker
images bundle for ``EMBEDDING_TOKENIZER=hf:<name>``)."""

import hashlib
import io
import os
import sys

import pytest

import lightrag.tools.download_cache as download_cache

pytestmark = pytest.mark.offline

PAYLOAD = b'{"model": {"type": "WordLevel"}}'


@pytest.fixture
def served(monkeypatch):
    """Pin one fake tokenizer and record every URL the downloader opens."""
    monkeypatch.setattr(
        download_cache,
        "HF_TOKENIZERS",
        {"org/model": ("abc123", hashlib.sha256(PAYLOAD).hexdigest())},
    )
    urls = []
    body = {"data": PAYLOAD}

    def fake_urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(body["data"])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return urls, body


@pytest.mark.parametrize(
    ("existing", "served_data", "endpoint", "expect_url", "expect_ok"),
    [
        (
            None,
            PAYLOAD,
            None,
            "https://huggingface.co/org/model/resolve/abc123/tokenizer.json",
            True,
        ),
        (
            None,
            PAYLOAD,
            "https://mirror.example/",
            "https://mirror.example/org/model/resolve/abc123/tokenizer.json",
            True,
        ),
        (PAYLOAD, b"never fetched", None, None, True),
        (
            b"stale",
            b"tampered",
            None,
            "https://huggingface.co/org/model/resolve/abc123/tokenizer.json",
            False,
        ),
    ],
    ids=["fresh", "mirror", "already-present", "hash-mismatch"],
)
def test_hf_tokenizers_are_pinned_and_verified(
    served,
    monkeypatch,
    tmp_path,
    existing,
    served_data,
    endpoint,
    expect_url,
    expect_ok,
):
    urls, body = served
    body["data"] = served_data
    monkeypatch.delenv("TOKENIZER_DIR", raising=False)
    if endpoint:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
    else:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
    dest = tmp_path / "hf" / "org" / "model" / "tokenizer.json"
    if existing is not None:
        dest.parent.mkdir(parents=True)
        dest.write_bytes(existing)

    success, failed = download_cache.download_hf_tokenizers(str(tmp_path))

    assert urls == ([expect_url] if expect_url else [])
    assert (success, len(failed)) == ((1, 0) if expect_ok else (0, 1))
    # A rejected download never replaces the file or leaves a partial one.
    assert dest.read_bytes() == (PAYLOAD if expect_ok else existing)
    # POSIX chmod semantics; NTFS reports 0o666.
    if expect_url and expect_ok and sys.platform != "win32":
        assert dest.stat().st_mode & 0o777 == 0o644
    assert list(dest.parent.glob("*.part")) == []


def test_hf_tokenizers_default_to_the_tokenizer_root(served, monkeypatch, tmp_path):
    monkeypatch.setenv("TOKENIZER_DIR", str(tmp_path / "root"))
    download_cache.download_hf_tokenizers()
    assert (tmp_path / "root/hf/org/model/tokenizer.json").read_bytes() == PAYLOAD


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], [("tiktoken",)]),
        (["--hf-tokenizers"], [("hf", None)]),
        (["--tokenizer-dir", "/srv/tok"], [("hf", "/srv/tok")]),
        (["--tiktoken", "--hf-tokenizers"], [("tiktoken",), ("hf", None)]),
    ],
    ids=["default", "flag", "dir-selects", "combined"],
)
def test_cli_selects_the_tokenizer_download(monkeypatch, argv, expected):
    calls = []
    monkeypatch.setattr(
        download_cache,
        "download_tiktoken_cache",
        lambda *a: calls.append(("tiktoken",)) or (1, []),
    )
    monkeypatch.setattr(
        download_cache,
        "download_hf_tokenizers",
        lambda d: calls.append(("hf", d)) or (1, []),
    )
    monkeypatch.setattr("sys.argv", ["lightrag-download-cache", *argv])

    with pytest.raises(SystemExit) as exit_info:
        download_cache.main()

    assert exit_info.value.code == 0
    assert calls == expected


@pytest.mark.parametrize(
    ("exported", "expected"),
    [(None, "/from/dotenv"), ("/exported", "/exported")],
    ids=["dotenv-only", "environment-wins"],
)
def test_cli_reads_the_tokenizer_root_from_dotenv(
    monkeypatch, tmp_path, exported, expected
):
    """The CLI must pick the root the server will read, .env included."""
    (tmp_path / ".env").write_text("TOKENIZER_DIR=/from/dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "false")
    # setenv first so monkeypatch restores the variable after load_dotenv sets it.
    monkeypatch.setenv("TOKENIZER_DIR", exported or "placeholder")
    if exported is None:
        monkeypatch.delenv("TOKENIZER_DIR")
    seen = []
    monkeypatch.setattr(
        download_cache,
        "download_hf_tokenizers",
        lambda d: seen.append(os.environ.get("TOKENIZER_DIR")) or (1, []),
    )
    monkeypatch.setattr("sys.argv", ["lightrag-download-cache", "--hf-tokenizers"])

    with pytest.raises(SystemExit):
        download_cache.main()

    assert seen == [expected]
