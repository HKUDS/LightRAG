"""Tests for where ``lightrag-download-cache`` writes the tiktoken cache.

Regression: with no ``--cache-dir`` and no ``TIKTOKEN_CACHE_DIR`` the command
wrote into tiktoken's ``<tempdir>/data-gym-cache`` although its help text and
the offline guide said ``~/.tiktoken_cache`` — so the guide's
``tar ... ~/.tiktoken_cache`` packed a directory that did not exist.
"""

import io
import os
import shlex
import sys

import pytest

import lightrag.tools.download_cache as download_cache

pytestmark = pytest.mark.offline


@pytest.fixture
def home(monkeypatch, tmp_path):
    for name in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    return fake_home


class _FakeEncoding:
    def encode(self, text):
        return [0]


@pytest.fixture
def seen_cache_dirs(monkeypatch):
    import tiktoken

    seen = []

    def fake_load(name):
        seen.append(os.environ.get("TIKTOKEN_CACHE_DIR"))
        return _FakeEncoding()

    monkeypatch.setattr(tiktoken, "encoding_for_model", fake_load)
    monkeypatch.setattr(tiktoken, "get_encoding", fake_load)
    return seen


def test_default_is_home_cache_not_temp_dir(home, seen_cache_dirs, capsys):
    success, failed = download_cache.download_tiktoken_cache()

    expected = str(home / ".tiktoken_cache")
    assert (success, failed) == (len(seen_cache_dirs), [])
    assert (home / ".tiktoken_cache").is_dir()
    assert set(seen_cache_dirs) == {expected}
    assert "data-gym-cache" not in capsys.readouterr().out


def test_environment_directory_is_honoured(
    home, monkeypatch, tmp_path, seen_cache_dirs
):
    target = tmp_path / "from-env"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(target))

    download_cache.download_tiktoken_cache(models=["cl100k_base"])

    assert seen_cache_dirs == [str(target)]
    assert target.is_dir()
    assert not (home / ".tiktoken_cache").exists()


def test_data_gym_directory_is_honoured(home, monkeypatch, tmp_path, seen_cache_dirs):
    target = tmp_path / "data-gym"
    monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(target))

    download_cache.download_tiktoken_cache(models=["cl100k_base"])

    assert seen_cache_dirs == [str(target)]
    assert not (home / ".tiktoken_cache").exists()


def test_explicit_directory_is_expanded_and_used(home, seen_cache_dirs):
    download_cache.download_tiktoken_cache("~/offline/tiktoken", ["cl100k_base"])

    expected = home / "offline" / "tiktoken"
    assert seen_cache_dirs == [str(expected)]
    assert expected.is_dir()


def test_unresolvable_home_fails_instead_of_using_temp_dir(
    home, monkeypatch, seen_cache_dirs
):
    monkeypatch.setattr(os.path, "expanduser", lambda path: path)

    with pytest.raises(SystemExit) as excinfo:
        download_cache.download_tiktoken_cache()

    assert excinfo.value.code == 1
    assert seen_cache_dirs == []


def test_cli_reports_on_stdout_that_cannot_encode_status_marks(
    home, monkeypatch, tmp_path, seen_cache_dirs
):
    # A cp1252 pipe cannot encode the status marks; the first one used to
    # raise, so a finished download was reported as failed with status 1.
    import tiktoken

    def unknown_model(name):
        raise KeyError(name)

    monkeypatch.setattr(tiktoken, "encoding_for_model", unknown_model)
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(
        sys, "argv", ["lightrag-download-cache", "--models", "cl100k_base", "no-such"]
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        download_cache.main()

    output = stdout.buffer.getvalue().decode("cp1252")
    assert excinfo.value.code == 2
    assert "Downloading cl100k_base... \\u2713 Done" in output
    assert "\\u2717 Failed: Unknown model or encoding 'no-such'" in output
    assert "Some downloads failed (1/2)" in output


def test_offline_commands_quote_explicit_directory_with_spaces(
    home, seen_cache_dirs, capsys
):
    # test_explicit_directory_is_expanded_and_used pins only where the files
    # land, with a space-free path that cannot tell a quoted command apart.
    download_cache.download_tiktoken_cache("~/offline cache", ["cl100k_base"])

    expected = shlex.quote(str(home / "offline cache"))
    tar_command = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if "tar -czf tiktoken_cache.tar.gz" in line
    )
    assert expected in tar_command


def test_offline_commands_quote_default_directory_with_spaces(
    home, monkeypatch, tmp_path, seen_cache_dirs, capsys
):
    # test_default_is_home_cache_not_temp_dir uses the space-free `home`
    # fixture, so it cannot reach the `export TIKTOKEN_CACHE_DIR=` line with
    # a path that needs quoting.
    spaced_home = tmp_path / "home with spaces"
    spaced_home.mkdir()
    monkeypatch.setenv("HOME", str(spaced_home))
    monkeypatch.setenv("USERPROFILE", str(spaced_home))

    download_cache.download_tiktoken_cache(models=["cl100k_base"])

    expected = shlex.quote(str(spaced_home / ".tiktoken_cache"))
    output = capsys.readouterr().out.splitlines()
    export_command = next(
        line for line in output if "export TIKTOKEN_CACHE_DIR=" in line
    )
    tar_command = next(
        line for line in output if "tar -czf tiktoken_cache.tar.gz" in line
    )
    assert expected in export_command
    assert expected in tar_command
