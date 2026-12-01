"""Pin where the environment selection is resolved at each startup entry point.

Two properties, and each needs its own kind of test:

* *before storage construction* — the selected normalizer must be resolved
  before ``LightRAG()`` runs. Only an in-process test can pin this: in a
  subprocess ``LightRAG.__post_init__`` raises the same "unknown normalizer"
  message a moment later, so the test stays green with the server-side call
  deleted and proves nothing. ``startup`` (``test_custom_chunker_startup.py``)
  stubs the constructor, so reaching it at all fails the test.
* *entry-point discovery* — genuine installed distributions are found without
  registration. That one needs a real process with a real ``dist-info``.
"""

import subprocess
import sys

import pytest

from lightrag import entity_name_normalizer as names
from tests.api.test_custom_chunker_startup import startup  # noqa: F401

pytestmark = pytest.mark.offline


@pytest.fixture
def selection(monkeypatch):
    """Select an unresolvable name and drop any cached resolution before/after."""
    names.get_entity_name_normalizer.cache_clear()
    monkeypatch.setenv("CUSTOM_ENTITY_NAME_NORMALIZER", "missing-normalizer")
    monkeypatch.setattr(names, "entry_points", lambda **kwargs: [])
    yield
    names.get_entity_name_normalizer.cache_clear()


@pytest.mark.parametrize("factory", ["create_app", "get_application"])
def test_invalid_selection_fails_before_constructor(startup, selection, factory):  # noqa: F811
    server, args, captured, constructed = startup
    with pytest.raises(ValueError, match="unknown normalizer 'missing-normalizer'"):
        getattr(server, factory)(args)
    # The stubbed constructor records every call: resolving later than the
    # server code would raise the same message from ``__post_init__`` instead.
    assert captured == []


def test_installed_entry_point_is_discovered_without_registration(
    monkeypatch, tmp_path
):
    dist_info = tmp_path / "example_names-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: example-names\nVersion: 1.0\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        "[lightrag.entity_name_normalizers]\nexample = example_names:normalize\n",
        encoding="utf-8",
    )
    (tmp_path / "example_names.py").write_text(
        "def normalize(name):\n    return name.lower()\n", encoding="utf-8"
    )
    monkeypatch.setenv("CUSTOM_ENTITY_NAME_NORMALIZER", "example")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from lightrag.utils import normalize_entity_name; "
            "assert normalize_entity_name('ACME') == 'acme'",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
