"""load_json: the missing-file contract, and a read that one character cannot widen.

``load_json`` reads through ``read_json_text``, which returns the characters
that would widen the whole ``str`` as ``\\uXXXX`` escapes when that pays (see
*Reading a snapshot file* in ``docs/design/FileBackedSnapshotContract.md``).
The oracle throughout is the read it replaced, ``_text_mode_read``.
"""

from __future__ import annotations

import json
import sys
import tracemalloc
from pathlib import Path

import pytest

from lightrag import utils as lightrag_utils
from lightrag.utils import load_json, read_json_text

pytestmark = pytest.mark.offline

BOM = b"\xef\xbb\xbf"
E, CJK, EMOJI = "é", "中", "\U0001f600"
# ASCII filler: with it, escaping a wide character is the cheaper read.
PAD = "x" * 60


@pytest.fixture
def rewrite_small_files(monkeypatch):
    """Lift the size floor under which ``read_json_text`` never rewrites."""
    monkeypatch.setattr(lightrag_utils, "_JSON_NARROW_MIN_BYTES", 0)


def _text_mode_read(path) -> str:
    """The read ``load_json`` did before ``read_json_text`` existed."""
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


def _traced_peak(read, path):
    """Peak bytes allocated while ``read(path)`` runs, and what it returned."""
    tracemalloc.start()
    try:
        text = read(path)
        return tracemalloc.get_traced_memory()[1], text
    finally:
        tracemalloc.stop()


def test_missing_file_returns_none(tmp_path: Path) -> None:
    assert load_json(str(tmp_path / "no-such.json")) is None


@pytest.mark.usefixtures("rewrite_small_files")
@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"   \n\t  ",
        # Blank to ``str.strip``, yet priced as worth rewriting: escaped, the
        # ideographic space would no longer strip.
        pytest.param((" " * 60 + "　").encode(), id="non_ascii_whitespace"),
    ],
)
def test_empty_or_whitespace_file_returns_none(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "kv.json"
    path.write_bytes(payload)
    assert load_json(str(path)) is None
    assert (load_json(str(path)) or {}) == {}


@pytest.mark.usefixtures("rewrite_small_files")
@pytest.mark.parametrize(
    ("payload", "error"),
    [
        pytest.param(b"{not json", json.JSONDecodeError, id="not_json"),
        pytest.param(
            f'["{PAD}{EMOJI}", 2'.encode(),
            json.JSONDecodeError,
            id="cut_after_a_rewritten_character",
        ),
        # Rewriting the character would turn the invalid escape into a valid
        # escaped backslash and load a different string.
        pytest.param(
            f'["{PAD}\\{CJK}"]'.encode(),
            json.JSONDecodeError,
            id="backslash_before_a_rewritten_character",
        ),
        pytest.param(
            f'["{PAD}{CJK}'.encode()[:-1],
            UnicodeDecodeError,
            id="cut_inside_a_rewritten_character",
        ),
        pytest.param(
            f'["{PAD}{CJK}", "'.encode() + b'\x80"]',
            UnicodeDecodeError,
            id="invalid_utf8_outside_the_rewritten_characters",
        ),
        # A text-mode read decodes the whole file before json sees any of it.
        pytest.param(
            f'["{PAD}\\{CJK}", "'.encode() + b'\x80"]',
            UnicodeDecodeError,
            id="invalid_utf8_wins_over_the_bad_escape",
        ),
    ],
)
def test_invalid_json_still_raises(tmp_path: Path, payload: bytes, error) -> None:
    path = tmp_path / "kv.json"
    path.write_bytes(payload)
    with pytest.raises(error):
        json.loads(_text_mode_read(path))
    with pytest.raises(error):
        load_json(str(path))


@pytest.mark.usefixtures("rewrite_small_files")
@pytest.mark.parametrize(
    ("payload", "rewritten", "widest"),
    [
        pytest.param(b'{"a": 1}', False, "\x7f", id="ascii"),
        # U+0080..U+00FF already fits a one-byte str: nothing to gain.
        pytest.param(f'["{PAD}{E}"]'.encode(), False, "\xff", id="one_latin1"),
        pytest.param(f'["{PAD}{EMOJI}"]'.encode(), True, "\x7f", id="one_emoji"),
        pytest.param(f'["{PAD}{CJK}"]'.encode(), True, "\x7f", id="one_cjk"),
        pytest.param(
            f'["{PAD}{E}{CJK}"]'.encode(), True, "\xff", id="latin1_kept_beside_cjk"
        ),
        pytest.param(
            f'["{CJK * 60}{EMOJI}"]'.encode(), True, "￿", id="emoji_in_cjk_text"
        ),
        # Escaping 60 CJK characters costs more than the two-byte str they force.
        pytest.param(f'["{CJK * 60}"]'.encode(), False, "￿", id="dense_cjk"),
        # Cheaper escaped, but by less than the gain that justifies rewriting.
        pytest.param(f'["{PAD}{CJK * 10}"]'.encode(), False, "￿", id="marginal_gain"),
        # A dozen escaped characters for each emoji: the four-byte str is cheaper.
        pytest.param(
            f'["{EMOJI * 30}"]'.encode(), False, "\U0010ffff", id="dense_emoji"
        ),
        pytest.param(
            f'["{PAD}\\\\{CJK}{EMOJI}{CJK}-{CJK}"]'.encode(),
            True,
            "\x7f",
            id="escaped_backslash_then_two_runs_of_wide_characters",
        ),
        pytest.param(BOM + f'["{PAD}{CJK}"]'.encode(), True, "\x7f", id="bom"),
    ],
)
def test_valid_json_still_loads(
    tmp_path: Path, monkeypatch, payload: bytes, rewritten: bool, widest: str
) -> None:
    """The value is the text-mode one whichever read is chosen.

    The width of the text handed to ``json.loads`` is what tells a rewritten
    read from one that silently skipped a character, so it is pinned too:
    nothing wider than ``widest`` remains, and what is not wider is kept as
    itself. Scan windows of a few bytes put a window edge inside every
    character and every run of them.
    """
    path = tmp_path / "kv.json"
    path.write_bytes(payload)
    old_text = _text_mode_read(path)
    expected = json.loads(old_text)
    kept = {c for c in old_text if c <= widest}

    wrong = []
    for window in [*range(1, 17), 1 << 20]:
        monkeypatch.setattr(lightrag_utils, "_JSON_SCAN_WINDOW", window)
        text = read_json_text(str(path))
        if load_json(str(path)) != expected:
            wrong.append((window, "value"))
        if (text != old_text) != rewritten:
            wrong.append((window, "choice of read"))
        if max(text) > widest or not kept <= set(text):
            wrong.append((window, "width"))
    assert wrong == []


def test_empty_object_json_is_not_none(tmp_path: Path) -> None:
    path = tmp_path / "kv.json"
    path.write_text("{}", encoding="utf-8")
    assert load_json(str(path)) == {}


@pytest.mark.parametrize(
    ("character", "old_width"), [(EMOJI, 4), (CJK, 2)], ids=["emoji", "cjk"]
)
def test_one_wide_character_does_not_widen_the_whole_read(
    tmp_path: Path, character: str, old_width: int
) -> None:
    """The defect: one character set the width of every character read.

    New test: no test here builds a file above the 1 MiB floor or measures an
    allocation. The file is a snapshot in miniature, base64-like filler plus
    one character of text; the old read is the control and must show the
    widening, or the bounds on the new one would prove nothing.
    """
    size = 4 << 20
    path = tmp_path / "vdb.json"
    path.write_bytes(
        ('{"matrix": "' + "A" * size + f'", "content": "{character}"' + "}").encode()
    )

    old_peak, old_text = _traced_peak(_text_mode_read, path)
    new_peak, new_text = _traced_peak(read_json_text, str(path))

    assert sys.getsizeof(old_text) > (old_width - 0.1) * size
    assert sys.getsizeof(new_text) < 1.1 * size
    assert new_peak < 0.9 * old_peak
    assert json.loads(new_text) == json.loads(old_text)


def test_text_dense_file_costs_what_the_plain_read_costs(tmp_path: Path) -> None:
    """Escaping CJK text would triple its ``str``; such a file must not pay.

    New test for the same reason as the one above: it needs a file above the
    1 MiB floor and an allocation measurement, here of the counting pass that
    precedes the unchanged read.
    """
    text = "".join(chr(0x4E00 + i) for i in range(2000)) * 512
    path = tmp_path / "kv.json"
    path.write_bytes(json.dumps({"text": text}, ensure_ascii=False).encode())

    old_peak, old_text = _traced_peak(_text_mode_read, path)
    new_peak, new_text = _traced_peak(read_json_text, str(path))

    assert new_text == old_text
    assert new_peak <= 1.05 * old_peak


def test_small_file_keeps_the_plain_read(tmp_path: Path) -> None:
    """Under the size floor a wide character is left alone, whatever it costs.

    New test: every other rewriting case here lifts the floor, so none can see
    it; this is the one that goes red if the floor stops being honoured.
    """
    path = tmp_path / "kv.json"
    path.write_bytes(f'["{PAD}{EMOJI}"]'.encode())
    assert read_json_text(str(path)) == _text_mode_read(path)
