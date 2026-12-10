"""Tests for the resource-limited SVG rasterizer of the native Markdown engine.

The rasterizer renders a document's SVGs in one child process, bounded in CPU
per image and per document. See ``lightrag/parser/markdown/svg_budget.py``.
"""

from __future__ import annotations

import signal
import sys
import threading
import time
import types

import pytest

from lightrag.parser import child_slots
from lightrag.parser.markdown import parser as md_parser
from lightrag.parser.markdown import svg_budget, svg_worker
from lightrag.parser.markdown.svg_budget import SvgRasterizer

pytestmark = pytest.mark.offline

_PLAIN_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">'
    b'<rect width="4" height="4" fill="red"/></svg>'
)


def _nested_use_svg(depth: int = 5, fanout: int = 10) -> bytes:
    """A 10x10 canvas whose ``<use>`` references expand to fanout**depth
    elements: about 30 CPU seconds in CairoSVG at depth 5."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" width="10" height="10"><defs>'
        '<g id="g0"><rect width="1" height="1"/></g>'
    ]
    for level in range(1, depth + 1):
        parts.append(
            f'<g id="g{level}">'
            + f'<use xlink:href="#g{level - 1}"/>' * fanout
            + "</g>"
        )
    parts.append(f'</defs><use xlink:href="#g{depth}"/></svg>')
    return "".join(parts).encode()


def _rasterizer(**overrides) -> tuple[SvgRasterizer, list[str]]:
    refusals: list[str] = []
    options = {
        "max_cpu_seconds": 5,
        "total_cpu_seconds": 60,
        "max_memory_mb": 1024,
        "max_output_bytes": 25 * 1024 * 1024,
        "on_budget": lambda: refusals.append("refused"),
    }
    options.update(overrides)
    return SvgRasterizer(**options), refusals


@pytest.fixture(scope="module")
def require_svg_rasterizer():
    if md_parser.check_svg_rasterizer() is not None:
        pytest.skip("SVG rendering requires CairoSVG with a working native libcairo")


@pytest.mark.skipif(sys.platform == "win32", reason="needs the profiling timer")
def test_image_over_its_cpu_budget_is_refused_and_the_child_keeps_serving(
    require_svg_rasterizer, monkeypatch
):
    spawned: list = []
    real_popen = svg_budget.subprocess.Popen

    def popen(*args, **kwargs):
        spawned.append(real_popen(*args, **kwargs))
        return spawned[-1]

    monkeypatch.setattr(svg_budget.subprocess, "Popen", popen)
    rasterizer, refusals = _rasterizer(max_cpu_seconds=0.3)
    with rasterizer:
        assert rasterizer.render(_nested_use_svg()) is None
        assert refusals == ["refused"]
        # Stopped at its own allowance, not at the end of the render.
        assert 0.3 <= rasterizer.cpu_used < 2
        png = rasterizer.render(_PLAIN_SVG)
    assert png is not None and png.startswith(b"\x89PNG")
    assert len(spawned) == 1
    assert spawned[0].poll() is not None


@pytest.mark.skipif(sys.platform == "win32", reason="needs the profiling timer")
def test_cpu_timer_fires_again_after_a_discarded_expiry(monkeypatch):
    """Python discards an exception raised inside a destructor callback, as
    cairocffi's ``ffi.gc`` ones: the first expiry can be lost that way."""
    discarded: list[str] = []

    def spin(deadline: float) -> None:
        while time.process_time() < deadline:
            pass

    def svg2png(bytestring: bytes) -> bytes:
        # Bounded, so a regression fails the assertions instead of hanging.
        deadline = time.process_time() + 3
        try:
            spin(deadline)
        except svg_worker._CpuBudgetExceeded:
            discarded.append("first expiry")
        spin(deadline)
        return b"rendered past the budget"

    monkeypatch.setitem(sys.modules, "cairosvg", types.SimpleNamespace(svg2png=svg2png))
    previous = signal.signal(signal.SIGPROF, svg_worker._on_cpu_timer)
    try:
        status, png = svg_worker.render(b"<svg/>", 0.05)
        # Disarmed: a later expiry would raise into the next request's parsing.
        assert signal.getitimer(signal.ITIMER_PROF) == (0.0, 0.0)
        spin(time.process_time() + 0.1)
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)
    assert discarded == ["first expiry"]
    assert (status["kind"], png) == (svg_worker.KIND_BUDGET, b"")
    assert 0.05 <= status["cpu"] < 1


def test_document_budget_caps_each_request_and_then_refuses_without_rendering():
    rasterizer, refusals = _rasterizer(max_cpu_seconds=5, total_cpu_seconds=8)
    limits: list[float] = []

    def request(raw: bytes, cpu_limit: float):
        limits.append(cpu_limit)
        return {"kind": "ok", "cpu": cpu_limit}, b"\x89PNG"

    rasterizer._request = request
    assert rasterizer.render(_PLAIN_SVG) == b"\x89PNG"
    assert rasterizer.render(_PLAIN_SVG) == b"\x89PNG"
    assert rasterizer.render(_PLAIN_SVG) is None
    assert rasterizer.render(_PLAIN_SVG) is None
    # The second request gets only what the document has left.
    assert limits == [5, 3]
    assert refusals == ["refused", "refused"]


@pytest.mark.parametrize(
    ("worker_source", "wall_clock_factor", "reason"),
    [
        pytest.param(
            "import sys, time\nsys.stdin.buffer.readline()\ntime.sleep(60)\n",
            # A 50 ms deadline: the kill path, without a real wait worth noting.
            0.05,
            "did not finish within",
            id="hangs",
        ),
        pytest.param(
            "import sys\nsys.stdin.buffer.readline()\nsys.stdin.buffer.readline()\n",
            # A deadline the child's exit always beats, so death is what stops it.
            30,
            "rendering process stopped",
            id="dies-mid-request",
        ),
    ],
)
def test_child_that_never_answers_is_stopped_and_charged(
    tmp_path,
    monkeypatch,
    lightrag_log_records,
    worker_source,
    wall_clock_factor,
    reason,
):
    script = tmp_path / "fake_worker.py"
    script.write_text(worker_source, encoding="utf-8")
    monkeypatch.setattr(svg_budget, "_WORKER_PATH", str(script))
    monkeypatch.setattr(svg_budget, "_WALL_CLOCK_FACTOR", wall_clock_factor)
    monkeypatch.setattr(svg_budget, "_WALL_CLOCK_SLACK_SECONDS", 0)
    rasterizer, refusals = _rasterizer(max_cpu_seconds=1)

    assert rasterizer.render(_PLAIN_SVG) is None
    assert refusals == ["refused"]
    # What the child used is unknown, so its whole allowance is charged.
    assert rasterizer.cpu_used == 1
    assert rasterizer._proc is None
    messages = [record.getMessage() for record in lightrag_log_records]
    assert any(reason in message for message in messages), messages


class _SignallingCondition(threading.Condition):
    """A Condition that reports when a thread starts waiting on it."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


def test_rendering_holds_the_shared_child_slot(monkeypatch):
    monkeypatch.setenv("MAX_PARALLEL_PARSE_NATIVE", "1")
    condition = _SignallingCondition()
    monkeypatch.setattr(child_slots, "_slot_available", condition)
    rasterizer, _ = _rasterizer()
    rendered = threading.Event()

    def request(raw: bytes, cpu_limit: float):
        rendered.set()
        return {"kind": "ok", "cpu": 0.1}, b"\x89PNG"

    rasterizer._request = request
    results: list = []
    with child_slots.child_slot():
        worker = threading.Thread(target=lambda: results.append(rasterizer.render(b"")))
        worker.start()
        # The render is queued behind the held slot, not running beside it.
        assert condition.waiting.wait(timeout=10)
        assert not rendered.is_set()
    worker.join(timeout=10)
    assert rendered.is_set()
    assert results == [b"\x89PNG"]


def test_limits_come_from_their_own_environment_variables(monkeypatch):
    monkeypatch.setenv("NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS", "7")
    monkeypatch.setenv("NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS", "41")
    monkeypatch.setenv("NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB", "0")
    rasterizer = md_parser._svg_rasterizer_from_env(max_output_bytes=123)
    assert rasterizer.max_cpu_seconds == 7
    assert rasterizer.total_cpu_seconds == 41
    # 0 is not "unlimited": a budget falls back to its default.
    assert (
        rasterizer.max_memory_mb == svg_budget.DEFAULT_NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB
    )
    assert rasterizer.max_output_bytes == 123
