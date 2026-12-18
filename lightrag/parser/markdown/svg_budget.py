"""Resource-limited SVG rasterization for the native Markdown engine.

CairoSVG bounds neither the work behind a small canvas nor the time it takes:
nested ``<use>`` references multiply, so an SVG of about a kilobyte that
declares a 10x10 canvas can cost tens of CPU seconds, and a document can carry
any number of them. Rendering therefore runs in a child process, one per
document, under three limits: CPU per image, CPU per document, and memory.

Rules for callers:

* Rasterize SVG only through :class:`SvgRasterizer`. Calling CairoSVG in the
  server process has no CPU or memory bound. The one exception is the startup
  probe :func:`lightrag.parser.markdown.parser.check_svg_rasterizer`, which
  renders a fixed one-pixel SVG.
* Create one rasterizer per document and :meth:`SvgRasterizer.close` it when
  the document is done (it is a context manager). Its CPU budget is the
  document's; sharing one across documents shares that budget.
* :meth:`SvgRasterizer.render` never raises: ``None`` means skip the image.
  An image refused by a limit also calls ``on_budget``, so the caller can
  count it separately from an ordinary rendering failure.
* While the child renders, the caller holds a slot of
  :func:`lightrag.parser.child_slots.child_slot`, shared with PDF extraction.

Design, protocol and accepted limits: docs/design/SvgRasterizationBudget.md.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lightrag.parser.child_slots import child_slot
from lightrag.parser.markdown import svg_worker
from lightrag.utils import logger

_WORKER_PATH = str(Path(svg_worker.__file__).resolve())

# CPU seconds ONE SVG may use (NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS). An
# ordinary diagram renders in well under a second.
DEFAULT_NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS = 5
# CPU seconds ALL SVGs of one document may use together
# (NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS). With the default parse concurrency
# of 5 this bounds one upload wave to 5 cores for a minute.
DEFAULT_NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS = 60
# Memory of the rendering child (NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB). The
# largest canvas NATIVE_MD_IMAGE_MAX_SVG_PIXELS admits by default is 64 MiB.
DEFAULT_NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB = 1024

# The wall clock is the last resort, for a render the CPU timer cannot
# interrupt (a long C call, or Windows, which has no profiling timer). It
# allows for a host where the child gets only a fraction of a core, and for
# CairoSVG's import on the first request.
_WALL_CLOCK_FACTOR = 4
_WALL_CLOCK_SLACK_SECONDS = 30
_MAX_STATUS_BYTES = 64 * 1024
# Slack on the child's lifetime CPU limit for its start-up and the requests'
# own bookkeeping; the parent's accounting stops it long before.
_CHILD_CPU_SLACK_SECONDS = 10


class _ChildFailed(Exception):
    """The child died, broke the protocol or ran out of wall-clock time."""


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass


class SvgRasterizer:
    """Render the SVGs of one document to PNG in one resource-limited child."""

    def __init__(
        self,
        *,
        max_cpu_seconds: float,
        total_cpu_seconds: float,
        max_memory_mb: int,
        max_output_bytes: int,
        on_budget: Callable[[], None] | None = None,
    ) -> None:
        self.max_cpu_seconds = max_cpu_seconds
        self.total_cpu_seconds = total_cpu_seconds
        self.max_memory_mb = max_memory_mb
        self.max_output_bytes = max_output_bytes
        self.cpu_used = 0.0
        self._on_budget = on_budget
        self._proc: subprocess.Popen | None = None
        self._finalizer: weakref.finalize | None = None
        self._unavailable = False
        self._budget_warned = False

    def __enter__(self) -> "SvgRasterizer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Stop the child, if one was started. Safe to call more than once."""
        if self._finalizer is not None:
            self._finalizer()
            self._finalizer = None
        self._proc = None

    def render(self, raw: bytes) -> bytes | None:
        """PNG bytes for ``raw``, or ``None`` to skip the image (logged)."""
        if self._unavailable:
            return None
        remaining = self.total_cpu_seconds - self.cpu_used
        if remaining <= 0:
            if not self._budget_warned:
                logger.warning(
                    "[native_md] document spent its %gs SVG rendering budget; "
                    "skipping its remaining SVG images "
                    "(env NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS)",
                    self.total_cpu_seconds,
                )
                self._budget_warned = True
            self._refused()
            return None
        cpu_limit = min(self.max_cpu_seconds, remaining)
        with child_slot():
            try:
                status, png = self._request(raw, cpu_limit)
            except OSError as exc:
                self._unavailable = True
                logger.warning(
                    "[native_md] cannot start the SVG rendering process (%s); "
                    "SVG images will be skipped",
                    exc,
                )
                return None
            except _ChildFailed as exc:
                # Charge the whole allowance: what the child used is unknown.
                self.cpu_used += cpu_limit
                logger.warning("[native_md] SVG rasterization stopped: %s", exc)
                self._refused()
                return None
        self.cpu_used += max(0.0, float(status.get("cpu") or 0.0))
        kind = status.get("kind")
        if kind == svg_worker.KIND_OK:
            return png
        message = status.get("message") or "SVG rasterization failed"
        if kind == svg_worker.KIND_BUDGET:
            logger.warning(
                "[native_md] SVG skipped: %s (env NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS"
                " / NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB)",
                message,
            )
            self._refused()
        else:
            logger.warning("[native_md] SVG rasterization failed: %s", message)
        return None

    def _refused(self) -> None:
        if self._on_budget is not None:
            self._on_budget()

    def _child(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        # -P keeps this directory (which has a parser.py) off sys.path.
        proc = subprocess.Popen(
            [sys.executable, "-P", _WORKER_PATH],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._proc = proc
        self._finalizer = weakref.finalize(self, _kill, proc)
        header = {
            "path": [str(entry) for entry in sys.path],
            "cpu_seconds": (
                self.total_cpu_seconds + _CHILD_CPU_SLACK_SECONDS
                if self.total_cpu_seconds > 0
                else 0
            ),
            "memory_bytes": max(0, self.max_memory_mb) * 1024 * 1024,
        }
        assert proc.stdin is not None
        try:
            proc.stdin.write(json.dumps(header).encode("ascii") + b"\n")
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise _ChildFailed(f"the rendering process exited at start ({exc})")
        return proc

    def _request(self, raw: bytes, cpu_limit: float) -> tuple[dict[str, Any], bytes]:
        proc = self._child()
        outcome: dict[str, Any] = {}

        def exchange() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                request = {"size": len(raw), "cpu_seconds": cpu_limit}
                proc.stdin.write(json.dumps(request).encode("ascii") + b"\n")
                proc.stdin.write(raw)
                proc.stdin.flush()
                line = proc.stdout.readline(_MAX_STATUS_BYTES)
                status = json.loads(line)
                size = int(status.get("size") or 0)
                if size > self.max_output_bytes:
                    raise _ChildFailed(
                        f"rendered PNG exceeds {self.max_output_bytes} bytes"
                    )
                png = proc.stdout.read(size) if size else b""
                if len(png) != size:
                    raise _ChildFailed("the rendering process ended mid-response")
                outcome["result"] = (status, png)
            except BaseException as exc:  # noqa: BLE001 - reported below
                outcome["error"] = exc

        wall_seconds = (
            cpu_limit * _WALL_CLOCK_FACTOR + _WALL_CLOCK_SLACK_SECONDS
            if cpu_limit > 0
            else None
        )
        worker = threading.Thread(target=exchange, daemon=True)
        worker.start()
        worker.join(wall_seconds)
        if worker.is_alive():
            self.close()  # kills the child, which ends the blocked read
            worker.join()
            raise _ChildFailed(
                f"rendering did not finish within {wall_seconds:g} seconds of "
                "wall-clock time (derived from NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS)"
            )
        if "error" in outcome:
            self.close()
            error = outcome["error"]
            if isinstance(error, _ChildFailed):
                raise error
            raise _ChildFailed(
                "the rendering process stopped, most likely at its CPU or memory "
                f"limit ({type(error).__name__}: {error})"
            )
        return outcome["result"]


__all__ = [
    "DEFAULT_NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS",
    "DEFAULT_NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB",
    "DEFAULT_NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS",
    "SvgRasterizer",
]
