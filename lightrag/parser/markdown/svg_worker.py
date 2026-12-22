"""CairoSVG rasterization, runnable as a resource-limited child process.

Rules:

* **Import nothing but the standard library at module level, and never
  ``lightrag``.** ``lightrag.parser.markdown.svg_budget`` runs this file by
  path as ``python -P svg_worker.py``; importing the package would add seconds
  and hundreds of megabytes to every document. CairoSVG is imported on the
  first request.
* The parent passes everything through the header and the request lines (see
  :func:`main`). Do not read LightRAG configuration from the environment here.
* One child serves every SVG of one document, one request at a time. A
  request that runs out of CPU is answered with a refusal and the child keeps
  serving; the process-wide limits set in :func:`_apply_rlimits` are the
  backstop for what the per-request timer cannot interrupt.
* Arm and disarm the per-request timer only through :func:`_start_cpu_timer`
  and :func:`_stop_cpu_timer`. The timer repeats on purpose: Python discards
  an exception raised inside a destructor callback, so a single expiry can be
  lost and the render would run on unbounded.

Protocol, limits and the reasons for them: docs/design/SvgRasterizationBudget.md.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from typing import Any

KIND_OK = "ok"
KIND_BUDGET = "budget"
KIND_ERROR = "error"


class _CpuBudgetExceeded(BaseException):
    """Raised by the profiling timer inside CairoSVG.

    A ``BaseException`` so that no ``except Exception`` inside CairoSVG or its
    dependencies can swallow it and keep rendering.
    """


# CPU seconds between expiries once a request is over its allowance. Python
# discards an exception raised while a destructor callback runs (cairocffi
# frees cairo objects through ``ffi.gc``), so one expiry may never reach
# CairoSVG's frames; the next one does.
_CPU_TIMER_RETRY_SECONDS = 0.05

# True only while a render is under its timer. An expiry that arrives after
# the render ended (a repeat, or a signal already pending when the timer was
# stopped) must not raise into the protocol loop.
_cpu_timer_armed = False


def _on_cpu_timer(signum: int, frame: Any) -> None:
    if _cpu_timer_armed:
        raise _CpuBudgetExceeded()


def _start_cpu_timer(cpu_seconds: float) -> None:
    global _cpu_timer_armed
    _cpu_timer_armed = True
    signal.setitimer(signal.ITIMER_PROF, cpu_seconds, _CPU_TIMER_RETRY_SECONDS)


def _stop_cpu_timer() -> None:
    """Disarm the timer; safe to call again, and against a late expiry."""
    global _cpu_timer_armed
    while True:
        try:
            _cpu_timer_armed = False
            signal.setitimer(signal.ITIMER_PROF, 0)
            return
        except _CpuBudgetExceeded:
            continue


def _apply_rlimits(cpu_seconds: float, memory_bytes: int) -> None:
    """Hard operating-system limits for the whole child (POSIX only)."""
    try:
        import resource
    except ImportError:  # Windows: the parent's wall-clock timeout remains
        return

    def limit(which: int, soft: int, hard: int) -> None:
        try:
            _, current_hard = resource.getrlimit(which)
            if current_hard != resource.RLIM_INFINITY:
                soft, hard = min(soft, current_hard), min(hard, current_hard)
            resource.setrlimit(which, (soft, hard))
        except (ValueError, OSError):
            pass  # not supported here (e.g. RLIMIT_AS on macOS)

    limit(resource.RLIMIT_CORE, 0, 0)
    if cpu_seconds > 0:
        soft = int(cpu_seconds) + 1
        limit(resource.RLIMIT_CPU, soft, soft + 2)
    if memory_bytes > 0:
        # Address space, not resident memory, so allow twice the budget.
        limit(resource.RLIMIT_AS, memory_bytes * 2, memory_bytes * 2)


def _read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("request truncated")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def render(data: bytes, cpu_seconds: float) -> tuple[dict[str, Any], bytes]:
    """Rasterize one SVG; return ``(status, png)``.

    ``status`` has ``kind`` (``ok`` / ``budget`` / ``error``), ``cpu`` (CPU
    seconds this request used) and, unless ``ok``, ``message``.
    """
    timer = cpu_seconds > 0 and hasattr(signal, "setitimer")
    started = time.process_time()
    png = b""
    try:
        import cairosvg

        try:
            if timer:
                _start_cpu_timer(cpu_seconds)
            png = cairosvg.svg2png(bytestring=data)
        finally:
            if timer:
                _stop_cpu_timer()
        status: dict[str, Any] = {"kind": KIND_OK}
    except _CpuBudgetExceeded:
        status = {
            "kind": KIND_BUDGET,
            "message": f"rendering used more than {cpu_seconds:g} CPU seconds",
        }
    except MemoryError:
        status = {"kind": KIND_BUDGET, "message": "rendering ran out of memory"}
    except Exception as exc:
        status = {"kind": KIND_ERROR, "message": f"{type(exc).__name__}: {exc}"}
    if timer:
        # Again, for an expiry that interrupted the ``finally`` above.
        _stop_cpu_timer()
    status["message"] = str(status.get("message", ""))[:500]
    status["cpu"] = time.process_time() - started
    return status, png or b""


def main() -> None:
    """Serve render requests on stdin until it closes.

    The header is one JSON line: ``path`` (the parent's ``sys.path``) and the
    process limits ``cpu_seconds`` and ``memory_bytes``. Each request is one
    JSON line ``{"size": n, "cpu_seconds": s}`` followed by ``n`` bytes of
    SVG. Each response is one JSON line (see :func:`render`) with ``size``,
    followed by that many bytes of PNG.
    """
    import warnings

    stdin = sys.stdin.buffer
    # The protocol owns the original stdout; anything a library prints goes
    # to the null device instead of corrupting a response.
    out = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.close(devnull)

    header = json.loads(stdin.readline())
    _apply_rlimits(
        float(header.get("cpu_seconds") or 0), int(header.get("memory_bytes") or 0)
    )
    sys.path[:] = [str(entry) for entry in header.get("path") or sys.path]
    warnings.simplefilter("ignore")
    if hasattr(signal, "SIGPROF"):
        signal.signal(signal.SIGPROF, _on_cpu_timer)

    while True:
        line = stdin.readline()
        if not line:
            return  # the parent closed the pipe, or died
        request = json.loads(line)
        data = _read_exact(stdin, int(request.get("size") or 0))
        status, png = render(data, float(request.get("cpu_seconds") or 0))
        status["size"] = len(png)
        out.write(json.dumps(status).encode("ascii", "replace") + b"\n")
        out.write(png)
        out.flush()


if __name__ == "__main__":
    main()
