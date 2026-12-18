"""Process-wide cap on resource-limited parser child processes at work.

Every parser that hands untrusted input to a CPU-bound child (PDF text
extraction, SVG rasterization) holds a slot from :func:`child_slot` while the
child works on it. All such children share ONE cap, ``MAX_PARALLEL_PARSE_NATIVE``
read from the environment, so the host's worst case stays that many busy cores
whichever parsers the uploads reach. A caller that finds no free slot waits in
its thread.

Never nest :func:`child_slot`: a thread holding a slot that waits for another
can deadlock once every slot is held that way.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from lightrag.constants import DEFAULT_MAX_PARALLEL_PARSE_NATIVE
from lightrag.utils import get_env_value

# Children working right now, across every thread and LightRAG instance of
# this process.
_slot_available = threading.Condition()
_active_children = 0


@contextmanager
def child_slot() -> Iterator[None]:
    """Hold one of this process's child-process slots, waiting for a free one.

    The pipeline's parse pool already runs at most
    ``MAX_PARALLEL_PARSE_NATIVE`` documents at a time, but only per pipeline
    run. This cap holds for the whole process, whoever calls: several LightRAG
    instances, a caller's own threads, or children that outlive a cancelled
    run.
    """
    global _active_children
    limit = max(
        1,
        get_env_value(
            "MAX_PARALLEL_PARSE_NATIVE", DEFAULT_MAX_PARALLEL_PARSE_NATIVE, int
        ),
    )
    with _slot_available:
        while _active_children >= limit:
            _slot_available.wait()
        _active_children += 1
    try:
        yield
    finally:
        with _slot_available:
            _active_children -= 1
            _slot_available.notify()


__all__ = ["child_slot"]
