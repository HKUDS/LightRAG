"""Print a tool's JSON report on stdout, whatever stdout's encoding is."""

from __future__ import annotations

import codecs
import json
import sys
from typing import Any


def print_json(payload: Any, **dump_kwargs: Any) -> None:
    """Print ``payload`` as one JSON document on ``sys.stdout``.

    Non-ASCII text stays readable when stdout is UTF-8 and is ASCII-escaped
    on any other encoding (a cp1252 or GBK pipe), which parses to the same
    JSON. Never print a tool's report with ``ensure_ascii=False`` directly:
    a ``UnicodeEncodeError`` after the work is done turns into exit status 1,
    which the tools document as a result ("graphs differ", "failed").
    Mirrors ``_emit_json`` in ``lightrag_cli.cli``, which cannot be shared
    because ``lightrag-cli`` must not import ``lightrag``.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        utf8 = codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        utf8 = False
    print(json.dumps(payload, ensure_ascii=not utf8, **dump_kwargs))
