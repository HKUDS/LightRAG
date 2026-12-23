"""Every string input of the API is either marked as free text or listed here.

A WAF in front of the server excludes the marked inputs from its injection
rules, and ``docs/ReverseProxySecurity.md`` lists them for operators. A new
route must not fall out of either silently.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

from lightrag.base import OllamaServerInfos
from tests.api.routes.test_login_route import _FakeLightRAG

pytestmark = pytest.mark.offline

_DOCS = Path(__file__).parents[2] / "docs"
_MARKER = "x-lightrag-free-text"

# These routes parse the body themselves, so it is not in the OpenAPI schema.
_RAW_BODIES = {
    "POST /api/chat": ("ollama_api", "OllamaChatRequest"),
    "POST /api/generate": ("ollama_api", "OllamaGenerateRequest"),
    "POST /v1/chat/completions": ("openai_api", "OpenAIChatRequest"),
}

_NO_BODY = {
    "DELETE /documents",
    "DELETE /documents/query_cache",
    "POST /documents/cancel_pipeline",
    "POST /documents/reprocess_failed",
    "POST /documents/scan",
}

# String inputs that never carry prose: server-issued ids, hashes, roles, model
# names and base64 images. The /login form is FastAPI's own class and cannot be
# marked; the guide covers its password separately.
_CONSTRAINED = {
    "DELETE /documents/delete_document": {"doc_ids"},
    "GET /documents/scan/status/{track_id}": {"track_id"},
    "GET /documents/source_conflicts": {"cursor"},
    "GET /documents/track_status/{track_id}": {"track_id"},
    "GET /graph/document": {"doc_id"},
    "GET /ui/customization": {"locale"},
    "GET /ui/customization/assets/{asset_hash}/{asset_id}": {"asset_hash", "asset_id"},
    "POST /api/chat": {"model", "messages[].role", "messages[].images"},
    "POST /api/generate": {"model"},
    "POST /documents/source_check": {"files[].sha256"},
    "POST /documents/source_conflicts/repair": {
        "primary_doc_id",
        "expected_candidate_fingerprint",
    },
    "POST /login": {
        "grant_type",
        "username",
        "password",
        "scope",
        "client_id",
        "client_secret",
    },
    "POST /query": {"doc_ids"},
    "POST /query/data": {"doc_ids"},
    "POST /query/stream": {"doc_ids"},
    "POST /v1/chat/completions": {"model", "messages[].role"},
}


class _FakeRAG(_FakeLightRAG):
    ollama_server_infos = OllamaServerInfos()


@pytest.fixture(scope="module")
def schema() -> Iterator[dict[str, Any]]:
    with pytest.MonkeyPatch.context() as patch:
        for name in ("AUTH_ACCOUNTS", "TOKEN_SECRET", "LIGHTRAG_API_PREFIX"):
            patch.setenv(name, "")
        patch.setenv("LLM_BINDING", "ollama")
        patch.setenv("EMBEDDING_BINDING", "ollama")
        patch.setenv("EMBEDDING_MODEL", "bge-m3:latest")
        # With a key configured the X-API-Key header is a security scheme.
        # Without one its parameter shows up in the schema as a query string.
        patch.setenv("LIGHTRAG_API_KEY", "key")
        patch.setattr(sys, "argv", ["lightrag-server"])

        import lightrag.api.config as config

        args = config.parse_args()
        config.initialize_config(args, force=True)

        import lightrag.api.lightrag_server as server

        patch.setattr(server, "LightRAG", _FakeRAG)
        patch.setattr(server, "check_frontend_build", lambda: (True, False))
        yield server.create_app(args).openapi()


def _string_inputs(
    node: dict[str, Any], definitions: dict[str, Any], name: str = ""
) -> Iterator[tuple[str, bool]]:
    """Yield ``(name, marked)`` for each part of ``node`` that accepts a string.

    A marked node is one input, whatever it contains. An object without declared
    properties accepts strings under any key.
    """
    if node.get(_MARKER):
        yield name, True
        return
    if "$ref" in node:
        node = definitions[node["$ref"].rsplit("/", 1)[-1]]
    if "enum" in node or "const" in node:
        return
    branches = node.get("anyOf") or node.get("oneOf") or node.get("allOf")
    if branches:
        for branch in branches:
            yield from _string_inputs(branch, definitions, name)
    elif "properties" in node:
        for key, child in node["properties"].items():
            yield from _string_inputs(
                child, definitions, f"{name}.{key}" if name else key
            )
    elif node.get("type") == "array":
        items = node.get("items", {})
        nested = "$ref" in items
        yield from _string_inputs(items, definitions, f"{name}[]" if nested else name)
    elif node.get("type") in (None, "string", "object"):
        yield name, False


@pytest.fixture(scope="module")
def inputs(schema) -> dict[str, dict[str, bool]]:
    found: dict[str, dict[str, bool]] = {}
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            route = f"{method.upper()} {path}"
            definitions = schema["components"]["schemas"]
            rows = {}
            for parameter in operation.get("parameters", []):
                rows.update(
                    _string_inputs(parameter["schema"], definitions, parameter["name"])
                )
            for content in operation.get("requestBody", {}).get("content", {}).values():
                rows.update(_string_inputs(content["schema"], definitions))
            if route in _RAW_BODIES:
                module, model = _RAW_BODIES[route]
                routers = importlib.import_module(f"lightrag.api.routers.{module}")
                body = getattr(routers, model).model_json_schema()
                rows.update(_string_inputs(body, body.get("$defs", {})))
            found[route] = rows
    return found


def _select(inputs, *, marked: bool) -> dict[str, set[str]]:
    selected = {
        route: {name for name, is_marked in rows.items() if is_marked is marked}
        for route, rows in inputs.items()
    }
    return {route: names for route, names in selected.items() if names}


def test_every_unmarked_string_input_is_a_known_constrained_one(inputs):
    assert _select(inputs, marked=False) == _CONSTRAINED


def test_every_route_without_a_body_schema_is_known(schema):
    """A route that reads its body by hand is invisible to the test above."""
    undeclared = {
        f"{method.upper()} {path}"
        for path, operations in schema["paths"].items()
        for method, operation in operations.items()
        if method != "get" and "requestBody" not in operation
    }
    assert undeclared == _NO_BODY | set(_RAW_BODIES)


@pytest.mark.parametrize(
    "guide", ["ReverseProxySecurity.md", "ReverseProxySecurity-zh.md"]
)
def test_guide_lists_the_marked_inputs(inputs, guide):
    rows = re.findall(
        r"^\| `([A-Z]+ /[^`]*)` \| (.+) \|$", (_DOCS / guide).read_text("utf-8"), re.M
    )
    listed = {route: set(re.findall(r"`([^`]+)`", names)) for route, names in rows}
    assert listed == _select(inputs, marked=True)


def test_crs_example_excludes_every_marked_input(inputs):
    conf = (_DOCS / "examples/reverse-proxy/crs-exclusions.conf").read_text("utf-8")
    rules = [line for line in conf.splitlines() if line.startswith("SecRule")]
    marked = _select(inputs, marked=True)
    assert marked.pop("POST /documents/upload") == {"file"}  # !FILES in the example
    for rule in rules:
        assert "|!FILES|" in rule
        missing = set()
        for name in set().union(*marked.values()):
            pattern = r"\..*\.".join(
                part.replace(".", r"\.") for part in name.split("[].")
            )
            targets = (f"!ARGS:{pattern}|", f"?{pattern}$/", f"?{pattern}\\./")
            if not any(target in rule for target in targets):
                missing.add(name)
        assert not missing, rule.split('"')[1]
