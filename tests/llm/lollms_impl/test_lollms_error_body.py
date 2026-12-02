"""The lollms server answers some internal generation failures with HTTP 200.

Its own exception handler for ``/lollms_generate`` (model not loaded, a
callback exception, a mid-generation crash) returns the plain dict
``{"status": False, "error": "..."}``; FastAPI serializes a returned dict as
a 2xx JSON body rather than raising an HTTP error status. ``raise_for_status``
therefore never fires, so the adapter must recognize this specific envelope
itself rather than hand the error text back as if it were the completion.
"""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from lightrag.llm.lollms import lollms_model_if_cache

pytestmark = pytest.mark.offline


async def test_embedded_error_body_raises_instead_of_being_returned():
    async def generate(request):
        # Mirrors lollms-webui's elf_server except-block: a plain dict
        # returned from a FastAPI route becomes a 200 JSON response.
        return web.json_response({"status": False, "error": "Model not loaded"})

    app = web.Application()
    app.router.add_post("/lollms_generate", generate)
    async with TestServer(app) as server:
        with pytest.raises(RuntimeError, match="Model not loaded"):
            await lollms_model_if_cache(
                "test-model", "hello", base_url=str(server.make_url(""))
            )


async def test_plain_text_completion_is_returned_unchanged():
    async def generate(request):
        return web.Response(text="The answer is 42.")

    app = web.Application()
    app.router.add_post("/lollms_generate", generate)
    async with TestServer(app) as server:
        result = await lollms_model_if_cache(
            "test-model", "hello", base_url=str(server.make_url(""))
        )

    assert result == "The answer is 42."


async def test_json_looking_completion_without_status_false_passes_through():
    """Only the exact error envelope (``status`` is ``False``) is special-cased;
    a model completion that happens to look like other JSON is untouched."""

    async def generate(request):
        return web.Response(text='{"status": true, "note": "ok"}')

    app = web.Application()
    app.router.add_post("/lollms_generate", generate)
    async with TestServer(app) as server:
        result = await lollms_model_if_cache(
            "test-model", "hello", base_url=str(server.make_url(""))
        )

    assert result == '{"status": true, "note": "ok"}'
