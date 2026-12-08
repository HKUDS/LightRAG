"""Regression test: the embeddings endpoint must retry the same transient
"could not parse JSON body" 400 that the completion path already retries
(``TransientBadRequestError``, added in test_openai_retry_transient.py).

``openai_embed`` shares the same ``AsyncOpenAI``/``AsyncAzureOpenAI`` client,
HTTP transport and request-body-parsing stage as ``openai_complete_if_cache``,
so the same in-transit body corruption that intermittently produces that 400
on chat completions can land on an embeddings call too -- most visibly during
large-batch document ingestion, which embeds every chunk. Before this fix,
``openai_embed`` had no ``BadRequestError`` handling at all: the bare error
propagated through its single ``try/finally`` and was never retried, failing
the whole batch on one transient hiccup.

Uses a real ``AsyncOpenAI`` client over ``httpx.MockTransport`` (not a hand
rolled fake) so the exception is the real SDK's own ``BadRequestError``,
exactly as ``test_openai_embedding_order.py`` already does for this module.
"""

import httpx
import pytest

from lightrag.llm.openai import TransientBadRequestError, openai_embed
from tests.llm.openai_impl.test_openai_retry_transient import _retry_exception_types


def _respond_400(message: str):
    def respond(request):
        return httpx.Response(
            400,
            json={"error": {"message": message, "type": "invalid_request_error"}},
        )

    return respond


@pytest.mark.offline
def test_embed_retries_transient_400():
    # openai_embed is wrapped into an EmbeddingFunc by
    # @wrap_embedding_func_with_attrs; the tenacity-decorated callable (and
    # its .retry) lives one layer down, on .func.
    assert TransientBadRequestError in _retry_exception_types(openai_embed.func)


@pytest.mark.offline
@pytest.mark.asyncio
async def test_transient_json_parse_400_is_wrapped():
    """A 'could not parse JSON body' 400 on the embeddings endpoint becomes
    the same retryable wrapper the completion path already raises."""
    transport = httpx.MockTransport(
        _respond_400("We could not parse the JSON body of your request.")
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        with pytest.raises(TransientBadRequestError):
            await openai_embed.func(
                ["hello"],
                api_key="test-key",
                base_url="https://example.invalid/v1",
                client_configs={"http_client": http_client},
            )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_genuine_400_fails_fast():
    """A non-parse 400 (e.g. an unsupported dimensions value) is not wrapped
    and propagates as the SDK's own BadRequestError."""
    from openai import BadRequestError

    transport = httpx.MockTransport(
        _respond_400("'dimensions' is not supported for this model.")
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        with pytest.raises(BadRequestError):
            await openai_embed.func(
                ["hello"],
                api_key="test-key",
                base_url="https://example.invalid/v1",
                client_configs={"http_client": http_client},
            )
