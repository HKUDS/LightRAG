"""Regression test: generic_rerank_api must reject a negative top_n.

top_n has no sensible negative value: it is a document count. Before this
fix, generic_rerank_api forwarded it unchecked to the post-aggregation
``standardized_results[:original_top_n]`` slice (used whenever
``enable_chunking`` is True). Python's slicing semantics treat a negative
stop index as "all but the last |top_n| items", so a caller request like
top_n=-1 silently returned almost every document instead of raising or
returning nothing -- the opposite of what "negative count" should mean, and
with no error to signal the misuse.

Only the chunking + aggregation path (cohere_rerank's enable_chunking=True)
exercises the slice today; without chunking, top_n is forwarded verbatim to
the provider's own payload and is that provider's concern. Validating it in
generic_rerank_api up front, before any HTTP call, catches the misuse for
every caller regardless of which path they take.
"""

from unittest.mock import patch

import pytest

from lightrag.rerank import (
    ali_rerank,
    cohere_rerank,
    generic_rerank_api,
    jina_rerank,
)
from tests._rerank_session import mock_rerank_session

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"top_n": -1}, "top_n", id="negative-top-n"),
        pytest.param(
            {"top_n": 2, "enable_chunking": True, "extra_body": {"top_n": -1}},
            r"extra_body\['top_n'\]",
            id="negative-extra-top-n-with-chunking",
        ),
        pytest.param(
            {"response_format": "bogus"},
            "Unsupported response format",
            id="unsupported-response-format",
        ),
    ],
)
@pytest.mark.asyncio
async def test_invalid_argument_raises_before_any_request(kwargs, message):
    """An invalid argument must fail fast, not reach the provider at all."""
    session, _captured = mock_rerank_session({"results": []})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        with pytest.raises(ValueError, match=message):
            await generic_rerank_api(
                query="q",
                documents=["a", "b"],
                model="m",
                base_url="http://test.com/rerank",
                api_key="k",
                **kwargs,
            )

    session.post.assert_not_called()


@pytest.mark.asyncio
async def test_negative_top_n_via_cohere_rerank_with_chunking_raises():
    """Before the fix, this used to silently drop the last-ranked document
    instead of raising: 3 documents aggregate to 3 scored results, and
    ``standardized_results[:-1]`` (Python's negative-slice semantics) kept
    the first 2 rather than signalling the invalid input or returning none."""
    session, _captured = mock_rerank_session(
        {
            "results": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": 0.7},
                {"index": 2, "relevance_score": 0.5},
            ]
        }
    )

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        with pytest.raises(ValueError, match="top_n"):
            await cohere_rerank(
                query="q",
                documents=["doc0", "doc1", "doc2"],
                api_key="k",
                base_url="http://test.com/rerank",
                enable_chunking=True,
                top_n=-1,
            )


@pytest.mark.asyncio
async def test_top_n_none_and_zero_are_unaffected():
    """The validation only rejects negative values; None (no limit) and 0
    (a degenerate but non-negative request) still reach the provider."""
    session, captured = mock_rerank_session({"results": []})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await generic_rerank_api(
            query="q",
            documents=["a"],
            model="m",
            base_url="http://test.com/rerank",
            api_key="k",
            top_n=None,
        )
    assert "top_n" not in captured["kwargs"]["json"]

    session, captured = mock_rerank_session({"results": []})
    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await generic_rerank_api(
            query="q",
            documents=["a"],
            model="m",
            base_url="http://test.com/rerank",
            api_key="k",
            top_n=0,
        )
    assert captured["kwargs"]["json"]["top_n"] == 0


# --- blank api_key handling (shared by generic_rerank_api and the wrappers) ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_key", "expected"),
    [
        ("abc", "Bearer abc"),
        (" abc", "Bearer  abc"),  # non-blank keys are sent verbatim, not stripped
        (None, None),
        ("", None),
        ("   ", None),
        ("\t\n ", None),  # any str.strip() whitespace counts as blank
    ],
)
async def test_generic_rerank_api_authorization_header(api_key, expected):
    session, captured = mock_rerank_session({"results": []})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await generic_rerank_api(
            query="q",
            documents=["a"],
            model="m",
            base_url="http://test.com/rerank",
            api_key=api_key,
        )

    headers = captured["kwargs"]["headers"]
    assert headers.get("Authorization") == expected
    assert ("Authorization" in headers) == (expected is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wrapper", "provider_env", "response"),
    [
        (cohere_rerank, "COHERE_API_KEY", {"results": []}),
        (jina_rerank, "JINA_API_KEY", {"results": []}),
        (ali_rerank, "DASHSCOPE_API_KEY", {"output": {"results": []}}),
    ],
    ids=["cohere", "jina", "ali"],
)
@pytest.mark.parametrize(
    ("api_key", "provider_value", "binding_value", "expected"),
    [
        ("", "provider-key", "binding-key", "Bearer provider-key"),
        ("   ", "provider-key", "binding-key", "Bearer provider-key"),
        ("", "", "binding-key", "Bearer binding-key"),
        ("   ", "   ", "binding-key", "Bearer binding-key"),
        ("\t", "\n", "binding-key", "Bearer binding-key"),
        (None, "provider-key", "binding-key", "Bearer provider-key"),
        (None, "   ", "binding-key", "Bearer binding-key"),
        ("", "", "", None),
        ("   ", "   ", "   ", None),
        ("explicit-key", "provider-key", "binding-key", "Bearer explicit-key"),
    ],
    ids=[
        "empty-key->provider",
        "blank-key->provider",
        "empty-provider->binding",
        "blank-provider->binding",
        "tab-key+newline-provider->binding",
        "none-key->provider",
        "none-key+blank-provider->binding",
        "all-empty->omit",
        "all-blank->omit",
        "explicit-wins",
    ],
)
async def test_wrapper_blank_api_key_falls_back_to_env(
    monkeypatch,
    wrapper,
    provider_env,
    response,
    api_key,
    provider_value,
    binding_value,
    expected,
):
    """A blank explicit key, then a blank provider env var, fall through to the
    next source; with every source blank no Authorization header is sent."""
    monkeypatch.setenv(provider_env, provider_value)
    monkeypatch.setenv("RERANK_BINDING_API_KEY", binding_value)
    session, captured = mock_rerank_session(response)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await wrapper(query="q", documents=["a"], api_key=api_key)

    headers = captured["kwargs"]["headers"]
    assert headers.get("Authorization") == expected
    assert ("Authorization" in headers) == (expected is not None)
