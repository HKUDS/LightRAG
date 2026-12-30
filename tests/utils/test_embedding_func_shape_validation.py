"""EmbeddingFunc.__call__: result shape validation must identify WHICH shape
mismatch happened, not just that total elements did not add up.

Issue #2549: multimodal PDF ingestion crashed when an embedding provider
returned twice as many vectors as expected. A prior fix (rejected, see PR
#3537) tried to detect the 2x case from total element count and silently
slice the "extra" rows off. That is unsafe: a (N, 2D) result (wrong output
dimension) divides out to the same "actual vectors" number as a genuine
(2N, D) result (wrong vector count), so a total-element check reports the
wrong diagnosis for one of the two cases, and slicing rows off a (2N, D)
result has no general contract for which N of the 2N rows are the real ones.

The fix instead checks result.ndim / result.shape[0] / result.shape[1]
directly, so each shape mismatch is identified and rejected on its own
terms -- never reshaped, sliced, or silently accepted. The raised message
stays short; the likely cause and the fix go to logger.error next to it.

The one shape that is NOT a mismatch is the empty batch: zero inputs carry
no vectors and no dimension to check, so a provider that short-circuits with
``if not texts: return np.array([])`` keeps working.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from lightrag.utils import EmbeddingFunc

pytestmark = pytest.mark.offline


def _make(func, embedding_dim=4):
    return EmbeddingFunc(embedding_dim=embedding_dim, func=func)


@pytest.mark.parametrize(
    "args, kwargs, signature, expected_limit",
    [
        ((), {}, "regular", 64),
        ((32,), {}, "regular", 32),
        ((), {"max_token_size": 32}, "regular", 32),
        ((None,), {}, "regular", None),
        ((32,), {}, "positional-only", 32),
        ((), {}, "positional-only", None),
        ((), {}, "keyword-only", 64),
    ],
    ids=[
        "default",
        "positional",
        "keyword",
        "positional-none",
        "positional-only-explicit",
        "positional-only-default",
        "keyword-only-default",
    ],
)
@pytest.mark.asyncio
async def test_valid_call_forwards_token_limit_and_returns_result(
    args, kwargs, signature, expected_limit
):
    """An explicit limit, positional or keyword, reaches the binding once and
    unchanged; the wrapper's own limit fills in only when the call omits it
    and the binding takes it as a keyword."""
    seen = []

    async def embed(texts, max_token_size=None):
        seen.append(max_token_size)
        return np.zeros((len(texts), 4), dtype=np.float32)

    async def embed_positional_only(texts, max_token_size=None, /):
        return await embed(texts, max_token_size)

    async def embed_keyword_only(texts, *, max_token_size=None):
        return await embed(texts, max_token_size)

    bindings = {
        "regular": embed,
        "positional-only": embed_positional_only,
        "keyword-only": embed_keyword_only,
    }
    wrapper = EmbeddingFunc(
        embedding_dim=4, func=bindings[signature], max_token_size=64
    )
    result = await wrapper(["a", "b", "c"], *args, **kwargs)
    assert result.shape == (3, 4)
    assert seen == [expected_limit]


@pytest.mark.parametrize(
    "args, kwargs, signature, warnings",
    [
        ((), {}, "regular", 0),
        ((), {"embedding_dim": 8}, "regular", 1),
        ((8,), {}, "regular", 1),
        ((4,), {}, "regular", 0),
        ((8,), {}, "positional-only", 1),
        ((), {}, "keyword-only", 0),
    ],
    ids=[
        "omitted",
        "keyword-override",
        "positional-override",
        "positional-same",
        "positional-only-override",
        "keyword-only-omitted",
    ],
)
@pytest.mark.asyncio
async def test_send_dimensions_forwards_declared_dimension(
    args, kwargs, signature, warnings, lightrag_log_records
):
    """With ``send_dimensions`` the declared dimension reaches the binding
    whatever the caller passed, and a differing caller value is reported --
    also when it was passed positionally, where adding the keyword next to
    it would bind the parameter twice."""
    seen = []

    async def embed(texts, embedding_dim=None):
        seen.append(embedding_dim)
        return np.zeros((len(texts), 4), dtype=np.float32)

    async def embed_positional_only(texts, embedding_dim=None, /):
        return await embed(texts, embedding_dim)

    async def embed_keyword_only(texts, *, embedding_dim=None):
        return await embed(texts, embedding_dim)

    bindings = {
        "regular": embed,
        "positional-only": embed_positional_only,
        "keyword-only": embed_keyword_only,
    }
    wrapper = EmbeddingFunc(
        embedding_dim=4, func=bindings[signature], send_dimensions=True
    )
    result = await wrapper(["a", "b", "c"], *args, **kwargs)
    assert result.shape == (3, 4)
    assert seen == [4]
    ignored = [
        record
        for record in lightrag_log_records
        if "Ignoring user-provided embedding_dim=8" in record.getMessage()
    ]
    assert len(ignored) == warnings


@pytest.mark.asyncio
async def test_doubled_vector_count_is_rejected_not_sliced():
    """(2N, D): a genuine vector-count doubling. Must raise -- never
    silently truncated to the first N rows, since there is no contract
    that the first N rows are the real ones."""

    async def embed(texts):
        return np.zeros((len(texts) * 2, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Vector count mismatch"):
        await _make(embed)(["a", "b", "c"])


@pytest.mark.asyncio
async def test_too_few_vectors_is_rejected():
    """(N//2, D): underflow is as fatal as overflow. Backends index the
    result positionally, so a short result would silently pair vectors with
    the wrong texts (or IndexError) rather than fail here."""

    async def embed(texts):
        return np.zeros((len(texts) // 2, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Vector count mismatch"):
        await _make(embed)(["a", "b", "c", "d"])


@pytest.mark.asyncio
async def test_doubled_dimension_is_rejected_as_dimension_not_count():
    """(N, 2D): a genuine dimension mismatch. Must be reported as a
    dimension mismatch, not misdiagnosed as a doubled vector count -- a
    total-element-count check cannot tell these two cases apart since both
    divide out to the same "actual vectors" total."""

    async def embed(texts):
        return np.zeros((len(texts), 8), dtype=np.float32)

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        await _make(embed)(["a", "b", "c"])


@pytest.mark.asyncio
async def test_dimension_is_checked_when_texts_are_not_passed_positionally():
    """The vector count check needs the input list to compare against, so it
    is skipped when the texts arrive by keyword. The dimension check does not
    depend on the input count and must still run -- under the old
    total-element logic this path accepted (N, 2D) outright."""

    async def embed(texts=None):
        return np.zeros((len(texts), 8), dtype=np.float32)

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        await _make(embed)(texts=["a", "b", "c"])


@pytest.mark.asyncio
async def test_count_is_checked_when_texts_arrive_by_keyword():
    """The input batch is resolved from the wrapped function's first
    parameter name when the caller does not pass it positionally, so the
    vector count is verifiable on that path too. Before this, a keyword call
    skipped the count check entirely."""

    async def embed(texts):
        return np.zeros((len(texts) * 2, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Vector count mismatch"):
        await _make(embed)(texts=["a", "b", "c"])


@pytest.mark.asyncio
async def test_keyword_batch_resolution_is_not_hardcoded_to_texts():
    """Resolution reads the wrapped function's actual first parameter, so a
    custom embedding function is free to name it something else."""

    async def embed(sentences):
        return np.zeros((len(sentences) * 2, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Vector count mismatch"):
        await _make(embed)(sentences=["a", "b", "c"])


@pytest.mark.asyncio
async def test_unresolvable_keyword_batch_skips_the_count_check():
    """A *args-only signature cannot map a keyword to the batch. That makes
    the count unverifiable, which must degrade to skipping that one check --
    not to an error and not to a guess. The dimension check still runs."""

    async def embed(**kwargs):
        return np.zeros((5, 4), dtype=np.float32)

    result = await _make(embed)(texts=["a", "b", "c"])
    assert result.shape == (5, 4)


@pytest.mark.parametrize(
    "dtype, value, rejected",
    [
        (np.float32, np.nan, True),
        (np.float32, np.inf, True),
        (object, None, True),
        (object, 0.25, False),
    ],
    ids=["nan", "inf", "object-none", "object-finite"],
)
@pytest.mark.asyncio
async def test_non_finite_component_is_rejected(
    dtype, value, rejected, lightrag_log_records
):
    """One NaN or infinite component anywhere in the batch fails the call.
    NanoVectorDBStorage would otherwise store the row and return it first
    for every query, since a NaN score sorts to the top and no cosine
    threshold filters it out. An object array is checked through the backends'
    float conversion, which turns None into NaN; a finite one is returned
    as is, although ``np.isfinite`` cannot take it directly.

    One bad row carries two bad components, so the message counts vectors,
    not components. A storage embeds several documents' texts in one batch,
    so the log names every bad position but quotes only the start of the
    first bad input, to keep document text out of the log."""
    returned = np.ones((4, 4), dtype=dtype)
    returned[1, 0] = returned[1, 2] = returned[3, 1] = value

    async def embed(texts):
        return returned

    if rejected:
        with pytest.raises(ValueError, match="non-finite values in 2 of 4"):
            await _make(embed)(["first", "x" * 41 + "tail", "third", "fourth"])
        (record,) = lightrag_log_records
        message = record.getMessage()
        assert "position(s) [1, 3]. Input text at position 1 starts with " in message
        assert f"'{'x' * 40}'" in message
        assert not any(t in message for t in ("first", "third", "fourth"))
    else:
        assert await _make(embed)(["a", "b", "c", "d"]) is returned
        assert lightrag_log_records == []


@pytest.mark.asyncio
async def test_1d_result_is_rejected():
    async def embed(texts):
        return np.zeros(4, dtype=np.float32)

    with pytest.raises(ValueError, match="unexpected shape"):
        await _make(embed)(["only one"])


@pytest.mark.parametrize(
    "result, texts, type_name",
    [
        ([[0.1, 0.2, 0.3, 0.4]], ["only one"], "list"),
        (None, ["only one"], "NoneType"),
        # The empty-batch path reads .size before the ndim check, so an
        # empty list crashed there instead; it is rejected by type too,
        # unlike the empty ndarray the next tests accept.
        ([], [], "list"),
    ],
    ids=["list-of-lists", "none", "empty-list"],
)
@pytest.mark.asyncio
async def test_non_ndarray_result_is_rejected_with_value_error(
    result, texts, type_name
):
    """A custom embedding function returning a plain list of lists (the
    common provider shape) used to crash the shape validation itself with
    ``AttributeError: 'list' object has no attribute 'ndim'``, because the
    checks read numpy-only attributes on the raw result. The documented
    contract rejects any non-ndarray result with a ValueError naming the
    received type; the wrapper does not coerce array-likes. Sibling of
    ``test_1d_result_is_rejected``, which pins the ndim rejection for an
    ndarray and cannot express the type rejection that precedes it."""

    async def embed(texts):
        return result

    with pytest.raises(
        ValueError, match=f"must be a 2D numpy array.*but got {type_name}"
    ):
        await _make(embed)(texts)


@pytest.mark.asyncio
async def test_empty_batch_with_bare_empty_array_is_accepted():
    """Zero inputs means zero vectors and no dimension to validate. A
    provider short-circuiting with ``np.array([])`` returns a 1D (0,) array;
    rejecting it on ndim would break a common custom-embedding idiom for a
    request that asked for nothing."""

    async def embed(texts):
        if not texts:
            return np.array([])
        return np.zeros((len(texts), 4), dtype=np.float32)

    result = await _make(embed)([])
    assert result.size == 0


@pytest.mark.asyncio
async def test_empty_batch_by_keyword_is_accepted():
    """Same allowance on the keyword path. Keying the empty-batch exemption
    to positional arguments only would reject `np.array([])` here while
    accepting it two lines above -- and the element-count check this PR
    replaces accepted both."""

    async def embed(texts):
        if not texts:
            return np.array([])
        return np.zeros((len(texts), 4), dtype=np.float32)

    result = await _make(embed)(texts=[])
    assert result.size == 0


@pytest.mark.asyncio
async def test_empty_batch_with_empty_2d_array_is_accepted():
    async def embed(texts):
        return np.zeros((0, 4), dtype=np.float32)

    result = await _make(embed)([])
    assert result.shape == (0, 4)


@pytest.mark.asyncio
async def test_empty_input_with_non_empty_result_is_rejected():
    """The empty-batch allowance is keyed on an empty result too: vectors
    returned for zero inputs are a real mismatch, not a no-op."""

    async def embed(texts):
        return np.zeros((1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Vector count mismatch"):
        await _make(embed)([])


@pytest.mark.asyncio
async def test_unexpected_ndim_logs_the_required_shape(caplog, lightrag_caplog):
    """The ndim rejection is the one an author of a custom embedding function
    hits first, so the log has to state the shape actually required rather
    than only the one that arrived."""

    async def embed(texts):
        return np.zeros(4, dtype=np.float32)

    with caplog.at_level(logging.ERROR, logger="lightrag"):
        with pytest.raises(ValueError):
            await _make(embed)(["only one"])

    assert "(len(texts), 4)" in caplog.text
    assert "(1, 4)" in caplog.text


@pytest.mark.asyncio
async def test_count_mismatch_logs_token_limit_remedy(caplog, lightrag_caplog):
    """A provider splitting an over-long input internally is the documented
    primary cause of this mismatch (issue #2549), and declaring the model's
    token limit is the fix. Keep that remedy in the operator-facing log --
    the short exception message alone does not point anywhere."""

    async def embed(texts):
        return np.zeros((len(texts) * 2, 4), dtype=np.float32)

    with caplog.at_level(logging.ERROR, logger="lightrag"):
        with pytest.raises(ValueError):
            await _make(embed)(["a", "b"])

    assert "EMBEDDING_TOKEN_LIMIT" in caplog.text
    assert "max_token_size" in caplog.text


@pytest.mark.asyncio
async def test_dimension_mismatch_logs_declared_dimension_remedy(
    caplog, lightrag_caplog
):
    """The actionable fix for (N, 2D) is reconciling the declared dimension
    with the model actually being called -- and then rebuilding the vectors,
    since the ones already stored live in the old space.

    The remedy is pinned, not just the diagnosis: this message used to tell
    operators to clear the data directory, which destroys the knowledge graph
    and text chunks `lightrag-rebuild-vdb` rebuilds the vectors FROM. Following
    it turned a re-embedding job into a full re-ingestion of every document.
    """

    async def embed(texts):
        return np.zeros((len(texts), 8), dtype=np.float32)

    with caplog.at_level(logging.ERROR, logger="lightrag"):
        with pytest.raises(ValueError):
            await _make(embed)(["a", "b"])

    assert "EMBEDDING_DIM" in caplog.text
    assert "returned 8-dimensional" in caplog.text
    assert "declares 4" in caplog.text
    assert "lightrag-rebuild-vdb" in caplog.text
    assert "Do NOT clear the working directory" in caplog.text
