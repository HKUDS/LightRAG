"""Deprecated ``LightRAG`` constructor parameters warn at the caller's line.

``embedding_cache_config`` has been a no-op since its similarity cache was
removed, so enabling it warns instead of silently saving nothing; any other
value, ``None`` included, still constructs without a warning.
"""

from __future__ import annotations

import warnings

import pytest

from lightrag import LightRAG
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag.utils import EmbeddingFunc, Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline


class _SimpleTokenizer(TokenizerInterface):
    def encode(self, content: str):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


async def _mock_llm(prompt, **kwargs):  # pragma: no cover - never called
    return "mock"


async def _mock_embed(texts):  # pragma: no cover - never called
    return [[0.0] * 8 for _ in texts]


@pytest.fixture(autouse=True)
def _shared_storage():
    initialize_share_data(workers=1)
    yield
    finalize_share_data()


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param(
            {"embedding_cache_config": {"enabled": True, "similarity_threshold": 0.9}},
            "embedding_cache_config",
            id="cache-enabled",
        ),
        pytest.param({}, None, id="default"),
        pytest.param({"embedding_cache_config": None}, None, id="cache-none"),
        pytest.param({"log_level": "DEBUG"}, "log_level", id="log-level"),
    ],
)
def test_deprecated_parameter_warnings(tmp_path, kwargs, expected):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LightRAG(
            working_dir=str(tmp_path),
            llm_model_func=_mock_llm,
            embedding_func=EmbeddingFunc(
                embedding_dim=8, max_token_size=4096, func=_mock_embed
            ),
            tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizer()),
            **kwargs,
        )
    deprecations = [
        (str(w.message), w.filename)
        for w in caught
        if any(
            name in str(w.message) for name in ("embedding_cache_config", "log_level")
        )
    ]
    if expected is None:
        assert deprecations == []
    else:
        # One warning, attributed to this file rather than the dataclass
        # __init__ (whose filename is "<string>").
        assert len(deprecations) == 1
        message, filename = deprecations[0]
        assert expected in message
        assert filename == __file__
