"""``embedding_cache_config`` is declared and documented as a working
semantic/question-answer cache (enable it, set a similarity threshold, get
fewer LLM calls), but the embedding-similarity lookup it once drove
(``get_best_cached_response`` / ``quantize_embedding`` in a now-removed
``handle_cache()`` code path) was deleted from the codebase in April 2025
(commits ``e7063b5f1``, ``2d59ac1ec``) while the config field itself, its
docstring and the public docs table row were left behind.

A caller who follows the documented API exactly --
``LightRAG(..., embedding_cache_config={"enabled": True, ...})`` -- gets no
error, no warning, and no behavioral change: no semantic cache lookup ever
runs, and no LLM call is ever saved by this setting. This pins the fix:
``enabled: True`` must raise a loud ``UserWarning`` at construction, the same
pattern this module already uses for the ``log_level`` / ``log_file_path``
deprecated parameters.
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


def _make_rag(tmp_path, **kwargs):
    return LightRAG(
        working_dir=str(tmp_path),
        llm_model_func=_mock_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=4096, func=_mock_embed
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizer()),
        **kwargs,
    )


def test_enabling_embedding_cache_config_warns_it_is_a_no_op(tmp_path):
    """The documented way to turn this feature on must not fail silently."""
    with pytest.warns(UserWarning, match="embedding_cache_config"):
        _make_rag(
            tmp_path,
            embedding_cache_config={
                "enabled": True,
                "similarity_threshold": 0.9,
                "use_llm_check": False,
            },
        )


def test_default_embedding_cache_config_warns_nothing(tmp_path):
    """Leaving the (disabled-by-default) field untouched stays silent."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _make_rag(tmp_path)
    assert not any("embedding_cache_config" in str(w.message) for w in caught)
