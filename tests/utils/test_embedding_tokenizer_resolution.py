import pytest
import tiktoken

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer

pytestmark = pytest.mark.offline

TEXT = "请在工单详情页右上角点击驳回，并填写处理原因。"


class CharacterCounter:
    def encode(self, text: str) -> list[int]:
        return [ord(char) for char in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


@pytest.mark.parametrize(
    "spec,model,use_injected,expected",
    [
        ("tiktoken:o200k_base", "text-embedding-3-large", True, "o200k_base"),
        ("tiktoken-model:gpt-4o-mini", "text-embedding-3-large", True, "o200k_base"),
        (None, "text-embedding-3-large", True, "cl100k_base"),
        (None, "encoder-with-no-tiktoken-mapping", True, "character"),
        (None, "encoder-with-no-tiktoken-mapping", False, "cl100k_base"),
    ],
    ids=["encoding-spec", "model-spec", "model-name", "injected-content", "fallback"],
)
def test_light_rag_resolves_the_document_budget_counter(
    tmp_path, spec, model, use_injected, expected
):
    injected = Tokenizer("character", CharacterCounter()) if use_injected else None
    rag = LightRAG(
        working_dir=str(tmp_path),
        llm_model_func=lambda: None,
        tokenizer=injected,
        embedding_func=EmbeddingFunc(
            embedding_dim=1,
            func=lambda: None,
            max_token_size=19,
            tokenizer=spec,
            model_name=model,
        ),
    )
    expected_count = (
        len(TEXT)
        if expected == "character"
        else len(tiktoken.get_encoding(expected).encode(TEXT))
    )
    assert (
        rag._build_global_config()["embedding_func"].count_tokens(TEXT)
        == expected_count
    )


def test_explicit_counter_without_limit_logs_warning(tmp_path, lightrag_caplog):
    LightRAG(
        working_dir=str(tmp_path),
        llm_model_func=lambda: None,
        tokenizer=Tokenizer("character", CharacterCounter()),
        embedding_func=EmbeddingFunc(
            embedding_dim=1, func=lambda: None, tokenizer="tiktoken:cl100k_base"
        ),
    )
    assert any(
        "without a positive max_token_size" in record.message
        for record in lightrag_caplog.records
    )
