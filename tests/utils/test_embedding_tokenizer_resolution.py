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
    "spec,model,use_injected,expected,source",
    [
        (
            "tiktoken:o200k_base",
            "text-embedding-3-large",
            True,
            "o200k_base",
            "explicit spec",
        ),
        (
            "tiktoken-model:gpt-4o-mini",
            "text-embedding-3-large",
            True,
            "o200k_base",
            "explicit spec",
        ),
        (None, "text-embedding-3-large", True, "cl100k_base", "embedding model name"),
        (
            None,
            "encoder-with-no-tiktoken-mapping",
            True,
            "character",
            "injected content tokenizer",
        ),
        (None, "encoder-with-no-tiktoken-mapping", False, "cl100k_base", "fallback"),
    ],
    ids=["encoding-spec", "model-spec", "model-name", "injected-content", "fallback"],
)
def test_light_rag_resolves_the_document_budget_counter(
    tmp_path, lightrag_log_records, spec, model, use_injected, expected, source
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
    # The startup line names both tokenizers and the step that selected the
    # embedding counter.
    content = "Tokenizer(character)" if use_injected else "tiktoken:o200k_base"
    counter = (
        "Tokenizer(character)" if expected == "character" else f"tiktoken:{expected}"
    )
    assert [
        record.getMessage()
        for record in lightrag_log_records
        if record.getMessage().startswith("Tokenizers:")
    ] == [
        f"Tokenizers: content={content}; embedding limit counter={counter} "
        f"(selected by: {source}), limit=19"
    ]


@pytest.mark.parametrize(
    "spec_target", ["file", "directory", "relative-name", "home-relative-root"]
)
def test_hf_counter_measures_uncapped_model_inputs(tmp_path, monkeypatch, spec_target):
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing

    model = HFTokenizer(
        WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, unk_token="[UNK]")
    )
    model.pre_tokenizer = WhitespaceSplit()
    model.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    model.enable_truncation(max_length=4)
    model.enable_padding(length=12)
    path = tmp_path / "hf" / "org" / "model" / "tokenizer.json"
    path.parent.mkdir(parents=True)
    model.save(str(path))
    # A relative name resolves under $TOKENIZER_DIR/hf; an absolute path
    # ignores TOKENIZER_DIR, so it points nowhere for those cases.
    # A "~" root expands like the downloader's, never under the cwd.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    root = {"relative-name": str(tmp_path), "home-relative-root": "~"}.get(
        spec_target, str(tmp_path / "elsewhere")
    )
    monkeypatch.setenv("TOKENIZER_DIR", root)
    spec = {
        "file": str(path),
        "directory": str(path.parent),
        "relative-name": "org/model",
        "home-relative-root": "org/model",
    }[spec_target]

    embedding = EmbeddingFunc(
        embedding_dim=1,
        func=lambda: None,
        tokenizer=f"hf:{spec}",
        document_prefix="passage ",
        query_prefix="search for ",
    )
    text = "One  TWO\nthree FOUR five"
    assert embedding.count_tokens("One") == 4
    assert embedding.count_tokens(text, "query") == 9

    spans = embedding.split_by_token_limit(text, 5)
    pieces = [text[span.start : span.end] for span in spans]
    assert "".join(pieces) == text
    assert [span.token_count for span in spans] == [
        3 + len(piece.split()) for piece in pieces
    ]
    assert max(span.token_count for span in spans) <= 5


@pytest.mark.parametrize(
    ("relative", "contents"),
    [(False, None), (False, "invalid JSON"), (True, None)],
    ids=["missing", "malformed", "relative-name-under-default-root"],
)
def test_hf_counter_rejects_unreadable_tokenizer_files(
    tmp_path, monkeypatch, relative, contents
):
    path = tmp_path / "tokenizer.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    spec = str(path)
    if relative:
        # Unset TOKENIZER_DIR falls back to ./tokenizers, never the cwd itself.
        monkeypatch.delenv("TOKENIZER_DIR", raising=False)
        monkeypatch.chdir(tmp_path)
        spec = "tokenizer.json"
        path = tmp_path / "tokenizers" / "hf" / "tokenizer.json"
    embedding = EmbeddingFunc(
        embedding_dim=1, func=lambda: None, tokenizer=f"hf:{spec}"
    )
    with pytest.raises(ValueError, match="Cannot load embedding tokenizer") as error:
        embedding.resolve_tokenizer()
    assert f"hf:{spec} at {path}:" in str(error.value)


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
