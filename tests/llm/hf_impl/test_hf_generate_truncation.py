"""hf_model_if_cache() must not silently truncate an oversized chat prompt.

Same resolution mechanism as issue #2396 (tests/llm/hf_impl/test_hf_embed_truncation.py),
which fixed tokenizer.model_max_length's unreliable "unset" sentinel for
hf_embed()'s forward pass: transformers falls back to a huge sentinel value
like int(1e30) rather than a real limit, so naive truncation=True is a no-op.
hf_model_if_cache()'s generation path shares that same resolution helper
(_resolve_tokenizer_max_length) but must not use it to truncate -- silently
dropping part of a chat prompt changes what the model is actually being
asked, unlike clipping a single vectorized embedding passage. Instead it
must raise a clear error before generate()'s forward pass would otherwise
crash on the overflow, while leaving an in-budget prompt untouched.

lightrag/llm/hf.py imports transformers and torch at module level; neither
is installed in the offline test job, so both are stubbed here following
the same pattern as test_hf_model_if_cache_device_placement.py.
"""

from __future__ import annotations

import sys
import types
import importlib

import pytest

pytestmark = pytest.mark.offline

# transformers' own sentinel for "no max length configured" (int(1e30)).
UNSET_SENTINEL = int(1e30)


class FakeDevice:
    def __init__(self, name):
        self.type = name.type if isinstance(name, FakeDevice) else name.split(":")[0]

    def __eq__(self, other):
        return isinstance(other, FakeDevice) and other.type == self.type

    def __hash__(self):
        return hash(self.type)


class FakeTensor:
    """Minimal stand-in for the subset of torch.Tensor that
    hf_model_if_cache()'s generation path touches."""

    def __init__(self, data, device="cpu"):
        self.data = data
        self.device = FakeDevice(device)

    def to(self, device):
        return FakeTensor(self.data, device)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return FakeTensor(self.data[idx], self.device)

    def item(self):
        return self.data


class PositionLimitedModel:
    """Stands in for a real causal LM: generate() raises the same
    position-embedding overflow a real model raises when fed a prompt
    longer than max_position_embeddings, instead of silently coping with
    it -- mirroring the forward-pass crash from issue #2396, one call
    deeper (inside generate() rather than a bare forward pass). The fix
    must never let the oversized case reach this call at all."""

    def __init__(self, max_position_embeddings):
        self.device = FakeDevice("cpu")
        self.generation_config = types.SimpleNamespace(eos_token_id=0)
        self.config = types.SimpleNamespace(
            max_position_embeddings=max_position_embeddings
        )

    def generate(self, **kwargs):
        input_ids = kwargs["input_ids"]
        seq_len = len(input_ids.data[0])
        if seq_len > self.config.max_position_embeddings:
            raise RuntimeError(
                f"The expanded size of the tensor ({seq_len}) must match "
                f"the existing size ({self.config.max_position_embeddings}) "
                "at non-singleton dimension 1."
            )
        generated = input_ids.data[0] + [901, 902]
        return FakeTensor([generated], "cpu")


class UnsetLimitTokenizer:
    """A tokenizer whose rendered prompt tokenizes to a fixed token count
    and whose model_max_length was never configured (the huge unset
    sentinel), so the model's own config.max_position_embeddings is the
    only real limit available. Records the kwargs it was called with so
    the test can see that truncation is never requested."""

    def __init__(self, raw_token_count):
        self.model_max_length = UNSET_SENTINEL
        self.raw_token_count = raw_token_count
        self.eos_token_id = 0
        self.last_kwargs = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<rendered-prompt>"

    def __call__(
        self,
        text,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
    ):
        self.last_kwargs = {"padding": padding}
        return {
            "input_ids": FakeTensor([list(range(self.raw_token_count))]),
            "attention_mask": FakeTensor([[1] * self.raw_token_count]),
        }

    def decode(self, tensor, skip_special_tokens=True):
        return f"decoded:{tensor.data}"


def install_fake_transformers_and_torch(monkeypatch):
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = object
    fake_transformers.AutoModelForCausalLM = object
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    import pipmaster as pm

    monkeypatch.setattr(pm, "is_installed", lambda name: True)


@pytest.fixture
def hf_module(monkeypatch):
    install_fake_transformers_and_torch(monkeypatch)
    sys.modules.pop("lightrag.llm.hf", None)
    return importlib.import_module("lightrag.llm.hf")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_token_count, max_new_tokens, should_raise",
    [
        # 40 prompt tokens + 20 max_new_tokens = 60 > the model's limit of
        # 50: must raise before generate() ever sees it, never truncate.
        (40, 20, True),
        # 30 prompt tokens + 20 max_new_tokens = 50 == the model's limit:
        # exactly in budget, must succeed untouched.
        (30, 20, False),
    ],
)
async def test_oversized_prompt_plus_tokens_raises_instead_of_truncating(
    hf_module, monkeypatch, raw_token_count, max_new_tokens, should_raise
):
    tokenizer = UnsetLimitTokenizer(raw_token_count=raw_token_count)
    model = PositionLimitedModel(max_position_embeddings=50)
    monkeypatch.setattr(
        hf_module, "initialize_hf_model", lambda model_name: (model, tokenizer)
    )

    if should_raise:
        with pytest.raises(ValueError, match="context limit"):
            await hf_module.hf_model_if_cache(
                "fake-model", "hello world", max_new_tokens=max_new_tokens
            )
    else:
        result = await hf_module.hf_model_if_cache(
            "fake-model", "hello world", max_new_tokens=max_new_tokens
        )
        assert result.startswith("decoded:")
        # The fake's __call__ accepts no truncation/max_length kwarg at
        # all -- a regression that reintroduced either would TypeError
        # here before this assertion ever ran.
        assert tokenizer.last_kwargs == {"padding": True}
