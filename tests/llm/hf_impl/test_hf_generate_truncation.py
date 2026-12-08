"""hf_model_if_cache() must pass an explicit, correctly-resolved max_length
to the tokenizer so truncation=True actually truncates an oversized prompt
before it reaches model.generate().

Same mechanism as issue #2396 (tests/llm/hf_impl/test_hf_embed_truncation.py),
which fixed this for hf_embed()'s forward pass: truncation=True alone is a
no-op when the tokenizer's own model_max_length is unset -- transformers
then falls back to a sentinel value like int(1e30) rather than a real limit,
so nothing gets truncated. hf_model_if_cache()'s generation path tokenizes
the rendered chat prompt the same way (truncation=True, no max_length) and
was never covered by that fix, so a prompt that renders longer than the
model's real position-embedding limit reaches generate() untruncated and
crashes inside the model's forward pass instead of being clipped.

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
    deeper (inside generate() rather than a bare forward pass)."""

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


class OversizedTokenizer:
    """A tokenizer whose rendered prompt tokenizes to more tokens (300)
    than the model's real position-embedding limit (50), and whose
    model_max_length was never configured (the huge unset sentinel).
    Records the kwargs it was called with so the test can see whether a
    max_length was actually passed through."""

    def __init__(self, raw_token_count=300, model_max_length=UNSET_SENTINEL):
        self.model_max_length = model_max_length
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
        truncation=True,
        add_special_tokens=True,
        max_length=None,
    ):
        self.last_kwargs = {"truncation": truncation, "max_length": max_length}
        seq_len = self.raw_token_count
        if truncation and max_length is not None:
            seq_len = min(seq_len, max_length)
        return {
            "input_ids": FakeTensor([list(range(seq_len))]),
            "attention_mask": FakeTensor([[1] * seq_len]),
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
async def test_oversized_prompt_with_unset_tokenizer_limit_is_truncated(
    hf_module, monkeypatch
):
    """A 300-token rendered prompt against a model whose real limit is 50,
    and a tokenizer whose model_max_length was never configured (the huge
    unset sentinel). Before the fix this reaches generate() untruncated and
    crashes inside the model's forward pass; the fix must truncate to 50 so
    the call succeeds."""
    tokenizer = OversizedTokenizer(raw_token_count=300, model_max_length=UNSET_SENTINEL)
    model = PositionLimitedModel(max_position_embeddings=50)
    monkeypatch.setattr(
        hf_module, "initialize_hf_model", lambda model_name: (model, tokenizer)
    )

    result = await hf_module.hf_model_if_cache("fake-model", "hello world")

    assert tokenizer.last_kwargs["truncation"] is True
    assert tokenizer.last_kwargs["max_length"] == 50
    assert result.startswith("decoded:")


@pytest.mark.asyncio
async def test_prompt_within_limit_is_left_untruncated(hf_module, monkeypatch):
    """A normal, in-range prompt must not be clipped by the new max_length
    plumbing -- the resolved limit itself is the cap, not a smaller one."""
    tokenizer = OversizedTokenizer(raw_token_count=10, model_max_length=UNSET_SENTINEL)
    model = PositionLimitedModel(max_position_embeddings=50)
    monkeypatch.setattr(
        hf_module, "initialize_hf_model", lambda model_name: (model, tokenizer)
    )

    result = await hf_module.hf_model_if_cache("fake-model", "hello world")

    assert tokenizer.last_kwargs["max_length"] == 50
    assert result.startswith("decoded:")
