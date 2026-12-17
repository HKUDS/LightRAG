"""LLM_RPM / LLM_TPM / EMBEDDING_RPM / EMBEDDING_TPM / RERANK_RPM parsing."""

from __future__ import annotations

import sys

import pytest

from lightrag.api.config import parse_args

pytestmark = pytest.mark.offline

_ENV = {
    "LLM_RPM": "llm_rpm",
    "LLM_TPM": "llm_tpm",
    "EMBEDDING_RPM": "embedding_rpm",
    "EMBEDDING_TPM": "embedding_tpm",
    "RERANK_RPM": "rerank_rpm",
}


def test_rate_limits_are_read_and_zero_or_unset_means_no_limit(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    for key in _ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLM_RPM", "450")
    monkeypatch.setenv("LLM_TPM", "180000")
    monkeypatch.setenv("EMBEDDING_TPM", "0")

    args = parse_args()

    assert (args.llm_rpm, args.llm_tpm) == (450, 180000)
    assert args.embedding_tpm is None
    assert args.embedding_rpm is None
    assert args.rerank_rpm is None


@pytest.mark.parametrize("env_key", sorted(_ENV))
def test_negative_rate_limit_refuses_to_start(monkeypatch, env_key):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    monkeypatch.setenv(env_key, "-5")

    with pytest.raises(SystemExit, match=rf"^{env_key} must be a non-negative"):
        parse_args()
