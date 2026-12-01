"""Tests for the KG integrity repair command construction."""

import pytest

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("embedding_dim", "expected_embedding_dim"), [("", 1024), ("1536", 1536)]
)
async def test_cli_embedding_dim(monkeypatch, embedding_dim, expected_embedding_dim):
    import lightrag
    from lightrag.tools import kg_integrity_repair

    opened: dict[str, object] = {}

    class _FakeRAG:
        def __init__(self, **kwargs):
            opened.update(kwargs)

        async def initialize_storages(self):
            return None

        async def finalize_storages(self):
            return None

    async def _audit(_rag, *, apply):
        return object()

    monkeypatch.setenv("EMBEDDING_DIM", embedding_dim)
    monkeypatch.setattr(lightrag, "LightRAG", _FakeRAG)
    monkeypatch.setattr(kg_integrity_repair, "audit_kg_integrity", _audit)
    monkeypatch.setattr(kg_integrity_repair, "_print_report", lambda *_args: None)

    assert await kg_integrity_repair._async_main(apply=False, verbose=False) is True
    assert opened["embedding_func"].embedding_dim == expected_embedding_dim
