"""BaseVectorStorage.query(doc_ids=...): the opt-in contract, and a backend
that cannot filter. The backends that filter are pinned next to their other
query tests (Faiss and Nano in test_file_backed_vector_space.py, MongoDB and
OpenSearch in their own directories).

New because no test drove the contract, and there is no base.py test file.
The refusal must come before any client, so a bare instance covers it: a Faiss
whose faiss-cpu lacks the filtered search."""

from types import SimpleNamespace

import pytest

from lightrag.base import BaseVectorStorage
from lightrag.exceptions import QueryDocFilterError

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def test_a_storage_that_does_not_opt_in_refuses_the_filter():
    # The default every third-party storage inherits.
    stub = SimpleNamespace(doc_filter_unavailable=lambda: "Stub cannot filter")

    assert BaseVectorStorage.doc_filter_unavailable(stub) == (
        "SimpleNamespace cannot filter a vector search by document"
    )
    assert BaseVectorStorage._doc_filter_ids(stub, None) is None
    # A bare string is not taken as a collection of one-character ids.
    with pytest.raises(TypeError, match="collection of document ids"):
        BaseVectorStorage._doc_filter_ids(stub, "doc-a")
    with pytest.raises(QueryDocFilterError, match="Stub cannot filter"):
        BaseVectorStorage._doc_filter_ids(stub, ["doc-a"])


async def test_an_old_faiss_refuses_before_any_request(monkeypatch):
    # A faiss-cpu without SearchParameters, which the declared floor admits.
    # Built bare: the refusal must come before anything touches a client.
    impl = pytest.importorskip("lightrag.kg.faiss_impl")
    monkeypatch.setattr(impl, "faiss", SimpleNamespace(__version__="1.7.2"))
    storage = impl.FaissVectorDBStorage.__new__(impl.FaissVectorDBStorage)

    assert storage.doc_filter_unavailable().startswith(
        "FaissVectorDBStorage cannot filter a vector search by document"
    )
    with pytest.raises(QueryDocFilterError, match="FaissVectorDBStorage cannot filter"):
        await storage.query("q", top_k=2, query_embedding=[1.0], doc_ids=["doc-a"])
