"""BaseVectorStorage.query(doc_ids=...): the opt-in contract, and the backends
that do not opt in. The backends that filter are pinned next to their other
query tests (Faiss and Nano in test_file_backed_vector_space.py).

New because no test drove the contract, and there is no base.py test file. The
MongoDB and OpenSearch query tests (test_mongo_vector_query_*.py,
test_opensearch_vector_space.py) build a mocked client per backend; the
refusal must come before any client, so one bare-instance case per backend
covers both here, plus a Faiss whose faiss-cpu lacks the filtered search."""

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


@pytest.mark.parametrize(
    "module, cls",
    [
        pytest.param("lightrag.kg.mongo_impl", "MongoVectorDBStorage", id="mongo"),
        pytest.param(
            "lightrag.kg.opensearch_impl", "OpenSearchVectorDBStorage", id="opensearch"
        ),
        # A faiss-cpu without SearchParameters, which the declared floor admits.
        pytest.param("lightrag.kg.faiss_impl", "FaissVectorDBStorage", id="old-faiss"),
    ],
)
async def test_backends_without_a_filter_field_refuse_before_any_request(
    module, cls, monkeypatch
):
    # Built bare: the refusal must come before anything touches a client.
    impl = pytest.importorskip(module)
    if cls == "FaissVectorDBStorage":
        monkeypatch.setattr(impl, "faiss", SimpleNamespace(__version__="1.7.2"))
    storage_cls = getattr(impl, cls)
    storage = storage_cls.__new__(storage_cls)

    assert storage.doc_filter_unavailable().startswith(
        f"{cls} cannot filter a vector search by document"
    )
    with pytest.raises(QueryDocFilterError, match=f"{cls} cannot filter"):
        await storage.query("q", top_k=2, query_embedding=[1.0], doc_ids=["doc-a"])
