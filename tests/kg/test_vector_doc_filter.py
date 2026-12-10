"""BaseVectorStorage.query(doc_ids=...): the opt-in contract, and the backends
that do not opt in. The backends that filter are pinned next to their other
query tests (Faiss and Nano in test_file_backed_vector_space.py).

New because no test drove the contract, and there is no base.py test file. The
MongoDB and OpenSearch query tests (test_mongo_vector_query_*.py,
test_opensearch_vector_space.py) build a mocked client per backend; the
refusal must come before any client, so one bare-instance case per backend
covers both here."""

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
    with pytest.raises(QueryDocFilterError, match="Stub cannot filter"):
        BaseVectorStorage._doc_filter_ids(stub, ["doc-a"])


@pytest.mark.parametrize(
    "module, cls",
    [
        pytest.param("lightrag.kg.mongo_impl", "MongoVectorDBStorage", id="mongo"),
        pytest.param(
            "lightrag.kg.opensearch_impl", "OpenSearchVectorDBStorage", id="opensearch"
        ),
    ],
)
async def test_backends_without_a_filter_field_refuse_before_any_request(module, cls):
    # Built bare: the refusal must come before anything touches a client.
    storage_cls = getattr(pytest.importorskip(module), cls)
    storage = storage_cls.__new__(storage_cls)

    assert (
        storage.doc_filter_unavailable()
        == f"{cls} cannot filter a vector search by document"
    )
    with pytest.raises(QueryDocFilterError, match=f"{cls} cannot filter"):
        await storage.query("q", top_k=2, query_embedding=[1.0], doc_ids=["doc-a"])
