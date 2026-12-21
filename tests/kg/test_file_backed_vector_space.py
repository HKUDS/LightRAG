"""Embedding-space provenance on the two file-backed vector stores.

FAISS and Nano share a shape no server-backed backend has: the refusal used to
come from the CONSTRUCTOR. FAISS loaded its index in ``__post_init__`` and Nano
built its ``NanoVectorDB`` there, and ``NanoVectorDB.__init__`` asserts on a
dimension mismatch. So ``lightrag-rebuild-vdb`` could not even *create* the
storage object, let alone call ``drop()`` on it, and the operator had to delete
the files by hand — the out-of-band step this work exists to remove.

Both now load in ``initialize()``, after the flag and the lock are in place, so
the object survives its own refusal and stays droppable.

Rules pinned here (see ``docs/design/VectorSpaceProvenance.md``):

- a store written by this backend records the model and dimension;
- attach refuses a foreign model or dimension, with a TYPED exception;
- absent evidence never refuses, and attach is not a backfill;
- a refused instance is constructible, droppable, and drop converges;
- a refusal names every file its own ``drop()`` destroys;
- the marker is never a row, so no query can return it.

These run against real files in a tmp directory rather than mocks: the whole
point is what survives on disk between one instance and the next.

The same harness also pins ``query(doc_ids=...)`` on both stores: an exact
search over the selected documents' rows, refused outside the chunk namespace.
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from unittest.mock import patch

import numpy as np
import pytest

from lightrag.exceptions import (
    CorruptStorageSnapshotError,
    QueryDocFilterError,
    VectorSpaceMismatchError,
)
from lightrag.kg.vector_space import VECTOR_SPACE_DIM_KEY, VECTOR_SPACE_MODEL_KEY

pytestmark = pytest.mark.offline


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Embed:
    max_token_size = 512

    def __init__(self, model_name="model-a", embedding_dim=8):
        self.model_name = model_name
        self.embedding_dim = embedding_dim

    async def __call__(self, texts, **kwargs):
        # Deterministic, distinct per text, unit-norm friendly.
        out = np.zeros((len(texts), self.embedding_dim), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i][hash(text) % self.embedding_dim] = 1.0
        return out


@asynccontextmanager
async def _null_lock():
    yield


@pytest.fixture(autouse=True)
def patch_shared_storage():
    """Run initialize() without the multiprocessing manager."""
    locks: dict[tuple, asyncio.Lock] = {}

    class _Flag:
        value = False

    async def get_update_flag(namespace, workspace=None):
        return _Flag()

    def namespace_lock(namespace, workspace=None, enable_logging=False):
        return locks.setdefault((namespace, workspace), asyncio.Lock())

    targets = ("lightrag.kg.faiss_impl", "lightrag.kg.nano_vector_db_impl")
    patches = []
    for module in targets:
        patches.append(patch(f"{module}.get_update_flag", side_effect=get_update_flag))
        patches.append(
            patch(f"{module}.get_namespace_lock", side_effect=namespace_lock)
        )
        patches.append(patch(f"{module}.set_all_update_flags"))
    for p in patches:
        p.start()
    try:
        yield
    finally:
        for p in patches:
            p.stop()


def _global_config(working_dir):
    return {
        "working_dir": str(working_dir),
        "embedding_batch_num": 10,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
    }


class _Backend:
    """What each backend needs so one set of tests can drive both."""

    def __init__(self, name):
        self.name = name

    def storage(
        self, working_dir, embed, namespace="entities", meta_fields=("content",)
    ):
        if self.name == "faiss":
            faiss_impl = pytest.importorskip("lightrag.kg.faiss_impl")
            cls = faiss_impl.FaissVectorDBStorage
        else:
            nano_impl = pytest.importorskip("lightrag.kg.nano_vector_db_impl")
            cls = nano_impl.NanoVectorDBStorage
        return cls(
            namespace=namespace,
            workspace="",
            global_config=_global_config(working_dir),
            embedding_func=embed,
            meta_fields=set(meta_fields),
        )

    def marker_path(self, working_dir):
        if self.name == "faiss":
            return os.path.join(working_dir, "faiss_index_entities.index.space.json")
        return os.path.join(working_dir, "vdb_entities.json")

    def data_path(self, working_dir):
        """The file holding the rows, which is not always the marker file."""
        if self.name == "faiss":
            return os.path.join(working_dir, "faiss_index_entities.index")
        return self.marker_path(working_dir)

    def corrupt(self, working_dir):
        """Leave the store unreadable the way a killed writer does."""
        path = self.data_path(working_dir)
        payload = open(path, "rb").read()
        with open(path, "wb") as f:
            f.write(payload[: len(payload) // 2])

    def read_marker(self, working_dir):
        """``(model, dim)`` as recorded on disk, or ``(None, None)``."""
        path = self.marker_path(working_dir)
        if not os.path.exists(path):
            return None, None
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if self.name == "nano":
            payload = payload.get("additional_data") or {}
        return payload.get(VECTOR_SPACE_MODEL_KEY), payload.get(VECTOR_SPACE_DIM_KEY)


BACKENDS = [
    pytest.param(_Backend("faiss"), id="faiss"),
    pytest.param(_Backend("nano"), id="nano"),
]


async def _seed(backend, working_dir, embed):
    """Write a real store with ``embed``'s embedding space and one row."""
    storage = backend.storage(working_dir, embed)
    await storage.initialize()
    await storage.upsert({"v1": {"content": "hello"}})
    await storage.index_done_callback()
    return storage


# ---------------------------------------------------------------------------
# The marker is recorded, and is not a row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_saved_store_records_its_embedding_space(backend, tmp_path):
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    assert backend.read_marker(tmp_path) == ("bge-m3", 8)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_an_unknown_model_records_no_model(backend, tmp_path):
    # A recorded None would be indistinguishable from "written before the
    # marker existed", making the never-refuse rule permanent for this store.
    await _seed(backend, tmp_path, _Embed(None, 8))
    assert backend.read_marker(tmp_path) == (None, 8)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_the_marker_is_not_a_queryable_row(backend, tmp_path):
    """It must never become a vector: a vector in the index can be recalled."""
    storage = await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    hits = await storage.query("hello", top_k=10)
    assert [hit["id"] for hit in hits] == ["v1"]


# ---------------------------------------------------------------------------
# Attach
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_attaching_refuses_a_store_built_by_another_model(backend, tmp_path):
    """The defect: same dimension, different model, same files."""
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError) as excinfo:
        await storage.initialize()

    message = str(excinfo.value)
    assert "'bge-m3' -> 'e5-large'" in message
    assert "lightrag-rebuild-vdb" in message


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_attaching_refuses_a_foreign_dimension(backend, tmp_path):
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 16))
    with pytest.raises(VectorSpaceMismatchError):
        await storage.initialize()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_attaching_accepts_the_same_space(backend, tmp_path):
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()
    assert await storage.get_by_id("v1") is not None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_store_predating_the_marker_is_still_servable(backend, tmp_path):
    """Absent evidence never refuses, or every pre-upgrade store is refused."""
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    _strip_marker(backend, tmp_path)

    storage = backend.storage(tmp_path, _Embed("e5-large", 8))
    await storage.initialize()
    assert await storage.get_by_id("v1") is not None


def _strip_marker(backend, working_dir):
    """Make the store look like one written before the marker existed."""
    path = backend.marker_path(working_dir)
    if backend.name == "faiss":
        os.remove(path)
        return
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    payload.pop("additional_data", None)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_writing_to_an_unverified_legacy_store_does_not_certify_it(
    backend, tmp_path
):
    """A save must not stamp a model onto rows this process did not write.

    The sequence: a pre-marker store written by model A, an operator who
    upgrades AND switches to a same-dimension model B in one step, and the
    absent-evidence rule letting startup proceed. If the first flush then
    records B, the lie is permanent -- every later start reads a marker that
    agrees with itself, the gate can never fire, and the adoption probe that
    is supposed to catch this case is defeated too, because it sees no
    conflict.

    Guarding the attach path alone is not enough; the save path is a backfill
    just as much.
    """
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    _strip_marker(backend, tmp_path)

    storage = backend.storage(tmp_path, _Embed("e5-large", 8))
    await storage.initialize()
    await storage.upsert({"v2": {"content": "world"}})
    await storage.index_done_callback()

    assert backend.read_marker(tmp_path) == (None, None)

    # And the silence persists, rather than hardening into a false claim.
    again = backend.storage(tmp_path, _Embed("another-model", 8))
    await again.initialize()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_writing_to_an_already_marked_store_keeps_certifying_it(
    backend, tmp_path
):
    """The healthy path is unaffected: a marked store stays marked."""
    storage = await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    await storage.upsert({"v2": {"content": "world"}})
    await storage.index_done_callback()
    assert backend.read_marker(tmp_path) == ("bge-m3", 8)


# ---------------------------------------------------------------------------
# A refusal must be constructible, droppable, and must converge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_refused_storage_can_still_drop(backend, tmp_path):
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError):
        await storage.initialize()

    result = await storage.drop()
    assert result["status"] == "success"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_drop_then_initialize_converges(backend, tmp_path):
    """drop() + initialize() is the tool's whole recovery on these backends."""
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("e5-large", 16))
    with pytest.raises(VectorSpaceMismatchError):
        await storage.initialize()

    assert (await storage.drop())["status"] == "success"
    await storage.initialize()

    # The rebuild's first write re-marks the store in the current space.
    await storage.upsert({"v2": {"content": "world"}})
    await storage.index_done_callback()
    assert backend.read_marker(tmp_path) == ("e5-large", 16)
    assert await storage.get_by_id("v1") is None


@pytest.mark.asyncio
async def test_a_stuck_marker_file_cannot_fail_a_completed_drop(tmp_path):
    """FAISS only: the marker is a third file, and it is past the point of no return.

    Once both authoritative files are gone every persisted vector is gone, and
    this storage's contract is that no step after that may report the completed
    destruction as an error -- ``/documents/clear`` reads that status to decide
    whether the input files are safe to delete. An orphan marker is harmless:
    with the index absent the load returns early and never reads it, and the
    next save replaces it.
    """
    backend = _Backend("faiss")
    storage = await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    marker = backend.marker_path(tmp_path)
    real_remove = os.remove

    def _remove(path, *args, **kwargs):
        if str(path) == marker:
            raise PermissionError("marker file is locked")
        return real_remove(path, *args, **kwargs)

    with patch("lightrag.kg.faiss_impl.os.remove", side_effect=_remove):
        result = await storage.drop()

    assert result["status"] == "success"
    # The bookkeeping that follows the removal really did run.
    assert storage._index.ntotal == 0
    assert storage._id_to_meta == {}
    assert not os.path.exists(os.path.join(tmp_path, "faiss_index_entities.index"))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_drop_leaves_no_marker_behind(backend, tmp_path):
    """A marker outliving its rows would refuse against an empty store."""
    storage = await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    assert (await storage.drop())["status"] == "success"
    assert backend.read_marker(tmp_path) == (None, None)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_an_unnamed_model_does_not_erase_recorded_provenance(backend, tmp_path):
    """An ordinary write must not delete a model name it cannot replace.

    Attach accepts a process with no configured model against a marked store —
    absent evidence never refuses. Writing the marker is a stronger claim: with
    no name to record, the payload is dimension-only, so certifying here would
    ERASE the model that was already established and reopen the same-dimension
    swap it was recorded to catch.
    """
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    unnamed = backend.storage(tmp_path, _Embed(None, 8))
    await unnamed.initialize()  # accepted: absent declared evidence
    await unnamed.upsert({"v2": {"content": "world"}})
    await unnamed.index_done_callback()

    assert backend.read_marker(tmp_path)[0] == "bge-m3"

    # And the provenance still bites afterwards.
    with pytest.raises(VectorSpaceMismatchError):
        await backend.storage(tmp_path, _Embed("e5-large", 8)).initialize()


@pytest.mark.asyncio
async def test_nano_rechecks_provenance_when_reloading_a_peer_commit(tmp_path):
    """Nano only: the peer-reload path built a client without the check.

    A peer that rebuilt the namespace under a different same-dimension model
    would have been adopted and served with this process's embedder. A rolling
    embedding change is not supported, so the honest answer to finding one is
    to stop — at runtime if that is when it surfaces.
    """
    backend = _Backend("nano")
    storage = await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    # A peer rebuilds the same files under another model of the same dimension,
    # by the supported route: refused attach, drop, attach again.
    peer = backend.storage(tmp_path, _Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError):
        await peer.initialize()
    assert (await peer.drop())["status"] == "success"
    await peer.initialize()
    await peer.upsert({"vp": {"content": "peer"}})
    await peer.index_done_callback()

    storage.storage_updated.value = True
    with pytest.raises(VectorSpaceMismatchError, match="'e5-large' -> 'bge-m3'"):
        await storage.get_by_id("vp")


@pytest.mark.asyncio
async def test_nano_adoption_does_not_save_over_a_peer_commit(tmp_path):
    """Nano only: adoption rewrites the WHOLE namespace, because the marker
    lives in the same JSON object as the rows.

    The adopting process reaches this call right after an embedding probe that
    may take 30 seconds, so a peer has an unusually wide window to commit into.
    Saving the pre-probe in-memory snapshot would publish the file as it looked
    before that commit and drop the peer's rows -- and losing data is never an
    accepted residue. The write path has to reload and replay like every other
    one (file-backed contract, *Why these backends never decline a stale
    write*)."""
    backend = _Backend("nano")
    await _seed(backend, tmp_path, _Embed(None, 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()
    assert await storage.vector_space_adoption_pending() is True

    # A peer commits while this process is busy probing.
    peer = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await peer.initialize()
    await peer.upsert({"peer-row": {"content": "written during the probe"}})
    await peer.index_done_callback()

    # Stand in for the cross-process notification: this harness stubs
    # set_all_update_flags, and the file channel is off in single-process mode
    # (file_fingerprint.fence_enabled), so neither would fire on its own. Same
    # device the peer-reload test above uses.
    storage.storage_updated.value = True

    assert await storage.adopt_vector_space() is True

    # Both survive: the peer's row and the marker the probe earned.
    reader = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await reader.initialize()
    assert await reader.get_by_id("peer-row") is not None, (
        "adoption saved a stale snapshot over the peer's commit"
    )
    assert await reader.get_by_id("v1") is not None
    assert backend.read_marker(tmp_path) == ("bge-m3", 8)


@pytest.mark.asyncio
async def test_faiss_refuses_to_publish_beside_a_contradicting_marker(tmp_path):
    """FAISS only: an unwritable marker must not wedge the rebuild.

    ``drop()`` swallows a marker it cannot remove — correctly, the vectors are
    already gone by then. If the save then also swallowed a marker it cannot
    replace, it would publish the rebuilt pair beside the OLD model's marker,
    every later attach would refuse, and repeated drops could never clear it.
    Failing before publishing is what keeps that from becoming permanent.
    """
    backend = _Backend("faiss")
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError):
        await storage.initialize()

    marker = backend.marker_path(tmp_path)
    real_remove = os.remove

    def _remove(path, *args, **kwargs):
        if str(path) == marker:
            raise PermissionError("marker file is locked")
        return real_remove(path, *args, **kwargs)

    with patch("lightrag.kg.faiss_impl.os.remove", side_effect=_remove):
        assert (await storage.drop())["status"] == "success"

    await storage.initialize()
    await storage.upsert({"v2": {"content": "world"}})

    # The marker on disk still says bge-m3 and cannot be replaced, so the save
    # must refuse rather than publish e5-large rows next to it.
    with patch(
        "lightrag.kg.faiss_impl.atomic_write",
        side_effect=PermissionError("marker file is locked"),
    ):
        with pytest.raises(VectorSpaceMismatchError, match="'bge-m3' -> 'e5-large'"):
            await storage.index_done_callback()


# ---------------------------------------------------------------------------
# Adoption: ending the silence on a container written before the marker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_legacy_store_reports_adoption_pending(backend, tmp_path):
    """A store with rows but no recorded model is the transitional state.

    Left alone it stays that way forever -- *absent evidence never refuses*
    means the silence cannot end by itself.
    """
    await _seed(backend, tmp_path, _Embed(None, 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()

    assert await storage.vector_space_adoption_pending() is True


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_marked_store_reports_nothing_pending(backend, tmp_path):
    """Once recorded, the probe never runs again -- the cost is zero forever."""
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_an_empty_store_is_never_pending(backend, tmp_path):
    """It certifies itself: there are no rows to misdescribe, so it needs no
    evidence from one layer up."""
    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_process_with_no_model_has_nothing_to_adopt(backend, tmp_path):
    """Pending must mean "someone can act on this". A process that cannot name
    its own model would otherwise invite a probe no one can use the result of.
    """
    await _seed(backend, tmp_path, _Embed(None, 8))

    storage = backend.storage(tmp_path, _Embed(None, 8))
    await storage.initialize()

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_adoption_records_the_model_and_ends_the_silence(backend, tmp_path):
    """The payoff: after adoption a same-dimension swap is finally refused.

    Before it, the peer below attaches happily and serves the previous model's
    neighbours -- which is the whole defect issue #3978 is about.
    """
    await _seed(backend, tmp_path, _Embed(None, 8))
    assert backend.read_marker(tmp_path) == (None, 8)

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()
    assert await storage.adopt_vector_space() is True
    assert backend.read_marker(tmp_path) == ("bge-m3", 8)

    peer = backend.storage(tmp_path, _Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError):
        await peer.initialize()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_adoption_survives_a_reattach(backend, tmp_path):
    """The marker has to be on DISK, not just in the adopting process: the
    next start is what has to see it."""
    await _seed(backend, tmp_path, _Embed(None, 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()
    await storage.adopt_vector_space()

    reattached = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await reattached.initialize()
    assert await reattached.vector_space_adoption_pending() is False


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_adoption_keeps_the_rows_readable(backend, tmp_path):
    """Adoption is metadata. It must not disturb, reorder or drop a single row."""
    await _seed(backend, tmp_path, _Embed(None, 8))

    storage = backend.storage(tmp_path, _Embed("bge-m3", 8))
    await storage.initialize()
    await storage.adopt_vector_space()

    rows = await storage.get_by_ids(["v1"])
    assert [row["id"] for row in rows] == ["v1"]
    assert rows[0]["content"] == "hello"


# ---------------------------------------------------------------------------
# A refusal's recovery scope covers its own destruction
# ---------------------------------------------------------------------------


def _files(working_dir):
    return {
        os.path.join(working_dir, name)
        for name in os.listdir(working_dir)
        if os.path.isfile(os.path.join(working_dir, name))
    }


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_refusal_names_every_file_its_drop_destroys(backend, tmp_path):
    """``artifacts`` is what the offline tool backs up; ``drop()`` is what it
    then destroys. A file in the second set but not the first is destroyed
    with no backup holding it — the one outcome the backup protocol exists to
    make impossible.

    Pinned per backend rather than asserted once, because the two answer it
    differently: Nano's whole state is one file, Faiss spreads it over three.
    A backend that grows a sidecar and forgets to name it turns this red
    instead of quietly under-preserving.
    """
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    backend.corrupt(tmp_path)

    refused = backend.storage(tmp_path, _Embed("bge-m3", 8))
    with pytest.raises(CorruptStorageSnapshotError) as caught:
        await refused.initialize()

    before = _files(tmp_path)
    result = await refused.drop()
    assert result["status"] == "success"
    destroyed = before - _files(tmp_path)

    assert destroyed, "drop() removed nothing, so this proves nothing"
    named = {os.path.abspath(path) for path in caught.value.artifacts}
    assert {os.path.abspath(path) for path in destroyed} <= named


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_a_refusal_names_files_and_not_a_placeholder(backend, tmp_path):
    """An empty scope denies recovery, so a file-backed raiser must not send
    one: the tool would refuse the very container it exists to clear."""
    await _seed(backend, tmp_path, _Embed("bge-m3", 8))
    backend.corrupt(tmp_path)

    refused = backend.storage(tmp_path, _Embed("bge-m3", 8))
    with pytest.raises(CorruptStorageSnapshotError) as caught:
        await refused.initialize()

    assert caught.value.artifacts
    assert caught.value.container in caught.value.artifacts


# ---------------------------------------------------------------------------
# query(doc_ids=...)
# ---------------------------------------------------------------------------

# Each chunk's vector, by content. doc-a's rows are the closest to the query,
# so a filter applied after a global top_k would return nothing for doc-b.
_DOC_ROWS = {
    "a1": ("doc-a", [1.0, 0.0, 0.0, 0.0]),
    "a2": ("doc-a", [0.99, 0.14, 0.0, 0.0]),
    # A zero row has no cosine similarity. It must not displace a real
    # match, even when the search is restricted to doc-b.
    "b0": ("doc-b", [0.0, 0.0, 0.0, 0.0]),
    "b1": ("doc-b", [0.9, 0.0, 0.44, 0.0]),
    "b2": ("doc-b", [0.8, 0.0, 0.6, 0.0]),
    "b3": ("doc-b", [0.0, 0.0, 0.0, 1.0]),  # below the 0.2 threshold
    "c1": ("doc-c", [0.7, 0.0, 0.0, 0.71]),
}
_DOC_QUERY = [1.0, 0.0, 0.0, 0.0]


class _DocEmbed(_Embed):
    def __init__(self):
        super().__init__(model_name="doc-filter", embedding_dim=4)

    async def __call__(self, texts, **kwargs):
        return np.array([_DOC_ROWS[t][1] for t in texts], dtype=np.float32)


async def _doc_store(backend, working_dir, namespace="chunks"):
    fields = ("full_doc_id", "content") if namespace == "chunks" else ("content",)
    storage = backend.storage(working_dir, _DocEmbed(), namespace, fields)
    await storage.initialize()
    await storage.upsert(
        {
            cid: {"content": cid, "full_doc_id": doc}
            for cid, (doc, _) in _DOC_ROWS.items()
        }
    )
    # nano-vectordb normalizes the zero vector to NaNs during upsert.
    with np.errstate(invalid="ignore"):
        await storage.index_done_callback()
    return storage


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "doc_ids, top_k, query, expected",
    [
        pytest.param(None, 2, _DOC_QUERY, ["a1", "a2"], id="unfiltered"),
        # The selection's own top_k, though doc-a ranks above every row of it.
        pytest.param(["doc-b"], 2, _DOC_QUERY, ["b1", "b2"], id="one-doc"),
        # b3 is below the threshold, so fewer rows than top_k come back.
        pytest.param(["doc-b"], 5, _DOC_QUERY, ["b1", "b2"], id="threshold"),
        pytest.param(
            ["doc-c", "doc-b"], 5, _DOC_QUERY, ["b1", "b2", "c1"], id="two-docs"
        ),
        pytest.param(["doc-x"], 5, _DOC_QUERY, [], id="no-row"),
        pytest.param([], 5, _DOC_QUERY, [], id="empty"),
        pytest.param(None, 2, [0.0] * 4, [], id="zero-query"),
    ],
)
@pytest.mark.asyncio
async def test_doc_ids_search_ranks_only_the_selected_documents_rows(
    backend, tmp_path, doc_ids, top_k, query, expected
):
    storage = await _doc_store(backend, tmp_path)

    rows = await storage.query("q", top_k=top_k, query_embedding=query, doc_ids=doc_ids)

    assert [r["id"] for r in rows] == expected
    assert all(r["full_doc_id"] == _DOC_ROWS[r["id"]][0] for r in rows)


@pytest.mark.parametrize(
    "query",
    [
        pytest.param(np.full(4, 1e30, dtype=np.float32), id="norm-overflow"),
        pytest.param(np.full(4, 1e-30, dtype=np.float32), id="norm-underflow"),
    ],
)
@pytest.mark.asyncio
async def test_nano_skips_scoring_when_the_query_norm_is_unusable(
    tmp_path, query, lightrag_log_records
):
    storage = await _doc_store(_Backend("nano"), tmp_path)
    lightrag_log_records.clear()

    # Empty results alone would also pass after repeatedly widening the search.
    with patch.object(storage._client, "query", wraps=storage._client.query) as score:
        assert await storage.query("q", top_k=2, query_embedding=query) == []
    score.assert_not_called()
    # The empty answer is reported, not passed off as "nothing matched".
    assert [
        r.levelname for r in lightrag_log_records if "unusable norm" in r.getMessage()
    ] == ["WARNING"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.asyncio
async def test_doc_ids_are_refused_outside_the_chunk_namespace(backend, tmp_path):
    storage = await _doc_store(backend, tmp_path, namespace="entities")

    assert "only the chunk vector storage" in storage.doc_filter_unavailable()
    with pytest.raises(QueryDocFilterError, match="stores no full_doc_id"):
        await storage.query("q", top_k=2, query_embedding=_DOC_QUERY, doc_ids=["doc-a"])
    # Unfiltered queries are unaffected.
    assert len(await storage.query("q", top_k=2, query_embedding=_DOC_QUERY)) == 2
