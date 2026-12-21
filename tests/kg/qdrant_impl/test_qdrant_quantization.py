"""QDRANT_* collection tuning: parsing, search params, create and reconcile.

All tests use mocks — no running Qdrant instance required. The tuning rules
under test (unset = leave an existing collection alone, set = enforce it) are
the ones documented on ``_load_qdrant_tuning`` and
``_reconcile_collection_tuning`` in ``lightrag/kg/qdrant_impl.py``.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip(
    "qdrant_client",
    reason="qdrant-client is required for Qdrant storage tests",
)

from qdrant_client import models  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402
from lightrag.kg import qdrant_impl  # noqa: E402
from lightrag.kg.qdrant_impl import (  # noqa: E402
    QdrantVectorDBStorage,
    _QdrantTuning,
    _build_quantization_config,
    _build_search_params,
    _load_qdrant_tuning,
)


pytestmark = pytest.mark.offline


_TUNE_VARS = (
    "QDRANT_QUANTIZATION",
    "QDRANT_QUANTIZATION_ALWAYS_RAM",
    "QDRANT_VECTORS_ON_DISK",
    "QDRANT_SEARCH_HNSW_EF",
    "QDRANT_SEARCH_RESCORE",
    "QDRANT_SEARCH_OVERSAMPLING",
)


@pytest.fixture(autouse=True)
def clean_tuning_env(monkeypatch):
    """Every test starts from the variables being unset and the once-per-process
    tuning notices un-emitted (so each case observes its own emission)."""
    for name in (*_TUNE_VARS, "QDRANT_WORKSPACE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(qdrant_impl, "_TUNING_NOTICES_EMITTED", False)


@pytest.fixture
def mock_qdrant_client():
    with patch("lightrag.kg.qdrant_impl.QdrantClient") as mock_client_cls:
        client = mock_client_cls.return_value
        client.collection_exists.return_value = False
        client.count.return_value.count = 0
        yield client


@pytest.fixture(autouse=True)
def mock_data_init_lock():
    with patch("lightrag.kg.qdrant_impl.get_data_init_lock") as mock_lock:
        mock_lock_ctx = AsyncMock()
        mock_lock.return_value = mock_lock_ctx
        yield mock_lock


@pytest.fixture
def mock_embedding_func():
    async def embed_func(texts, **kwargs):
        return np.array([[0.1] * 768 for _ in texts])

    return EmbeddingFunc(embedding_dim=768, func=embed_func, model_name="test-model")


def _scalar_quant(always_ram=True, quantile=0.99):
    return models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=quantile, always_ram=always_ram
        )
    )


def _binary_quant(always_ram=True):
    return models.BinaryQuantization(
        binary=models.BinaryQuantizationConfig(always_ram=always_ram)
    )


def _collection_info(*, on_disk=None, quantization=None, named_vectors=False):
    if named_vectors:
        vectors = {
            "default": models.VectorParams(size=768, distance=models.Distance.COSINE)
        }
    else:
        vectors = models.VectorParams(
            size=768, distance=models.Distance.COSINE, on_disk=on_disk
        )
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(vectors=vectors),
            quantization_config=quantization,
        )
    )


def _make_storage(mock_embedding_func, workspace="test_ws"):
    config = {
        "embedding_batch_num": 10,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.8},
    }
    return QdrantVectorDBStorage(
        namespace="entities",
        global_config=config,
        embedding_func=mock_embedding_func,
        workspace=workspace,
    )


def _apply_env(monkeypatch, env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)


# ---------------------------------------------------------------------------
# Parsing and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        # All unset: every variable is None, the always-ram default is True.
        pytest.param(
            {},
            _QdrantTuning(
                quantization=None,
                always_ram=True,
                vectors_on_disk=None,
                search_hnsw_ef=None,
                search_rescore=None,
                search_oversampling=None,
            ),
            id="all-unset",
        ),
        # All set, with an upper-case mode to pin the normalization.
        pytest.param(
            {
                "QDRANT_QUANTIZATION": "SCALAR",
                "QDRANT_QUANTIZATION_ALWAYS_RAM": "false",
                "QDRANT_VECTORS_ON_DISK": "true",
                "QDRANT_SEARCH_HNSW_EF": "96",
                "QDRANT_SEARCH_RESCORE": "false",
                "QDRANT_SEARCH_OVERSAMPLING": "1.5",
            },
            _QdrantTuning(
                quantization="scalar",
                always_ram=False,
                vectors_on_disk=True,
                search_hnsw_ef=96,
                search_rescore=False,
                search_oversampling=1.5,
            ),
            id="all-set",
        ),
    ],
)
def test_tuning_env_parses_exact_values(monkeypatch, env, expected):
    _apply_env(monkeypatch, env)

    assert _load_qdrant_tuning() == expected


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("QDRANT_QUANTIZATION", "turbo"),
        ("QDRANT_QUANTIZATION_ALWAYS_RAM", "maybe"),
        ("QDRANT_VECTORS_ON_DISK", "1.5"),
        ("QDRANT_SEARCH_HNSW_EF", "0"),
        ("QDRANT_SEARCH_HNSW_EF", "fast"),
        ("QDRANT_SEARCH_RESCORE", "maybe"),
        ("QDRANT_SEARCH_OVERSAMPLING", "0.5"),
        ("QDRANT_SEARCH_OVERSAMPLING", "lots"),
    ],
)
def test_invalid_tuning_values_fail_at_load_naming_the_variable(
    monkeypatch, name, value
):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError) as excinfo:
        _load_qdrant_tuning()
    assert name in str(excinfo.value)
    assert value in str(excinfo.value)


@pytest.mark.parametrize(
    ("quantization", "expects_warning"),
    [
        (None, True),
        ("none", True),
        ("scalar", False),
        ("binary", False),
    ],
)
def test_vectors_on_disk_without_managed_quantization_warns_but_is_allowed(
    monkeypatch,
    lightrag_log_records,
    mock_embedding_func,
    quantization,
    expects_warning,
):
    _apply_env(monkeypatch, {"QDRANT_VECTORS_ON_DISK": "true"})
    if quantization is not None:
        monkeypatch.setenv("QDRANT_QUANTIZATION", quantization)

    # The notice is emitted at construction (startup), once per process.
    storage = _make_storage(mock_embedding_func)

    assert storage._tuning.vectors_on_disk is True  # allowed, not rejected
    warnings = [
        r
        for r in lightrag_log_records
        if r.levelname == "WARNING" and "QDRANT_VECTORS_ON_DISK" in r.getMessage()
    ]
    if expects_warning:
        assert len(warnings) == 1
    else:
        assert not warnings


def test_tuning_notices_are_logged_once_per_process(
    monkeypatch, lightrag_log_records, mock_embedding_func
):
    """Startup constructs one storage per namespace; the notices must not
    repeat for each of them with identical values."""
    _apply_env(monkeypatch, {"QDRANT_VECTORS_ON_DISK": "true"})

    config = {
        "embedding_batch_num": 10,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.8},
    }
    for namespace in ("entities", "relationships", "chunks"):
        QdrantVectorDBStorage(
            namespace=namespace,
            global_config=config,
            embedding_func=mock_embedding_func,
            workspace="test_ws",
        )

    assert (
        len(
            [
                r
                for r in lightrag_log_records
                if r.levelname == "WARNING"
                and "QDRANT_VECTORS_ON_DISK" in r.getMessage()
            ]
        )
        == 1
    )
    assert (
        len(
            [
                r
                for r in lightrag_log_records
                if "QDRANT_* tuning active" in r.getMessage()
            ]
        )
        == 1
    )


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        # Covers both the unset and the "none" fall-through; the scalar build
        # is pinned by test_create_collection_applies_tuning_without_extra_update.
        (None, None),
        (
            "binary",
            models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(always_ram=False)
            ),
        ),
    ],
)
def test_build_quantization_config_modes(mode, expected):
    tuning = _QdrantTuning(
        quantization=mode,
        always_ram=False,
        vectors_on_disk=None,
        search_hnsw_ef=None,
        search_rescore=None,
        search_oversampling=None,
    )

    assert _build_quantization_config(tuning) == expected


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        # The no-variables case is pinned at the call site by
        # test_query_passes_search_params_only_when_configured[search-vars-unset].
        pytest.param(
            {"QDRANT_SEARCH_HNSW_EF": "96"},
            models.SearchParams(hnsw_ef=96),
            id="hnsw-ef-only",
        ),
        pytest.param(
            {"QDRANT_SEARCH_RESCORE": "false"},
            models.SearchParams(
                quantization=models.QuantizationSearchParams(rescore=False)
            ),
            id="rescore-only",
        ),
        pytest.param(
            {"QDRANT_SEARCH_OVERSAMPLING": "1.5"},
            models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    rescore=True, oversampling=1.5
                )
            ),
            id="oversampling-implies-default-rescore",
        ),
        pytest.param(
            {
                "QDRANT_SEARCH_HNSW_EF": "64",
                "QDRANT_SEARCH_RESCORE": "false",
                "QDRANT_SEARCH_OVERSAMPLING": "2.0",
            },
            models.SearchParams(
                hnsw_ef=64,
                quantization=models.QuantizationSearchParams(
                    rescore=False, oversampling=2.0
                ),
            ),
            id="all-three",
        ),
    ],
)
def test_search_params_built_only_from_set_search_variables(monkeypatch, env, expected):
    _apply_env(monkeypatch, env)

    assert _build_search_params(_load_qdrant_tuning()) == expected


# ---------------------------------------------------------------------------
# Collection creation and reconciliation
# ---------------------------------------------------------------------------


async def test_create_collection_applies_tuning_without_extra_update(
    mock_qdrant_client, mock_embedding_func, monkeypatch
):
    _apply_env(
        monkeypatch,
        {
            "QDRANT_QUANTIZATION": "scalar",
            "QDRANT_QUANTIZATION_ALWAYS_RAM": "false",
            "QDRANT_VECTORS_ON_DISK": "true",
        },
    )
    storage = _make_storage(mock_embedding_func)
    mock_qdrant_client.collection_exists.return_value = False
    mock_qdrant_client.get_collection.return_value = _collection_info(
        on_disk=True, quantization=_scalar_quant(always_ram=False)
    )

    await storage.initialize()

    mock_qdrant_client.create_collection.assert_called_once_with(
        storage.final_namespace,
        vectors_config=models.VectorParams(
            size=768, distance=models.Distance.COSINE, on_disk=True
        ),
        hnsw_config=models.HnswConfigDiff(payload_m=16, m=0),
        quantization_config=_scalar_quant(always_ram=False),
    )
    # A freshly created collection already matches; nothing to reconcile.
    mock_qdrant_client.update_collection.assert_not_called()


@pytest.mark.parametrize(
    ("env", "current", "expected", "warning_fragments"),
    [
        pytest.param(
            {"QDRANT_QUANTIZATION": "scalar"},
            dict(quantization=None),
            dict(
                vectors_config=None,
                quantization_config=_scalar_quant(always_ram=True),
            ),
            ("quantization none -> scalar", "always_ram None -> True"),
            id="scalar-enforced-on-unquantized",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "scalar"},
            dict(quantization=models.Disabled.DISABLED),
            dict(
                vectors_config=None,
                quantization_config=_scalar_quant(always_ram=True),
            ),
            ("quantization none -> scalar", "always_ram None -> True"),
            id="scalar-enforced-on-explicitly-disabled",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "none"},
            dict(quantization=_scalar_quant(always_ram=True)),
            dict(vectors_config=None, quantization_config=models.Disabled.DISABLED),
            ("quantization scalar -> none",),
            id="none-disables-existing-quantization",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "none"},
            dict(quantization=None),
            None,
            (),
            id="none-matches-unquantized",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "scalar"},
            dict(quantization=_scalar_quant(always_ram=False)),
            dict(
                vectors_config=None,
                quantization_config=_scalar_quant(always_ram=True),
            ),
            ("always_ram False -> True",),
            id="always-ram-flip",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "binary"},
            dict(quantization=_scalar_quant(always_ram=True)),
            dict(
                vectors_config=None, quantization_config=_binary_quant(always_ram=True)
            ),
            ("quantization scalar -> binary",),
            id="binary-replaces-scalar",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "scalar"},
            dict(quantization=_scalar_quant(always_ram=True, quantile=0.95)),
            None,
            (),
            id="quantile-drift-is-not-a-difference",
        ),
        pytest.param(
            {"QDRANT_VECTORS_ON_DISK": "true"},
            dict(on_disk=None),
            dict(
                # UpdateCollection.vectors is a map keyed by vector name; the
                # single unnamed vector is the empty-string key.
                vectors_config={"": models.VectorParamsDiff(on_disk=True)},
                quantization_config=None,
            ),
            ("on_disk False -> True",),
            id="on-disk-enforced",
        ),
        pytest.param(
            {"QDRANT_VECTORS_ON_DISK": "true"},
            dict(on_disk=True),
            None,
            (),
            id="on-disk-matches",
        ),
        pytest.param(
            {"QDRANT_QUANTIZATION": "scalar", "QDRANT_VECTORS_ON_DISK": "true"},
            dict(on_disk=True, quantization=_scalar_quant(always_ram=True)),
            None,
            (),
            id="everything-set-and-matching",
        ),
        pytest.param(
            {},
            dict(on_disk=True, quantization=_scalar_quant(always_ram=True)),
            None,
            (),
            id="unset-leaves-configured-collection-alone",
        ),
    ],
)
async def test_existing_collection_reconciled_only_when_set_and_differs(
    mock_qdrant_client,
    mock_embedding_func,
    monkeypatch,
    lightrag_log_records,
    env,
    current,
    expected,
    warning_fragments,
):
    _apply_env(monkeypatch, env)
    storage = _make_storage(mock_embedding_func)
    # The suffixed collection exists; every legacy-candidate name does not.
    mock_qdrant_client.collection_exists.side_effect = lambda name: (
        name == storage.final_namespace
    )
    mock_qdrant_client.get_collection.return_value = _collection_info(**current)

    await storage.initialize()

    update_warnings = [
        r
        for r in lightrag_log_records
        if r.levelname == "WARNING" and "updated collection" in r.getMessage()
    ]
    if expected is None:
        mock_qdrant_client.update_collection.assert_not_called()
        assert not update_warnings
    else:
        mock_qdrant_client.update_collection.assert_called_once_with(
            storage.final_namespace, **expected
        )
        # The change to a shared collection is visible at runtime: one
        # WARNING naming the collection and the old -> new value of every
        # setting that actually changed.
        assert len(update_warnings) == 1
        message = update_warnings[0].getMessage()
        assert storage.final_namespace in message
        for fragment in warning_fragments:
            assert fragment in message


async def test_reconcile_payload_passes_real_client_validation(
    mock_qdrant_client, mock_embedding_func, monkeypatch
):
    """The captured update_collection kwargs must satisfy the real client
    models: a MagicMock client accepts anything, so only constructing the
    actual ``UpdateCollection`` catches wire-format errors (the unnamed
    vector must be the empty-string key of the ``vectors`` map)."""
    _apply_env(
        monkeypatch, {"QDRANT_QUANTIZATION": "scalar", "QDRANT_VECTORS_ON_DISK": "true"}
    )
    storage = _make_storage(mock_embedding_func)
    mock_qdrant_client.collection_exists.side_effect = lambda name: (
        name == storage.final_namespace
    )
    mock_qdrant_client.get_collection.return_value = _collection_info(
        on_disk=None, quantization=None
    )

    await storage.initialize()

    kwargs = mock_qdrant_client.update_collection.call_args.kwargs
    payload = models.UpdateCollection(
        vectors=kwargs["vectors_config"],
        quantization_config=kwargs["quantization_config"],
    )
    assert payload.vectors[""].on_disk is True
    assert payload.quantization_config.scalar.always_ram is True


async def test_named_vector_collection_is_not_reconciled(
    mock_qdrant_client, mock_embedding_func, monkeypatch, lightrag_log_records
):
    _apply_env(monkeypatch, {"QDRANT_QUANTIZATION": "scalar"})
    storage = _make_storage(mock_embedding_func)
    mock_qdrant_client.collection_exists.side_effect = lambda name: (
        name == storage.final_namespace
    )
    mock_qdrant_client.get_collection.return_value = _collection_info(
        named_vectors=True
    )

    await storage.initialize()

    mock_qdrant_client.update_collection.assert_not_called()
    assert any(
        "skipping QDRANT_* tuning" in r.getMessage()
        for r in lightrag_log_records
        if r.levelname == "WARNING"
    )


@pytest.mark.parametrize(
    ("update_behavior", "match"),
    [
        pytest.param(
            dict(side_effect=RuntimeError("qdrant refused")),
            "qdrant refused",
            id="update-raises",
        ),
        pytest.param(
            dict(return_value=False),
            "returned false",
            id="update-returns-false",
        ),
    ],
)
async def test_reconcile_failure_fails_initialize_loud(
    mock_qdrant_client, mock_embedding_func, monkeypatch, update_behavior, match
):
    """Both a raising update and one that answers ``False`` fail initialize:
    a refused or unapplied tuning change must never be logged as applied."""
    _apply_env(monkeypatch, {"QDRANT_QUANTIZATION": "scalar"})
    storage = _make_storage(mock_embedding_func)
    mock_qdrant_client.collection_exists.side_effect = lambda name: (
        name == storage.final_namespace
    )
    mock_qdrant_client.get_collection.return_value = _collection_info(quantization=None)
    mock_qdrant_client.update_collection = MagicMock(**update_behavior)

    with pytest.raises(RuntimeError, match=match):
        await storage.initialize()


# ---------------------------------------------------------------------------
# Query path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        pytest.param(
            {"QDRANT_SEARCH_HNSW_EF": "128", "QDRANT_SEARCH_OVERSAMPLING": "2.0"},
            models.SearchParams(
                hnsw_ef=128,
                quantization=models.QuantizationSearchParams(
                    rescore=True, oversampling=2.0
                ),
            ),
            id="search-vars-set",
        ),
        pytest.param({}, None, id="search-vars-unset"),
    ],
)
async def test_query_passes_search_params_only_when_configured(
    mock_embedding_func, monkeypatch, env, expected
):
    _apply_env(monkeypatch, env)
    storage = _make_storage(mock_embedding_func)
    storage._client = MagicMock()
    storage._client.query_points = MagicMock(return_value=SimpleNamespace(points=[]))

    await storage.query("q", top_k=3, query_embedding=[0.1] * 4)

    kwargs = storage._client.query_points.call_args.kwargs
    if expected is None:
        assert "search_params" not in kwargs
    else:
        assert kwargs["search_params"] == expected
