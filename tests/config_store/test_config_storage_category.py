"""The configuration storage as its own CATEGORY: selection, the fixed JSON
snapshot paths and the fixed container names.

The configuration storage is selected independently of the business backends
and lives in a container named in code. The three things that carry real risk
are pinned here:

* the JSON snapshot is where the NEXT start reads its baselines, so its path
  is derived from ``working_dir`` and the workspace alone -- no setting moves
  it (the former ``config_dir`` / ``LIGHTRAG_CONFIG_DIR`` is gone), so a
  start cannot be pointed at a directory that reads absence;
* a fixed database container name is SHARED by two deployments on one
  server, so what keeps their baselines apart is the row key's scope (JSON
  keeps one snapshot per workspace instead);
* a separately selected backend is a new way to point a running deployment at
  an empty store, which is announced rather than enforced.

See docs/design/ConfigurationStorageContract.md.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from lightrag import LightRAG, config_store as cs
from lightrag.exceptions import EmbeddingBaselineMismatchError
from lightrag.kg.json_kv_impl import JsonKVStorage
from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data
from lightrag import config_anchor as ca
from lightrag.config_shards import json_config_dir
from lightrag.namespace import CONFIG_CONTAINER_TAG, NameSpace
from lightrag.utils import EmbeddingFunc, Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline

_DIM = 8


class _SimpleTokenizer(TokenizerInterface):
    def encode(self, content: str):
        return [ord(ch) for ch in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


@pytest.fixture(autouse=True)
def _shared_storage():
    initialize_share_data(workers=1)
    yield
    finalize_share_data()


async def _mock_llm(prompt, **kwargs):  # pragma: no cover - never called
    return "mock"


async def _embed(texts, **kwargs):
    return np.zeros((len(texts), _DIM), dtype=np.float32)


def _workspace(tmp_path) -> str:
    return f"cat-{tmp_path.name}"


def _rag(tmp_path, *, model_name="bge-m3", **kwargs):
    return LightRAG(
        working_dir=str(tmp_path),
        workspace=_workspace(tmp_path),
        llm_model_func=_mock_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=_DIM,
            max_token_size=4096,
            func=_embed,
            model_name=model_name,
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizer()),
        **kwargs,
    )


def _write_recorded_baselines(tmp_path, workspace, *, model_name, dim=_DIM):
    """A deployment that has already recorded its baselines: the workspace's
    registered snapshot (identity, owner, one row per target) and the anchor
    listing it as a member.

    Written by hand on purpose -- driving it through today's code would prove
    only that the code agrees with itself, where what is being pinned is that
    the on-disk shape is the contract and a later start reads it back.
    """
    storage_uuid = ca.new_storage_uuid()
    ca.publish_anchor(
        str(tmp_path),
        ca.StorageAnchor(
            backend="JsonKVStorage", storage_uuid=storage_uuid, members=(workspace,)
        ),
        replace=False,
    )
    path = tmp_path / workspace / "kv_workspace_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {
        key: {**row, "_id": key, "create_time": 1, "update_time": 1}
        for key, row in cs.json_shard_metadata_rows(
            workspace, storage_uuid, updated_by=cs.UPDATED_BY_STARTUP
        ).items()
    }
    rows |= {
        cs.embedding_baseline_key(workspace, target): {
            "schema_version": 1,
            "workspace": workspace,
            "updated_at": "2026-01-01T00:00:00+00:00",
            "updated_by": cs.UPDATED_BY_STARTUP,
            "value": {"model": model_name, "dim": dim, "origin": "probe"},
            "_id": cs.embedding_baseline_key(workspace, target),
            "create_time": 1,
            "update_time": 1,
        }
        for target in cs.EMBEDDING_TARGETS
    }
    path.write_text(json.dumps(rows))
    return path


def _stored(path):
    return json.loads(path.read_text())


class TestTheConfigurationDirectoryIsWhereBaselinesLive:
    """Deliverable 2 and 7: what is recorded is read back, from that directory
    and no other."""

    def test_the_snapshot_directory_is_the_workspace_directory(self, tmp_path):
        assert json_config_dir(str(tmp_path), "ws") == str(tmp_path / "ws")
        assert json_config_dir(str(tmp_path), "") == str(tmp_path)

    async def test_every_recorded_baseline_is_read_by_the_next_start(self, tmp_path):
        """A later start reads the recorded model unchanged -- not
        re-established, not rewritten."""
        workspace = _workspace(tmp_path)
        path = _write_recorded_baselines(tmp_path, workspace, model_name="bge-m3")
        before = _stored(path)

        rag = _rag(tmp_path, model_name="bge-m3")
        await rag.initialize_storages()
        try:
            assert rag.config_storage == "JsonKVStorage"
            assert rag.config_dir == str(tmp_path / workspace)
            recorded = await cs.read_embedding_baselines(
                rag.configuration_storage, workspace
            )
            assert {t: b.model for t, b in recorded.items()} == {
                t: "bge-m3" for t in cs.EMBEDDING_TARGETS
            }
            # ``origin=probe`` is what the old file said. A re-established
            # baseline would say ``empty`` here, which is the silent-bootstrap
            # symptom this test exists to catch.
            assert {b.origin for b in recorded.values()} == {"probe"}
        finally:
            await rag.finalize_storages()
        # A registered member verifies and rewrites nothing: every row it
        # already had -- identity, owner, baselines -- is byte-for-byte the
        # same.
        assert _stored(path) == before

    async def test_a_mismatching_model_still_refuses(self, tmp_path):
        _write_recorded_baselines(tmp_path, _workspace(tmp_path), model_name="bge-m3")

        rag = _rag(tmp_path, model_name="text-embedding-3-large")
        with pytest.raises(EmbeddingBaselineMismatchError) as excinfo:
            await rag.initialize_storages()
        assert "bge-m3" in str(excinfo.value)
        await rag.finalize_storages()

    def test_config_dir_is_no_longer_a_constructor_parameter(self, tmp_path):
        """The setting that could point a start at a directory reading
        absence is gone, not ignored: passing it fails loudly."""
        with pytest.raises(TypeError, match="config_dir"):
            _rag(tmp_path, config_dir=str(tmp_path / "elsewhere"))

    async def test_the_removed_environment_setting_moves_nothing(
        self, tmp_path, monkeypatch
    ):
        """The counterexample the old setting allowed: the very same
        deployment with ``LIGHTRAG_CONFIG_DIR`` set still reads its own
        records, because nothing reads that variable any more."""
        workspace = _workspace(tmp_path)
        _write_recorded_baselines(tmp_path, workspace, model_name="bge-m3")
        monkeypatch.setenv("LIGHTRAG_CONFIG_DIR", str(tmp_path / "elsewhere"))

        rag = _rag(tmp_path)
        assert rag.config_dir == str(tmp_path / workspace)
        await rag.initialize_storages()
        try:
            recorded = await cs.read_embedding_baselines(
                rag.configuration_storage, workspace
            )
            # Read, not re-established from an empty deployment.
            assert {b.origin for b in recorded.values()} == {"probe"}
        finally:
            await rag.finalize_storages()
        assert not (tmp_path / "elsewhere").exists()


class TestTheSelectionIsRefusedByName:
    """Deliverable 1. A backend outside the four never reaches a missing
    method: it is named at construction."""

    def test_a_vector_storage_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="NanoVectorDBStorage"):
            _rag(tmp_path, config_storage="NanoVectorDBStorage")

    def test_a_redis_business_deployment_defaults_to_json(self, tmp_path, monkeypatch):
        monkeypatch.setenv("REDIS_URI", "redis://localhost:6379")
        rag = _rag(tmp_path, kv_storage="RedisKVStorage", config_storage="")
        assert rag.kv_storage == "RedisKVStorage"
        assert rag.config_storage == "JsonKVStorage"
        assert type(rag.configuration_storage) is JsonKVStorage
        assert rag.config_dir == str(tmp_path / _workspace(tmp_path))

    async def test_redis_default_does_not_override_an_existing_anchor(
        self, tmp_path, monkeypatch
    ):
        from lightrag import config_anchor as ca
        from lightrag.exceptions import ConfigurationIdentityError
        from unittest.mock import AsyncMock

        monkeypatch.setenv("REDIS_URI", "redis://localhost:6379")
        ca.publish_anchor(
            str(tmp_path),
            ca.StorageAnchor(backend="PGKVStorage", storage_uuid=ca.new_storage_uuid()),
            replace=False,
        )
        rag = _rag(tmp_path, kv_storage="RedisKVStorage", config_storage="")
        config_init = AsyncMock()
        monkeypatch.setattr(rag.configuration_storage, "initialize", config_init)
        with pytest.raises(ConfigurationIdentityError) as excinfo:
            await rag.initialize_storages()
        assert excinfo.value.cause == ca.IDENTITY_BACKEND_MISMATCH
        config_init.assert_not_awaited()
        assert ca.read_anchor(str(tmp_path)).backend == "PGKVStorage"


class TestTheFactoryIsTheOnlyDoorInThisPackage:
    """The container is addressed by NAMESPACE, and that is the design.

    Nothing gates a direct ``JsonKVStorage(namespace="config", ...)``: an
    in-process caller that can construct a backend can equally call the
    factory, import ``config_store`` and write the rows, or open the file --
    there is no privilege boundary between them, and the grant token that
    would pretend otherwise is exactly what this change retired. What CAN be
    kept true is that the package itself has one door, so the invariant the
    namespace rests on -- nothing else is ever opened on it -- is a property
    of the tree rather than a hope.
    """

    def test_only_the_factory_constructs_a_configuration_storage(self):
        import ast
        from pathlib import Path

        package = Path(cs.__file__).parent
        offenders = []
        for source in package.rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"), str(source))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                for keyword in node.keywords:
                    if keyword.arg != "namespace":
                        continue
                    value = keyword.value
                    names_it = (
                        isinstance(value, ast.Constant)
                        and value.value == NameSpace.KV_STORE_CONFIG
                    ) or (
                        isinstance(value, ast.Attribute)
                        and value.attr == "KV_STORE_CONFIG"
                    )
                    if names_it:
                        offenders.append(f"{source.relative_to(package)}:{node.lineno}")
        assert offenders and all(
            offender.startswith("config_store.py") for offender in offenders
        ), (
            "the config namespace is constructed outside "
            f"create_configuration_storage(): {offenders}"
        )

    def test_the_factory_refuses_a_backend_that_rebinds_the_container(self):
        class Rebinds:
            def __init__(self, **kwargs):
                self.workspace = "somewhere-else"

        with pytest.raises(cs.ConfigurationStorageError, match="must not be remapped"):
            cs.create_configuration_storage(
                Rebinds, global_config={}, embedding_func=None
            )


class TestTwoDeploymentsShareTheContainer:
    """Deliverable 3. A fixed container name is the same name for everyone, so
    what keeps two deployments apart is the row KEY -- whose scope is the
    business workspace, which the contract already requires to differ.
    """

    def test_the_keys_of_two_workspaces_are_disjoint(self):
        a = {cs.embedding_baseline_key("alpha", t) for t in cs.EMBEDDING_TARGETS}
        b = {cs.embedding_baseline_key("beta", t) for t in cs.EMBEDDING_TARGETS}
        assert a & b == set()

    def test_json_keeps_one_file_per_workspace(self, tmp_path):
        """JSON is the exception: each workspace has its own snapshot, and the
        same workspace under the same ``working_dir`` is the same file."""

        def _open(workspace):
            return cs.create_configuration_storage(
                JsonKVStorage,
                global_config={"working_dir": str(tmp_path), "workspace": workspace},
                embedding_func=None,
            )

        alpha, beta, alpha_again = _open("alpha"), _open("beta"), _open("alpha")
        assert alpha._file_name != beta._file_name
        assert alpha._file_name == alpha_again._file_name
        assert alpha._file_name == str(tmp_path / "alpha" / "kv_workspace_config.json")

    def test_mongodb_one_collection_whatever_the_caller_named(self):
        from lightrag.kg.mongo_impl import MongoKVStorage

        names = {
            MongoKVStorage(
                namespace="config",
                global_config={},
                embedding_func=None,
                workspace=ws,
            )._collection_name
            for ws in ("alpha", "beta", "")
        }
        assert names == {f"{CONFIG_CONTAINER_TAG}_config"}

    def test_opensearch_one_index_whatever_the_caller_named(self):
        from lightrag.kg.opensearch_impl import _build_index_name

        names = {_build_index_name(ws, "config")[2] for ws in ("alpha", "beta", "")}
        assert len(names) == 1

    async def test_postgresql_one_partition_whatever_the_caller_named(self):
        from types import SimpleNamespace

        from lightrag.kg.postgres_impl import PGKVStorage

        for ws in ("alpha", "beta", ""):
            storage = PGKVStorage.__new__(PGKVStorage)
            storage.namespace = "config"
            storage.global_config = {}
            storage.db = SimpleNamespace(workspace="prod")
            storage.workspace = ws
            storage.__post_init__()
            await storage.initialize()
            assert storage.workspace == CONFIG_CONTAINER_TAG


class TestTheEmptyStoreGuard:
    """Deliverable 6. Announce, do not enforce -- the same posture as
    ``warn_about_workspace_overrides()``, for the same reason: an empty store
    and a genuine first start are indistinguishable from here."""

    @pytest.fixture
    def warnings_seen(self):
        import lightrag.utils as _utils

        records: list[str] = []

        class _Collect(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = _Collect(level=logging.WARNING)
        _utils.logger.addHandler(handler)
        try:
            yield records
        finally:
            _utils.logger.removeHandler(handler)

    def test_nothing_recorded_is_announced_with_the_container(self, warnings_seen):
        fired = cs.warn_about_unrecorded_baselines(
            list(cs.EMBEDDING_TARGETS), workspace="ws", container="JsonKVStorage at /x"
        )
        assert fired is True
        assert len(warnings_seen) == 1
        message = warnings_seen[0]
        assert "JsonKVStorage at /x" in message
        assert "LIGHTRAG_CONFIG_STORAGE" in message
        assert "WORKING_DIR" in message

    def test_a_partial_absence_says_nothing(self, warnings_seen):
        """Two of three recorded is an interrupted first start, not a store
        pointed somewhere else; the per-target logging already covers it."""
        assert (
            cs.warn_about_unrecorded_baselines(
                ["entities"], workspace="ws", container="c"
            )
            is False
        )
        assert cs.warn_about_unrecorded_baselines(
            [], workspace="ws", container="c"
        ) is (False)
        assert warnings_seen == []

    async def test_a_started_deployment_with_records_stays_quiet(
        self, tmp_path, warnings_seen
    ):
        _write_recorded_baselines(tmp_path, _workspace(tmp_path), model_name="bge-m3")
        rag = _rag(tmp_path, model_name="bge-m3")
        await rag.initialize_storages()
        try:
            assert not [m for m in warnings_seen if "No embedding baseline" in m]
        finally:
            await rag.finalize_storages()

    async def test_another_workspaces_records_do_not_silence_the_guard(
        self, tmp_path, warnings_seen
    ):
        """The deployment HAS records -- for another workspace. A start on a
        workspace whose own snapshot holds none is announced: the rows of a
        sibling snapshot are not this workspace's baselines."""
        _write_recorded_baselines(tmp_path, "sibling", model_name="bge-m3")
        rag = _rag(tmp_path)
        await rag.initialize_storages()
        try:
            assert [m for m in warnings_seen if "No embedding baseline" in m]
        finally:
            await rag.finalize_storages()


class TestTheClaimFollowsTheConfigurationStorage:
    """Deliverable: the single-server claim is taken in exactly the cases
    where the configuration storage is file-backed, and on the directory that
    storage actually writes to."""

    def test_only_the_file_backed_member_of_the_category_claims(self):
        from lightrag.kg.working_dir_lock import uses_working_dir

        assert uses_working_dir("JsonKVStorage") is True
        for server_backed in ("PGKVStorage", "MongoKVStorage", "OpenSearchKVStorage"):
            assert uses_working_dir(server_backed) is False

    async def test_the_claim_is_on_the_workspace_snapshot_dir(self, tmp_path):
        from lightrag.kg.working_dir_lock import holds_working_dir_lock

        snapshot_dir = tmp_path / _workspace(tmp_path)
        rag = _rag(tmp_path)
        await rag.initialize_storages()
        try:
            assert holds_working_dir_lock(str(snapshot_dir)) is True
            # The root claim belongs to the empty workspace, not to this one.
            assert holds_working_dir_lock(str(tmp_path)) is False
        finally:
            await rag.finalize_storages()
        assert holds_working_dir_lock(str(snapshot_dir)) is False


@pytest.mark.asyncio
async def test_a_tenant_named_like_the_server_scope_gets_its_own_baselines(tmp_path):
    """The former metadata prefix remains a valid ordinary workspace.

    Its baselines use the actual name; internal metadata uses $meta.
    """
    from lightrag.namespace import SERVER_SCOPE

    tenant = "_lightrag_server"

    for target in cs.EMBEDDING_TARGETS:
        assert cs.embedding_baseline_key(tenant, target) == (
            f"{tenant}/embedding/{target}"
        )

    # The sentinel is refused for a per-workspace suffix; the NAME is not.
    with pytest.raises(ValueError, match="not a workspace"):
        cs.config_key(SERVER_SCOPE, cs.embedding_baseline_suffix("entities"))

    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=tenant,
        llm_model_func=_mock_llm,
        embedding_func=EmbeddingFunc(
            embedding_dim=_DIM, max_token_size=4096, func=_embed, model_name="bge-m3"
        ),
        tokenizer=Tokenizer("mock-tokenizer", _SimpleTokenizer()),
    )
    await rag.initialize_storages()
    try:
        recorded = await cs.read_embedding_baselines(
            rag.configuration_storage, workspace=tenant
        )
        assert {t for t, row in recorded.items() if row} == set(cs.EMBEDDING_TARGETS)
    finally:
        await rag.finalize_storages()


def test_the_public_init_table_documents_every_storage_selection():
    """A storage category a caller can choose has to be in the SDK's own
    parameter table.

    ``config_storage`` is a public constructor field that REFUSES a value
    ``kv_storage`` advertises (``RedisKVStorage``), and it defaults by
    following that same field — so a table that lists the other four and not
    this one sends an SDK reader straight into a construction error with no
    documented remedy. Walks the storage fields rather than naming them, so a
    sixth category cannot be added without documenting it.

    The table must also not drift from the constructor the other way: every
    row names a real parameter, every listed backend is accepted, and every
    plain integer default matches the field's default.
    """
    from pathlib import Path

    table = (
        Path(__file__).resolve().parents[2] / "docs" / "ProgramingWithCore.md"
    ).read_text(encoding="utf-8")

    for field in (
        "kv_storage",
        "vector_storage",
        "graph_storage",
        "doc_status_storage",
        "config_storage",
    ):
        assert f"| **{field}** |" in table, (
            f"{field} is a public LightRAG parameter with no row in the "
            f"LightRAG Init Parameters table"
        )

    # Every row must be a constructor parameter (``config_dir`` and the
    # node2vec settings were removed and raise TypeError), every storage it
    # lists must be one the constructor accepts, a function parameter without
    # a default must not advertise one (``openai_embed`` /
    # ``gpt_4o_mini_complete`` used to be shown), and a numeric default must
    # be the field's real default. Env-driven defaults are read at import
    # (``lightrag.lightrag`` also loads ``.env`` then), so a row whose
    # documented env var is set in this process is not compared. Mismatches
    # are collected so one run names every drifted row.
    import inspect
    import os
    import re

    from lightrag.kg import STORAGE_IMPLEMENTATIONS

    params = inspect.signature(LightRAG).parameters
    section = table.split("## LightRAG Init Parameters", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| \*\*([a-z][a-z0-9_]*)\*\* \|(.*)$", section, re.MULTILINE)
    assert len(rows) > 20
    drift = []
    for name, rest in rows:
        if name not in params:
            drift.append(f"{name}: not a LightRAG parameter")
            continue
        type_cell = rest.split("|", 1)[0]
        default_cell = rest.rsplit("|", 2)[-2].strip()
        real_default = params[name].default
        if name.endswith("_storage"):
            supported = re.search(r"Supported types: ([^.;|]*)", rest).group(1)
            allowed = STORAGE_IMPLEMENTATIONS[name.upper()]["implementations"]
            drift += [
                f"{name}: lists unsupported {backend}"
                for backend in re.findall(r"`(\w+)`", supported)
                if backend not in allowed
            ]
        if (
            real_default is None
            and re.search(r"func|callable", type_cell, re.IGNORECASE)
            and default_cell not in ("", "`None`")
        ):
            drift.append(f"{name}: documents {default_cell}, has no default")
        if any(
            var in os.environ
            for var in re.findall(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b", rest)
        ):
            continue
        default = re.match(r"`(\d+)`", default_cell)
        if default and isinstance(real_default, int):
            if int(default.group(1)) != real_default:
                drift.append(
                    f"{name}: documents {default.group(1)}, defaults to {real_default}"
                )
    assert drift == [], "Init Parameters table drifted:\n" + "\n".join(drift)

    # Document the Redis exception alongside the ordinary inherited default.
    row = next(line for line in table.splitlines() if "| **config_storage** |" in line)
    assert "RedisKVStorage" in row and "follows `kv_storage`" in row


def test_the_api_server_guide_documents_the_category_it_advertises_around():
    """The API guide names the configuration category and Redis default."""
    from pathlib import Path

    guide = (
        Path(__file__).resolve().parents[2] / "docs" / "LightRAG-API-Server.md"
    ).read_text(encoding="utf-8")

    assert "LIGHTRAG_CONFIG_STORAGE" in guide
    # The removed setting is never advertised: nothing reads it any more.
    assert "LIGHTRAG_CONFIG_DIR" not in guide
    for admitted in cs.configuration_storage_implementations():
        assert f"`{admitted}`" in guide, (
            f"{admitted} is an admitted configuration backend the API server "
            f"guide never names"
        )
    # Redis remains excluded as an explicit configuration selection.
    assert "RedisKVStorage` is not admitted" in guide
