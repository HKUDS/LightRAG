from pathlib import Path

from lightrag.api.runtime_validation import (
    RuntimeEnvironment,
    validate_runtime_target,
    validate_runtime_target_from_env_file,
)

import pytest


pytestmark = pytest.mark.offline


def test_validate_runtime_target_skips_when_not_declared() -> None:
    is_valid, error_message = validate_runtime_target(None)

    assert is_valid is True
    assert error_message is None


def test_validate_runtime_target_accepts_host_on_host() -> None:
    is_valid, error_message = validate_runtime_target(
        "host",
        RuntimeEnvironment(
            in_container=False,
            in_docker=False,
            in_kubernetes=False,
        ),
    )

    assert is_valid is True
    assert error_message is None


def test_validate_runtime_target_rejects_host_in_container() -> None:
    is_valid, error_message = validate_runtime_target(
        "host",
        RuntimeEnvironment(
            in_container=True,
            in_docker=True,
            in_kubernetes=False,
        ),
    )

    assert is_valid is False
    assert "\n" in error_message
    assert "Configuration error in .env" in error_message
    assert "LIGHTRAG_RUNTIME_TARGET=host" in error_message
    assert "This value from .env" in error_message
    assert "Docker" in error_message


def test_validate_runtime_target_accepts_compose_and_docker_in_container() -> None:
    runtime_environment = RuntimeEnvironment(
        in_container=True,
        in_docker=False,
        in_kubernetes=True,
    )

    for runtime_target in ("compose", "docker"):
        is_valid, error_message = validate_runtime_target(
            runtime_target,
            runtime_environment,
        )

        assert is_valid is True
        assert error_message is None


def test_validate_runtime_target_rejects_container_target_on_host() -> None:
    is_valid, error_message = validate_runtime_target(
        "docker",
        RuntimeEnvironment(
            in_container=False,
            in_docker=False,
            in_kubernetes=False,
        ),
    )

    assert is_valid is False
    assert "\n" in error_message
    assert "Configuration error in .env" in error_message
    assert "LIGHTRAG_RUNTIME_TARGET=docker" in error_message
    assert "This value from .env" in error_message
    assert "Docker or Kubernetes" in error_message


def test_validate_runtime_target_rejects_invalid_value() -> None:
    is_valid, error_message = validate_runtime_target(
        "invalid",
        RuntimeEnvironment(in_container=False, in_docker=False, in_kubernetes=False),
    )

    assert is_valid is False
    assert "\n" in error_message
    assert "Configuration error in .env" in error_message
    assert "must be 'host' or 'compose'" in error_message


def test_validate_runtime_target_from_env_file_uses_raw_env_value(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("LIGHTRAG_RUNTIME_TARGET=compose\n", encoding="utf-8")

    is_valid, error_message = validate_runtime_target_from_env_file(
        env_file,
        RuntimeEnvironment(
            in_container=True,
            in_docker=True,
            in_kubernetes=False,
        ),
    )

    assert is_valid is True
    assert error_message is None


def test_detect_runtime_environment_honors_an_explicitly_empty_environ(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit empty environ means no runtime hints, not the host environ."""
    import lightrag.api.runtime_validation as runtime_validation

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    monkeypatch.setattr(runtime_validation, "_read_cgroup_content", lambda: "")
    monkeypatch.setattr(runtime_validation.Path, "exists", lambda self: False)

    detected = runtime_validation.detect_runtime_environment({})

    assert detected.in_kubernetes is False
    assert detected.in_docker is False
    assert detected.in_container is False


def test_detect_runtime_environment_uses_host_environ_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lightrag.api.runtime_validation as runtime_validation

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    monkeypatch.setattr(runtime_validation, "_read_cgroup_content", lambda: "")
    monkeypatch.setattr(runtime_validation.Path, "exists", lambda self: False)

    assert runtime_validation.detect_runtime_environment().in_kubernetes is True


def test_detect_runtime_environment_reads_an_explicit_environ_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lightrag.api.runtime_validation as runtime_validation

    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(runtime_validation, "_read_cgroup_content", lambda: "")
    monkeypatch.setattr(runtime_validation.Path, "exists", lambda self: False)

    assert (
        runtime_validation.detect_runtime_environment(
            {"KUBERNETES_SERVICE_HOST": "10.0.0.1"}
        ).in_kubernetes
        is True
    )
