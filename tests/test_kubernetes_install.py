"""Check that the documented Kubernetes installers only forward a ready release."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.offline

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALLERS = REPO_ROOT / "k8s-deploy"
BASH = shutil.which("bash")
# The chart and installers follow the OpenAI default env.example ships.
DEFAULT_LLM_MODEL = next(
    line.partition("=")[2]
    for line in (REPO_ROOT / "env.example").read_text(encoding="utf-8").splitlines()
    if line.startswith("LLM_MODEL=")
)


def _stub_command(directory: Path, name: str, body: str) -> None:
    path = directory / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.skipif(os.name == "nt" or BASH is None, reason="POSIX Bash installers")
@pytest.mark.parametrize(
    ("script", "release"),
    [("install_lightrag.sh", "lightrag"), ("install_lightrag_dev.sh", "lightrag-dev")],
)
@pytest.mark.parametrize(
    ("kind", "helm_exit", "rollout_exit", "expected_exit", "expected_steps"),
    [
        pytest.param("Deployment", 17, 0, 17, ["helm"], id="helm-failed"),
        pytest.param("Unreadable", 0, 0, 19, ["helm"], id="manifest-failed"),
        pytest.param(
            "Deployment", 0, 23, 23, ["helm", "check-ready"], id="rollout-failed"
        ),
        pytest.param(
            "Deployment",
            0,
            0,
            0,
            ["helm", "check-ready", "port-forward"],
            id="ready",
        ),
        # workload.kind StatefulSet renders no Deployment to watch.
        pytest.param(
            "StatefulSet",
            0,
            0,
            0,
            ["helm", "check-ready", "port-forward"],
            id="statefulset-ready",
        ),
    ],
)
def test_installer_only_forwards_ready_release(
    tmp_path: Path,
    script: str,
    release: str,
    kind: str,
    helm_exit: int,
    rollout_exit: int,
    expected_exit: int,
    expected_steps: list[str],
) -> None:
    _stub_command(
        tmp_path,
        "helm",
        """
case "$*" in
    upgrade\\ *)
        printf '%s\\n' "$*" > "$HELM_ARGS"
        echo helm >> "$TRACE"
        exit "$HELM_EXIT"
        ;;
    "get manifest $RELEASE --namespace rag")
        printf 'kind: Service\\n---\\nkind: %s\\n' "$KIND"
        exit "$MANIFEST_EXIT" ;;
    *) echo "Unexpected helm arguments: $*" >&2; exit 98 ;;
esac
""",
    )
    # Production provisions databases first. Leave that separate flow offline.
    _stub_command(tmp_path, "bash", "exit 0\n")
    _stub_command(
        tmp_path,
        "kubectl",
        """
case "$*" in
    cluster-info|"get namespace rag"|wait\\ *pg-cluster*|exec\\ *) exit 0 ;;
    get\\ pods\\ *pg-cluster*) echo pod/pg-primary ;;
    get\\ secrets\\ *) printf '%s' ZmFrZS1wYXNzd29yZA== ;;
    "rollout status $EXPECTED_WORKLOAD/$RELEASE --timeout=300s -n rag")
        echo check-ready >> "$TRACE"
        exit "$ROLLOUT_EXIT" ;;
    "--namespace rag port-forward svc/$RELEASE 9621:9621")
        echo port-forward >> "$TRACE" ;;
    *) echo "Unexpected kubectl arguments: $*" >&2; exit 99 ;;
esac
""",
    )
    trace = tmp_path / "trace"
    helm_args = tmp_path / "helm-args"
    result = subprocess.run(
        [BASH, str(INSTALLERS / script)],
        env={
            "PATH": os.pathsep.join((str(tmp_path), os.defpath)),
            "OPENAI_API_BASE": "https://example.invalid",
            "OPENAI_API_KEY": "fake-key",
            "RELEASE": release,
            "KIND": kind,
            "MANIFEST_EXIT": "19" if kind == "Unreadable" else "0",
            "EXPECTED_WORKLOAD": kind.lower(),
            "HELM_EXIT": str(helm_exit),
            "ROLLOUT_EXIT": str(rollout_exit),
            "TRACE": str(trace),
            "HELM_ARGS": str(helm_args),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == expected_exit, (result.stdout, result.stderr)
    assert trace.read_text(encoding="utf-8").splitlines() == expected_steps
    upgrade_args = helm_args.read_text(encoding="utf-8")
    assert f"--set-string env.LLM_MODEL={DEFAULT_LLM_MODEL} " in upgrade_args
    assert "--set-string env.OPENAI_LLM_REASONING_EFFORT=low" in upgrade_args

    values = yaml.safe_load(
        (INSTALLERS / "lightrag" / "values.yaml").read_text(encoding="utf-8")
    )
    assert values["env"]["LLM_MODEL"] == DEFAULT_LLM_MODEL
    assert "OPENAI_LLM_REASONING_EFFORT" not in values["env"]
    assert (f"{release} pod is ready" in result.stdout) is (expected_exit == 0)
    assert ("You can visit LightRAG" in result.stdout) is (expected_exit == 0)
