"""Check that the documented Kubernetes installers only forward a ready release."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.offline

INSTALLERS = Path(__file__).resolve().parents[1] / "k8s-deploy"
BASH = shutil.which("bash")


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
    ("helm_exit", "rollout_exit", "expected_exit", "expected_steps"),
    [
        pytest.param(17, 0, 17, ["helm"], id="helm-failed"),
        pytest.param(0, 23, 23, ["helm", "check-ready"], id="rollout-failed"),
        pytest.param(0, 0, 0, ["helm", "check-ready", "port-forward"], id="ready"),
    ],
)
def test_installer_only_forwards_ready_release(
    tmp_path: Path,
    script: str,
    release: str,
    helm_exit: int,
    rollout_exit: int,
    expected_exit: int,
    expected_steps: list[str],
) -> None:
    _stub_command(tmp_path, "helm", 'echo helm >> "$TRACE"\nexit "$HELM_EXIT"\n')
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
    "wait --for=condition=ready pod -l app.kubernetes.io/instance=$RELEASE "*)
        # An old Ready pod can still match the label while the rollout fails.
        echo check-ready >> "$TRACE"
        exit 0 ;;
    "rollout status deployment/$RELEASE --timeout=300s -n rag")
        echo check-ready >> "$TRACE"
        exit "$ROLLOUT_EXIT" ;;
    "--namespace rag port-forward svc/$RELEASE 9621:9621")
        echo port-forward >> "$TRACE" ;;
    *) echo "Unexpected kubectl arguments: $*" >&2; exit 99 ;;
esac
""",
    )
    trace = tmp_path / "trace"
    result = subprocess.run(
        [BASH, str(INSTALLERS / script)],
        env={
            "PATH": os.pathsep.join((str(tmp_path), os.defpath)),
            "OPENAI_API_BASE": "https://example.invalid",
            "OPENAI_API_KEY": "fake-key",
            "RELEASE": release,
            "HELM_EXIT": str(helm_exit),
            "ROLLOUT_EXIT": str(rollout_exit),
            "TRACE": str(trace),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == expected_exit, (result.stdout, result.stderr)
    assert trace.read_text(encoding="utf-8").splitlines() == expected_steps
    assert (f"{release} pod is ready" in result.stdout) is (expected_exit == 0)
    assert ("You can visit LightRAG" in result.stdout) is (expected_exit == 0)
