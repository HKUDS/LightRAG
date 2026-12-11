"""The Docker image recipes must store the venv once and keep uv's cache out.

No CI job builds the images on a pull request (``docker-publish.yml`` and
``docker-build-lite.yml`` run on a release or by hand), so a recipe that
writes the venv into a second layer still builds and only shows up as a
doubled image size after it is published. These checks read the recipes and
pin the four rules that keep the final image at one copy of the venv:

1. Every builder ``uv sync`` runs with uv's cache, ``/root/.cache/uv``, on a
   cache mount, so the cache never lands in a layer.
2. Every ``uv run`` passes ``--no-sync``: a plain ``uv run`` re-syncs the
   project as an editable install over the ``--no-editable`` one.
3. The final stage neither syncs nor installs into the venv: the builder
   delivers it complete, and a write in the final stage stores every file of
   the venv again.
4. The final stage hands ``/app`` to ``lightrag`` with ``COPY --chown``, never
   with a recursive ``chown``, which also stores every file again.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.offline

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPES = ["Dockerfile", "Dockerfile.lite"]


def _stages(recipe: str) -> list[list[str]]:
    """Return the recipe's instructions grouped by stage, continuations joined."""
    text = (REPO_ROOT / recipe).read_text(encoding="utf-8")
    instructions: list[str] = []
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if current and line.startswith("#"):
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        instructions.append(current + line)
        current = ""
    stages: list[list[str]] = []
    for instruction in instructions:
        if instruction.upper().startswith("FROM "):
            stages.append([])
        if stages:
            stages[-1].append(instruction)
    return stages


@pytest.mark.parametrize("recipe", RECIPES)
def test_final_stage_stores_the_venv_once(recipe: str) -> None:
    stages = _stages(recipe)
    builder = next(s for s in stages if re.search(r"\bAS builder\b", s[0]))
    final = stages[-1]

    syncs = [i for i in builder if "uv sync" in i]
    assert syncs, "builder stage runs no uv sync; the recipe changed shape"
    for instruction in syncs:
        assert "--mount=type=cache,target=/root/.cache/uv" in instruction, instruction

    uv_runs = [i for s in stages for i in s if re.search(r"\buv run\b", i)]
    for instruction in uv_runs:
        assert re.search(r"\buv run --no-sync\b", instruction), instruction

    venv_writes = [
        i
        for i in final
        if i.startswith("RUN ")
        and re.search(r"\buv (sync|pip)\b|ensurepip|pip install", i)
    ]
    assert venv_writes == []

    recursive_chowns = [
        i for i in final if i.startswith("RUN ") and re.search(r"\bchown -R\b", i)
    ]
    assert recursive_chowns == []
    venv_copies = [i for i in final if i.startswith("COPY ") and "/app/.venv" in i]
    assert venv_copies and all("--chown=lightrag:lightrag" in i for i in venv_copies)


@pytest.mark.parametrize("recipe", RECIPES)
def test_builder_installs_the_observability_extra(recipe: str) -> None:
    """The published images must ship the optional Langfuse client.

    Langfuse is enabled only when both keys are set and its client is
    importable, so an image without the extra silently leaves tracing off.
    Every builder ``uv sync`` must install it, or the second sync drops it.
    """
    stages = _stages(recipe)
    builder = next(s for s in stages if re.search(r"\bAS builder\b", s[0]))

    syncs = [i for i in builder if "uv sync" in i]
    assert syncs, "builder stage runs no uv sync; the recipe changed shape"
    for instruction in syncs:
        assert "--extra observability" in instruction, instruction
