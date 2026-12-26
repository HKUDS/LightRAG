"""Offline tests for knowledge graph extraction quality scoring."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from lightrag.evaluation import extraction_quality as eq

pytestmark = pytest.mark.offline

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HEADER = {
    "type": "header",
    "format": "lightrag-graph",
    "version": 1,
    "graph_storage": "NetworkXStorage",
    "workspace": "test",
    "exported_at": "2026-12-23T00:00:00+00:00",
}


def _node(
    node_id: str,
    *,
    entity_type: str | None = None,
    file_path: str | None = None,
) -> dict[str, Any]:
    props: dict[str, Any] = {"entity_id": node_id}
    if entity_type is not None:
        props["entity_type"] = entity_type
    if file_path is not None:
        props["file_path"] = file_path
    return {"type": "node", "id": node_id, "properties": props}


def _edge(
    source: str,
    target: str,
    *,
    file_path: str | None = None,
) -> dict[str, Any]:
    props: dict[str, Any] = {"weight": 1.0}
    if file_path is not None:
        props["file_path"] = file_path
    return {"type": "edge", "source": source, "target": target, "properties": props}


def _write_graph(path: Path, records: list[dict[str, Any]]) -> Path:
    lines = [json.dumps(_HEADER, ensure_ascii=False)]
    lines.extend(json.dumps(rec, ensure_ascii=False) for rec in records)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_gold(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("raw", "mode", "expected"),
    [
        pytest.param("ＲＡＧ  System", "normalized", "rag system", id="nfkc-case-ws"),
        pytest.param(
            "Jean\u2013Paul\u2014Sartre\u2212II",
            "normalized",
            "jean-paul-sartre-ii",
            id="unicode-dashes",
        ),
        pytest.param(
            "O\u2019Brien\u2018s", "normalized", "o'brien's", id="apostrophes"
        ),
        pytest.param(
            "\u201c'LightRAG'\u201d",
            "normalized",
            "lightrag",
            id="quotes-stripped",
        ),
        pytest.param(
            "  \u201cJean\u2013Paul\u201d  ",
            "exact",
            "  \u201cJean\u2013Paul\u201d  ",
            id="exact-preserves-raw",
        ),
    ],
)
def test_normalize_name_modes(raw: str, mode: str, expected: str):
    assert eq.normalize_name(raw, mode=mode) == expected


def test_score_entities_duplicates_types_relations_and_near_misses(tmp_path: Path):
    gold_path = _write_gold(
        tmp_path / "gold.json",
        {
            "entities": [
                {
                    "name": "Joseph Joffre",
                    "type": "person",
                    "aliases": ["General Joffre"],
                },
                {"name": "France", "type": "location"},
                {"name": "Marne River", "type": "location"},
                {"name": "Sixth Army"},  # untyped: excluded from type accuracy denom
                {
                    "name": "Ferdinand Foch",
                    "type": "person",
                    "aliases": ["Marshal Foch"],
                },
            ],
            "relations": [
                {"source": "General Joffre", "target": "France"},
                ["France", "Marne River"],
                {"source": "Joseph Joffre", "target": "Sixth Army"},
                {"source": "Ferdinand Foch", "target": "France"},
            ],
        },
    )
    # 7 extracted nodes:
    # - "JOSEPH JOFFRE" & "General Joffre" -> Joseph Joffre (1 TP + 1 duplicate)
    # - "“France”" -> France (1 TP, wrong type -> mismatch)
    # - "Marne   River" -> Marne River (1 TP, right type)
    # - "Sixth Army" -> untyped in gold (excluded from type accuracy denominator)
    # - "Ferdinand Foc" -> spurious near miss for Ferdinand Foch
    # - "Unrelated Corp" -> spurious
    graph_path = _write_graph(
        tmp_path / "graph.jsonl",
        [
            _node("JOSEPH JOFFRE", entity_type="Person"),
            _node("General Joffre", entity_type="PERSON"),
            _node("\u201cFrance\u201d", entity_type="organization"),
            _node("Marne   River", entity_type="location"),
            _node("Sixth Army", entity_type="organization"),
            _node("Ferdinand Foc", entity_type="person"),
            _node("Unrelated Corp", entity_type="organization"),
            # Edge via duplicate node & reversed order -> matches (Joseph Joffre, France)
            _edge("\u201cFrance\u201d", "General Joffre"),
            # Bidirectional duplicate edge -> deduplicated to same match
            _edge("General Joffre", "\u201cFrance\u201d"),
            # Matches (France, Marne River)
            _edge("Marne   River", "\u201cFrance\u201d"),
            # Edge between duplicate nodes of same gold entity -> spurious
            _edge("JOSEPH JOFFRE", "General Joffre"),
            # Spurious edge involving spurious node
            _edge("Unrelated Corp", "\u201cFrance\u201d"),
        ],
    )

    report = eq.evaluate_runs(gold_path, [graph_path])
    (run,) = report["runs"]

    # Entities: matched=4/5 (R=0.8), extracted=7 (P=4/7), duplicates=1, spurious=2
    ent = run["entities"]
    assert ent["matched"] == 4
    assert ent["gold"] == 5
    assert ent["extracted"] == 7
    assert ent["duplicate_nodes"] == 1
    assert ent["duplicate_groups"] == 1
    assert ent["spurious"] == 2
    assert ent["missed"] == 1
    assert ent["precision"] == pytest.approx(4 / 7, abs=1e-6)
    assert ent["recall"] == pytest.approx(4 / 5, abs=1e-6)
    assert ent["f1"] == pytest.approx(2 * (4 / 7) * 0.8 / ((4 / 7) + 0.8), abs=1e-6)

    # Type accuracy: 3 matched entities carry a gold type (Joseph Joffre, France, Marne River);
    # Joseph Joffre (both duplicate nodes match "person") and Marne River are right; France is wrong.
    assert ent["type_evaluated"] == 3
    assert ent["type_correct"] == 2
    assert ent["type_accuracy"] == pytest.approx(2 / 3, abs=1e-6)

    # Relations: matched=2/4 (R=0.5), extracted=4 (2 matched + 2 spurious, P=0.5)
    rel = run["relations"]
    assert rel["matched"] == 2
    assert rel["gold"] == 4
    assert rel["extracted"] == 4
    assert rel["precision"] == pytest.approx(0.5, abs=1e-6)
    assert rel["recall"] == pytest.approx(0.5, abs=1e-6)
    assert rel["f1"] == pytest.approx(0.5, abs=1e-6)

    diag = run["diagnostics"]
    assert diag["duplicate_groups"] == [
        {
            "gold": "Joseph Joffre",
            "nodes": ["JOSEPH JOFFRE", "General Joffre"],
            "extra_count": 1,
        }
    ]
    assert diag["missed_entities"] == ["Ferdinand Foch"]
    assert diag["spurious_entities"] == ["Ferdinand Foc", "Unrelated Corp"]
    assert diag["type_mismatches"] == [
        {
            "gold": "France",
            "expected_type": "location",
            "actual_types": ["organization"],
            "nodes": [{"id": "\u201cFrance\u201d", "type": "organization"}],
        }
    ]
    assert diag["near_misses"] == [
        {
            "gold": "Ferdinand Foch",
            "candidate": "Ferdinand Foc",
            "similarity": pytest.approx(0.963, abs=1e-4),
        }
    ]
    assert diag["missed_relations"] == [
        ["Ferdinand Foch", "France"],
        ["Joseph Joffre", "Sixth Army"],
    ]
    assert len(diag["spurious_relations"]) == 2


def test_match_exact_disables_normalization_and_reports_near_misses(tmp_path: Path):
    gold_path = _write_gold(
        tmp_path / "gold.json",
        {
            "entities": [
                {"name": "Jean-Paul", "type": "person"},
                {"name": "Joffre", "type": "person"},
            ],
            "relations": [],
        },
    )
    graph_path = _write_graph(
        tmp_path / "graph.jsonl",
        [
            _node("Jean\u2013Paul", entity_type="person"),  # en-dash fails exact
            _node("Joffre", entity_type="Person"),  # capital P fails exact type
            _node("Jofre", entity_type="person"),  # spelling near miss
        ],
    )

    report = eq.evaluate_runs(gold_path, [graph_path], match_mode="exact")
    (run,) = report["runs"]

    assert run["entities"]["matched"] == 1
    assert run["entities"]["type_accuracy"] == 0.0
    assert run["diagnostics"]["missed_entities"] == ["Jean-Paul"]
    assert run["diagnostics"]["spurious_entities"] == ["Jean\u2013Paul", "Jofre"]
    assert run["diagnostics"]["near_misses"] == [
        {"gold": "Jean-Paul", "candidate": "Jean\u2013Paul", "similarity": 1.0}
    ]

    # Verify spelling near miss ("Jofre" vs "Joffre") in normalized mode when Joffre is missed
    graph_typo = _write_graph(
        tmp_path / "typo.jsonl",
        [
            _node("Jean\u2013Paul", entity_type="person"),
            _node("Jofre", entity_type="person"),
        ],
    )
    typo_run = eq.evaluate_runs(gold_path, [graph_typo], match_mode="normalized")[
        "runs"
    ][0]
    assert typo_run["entities"]["matched"] == 1
    assert typo_run["diagnostics"]["near_misses"] == [
        {
            "gold": "Joffre",
            "candidate": "Jofre",
            "similarity": pytest.approx(10 / 11, abs=1e-4),
        }
    ]


@pytest.mark.parametrize(
    ("gold_files", "cli_files", "expected_matched", "expected_rel_matched"),
    [
        pytest.param(["doc1.txt"], None, 2, 1, id="gold-files-basename"),
        pytest.param(
            ["doc1.txt"],
            ["reports/doc2.txt"],
            1,
            0,
            id="cli-overrides-gold-files",
        ),
        pytest.param(None, None, 3, 1, id="unscoped-whole-graph"),
    ],
)
def test_document_scope_filtering(
    tmp_path: Path,
    gold_files: list[str] | None,
    cli_files: list[str] | None,
    expected_matched: int,
    expected_rel_matched: int,
):
    gold_payload: dict[str, Any] = {
        "entities": ["Alpha", "Beta", "Gamma"],
        "relations": [["Alpha", "Beta"]],
    }
    if gold_files is not None:
        gold_payload["files"] = gold_files
    gold_path = _write_gold(tmp_path / "gold.json", gold_payload)

    graph_path = _write_graph(
        tmp_path / "graph.jsonl",
        [
            _node(
                "Alpha",
                file_path="inputs\\sub\\doc1.txt<SEP>...more...(KEEP Old)",
            ),
            _node("Beta", file_path="inputs/doc1.txt<SEP>unknown_source"),
            _node("Gamma", file_path="archive/reports/doc2.txt"),
            # Similar suffix filename must NOT match bare "doc1.txt"
            _node("Noise", file_path="inputs/other_doc1.txt"),
            # Edge without file_path falls back to checking both endpoints in scope
            _edge("Alpha", "Beta"),
        ],
    )

    report = eq.evaluate_runs(gold_path, [graph_path], files=cli_files)
    (run,) = report["runs"]
    assert run["entities"]["matched"] == expected_matched
    assert run["relations"]["matched"] == expected_rel_matched
    if cli_files is not None or gold_files is not None:
        assert "Noise" not in run["diagnostics"]["spurious_entities"]


def test_ab_comparison_deltas_regressions_and_improvements(tmp_path: Path):
    gold_path = _write_gold(
        tmp_path / "gold.json",
        {
            "entities": [
                {"name": "Alpha", "type": "person"},
                {"name": "Beta", "type": "location"},
                {"name": "Gamma", "type": "org"},
                {"name": "Delta", "type": "person"},
                {"name": "Epsilon", "type": "location"},
                {"name": "Zeta", "type": "org"},
            ],
            "relations": [
                ["Alpha", "Beta"],
                ["Beta", "Gamma"],
                ["Delta", "Epsilon"],
                ["Epsilon", "Zeta"],
            ],
        },
    )
    # Baseline: matches Alpha (dup), Beta (right type), Gamma (wrong type), Delta (right type).
    # Misses Epsilon, Zeta. Matches rels: Alpha-Beta, Beta-Gamma.
    # Also has a dup on Delta? No: dup on Alpha (resolved in candidate) and dup on Beta?
    # Keep Zeta missed in baseline, gained in candidate; Delta matched in baseline, missed in candidate.
    baseline_path = _write_graph(
        tmp_path / "base.jsonl",
        [
            _node("Alpha", entity_type="person"),
            _node("alpha", entity_type="person"),  # dup resolved in candidate
            _node("Beta", entity_type="location"),  # type breaks in candidate
            _node("Gamma", entity_type="person"),  # wrong type, fixed in candidate
            _node("Delta", entity_type="person"),  # missed in candidate
            _node(
                "delta", entity_type="person"
            ),  # dup in baseline, whole entity lost in candidate!
            _edge("Alpha", "Beta"),
            _edge("Beta", "Gamma"),
        ],
    )
    # Candidate: overall higher entity F1 (5/6 recall vs 4/6), higher relation F1 (3/4 vs 2/4),
    # yet hides 4 distinct regressions:
    # - missed entity: Delta (and its baseline dup must NOT count as resolved_duplicate_groups!)
    # - broken entity type: Beta (location -> org)
    # - missed relation: Alpha -- Beta
    # - new duplicate group: Gamma -> [Gamma, GAMMA]
    candidate_path = _write_graph(
        tmp_path / "cand.jsonl",
        [
            _node("Alpha", entity_type="person"),
            _node("Beta", entity_type="org"),
            _node("Gamma", entity_type="org"),
            _node("GAMMA", entity_type="org"),
            _node("Epsilon", entity_type="location"),
            _node("Zeta", entity_type="org"),
            _edge("Beta", "Gamma"),
            _edge("Epsilon", "Zeta"),
            # Note: Alpha--Beta was removed (regression)
        ],
    )

    report = eq.evaluate_runs(
        gold_path,
        [f"baseline={baseline_path}", f"candidate={candidate_path}"],
    )
    base_run, cand_run = report["runs"]
    assert base_run["label"] == "baseline"
    assert "comparison_vs_baseline" not in base_run

    comp = cand_run["comparison_vs_baseline"]
    assert comp["baseline"] == "baseline"
    # Aggregate entity F1 improved despite hidden regressions
    assert comp["deltas"]["entities"]["f1"] > 0
    assert comp["deltas"]["entities"]["duplicate_nodes"] == -1

    reg = comp["regressions"]
    assert reg["missed_entities"] == ["Delta"]
    assert reg["broken_entity_types"] == [
        {
            "gold": "Beta",
            "expected_type": "location",
            "candidate_types": ["org"],
            "candidate_nodes": [{"id": "Beta", "type": "org"}],
        }
    ]
    assert reg["missed_relations"] == [["Alpha", "Beta"]]
    assert reg["new_duplicate_groups"] == [
        {"gold": "Gamma", "nodes": ["Gamma", "GAMMA"]}
    ]
    assert reg["count"] == 4

    imp = comp["improvements"]
    assert imp["gained_entities"] == ["Epsilon", "Zeta"]
    assert imp["fixed_entity_types"] == [
        {"gold": "Gamma", "expected_type": "org", "baseline_types": ["person"]}
    ]
    assert imp["gained_relations"] == [["Epsilon", "Zeta"]]
    # Delta was lost completely, so only Alpha counts as a resolved duplicate group.
    assert imp["resolved_duplicate_groups"] == [
        {
            "gold": "Alpha",
            "baseline_nodes": ["Alpha", "alpha"],
            "candidate_nodes": ["Alpha"],
        }
    ]
    assert imp["count"] == 5

    text = eq.format_text_report(report)
    assert "Regressions (4):" in text
    assert "missed entity: Delta" in text
    assert "broken entity type: Beta" in text
    assert "missed relation: Alpha -- Beta" in text
    assert "new duplicate group: Gamma -> Gamma, GAMMA" in text
    assert "Improvements (5):" in text


@pytest.mark.parametrize(
    ("extra_args", "expected_exit", "check_stream"),
    [
        pytest.param(
            ["--min", "entities.f1=0.6", "--json"],
            0,
            "json_pass",
            id="pass-json",
        ),
        pytest.param(
            ["--min", "entities.f1=0.95"],
            1,
            "text_fail",
            id="gate-below-threshold",
        ),
        pytest.param(
            ["--min", "entities.type_accuracy=0.5"],
            1,
            "type_unavailable",
            id="gate-type-accuracy-unavailable",
        ),
        pytest.param(
            ["--min", "entities.bogus=0.5"],
            2,
            "err",
            id="unknown-gate-metric",
        ),
        pytest.param(
            ["--min", "entities.f1=1.5"],
            2,
            "err",
            id="gate-out-of-range",
        ),
        pytest.param(
            ["--match", "fuzzy"],
            2,
            "argparse_err",
            id="invalid-match-choice",
        ),
        pytest.param(
            ["same=dup.jsonl", "same=dup2.jsonl"],
            2,
            "err",
            id="duplicate-graph-label",
        ),
    ],
)
def test_cli_exit_codes_and_output_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_exit: int,
    check_stream: str,
):
    gold_path = _write_gold(
        tmp_path / "gold.json",
        {"entities": ["Alpha", "Beta"], "relations": []},
    )
    # P=1.0, R=0.5, F1=2/3 (0.6667); untyped gold makes type_accuracy unavailable.
    graph_path = _write_graph(tmp_path / "graph.jsonl", [_node("Alpha")])

    if extra_args and extra_args[0].startswith("same="):
        argv = ["--gold", str(gold_path), f"same={graph_path}", f"same={graph_path}"]
    else:
        argv = ["--gold", str(gold_path), str(graph_path), *extra_args]
    code = eq.main(argv)
    captured = capsys.readouterr()

    assert code == expected_exit
    if check_stream == "json_pass":
        payload = json.loads(captured.out)
        assert payload["passed"] is True
        assert payload["runs"][0]["entities"]["f1"] == pytest.approx(2 / 3, abs=1e-6)
        assert captured.err == ""
    elif check_stream == "text_fail":
        assert "Gate failures:" in captured.out
        assert "entities.f1" in captured.out
    elif check_stream == "type_unavailable":
        assert "metric_unavailable" in captured.out
    elif check_stream == "err":
        assert "Extraction quality evaluation failed:" in captured.err
        assert captured.out == ""
    elif check_stream == "argparse_err":
        assert captured.err != ""
        assert captured.out == ""


@pytest.mark.parametrize(
    ("kind", "content", "error_match"),
    [
        pytest.param("gold", "[]", "must be a JSON object", id="gold-not-object"),
        pytest.param(
            "gold", "{}", "must contain an 'entities' list", id="gold-no-entities"
        ),
        pytest.param(
            "gold",
            json.dumps({"entities": ["A"], "files": []}),
            "'files' must be a non-empty list",
            id="gold-empty-files",
        ),
        pytest.param(
            "gold",
            json.dumps({"entities": ["Alice", "alice"]}),
            "collides with",
            id="gold-normalized-collision",
        ),
        pytest.param(
            "gold",
            json.dumps(
                {
                    "entities": [
                        {"name": "Alice", "aliases": ["Al"]},
                        {"name": "Albert", "aliases": ["al"]},
                    ]
                }
            ),
            "alias 'al' of gold entity 'Albert' collides",
            id="gold-alias-collision",
        ),
        pytest.param(
            "gold",
            json.dumps({"entities": ["Alice"], "relations": [["Alice", "Bob"]]}),
            "does not match any gold entity",
            id="gold-unknown-relation-endpoint",
        ),
        pytest.param(
            "gold",
            json.dumps(
                {
                    "entities": [{"name": "Alice", "aliases": ["Al"]}],
                    "relations": [["Alice", "Al"]],
                }
            ),
            "self-loop",
            id="gold-self-loop-relation",
        ),
        pytest.param(
            "gold",
            json.dumps(
                {
                    "entities": ["Alice", "Bob"],
                    "relations": [["Alice", "Bob"], ["Bob", "Alice"]],
                }
            ),
            "duplicate undirected gold relation",
            id="gold-duplicate-relation",
        ),
        pytest.param(
            "gold",
            '{"entities": ["Alice"], "extra": NaN}',
            "not valid JSON",
            id="gold-non-finite-nan",
        ),
        pytest.param("graph", "", "empty graph file", id="graph-empty"),
        pytest.param(
            "graph",
            json.dumps(_node("Alice")) + "\n",
            "first record must be a header",
            id="graph-missing-header",
        ),
        pytest.param(
            "graph",
            json.dumps({**_HEADER, "version": 99}) + "\n",
            "unsupported version",
            id="graph-bad-version",
        ),
        pytest.param(
            "graph",
            json.dumps(_HEADER) + "\n" + json.dumps(_HEADER) + "\n",
            "unexpected second header",
            id="graph-second-header",
        ),
        pytest.param(
            "graph",
            json.dumps(_HEADER) + "\n" + json.dumps({"type": "mystery"}) + "\n",
            "unknown record type",
            id="graph-unknown-record",
        ),
        pytest.param(
            "graph",
            json.dumps(_HEADER)
            + "\n"
            + json.dumps({"type": "node", "id": "  "})
            + "\n",
            "node id must be a non-empty string",
            id="graph-blank-node-id",
        ),
        pytest.param(
            "graph",
            b"\xff\xfe bad utf8",
            "not valid UTF-8",
            id="graph-invalid-utf8",
        ),
    ],
)
def test_invalid_gold_and_graph_inputs_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    content: str | bytes,
    error_match: str,
):
    gold_path = _write_gold(tmp_path / "gold.json", {"entities": ["Alice"]})
    graph_path = _write_graph(tmp_path / "graph.jsonl", [_node("Alice")])

    target = gold_path if kind == "gold" else graph_path
    if isinstance(content, bytes):
        target.write_bytes(content)
    else:
        target.write_text(content, encoding="utf-8")

    code = eq.main(["--gold", str(gold_path), str(graph_path)])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert error_match in captured.err


def test_python_m_cli_entrypoint(tmp_path: Path):
    gold_path = _write_gold(
        tmp_path / "gold.json",
        {"entities": ["Alice", "Bob"], "relations": [["Alice", "Bob"]]},
    )
    graph_path = _write_graph(
        tmp_path / "graph.jsonl",
        [_node("Alice"), _node("Bob"), _edge("Bob", "Alice")],
    )
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "lightrag.evaluation.extraction_quality",
            "--gold",
            str(gold_path),
            str(graph_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(_REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["runs"][0]["entities"]["f1"] == 1.0
    assert payload["runs"][0]["relations"]["f1"] == 1.0
