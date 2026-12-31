"""Paired comparison of exported RAGAS evaluation runs.

The comparator reads only the JSON files ``eval_rag_quality.py`` writes, so
these tests build those files directly. Unlike the RAGAS tests in this
directory, nothing here needs the optional evaluation stack.
"""

import json
import math

import pytest

from lightrag.evaluation import compare_eval_runs as module

pytestmark = pytest.mark.offline

_METRICS = (
    "faithfulness",
    "answer_relevance",
    "context_recall",
    "context_precision",
)


def record(
    question,
    *,
    case_id=None,
    ragas_score=0.9,
    failed=False,
    **metrics,
):
    """Build one exported result entry, with content the summary must not copy."""
    entry = {
        "question": question,
        "answer": "SECRET ANSWER",
        "ground_truth": "SECRET GROUND TRUTH",
        "contexts": ["SECRET RETRIEVED CONTENT"],
        "metrics": {},
        "ragas_score": 0,
        "timestamp": "2026-01-01T00:00:00",
    }
    if case_id is not None:
        entry["case_id"] = case_id
    if failed:
        entry["error"] = "SECRET ERROR"
        return entry

    entry["metrics"] = {name: metrics.get(name, 0.9) for name in _METRICS}
    entry["ragas_score"] = ragas_score
    return entry


def write_run(tmp_path, name, records):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"results": records}), encoding="utf-8")
    return path


def compare(tmp_path, baseline, candidate, **kwargs):
    return module.compare_eval_runs(
        write_run(tmp_path, "baseline", baseline),
        write_run(tmp_path, "candidate", candidate),
        **kwargs,
    )


@pytest.mark.parametrize(
    "candidate_has_ids", [False, True], ids=["legacy", "mixed-versions"]
)
def test_reordered_cases_are_paired_by_question(tmp_path, candidate_has_ids):
    baseline = [
        record("First?", context_recall=0.9),
        record("Second?", context_recall=0.6),
    ]
    candidate = [
        record(
            "Second?",
            case_id="second" if candidate_has_ids else None,
            context_recall=0.8,
        ),
        record(
            "First?", case_id="first" if candidate_has_ids else None, context_recall=0.5
        ),
    ]

    summary = compare(tmp_path, baseline, candidate)

    assert summary["identity"] == "question"
    assert summary["paired_cases"] == 2
    recall = summary["metrics"]["context_recall"]
    assert recall["paired_cases"] == 2
    assert recall["baseline_mean"] == pytest.approx(0.75)
    assert recall["candidate_mean"] == pytest.approx(0.65)
    assert recall["delta"] == pytest.approx(-0.1)

    by_case = {case["case"]: case for case in summary["cases"]}
    assert by_case["First?"]["metrics"]["context_recall"] == pytest.approx(
        {"baseline": 0.9, "candidate": 0.5, "delta": -0.4}
    )
    assert by_case["Second?"]["metrics"]["context_recall"] == pytest.approx(
        {"baseline": 0.6, "candidate": 0.8, "delta": 0.2}
    )


def test_stable_case_ids_disambiguate_duplicate_questions(tmp_path):
    baseline = [
        record("Repeated?", case_id="a", context_recall=0.9),
        record("Repeated?", case_id="b", context_recall=0.6),
    ]
    candidate = [
        record("Repeated?", case_id="b", context_recall=0.8),
        record("Repeated?", case_id="a", context_recall=0.5),
    ]

    summary = compare(tmp_path, baseline, candidate)

    assert summary["identity"] == "case_id"
    assert summary["paired_cases"] == 2
    by_case = {case["case"]: case for case in summary["cases"]}
    assert by_case["a"]["metrics"]["context_recall"]["delta"] == pytest.approx(-0.4)
    assert by_case["b"]["metrics"]["context_recall"]["delta"] == pytest.approx(0.2)


@pytest.mark.parametrize("unscored", [None, math.nan], ids=["null", "nan"])
def test_unscored_metric_stays_out_of_the_paired_mean(tmp_path, unscored):
    baseline = [record("q", faithfulness=unscored, context_recall=0.9)]
    candidate = [record("q", ragas_score=0.825, faithfulness=0.7, context_recall=0.8)]

    summary = compare(tmp_path, baseline, candidate, max_decline={"faithfulness": 0.1})

    faithfulness = summary["metrics"]["faithfulness"]
    assert faithfulness["paired_cases"] == 0
    assert faithfulness["baseline_mean"] is None
    assert faithfulness["candidate_mean"] is None
    assert faithfulness["delta"] is None
    assert summary["metrics"]["context_recall"]["paired_cases"] == 1

    (case,) = summary["cases"]
    assert case["metrics"]["faithfulness"] == {
        "baseline": None,
        "candidate": 0.7,
        "delta": None,
    }
    # Without faithfulness, the candidate's score is (0.9 + 0.8 + 0.9) / 3.
    assert case["metrics"]["ragas_score"] == {
        "baseline": 0.9,
        "candidate": 0.866667,
        "delta": -0.033333,
    }
    # A configured metric with nothing paired cannot be judged, so it fails.
    assert summary["passed"] is False
    assert [v["kind"] for v in summary["violations"]] == ["insufficient_paired_data"]


def test_mismatched_case_sets_are_rejected_by_default_and_reportable(tmp_path):
    baseline = [record("Kept?"), record("Lost?")]
    candidate = [record("Kept?"), record("New?")]

    with pytest.raises(module.EvaluationComparisonError, match="case sets differ"):
        compare(tmp_path, baseline, candidate)

    summary = compare(tmp_path, baseline, candidate, allow_case_mismatch=True)
    assert summary["paired_cases"] == 1
    assert summary["excluded"]["baseline_only"] == ["Lost?"]
    assert summary["excluded"]["candidate_only"] == ["New?"]


def test_success_failure_transitions_are_reported(tmp_path):
    baseline = [
        record("Fails?"),
        record("Recovers?", failed=True),
        record("Stays?"),
    ]
    candidate = [
        record("Fails?", failed=True),
        record("Recovers?"),
        record("Stays?"),
    ]

    # The recovered case offsets the newly failed one: no net increase.
    summary = compare(tmp_path, baseline, candidate, max_new_failures=0)

    assert summary["passed"] is True
    transitions = summary["transitions"]
    assert transitions["success_to_failure"] == ["Fails?"]
    assert transitions["failure_to_success"] == ["Recovers?"]
    assert transitions["success_to_success"] == ["Stays?"]
    assert transitions["failure_to_failure"] == []
    assert transitions["counts"] == {
        "success_to_failure": 1,
        "failure_to_success": 1,
        "success_to_success": 1,
        "failure_to_failure": 0,
    }
    # A failed case has no scored metrics, so it is not paired into the
    # metric averages as a synthetic 0.
    assert summary["metrics"]["ragas_score"]["paired_cases"] == 1

    # The summary names cases but copies no answer, ground truth, retrieved
    # content or error text, from either a successful or a failed result.
    serialized = json.dumps(summary)
    for content in (
        "SECRET ANSWER",
        "SECRET GROUND TRUTH",
        "SECRET RETRIEVED CONTENT",
        "SECRET ERROR",
    ):
        assert content not in serialized


def test_configured_metric_decline_fails_the_comparison(tmp_path):
    baseline = [
        record("A", context_recall=0.9),
        record("B", context_recall=0.8),
    ]
    candidate = [
        record("A", context_recall=0.7),
        record("B", context_recall=0.6),
    ]

    summary = compare(
        tmp_path, baseline, candidate, max_decline={"context_recall": 0.1}
    )

    assert summary["passed"] is False
    (violation,) = summary["violations"]
    assert violation["kind"] == "metric_decline"
    assert violation["metric"] == "context_recall"
    assert violation["decline"] == pytest.approx(0.2)
    assert violation["allowed_decline"] == 0.1


@pytest.mark.parametrize(
    "baseline_metrics, candidate_metrics, allowed, violations",
    [
        # Every metric falls by 0.1; the stored scores only fall from 0.8 to 0.75.
        pytest.param(
            [(0.9, 0.9, 0.9, 0.5), (0.9, 0.9, 0.9, 0.5)],
            [(0.8, 0.8, 0.8, 0.4), (0.8, 0.8, 0.8, None)],
            0.05,
            ["metric_decline"],
            id="worse",
        ),
        # Nothing changes; the stored scores fall from 0.85 to 0.8.
        pytest.param(
            [(0.9, 0.9, 0.9, 0.5), (0.9, 0.9, 0.9, None)],
            [(0.9, 0.9, 0.9, 0.5), (0.9, 0.9, 0.9, 0.5)],
            0.04,
            [],
            id="unchanged",
        ),
        pytest.param(
            [(0.9, 0.9, None, None)],
            [(None, None, 0.9, 0.9)],
            0.05,
            ["insufficient_paired_data"],
            id="no-shared-metric",
        ),
    ],
)
def test_ragas_score_gate_compares_the_metrics_both_runs_scored(
    tmp_path, baseline_metrics, candidate_metrics, allowed, violations
):
    def run(cases):
        records = []
        for index, values in enumerate(cases):
            scored = [value for value in values if value is not None]
            records.append(
                record(
                    f"q{index}",
                    ragas_score=round(sum(scored) / len(scored), 4),
                    **dict(zip(_METRICS, values)),
                )
            )
        return records

    summary = compare(
        tmp_path,
        run(baseline_metrics),
        run(candidate_metrics),
        max_decline={"ragas_score": allowed},
    )

    assert [v["kind"] for v in summary["violations"]] == violations


def test_decline_within_the_configured_tolerance_passes(tmp_path):
    baseline = [record("A", faithfulness=0.8)]
    candidate = [record("A", faithfulness=0.7)]

    summary = compare(tmp_path, baseline, candidate, max_decline={"faithfulness": 0.1})

    assert summary["passed"] is True
    assert summary["violations"] == []


def test_failure_increase_fails_the_comparison(tmp_path):
    baseline = [record("A"), record("B")]
    candidate = [record("A", failed=True), record("B")]

    failed = compare(tmp_path, baseline, candidate, max_new_failures=0)
    assert failed["passed"] is False
    assert failed["violations"][0]["kind"] == "failure_increase"
    assert failed["violations"][0]["increase"] == 1

    allowed = compare(tmp_path, baseline, candidate, max_new_failures=1)
    assert allowed["passed"] is True


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        pytest.param([], "must be a JSON object", id="list"),
        pytest.param({"results": []}, "has no result cases", id="empty"),
        pytest.param({"results": [1]}, "result 1 is not an object", id="not-object"),
        pytest.param(
            {"results": [record("A", case_id="a"), record("B")]},
            "mixes case_id and non-case_id results",
            id="mixed-case-ids",
        ),
        pytest.param(
            {"results": [record("Repeated?"), record("Repeated?")]},
            "duplicate question",
            id="duplicate-questions",
        ),
        pytest.param(
            {"results": [record("A", case_id="same"), record("B", case_id="same")]},
            "duplicate case_id",
            id="duplicate-case-ids",
        ),
    ],
)
def test_invalid_result_files_are_rejected(tmp_path, payload, message):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(module.EvaluationComparisonError, match=message):
        module.compare_eval_runs(path, path)


def test_disjoint_case_sets_are_rejected_even_when_mismatch_is_allowed(tmp_path):
    baseline = [record("A")]
    candidate = [record("B")]

    with pytest.raises(module.EvaluationComparisonError, match="no cases in common"):
        compare(tmp_path, baseline, candidate, allow_case_mismatch=True)


@pytest.mark.parametrize(
    ("candidate_input", "output_alias", "expected_exit"),
    [
        pytest.param(0.69, None, 1, id="threshold-violation"),
        pytest.param(None, None, 2, id="missing-input"),
        pytest.param(b"\xff\xfe not utf-8", None, 2, id="undecodable-input"),
        pytest.param(0.8, "baseline", 2, id="output-is-baseline"),
        pytest.param(0.8, "candidate-hardlink", 2, id="output-links-to-candidate"),
    ],
)
def test_cli_exit_code_and_summary(
    tmp_path, capsys, candidate_input, output_alias, expected_exit
):
    baseline = write_run(tmp_path, "baseline", [record("A", context_recall=0.8)])
    candidate = tmp_path / "candidate.json"
    if isinstance(candidate_input, bytes):
        candidate.write_bytes(candidate_input)
    elif candidate_input is not None:
        candidate = write_run(
            tmp_path, "candidate", [record("A", context_recall=candidate_input)]
        )
    output = tmp_path / "comparison.json"
    if output_alias == "baseline":
        output = baseline
    elif output_alias == "candidate-hardlink":
        output.hardlink_to(candidate)

    if output_alias is not None:
        baseline_bytes = baseline.read_bytes()
        candidate_bytes = candidate.read_bytes()

    exit_code = module.compare_eval_runs_cli(
        [
            str(baseline),
            str(candidate),
            "--max-decline",
            "context_recall=0.1",
            "--output",
            str(output),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == expected_exit
    if output_alias is not None:
        assert "output path points to an evaluation input file" in captured.err
        assert captured.out == ""
        assert baseline.read_bytes() == baseline_bytes
        assert candidate.read_bytes() == candidate_bytes
    elif expected_exit == 2:
        assert "cannot read evaluation results" in captured.err
        assert not output.exists()
        assert captured.out == ""
    else:
        written = json.loads(output.read_text(encoding="utf-8"))
        assert written["passed"] is False
        assert json.loads(captured.out) == written
