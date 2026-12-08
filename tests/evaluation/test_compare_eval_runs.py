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


def test_duplicate_questions_without_case_ids_are_rejected(tmp_path):
    duplicated = "Repeated question?"
    baseline = [record(duplicated), record(duplicated)]
    candidate = [record(duplicated)]

    with pytest.raises(module.EvaluationComparisonError, match="duplicate question"):
        compare(tmp_path, baseline, candidate)


def test_duplicate_case_ids_are_rejected(tmp_path):
    baseline = [record("First?", case_id="same"), record("Second?", case_id="same")]
    candidate = [record("First?", case_id="same")]

    with pytest.raises(module.EvaluationComparisonError, match="duplicate case_id"):
        compare(tmp_path, baseline, candidate)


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


def test_null_metric_stays_unscored_instead_of_becoming_zero(tmp_path):
    baseline = [record("q", faithfulness=None, context_recall=0.9)]
    candidate = [record("q", faithfulness=0.7, context_recall=0.8)]

    summary = compare(tmp_path, baseline, candidate)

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


def test_decline_within_the_configured_tolerance_passes(tmp_path):
    baseline = [record("A", faithfulness=0.8)]
    candidate = [record("A", faithfulness=0.7)]

    summary = compare(tmp_path, baseline, candidate, max_decline={"faithfulness": 0.1})

    assert summary["passed"] is True
    assert summary["violations"] == []


def test_configured_metric_without_paired_scores_fails(tmp_path):
    baseline = [record("A", context_recall=None)]
    candidate = [record("A", context_recall=0.8)]

    summary = compare(
        tmp_path, baseline, candidate, max_decline={"context_recall": 0.1}
    )

    assert summary["passed"] is False
    assert summary["violations"][0]["kind"] == "insufficient_paired_data"


def test_failure_increase_fails_the_comparison(tmp_path):
    baseline = [record("A"), record("B")]
    candidate = [record("A", failed=True), record("B")]

    failed = compare(tmp_path, baseline, candidate, max_new_failures=0)
    assert failed["passed"] is False
    assert failed["violations"][0]["kind"] == "failure_increase"
    assert failed["violations"][0]["increase"] == 1

    allowed = compare(tmp_path, baseline, candidate, max_new_failures=1)
    assert allowed["passed"] is True


def test_summary_does_not_copy_answer_ground_truth_contexts_or_errors(tmp_path):
    summary = compare(
        tmp_path,
        [record("A"), record("B", failed=True)],
        [record("A"), record("B")],
    )

    serialized = json.dumps(summary)
    for content in (
        "SECRET ANSWER",
        "SECRET GROUND TRUTH",
        "SECRET RETRIEVED CONTENT",
        "SECRET ERROR",
    ):
        assert content not in serialized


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


def test_non_finite_metric_is_unscored(tmp_path):
    baseline = [record("A", faithfulness=math.nan)]
    candidate = [record("A", faithfulness=0.8)]

    summary = compare(tmp_path, baseline, candidate)

    assert summary["metrics"]["faithfulness"]["paired_cases"] == 0
    assert summary["metrics"]["faithfulness"]["delta"] is None


@pytest.mark.parametrize(
    ("candidate_recall", "expected_exit"),
    [
        pytest.param(0.69, 1, id="threshold-violation"),
        pytest.param(None, 2, id="unreadable-input"),
    ],
)
def test_cli_exit_code_and_summary(tmp_path, capsys, candidate_recall, expected_exit):
    baseline = write_run(tmp_path, "baseline", [record("A", context_recall=0.8)])
    candidate = tmp_path / "missing.json"
    if candidate_recall is not None:
        candidate = write_run(
            tmp_path, "candidate", [record("A", context_recall=candidate_recall)]
        )
    output = tmp_path / "comparison.json"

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
    if expected_exit == 2:
        assert "cannot read evaluation results" in captured.err
        assert not output.exists()
        assert captured.out == ""
    else:
        written = json.loads(output.read_text(encoding="utf-8"))
        assert written["passed"] is False
        assert json.loads(captured.out) == written
