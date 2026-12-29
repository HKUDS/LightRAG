#!/usr/bin/env python3
"""Dependency-free comparison of two exported RAGAS evaluation runs.

The comparison reads only JSON written by ``eval_rag_quality.py`` (or a file
with the same shape). It never calls an LLM, the LightRAG API or an embedding
service. The summary omits answers, ground truth and retrieved content.
When cases are paired by question, their question text is used as the case key.

Usage:
    python -m lightrag.evaluation.compare_eval_runs baseline.json candidate.json
    python -m lightrag.evaluation.compare_eval_runs before.json after.json \
        --max-decline context_recall=0.05 --max-new-failures 0 \
        --min-paired-coverage context_recall=0.75
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


class EvaluationComparisonError(ValueError):
    """Raised when exported evaluation runs cannot be paired unambiguously."""


def _comparison_preview(keys: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(repr(key) for key in keys[:limit])
    if len(keys) > limit:
        shown += f" (+{len(keys) - limit} more)"
    return shown


def _is_comparison_number(value: Any) -> bool:
    """Return True for a finite JSON number, excluding bool."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _load_comparison_run(path: Any) -> List[Dict[str, Any]]:
    source = str(path)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EvaluationComparisonError(
            f"{source}: cannot read evaluation results: {exc}"
        ) from exc

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvaluationComparisonError(
            f"{source}: evaluation results are not valid JSON: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise EvaluationComparisonError(
            f"{source}: must be a JSON object with a 'results' list"
        )
    results = payload.get("results")
    if not isinstance(results, list):
        raise EvaluationComparisonError(
            f"{source}: must be a JSON object with a 'results' list"
        )
    if not results:
        raise EvaluationComparisonError(f"{source}: has no result cases")

    for index, record in enumerate(results, 1):
        if not isinstance(record, dict):
            raise EvaluationComparisonError(
                f"{source}: result {index} is not an object"
            )
    return results


def _optional_case_ids(records: Sequence[Dict[str, Any]], source: str) -> List[Any]:
    ids = []
    for index, record in enumerate(records, 1):
        case_id = record.get("case_id")
        if case_id is None:
            ids.append(None)
        elif isinstance(case_id, str) and case_id.strip():
            ids.append(case_id)
        else:
            raise EvaluationComparisonError(
                f"{source}: result {index} has an empty or non-string case_id"
            )
    return ids


def _question_keys(records: Sequence[Dict[str, Any]], source: str) -> List[str]:
    questions = []
    for index, record in enumerate(records, 1):
        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise EvaluationComparisonError(
                f"{source}: result {index} has no non-empty question for matching"
            )
        questions.append(question)
    return questions


def _unique_case_index(keys: Sequence[str], label: str, source: str) -> Dict[str, int]:
    index: Dict[str, int] = {}
    duplicates = []
    for position, key in enumerate(keys):
        if key in index:
            duplicates.append(key)
        else:
            index[key] = position
    if duplicates:
        raise EvaluationComparisonError(
            f"{source}: duplicate {label} in results: "
            f"{_comparison_preview(duplicates)}; assign a unique case_id "
            "to each test case"
        )
    return index


def _case_identity(
    records: Sequence[Dict[str, Any]], source: str
) -> tuple[str, Dict[str, int]]:
    case_ids = _optional_case_ids(records, source)
    if all(case_id is not None for case_id in case_ids):
        return "case_id", _unique_case_index(case_ids, "case_id", source)
    if any(case_id is not None for case_id in case_ids):
        positions = [
            str(position)
            for position, case_id in enumerate(case_ids, 1)
            if case_id is None
        ]
        raise EvaluationComparisonError(
            f"{source}: mixes case_id and non-case_id results (result(s) "
            f"{', '.join(positions)}); every result must carry the same identity"
        )
    questions = _question_keys(records, source)
    return "question", _unique_case_index(questions, "question", source)


def _is_successful(record: Dict[str, Any], source: str, index: int) -> bool:
    metrics = record.get("metrics")
    if metrics is None:
        return False
    if not isinstance(metrics, dict):
        raise EvaluationComparisonError(
            f"{source}: result {index} has a non-object 'metrics' value"
        )
    return bool(metrics)


def _metric_names(record: Dict[str, Any]) -> set[str]:
    names: set[str] = set()
    metrics = record.get("metrics")
    if isinstance(metrics, dict):
        names.update(name for name in metrics if isinstance(name, str))
    if "ragas_score" in record:
        names.add("ragas_score")
    return names


def _metric_values(record: Dict[str, Any], source: str, index: int) -> Dict[str, float]:
    if not _is_successful(record, source, index):
        return {}

    values: Dict[str, float] = {}
    for name, value in record.get("metrics", {}).items():
        if value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        if not _is_comparison_number(value):
            raise EvaluationComparisonError(
                f"{source}: result {index} metric {name!r} is not a finite "
                "number or null"
            )
        values[name] = float(value)

    if "ragas_score" in record:
        ragas_score = record["ragas_score"]
        if isinstance(ragas_score, float) and not math.isfinite(ragas_score):
            pass
        elif ragas_score is not None:
            if not _is_comparison_number(ragas_score):
                raise EvaluationComparisonError(
                    f"{source}: result {index} ragas_score is not a finite "
                    "number or null"
                )
            values.setdefault("ragas_score", float(ragas_score))
    return values


def _rounded_metric(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _normalize_max_decline(
    max_decline: Mapping[str, float] | None,
) -> Dict[str, float]:
    if max_decline is None:
        return {}
    normalized: Dict[str, float] = {}
    for metric, tolerance in max_decline.items():
        if not isinstance(metric, str) or not metric:
            raise EvaluationComparisonError(
                "max_decline metric names must be non-empty strings"
            )
        if not _is_comparison_number(tolerance) or tolerance < 0:
            raise EvaluationComparisonError(
                f"max_decline for {metric!r} must be a finite, non-negative number"
            )
        normalized[metric] = float(tolerance)
    return normalized


def _normalize_min_paired_coverage(
    min_paired_coverage: Mapping[str, float] | None,
) -> Dict[str, float]:
    if min_paired_coverage is None:
        return {}
    normalized: Dict[str, float] = {}
    for metric, floor in min_paired_coverage.items():
        if not isinstance(metric, str) or not metric:
            raise EvaluationComparisonError(
                "min_paired_coverage metric names must be non-empty strings"
            )
        if not _is_comparison_number(floor) or not 0 <= floor <= 1:
            raise EvaluationComparisonError(
                f"min_paired_coverage for {metric!r} must be a finite number "
                "between 0 and 1"
            )
        normalized[metric] = float(floor)
    return normalized


def _has_finite_metric(record: Dict[str, Any], metric: str) -> bool:
    """Whether ``record`` carries a finite score for ``metric``.

    Mirrors ``_metric_values`` for one metric: a failed case (no metrics
    object, or an empty one) has no scores, and a top-level ``ragas_score``
    counts when the metrics object does not already carry a finite one.
    """
    metrics = record.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return False
    if _is_comparison_number(metrics.get(metric)):
        return True
    return metric == "ragas_score" and _is_comparison_number(record.get("ragas_score"))


def compare_eval_runs(
    baseline_path: Any,
    candidate_path: Any,
    *,
    max_decline: Mapping[str, float] | None = None,
    min_paired_coverage: Mapping[str, float] | None = None,
    max_new_failures: int | None = None,
    allow_case_mismatch: bool = False,
) -> Dict[str, Any]:
    """Compare two JSON result files written by :class:`RAGEvaluator`.

    Cases are paired by ``case_id`` when both exports carry one for every
    result; otherwise they are paired by exact ``question`` and each question
    must be unique. A result's ``metrics`` object decides success: an empty
    object is a failed case. Null (and non-finite) metric values are unscored
    and stay out of both the paired denominator and the averages.

    ``max_decline`` maps metric names to the largest allowed drop in their
    paired mean, measured to six decimal places. ``min_paired_coverage``
    maps metric names to the smallest allowed fraction of baseline-scored
    cases that still have a finite paired score; the denominator counts
    every baseline case with a finite score, including baseline-only cases
    under ``allow_case_mismatch``, so removing cases cannot raise coverage.
    A configured metric with no baseline scores, or with no pairs at all,
    fails. ``max_new_failures`` limits
    the net increase in paired failures. ``allow_case_mismatch`` reports baseline-only
    and candidate-only cases as excluded instead of rejecting the files.
    """
    baseline = _load_comparison_run(baseline_path)
    candidate = _load_comparison_run(candidate_path)
    baseline_source = str(baseline_path)
    candidate_source = str(candidate_path)

    baseline_mode, baseline_index = _case_identity(baseline, baseline_source)
    candidate_mode, candidate_index = _case_identity(candidate, candidate_source)
    if baseline_mode == candidate_mode:
        identity = baseline_mode
    else:
        # An older export predates case_id while a newer one has it. Exact
        # questions can still pair them, as long as both sides are unique.
        baseline_index = _unique_case_index(
            _question_keys(baseline, baseline_source),
            "question",
            baseline_source,
        )
        candidate_index = _unique_case_index(
            _question_keys(candidate, candidate_source),
            "question",
            candidate_source,
        )
        identity = "question"

    common = [key for key in baseline_index if key in candidate_index]
    if not common:
        raise EvaluationComparisonError(
            f"{baseline_source} and {candidate_source} have no cases in common"
        )
    baseline_only = [key for key in baseline_index if key not in candidate_index]
    candidate_only = [key for key in candidate_index if key not in baseline_index]
    if (baseline_only or candidate_only) and not allow_case_mismatch:
        raise EvaluationComparisonError(
            f"{baseline_source} and {candidate_source} case sets differ: "
            f"{len(baseline_only)} baseline-only and {len(candidate_only)} "
            "candidate-only case(s); pass allow_case_mismatch=True "
            "(--allow-case-mismatch) to report them as excluded"
        )

    def file_summary(records: Sequence[Dict[str, Any]], path: str) -> Dict[str, Any]:
        successes = 0
        for index, record in enumerate(records, 1):
            if _is_successful(record, path, index):
                successes += 1
        return {
            "path": path,
            "cases": len(records),
            "successes": successes,
            "failures": len(records) - successes,
        }

    baseline_records = {key: baseline[index] for key, index in baseline_index.items()}
    candidate_records = {
        key: candidate[index] for key, index in candidate_index.items()
    }

    baseline_status: Dict[str, bool] = {}
    candidate_status: Dict[str, bool] = {}
    baseline_values: Dict[str, Dict[str, float]] = {}
    candidate_values: Dict[str, Dict[str, float]] = {}
    metric_names: set[str] = set()

    for key in common:
        baseline_record = baseline_records[key]
        candidate_record = candidate_records[key]
        baseline_position = baseline_index[key] + 1
        candidate_position = candidate_index[key] + 1
        baseline_status[key] = _is_successful(
            baseline_record, baseline_source, baseline_position
        )
        candidate_status[key] = _is_successful(
            candidate_record, candidate_source, candidate_position
        )
        baseline_values[key] = _metric_values(
            baseline_record, baseline_source, baseline_position
        )
        candidate_values[key] = _metric_values(
            candidate_record, candidate_source, candidate_position
        )
        metric_names.update(_metric_names(baseline_record))
        metric_names.update(_metric_names(candidate_record))

    metric_stats: Dict[str, Dict[str, Any]] = {}
    for name in sorted(metric_names):
        pairs = [
            (baseline_values[key][name], candidate_values[key][name])
            for key in common
            if name in baseline_values[key] and name in candidate_values[key]
        ]
        if pairs:
            baseline_mean = sum(pair[0] for pair in pairs) / len(pairs)
            candidate_mean = sum(pair[1] for pair in pairs) / len(pairs)
            delta = candidate_mean - baseline_mean
            improved = sum(
                1
                for baseline_value, candidate_value in pairs
                if candidate_value > baseline_value
            )
            degraded = sum(
                1
                for baseline_value, candidate_value in pairs
                if candidate_value < baseline_value
            )
            unchanged = len(pairs) - improved - degraded
        else:
            baseline_mean = candidate_mean = delta = None
            improved = degraded = unchanged = 0
        metric_stats[name] = {
            "paired_cases": len(pairs),
            "baseline_mean": baseline_mean,
            "candidate_mean": candidate_mean,
            "delta": delta,
            "improved": improved,
            "degraded": degraded,
            "unchanged": unchanged,
        }

    transitions = {
        "success_to_failure": [],
        "failure_to_success": [],
        "success_to_success": [],
        "failure_to_failure": [],
    }
    for key in common:
        before = baseline_status[key]
        after = candidate_status[key]
        if before and after:
            transitions["success_to_success"].append(key)
        elif before and not after:
            transitions["success_to_failure"].append(key)
        elif not before and after:
            transitions["failure_to_success"].append(key)
        else:
            transitions["failure_to_failure"].append(key)
    transitions["counts"] = {
        name: len(keys) for name, keys in transitions.items() if name != "counts"
    }

    case_summaries = []
    for key in common:
        case_metrics = {}
        for name in sorted(metric_names):
            baseline_value = baseline_values[key].get(name)
            candidate_value = candidate_values[key].get(name)
            if baseline_value is None and candidate_value is None:
                continue
            case_metrics[name] = {
                "baseline": _rounded_metric(baseline_value),
                "candidate": _rounded_metric(candidate_value),
                "delta": _rounded_metric(
                    candidate_value - baseline_value
                    if baseline_value is not None and candidate_value is not None
                    else None
                ),
            }
        case_summaries.append(
            {
                "case": key,
                "baseline_status": ("success" if baseline_status[key] else "failure"),
                "candidate_status": ("success" if candidate_status[key] else "failure"),
                "metrics": case_metrics,
            }
        )

    normalized_decline = _normalize_max_decline(max_decline)
    violations = []
    for metric, allowed in normalized_decline.items():
        stats = metric_stats.get(metric)
        if stats is None or stats["paired_cases"] == 0:
            violations.append(
                {
                    "kind": "insufficient_paired_data",
                    "metric": metric,
                    "allowed_decline": allowed,
                }
            )
            continue
        # Compare at the report's precision so float noise cannot put an
        # exactly allowed decline over the threshold.
        decline = round(-stats["delta"], 6)
        if decline > allowed:
            violations.append(
                {
                    "kind": "metric_decline",
                    "metric": metric,
                    "baseline_mean": _rounded_metric(stats["baseline_mean"]),
                    "candidate_mean": _rounded_metric(stats["candidate_mean"]),
                    "decline": decline,
                    "allowed_decline": allowed,
                }
            )

    normalized_coverage = _normalize_min_paired_coverage(min_paired_coverage)
    for metric, floor in normalized_coverage.items():
        paired = metric_stats.get(metric, {}).get("paired_cases", 0)
        baseline_scored = sum(
            1 for record in baseline if _has_finite_metric(record, metric)
        )
        coverage = paired / baseline_scored if baseline_scored else None
        stats = metric_stats.setdefault(
            metric,
            {
                "paired_cases": 0,
                "baseline_mean": None,
                "candidate_mean": None,
                "delta": None,
                "improved": 0,
                "degraded": 0,
                "unchanged": 0,
            },
        )
        stats["paired_coverage"] = {
            "paired_cases": paired,
            "baseline_scored_cases": baseline_scored,
            "coverage": _rounded_metric(coverage),
            "required": floor,
        }
        if coverage is None or paired == 0 or round(coverage, 6) < floor:
            violations.append(
                {
                    "kind": "insufficient_paired_coverage",
                    "metric": metric,
                    "paired_cases": paired,
                    "baseline_scored_cases": baseline_scored,
                    "coverage": _rounded_metric(coverage),
                    "required_coverage": floor,
                }
            )

    if max_new_failures is not None:
        if (
            isinstance(max_new_failures, bool)
            or not isinstance(max_new_failures, int)
            or max_new_failures < 0
        ):
            raise EvaluationComparisonError(
                "max_new_failures must be a non-negative integer"
            )
        baseline_failures = sum(1 for key in common if not baseline_status[key])
        candidate_failures = sum(1 for key in common if not candidate_status[key])
        increase = candidate_failures - baseline_failures
        if increase > max_new_failures:
            violations.append(
                {
                    "kind": "failure_increase",
                    "baseline_failures": baseline_failures,
                    "candidate_failures": candidate_failures,
                    "increase": increase,
                    "allowed_increase": max_new_failures,
                    "success_to_failure": transitions["success_to_failure"],
                    "failure_to_success": transitions["failure_to_success"],
                }
            )

    for stats in metric_stats.values():
        stats["baseline_mean"] = _rounded_metric(stats["baseline_mean"])
        stats["candidate_mean"] = _rounded_metric(stats["candidate_mean"])
        stats["delta"] = _rounded_metric(stats["delta"])

    return {
        "baseline": file_summary(baseline, baseline_source),
        "candidate": file_summary(candidate, candidate_source),
        "identity": identity,
        "paired_cases": len(common),
        "excluded": {
            "baseline_only": baseline_only,
            "candidate_only": candidate_only,
            "baseline_only_count": len(baseline_only),
            "candidate_only_count": len(candidate_only),
        },
        "metrics": metric_stats,
        "cases": case_summaries,
        "transitions": transitions,
        "thresholds": {
            "max_decline": normalized_decline,
            "min_paired_coverage": normalized_coverage,
            "max_new_failures": max_new_failures,
        },
        "violations": violations,
        "passed": not violations,
    }


def compare_eval_runs_cli(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point for :func:`compare_eval_runs`."""
    parser = argparse.ArgumentParser(
        prog="lightrag-compare-eval",
        description=(
            "Compare two already-exported LightRAG RAGAS evaluation result "
            "files without calling an LLM or reading retrieved content."
        ),
    )
    parser.add_argument("baseline", help="JSON result file from the baseline run")
    parser.add_argument("candidate", help="JSON result file from the candidate run")
    parser.add_argument(
        "--max-decline",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help=(
            "Fail if METRIC's paired mean drops by more than VALUE (decline "
            "rounded to six decimal places); repeatable, e.g. context_recall=0.05"
        ),
    )
    parser.add_argument(
        "--min-paired-coverage",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help=(
            "Fail if fewer than VALUE (a fraction between 0 and 1) of the "
            "baseline cases scored on METRIC still have a finite paired "
            "score; repeatable, e.g. context_recall=0.75"
        ),
    )
    parser.add_argument(
        "--max-new-failures",
        type=int,
        default=None,
        metavar="N",
        help="Fail if the net increase in paired failures exceeds N",
    )
    parser.add_argument(
        "--allow-case-mismatch",
        action="store_true",
        help="Report baseline-only and candidate-only cases instead of failing",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Also write the comparison JSON to a file separate from the inputs",
    )
    args = parser.parse_args(argv)

    max_decline: Dict[str, float] = {}
    for item in args.max_decline:
        if "=" not in item:
            parser.error(f"--max-decline expects METRIC=VALUE, got {item!r}")
        metric, value = item.split("=", 1)
        if not metric:
            parser.error("--max-decline metric name must not be empty")
        try:
            tolerance = float(value)
        except ValueError:
            parser.error(f"--max-decline value must be a number, got {value!r}")
        if not math.isfinite(tolerance) or tolerance < 0:
            parser.error("--max-decline value must be finite and non-negative")
        max_decline[metric] = tolerance

    min_paired_coverage: Dict[str, float] = {}
    for item in args.min_paired_coverage:
        if "=" not in item:
            parser.error(f"--min-paired-coverage expects METRIC=VALUE, got {item!r}")
        metric, value = item.split("=", 1)
        if not metric:
            parser.error("--min-paired-coverage metric name must not be empty")
        if metric in min_paired_coverage:
            parser.error(f"--min-paired-coverage for {metric!r} was given twice")
        try:
            floor = float(value)
        except ValueError:
            parser.error(f"--min-paired-coverage value must be a number, got {value!r}")
        if not math.isfinite(floor) or not 0 <= floor <= 1:
            parser.error(
                "--min-paired-coverage value must be finite and between 0 and 1"
            )
        min_paired_coverage[metric] = floor

    if args.max_new_failures is not None and args.max_new_failures < 0:
        parser.error("--max-new-failures must be non-negative")

    try:
        summary = compare_eval_runs(
            args.baseline,
            args.candidate,
            max_decline=max_decline,
            min_paired_coverage=min_paired_coverage,
            max_new_failures=args.max_new_failures,
            allow_case_mismatch=args.allow_case_mismatch,
        )
    except EvaluationComparisonError as exc:
        print(f"Evaluation comparison failed: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        output = Path(args.output)
        try:
            if output.exists() and any(
                output.samefile(source) for source in (args.baseline, args.candidate)
            ):
                print(
                    "Evaluation comparison failed: output path points to an "
                    f"evaluation input file: {output}",
                    file=sys.stderr,
                )
                return 2
            output.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(
                f"Evaluation comparison failed: cannot write {args.output}: {exc}",
                file=sys.stderr,
            )
            return 2
    print(text)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(compare_eval_runs_cli())
