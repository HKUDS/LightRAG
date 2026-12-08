import asyncio
import builtins
import importlib.util
import json

import pandas as pd
import pytest

from lightrag.evaluation import eval_rag_quality as module
from lightrag.evaluation.eval_rag_quality import RAGEvaluator

pytestmark = pytest.mark.offline


def test_load_test_dataset_reads_utf8_with_ascii_default(tmp_path, monkeypatch):
    expected = [{"question": "LightRAG 如何处理知识图谱？ 🌍", "case_id": "case-007"}]
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps({"test_cases": expected}, ensure_ascii=False),
        encoding="utf-8",
    )

    original_open = builtins.open

    def open_with_ascii_default(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs:
            kwargs["encoding"] = "ascii"
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_with_ascii_default)

    evaluator = object.__new__(RAGEvaluator)
    evaluator.test_dataset_path = dataset_path

    assert evaluator._load_test_dataset() == expected


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        pytest.param({"test_cases": []}, "has no test cases", id="empty_list"),
        pytest.param(
            {"testcases": [{"question": "q"}]}, "has no test cases", id="misspelled_key"
        ),
        pytest.param(
            {"test_cases": [{"case_id": 1}]},
            "test case 1 has an empty or non-string case_id",
            id="integer_case_id",
        ),
        pytest.param(
            {"test_cases": [{"case_id": " "}]},
            "test case 1 has an empty or non-string case_id",
            id="blank_case_id",
        ),
        pytest.param(
            {"test_cases": [{"case_id": "a"}, {"case_id": None}]},
            "mixes case_id and non-case_id test cases",
            id="mixed_case_ids",
        ),
        pytest.param(
            {"test_cases": [{"case_id": "a"}, {"case_id": "a"}]},
            "test case 2 has duplicate case_id",
            id="duplicate_case_id",
        ),
        pytest.param(
            {"test_cases": {"question": "q"}},
            "has no test cases",
            id="test_cases_not_a_list",
        ),
        pytest.param(
            {"test_cases": ["q"]},
            "test case 1 is not an object",
            id="test_case_not_an_object",
        ),
    ],
)
def test_load_test_dataset_rejects_invalid_cases(tmp_path, dataset, message):
    """Reject invalid datasets at load time, before any evaluation."""
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")

    evaluator = object.__new__(RAGEvaluator)
    evaluator.test_dataset_path = dataset_path

    with pytest.raises(ValueError, match=message):
        evaluator._load_test_dataset()


def test_ragas_stack_imports_when_installed():
    """An installed RAGAS stack must actually import.

    langchain-community 0.4.2 deleted a module ragas imports at import time,
    and the module-level try/except turned that into RAGAS_AVAILABLE=False,
    i.e. "not installed". CI's Evaluation Tests job installs the `evaluation`
    extra, so a dependency bump that breaks the stack fails here instead of
    passing silently.
    """
    if importlib.util.find_spec("ragas") is None:
        pytest.skip("ragas not installed (the `evaluation` extra is absent)")

    assert module.RAGAS_AVAILABLE, (
        f"ragas is installed but the RAGAS stack failed to import: "
        f"{module._RAGAS_IMPORT_ERROR!r}"
    )


def test_evaluator_reports_underlying_import_error(monkeypatch):
    """The ImportError names the real cause, not just an install hint."""
    cause = ModuleNotFoundError(
        "No module named 'langchain_community.chat_models.vertexai'"
    )
    monkeypatch.setattr(module, "RAGAS_AVAILABLE", False)
    monkeypatch.setattr(module, "_RAGAS_IMPORT_ERROR", cause)

    with pytest.raises(ImportError) as excinfo:
        RAGEvaluator()

    assert "langchain_community.chat_models.vertexai" in str(excinfo.value)
    assert "lightrag-hku[evaluation]" in str(excinfo.value)
    assert excinfo.value.__cause__ is cause


NAN = float("nan")
_METRIC_COLUMNS = (
    "faithfulness",
    "answer_relevancy",
    "context_recall",
    "context_precision",
)


def _patch_ragas_stack(monkeypatch, fake_evaluate):
    """Patch every name the optional `ragas`/`tqdm` imports leave undefined.

    Without the `evaluation` extra installed (the main offline CI job and
    most local envs), the module-level try/except only sets Dataset/evaluate/LangchainLLMWrapper
    to None on ImportError — tqdm and the four metric classes stay
    undefined names, so evaluate_single_case raises NameError before ever
    reaching the logic under test. Patching only Dataset/evaluate is not
    enough to make these tests independent of the optional dependency.
    """

    class _FakeDataset:
        @staticmethod
        def from_dict(data):
            return data

    class _FakeMetric:
        """Stand-in for a RAGAS metric class: only ever instantiated."""

    class _FakeTqdm:
        """Stand-in for tqdm.auto.tqdm: only .close() is exercised."""

        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    # Dataset/evaluate always exist (the except branch sets them to None),
    # but tqdm and the four metric classes are never assigned at all when
    # RAGAS_AVAILABLE is False — plain setattr would itself raise
    # AttributeError, so those need raising=False.
    monkeypatch.setattr(module, "Dataset", _FakeDataset)
    monkeypatch.setattr(module, "evaluate", fake_evaluate)
    monkeypatch.setattr(module, "tqdm", _FakeTqdm, raising=False)
    monkeypatch.setattr(module, "Faithfulness", _FakeMetric, raising=False)
    monkeypatch.setattr(module, "AnswerRelevancy", _FakeMetric, raising=False)
    monkeypatch.setattr(module, "ContextRecall", _FakeMetric, raising=False)
    monkeypatch.setattr(module, "ContextPrecision", _FakeMetric, raising=False)


async def fake_generate_rag_response(question, client):
    return {"answer": "an answer", "contexts": ["a context"]}


async def _evaluate_one_case(
    monkeypatch,
    scores: dict[str, float],
    test_case: dict | None = None,
    *,
    generate_response=fake_generate_rag_response,
) -> dict:
    """Run evaluate_single_case with RAGAS stubbed to return ``scores``."""

    class _FakeResults:
        def to_pandas(self):
            return pd.DataFrame([{name: scores[name] for name in _METRIC_COLUMNS}])

    _patch_ragas_stack(monkeypatch, lambda **kwargs: _FakeResults())

    evaluator = object.__new__(RAGEvaluator)
    evaluator.eval_llm = None
    evaluator.eval_embeddings = None
    evaluator.generate_rag_response = generate_response

    position_pool = asyncio.Queue()
    position_pool.put_nowait(0)
    return await evaluator.evaluate_single_case(
        1,
        test_case or {"question": "q", "ground_truth": "gt"},
        asyncio.Semaphore(1),
        asyncio.Semaphore(1),
        None,
        {"completed": 0},
        position_pool,
        asyncio.Lock(),
    )


@pytest.mark.parametrize(
    "generation_fails", [False, True], ids=["scored", "generation-error"]
)
async def test_case_id_is_exported_when_the_dataset_provides_one(
    monkeypatch, generation_fails
):
    """A failed generation must keep its ID just like a scored case."""

    async def fail_generation(question, client):
        raise RuntimeError("generation failed")

    result = await _evaluate_one_case(
        monkeypatch,
        dict.fromkeys(_METRIC_COLUMNS, 0.8),
        {"question": "q", "ground_truth": "gt", "case_id": "case-007"},
        generate_response=fail_generation
        if generation_fails
        else fake_generate_rag_response,
    )

    assert result["case_id"] == "case-007"
    if generation_fails:
        assert result["error"] == "generation failed"
        assert result["metrics"] == {}
    else:
        assert result["ragas_score"] == 0.8


async def test_all_nan_metrics_is_a_failed_case_not_a_zero_score(monkeypatch):
    result = await _evaluate_one_case(
        monkeypatch,
        dict.fromkeys(_METRIC_COLUMNS, NAN),
        {"question": "q", "ground_truth": "gt", "case_id": "unscored-case"},
    )
    assert result["case_id"] == "unscored-case"

    # Same shape as every other failed case, so the table, CSV and statistics
    # all treat it as an error instead of a successful 0.0.
    assert result["metrics"] == {}
    assert "NaN" in result["error"]


def test_benchmark_stats_do_not_average_failed_cases_into_the_ragas_score():
    evaluator = object.__new__(RAGEvaluator)
    scored = {
        "metrics": {
            "faithfulness": 0.8,
            "answer_relevance": 0.8,
            "context_recall": 0.8,
            "context_precision": 0.8,
        },
        "ragas_score": 0.8,
    }
    failed = {"error": "boom", "metrics": {}, "ragas_score": 0}

    stats = evaluator._calculate_benchmark_stats([scored, failed])

    assert stats["successful_tests"] == 1
    assert stats["failed_tests"] == 1
    assert stats["success_rate"] == 50.0
    assert stats["average_metrics"]["ragas_score"] == 0.8
    assert stats["min_ragas_score"] == 0.8


def test_benchmark_stats_all_failed_still_has_the_success_path_keys():
    """Regression test: previously this branch omitted average_metrics,
    min_ragas_score and max_ragas_score, and run() reads them
    unconditionally — see the all_nan case of
    test_run_completes_and_writes_valid_json_when_metrics_are_nan."""
    evaluator = object.__new__(RAGEvaluator)
    failed = {"error": "boom", "metrics": {}, "ragas_score": 0}

    stats = evaluator._calculate_benchmark_stats([failed])

    assert stats["successful_tests"] == 0
    assert stats["failed_tests"] == 1
    assert stats["average_metrics"] == {
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "context_recall": 0.0,
        "context_precision": 0.0,
        "ragas_score": 0.0,
    }
    assert stats["min_ragas_score"] == 0
    assert stats["max_ragas_score"] == 0


@pytest.mark.parametrize(
    ("scores", "successful_tests", "average_ragas_score", "written_metrics"),
    [
        pytest.param(dict.fromkeys(_METRIC_COLUMNS, NAN), 0, 0.0, {}, id="all_nan"),
        pytest.param(
            {
                "faithfulness": NAN,
                "answer_relevancy": 0.6,
                "context_recall": 0.7,
                "context_precision": 0.8,
            },
            1,
            0.7,
            {
                "faithfulness": None,
                "answer_relevance": 0.6,
                "context_recall": 0.7,
                "context_precision": 0.8,
            },
            id="partially_nan",
        ),
    ],
)
async def test_run_completes_and_writes_valid_json_when_metrics_are_nan(
    tmp_path,
    monkeypatch,
    scores,
    successful_tests,
    average_ragas_score,
    written_metrics,
):
    """run() finishes and saves strict JSON however many metrics are NaN.

    all_nan: regression test for the run() KeyError when every case fails.
    Before the fix, an all-NaN RAGAS result made every case fail, which
    made _calculate_benchmark_stats omit average_metrics / min_ragas_score
    / max_ragas_score, and run() reads those keys unconditionally.

    partially_nan: the case succeeds, its RAGAS score averages only the
    scored metrics (0.7, not 0.525 with the NaN counted as 0), and it keeps
    its NaN metric, which json.dump wrote as the bare token NaN. JSON.parse
    and other strict parsers reject a file holding it, so the file carries
    null instead.
    """

    class _Results:
        def to_pandas(self):
            return pd.DataFrame([scores])

    _patch_ragas_stack(monkeypatch, lambda **kwargs: _Results())
    monkeypatch.setenv("EVAL_MAX_CONCURRENT", "1")

    evaluator = object.__new__(RAGEvaluator)
    evaluator.eval_llm = None
    evaluator.eval_embeddings = None
    evaluator.results_dir = tmp_path
    evaluator.test_cases = [{"question": "q", "ground_truth": "gt", "project": "p"}]
    evaluator.generate_rag_response = fake_generate_rag_response

    summary = await evaluator.run()

    stats = summary["benchmark_stats"]
    assert stats["successful_tests"] == successful_tests
    assert stats["failed_tests"] == 1 - successful_tests
    assert stats["average_metrics"]["ragas_score"] == average_ragas_score

    def reject_constant(token):
        pytest.fail(f"results JSON holds the non-standard constant {token}")

    (json_path,) = tmp_path.glob("results_*.json")
    written = json.loads(json_path.read_text(), parse_constant=reject_constant)
    assert written["results"][0]["metrics"] == written_metrics

    # Only the file is rewritten: the returned summary still reports an
    # unscored metric as NaN, which the table, CSV and statistics read.
    returned_metrics = summary["results"][0]["metrics"]
    assert [
        name for name, value in returned_metrics.items() if module._is_nan(value)
    ] == [name for name, value in written_metrics.items() if value is None]
