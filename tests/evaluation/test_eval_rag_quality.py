import asyncio
import builtins
import functools
import importlib.util
import json
from datetime import datetime

import httpx
import pandas as pd
import pytest

from lightrag.evaluation import eval_rag_quality as module
from lightrag.evaluation.eval_rag_quality import RAGEvaluator

pytestmark = pytest.mark.offline


def test_load_test_dataset_reads_utf8_with_ascii_default(tmp_path, monkeypatch):
    expected = [
        {
            "question": "LightRAG 如何处理知识图谱？ 🌍",
            "ground_truth": " 使用检索增强生成。",
            "case_id": "case-007",
        }
    ]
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


_VALID_DATASET_CASE = {
    "question": "What is LightRAG?",
    "ground_truth": "A RAG framework",
}


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        pytest.param([], "expected a JSON object", id="array_at_root"),
        pytest.param({"test_cases": []}, "has no test cases", id="empty_list"),
        pytest.param(
            {"testcases": [{"question": "q"}]}, "has no test cases", id="misspelled_key"
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "case_id": 1}]},
            "test case 1 has an empty or non-string case_id",
            id="integer_case_id",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "case_id": " "}]},
            "test case 1 has an empty or non-string case_id",
            id="blank_case_id",
        ),
        pytest.param(
            {
                "test_cases": [
                    {**_VALID_DATASET_CASE, "case_id": "a"},
                    {**_VALID_DATASET_CASE, "case_id": None},
                ]
            },
            "mixes case_id and non-case_id test cases",
            id="mixed_case_ids",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "case_id": "a"}] * 2},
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
        pytest.param(
            {"test_cases": [{"ground_truth": "An answer"}]},
            "test case 1 must provide a non-blank string for 'question'",
            id="missing_question",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "question": "  "}]},
            "test case 1 must provide a non-blank string for 'question'",
            id="blank_question",
        ),
        pytest.param(
            {"test_cases": [_VALID_DATASET_CASE, {"question": "A second question?"}]},
            "test case 2 must provide a string for 'ground_truth'",
            id="missing_ground_truth_in_second_case",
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


def _patch_ragas_stack(monkeypatch, results):
    """Patch every name the optional `ragas`/`tqdm` imports leave undefined.

    ``results`` is what the stubbed RAGAS run returns.

    Without the `evaluation` extra installed (the main offline CI job and
    most local envs), the module-level try/except only sets Dataset/aevaluate/LangchainLLMWrapper
    to None on ImportError — tqdm and the four metric classes stay
    undefined names, so evaluate_single_case raises NameError before ever
    reaching the logic under test. Patching only Dataset/aevaluate is not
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

    # Dataset/aevaluate always exist (the except branch sets them to None),
    # but tqdm and the four metric classes are never assigned at all when
    # RAGAS_AVAILABLE is False — plain setattr would itself raise
    # AttributeError, so those need raising=False.
    monkeypatch.setattr(module, "Dataset", _FakeDataset)

    async def fake_aevaluate(**kwargs):
        # A coroutine, as ragas.aevaluate is: the evaluator awaits RAGAS on
        # its own loop. The sync ragas.evaluate() patches a running loop with
        # nest_asyncio, which fails every metric on Python 3.14.
        return results

    monkeypatch.setattr(module, "aevaluate", fake_aevaluate)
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

    _patch_ragas_stack(monkeypatch, _FakeResults())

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


async def test_generation_error_keeps_the_dataset_case_id(monkeypatch):
    """A case that fails before scoring keeps its ID, so the export stays pairable."""

    async def fail_generation(question, client):
        raise RuntimeError("generation failed")

    result = await _evaluate_one_case(
        monkeypatch,
        dict.fromkeys(_METRIC_COLUMNS, 0.8),
        {"question": "q", "ground_truth": "gt", "case_id": "case-007"},
        generate_response=fail_generation,
    )

    assert result["case_id"] == "case-007"
    assert result["error"] == "generation failed"
    assert result["metrics"] == {}


async def test_all_nan_metrics_is_a_failed_case_not_a_zero_score(monkeypatch):
    result = await _evaluate_one_case(monkeypatch, dict.fromkeys(_METRIC_COLUMNS, NAN))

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

    Both cases: the JSON and CSV exports share one run id, unique per run.
    """

    class _Results:
        def to_pandas(self):
            return pd.DataFrame([scores])

    _patch_ragas_stack(monkeypatch, _Results())
    monkeypatch.setenv("EVAL_MAX_CONCURRENT", "1")

    evaluator = object.__new__(RAGEvaluator)
    evaluator.eval_llm = None
    evaluator.eval_embeddings = None
    evaluator.results_dir = tmp_path
    evaluator.test_cases = [
        {"question": "q", "ground_truth": "gt", "project": "p", "case_id": "case-007"}
    ]
    evaluator.generate_rag_response = fake_generate_rag_response

    class _FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 16, 25, 0)

    monkeypatch.setattr(module, "datetime", _FixedClock)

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
    # Both the scored and the failed (all-NaN) result keep the dataset ID.
    assert written["results"][0]["case_id"] == "case-007"

    # Only the file is rewritten: the returned summary still reports an
    # unscored metric as NaN, which the table, CSV and statistics read.
    returned_metrics = summary["results"][0]["metrics"]
    assert [
        name for name, value in returned_metrics.items() if module._is_nan(value)
    ] == [name for name, value in written_metrics.items() if value is None]

    # One run id names both artifacts of a run, and a second run finishing
    # in the same second gets its own pair instead of overwriting the first.
    await evaluator.run()
    names = sorted(path.name for path in tmp_path.glob("results_*"))
    stems = sorted({name.rsplit(".", 1)[0] for name in names})
    assert len(stems) == 2
    assert all(stem.startswith("results_20261207_162500_") for stem in stems)
    assert names == sorted(
        f"{stem}{ext}" for stem in stems for ext in (".csv", ".json")
    )


async def test_blank_numeric_settings_fall_back_to_their_defaults(
    tmp_path, monkeypatch
):
    """A setting left present but empty (``KEY=`` in .env/Compose) is unset.

    The four numeric settings were read with ``int(os.getenv(...))``, so a
    blank one raised ValueError: three of them while the evaluator was built,
    EVAL_MAX_CONCURRENT when the run started. The tests above bypass
    ``__init__`` and stub ``generate_rag_response``, so only this one reads
    all four. A blank judge model selects the default judge, sent with the
    reasoning_effort it needs to accept RAGAS's temperature.
    """
    for key in (
        "EVAL_LLM_MAX_RETRIES",
        "EVAL_LLM_TIMEOUT",
        "EVAL_QUERY_TOP_K",
        "EVAL_MAX_CONCURRENT",
        "EVAL_LLM_MODEL",
        "EVAL_LLM_REASONING_EFFORT",
    ):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("EVAL_LLM_BINDING_API_KEY", "test-key")

    llm_kwargs = {}
    query_payloads = []

    def fake_chat_openai(**kwargs):
        llm_kwargs.update(kwargs)

    def lightrag_api(request):
        query_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"response": "an answer", "references": [{"content": ["a context"]}]},
        )

    class _Results:
        def to_pandas(self):
            return pd.DataFrame([dict.fromkeys(_METRIC_COLUMNS, 0.5)])

    _patch_ragas_stack(monkeypatch, _Results())
    monkeypatch.setattr(module, "RAGAS_AVAILABLE", True)
    monkeypatch.setattr(module, "ChatOpenAI", fake_chat_openai, raising=False)
    monkeypatch.setattr(
        module, "OpenAIEmbeddings", lambda **kwargs: None, raising=False
    )
    monkeypatch.setattr(module, "LangchainLLMWrapper", lambda **kwargs: None)
    # run() builds its own HTTP client: answer its requests in process.
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        functools.partial(
            httpx.AsyncClient, transport=httpx.MockTransport(lightrag_api)
        ),
    )
    # __init__ creates results/ next to the module: keep it out of the source tree.
    monkeypatch.setattr(module, "__file__", str(tmp_path / "eval_rag_quality.py"))
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps({"test_cases": [{"question": "q", "ground_truth": "gt"}]}),
        encoding="utf-8",
    )

    evaluator = RAGEvaluator(
        test_dataset_path=dataset_path, rag_api_url="http://lightrag.test"
    )
    summary = await evaluator.run()

    assert (llm_kwargs["max_retries"], llm_kwargs["request_timeout"]) == (5, 180)
    assert (llm_kwargs["model"], llm_kwargs["reasoning_effort"]) == (
        "gpt-6-luna",
        "none",
    )
    assert [payload["top_k"] for payload in query_payloads] == [10]
    assert summary["benchmark_stats"]["successful_tests"] == 1


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        # Another model may not accept reasoning_effort: nothing is sent.
        ("gpt-6-sol", None, ("gpt-6-sol", None)),
        ("gpt-6-sol", "none", ("gpt-6-sol", "none")),
        # An explicit effort replaces the default model's "none".
        (None, "low", ("gpt-6-luna", "low")),
    ],
)
def test_judge_reasoning_effort_follows_the_selected_model(
    tmp_path, monkeypatch, model, effort, expected
):
    for key, value in (
        ("EVAL_LLM_MODEL", model),
        ("EVAL_LLM_REASONING_EFFORT", effort),
    ):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setenv("EVAL_LLM_BINDING_API_KEY", "test-key")
    llm_kwargs = {}
    monkeypatch.setattr(module, "RAGAS_AVAILABLE", True)
    monkeypatch.setattr(
        module, "ChatOpenAI", lambda **kwargs: llm_kwargs.update(kwargs), raising=False
    )
    monkeypatch.setattr(
        module, "OpenAIEmbeddings", lambda **kwargs: None, raising=False
    )
    monkeypatch.setattr(module, "LangchainLLMWrapper", lambda **kwargs: None)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "eval_rag_quality.py"))
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps({"test_cases": [{"question": "q", "ground_truth": "gt"}]}),
        encoding="utf-8",
    )

    RAGEvaluator(test_dataset_path=dataset_path, rag_api_url="http://lightrag.test")

    assert (llm_kwargs["model"], llm_kwargs.get("reasoning_effort")) == expected


async def test_run_rejects_a_non_positive_eval_max_concurrent(monkeypatch):
    """EVAL_MAX_CONCURRENT=0 must fail fast, not hang.

    The value sizes the semaphores every test case waits on, so with 0 none
    of them could start and run() never returned. The short ``wait_for`` is
    what distinguishes "raised" from "hung".
    """
    monkeypatch.setenv("EVAL_MAX_CONCURRENT", "0")
    evaluator = object.__new__(RAGEvaluator)
    evaluator.test_cases = [{"question": "q", "ground_truth": "gt"}]

    with pytest.raises(ValueError, match="EVAL_MAX_CONCURRENT must be >= 1"):
        await asyncio.wait_for(evaluator.run(), timeout=5)
