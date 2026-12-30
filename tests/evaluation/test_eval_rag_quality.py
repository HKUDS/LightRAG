import asyncio
import builtins
import csv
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
            "expected_sources": [],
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
        pytest.param([], "expected a JSON object at the root", id="array_at_root"),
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
            {
                "test_cases": [
                    {**_VALID_DATASET_CASE, "case_id": "a"},
                    {
                        **_VALID_DATASET_CASE,
                        "case_id": "b",
                        "expected_sources": "A.md",
                    },
                ]
            },
            "test case 2 expected_sources must be a list of non-empty strings",
            id="source_judgments_string",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "expected_sources": None}]},
            "test case 1 expected_sources must be a list of non-empty strings",
            id="source_judgments_null",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "expected_sources": [1, None]}]},
            "test case 1 expected_sources must be a list of non-empty strings",
            id="source_key_not_a_string",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "expected_sources": ["A.md", ""]}]},
            "test case 1 expected_sources must be a list of non-empty strings",
            id="source_key_empty",
        ),
        pytest.param(
            {"test_cases": [{**_VALID_DATASET_CASE, "expected_sources": [" "]}]},
            "test case 1 expected_sources must be a list of non-empty strings",
            id="source_key_blank",
        ),
        pytest.param(
            {
                "test_cases": [
                    _VALID_DATASET_CASE,
                    {"question": "A second question?", "ground_truth": "  "},
                ]
            },
            "test case 2 must provide a non-blank string for 'ground_truth'",
            id="blank_ground_truth_in_second_case",
        ),
        pytest.param(
            {
                "test_cases": [
                    {
                        **_VALID_DATASET_CASE,
                        "expected_sources": ["A.md"],
                        "source_judgments_exhaustive": "false",
                    }
                ]
            },
            "test case 1 source_judgments_exhaustive must be true or false",
            id="exhaustive_flag_not_a_boolean",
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

    # evaluate_single_case waits 0.05 s for the real tqdm to claim its screen
    # line; the stub has none, so yield to the loop without the wall-clock wait.
    real_sleep = asyncio.sleep

    async def sleep_without_waiting(delay, result=None):
        return await real_sleep(0, result)

    monkeypatch.setattr(module.asyncio, "sleep", sleep_without_waiting)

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
    client=None,
    ragas_results=None,
) -> dict:
    """Run evaluate_single_case with RAGAS stubbed to return ``scores``."""

    class _FakeResults:
        def to_pandas(self):
            return pd.DataFrame([{name: scores[name] for name in _METRIC_COLUMNS}])

    _patch_ragas_stack(
        monkeypatch, _FakeResults() if ragas_results is None else ragas_results
    )

    evaluator = object.__new__(RAGEvaluator)
    evaluator.eval_llm = None
    evaluator.eval_embeddings = None
    if generate_response is not None:
        evaluator.generate_rag_response = generate_response
    evaluator.rag_api_url = "http://lightrag.test"

    position_pool = asyncio.Queue()
    position_pool.put_nowait(0)
    return await evaluator.evaluate_single_case(
        1,
        test_case or {"question": "q", "ground_truth": "gt"},
        asyncio.Semaphore(1),
        asyncio.Semaphore(1),
        client,
        {"completed": 0},
        position_pool,
        asyncio.Lock(),
    )


async def failing_generation(question, client):
    raise RuntimeError("generation failed")


class _RaisingResults:
    def to_pandas(self):
        raise RuntimeError("ragas evaluation failed")


@pytest.mark.parametrize(
    ("generate_response", "ragas_results", "error_message"),
    [
        pytest.param(
            failing_generation, None, "generation failed", id="generation_error"
        ),
        pytest.param(
            fake_generate_rag_response,
            _RaisingResults(),
            "ragas evaluation failed",
            id="ragas_error",
        ),
    ],
)
async def test_failed_case_keeps_the_dataset_metadata(
    tmp_path, monkeypatch, generate_response, ragas_results, error_message
):
    """A case that fails in either stage stays attributable in every export."""
    result = await _evaluate_one_case(
        monkeypatch,
        dict.fromkeys(_METRIC_COLUMNS, 0.8),
        {
            "question": "q",
            "ground_truth": "gt",
            "project": "projA",
            "case_id": "case-007",
        },
        generate_response=generate_response,
        ragas_results=ragas_results,
    )

    assert result["case_id"] == "case-007"
    assert result["project"] == "projA"
    assert result["error"] == error_message
    assert result["metrics"] == {}
    assert result["ragas_score"] == 0

    exporter = object.__new__(RAGEvaluator)
    exporter.results_dir = tmp_path
    path = exporter._export_to_csv([result], "sample")
    with path.open(newline="", encoding="utf-8") as file:
        header, row = list(csv.reader(file))

    assert row[header.index("project")] == "projA"
    assert row[header.index("status")] == "error"


async def test_all_nan_metrics_is_a_failed_case_not_a_zero_score(monkeypatch):
    result = await _evaluate_one_case(
        monkeypatch,
        dict.fromkeys(_METRIC_COLUMNS, NAN),
        {"question": "q", "ground_truth": "gt", "expected_sources": ["A.md"]},
    )

    assert "source_coverage" not in result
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
    (
        "scores",
        "successful_tests",
        "average_ragas_score",
        "written_metrics",
        "coverage_stats",
    ),
    [
        pytest.param(
            dict.fromkeys(_METRIC_COLUMNS, NAN), 0, 0.0, {}, None, id="all_nan"
        ),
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
            {
                "judged_tests": 1,
                "average_document_recall": 0.5,
                "all_required_documents_hit_rate": 0.0,
                "average_document_precision": 0.3333,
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
    coverage_stats,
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
    The case carries source judgments, so run() also walks the coverage
    table and summary lines; only the scored case reports coverage.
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
        {
            "question": "q",
            "ground_truth": "gt",
            "project": "p",
            "case_id": "case-007",
            "expected_sources": ["A.md", "B.md"],
            "source_judgments_exhaustive": True,
        }
    ]

    async def generate_with_references(question, client):
        return {
            "answer": "an answer",
            "contexts": ["a context"],
            "references": [
                {"reference_id": str(idx), "file_path": path, "content": []}
                for idx, path in enumerate(["A.md", "C.md", "D.md"], 1)
            ],
        }

    evaluator.generate_rag_response = generate_with_references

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
    assert stats.get("source_coverage") == coverage_stats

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


# --- Optional source-document coverage -------------------------------------


def _reference(file_path, *chunks, reference_id="1"):
    return {
        "reference_id": reference_id,
        "file_path": file_path,
        "content": list(chunks),
    }


def _mock_api(payload):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    )


@pytest.mark.parametrize(
    ("payload", "contexts", "references"),
    [
        pytest.param(
            {
                "response": "an answer",
                "references": [
                    _reference("A.md", "a1", "a2"),
                    _reference("C.md", "c1", reference_id="2"),
                ],
            },
            ["a1", "a2", "c1"],
            [
                _reference("A.md", "a1", "a2"),
                _reference("C.md", "c1", reference_id="2"),
            ],
            id="grouped_chunk_contexts",
        ),
        pytest.param({"response": "an answer"}, [], [], id="no_references_field"),
    ],
)
async def test_generate_rag_response_preserves_reference_identities_and_contexts(
    payload, contexts, references, lightrag_log_records
):
    evaluator = object.__new__(RAGEvaluator)
    evaluator.rag_api_url = "http://lightrag.test"

    async with _mock_api(payload) as client:
        responses = [
            await evaluator.generate_rag_response("q", client) for _ in range(2)
        ]

    expected = {"answer": "an answer", "contexts": contexts, "references": references}
    assert responses == [expected, expected]
    # A server without chunk_indices is reported once per run, not per answer.
    warnings = [r for r in lightrag_log_records if "chunk_indices" in r.getMessage()]
    assert len(warnings) == (1 if len(references) > 1 else 0)


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        pytest.param([[0], [1, 2]], "match the content length", id="count_mismatch"),
        pytest.param(
            [[0, 1], None], "match the content length", id="null_with_content"
        ),
        pytest.param([[0, 1], [1]], "unique non-negative", id="duplicate"),
        pytest.param([[0, -1], [2]], "unique non-negative", id="negative"),
    ],
)
async def test_generate_rag_response_rejects_inconsistent_chunk_indices(
    indices, message
):
    evaluator = object.__new__(RAGEvaluator)
    evaluator.rag_api_url = "http://lightrag.test"
    payload = {
        "response": "an answer",
        "references": [
            {**_reference("A.md", "a1", "a2"), "chunk_indices": indices[0]},
            {**_reference("B.md", "b1", reference_id="2"), "chunk_indices": indices[1]},
        ],
    }

    async with _mock_api(payload) as client:
        with pytest.raises(Exception, match=message):
            await evaluator.generate_rag_response("q", client)


@pytest.mark.parametrize(
    ("files", "expected_sources", "judged_keys", "retrieved_keys", "recall", "all_hit"),
    [
        pytest.param(
            ["A.md", "C.md"],
            ["A.md", "B.md"],
            ["A.md", "B.md"],
            ["A.md", "C.md"],
            0.5,
            False,
            id="one_required_document_missing",
        ),
        pytest.param(
            ["A.md", "A.md"],
            ["A.md", "A.md"],
            ["A.md"],
            ["A.md"],
            1.0,
            True,
            id="deduplicate_judgments_and_references",
        ),
        pytest.param(
            ["A.md"],
            [],
            [],
            ["A.md"],
            None,
            True,
            id="empty_judgment",
        ),
        pytest.param(
            [],
            ["A.md"],
            ["A.md"],
            [],
            0.0,
            False,
            id="no_references",
        ),
        pytest.param(
            ["folder/A.md", "folder\\B.md"],
            ["folder\\A.md", "folder/B.md"],
            ["folder/A.md", "folder/B.md"],
            ["folder/A.md", "folder/B.md"],
            1.0,
            True,
            id="normalize_only_separators_on_both_sides",
        ),
        pytest.param(
            ["A.md"],
            ["docs/A.md"],
            ["docs/A.md"],
            ["A.md"],
            0.0,
            False,
            id="expected_directory_does_not_match_api_basename",
        ),
        pytest.param(
            ["docs/A.md"],
            ["/docs/A.md", "./docs/A.md", "A.md", "docs/a.md"],
            ["/docs/A.md", "./docs/A.md", "A.md", "docs/a.md"],
            ["docs/A.md"],
            0.0,
            False,
            id="keep_case_and_path_components",
        ),
        pytest.param(
            [None],
            ["1"],
            ["1"],
            [],
            0.0,
            False,
            id="reference_id_is_not_a_document_key",
        ),
    ],
)
async def test_source_coverage_counts_distinct_documents(
    monkeypatch, files, expected_sources, judged_keys, retrieved_keys, recall, all_hit
):
    payload = {
        "response": "an answer",
        "references": [
            _reference(file, f"chunk {idx}", reference_id=str(idx))
            for idx, file in enumerate(files, 1)
        ],
    }
    async with _mock_api(payload) as client:
        result = await _evaluate_one_case(
            monkeypatch,
            dict.fromkeys(_METRIC_COLUMNS, 0.8),
            {
                "question": "q",
                "ground_truth": "gt",
                "expected_sources": expected_sources,
            },
            generate_response=None,
            client=client,
        )

    assert result["source_coverage"] == {
        "expected_sources": judged_keys,
        "retrieved_sources": retrieved_keys,
        "document_recall": recall,
        "all_required_documents_hit": all_hit,
    }


async def test_source_coverage_absent_judgments_add_no_coverage_block(monkeypatch):
    result = await _evaluate_one_case(
        monkeypatch,
        dict.fromkeys(_METRIC_COLUMNS, 0.8),
        # The exhaustive flag alone is not a judgment.
        {"question": "q", "ground_truth": "gt", "source_judgments_exhaustive": True},
    )

    assert "source_coverage" not in result
    assert result["metrics"] != {}


def test_source_coverage_precision_is_undefined_when_nothing_is_retrieved():
    evaluator = object.__new__(RAGEvaluator)
    coverage = evaluator._calculate_source_coverage(
        {"expected_sources": ["A.md"], "source_judgments_exhaustive": True}, []
    )

    # Reported, but as None: 1.0 here would inflate the average precision.
    assert coverage["document_precision"] is None
    assert coverage["document_recall"] == 0.0


def test_benchmark_stats_aggregate_source_coverage_only_for_judged_cases():
    evaluator = object.__new__(RAGEvaluator)
    unjudged = {"metrics": {"faithfulness": 0.8}, "ragas_score": 0.8}
    judged = [
        {
            **unjudged,
            "source_coverage": {
                "document_recall": recall,
                "all_required_documents_hit": all_hit,
                "document_precision": precision,
            },
        }
        for recall, all_hit, precision in [
            (1.0, True, 0.5),
            (0.0, False, 0.0),
            # An empty judgment: no recall to average, but it counts as a hit.
            (None, True, None),
        ]
    ]

    stats = evaluator._calculate_benchmark_stats([*judged, unjudged])

    assert stats["source_coverage"] == {
        "judged_tests": 3,
        "average_document_recall": 0.5,
        "all_required_documents_hit_rate": 0.6667,
        "average_document_precision": 0.25,
    }
    assert "source_coverage" not in evaluator._calculate_benchmark_stats([unjudged])


@pytest.mark.parametrize("with_coverage", [False, True], ids=["legacy", "judged"])
def test_export_csv_writes_coverage_columns_only_for_judged_results(
    tmp_path, with_coverage
):
    evaluator = object.__new__(RAGEvaluator)
    evaluator.results_dir = tmp_path
    results = [{"question": "Unjudged"}]
    if with_coverage:
        results.extend(
            [
                {
                    "question": "Judged and hit",
                    "source_coverage": {
                        "document_recall": 1.0,
                        "all_required_documents_hit": True,
                        "document_precision": 0.5,
                    },
                },
                {
                    "question": "Judged and missed",
                    "source_coverage": {
                        "document_recall": 0.0,
                        "all_required_documents_hit": False,
                        "document_precision": None,
                    },
                },
            ]
        )

    path = evaluator._export_to_csv(results, "sample")
    with path.open(newline="", encoding="utf-8") as file:
        header, *rows = csv.reader(file)

    assert header[:10] == [
        "test_number",
        "question",
        "project",
        "faithfulness",
        "answer_relevance",
        "context_recall",
        "context_precision",
        "ragas_score",
        "status",
        "timestamp",
    ]
    assert header[10:] == (
        ["document_recall", "all_required_documents_hit", "document_precision"]
        if with_coverage
        else []
    )
    assert [row[10:] for row in rows] == (
        [["", "", ""], ["1.0000", "true", "0.5000"], ["0.0000", "false", ""]]
        if with_coverage
        else [[]]
    )
