import json
import os
import tempfile
import unittest
from pathlib import Path

import pytest

from lightrag.evaluation.offline_retrieval_check import (
    QueryResult,
    audit_samples,
    diagnose_evidence,
    load_cases,
    load_documents,
    load_oracle,
    main,
    summarize,
    tokenize,
)

pytestmark = pytest.mark.offline


class OfflineRetrievalCheckTests(unittest.TestCase):
    def test_recall_at_ignores_duplicate_expected_documents(self):
        # Oracle data can list the same expected document twice. The single
        # relevant document is retrieved, so recall should be 1.0, not
        # deflated by counting the duplicate in the denominator.
        result = QueryResult(
            question="dup",
            expected=["alpha.md", "alpha.md"],
            ranked=["alpha.md", "beta.md"],
        )

        self.assertEqual(result.recall_at(2), 1.0)

    def test_expected_document_ranks_first(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            (docs_dir / "alpha.md").write_text(
                "Alpha covers vector search and filtering.",
                encoding="utf-8",
            )
            (docs_dir / "beta.md").write_text(
                "Beta covers deployment and monitoring.",
                encoding="utf-8",
            )
            dataset = root / "dataset.json"
            dataset.write_text(
                '{"test_cases":[{"question":"Which file explains vector search?"}]}',
                encoding="utf-8",
            )
            oracle = root / "oracle.json"
            oracle.write_text(
                '{"oracle":[{"question":"Which file explains vector search?",'
                '"expected_documents":["alpha.md"]}]}',
                encoding="utf-8",
            )

            results = audit_samples(
                load_cases(dataset),
                load_oracle(oracle),
                load_documents(docs_dir),
            )
            summary = summarize(results, top_k=1)

        self.assertEqual(results[0].ranked[0], "alpha.md")
        self.assertEqual(summary["queries"], 1)
        self.assertEqual(summary["average_recall_at_k"], 1.0)

    def test_zero_score_documents_do_not_count_as_hits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            (docs_dir / "alpha.md").write_text(
                "Alpha covers deployment pipelines.",
                encoding="utf-8",
            )
            (docs_dir / "beta.md").write_text(
                "Beta covers monitoring dashboards.",
                encoding="utf-8",
            )
            dataset = root / "dataset.json"
            dataset.write_text(
                '{"test_cases":[{"question":"Which file explains vector search?"}]}',
                encoding="utf-8",
            )
            oracle = root / "oracle.json"
            oracle.write_text(
                '{"oracle":[{"question":"Which file explains vector search?",'
                '"expected_documents":["alpha.md"]}]}',
                encoding="utf-8",
            )

            results = audit_samples(
                load_cases(dataset),
                load_oracle(oracle),
                load_documents(docs_dir),
            )
            summary = summarize(results, top_k=1)

        self.assertEqual(results[0].ranked, [])
        self.assertEqual(summary["average_recall_at_k"], 0.0)
        self.assertEqual(summary["no_hit_queries"], 1)

    def test_sample_oracle_has_full_recall_at_two(self):
        results = audit_samples(
            load_cases(Path("lightrag/evaluation/sample_dataset.json")),
            load_oracle(Path("lightrag/evaluation/sample_retrieval_oracle.json")),
            load_documents(Path("lightrag/evaluation/sample_documents")),
        )
        summary = summarize(results, top_k=2)

        self.assertEqual(summary["queries"], 6)
        self.assertEqual(summary["full_recall_queries"], 6)
        self.assertEqual(summary["no_hit_queries"], 0)

    def test_words_keep_their_stopword_and_length_rules(self):
        self.assertEqual(
            tokenize("What is a RAG system in 2026?"),
            ["rag", "system", "2026"],
        )
        self.assertEqual(tokenize("CAFÉ_Москва"), ["café", "москва"])
        self.assertEqual(tokenize("Поиск图谱RAG"), ["поиск", "图谱", "rag"])
        self.assertEqual(tokenize("हिन्दी العَرَبِيَّة"), ["हिन्दी", "العَرَبِيَّة"])

    def test_cjk_runs_become_overlapping_bigrams(self):
        self.assertEqual(tokenize("图检索"), ["图检", "检索"])
        self.assertEqual(
            tokenize("LightRAG支持图检索"),
            ["lightrag", "支持", "持图", "图检", "检索"],
        )
        # Documents also index each character of a longer run, so a
        # one-character query such as "铜" can match inside "铜价".
        self.assertEqual(
            tokenize("图检索", index_characters=True),
            ["图检", "检索", "图", "检", "索"],
        )

    def test_a_lone_cjk_character_is_kept(self):
        # One ideograph is often a whole word ("铜" is copper), so the rule
        # that drops single ASCII characters does not apply to it.
        self.assertEqual(tokenize("铜，价格"), ["铜", "价格"])

    def test_full_width_ascii_matches_its_ascii_form(self):
        self.assertEqual(tokenize("ＲＡＧ系统"), ["rag", "系统"])

    def test_half_width_katakana_matches_full_width(self):
        self.assertEqual(tokenize("ｶﾀｶﾅ"), tokenize("カタカナ"))
        self.assertEqual(tokenize("カタカナ"), ["カタ", "タカ", "カナ"])

    def test_katakana_middle_dot_splits_runs(self):
        self.assertEqual(
            tokenize("データ・ベース"),
            ["デー", "ータ", "ベー", "ース"],
        )

    def test_iteration_mark_stays_in_its_word(self):
        self.assertEqual(tokenize("人々"), ["人々"])

    def test_ideographs_outside_the_bmp_are_kept(self):
        # U+20000 and U+20001 are CJK Unified Ideographs Extension B.
        self.assertEqual(
            tokenize("\U00020000\U00020001图"),
            [
                "\U00020000\U00020001",
                "\U00020001图",
            ],
        )

    def test_chinese_question_ranks_the_matching_document_first(self):
        # Without CJK tokenization a Chinese question has no terms, every
        # document scores zero, and nothing is ranked at all.
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            docs_dir = root / "docs"
            docs_dir.mkdir()
            (docs_dir / "alpha.md").write_text(
                "向量检索与过滤：按元数据过滤向量检索的结果。",
                encoding="utf-8",
            )
            (docs_dir / "beta.md").write_text(
                "部署与监控：服务部署、日志和告警。",
                encoding="utf-8",
            )
            dataset = root / "dataset.json"
            dataset.write_text(
                '{"test_cases":[{"question":"哪份文档讲向量检索？"},'
                '{"question":"滤"}]}',
                encoding="utf-8",
            )
            oracle = root / "oracle.json"
            oracle.write_text(
                '{"oracle":[{"question":"哪份文档讲向量检索？",'
                '"expected_documents":["alpha.md"]},'
                '{"question":"滤","expected_documents":["alpha.md"]}]}',
                encoding="utf-8",
            )

            results = audit_samples(
                load_cases(dataset),
                load_oracle(oracle),
                load_documents(docs_dir),
            )
            summary = summarize(results, top_k=1)

        self.assertEqual(results[0].ranked, ["alpha.md"])
        # A one-character query matches inside a longer run ("过滤").
        self.assertEqual(results[1].ranked, ["alpha.md"])
        self.assertEqual(summary["average_recall_at_k"], 1.0)


_VECTOR_SEARCH = {
    "question": "Which file explains vector search?",
    "expected_documents": ["alpha.md"],
}
_ORACLE_PREFIX = [
    _VECTOR_SEARCH,
    {"question": "Where is deployment?", "expected_documents": ["beta.md"]},
]
_DATASET = {"test_cases": [{"question": _VECTOR_SEARCH["question"]}]}
_ORACLE = {"oracle": [_VECTOR_SEARCH]}
_BAD_DOCUMENTS = (
    "oracle entry 1 needs a non-empty list of non-empty strings in expected_documents"
)
_REPEATED = "oracle entry 3 repeats question 'Which file explains vector search?'"


def _oracle_with(**fields):
    return {"oracle": [_VECTOR_SEARCH | fields]}


_LABELED = {"question_id": "a", "expected_chunk_ids": ["x"]}
_LABELS = {"snapshot_id": "v1", "test_cases": [_LABELED]}
_TRACES = {"snapshot_id": "v1", "responses": []}


@pytest.mark.parametrize(
    ("dataset_payload", "oracle_payload", "diagnostic"),
    [
        pytest.param(
            _LABELS,
            dict(_TRACES, snapshot_id="v2"),
            "snapshot_id mismatch",
            id="mixed-snapshots",
        ),
        pytest.param(
            _LABELS,
            dict(_TRACES, responses=[{"question_id": "a", "snapshot_id": "v2"}]),
            "snapshot_id mismatch",
            id="mixed-snapshot-row",
        ),
        pytest.param(
            _LABELS,
            dict(_TRACES, responses=[{"question_id": "b"}]),
            "response question_id absent from dataset",
            id="unlabeled-response",
        ),
        pytest.param(
            dict(_LABELS, test_cases=[_LABELED, _LABELED]),
            _TRACES,
            "test_cases entry 2 has a duplicate question_id",
            id="duplicate-question-id",
        ),
        pytest.param(
            dict(_LABELS, test_cases=[dict(_LABELED, expected_chunk_ids="xy")]),
            _TRACES,
            "a: expected_chunk_ids must be a list of non-blank strings",
            id="string-chunk-labels",
        ),
        pytest.param(
            dict(
                _LABELS,
                test_cases=[dict(_LABELED, expected_evidence_groups={"g": ["x"]})],
            ),
            _TRACES,
            "a: use either expected_chunk_ids or expected_evidence_groups",
            id="ambiguous-labels",
        ),
        pytest.param(
            dict(
                _LABELS,
                test_cases=[
                    {"question_id": "a", "expected_evidence_groups": {"g": []}}
                ],
            ),
            _TRACES,
            "a: expected_evidence_groups needs non-blank group IDs and non-empty lists of chunk IDs",
            id="empty-alternatives",
        ),
        pytest.param(
            _DATASET, [], "oracle.json must contain an oracle list", id="array-root"
        ),
        pytest.param(
            _DATASET,
            {"oracle": [None]},
            "oracle.json: oracle entry 1 must be an object",
            id="null-entry",
        ),
        pytest.param(
            _DATASET,
            _oracle_with(question=42),
            "oracle.json: oracle entry 1 needs a non-empty question string",
            id="numeric-question",
        ),
        pytest.param(
            _DATASET,
            _oracle_with(question=" \t"),
            "oracle.json: oracle entry 1 needs a non-empty question string",
            id="blank-question",
        ),
        # A string is iterable and every character is a non-blank string, so
        # only the list check rejects it.
        pytest.param(
            _DATASET,
            _oracle_with(expected_documents="alpha.md"),
            f"oracle.json: {_BAD_DOCUMENTS}",
            id="string-documents",
        ),
        pytest.param(
            _DATASET,
            _oracle_with(expected_documents=[]),
            f"oracle.json: {_BAD_DOCUMENTS}",
            id="no-documents",
        ),
        pytest.param(
            _DATASET,
            _oracle_with(expected_documents=["alpha.md", None]),
            f"oracle.json: {_BAD_DOCUMENTS}",
            id="null-document",
        ),
        pytest.param(
            _DATASET,
            _oracle_with(expected_documents=[" "]),
            f"oracle.json: {_BAD_DOCUMENTS}",
            id="blank-document",
        ),
        pytest.param(
            _DATASET,
            {
                "oracle": [
                    *_ORACLE_PREFIX,
                    _VECTOR_SEARCH | {"expected_documents": ["beta.md"]},
                ]
            },
            f"oracle.json: {_REPEATED}",
            id="duplicate",
        ),
        pytest.param(
            _DATASET,
            {
                "oracle": [
                    *_ORACLE_PREFIX,
                    {
                        "question": " \tWhich file explains vector search?\n",
                        "expected_documents": ["beta.md"],
                    },
                ]
            },
            f"oracle.json: {_REPEATED}",
            id="duplicate-surrounding-whitespace",
        ),
        pytest.param(
            [],
            _ORACLE,
            "dataset.json must contain a test_cases list",
            id="dataset-array-root",
        ),
        pytest.param(
            {"test_cases": [_DATASET["test_cases"][0], None]},
            _ORACLE,
            "dataset.json: test case 2 must be an object",
            id="dataset-null-case",
        ),
    ],
)
def test_main_rejects_invalid_inputs(
    tmp_path, capsys, dataset_payload, oracle_payload, diagnostic
):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(dataset_payload), encoding="utf-8")
    oracle = tmp_path / "oracle.json"
    oracle.write_text(json.dumps(oracle_payload), encoding="utf-8")
    (tmp_path / "alpha.md").write_text(
        "Vector search compares embeddings.", encoding="utf-8"
    )

    if isinstance(oracle_payload, dict) and "responses" in oracle_payload:
        args = ["--diagnostics", str(oracle)]
        expected = diagnostic
    else:
        args = ["--strict", "--oracle", str(oracle), "--docs-dir", str(tmp_path)]
        expected = f"{tmp_path}{os.sep}{diagnostic}"
    exit_code = main(["--dataset", str(dataset), *args])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err == f"Sample retrieval check failed: {expected}\n"
    assert captured.out == ""


def _response(question_id, hits, **stages):
    return {
        "question_id": question_id,
        "data": {"chunks": [{"content": "private text"}]},
        "metadata": {
            "retrieval_diagnostics": {
                "retrieved": [{"chunk_id": cid} for cid in hits],
                "stages": stages,
            }
        },
    }


def test_batch_diagnostics(tmp_path, capsys):
    # The same ID can be lost at different stages for different questions.
    labels = [
        {"question_id": "a", "expected_chunk_ids": ["x", "y", "z", "z", "w"]},
        {"question_id": "b", "expected_chunk_ids": ["x", "y", "z"]},
        {"question_id": "c", "expected_sources": ["x"]},
        {"question_id": "d", "expected_chunk_ids": []},
        {"question_id": "e", "expected_chunk_ids": ["x"]},
    ]
    responses = [
        _response(
            "b",
            ["x", "y", "z"],
            final_context=[],
            after_top_k=["y", "z"],
            after_token_truncation=["z"],
            after_rerank=["x", "y", "z"],
            merged=["x", "y", "z"],
        ),
        _response(
            "a",
            ["x", "y", "z", "x"],
            final_context=["z"],
            after_rerank=["z"],
            after_rerank_top_n=["z", "y"],
            merged=["x", "y", "z"],
        ),
    ]
    dataset = tmp_path / "labels.json"
    traces = tmp_path / "responses.json"
    dataset.write_text(json.dumps(dict(_LABELS, test_cases=labels)), encoding="utf-8")
    traces.write_text(json.dumps(dict(_TRACES, responses=responses)), encoding="utf-8")
    assert main(["--dataset", str(dataset), "--diagnostics", str(traces)]) == 0
    output = capsys.readouterr().out
    assert "private text" not in output
    report = json.loads(output)
    assert "evidence_groups" not in report
    results = report["results"]
    assert results["a"]["evidence"] == {
        "x": "after_rerank_top_n",
        "y": "after_rerank",
        "z": "retained",
        "w": "not_retrieved",
    }
    assert results["b"]["evidence"] == {
        "x": "after_top_k",
        "y": "after_token_truncation",
        "z": "final_context",
    }
    assert "after_rerank_top_n" not in results["b"]["observed_stages"]
    assert results["c"]["status"] == "missing_labels"
    assert results["d"]["status"] == "empty_labels"
    assert results["e"]["evidence"] == {"x": "unknown"}
    assert report["evidence"] == {"total": 8, "lost": 6, "retained": 1, "unknown": 1}
    assert report["coverage"] == 2 / 5
    assert report["stages"]["after_rerank_top_n"] == {
        "entered": 3,
        "lost": 1,
        "loss_rate": 1 / 3,
        "observed_questions": 1,
        "coverage": 1 / 3,
        "lost_question_ids": ["a"],
    }
    assert report["stages"]["after_rerank"]["entered"] == 5
    assert report["stages"]["final_context"]["loss_rate"] == 0.5


def test_evidence_groups():
    # The same two retained slots can cover one fact or both.
    groups = {"dependency": ["x", "y", "x"], "supplier": ["z"]}
    cases = [
        {"question_id": q, "expected_evidence_groups": groups}
        for q in ("a", "b", "c", "d", "e")
    ]
    cases.append(dict(_LABELED, question_id="flat"))
    hits = ["x", "y", "z"]
    captures = [
        _response("a", hits, final_context=["x", "y"], after_top_k=["x", "y"]),
        _response("b", hits, final_context=["y", "z"]),
        _response("e", ["x"], final_context=["x"]),
        _response(
            "c",
            hits,
            after_top_k=["y", "z"],
            after_token_truncation=["z"],
            final_context=["z"],
        ),
    ]
    report = diagnose_evidence(
        dict(_LABELS, test_cases=cases), dict(_TRACES, responses=captures)
    )
    results = report["results"]
    assert results["a"]["evidence_groups"] == {
        "dependency": "retained",
        "supplier": "after_top_k",
    }
    assert results["a"]["group_recall"] == 0.5
    assert results["b"]["group_recall"] == 1
    assert results["b"]["evidence"]["x"] == "final_context"
    assert results["c"]["evidence_groups"]["dependency"] == "after_token_truncation"
    assert results["d"]["group_recall"] is None
    assert results["e"]["evidence_groups"]["supplier"] == "not_retrieved"
    assert report["evidence"]["total"] == 16
    assert "evidence_groups" not in results["flat"]
    assert report["evidence_groups"] == {
        "complete": 1,
        "incomplete": 3,
        "unknown": 1,
        "complete_rate": 1 / 4,
    }


@pytest.mark.parametrize(
    ("response", "status", "outcome"),
    [
        pytest.param(
            {
                "question_id": "a",
                "metadata": {
                    "retrieval_diagnostics": {
                        "stages": {"merged": ["x"], "after_top_k": []},
                    }
                },
            },
            "traced",
            "after_top_k",
            id="starts-at-merge",
        ),
        pytest.param(_response("a", []), "no_hits", "not_retrieved", id="empty-search"),
        pytest.param(_response("a", ["x"], merged=[]), "traced", "merged", id="merge"),
        pytest.param(
            _response(
                "a",
                ["x"],
                merged=["x"],
                after_rerank_top_n=["x"],
                after_rerank=[],
                final_context=[],
            ),
            "traced",
            "after_rerank",
            id="score-emptied-before-fit",
        ),
        pytest.param(
            _response("a", ["x"], final_context=[]),
            "budget_exhausted",
            "final_context",
            id="prompt-alone",
        ),
        pytest.param(
            _response("a", [], final_context=[]),
            "budget_exhausted",
            "unknown",
            id="budget-before-graph-picks",
        ),
        pytest.param(
            _response("a", ["x"], merged=["x"]), "traced", "unknown", id="incomplete"
        ),
        pytest.param(
            _response("a", ["x"], merged=[], final_context=["x"]),
            "invalid_trace",
            "unknown",
            id="reappearing",
        ),
        pytest.param(
            _response("a", ["x", "y"], merged=["x", "y"], after_rerank=["y"]),
            "invalid_trace",
            "unknown",
            id="filtered-without-reranker",
        ),
        pytest.param(
            _response("a", ["x"], merged=["x"], rerank=["x"], final_context=["x"]),
            "invalid_trace",
            "unknown",
            id="unknown-stage",
        ),
        pytest.param(
            {
                "question_id": "a",
                "status": "failure",
                "metadata": {"failure_reason": "no_results"},
            },
            "missing_trace",
            "unknown",
            id="stopped-before-search",
        ),
    ],
)
def test_diagnostic_outcomes(response, status, outcome):
    report = diagnose_evidence(_LABELS, dict(_TRACES, responses=[response]))
    assert report["results"]["a"]["status"] == status
    assert report["results"]["a"]["evidence"] == {"x": outcome}
    assert report["stages"]["after_token_truncation"]["loss_rate"] is None


if __name__ == "__main__":
    unittest.main()
