#!/usr/bin/env python3
"""Offline retrieval checks for samples or saved /query/data responses.

Rank the bundled samples lexically or analyze previously recorded chunk IDs.
Both paths run without a server, embeddings, an LLM or RAGAS.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVAL_DIR / "sample_dataset.json"
DEFAULT_DOCS_DIR = EVAL_DIR / "sample_documents"
DEFAULT_ORACLE = EVAL_DIR / "sample_retrieval_oracle.json"

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "to",
    "what",
    "with",
}


@dataclass
class Document:
    name: str
    tokens: Counter[str]


@dataclass
class QueryResult:
    question: str
    expected: list[str]
    ranked: list[str]

    def recall_at(self, top_k: int) -> float:
        expected = set(self.expected)
        hits = expected & set(self.ranked[:top_k])
        return len(hits) / len(expected)

    def reciprocal_rank(self) -> float:
        for rank, document in enumerate(self.ranked, start=1):
            if document in self.expected:
                return 1 / rank
        return 0.0


# CJK text (kana, the ideograph blocks, Hangul syllables) has no word
# boundaries a word pattern could split on without a dictionary: Chinese and
# Japanese use no spaces, and Korean attaches particles to its words. A run of
# it is therefore indexed as overlapping character bigrams, as Lucene's CJK
# analyzer does.
#
# The kana ranges leave out U+30A0 and the katakana middle dot U+30FB, which
# are punctuation, so "\u30c7\u30fc\u30bf\u30fb\u30d9\u30fc\u30b9" yields no bigram spanning the dot. The
# iteration mark U+3005 is kept because it is part of words such as "\u4eba\u3005".
# Planes 2 and 3 hold only CJK ideographs (Extension B onwards).
_CJK_CHARS = (
    "\u3005"
    "\u3041-\u309f"
    "\u30a1-\u30fa\u30fc-\u30ff"
    "\u3400-\u4dbf\u4e00-\u9fff"
    "\uac00-\ud7af"
    "\uf900-\ufaff"
    "\U00020000-\U0003ffff"
)
_CJK_CHAR = re.compile(f"[{_CJK_CHARS}]")


def _combining_mark_ranges() -> str:
    """Return a character-class body for the combining marks outside CJK.

    `\\w` leaves out marks (Unicode category M), so without them a word in
    Devanagari, Arabic with vowel signs, or Thai breaks at every mark. Marks
    exist only in planes 0, 1 and 14.
    """
    ranges: list[str] = []
    start = previous = None
    for codepoint in (*range(0x20000), *range(0xE0000, 0xE1000)):
        char = chr(codepoint)
        is_mark = unicodedata.category(char)[0] == "M" and not _CJK_CHAR.match(char)
        if is_mark and start is not None and codepoint == previous + 1:
            previous = codepoint
            continue
        if start is not None:
            ranges.append(f"{re.escape(chr(start))}-{re.escape(chr(previous))}")
            start = None
        if is_mark:
            start = previous = codepoint
    if start is not None:
        ranges.append(f"{re.escape(chr(start))}-{re.escape(chr(previous))}")
    return "".join(ranges)


# A word is a run of letters and digits outside CJK, with the combining marks
# that follow them. CJK is excluded from it so a mixed run like "Поиск图谱"
# splits, and "_" so snake_case splits as it did with the old ASCII pattern.
_WORD_START = rf"[^\W_{_CJK_CHARS}]"
_TOKEN_PATTERN = re.compile(
    rf"(?P<cjk>[{_CJK_CHARS}]+)"
    rf"|{_WORD_START}(?:{_WORD_START}|[{_combining_mark_ranges()}])*"
)


def tokenize(text: str, *, index_characters: bool = False) -> list[str]:
    """Split text into ranking terms.

    Text is NFKC-normalized first, so full-width ASCII ("\uff32\uff21\uff27") matches its
    ASCII form and half-width katakana matches full-width katakana. Words of
    letters and digits outside CJK, with their combining marks, are kept unless
    they are stopwords or a single character. A run of CJK characters becomes
    its overlapping bigrams; a lone CJK character is kept as is, since one
    ideograph is often a whole word. Other scripts written without spaces
    (Thai, Lao, Khmer, Myanmar) are not segmented: a run between spaces is one
    term.

    With ``index_characters`` (used for documents, not queries), each
    character of a longer CJK run is kept as well, so a one-character query
    such as "\u94dc" still matches "\u94dc\u4ef7\u4e0a\u6da8". Queries
    keep bigrams only, so a multi-character query is scored as before.
    """
    tokens: list[str] = []
    normalized = unicodedata.normalize("NFKC", text).lower()
    for match in _TOKEN_PATTERN.finditer(normalized):
        run = match.group()
        if match.lastgroup != "cjk":
            if run not in STOPWORDS and len(run) > 1:
                tokens.append(run)
        elif len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
            if index_characters:
                tokens.extend(run)
    return tokens


def load_cases(dataset_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = payload.get("test_cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list):
        raise ValueError(f"{dataset_path} must contain a test_cases list")
    for case_index, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(
                f"{dataset_path}: test case {case_index} must be an object"
            )
    return cases


def load_oracle(oracle_path: Path) -> dict[str, list[str]]:
    payload = json.loads(oracle_path.read_text(encoding="utf-8"))
    entries = payload.get("oracle") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{oracle_path} must contain an oracle list")

    oracle: dict[str, list[str]] = {}
    for entry_index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(
                f"{oracle_path}: oracle entry {entry_index} must be an object"
            )

        question = entry.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"{oracle_path}: oracle entry {entry_index} needs a non-empty question string"
            )
        question = question.strip()

        expected = entry.get("expected_documents")
        if (
            not isinstance(expected, list)
            or not expected
            or any(
                not isinstance(document, str) or not document.strip()
                for document in expected
            )
        ):
            raise ValueError(
                f"{oracle_path}: oracle entry {entry_index} needs a non-empty list "
                "of non-empty strings in expected_documents"
            )
        if question in oracle:
            raise ValueError(
                f"{oracle_path}: oracle entry {entry_index} repeats question "
                f"{question!r}"
            )
        oracle[question] = expected
    return oracle


def load_documents(docs_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        documents.append(
            Document(
                name=path.name,
                tokens=Counter(
                    tokenize(path.read_text(encoding="utf-8"), index_characters=True)
                ),
            )
        )
    if not documents:
        raise ValueError(f"No markdown sample documents found in {docs_dir}")
    return documents


def inverse_document_frequency(documents: list[Document]) -> dict[str, float]:
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(document.tokens.keys())
    doc_count = len(documents)
    return {
        token: math.log((doc_count + 1) / (frequency + 1)) + 1
        for token, frequency in document_frequency.items()
    }


def score_query(
    query_tokens: list[str],
    document: Document,
    idf: dict[str, float],
) -> float:
    score = 0.0
    for token in query_tokens:
        if token in document.tokens:
            score += (1 + math.log(document.tokens[token])) * idf.get(token, 0.0)
    return score


def audit_samples(
    cases: list[dict[str, Any]],
    oracle: dict[str, list[str]],
    documents: list[Document],
) -> list[QueryResult]:
    idf = inverse_document_frequency(documents)
    results: list[QueryResult] = []

    for case in cases:
        question = str(case.get("question", "")).strip()
        if question not in oracle:
            raise ValueError(f"No oracle entry for question: {question}")

        query_tokens = tokenize(question)
        scored_documents = [
            (score_query(query_tokens, document, idf), document)
            for document in documents
        ]
        ranked = [
            document
            for score, document in sorted(
                scored_documents,
                key=lambda item: (-item[0], item[1].name),
            )
            if score > 0
        ]
        results.append(
            QueryResult(
                question=question,
                expected=oracle[question],
                ranked=[document.name for document in ranked],
            )
        )
    return results


def summarize(results: list[QueryResult], top_k: int) -> dict[str, Any]:
    if not results:
        raise ValueError("No query results to summarize")
    recalls = [result.recall_at(top_k) for result in results]
    reciprocal_ranks = [result.reciprocal_rank() for result in results]
    return {
        "queries": len(results),
        "top_k": top_k,
        "average_recall_at_k": sum(recalls) / len(recalls),
        "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "full_recall_queries": sum(recall == 1.0 for recall in recalls),
        "no_hit_queries": sum(recall == 0.0 for recall in recalls),
    }


def print_report(results: list[QueryResult], top_k: int) -> None:
    summary = summarize(results, top_k)
    print("LightRAG sample retrieval check")
    print(f"Queries: {summary['queries']}")
    print(f"Top-k: {summary['top_k']}")
    print(f"Average recall@k: {summary['average_recall_at_k']:.3f}")
    print(f"Mean reciprocal rank: {summary['mean_reciprocal_rank']:.3f}")
    print(f"Full-recall queries: {summary['full_recall_queries']}/{summary['queries']}")
    print(f"No-hit queries: {summary['no_hit_queries']}")
    print()
    for index, result in enumerate(results, start=1):
        top_docs = ", ".join(result.ranked[:top_k])
        expected = ", ".join(result.expected)
        print(f"{index}. recall@{top_k}={result.recall_at(top_k):.3f}")
        print(f"   expected: {expected}")
        print(f"   top docs: {top_docs}")


# A missing key is a skipped stage. JSON object order carries no information.
_STAGES = (
    "retrieved",
    "merged",
    "after_rerank_top_n",
    "after_rerank",
    "after_top_k",
    "after_token_truncation",
    "final_context",
)


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _index_questions(batch: dict, field: str) -> dict[str, dict]:
    rows = batch.get(field)
    if not isinstance(rows, list):
        raise ValueError(f"expected a {field} list")
    questions = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not _valid_id(row.get("question_id")):
            raise ValueError(f"{field} entry {index} needs a question_id")
        if row.get("snapshot_id", batch["snapshot_id"]) != batch["snapshot_id"]:
            raise ValueError("snapshot_id mismatch")
        key = row["question_id"]
        if key in questions:
            raise ValueError(f"{field} entry {index} has a duplicate question_id")
        questions[key] = row
    return questions


def _read_trace(response: dict) -> tuple[str, dict[str, set[str]]]:
    """Read an opted-in /query/data response without treating missing data as a miss."""
    metadata = response.get("metadata")
    if not isinstance(metadata, dict):
        return "missing_trace", {}
    # A query that stops before search (no keywords) also has no trace.
    if "retrieval_diagnostics" not in metadata:
        return "missing_trace", {}

    diag = metadata["retrieval_diagnostics"]
    if not isinstance(diag, dict) or not isinstance(diag.get("stages"), dict):
        return "invalid_trace", {}
    stages = diag["stages"]
    if stages.keys() - _STAGES[1:]:
        return "invalid_trace", {}
    observed = {}
    if "retrieved" in diag:
        hits = diag["retrieved"]
        if not isinstance(hits, list) or not all(
            isinstance(hit, dict) and _valid_id(hit.get("chunk_id")) for hit in hits
        ):
            return "invalid_trace", {}
        observed["retrieved"] = {hit["chunk_id"] for hit in hits}
        if not stages and not hits:
            return "no_hits", observed

    previous = observed.get("retrieved")
    for stage in _STAGES[1:]:
        if stage not in stages:
            continue
        ids = stages[stage]
        if not isinstance(ids, list) or not all(map(_valid_id, ids)):
            return "invalid_trace", {}
        current = set(ids)
        if previous is not None and not current <= previous:
            return "invalid_trace", {}
        # Without a reranker the score-filter snapshot is a pass-through.
        if (
            stage == "after_rerank"
            and "after_rerank_top_n" not in stages
            and previous is not None
            and current != previous
        ):
            return "invalid_trace", {}
        observed[stage] = current
        previous = current

    if not observed:
        return "missing_trace", {}
    if stages.get("final_context") == [] and all(
        ids for name, ids in stages.items() if name != "final_context"
    ):
        return "budget_exhausted", observed
    return "traced", observed


def _attribute_losses(
    question_id: str,
    labels: list[str],
    observed: dict[str, set[str]],
    stages: dict[str, dict],
) -> dict[str, str]:
    """Count first losses among known entrants and return outcomes by chunk ID."""
    evidence = dict.fromkeys(labels, "unknown")
    remaining = set(evidence)
    # A partial capture shows later losses but cannot establish who
    # entered its first stage. A prompt-only budget failure can likewise
    # precede graph selection, so unseen labels remain unknown.
    prompt_only = (
        observed.keys() == {"retrieved", "final_context"}
        and not observed["final_context"]
    )
    for index, (name, ids) in enumerate(observed.items()):
        stats = stages[name]
        stats["observed_questions"] += 1
        if index == 0 and (name != "retrieved" or prompt_only):
            remaining &= ids
            continue
        stats["entered"] += len(remaining)
        lost = remaining - ids
        if lost:
            stats["lost"] += len(lost)
            stats["lost_question_ids"].append(question_id)
            outcome = "not_retrieved" if name == "retrieved" else name
            evidence.update(dict.fromkeys(lost, outcome))
        remaining &= ids
    if "final_context" in observed:
        evidence.update(dict.fromkeys(remaining, "retained"))

    return evidence


def _evidence_labels(key: str, case: dict) -> tuple[list[str], dict[str, list[str]]]:
    """Use the union of a question's alternatives for ordinary chunk diagnostics."""
    labels = case.get("expected_chunk_ids", [])
    if not isinstance(labels, list) or not all(map(_valid_id, labels)):
        raise ValueError(
            f"{key}: expected_chunk_ids must be a list of non-blank strings"
        )
    groups = case.get("expected_evidence_groups", {})
    if "expected_evidence_groups" in case:
        if "expected_chunk_ids" in case:
            raise ValueError(
                f"{key}: use either expected_chunk_ids or expected_evidence_groups"
            )
        if (
            not isinstance(groups, dict)
            or not groups
            or not all(
                _valid_id(group)
                and isinstance(ids, list)
                and ids
                and all(map(_valid_id, ids))
                for group, ids in groups.items()
            )
        ):
            raise ValueError(
                f"{key}: expected_evidence_groups needs non-blank group IDs "
                "and non-empty lists of chunk IDs"
            )
        labels = [cid for ids in groups.values() for cid in ids]
    return labels, groups


def _group_outcome(alternatives: list[str], evidence: dict[str, str]) -> str:
    """A fact survives until its last supporting chunk drops out."""
    outcomes = {evidence[cid] for cid in alternatives}
    if "retained" in outcomes:
        return "retained"
    if "unknown" in outcomes:
        return "unknown"
    # A label absent from the initial candidates was lost before every
    # later stage. Trace keys may arrive in any order.
    for stage in reversed(_STAGES[1:]):
        if stage in outcomes:
            return stage
    return "not_retrieved"


def diagnose_evidence(dataset: dict, traces: dict) -> dict[str, Any]:
    """Match labeled chunks against a single saved run from the same index.

    Count each (question, chunk) once. Only final_context confirms retention.
    Coverage counts questions with a known outcome for every labeled chunk.
    Optional evidence groups score each required fact once. A question needs
    a known outcome for every group to enter the batch completion rate.
    """
    for batch in (dataset, traces):
        if not isinstance(batch, dict) or not _valid_id(batch.get("snapshot_id")):
            raise ValueError("expected a snapshot_id in each file")
    if dataset["snapshot_id"] != traces["snapshot_id"]:
        raise ValueError("snapshot_id mismatch")
    cases = _index_questions(dataset, "test_cases")
    responses = _index_questions(traces, "responses")
    if responses.keys() - cases.keys():
        raise ValueError("response question_id absent from dataset")

    results = {}
    totals = Counter()
    stages = {
        name: dict(entered=0, lost=0, observed_questions=0, lost_question_ids=[])
        for name in _STAGES
    }
    group_counts = Counter()
    labeled = covered = 0
    for key, case in cases.items():
        labels, groups = _evidence_labels(key, case)
        status, observed = _read_trace(responses.get(key, {}))
        if not labels:
            status = (
                "empty_labels" if "expected_chunk_ids" in case else "missing_labels"
            )
        elif key not in responses:
            status = "missing_response"
        evidence = _attribute_losses(key, labels, observed, stages) if labels else {}
        results[key] = {
            "status": status,
            "observed_stages": list(observed),
            "evidence": evidence,
        }
        if groups:
            outcomes = {
                group: _group_outcome(ids, evidence) for group, ids in groups.items()
            }
            results[key]["evidence_groups"] = outcomes
            if "unknown" in outcomes.values():
                results[key]["group_recall"] = None
                group_counts["unknown"] += 1
            else:
                retained = sum(value == "retained" for value in outcomes.values())
                results[key]["group_recall"] = retained / len(groups)
                complete = retained == len(groups)
                group_counts["complete" if complete else "incomplete"] += 1
        if evidence:
            labeled += 1
            totals.update(evidence.values())
            covered += "unknown" not in evidence.values()

    for stats in stages.values():
        stats["loss_rate"] = (
            stats["lost"] / stats["entered"] if stats["entered"] else None
        )
        stats["coverage"] = stats["observed_questions"] / labeled if labeled else None
    report = {
        "snapshot_id": dataset["snapshot_id"],
        "questions": len(cases),
        "labeled_questions": labeled,
        "coverage": covered / len(cases) if cases else None,
        "evidence": {
            "total": totals.total(),
            "retained": totals["retained"],
            "lost": sum(stage["lost"] for stage in stages.values()),
            "unknown": totals["unknown"],
        },
        "stages": stages,
        "results": results,
    }
    if group_counts:
        scored = group_counts["complete"] + group_counts["incomplete"]
        report["evidence_groups"] = {
            "complete": group_counts["complete"],
            "incomplete": group_counts["incomplete"],
            "unknown": group_counts["unknown"],
            "complete_rate": group_counts["complete"] / scored if scored else None,
        }
    return report


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check sample retrieval or analyze saved LightRAG retrieval diagnostics."
    )
    parser.add_argument(
        "--dataset", help="Sample questions or labeled cases for --diagnostics."
    )
    parser.add_argument(
        "--diagnostics",
        metavar="FILE",
        help="Report where labeled chunks from --dataset were lost in saved /query/data responses.",
    )
    parser.add_argument("--docs-dir")
    parser.add_argument("--oracle")
    parser.add_argument("--top-k", type=int)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero unless every sample query has full recall@k.",
    )
    args = parser.parse_args(argv)
    if args.diagnostics is not None:
        if not args.dataset:
            parser.error("--diagnostics requires --dataset")
        if args.strict or any(
            item is not None for item in (args.docs_dir, args.oracle, args.top_k)
        ):
            parser.error("--diagnostics cannot be combined with sample ranking options")
    else:
        if args.dataset is None:
            args.dataset = str(DEFAULT_DATASET)
        if args.docs_dir is None:
            args.docs_dir = str(DEFAULT_DOCS_DIR)
        if args.oracle is None:
            args.oracle = str(DEFAULT_ORACLE)
    args.top_k = 2 if args.top_k is None else args.top_k
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if args.top_k <= 0:
        print("--top-k must be positive", file=sys.stderr)
        return 2

    try:
        if args.diagnostics is not None:
            report = diagnose_evidence(
                json.loads(Path(args.dataset).expanduser().read_text(encoding="utf-8")),
                json.loads(
                    Path(args.diagnostics).expanduser().read_text(encoding="utf-8")
                ),
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        cases = load_cases(Path(args.dataset).expanduser())
        oracle = load_oracle(Path(args.oracle).expanduser())
        documents = load_documents(Path(args.docs_dir).expanduser())
        results = audit_samples(cases, oracle, documents)
        print_report(results, args.top_k)
        summary = summarize(results, args.top_k)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Sample retrieval check failed: {exc}", file=sys.stderr)
        return 2

    if args.strict and summary["full_recall_queries"] != summary["queries"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
