# 📊 RAGAS-based Evaluation Framework

## What is RAGAS?

**RAGAS** (Retrieval Augmented Generation Assessment) is a framework for reference-free evaluation of RAG systems using LLMs. RAGAS uses state-of-the-art evaluation metrics:

### Core Metrics

| Metric | What It Measures | Good Score |
| ------ | ---------------- | ---------- |
| **Faithfulness** | Is the answer factually accurate based on retrieved context? | > 0.80 |
| **Answer Relevance** | Is the answer relevant to the user's question? | > 0.80 |
| **Context Recall** | Was all relevant information retrieved from documents? | > 0.80 |
| **Context Precision** | Is retrieved context clean without irrelevant noise? | > 0.80 |
| **RAGAS Score** | Overall quality metric (average of above) | > 0.80 |

### 📁 LightRAG Evalua'tion Framework Directory Structure

```
lightrag/evaluation/
├── eval_rag_quality.py      # Main evaluation script
├── compare_eval_runs.py     # Paired comparison of exported result files
├── sample_dataset.json        # 3 test questions about LightRAG
├── sample_documents/          # Matching markdown files for testing
│   ├── 01_lightrag_overview.md
│   ├── 02_rag_architecture.md
│   ├── 03_lightrag_improvements.md
│   ├── 04_supported_databases.md
│   ├── 05_evaluation_and_deployment.md
│   └── README.md
├── __init__.py              # Package init
├── results/                 # Output directory
│   ├── results_YYYYMMDD_HHMMSS_<id>.json    # Raw metrics in JSON
│   └── results_YYYYMMDD_HHMMSS_<id>.csv     # Metrics in CSV format
└── README.md                # This file
```

**Quick Test:** Index files from `sample_documents/` into LightRAG, then run the evaluator to reproduce results (~89-100% RAGAS score per question).



## 🚀 Quick Start

### 1. Install Dependencies

Use the project's `evaluation` extra (recommended; it carries the version floor
RAGAS needs):

```bash
pip install -e ./lightrag-cli -e ".[evaluation]"
```

Or install the packages by hand, keeping the same floor on `ragas`
(see *Troubleshooting* below for why):

```bash
pip install "ragas>=0.4.4" datasets langfuse
```

### 2. Run Evaluation

**Optional offline sample retrieval check (no API/model calls):**
```bash
python lightrag/evaluation/offline_retrieval_check.py --strict
```

This checks whether the bundled sample questions can lexically retrieve their
expected sample documents before running LightRAG, embeddings, LLM calls, or
RAGAS.

To check your own corpus instead, pass `--dataset`, `--oracle` and `--docs-dir`
(a folder of Markdown files), shaped like the bundled samples. The ranker
normalizes text with NFKC (so full-width `ＲＡＧ` matches `RAG`) and indexes CJK
runs as overlapping character bigrams. Words in other scripts, such as `café`,
`поиск` or `हिन्दी`, are kept whole with their combining marks; single
characters outside CJK and common English stopwords are skipped. Thai, Lao,
Khmer and Myanmar text is not segmented: each run between spaces is one term.

The oracle JSON object contains an `oracle` array. Each entry requires a non-blank
`question` string and a non-empty `expected_documents` array of non-blank document
names. List all relevant documents for the same question in one entry. Questions
must be unique after trimming leading and trailing whitespace. Invalid or duplicate
entries are reported with their one-based position. The dataset JSON object
contains a `test_cases` array of objects. A malformed oracle or dataset exits with
code `2` before the check prints retrieval scores.

**Where did labeled passages drop out?**

For a frozen index, `--diagnostics` compares reviewed chunk IDs with saved
[`/query/data` diagnostics](../../docs/LightRAG-API-Server.md#retrieval-stage-diagnostics)
and prints an ID-only JSON report: for each labeled chunk, the first stage that
dropped it. It reads two files and never ranks samples, queries LightRAG or
calls a model.

1. Label the questions in `labels.json`. `snapshot_id` names the index the
   chunk IDs come from; the report ignores other fields such as `question`.

   ```json
   {"snapshot_id":"v1","test_cases":[
     {"question_id":"q7","question":"How do I reset the device?","expected_chunk_ids":["a","b","c"]}
   ]}
   ```

   To label without copying IDs, select reviewed passages from a text-chunk
   export of the same index (here a JSON KV export loaded as `chunks`;
   unpacking fails unless exactly one chunk matches):

   ```python
   (key,) = [
       key
       for key, row in chunks.items()
       if row["file_path"] == "manual.md" and row["chunk_order_index"] == 2
   ]
   ```

2. Save one run as `responses.json`: each full `/query/data` response with
   `include_retrieval_diagnostics: true`, plus its `question_id`. Keep failure
   responses too. For example, against a running server:

   ```python
   import json, httpx

   labels = json.load(open("labels.json"))
   responses = []
   for case in labels["test_cases"]:
       r = httpx.post(
           "http://localhost:9621/query/data",
           json={
               "query": case["question"],
               "mode": "mix",
               "include_retrieval_diagnostics": True,
           },
           timeout=300,
       )  # add headers={"X-API-Key": ...} if the server needs a key
       r.raise_for_status()
       responses.append({"question_id": case["question_id"], **r.json()})
   json.dump(
       {"snapshot_id": labels["snapshot_id"], "responses": responses},
       open("responses.json", "w"),
   )
   ```

   The report reads only `metadata.retrieval_diagnostics`, for example:

   ```json
   {"snapshot_id":"v1","responses":[
     {"question_id":"q7","metadata":{"retrieval_diagnostics":{
       "retrieved":[{"chunk_id":"a"},{"chunk_id":"b"},{"chunk_id":"c"}],
       "stages":{"merged":["a","b","c"],"after_rerank_top_n":["c","b"],
                 "after_rerank":["c"],"after_top_k":["c"],
                 "after_token_truncation":["c"],"final_context":["c"]}
     }}}
   ]}
   ```

3. Run the report:

   ```bash
   python lightrag/evaluation/offline_retrieval_check.py --dataset labels.json --diagnostics responses.json
   ```

   Here `a` misses the reranker's top-n (1 lost of 3 entering), `b` misses the
   score cutoff (1 of 2) and `c` is `retained`. Lowering the score cutoff could
   recover `b`, but not `a`.

Reading the report:

- Each question/chunk pair counts once, at its first loss. Only
  `final_context` confirms `retained`. `not_retrieved` means the chunk is
  absent from the recorded candidates: in `naive` mode vector search keeps
  `chunk_top_k` hits; in the graph modes the candidates also depend on which
  entities and relations fit `max_entity_tokens` / `max_relation_tokens`.
- `unknown` means the trace cannot say: no response, no trace (including a
  query that stopped before search), an invalid trace, a trace that ends before
  `final_context`, or a prompt that alone exhausted the token budget before
  graph chunks were selected. A capture without `retrieved` attributes only
  losses after its first stage.
- An absent stage was skipped; an empty list means it ran and kept nothing.
- `loss_rate` is first losses over chunks entering the stage. A stage's
  `coverage` is the share of labeled questions whose trace has that stage;
  the top-level `coverage` is the share of all questions with labels and no
  `unknown` outcome. Zero denominators give `null`. Questions without
  `expected_chunk_ids` are `missing_labels`; an empty list is `empty_labels`.
  Document-level `expected_sources` is never used as a chunk label.
- The two files must carry the same non-blank `snapshot_id`. Duplicate
  question IDs and responses for unknown questions are rejected. IDs are
  compared as exact strings, so relabel after reindexing.

**Did the final context cover every required fact?**

For a multi-hop question, use `expected_evidence_groups` in place of
`expected_chunk_ids` on that question. Give each required fact a short ID
and list the reviewed chunks that can each establish it on their own.

```json
{"snapshot_id":"v1","test_cases":[
  {"question_id":"q7","expected_evidence_groups":{"dependency":["a","b"],"supplier":["c"]}}
]}
```

Suppose both `a` and `b` say Entity A depends on Entity B, and only `c` names
Entity B's supplier. Keeping `a,b` gives `group_recall` of 0.5. Keeping either
`a,c` or `b,c` gives 1. Run the same diagnostics command above.

- Each question's `evidence_groups` reports `retained` if any alternative
  survives, otherwise `unknown` if any outcome is uncertain, otherwise
  the stage that lost the last alternative. Group IDs and chunk IDs must be
  non-blank strings. The mapping and each list must be non-empty.
- The ordinary chunk report counts each distinct labeled chunk once per
  question, even when one passage supports multiple facts.
- A question with any unknown group gets `group_recall: null`. The batch
  `evidence_groups.complete_rate` divides complete questions by complete
  plus incomplete questions (null if none). Unknown questions are counted
  separately. Questions with flat labels alone stay out of these counts.
- This measures support in the labeled passages. It cannot verify the
  generated answer or discover alternative passages missing from the labels.

**Basic usage (uses defaults):**
```bash
cd /path/to/LightRAG
python lightrag/evaluation/eval_rag_quality.py
```

**Specify custom dataset:**
```bash
python lightrag/evaluation/eval_rag_quality.py --dataset my_test.json
```

**Specify custom RAG endpoint:**
```bash
python lightrag/evaluation/eval_rag_quality.py --ragendpoint http://my-server.com:9621
```

**Specify both (short form):**
```bash
python lightrag/evaluation/eval_rag_quality.py -d my_test.json -r http://localhost:9621
```

**Get help:**
```bash
python lightrag/evaluation/eval_rag_quality.py --help
```

### 3. View Results

Results are saved automatically in `lightrag/evaluation/results/`:

```
results/
├── results_20241023_143022_9f1c2a7b.json     ← Raw metrics in JSON format
└── results_20241023_143022_9f1c2a7b.csv      ← Metrics in CSV format (for spreadsheets)
```

The two files of one run share a name. Its 8-character suffix is unique per run, so runs that finish in the same second do not overwrite each other.

**Results include:**
- ✅ Overall RAGAS score
- 📊 Per-metric averages (Faithfulness, Answer Relevance, Context Recall, Context Precision)
- 📋 Individual test case results
- 📈 Performance breakdown by question

A metric that RAGAS could not score for a test case shows as `N/A` in the
summary table, `null` in the JSON file and `nan` in the CSV file. It is left
out of that metric's average.

### Compare Two Exported Runs

`compare_eval_runs.py` compares two result JSON files without calling an LLM:

```bash
python -m lightrag.evaluation.compare_eval_runs baseline.json candidate.json
```

Cases are matched by `case_id` when every result in both runs carries one.
Otherwise, runs with unique questions can be matched by exact question, even
when only one run has IDs. The summary omits answers, ground truth, and retrieved
content, but when matching by question, question text appears as the case key.
The summary reports per-case and per-metric paired deltas, the paired
denominator, unscored `null` metrics, excluded baseline-only and candidate-only
cases, and success/failure transitions. Mismatched case sets are rejected unless
`--allow-case-mismatch` is passed.

To fail CI on a regression, configure the allowed drop explicitly:

```bash
python -m lightrag.evaluation.compare_eval_runs baseline.json candidate.json \
  --max-decline context_recall=0.05 --max-decline faithfulness=0.05 \
  --max-new-failures 0 --output comparison.json
```

The command exits `0` when the comparison passes, `1` when a configured
threshold is violated, and `2` for file errors or ambiguous inputs. The JSON
printed to stdout (and written by `--output`) is the machine-readable summary.
Use a separate file for `--output`. Passing either input file or a link to one
as the output returns `2` and preserves both inputs.

The metric decline is rounded to six decimal places before comparing it to
the threshold; a decline equal to the threshold passes. `--max-new-failures`
limits the net increase in failures among paired cases, so a recovered case
offsets a newly failed case.

If the dataset uses `case_id`, every test case must have a unique, non-blank
string ID. A missing or `null` ID counts as absent. The evaluator validates IDs
when loading the dataset and includes them in successful and failed JSON
results. Keep the same ID for the same logical case across runs, since the
comparator does not cross-check the question when matching by ID.



## 📋 Command-Line Arguments

The evaluation script supports command-line arguments for easy configuration:

| Argument | Short | Default | Description |
| -------- | ----- | ------- | ----------- |
| `--dataset` | `-d` | `sample_dataset.json` | Path to test dataset JSON file |
| `--ragendpoint` | `-r` | `http://localhost:9621` or `$LIGHTRAG_API_URL` | LightRAG API endpoint URL |

### Usage Examples

**Use default dataset and endpoint:**
```bash
python lightrag/evaluation/eval_rag_quality.py
```

**Custom dataset with default endpoint:**
```bash
python lightrag/evaluation/eval_rag_quality.py --dataset path/to/my_dataset.json
```

**Default dataset with custom endpoint:**
```bash
python lightrag/evaluation/eval_rag_quality.py --ragendpoint http://my-server.com:9621
```

**Custom dataset and endpoint:**
```bash
python lightrag/evaluation/eval_rag_quality.py -d my_dataset.json -r http://localhost:9621
```

**Absolute path to dataset:**
```bash
python lightrag/evaluation/eval_rag_quality.py -d /path/to/custom_dataset.json
```

**Show help message:**
```bash
python lightrag/evaluation/eval_rag_quality.py --help
```



## ⚙️ Configuration

### Environment Variables

The evaluation framework supports customization through environment variables:

**⚠️ IMPORTANT: Both LLM and Embedding endpoints MUST be OpenAI-compatible**
- The RAGAS framework requires OpenAI-compatible API interfaces
- Custom endpoints must implement the OpenAI API format (e.g., vLLM, SGLang, LocalAI)
- Non-compatible endpoints will cause evaluation failures

| Variable | Default | Description |
| -------- | ------- | ----------- |
| **LLM Configuration** | | |
| `EVAL_LLM_MODEL` | `gpt-6-luna` | LLM model used for RAGAS evaluation |
| `EVAL_LLM_REASONING_EFFORT` | `none` for `gpt-6-luna`, not sent otherwise | `reasoning_effort` sent to the evaluation LLM (see the note below) |
| `EVAL_LLM_BINDING_API_KEY` | falls back to `OPENAI_API_KEY` | API key for LLM evaluation |
| `EVAL_LLM_BINDING_HOST` | (optional) | Custom OpenAI-compatible endpoint URL for LLM |
| **Embedding Configuration** | | |
| `EVAL_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model for evaluation |
| `EVAL_EMBEDDING_BINDING_API_KEY` | falls back to `EVAL_LLM_BINDING_API_KEY` → `OPENAI_API_KEY` | API key for embeddings |
| `EVAL_EMBEDDING_BINDING_HOST` | falls back to `EVAL_LLM_BINDING_HOST` | Custom OpenAI-compatible endpoint URL for embeddings |
| **Performance Tuning** | | |
| `EVAL_MAX_CONCURRENT` | 2 | Number of concurrent test case evaluations (1=serial; must be at least 1, the run refuses to start otherwise) |
| `EVAL_QUERY_TOP_K` | 10 | Number of documents to retrieve per query |
| `EVAL_LLM_MAX_RETRIES` | 5 | Maximum LLM request retries |
| `EVAL_LLM_TIMEOUT` | 180 | LLM request timeout in seconds |

RAGAS sets the judge's temperature to 0.01. OpenAI reasoning models such as `gpt-6-luna` and `gpt-6-sol` reject any temperature other than 1 unless reasoning is disabled, so the default model is sent with `reasoning_effort="none"`. If you pick another reasoning model with `EVAL_LLM_MODEL`, set `EVAL_LLM_REASONING_EFFORT=none` as well. Leave it unset for a model or an OpenAI-compatible server that does not accept `reasoning_effort`.

The default judge used to be `gpt-4o-mini`, which OpenAI shuts down on January 14, 2027. A different judge model produces different scores, so do not compare results from runs that used different judges.

A numeric setting left blank (`KEY=` in `.env` or Compose) uses its default; a value that is not an integer logs a warning and uses the default.

### Usage Examples

**Example 1: Default Configuration (OpenAI Official API)**
```bash
export OPENAI_API_KEY=sk-xxx
python lightrag/evaluation/eval_rag_quality.py
```
Both LLM and embeddings use OpenAI's official API with default models.

**Example 2: Custom Models on OpenAI**
```bash
export OPENAI_API_KEY=sk-xxx
export EVAL_LLM_MODEL=gpt-6-sol
export EVAL_LLM_REASONING_EFFORT=none
export EVAL_EMBEDDING_MODEL=text-embedding-3-large
python lightrag/evaluation/eval_rag_quality.py
```

**Example 3: Same Custom OpenAI-Compatible Endpoint for Both**
```bash
# Both LLM and embeddings use the same custom endpoint
export EVAL_LLM_BINDING_API_KEY=your-custom-key
export EVAL_LLM_BINDING_HOST=http://localhost:8000/v1
export EVAL_LLM_MODEL=qwen-plus
export EVAL_EMBEDDING_MODEL=BAAI/bge-m3
python lightrag/evaluation/eval_rag_quality.py
```
Embeddings automatically inherit LLM endpoint configuration.

**Example 4: Separate Endpoints (Cost Optimization)**
```bash
# Use OpenAI for LLM (high quality)
export EVAL_LLM_BINDING_API_KEY=sk-openai-key
export EVAL_LLM_MODEL=gpt-6-luna
# No EVAL_LLM_BINDING_HOST means use OpenAI official API

# Use local vLLM for embeddings (cost-effective)
export EVAL_EMBEDDING_BINDING_API_KEY=local-key
export EVAL_EMBEDDING_BINDING_HOST=http://localhost:8001/v1
export EVAL_EMBEDDING_MODEL=BAAI/bge-m3

python lightrag/evaluation/eval_rag_quality.py
```
LLM uses OpenAI official API, embeddings use local custom endpoint.

**Example 5: Different Custom Endpoints for LLM and Embeddings**
```bash
# LLM on one OpenAI-compatible server
export EVAL_LLM_BINDING_API_KEY=key1
export EVAL_LLM_BINDING_HOST=http://llm-server:8000/v1
export EVAL_LLM_MODEL=custom-llm

# Embeddings on another OpenAI-compatible server
export EVAL_EMBEDDING_BINDING_API_KEY=key2
export EVAL_EMBEDDING_BINDING_HOST=http://embedding-server:8001/v1
export EVAL_EMBEDDING_MODEL=custom-embedding

python lightrag/evaluation/eval_rag_quality.py
```
Both use different custom OpenAI-compatible endpoints.

**Example 6: Using Environment Variables from .env File**
```bash
# Create .env file in project root
cat > .env << EOF
EVAL_LLM_BINDING_API_KEY=your-key
EVAL_LLM_BINDING_HOST=http://localhost:8000/v1
EVAL_LLM_MODEL=qwen-plus
EVAL_EMBEDDING_MODEL=BAAI/bge-m3
EOF

# Run evaluation (automatically loads .env)
python lightrag/evaluation/eval_rag_quality.py
```

### Concurrency Control & Rate Limiting

The evaluation framework includes built-in concurrency control to prevent API rate limiting issues:

**Why Concurrency Control Matters:**
- RAGAS internally makes many concurrent LLM calls for each test case
- Context Precision metric calls LLM once per retrieved document
- Without control, this can easily exceed API rate limits

**Default Configuration (Conservative):**
```bash
EVAL_MAX_CONCURRENT=2    # Two test cases at a time (1 = serial)
EVAL_QUERY_TOP_K=10      # top_k query parameter of LightRAG
EVAL_LLM_MAX_RETRIES=5   # Retry failed requests 5 times
EVAL_LLM_TIMEOUT=180     # 3-minute timeout per request
```

**Common Issues and Solutions:**

| Issue | Solution |
| ----- | -------- |
| **Warning: "LM returned 1 generations instead of 3"** | Reduce `EVAL_MAX_CONCURRENT` to 1 or decrease `EVAL_QUERY_TOP_K` |
| **Context Precision returns NaN** | Lower `EVAL_QUERY_TOP_K` to reduce LLM calls per test case |
| **Rate limit errors (429)** | Increase `EVAL_LLM_MAX_RETRIES` and decrease `EVAL_MAX_CONCURRENT` |
| **Request timeouts** | Increase `EVAL_LLM_TIMEOUT` to 180 or higher |



## 📝 Test Dataset

`sample_dataset.json` contains 3 generic questions about LightRAG. Replace with questions matching YOUR indexed documents.

Each test case needs a non-blank string for both `question` and `ground_truth`.
The evaluator checks the whole dataset before sending any queries and identifies
the invalid case by its position in the list.

**Custom Test Cases:**

```json
{
  "test_cases": [
    {
      "question": "Your question here",
      "ground_truth": "Expected answer from your data",
      "project": "evaluation_project_name"
    }
  ]
}
```

**Optional source-document coverage:**

When a question has known supporting documents, add `expected_sources` with
the reference file paths used by the API (`references[].file_path`). The
evaluator keeps the existing flattened `contexts` for RAGAS and also reports
per-document coverage from the grouped references:

```json
{
  "test_cases": [
    {
      "question": "Which two components are required?",
      "ground_truth": "The two components are ...",
      "expected_sources": ["A.md", "B.md"],
      "source_judgments_exhaustive": true
    }
  ]
}
```

- `document_recall` is the fraction of distinct expected documents that were
  retrieved. Repeated chunks or references from the same document count once.
- `all_required_documents_hit` is true only when every expected document was
  retrieved.
- `document_precision` is reported only when `source_judgments_exhaustive` is
  true, because it is meaningful only when the expected list names every
  relevant document. If no document was retrieved, precision is `null` and
  excluded from the average.
- A missing `expected_sources` field means no judgment: the case keeps its
  legacy output and contributes nothing to coverage averages. An explicitly
  empty list means no document is required; recall is `null` (undefined) and
  `all_required_documents_hit` is true.
- Use the exact case-sensitive `file_path` returned by the API (usually a
  basename). Backslashes and forward slashes are treated as equivalent
  separators; no other path components change. References without a
  `file_path` are ignored. The check does not infer relevance from filenames
  or ask an LLM to label documents.
- When present, `expected_sources` must be a list of non-empty strings and
  `source_judgments_exhaustive` must be `true` or `false`; anything else is
  rejected when the dataset is loaded. `source_judgments_exhaustive` has no
  effect on a case without `expected_sources`.
- A case whose RAGAS evaluation fails has no coverage block.

Coverage fields are written to the JSON results; the CSV gets the three
coverage columns only when at least one result has coverage.

---

## 📊 Interpreting Results

### Score Ranges

- **0.80-1.00**: ✅ Excellent (Production-ready)
- **0.60-0.80**: ⚠️ Good (Room for improvement)
- **0.40-0.60**: ❌ Poor (Needs optimization)
- **0.00-0.40**: 🔴 Critical (Major issues)

### What Low Scores Mean

| Metric | Low Score Indicates |
| ------ | ------------------- |
| **Faithfulness** | Responses contain hallucinations or incorrect information |
| **Answer Relevance** | Answers don't match what users asked |
| **Context Recall** | Missing important information in retrieval |
| **Context Precision** | Retrieved documents contain irrelevant noise |

### Optimization Tips

1. **Low Faithfulness**:
   - Improve entity extraction quality
   - Better document chunking
   - Tune retrieval temperature

2. **Low Answer Relevance**:
   - Improve prompt engineering
   - Better query understanding
   - Check semantic similarity threshold

3. **Low Context Recall**:
   - Increase retrieval `top_k` results
   - Improve embedding model
   - Better document preprocessing

4. **Low Context Precision**:
   - Smaller, focused chunks
   - Better filtering
   - Improve chunking strategy

---

## 📚 Resources

- [RAGAS Documentation](https://docs.ragas.io/)
- [RAGAS GitHub](https://github.com/explodinggradients/ragas)

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'ragas'"

```bash
pip install -e ./lightrag-cli -e ".[evaluation]"
```

### "No module named 'langchain_community.chat_models.vertexai'"

RAGAS is installed but cannot be imported. ragas (up to 0.4.3) imports
`langchain_community.chat_models.vertexai`, which `langchain-community` 0.4.2
deleted; ragas 0.4.4 made that import optional. Upgrade ragas:

```bash
pip install "ragas>=0.4.4"
```

The evaluator reports the underlying import error in its `ImportError`
message, so any other version mismatch in the RAGAS stack shows up the same way.

### "Warning: LM returned 1 generations instead of requested 3" or Context Precision NaN

**Cause**: This warning indicates API rate limiting or concurrent request overload:
- RAGAS makes multiple LLM calls per test case (faithfulness, relevancy, recall, precision)
- Context Precision calls LLM once per retrieved document (with `EVAL_QUERY_TOP_K=10`, that's 10 calls)
- Concurrent evaluation multiplies these calls: `EVAL_MAX_CONCURRENT × LLM calls per test`

**Solutions** (in order of effectiveness):

1. **Serial Evaluation** (Default):
   ```bash
   export EVAL_MAX_CONCURRENT=1
   python lightrag/evaluation/eval_rag_quality.py
   ```

2. **Reduce Retrieved Documents**:
   ```bash
   export EVAL_QUERY_TOP_K=5  # Halves Context Precision LLM calls
   python lightrag/evaluation/eval_rag_quality.py
   ```

3. **Increase Retry & Timeout**:
   ```bash
   export EVAL_LLM_MAX_RETRIES=10
   export EVAL_LLM_TIMEOUT=180
   python lightrag/evaluation/eval_rag_quality.py
   ```

4. **Use Higher Quota API** (if available):
   - Upgrade to OpenAI Tier 2+ for higher RPM limits
   - Use self-hosted OpenAI-compatible service with no rate limits

### "AttributeError: 'InstructorLLM' object has no attribute 'agenerate_prompt'" or NaN results

This error occurs with RAGAS 0.3.x when LLM and Embeddings are not explicitly configured. The evaluation framework now handles this automatically by:
- Using environment variables to configure evaluation models
- Creating proper LLM and Embeddings instances for RAGAS

**Solution**: Ensure you have set one of the following:
- `OPENAI_API_KEY` environment variable (default)
- `EVAL_LLM_BINDING_API_KEY` for custom API key

The framework will automatically configure the evaluation models.

### "No sample_dataset.json found"

Make sure you're running from the project root:

```bash
cd /path/to/LightRAG
python lightrag/evaluation/eval_rag_quality.py
```

### "LightRAG query API errors during evaluation"

The evaluation uses your configured LLM (OpenAI by default). Ensure:
- API keys are set in `.env`
- Network connection is stable

### Evaluation requires running LightRAG API

The evaluator queries a running LightRAG API server at `http://localhost:9621`. Make sure:
1. LightRAG API server is running (`python lightrag/api/lightrag_server.py`)
2. Documents are indexed in your LightRAG instance
3. API is accessible at the configured URL



## 📝 Next Steps

1. Start LightRAG API server
2. Upload sample documents into LightRAG  through  WebUI
3. Run `python lightrag/evaluation/eval_rag_quality.py`
4. Review results (JSON/CSV) in `results/` folder

Evaluation Result Sample:

```
INFO: ======================================================================
INFO: 🔍 RAGAS Evaluation - Using Real LightRAG API
INFO: ======================================================================
INFO: Evaluation Models:
INFO:   • LLM Model:            gpt-4.1
INFO:   • Embedding Model:      text-embedding-3-large
INFO:   • Endpoint:             OpenAI Official API
INFO: Concurrency & Rate Limiting:
INFO:   • Query Top-K:          10 Entities/Relations
INFO:   • LLM Max Retries:      5
INFO:   • LLM Timeout:          180 seconds
INFO: Test Configuration:
INFO:   • Total Test Cases:     6
INFO:   • Test Dataset:         sample_dataset.json
INFO:   • LightRAG API:         http://localhost:9621
INFO:   • Results Directory:    results
INFO: ======================================================================
INFO: 🚀 Starting RAGAS Evaluation of LightRAG System
INFO: 🔧 RAGAS Evaluation (Stage 2): 2 concurrent
INFO: ======================================================================
INFO:
INFO: ===================================================================================================================
INFO: 📊 EVALUATION RESULTS SUMMARY
INFO: ===================================================================================================================
INFO: #    | Question                                           |  Faith | AnswRel | CtxRec | CtxPrec |  RAGAS | Status
INFO: -------------------------------------------------------------------------------------------------------------------
INFO: 1    | How does LightRAG solve the hallucination probl... | 1.0000 |  1.0000 | 1.0000 |  1.0000 | 1.0000 |      ✓
INFO: 2    | What are the three main components required in ... | 0.8500 |  0.5790 | 1.0000 |  1.0000 | 0.8573 |      ✓
INFO: 3    | How does LightRAG's retrieval performance compa... | 0.8056 |  1.0000 | 1.0000 |  1.0000 | 0.9514 |      ✓
INFO: 4    | What vector databases does LightRAG support and... | 0.8182 |  0.9807 | 1.0000 |  1.0000 | 0.9497 |      ✓
INFO: 5    | What are the four key metrics for evaluating RA... | 1.0000 |  0.7452 | 1.0000 |  1.0000 | 0.9363 |      ✓
INFO: 6    | What are the core benefits of LightRAG and how ... | 0.9583 |  0.8829 | 1.0000 |  1.0000 | 0.9603 |      ✓
INFO: ===================================================================================================================
INFO:
INFO: ======================================================================
INFO: 📊 EVALUATION COMPLETE
INFO: ======================================================================
INFO: Total Tests:    6
INFO: Successful:     6
INFO: Failed:         0
INFO: Success Rate:   100.00%
INFO: Elapsed Time:   161.10 seconds
INFO: Avg Time/Test:  26.85 seconds
INFO:
INFO: ======================================================================
INFO: 📈 BENCHMARK RESULTS (Average)
INFO: ======================================================================
INFO: Average Faithfulness:      0.9053
INFO: Average Answer Relevance:  0.8646
INFO: Average Context Recall:    1.0000
INFO: Average Context Precision: 1.0000
INFO: Average RAGAS Score:       0.9425
INFO: ----------------------------------------------------------------------
INFO: Min RAGAS Score:           0.8573
INFO: Max RAGAS Score:           1.0000
```

---

**Happy Evaluating! 🚀**
