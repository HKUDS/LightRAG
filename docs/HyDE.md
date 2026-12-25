# HyDE: Hypothetical Document Embeddings for chunk retrieval

A question and the passage that answers it are often far apart in embedding
space: the question is short and phrased as a request, the passage is longer
and uses the vocabulary of the source documents. HyDE ([Gao et al., 2022,
"Precise Zero-Shot Dense Retrieval without Relevance Labels"](https://arxiv.org/abs/2212.10496))
narrows that gap. An LLM first writes a passage that *could* answer the
question, and the chunk store is searched with that passage's embedding. The
passage may contain wrong facts; what matters is that it reads like the
documents that hold the right ones.

LightRAG supports HyDE as an opt-in setting for the `naive` and `mix` query
modes.

## What changes when HyDE is on

1. The `query` role LLM writes one passage of up to 120 words, in the
   knowledge base's summary language (the `language` addon parameter).
2. The passage is embedded with `context="document"` and the question with
   `context="query"`, so an [asymmetric embedding model](AsymmetricEmbedding.md)
   embeds each one as the kind of text it is.
3. The chunk store is searched with the **normalized mean of the two
   normalized vectors**, as in the paper. The question and the passage weigh
   the same whatever their raw norms. The question keeps the search anchored
   when the passage drifts.

The vector replaces the question's own embedding everywhere chunks are compared
with the question:

| Mode | Affected | Unchanged |
| --- | --- | --- |
| `naive` | the chunk vector search | - |
| `mix` | the vector chunk search, and the `KG_CHUNK_PICK_METHOD=VECTOR` chunk picker | keyword extraction, entity and relation searches |
| `local`, `global`, `hybrid`, `bypass` | nothing: the flag is ignored | everything |

In `mix` mode the passage and the keywords come from two independent LLM calls,
which run at the same time, so HyDE adds little latency on top of keyword
extraction.

## Enabling it

Per query, from Python:

```python
from lightrag import QueryParam

result = await rag.aquery(
    "Which enzyme unwinds DNA at the replication fork?",
    param=QueryParam(mode="mix", hyde=True),
)
```

Per request, through the API server (`/query`, `/query/stream`, `/query/data`):

```json
{"query": "Which enzyme unwinds DNA at the replication fork?", "mode": "naive", "hyde": true}
```

As the server default, in `.env`:

```bash
HYDE_BY_DEFAULT=true
```

A request's `hyde` field overrides the default in either direction.

## Seeing the passage

`/query/data` (and `aquery_data` / `aquery_llm`) reports what HyDE did in
`metadata.hyde`:

```json
"hyde": {
  "applied": true,
  "passage": "Helicase separates the two strands of the double helix ahead of the replication fork..."
}
```

`applied` is `false`, with an empty `passage`, when the LLM wrote no passage
(for example, a reasoning model whose output was only a `<think>` block). The
query then searches with the question alone and logs a warning. An LLM error
fails the query, as a keyword-extraction error does.

## Cost and caching

- **One LLM call** per distinct question, mode and language. With
  `ENABLE_LLM_CACHE=true` the passage is cached under
  `{mode}:hyde:{hash}` in the LLM response cache, and a repeated question reuses
  it. A passage cut off by the LLM's output token limit is used, but not cached.
- **Two embeddings**: the question and the passage.
- The **answer cache** key includes the passage. A HyDE answer is never served
  to a request without HyDE (the chunks may differ), and the same question
  with the same cached passage hits the cache.
- `lightrag-clean-llmqc` removes only the `query` and `keywords` cache types.
  Cached passages stay until the cache is cleared another way. Each one is a
  few hundred bytes.

## When to use it

HyDE helps most when questions and documents use different vocabulary: short
or vague questions, questions in everyday words over technical documents, and
corpora the embedding model was not trained on. It helps least, or can hurt,
when the question already names the exact terms in the documents (identifiers,
product codes, names), and when the LLM knows little about the domain and writes
passages in the wrong register. Compare both settings on your own data, for
example with the retrieval evaluation in `lightrag/evaluation/`, before you turn
it on by default.
