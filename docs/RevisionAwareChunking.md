# Revision-Aware Chunking Guidance

Chunking choices are usually discussed as a retrieval-quality question. For a corpus that changes, they are also an update-cost question: a chunk survives a revision only if its text stays byte-identical, and everything else is extracted and embedded again. This page explains which built-in strategy to choose for a living document, how token overlap interacts with retrieval and extraction, and why the semantic (`V`) chunker is an option rather than an upgrade. It does not change any default; it shows how to select a strategy per routing rule.

The guidance is written for the chunkers that ship with LightRAG: `F` (fixed-token), `R` (recursive character), `V` (semantic vector), `P` (paragraph semantic), and the custom `C` callback. Strategy selection and per-rule parameters are documented in [FileProcessingPipeline.md](./FileProcessingPipeline.md); the `P` strategy's internals are documented in [ParagraphSemanticChunking.md](./ParagraphSemanticChunking.md).

## 1. Boundary Stability Is an Update Cost

### 1.1 Why Fixed-Token Boundaries Drift

The fixed-token chunker (`F`) cuts on absolute token positions. Its windows are a function of the document's token stream, not of its content: insert a sentence near the head and every later window shifts, so chunks that contain unchanged text are still different chunks. A new chunk is reusable only when its exact text already exists among the old chunks; a shifted window fails that test even when 99% of its characters are unchanged.

Content-anchored chunkers behave differently. The recursive character chunker (`R`) splits at cascaded separators (paragraph, line, sentence punctuation, space), so after an edit its boundaries resynchronize at the next separator. The paragraph semantic chunker (`P`) starts from the parser's heading and paragraph boundaries and only then merges or splits by size. Both localize the damage of a small edit to the region around it, which is why they are the revision-aware choices.

### 1.2 What LightRAG Pays for a New Chunk

With the default extraction cache enabled, the entity-relation extraction cache key is derived from the extraction prompt, which embeds the chunk text. A byte-identical chunk therefore reuses its cached extraction with no LLM call, while a chunk whose text changed pays a fresh extraction call, including the gleaning pass. Boundary drift converts unchanged text into paid extraction work. The same rule decides which chunks must be re-embedded: LightRAG does not reuse embeddings across document versions today, so every new chunk row is embedded again. The mapping is not one-to-one in money, because an extraction call costs far more than an embedding call, but the set of chunks that miss is the same set.

This is why the paper below measures embedding recomputation and still predicts LightRAG behavior: the byte-identity test that makes an embedding reusable is exactly the test that makes an extraction cache row reusable. The strategy controls both bills.

## 2. Living Documents: Prefer P or R

### 2.1 Executable Evidence in This Repository

`tests/chunker/test_boundary_stability.py` characterizes the difference on a controlled fixture. The document is eight paragraphs of exactly 150 tokens; the revision prepends a 30-token sentence to paragraph 1. Both chunkers run with explicit non-default targets and zero overlap.

- `R@200` produces one chunk per paragraph. The seven unchanged paragraphs keep byte-identical chunks, only the edited paragraph changes, and the token-weighted recompute fraction is `180/1230 ~= 0.146`.
- `F@300` uses absolute-position windows. The 30-token insertion shifts every downstream window, no old chunk body survives in the new version, and the recompute fraction is `1.0`.

The test is green on unchanged `main`, and carries a break-then-restore proof: temporarily swapping assertion (1)'s chunker from `R` to `F` makes it fail at the chunk-size assertion, and restoring `R` makes it pass again. It pins existing behavior; it does not add a feature. Run it with:

```bash
./scripts/test.sh tests/chunker/test_boundary_stability.py
```

This fixture is our own controlled example, not the paper's Figure 3 pair. The paper uses 1% insertions at 304-token and 400-token targets; the two experiments agree in direction, and the repository example uses a much larger 2.4% insertion precisely so the effect is visible in a short offline test.

### 2.2 The Paper's Measurements

The measurements come from "Chunk Recomputation under Real Document Revisions" (Bian et al., arXiv 2610.31019). The study uses 120 pairs of adjacent Wikipedia revisions in English and Chinese, a frozen BGE-M3 embedding model, and a strict byte-identity reuse rule, and it reports the share of new-version input tokens that cannot be reused.

- Content-anchored chunkers (recursive-character and CDC) recomputed 38-56% of input tokens; fixed-token chunking recomputed 57-68%.
- The gap grows as edits get smaller. For English edits covering at most 5% of the document, recursive chunking recomputed 24.7% against 46.3% for fixed-token chunking.
- The retrieval cost was small: recall@2048 differed by less than 2 percentage points across the three chunkers, an interval that touches zero in places. The authors do not claim equivalence, only that the quality difference is small relative to the update-cost difference.

The paper is a measurement study, not a new algorithm. Its practical conclusion for this repository is the one in section 2.1: for a corpus that changes, route it to a content-anchored chunker.

### 2.3 Choosing Between P and R

Use `P` when the document has a real structure and the parser emits a `.blocks.jsonl` sidecar. The `native`, `mineru`, and `docling` engines all write the same sidecar format, and `P` aligns chunk boundaries with headings, paragraphs, and table rows instead of token positions. A typical route is the one shipped in `env.example`, `*:native-teP,*:legacy-R`, which sends Word, Markdown, and textpack documents through the native parser into `P` and everything else through the legacy parser into `R`.

Use `R` for plain text, logs, code, and any input the `legacy` engine parsed. The legacy engine produces no sidecar, and `P` without a sidecar degrades to `R`; there is no hidden hierarchy to align to, so `R` is the anchoring strategy for that material. `R` is also the safer choice when the heading structure is unreliable, because `P` trusts the parser's heading identification.

A useful rule of thumb:

| Corpus | Strategy | Reason |
|---|---|---|
| DOCX / Markdown / PDF with headings, parsed by `native` / `mineru` / `docling` | `P` | Boundaries follow native structure; small edits stay local |
| Plain text, logs, code, legacy-parsed files | `R` | No sidecar; separators still anchor boundaries |
| Mixed or unknown formats | `R` as the floor, `P` where a sidecar exists | `P` degrades to `R` when the sidecar is missing |

### 2.4 What P Does Not Guarantee

`P` is not a promise that one section always becomes one chunk. Small blocks are merged toward the target size, and long blocks are split, so a revision that crosses a merge group or edits a heading can still recompute more than the edited paragraph. The paper's recursive numbers (38-56%) already include this residual: real edits span sections, edit headings, and change the sizes that drive merging. Content anchoring caps the spread of an edit; it does not eliminate the cost of real changes.

## 3. Retrieval-Oriented Corpora: Start at Zero Overlap

### 3.1 The Overlap Ablation

Token overlap is often treated as free recall insurance. The same paper tested it on the fixed-token chunker by adding 32 and 64 tokens of overlap (10% and 20% at its 304-token target):

- Recompute fraction changed by less than 1.3 percentage points, so overlap does not fix boundary drift.
- The index embedded 10-26% more input, because every chunk carries duplicated text.
- English recall@2048 dropped by 3.0 and 3.9 points, because duplicated text consumes the retrieval and answer budgets.

Overlap is therefore neither an update-cost remedy nor an automatic retrieval win. For a retrieval-oriented corpus, zero overlap is the better starting point, and any overlap should be justified by a measured gain on your own queries.

### 3.2 The Dual-Objective Tradeoff in LightRAG

A LightRAG chunk serves two consumers: the retriever and the entity-relation extractor. Overlap affects both.

For retrieval, the duplicated tail is context that can rescue a query whose answer straddles a boundary. That is the benefit overlap is supposed to buy. The ablation says it often does not, because the retriever and the answer prompt now see the same text twice and have less budget for distinct evidence.

For extraction, overlap is a straight cost. Each overlapping token is part of two extraction prompts, so the same sentence can produce duplicate entity and relation mentions, followed by more merge work. The chunk text is also larger, which raises the extraction prompt size. Zero overlap extracts each sentence once. This is the dual-objective tradeoff named in the project's chunking research: a setting chosen for retrieval quality also moves extraction cost, and the two do not point the same way often enough to set overlap by intuition.

### 3.3 How to Apply It

Keep the default at `CHUNK_OVERLAP_SIZE=100` unless you have measured a reason to change it; at the default `CHUNK_SIZE=1200` that is about 8% overlap. For a retrieval-focused or revision-heavy corpus, try zero overlap per strategy, for example `CHUNK_R_OVERLAP_SIZE=0` for the recursive chunker or `CHUNK_F_OVERLAP_SIZE=0` for the fixed-token chunker, or set it inline on a routing rule as `R(chunk_ol=0)`. The `P` strategy's overlap only applies to long-body fallback and table-bridge context, not to section boundaries, so its own overlap is a separate, narrower knob (`CHUNK_P_OVERLAP_SIZE`).

Measure before and after on your own gold queries. A corpus whose answers routinely span chunk boundaries may still benefit from a small overlap; a corpus of self-contained paragraphs usually will not.

## 4. Semantic Chunking (V) Is an Option, Not an Upgrade

### 4.1 What the Evidence Says

The semantic vector chunker (`V`) splits where adjacent sentence embeddings diverge past a threshold. It is often presented as the modern replacement for fixed-size chunking. The evidence does not support that framing.

- Qu et al., NAACL 2025 (arXiv 2410.13070) found that semantic chunking did not consistently beat fixed-size chunking across their evaluation.
- Two 2026 systematic studies (arXiv 2602.16974 and arXiv 2608.16586) reached the same conclusion: the reported gains concentrate in synthetic or human-concatenated texts with high topic diversity, and do not transfer reliably to ordinary documents.
- `V` also adds an embedding pass over sentence windows during ingestion, on top of the embeddings of the final chunks. That is real indexing cost and latency.

`V` has no byte-boundary guarantee either. Its breakpoints are thresholded embedding distances, not document anchors, so an edit that changes the distances near it can move a breakpoint. The boundary-stability test in section 2.1 does not cover `V`; do not assume its stability from the `R` result.

### 4.2 Where V Remains Reasonable

`V` is still a legitimate experiment for prose with high topic diversity and no usable heading structure, when the extra embedding pass is affordable and the corpus is not revised often. Select it per routing rule with the `V` selector, and keep `R` as the fallback for documents where `V` cannot run (for example, when no embedding function is available, `V` degrades to `R`). Treat it as a measured choice, not as a default upgrade.

## 5. Preset Examples

The presets below are routing-rule examples, not new defaults. Copy one into `.env` or a per-file hint only after checking that it matches your corpus.

### 5.1 Defaults in This Repository

Nothing in this guidance changes the shipped configuration:

- The chunker default is `F` at `CHUNK_SIZE=1200` with `CHUNK_OVERLAP_SIZE=100` when a document has no chunking selector.
- The shipped `env.example` routes native-supported formats to `P` and everything else to `R` with `LIGHTRAG_PARSER=*:native-teP,*:legacy-R`.
- `P` uses `CHUNK_P_SIZE=2000` by default and does not inherit `CHUNK_SIZE`.

### 5.2 Living Documents With Parser Sidecars

Keep the shipped routing, but remove overlap from the recursive fallback and, if desired, from long-body `P` fallback:

```bash
LIGHTRAG_PARSER=*:native-teP;*:legacy-R(chunk_ol=0)
```

The semicolon is the recommended rule separator. Each rule is a `suffix:engine-options` pair; `P` and `R` are chunk selectors appended to the engine's option string, and `chunk_ol` sets that strategy's overlap.

### 5.3 Living Documents Without Sidecars

For a plain-text-only corpus, route everything through the legacy engine with `R`:

```bash
LIGHTRAG_PARSER=*:legacy-R(chunk_ol=0)
```

There is no sidecar in this path, so `P` would degrade to `R` anyway; selecting `R` directly makes that explicit. A single file can be handled with an options-only hint, for example `manual.[-R(chunk_ol=0)].txt`.

### 5.4 Retrieval-First Corpora

For a corpus of self-contained paragraphs where retrieval quality matters more than boundary stability, zero overlap on a recursive route is a reasonable starting point:

```bash
LIGHTRAG_PARSER=*:legacy-R(chunk_ts=1200,chunk_ol=0)
```

Set `CHUNK_R_OVERLAP_SIZE=0` instead when the route is configured elsewhere and you want the strategy-wide default. The same idea applies to fixed-token routes if you keep `F`.

### 5.5 Mixed Corpora

When only part of the corpus is revised often, split the routing rather than choosing one strategy for everything:

```bash
LIGHTRAG_PARSER=docx:native-teP;pdf:mineru-iteP;*:legacy-R(chunk_ol=0)
```

This sends Word documents to the native parser with `P`, PDFs to MinerU with `P`, and the remaining formats to the legacy parser with `R`. A `mineru` rule requires the MinerU endpoint to be configured before startup; if it is unavailable, the rule is skipped and the next usable rule wins.

## 6. Verifying a Choice

You can measure the effect of a chunking change without a live LLM. Take an old and a new version of the same document, chunk both with the same settings, and apply the strict reuse rule:

1. A new-version chunk is reusable when its exact text appears among the old-version chunks. Byte equality, not similarity.
2. The recompute fraction is the number of new-version chunk tokens that are not reusable, divided by the total tokens of all new-version chunks.

That is the rule used by the boundary-stability test, and it is the same rule the extraction cache applies. To confirm which strategy and parameters actually ran, check `metadata.parse_engine` and `metadata.process_options` on the document record; `chunks_count` in `GET /documents/paginated` shows the resulting chunk count. See [FileProcessingPipeline.md](./FileProcessingPipeline.md) for the inspection steps.

## 7. References

- Bian et al., "Chunk Recomputation under Real Document Revisions", arXiv:2610.31019, <https://arxiv.org/abs/2610.31019>.
- Qu et al., NAACL 2025, arXiv:2410.13070, <https://arxiv.org/abs/2410.13070>.
- Systematic studies of chunking strategies, arXiv:2602.16974, <https://arxiv.org/abs/2602.16974>.
- Systematic studies of chunking strategies, arXiv:2608.16586, <https://arxiv.org/abs/2608.16586>.
- `tests/chunker/test_boundary_stability.py` in this repository: the executable characterization cited in section 2.1.
- [ParagraphSemanticChunking.md](./ParagraphSemanticChunking.md): the `P` strategy's rules, thresholds, and sidecar requirements.
- [FileProcessingPipeline.md](./FileProcessingPipeline.md): `LIGHTRAG_PARSER` syntax, filename hints, and per-strategy chunk parameters.
