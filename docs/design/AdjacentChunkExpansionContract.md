# Adjacent Chunk Expansion Contract

Read this before changing the query chunk path in `lightrag/operate.py` (`kg_query`, `naive_query`, `_build_query_context`, `_build_context_str`, `_merge_all_chunks`, `_get_vector_context`, the two answer-cache key builders), `process_chunks_unified` / `_truncate_chunks_for_unified_context` in `lightrag/utils.py`, `QueryParam` in `lightrag/base.py`, the `LightRAG` configuration fields, or `QueryRequest` in `lightrag/api/routers/query_routes.py`. This document is the implementation authority for the opt-in adjacent-chunk expansion feature; the knob, the cache-key components and the insertion point below are pinned so the implementation steps can be executed verbatim.

All line anchors were re-verified by symbol at commit `7ddd6e872` (origin/main). They drift; re-locate by symbol before editing, never trust a line number copied from an older revision.

## Rules at a glance

- The feature is **adjacent-chunk expansion**: for each retrieved seed chunk, fetch up to N chunks before and after it **in the same document**, by positional key derivation. It is NOT two-stage hierarchical retrieval (see below). Opt-in, default off.
- One knob: `chunk_expand_neighbors` (int). Effective value = first positive of (request, config), else 0. Request 0 means "inherit config", not "force off".
- Expansion runs **inside `process_chunks_unified`, after the `chunk_top_k` hard cap and before token truncation**. Neighbors are never reranked, never score-filtered, never counted against `chunk_top_k`. They ARE counted against the chunk token limit and the rendered `max_total_tokens` budget.
- Seeds keep their list positions and their truncation priority. Neighbors are appended after all seeds, ordered by seed rank then offset ascending, deduplicated by `chunk_id` (first occurrence wins).
- Neighbor keys are derivable only for **positional** chunk ids (`{full_doc_id}-chunk-{order:03d}`). Three key classes are not derivable and are skipped by design: mdhash fallback, explicit chunk ids, collision-guard downgrades. A missing neighbor row is skipped, never fabricated.
- The answer-cache key gains a component **only when the effective knob is > 0**, in both the KG and the naive builder. Default-off requests build a bit-identical `args_hash` to main; existing cache entries keep hitting. No `_ANSWER_CACHE_POLICY_VERSION` bump.
- The config fallback is read from the **same dict the expansion consumer reads in that path**: the storage snapshot (`retrieval_config`) in the KG path, the per-call `global_config` in the naive path. Key and context stay in sync per path.
- All five retrieval modes (`naive`, `local`, `global`, `hybrid`, `mix`) expand through the single insertion point. `bypass` is unaffected.

## Safe form, and the rejected one

**Adjacent-chunk expansion** (the safe form, shipped by Vectara and Google as a window around each hit): retrieval is unchanged; every hit additionally pulls its immediate document neighbors into the context, bounded by the total token budget. There is no second retrieval stage and no recall bottleneck in front of the answer.

**Two-stage hierarchical retrieval** (parent-child / sentence-window schemes where a first stage retrieves coarse units and a second stage re-retrieves inside them) is explicitly rejected. arXiv 2610.10170 measures naive two-stage hierarchical retrieval at -0.033 / -0.015 cov-nDCG@10 against a flat baseline, and H-RAG (SemEval 2026) lands below its baseline: the first stage becomes a recall bottleneck that no second stage recovers. This feature must not grow a coarse-unit index, a parent lookup, or a re-retrieval pass. If a future change proposes one, it is a different feature with its own evidence burden.

## Neighbor lookup

### Recovery lookup

Query-side chunk dicts do not carry document identity. The round-robin merge in `_merge_all_chunks` (operate.py:6755-6796) keeps only `content`, `file_path`, `chunk_id`; `_get_vector_context` (operate.py:5988-5998) keeps `content`, `created_at`, `file_path`, `source_type`, `chunk_id`. Neither keeps `full_doc_id` or `chunk_order_index`, although every `text_chunks` row has both (written by `build_chunks_dict_from_chunking_result`, utils_pipeline.py:201-206).

Expansion therefore starts with a **recovery lookup**: `await text_chunks_db.get_by_ids([seed chunk_ids])`. `BaseKVStorage.get_by_ids` (base.py:834) returns a positionally aligned list; a missing key yields `None` (e.g. json_kv_impl.py:388-407). From each recovered row read `full_doc_id` and `chunk_order_index`.

This lookup is **self-contained in the expansion helper**. It deliberately does NOT share the round with `_attach_content_headings` (operate.py:6657-6700), which reads the same rows for headings. Sharing would require the headings pass to attach position fields and its call sites to run whenever expansion is on, creating a cross-module precondition ("seeds must carry positions when the knob is > 0") between operate.py and utils.py. The redundant read is O(seeds) on a KV store, paid only on the opt-in path, and is negligible against the LLM call. The deep-module choice is the smaller interface: `process_chunks_unified` needs only chunks, config and a `text_chunks_db` handle.

### Positional detection and key derivation

A seed is expandable iff its recovered row satisfies BOTH:

1. `chunk_order_index` is an `int`, and
2. `seed["chunk_id"] == f"{full_doc_id}-chunk-{order:03d}"` (the positional pattern ingestion writes at utils_pipeline.py:177-178).

The check is on the **key pattern**, not on which ingestion branch produced the key. An explicit id that happens to equal the positional pattern passes the check; that is safe, because derivation only ever fetches keys ingestion would have produced for that document and order, and a wrong guess misses and is skipped.

For each expandable seed, derive neighbor keys for offsets `-N..-1, +1..+N` (ascending, 0 excluded):

- `target = order + offset`; **skip `target < 0`** (negative-order guard; there is no chunk -1).
- key = `f"{full_doc_id}-chunk-{target:03d}"`. The `:03d` format matches ingestion for any magnitude (order 1000 formats as `1000` on both sides).
- Skip keys already present in the seed `chunk_id` set; deduplicate derived keys keeping first occurrence.
- Fetch all derived keys in **one** `get_by_ids` batch. Append each found row in derivation order (seed rank, then offset ascending).

There is no range-query API: `iter_rows` (base.py:952-973) is a full-namespace scan explicitly documented as "NOT a hot-path API". Key derivation plus point reads is the only bounded lookup.

### Three non-derivable key classes (documented skip)

`build_chunks_dict_from_chunking_result` (utils_pipeline.py:150-207) resolves keys in three branches plus a collision guard. Only the positional branch is order-derivable:

| Class | Ingestion anchor | Why neighbors cannot be derived |
|---|---|---|
| Explicit `chunk_id` (custom chunker C, preset ids) | utils_pipeline.py:171-176 | Key is an arbitrary string (auto-prefixed `{doc_id}-`); no order semantics. |
| mdhash fallback (no int order) | utils_pipeline.py:180 | Key is `compute_mdhash_id(f"{doc_id}:{content}")`; neighbor content is unknown, so its hash cannot be computed. |
| Collision-guard downgrade | utils_pipeline.py:182-187 | On a duplicate key the second entry is re-keyed to `compute_mdhash_id(f"{doc_id}:{order}:{content}")`. The downgraded row no longer owns a positional key, so it is invisible to derivation; the positional check on the seed also fails for a downgraded seed. |

These are **documented limitations, not silent skips**: the contract records them, the implementation logs one debug summary per expanded query (seeds expanded, seeds skipped as non-positional, neighbors fetched, neighbor keys missing), and the upstream proposal names a neighbor index for non-derivable classes as future work. Never pseudo-derive a key for these classes (e.g. hashing guessed content) - a fabricated key that happens to hit would inject an unrelated chunk.

### Guards, dedup, and neighbor shape

- A seed with a falsy `chunk_id`, a `None` recovery row, or a failed positional check contributes no neighbors. The seed itself still renders; only its expansion is lost.
- A derived key whose fetch returns `None` (deleted chunk, document end, downgraded duplicate) is skipped.
- Dedup is by `chunk_id` against seeds and among neighbors; first occurrence wins. A neighbor that is itself another seed never appears twice.
- Neighbor dicts are built in the **same shape the pipeline already consumes**: `{"content": row["content"], "file_path": row.get("file_path", "unknown_source"), "chunk_id": key}`. This is sufficient for every downstream consumer: `generate_reference_list_from_chunks` reads `file_path` (utils.py:8956-8991), `render_chunks_context_text` projects `{reference_id, content, content_headings?}` (utils.py:9011-9022), `convert_to_user_format` projects `{reference_id, content, file_path, chunk_id}` (utils.py:8898-8907). `created_at` / `source_type` are not consumed downstream and are not carried.
- **Heading parity**: when `enable_content_headings` is on in the config dict the helper receives, attach `content_headings` to each neighbor exactly as seeds get it: `format_parent_headings(row)` (chunk_schema.py:148) budgeted by `_truncate_section_context(..., tokenizer, DEFAULT_MAX_SECTION_CONTEXT_TOKENS)` (constants.py:53, value 256). Attach only when non-empty. Headings must be attached before token truncation so they count toward the budget (the same reason `_merge_all_chunks` backfills headings at operate.py:6802-6806).

## Insertion point

`process_chunks_unified` (utils.py:8229-8362) processes chunks in this fixed internal order:

1. **Rerank** (utils.py:8266-8280): when `enable_rerank` and a query exist, `_rerank_documents` with `top_n = chunk_top_k or len(unique_chunks)` (8271). Default `enable_rerank=True` (base.py:168).
2. **min_rerank_score filter** (utils.py:8282-8305): only after a successful rerank; drops chunks scoring below `global_config.get("min_rerank_score", 0.5)` (8284).
3. **chunk_top_k hard cap** (utils.py:8307-8313): `unique_chunks[:chunk_top_k]` when `chunk_top_k > 0` (default `DEFAULT_CHUNK_TOP_K = 20`, constants.py:68).
4. **Token truncation** (utils.py:8315-8353): `_truncate_chunks_for_unified_context` (utils.py:9025-9074) against `chunk_token_limit` - the caller's `available_chunk_tokens`, derived from `max_total_tokens` minus prompt/query/KG/buffer overhead (operate.py:6940-6942 KG, 8022-8024 naive).
5. **DC id assignment** (utils.py:8355-8360): `DC{i+1}` in list order.

**Adjudicated insertion point: a new step between 3 and 4 ("step 3.5"), inside `process_chunks_unified`.** After the hard cap, before token truncation:

```python
expand_n = resolve_chunk_expand_neighbors(query_param, global_config)
if expand_n > 0 and text_chunks_db is not None:
    unique_chunks = await _expand_adjacent_chunks(
        unique_chunks, expand_n, text_chunks_db, global_config
    )
```

This position satisfies every insertion constraint by construction:

- **Before token truncation**: neighbors enter at 3.5 and pass through step 4, so they are counted against `available_chunk_tokens` and, after the caller's rendered-budget fit, against `max_total_tokens`.
- **Survives `enable_rerank=True`**: rerank (1) and the score filter (2) have already run. Neighbors are never sent to the reranker, never carry a `rerank_score`, and cannot be dropped by the 0.5 cutoff. `rerank_outcome["applied"]` still reflects the seed rerank only.
- **Survives the hard cap**: step 3 caps seeds before expansion; neighbors are appended after the cap and are not subject to it.
- **Seeds are never displaced**: both truncation stages keep a PREFIX. `_truncate_chunks_for_unified_context` keeps the first fitting items (`truncate_list_by_token_size`, utils.py:4855-4880, then shrinks from the tail at 9066-9074). The KG rendered fit keeps a chunk prefix (`_fit_kg_context_to_total_budget`, operate.py:6649-6654); the naive fit keeps "the leading chunks whose rendered naive prompt fits" (`_fit_naive_chunks_to_total_budget`, operate.py:7864-7900). Seeds occupy the prefix; neighbors the tail. Under budget pressure neighbors are dropped first - the harmless direction (losing optional context, never a retrieval hit).
- **DC ids stay consistent**: assignment (5) runs after truncation over the final list, so seeds keep `DC1..DCk` and surviving neighbors receive the trailing ids. No id renumbering anywhere.

**Neighbor append order**: seed rank (post-cap list order), then offset ascending (`-N..-1, +1..+N`), dedup first-wins. Rationale: under token pressure the budget keeps context around the strongest hits first; the order is deterministic; and for the common single-document case it naturally produces near-ascending runs. Rejected alternative: sorting the neighbor block by `(full_doc_id, order)` - more coherent runs, but it can keep a weak seed's neighbor while dropping the top seed's, inverting relevance priority.

### Rejected insertion alternatives

- **Fold neighbors in BEFORE `process_chunks_unified`** (the naive pre-fold): neighbors enter the rerank pool, where `top_n=chunk_top_k` cuts them, the 0.5 score filter drops low-relevance adjacent text en masse, and the hard cap trims the rest. Expansion becomes a near-no-op or displaces seeds. This is the pre-fold failure mode; forbidden.
- **Expand at the caller AFTER `process_chunks_unified` returns**: seeds are already token-truncated and DC-numbered. Appending neighbors requires a second truncation pass over the combined list, coordinated DC renumbering, and duplicate logic at two call sites (KG and naive). More code, more drift surface, same outcome. Rejected.
- **A separate neighbor cap**: unnecessary. The token budget bounds what is sent; fetch cost is O(seeds x 2N) point reads in one batch, the operator's explicit choice. No second quota knob.

## chunk_top_k semantics

**Neighbors are additive; they do not count against `chunk_top_k`.** `chunk_top_k` is the retrieval quota - "Number of text chunks to retrieve initially from vector search and keep after reranking" (base.py:119-122). Neighbors are not retrieved by relevance; they are context around hits. Counting them against the quota would let a rank-1 seed's neighbor displace a rank-20 seed, defeating the retrieval the user asked for. The quota caps seeds (step 3); the token budget caps seeds + neighbors (step 4 and the rendered fit). This matches the Vectara/Google window semantics: expansion widens context per hit, bounded by total context size, not by hit count.

## Budget integration

Neighbors are ordinary chunks from step 4 onward:

- KG: `available_chunk_tokens = max_total_tokens - (sys_prompt + kg_context + query + 200 buffer)` (operate.py:6937-6942); after `process_chunks_unified`, the second `_fit_kg_context_to_total_budget` call (operate.py:6976-6986) re-renders the actual prompt and drops trailing chunks until it fits, rebuilding reference ids. `budget_failure()` paths are unchanged.
- Naive: `available_chunk_tokens = max_total_tokens - (sys_prompt + query + 200 buffer)` (operate.py:8018-8024); `_fit_naive_chunks_to_total_budget` (operate.py:8061-8068) does the rendered fit; `budget_dropped_chunks` (operate.py:8078) now also fires when neighbors are dropped, which correctly marks the naive cache key.
- Heading tokens on neighbors count in step 4's approximation key (`content` + `content_headings`, utils.py:9052-9056) and in the rendered fit, exactly like seed headings.

No expansion path may bypass either truncation stage. A query whose budget cannot fit the seeds behaves exactly as today (neighbors are the first casualties, then the existing warnings/failures apply unchanged).

## Mode scope

All five retrieval modes expand through the single insertion point:

- `naive`: `_get_vector_context` seeds -> `process_chunks_unified` (operate.py:8032-8041).
- `local` / `global` / `hybrid` / `mix`: entity/relation/vector seeds merged by `_merge_all_chunks` -> `_build_context_str` -> `process_chunks_unified` (operate.py:6963-6972). KG seeds originate from `text_chunks` rows (via `_find_related_text_unit_from_entities` / `..._from_relationships`), so the recovery lookup works for every source.
- `bypass`: no retrieval, no expansion; the knob is inert.
- `only_need_context` / `only_need_prompt`: these preview the real request and run the same pipeline before returning (operate.py:6924-6929, 8009-8011); expansion applies to them identically, so the preview matches what a live query sends.

## Opt-in knob and resolution

### Fields (exact append points)

- **`QueryParam.chunk_expand_neighbors: int = 0`** - appended as the LAST field, after the `disable_user_prompt_prefix` docstring (base.py:184-191). The class comment at base.py:179-183 pins the rule: new fields belong at the end because SDK callers construct positionally. Plain int default 0; no env read on the request side. Docstring: rules only (0 = inherit config; positive = per-request override; pointer to this contract).
- **`LightRAG.chunk_expand_neighbors: int = field(default=get_env_value("CHUNK_EXPAND_NEIGHBORS", 0, int))`** - appended as the LAST dataclass field, after the `enable_relation_candidate_limit` docstring (lightrag.py:1605-1615), before `_mark_addon_params_dirty` (1617). Field style mirrors `related_chunk_number` (lightrag.py:891-894); position follows the end-of-class rule (the docstring at 1614-1615 states it). `_build_global_config` (lightrag.py:1853) uses `asdict(self)` (1855), so the field reaches `global_config` and the storage snapshot with no extra wiring. The env var is documented here; adding it to `env.example` is out of scope for this feature.
- **`QueryRequest.chunk_expand_neighbors: Optional[int] = Field(default=None, ge=0, ...)`** - added after the `chunk_top_k` field block (query_routes.py:77-82), grouped with the chunk knobs. Pydantic field order is not positional API. `to_query_params` (query_routes.py:278-290) uses `model_dump(exclude_none=True)`, so an omitted/null field never reaches `QueryParam` (its default 0 applies) and an explicit integer passes through unchanged. No conversion change needed.

### Resolution helper (one rule, one place)

In `lightrag/utils.py`, next to `process_chunks_unified`:

```python
def resolve_chunk_expand_neighbors(query_param: "QueryParam", config: dict) -> int:
    n = getattr(query_param, "chunk_expand_neighbors", 0)
    if n <= 0:
        n = config.get("chunk_expand_neighbors", 0)
    return max(n, 0)
```

Priority: **request > config > 0**. The first positive value wins; non-positive values mean off. `getattr` mirrors the local style of `process_chunks_unified` (utils.py:8321-8325). The helper is imported by operate.py alongside the existing utils imports.

**Documented limitation**: request 0 inherits config, so a request cannot force expansion OFF when the operator configured it ON. This keeps `QueryParam` a plain int (positional-compatible, no sentinel) and matches the "0 = unset" convention. Operators control the server-wide default; requests may only widen it.

### Config source per path (key/consumer sync)

The consumer (`process_chunks_unified`) reads a different config dict per path, and the cache key MUST read the same one - the discipline pinned by the comment at operate.py:5415-5423:

- **KG path**: `_build_query_context` sets `budget_config = text_chunks_db.global_config` (operate.py:7122), optionally shallow-copied with a `user_prompt_prefix` override (7123-7124; the copy carries the knob unchanged), and passes it as `global_config` to `_build_context_str` (7173) and on to `process_chunks_unified` (6967). The KG key builder resolves the config fallback from `retrieval_config` (operate.py:5424-5426) - the same storage snapshot. This mirrors `related_chunk_number` (5427-5429).
- **Naive path**: `process_chunks_unified` receives the per-call `global_config` (operate.py:8036); the naive key builder resolves from that same per-call dict (8143 pattern).

The three resolution sites are therefore: inside `process_chunks_unified` (its `global_config` parameter), the KG key builder (`retrieval_config`), the naive key builder (`global_config`). A live-instance mutation of `rag.chunk_expand_neighbors` diverges snapshot from per-call exactly as `related_chunk_number` does today; each path's key stays in sync with its own consumer. Do not "unify" the sources.

### Storage threading (new optional parameters, appended)

- `process_chunks_unified(..., rerank_outcome=None, text_chunks_db: "BaseKVStorage | None" = None)` - append after `rerank_outcome` (utils.py:8237). Add `BaseKVStorage` to utils.py's TYPE_CHECKING imports.
- `_build_context_str(..., token_memo=None, text_chunks_db: "BaseKVStorage | None" = None)` - append after `token_memo` (operate.py:6823); `_build_query_context` passes `text_chunks_db=text_chunks_db` at the call (operate.py:7167-7180; it holds the handle at 7081).
- KG call site passes `text_chunks_db=text_chunks_db` (operate.py:6963-6972); naive call site passes `text_chunks_db=text_chunks_db` (operate.py:8032-8041; handle at 7936).
- When `text_chunks_db is None` (possible in the naive signature), expansion is skipped: no recovery source, knob inert. Documented, not an error.

## Answer-cache key (conditional component)

Both builders gain ONE conditional component, present only when the resolved effective knob is > 0. Default-off requests build the identical argument tuple, so `compute_args_hash` is bit-identical to main and every existing entry keeps hitting. This mirrors the `keyword_fallback` pattern (operate.py:5478-5482) and the `naive_total_budget` pattern (operate.py:8144-8150); `_ANSWER_CACHE_POLICY_VERSION` does NOT need a bump, for the same reason recorded at those comments.

**KG builder** (`compute_args_hash` at operate.py:5436-5492): compute `expand_n = resolve_chunk_expand_neighbors(query_param, retrieval_config)` alongside the other retrieval reads (near 5433), and insert immediately AFTER the `kg_keyword_fallback` component (line 5482), BEFORE the `*_rerank_cache_key(...)` call (5484-5489):

```python
# Present only when adjacent-chunk expansion is enabled. A default-off
# request builds the identical key tuple, so existing entries keep hitting;
# no _ANSWER_CACHE_POLICY_VERSION bump. Read from retrieval_config -- the
# same snapshot the expansion consumer reads in this path.
*(("\n<kg_adjacent_expansion>\n", expand_n) if expand_n > 0 else ()),
```

**Naive builder** (`compute_args_hash` at operate.py:8119-8155): compute `expand_n = resolve_chunk_expand_neighbors(query_param, global_config)`, and insert immediately AFTER the `naive_total_budget` component (line 8150), BEFORE the `system_prompt` component (8151):

```python
*(("\n<naive_adjacent_expansion>\n", expand_n) if expand_n > 0 else ()),
```

The component carries the EFFECTIVE value, not the raw request value: two requests with request 0 under different configs build different contexts and must key differently; a request override keys on the override.

**Cache-row metadata** (not hashed): add `"chunk_expand_neighbors": expand_n` to the `queryparam_dict` saved with the entry - KG after `"kg_chunk_pick_method"` (operate.py:5542), naive at the analogous spot (8184+). Mirrors `"related_chunk_number"` at 5541; observability only, no continuity impact.

The keyword-extraction cache (operate.py:5836-5842, `cache_type="keywords"`) is NOT an answer cache and gains nothing.

## Helper relocation (enables heading parity without a layering inversion)

`_truncate_section_context` (operate.py:287-331) is a pure token-budgeting function needed by the utils-side expansion helper for neighbor headings. utils.py cannot import operate.py at module level (operate imports utils). **Relocate the function verbatim to utils.py** next to the other truncation helpers, and import it back in operate.py's existing utils import block. `lightrag.operate._truncate_section_context` stays resolvable, so the existing importers keep working unchanged: tests/extraction/test_entity_extraction_stability.py (five tests, lines 1593-1691) and tests/api/routes/test_concurrent_query_tokenizer.py:153. utils.py gains imports of `HEADING_BREADCRUMB_SEP` and `format_parent_headings` from `lightrag.chunk_schema` (a leaf module: it imports only constants) and `DEFAULT_MAX_SECTION_CONTEXT_TOKENS` from constants. Behavior is byte-identical; this is a move, not a rewrite. Rejected alternatives: a function-level lazy import of operate from utils (layering inversion, runtime coupling), and duplicating the collapse logic (two copies drift).

## Accepted residues and recovery paths

Per AGENTS.md *Consistency without transactions*, every residue is written down with its direction and recovery:

| Residue | Direction | Recovery |
|---|---|---|
| Derived neighbor key misses (chunk deleted, document end, collision-downgraded duplicate) | Harmless: optional context absent, never wrong content | Heals on the next query after re-ingestion; no action needed |
| Seed recovery row is None (chunk vanished between retrieval and expansion) | Harmless: seed still renders, expansion lost | Next query re-reads current storage |
| Non-positional seed (three key classes) | Documented limitation: no expansion for that seed | Future neighbor index (out of scope); never pseudo-derive |
| Request 0 cannot force off a config-on expansion | Documented limitation: operator config wins | Operator sets config 0 |
| KG snapshot vs naive per-call divergence on live mutation | Inherited from `related_chunk_number` discipline; key syncs with consumer per path | Restart or re-init captures the new snapshot |
| Redundant seed read when headings are on | Accepted cost, opt-in path only, O(seeds) KV reads | None needed |
| Neighbor dropped by token budget | Harmless: seeds keep priority; trailing neighbors are the first casualties | Raise `max_total_tokens` |

No residue loses data or surfaces a chunk from another document: derivation is keyed by the seed's own `full_doc_id`, and every appended chunk is a real fetched row.

## Implementation pins

### Knob implementation (QueryParam + config + API + conditional cache key + positional compat)

- Append points exactly as pinned above: base.py after 191; lightrag.py after 1615; query_routes.py after 82.
- **Positional-compat adjudication**: the legacy lists in tests/test_dataclass_positional_compatibility.py stay FROZEN. `_LEGACY_POSITIONAL_ORDER` (lines 37-54) and `_LEGACY_LIGHTRAG_INIT_ORDER` (lines 130-202) pin the historical prefix; `user_prompt_prefix` and `keyword_extraction_json_mode` were NOT added to the LightRAG list - each got its own append-order test (220-230). Follow that established pattern: extend `test_new_fields_are_appended_after_the_legacy_ones` (62-65) with a `chunk_expand_neighbors` assertion for QueryParam, and add one LightRAG append-order test mirroring 226-230 (`params.index("chunk_expand_neighbors") > params.index("_storages_status")`). Do NOT append to `_LEGACY_LIGHTRAG_INIT_ORDER`: the new field sits after two fields the list deliberately excludes, so a literal append would break the prefix assertion and change the list's documented meaning. (The file's frozen-list convention wins over an "append to the list" reading.)
- The existing 15/16-argument positional constructions (tests 68-94, 97-119) must stay green UNCHANGED - that is the compatibility proof.
- Red-first obligations: default-0 query context byte-identical to main (snapshot); default-0 `args_hash` bit-identical to main (cache continuity); positive knob produces a different key (no cross-serving); positional compat at both classes; API exposure (omitted/null inherits, explicit int passes).
- Extend-before-add hosts: tests/llm/test_query_cache_keyword_fallback.py (the conditional-component pattern host), tests/llm/test_query_cache_user_prompt_prefix.py (shared helpers `_answer_cache_keys`, `_FakeKVStorage`, `_run_kg`, `_query_global_config`), tests/llm/test_query_cache_kg_chunk_selection.py (snapshot-source discipline), tests/test_dataclass_positional_compatibility.py, tests/api/routes (QueryRequest).

### Expansion implementation (recovery + derivation + insertion + budget)

- Implement `_expand_adjacent_chunks` and `resolve_chunk_expand_neighbors` in utils.py; relocate `_truncate_section_context` as pinned; thread `text_chunks_db` through the two signatures and two call sites.
- Red-first obligations: +/-N neighbors fetched within the same document; order boundaries and the negative-order guard; dedup by chunk_id; neighbors counted in the token budget and dropped first under pressure; cross-chunk context recovery demo; **neighbors survive `enable_rerank=True`** (never reranked, never score-filtered, never cap-cut); the three non-derivable classes skipped; default-off zero expansion.
- Extend-before-add hosts: tests/llm/test_process_chunks_unified_two_stage_truncation.py, tests/operate/test_operate_truncation_order.py, tests/operate/test_kg_total_token_budget.py, tests/operate/test_naive_total_token_budget.py, tests/operate/test_operate_vector_context.py, tests/llm/test_apply_rerank_result_validation.py. The relocated helper's existing tests (tests/extraction, tests/api/routes) must stay green with unchanged imports.
- Test discipline per docs/design/BackendTestingGuide.md: offline markers, mirror directories, no real sleeps, `pytest.raises`, fakes record-and-raise, parametrize over loops, prove the setup reaches the path (a stubbed reranker actually ran; an injected miss actually skipped).

## Anchors at HEAD 7ddd6e872

| Symbol | File | Line(s) | Previous anchor (at 996684da0) |
|---|---|---|---|
| `kg_query` answer-cache `compute_args_hash` | lightrag/operate.py | 5436-5492 | ~5433-5489 |
| `keyword_fallback` conditional component | lightrag/operate.py | 5482 (comment 5478-5481) | ~5479 |
| `retrieval_config` / `related_chunk_number` read | lightrag/operate.py | 5424-5429 | ~5424 |
| `queryparam_dict` (KG cache metadata) | lightrag/operate.py | 5525-5543 | - |
| keyword-extraction cache (NOT answer cache) | lightrag/operate.py | 5836-5842 | - |
| `_get_vector_context` / vector chunk dict | lightrag/operate.py | 5949 / 5988-5998 | ~5946 / ~5988-5994 |
| `_fit_kg_context_to_total_budget` (chunk prefix fit) | lightrag/operate.py | 6532-6654 (6649-6654) | - |
| `_attach_content_headings` | lightrag/operate.py | 6657-6700 | ~6654-6697 |
| `_merge_all_chunks` round-robin construction | lightrag/operate.py | 6703-6808 (6755-6796) | ~6760-6793 |
| `_build_context_str` (no text_chunks_db today) | lightrag/operate.py | 6811-6824 | - |
| KG `process_chunks_unified` call / rendered fit | lightrag/operate.py | 6963-6972 / 6976-6986 | ~6960 / ~6973 |
| `_build_query_context` / `budget_config` snapshot | lightrag/operate.py | 7074 / 7122-7124 / 7173 | - |
| `_fit_naive_chunks_to_total_budget` | lightrag/operate.py | 7864-7900 | - |
| `naive_query` implementation | lightrag/operate.py | 7929 | ~7921 |
| naive `process_chunks_unified` call / rendered fit | lightrag/operate.py | 8032-8041 / 8061-8078 | ~8024 / ~8053 |
| naive answer-cache `compute_args_hash` | lightrag/operate.py | 8119-8155 | ~8111-8147 |
| `naive_total_budget` conditional component | lightrag/operate.py | 8150 (comment 8144-8149) | ~8142 |
| `_truncate_section_context` (to relocate) | lightrag/operate.py | 287-331 | - |
| `process_chunks_unified` | lightrag/utils.py | 8229-8362 | ~8229 |
| rerank step / `top_n` | lightrag/utils.py | 8266-8280 / 8271 | ~8268 |
| `min_rerank_score` filter (default 0.5) | lightrag/utils.py | 8282-8305 / 8284 | ~8283 |
| `chunk_top_k` hard cap | lightrag/utils.py | 8307-8313 | ~8308 |
| token truncation call | lightrag/utils.py | 8329-8334 | ~8329 |
| DC id assignment | lightrag/utils.py | 8355-8360 | - |
| `_truncate_chunks_for_unified_context` | lightrag/utils.py | 9025-9074 | - |
| `truncate_list_by_token_size` (prefix-keeping) | lightrag/utils.py | 4855-4880 | - |
| `convert_to_user_format` chunk projection | lightrag/utils.py | 8898-8907 | - |
| `generate_reference_list_from_chunks` | lightrag/utils.py | 8935-8998 | - |
| `render_chunks_context_text` | lightrag/utils.py | 9001-9022 | - |
| `build_chunks_dict_from_chunking_result` | lightrag/utils_pipeline.py | 150-207 | ~150-206 |
| explicit chunk_id branch | lightrag/utils_pipeline.py | 171-176 | ~171-176 |
| positional branch | lightrag/utils_pipeline.py | 177-178 | ~178 |
| mdhash fallback | lightrag/utils_pipeline.py | 180 | ~180 |
| collision guard | lightrag/utils_pipeline.py | 182-187 | ~183-187 |
| `QueryParam` / `disable_user_prompt_prefix` | lightrag/base.py | 91-191 / 184-191 | ~91-191 / ~184/191 |
| `chunk_top_k` field | lightrag/base.py | 119-122 | - |
| `BaseKVStorage.get_by_ids` | lightrag/base.py | 834 (class 745) | ~834 |
| `iter_rows` (not hot-path) | lightrag/base.py | 952-973 | ~952 |
| `related_chunk_number` config field | lightrag/lightrag.py | 891-894 | ~890 |
| last field `enable_relation_candidate_limit` | lightrag/lightrag.py | 1605-1615 | - |
| `_build_global_config` / `asdict` | lightrag/lightrag.py | 1853 / 1855 | ~1840 |
| `QueryRequest` / `chunk_top_k` field | lightrag/api/routers/query_routes.py | 34 / 77-82 | ~34 |
| `to_query_params` (exclude_none) | lightrag/api/routers/query_routes.py | 278-290 | - |
| `DEFAULT_CHUNK_TOP_K = 20` | lightrag/constants.py | 68 | ~68 |
| `DEFAULT_MAX_SECTION_CONTEXT_TOKENS = 256` | lightrag/constants.py | 53 | - |
| `DEFAULT_RELATED_CHUNK_NUMBER = 5` | lightrag/constants.py | 73 | - |
| `format_parent_headings` / `HEADING_BREADCRUMB_SEP` | lightrag/chunk_schema.py | 148 / 38 | - |
| `get_by_ids` None-on-miss reference impl | lightrag/kg/json_kv_impl.py | 388-407 | - |
| QueryParam positional tests | tests/test_dataclass_positional_compatibility.py | 37-54, 62-65, 68-119 | ~90-119 |
| `_LEGACY_LIGHTRAG_INIT_ORDER` + append-order tests | tests/test_dataclass_positional_compatibility.py | 126-202, 220-230 | ~126-129 |

## Known gaps and future work

- Non-derivable key classes have no neighbor lookup. A neighbor index (ingestion-side adjacency map) would close it; out of scope here, named in the upstream proposal.
- Neighbors are not reranked against the query. Deeper rerank integration (scoring the expanded window as a unit) is a separate evidence-bearing change.
- Engine-side lexical retrieval would make expansion robust across key classes; archived as a future iteration.
- `env.example` does not advertise `CHUNK_EXPAND_NEIGHBORS`; this contract is its documentation until the author decides otherwise.
