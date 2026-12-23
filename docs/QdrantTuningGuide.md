# Qdrant Tuning Guide

Opt-in tuning for `QdrantVectorDBStorage` through environment variables: collection
quantization, on-disk vector storage, and search-time parameters. **Nothing changes
when the variables are unset** — collections and queries behave exactly as before.

Vector RAM is the main cost of a Qdrant deployment: 1M chunk, entity and relation
vectors at 1024 dimensions are about 4 GB of float32 before the HNSW graph. Qdrant's
built-in answer is quantization (scalar int8 is ~4x smaller, binary ~32x smaller)
plus moving the original vectors to disk while a quantized copy stays in RAM to
serve searches, with rescoring of the top candidates against the originals.

## Variables

| Variable | Values | Default | Effect |
|---|---|---|---|
| `QDRANT_QUANTIZATION` | `none`, `scalar`, `binary` | unset | Quantization of the collection (`scalar` = int8). |
| `QDRANT_QUANTIZATION_ALWAYS_RAM` | `true` / `false` | unset | Keep the quantized vectors in RAM. Needs `QDRANT_QUANTIZATION=scalar` or `binary`. When unset, applying quantization or changing its kind writes `true`; otherwise the collection's value is left alone. |
| `QDRANT_VECTORS_ON_DISK` | `true` / `false` | unset | Store the original vectors on disk (mmap); only the quantized copy stays in RAM. |
| `QDRANT_SEARCH_HNSW_EF` | integer >= 1 | unset | `hnsw_ef` for every query LightRAG issues. |
| `QDRANT_SEARCH_RESCORE` | `true` / `false` | unset | Rescore quantized candidates with the original vectors. When unset: `true` if `QDRANT_SEARCH_OVERSAMPLING` is set, otherwise Qdrant decides — it rescores binary but **not** scalar. |
| `QDRANT_SEARCH_OVERSAMPLING` | float >= 1.0 | unset | Fetch `oversampling * top_k` quantized candidates before rescoring. |

```env
QDRANT_QUANTIZATION=scalar
QDRANT_VECTORS_ON_DISK=true
QDRANT_SEARCH_HNSW_EF=512
QDRANT_SEARCH_OVERSAMPLING=2.0
```

Invalid values fail at startup with a message naming the variable, never at the
first query:

```
ValueError: QDRANT_QUANTIZATION must be one of ('none', 'scalar', 'binary'), got 'turbo'
ValueError: QDRANT_SEARCH_OVERSAMPLING must be a finite number >= 1.0, got '0.5'
```

`QDRANT_VECTORS_ON_DISK=true` without `QDRANT_QUANTIZATION=scalar` or `binary` is
allowed with a warning: the original vectors move to disk with no RAM-resident
quantized copy, so searches read them from disk (the HNSW graph still serves from
RAM). It is meant to be combined with quantization.

**Rescoring interacts with `cosine_better_than_threshold`.** Every LightRAG query
passes that threshold as `score_threshold`, and without rescoring the returned
scores are the quantized approximations, so the threshold cuts on those:

- **Scalar** is not rescored unless you set `QDRANT_SEARCH_RESCORE=true` or
  `QDRANT_SEARCH_OVERSAMPLING`. The error is small (at most 0.005 in a check with
  20,000 synthetic 256-d vectors), so it only matters for results right at the
  threshold.
- **Binary** is rescored by default. With `QDRANT_SEARCH_RESCORE=false` its scores
  are not on the cosine scale at all (off by more than 200 in the same check), so
  the threshold no longer filters as configured. LightRAG logs a warning at startup
  for this combination; do not use it.

## How LightRAG applies the settings

- **New collections** are created with the configured quantization and `on_disk`.
- **Existing collections** are updated in place with `update_collection` only when
  a variable is *set* and differs from what the collection has (quantization kind,
  `always_ram`, `on_disk`). Qdrant re-quantizes in the background and keeps serving.
  When a variable is **unset**, an existing collection is left exactly as it is — a
  second server with an older `.env` does not undo the first one's setting.
- **Queries** pass `SearchParams(hnsw_ef=..., quantization=QuantizationSearchParams(rescore=..., oversampling=...))`
  only when at least one `QDRANT_SEARCH_*` variable is set; otherwise the call
  shape is unchanged (server defaults). `rescore` is sent as `true` when only
  `QDRANT_SEARCH_OVERSAMPLING` is set, because oversampling only pays off when the
  extra candidates are then rescored with the original vectors.

The Qdrant collection is shared by every workspace that uses the same embedding
model (payload partitioning on `workspace_id`), so these settings are **per
collection, not per workspace**. Each of the chunks, entities and relations
collections gets them independently.

Operational notes:

- Enabling quantization on a large existing collection triggers a background
  re-quantization that takes time and extra resources; searches keep working
  throughout. The in-place change is logged at **WARNING** with the old and new
  value of every setting that changed, e.g. `quantization none -> scalar,
  on_disk False -> True` — it is the runtime signal that two servers with
  different settings are fighting over a shared collection. Watch `status` and
  `optimizer_status` in `GET /collections/{name}` while the rebuild runs (`status`
  is `green` when it is done; newer servers also list the running tasks under
  `GET /collections/{name}/optimizations`), and expect disk usage to grow temporarily while the new
  quantized index is built next to the old storage.
- Two servers configured with *different* set values fight on every restart (the
  last one to start wins until the next restart). Keep the tuning identical across
  servers that share a Qdrant collection.
- The scalar quantile is fixed at `0.99` (Qdrant's recommended example value). An
  existing collection is not updated only because its quantile differs, but a
  change of the kind or of `always_ram` writes the whole quantization config and
  so resets the quantile to `0.99`.
- `always_ram` is deprecated upstream in favor of `memory`, but works across the
  whole pinned client range (`qdrant-client>=1.11,<2.0`).
- LightRAG always configures a Qdrant *server*: `QDRANT_URL`, defaulting to the
  client's `http://localhost:6333` when unset. The client's in-memory local mode
  is never used, so the tuning always applies to a server.
- Out of scope: product quantization, named/multi vectors, sparse vectors.

## Measured results

Measured with Qdrant 1.20.4 (Docker, fresh container per configuration), 100,000
vectors at 1024 dimensions, collection shaped exactly like LightRAG's
(`HnswConfigDiff(payload_m=16, m=0)`, tenant keyword index on `workspace_id`),
and every query filtered by `workspace_id` the way LightRAG's queries are.
Recall is `recall@10` against exact brute-force ground truth; latency is
client-side p50 over 100 queries (single client, gRPC).

**Memory** (after full optimization):

| Configuration | Container total | Anonymous (heap) | File-backed |
|---|---|---|---|
| none (float32 in RAM) | 566 MiB | 148 MiB | 441 MiB |
| scalar | 851 MiB | 424 MiB | 441 MiB |
| scalar + `QDRANT_VECTORS_ON_DISK=true` | 444 MiB | 409 MiB | 53 MiB |
| binary | 562 MiB | 142 MiB | 443 MiB |
| binary + `QDRANT_VECTORS_ON_DISK=true` | 167 MiB | 142 MiB | 61 MiB |

The important shape: **scalar quantization alone adds memory** (the int8 copy is
built while the float32 originals stay resident). The RAM saving comes from
combining it with `QDRANT_VECTORS_ON_DISK=true`, which drops the originals out of
RAM. Binary plus on-disk is the smallest by far.

**Latency and recall** (p50 ms / recall@10):

| Configuration | Server defaults | `HNSW_EF=512` | + rescore, oversampling 2.0 | + oversampling 4.0 |
|---|---|---|---|---|
| none | 13.1 / 0.434 | 35.5 / 0.894 | — | — |
| scalar | 7.3 / 0.413 | 11.3 / 0.853 | 17.1 / 0.878 | — |
| scalar + on-disk | 7.2 / 0.351 | 11.8 / 0.826 | 17.0 / 0.840 | — |
| binary | 4.5 / 0.133 | 6.1 / 0.168 | 5.8 / 0.250 | 6.4 / 0.334 |
| binary + on-disk | 6.2 / 0.127 | 7.2 / 0.177 | 7.1 / 0.248 | 8.4 / 0.329 |

Read these as *relative* comparisons, not absolutes:

- The data was synthetic (100 gaussian clusters, unit-normalized) — near-worst-case
  for quantization recall, especially binary. Real embedding corpora generally
  quantize far better; Qdrant's own guidance reports ~95% recall for binary
  quantization with rescoring on real 1024-d embeddings. **Measure on your own
  corpus before choosing binary.**
- The one robust takeaway: at matched `hnsw_ef`, scalar + rescore reached ~98% of
  the float32 recall at roughly half the p50 latency on this workload.
- The server-default search (no `hnsw_ef`) showed weak recall on this collection
  shape (payload HNSW with `m=0`). Setting `QDRANT_SEARCH_HNSW_EF` explicitly
  (e.g. 128-512) and comparing recall against your unquantized baseline is part
  of the recipe, not optional polish.

**Extrapolated to 1M x 1024-d points** (vector bytes scale linearly; heap and HNSW
graph come on top):

| Storage | Size |
|---|---|
| float32 originals | ~3.8 GiB (~4 GB) |
| int8 scalar copy | ~0.95 GiB |
| 1-bit binary copy | ~0.12 GiB |

## Choosing a configuration

- **RAM pressure, balanced (start here)**: `QDRANT_QUANTIZATION=scalar`,
  `QDRANT_VECTORS_ON_DISK=true`, `QDRANT_SEARCH_HNSW_EF=512`,
  `QDRANT_SEARCH_OVERSAMPLING=2.0` (which also turns rescoring on). Originals on disk,
  int8 copy in RAM, candidates rescored against the originals.
- **Extreme RAM constraints**: `QDRANT_QUANTIZATION=binary` with
  `QDRANT_VECTORS_ON_DISK=true` and a higher oversampling (3-4x). Never turn
  rescoring off here (see the note above). Verify recall on your corpus first — on
  adverse data it can be unusable, as the table shows.
- **Latency-sensitive, RAM available**: scalar with the originals still in RAM, plus
  `QDRANT_SEARCH_HNSW_EF`, was about three times faster than float32 at the same
  `hnsw_ef`, with slightly lower recall. Rescoring wins part of that recall back for
  some of the speed. Binary was faster still, but with far lower recall.
- **No quantization, tuned search**: `QDRANT_SEARCH_HNSW_EF` alone works on
  unquantized collections and was the highest-recall config measured.
