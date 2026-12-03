# LightRAG Docker Deployment

A lightweight Knowledge Graph Retrieval-Augmented Generation system with multiple LLM backend support.

## 🚀 Preparation

### Clone the repository:

```bash
# Linux/MacOS
git clone https://github.com/HKUDS/LightRAG.git
cd LightRAG
```
```powershell
# Windows PowerShell
git clone https://github.com/HKUDS/LightRAG.git
cd LightRAG
```

### Configure your environment:

```bash
# Linux/MacOS
cp env.example .env
# Edit .env with your preferred configuration
```
```powershell
# Windows PowerShell
Copy-Item env.example .env
# Edit .env with your preferred configuration
```

LightRAG can be configured using environment variables in the `.env` file:

**Server Configuration**

- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 9621)

**LLM Configuration**

- `LLM_BINDING`: LLM backend to use (lollms/ollama/openai)
- `LLM_BINDING_HOST`: LLM server host URL
- `LLM_MODEL`: Model name to use

**Embedding Configuration**

- `EMBEDDING_BINDING`: Embedding backend (lollms/ollama/openai)
- `EMBEDDING_BINDING_HOST`: Embedding server host URL
- `EMBEDDING_MODEL`: Embedding model name
- `EMBEDDING_ASYMMETRIC`: Explicitly enable query/document asymmetric embeddings
- `EMBEDDING_DOCUMENT_PREFIX`: Document prefix for prefix-based asymmetric embeddings (or `NO_PREFIX`)
- `EMBEDDING_QUERY_PREFIX`: Query prefix for prefix-based asymmetric embeddings (or `NO_PREFIX`)

See [Asymmetric Embedding Configuration](./AsymmetricEmbedding.md) for prefix
validation rules and provider-specific behavior.

**RAG Configuration**

- `MAX_ASYNC_LLM`: Base maximum LLM concurrency (deprecated alias: `MAX_ASYNC`). It also sets the per-document chunk-extraction task limit, while each entity/relation merge phase uses twice that task limit; see [File Processing Pipeline Specification](./FileProcessingPipeline.md) for the full pipeline and role-override rules.
- `MAX_TOTAL_TOKENS`: Maximum total token budget for query context (entities, relations, and text chunks).
- `EMBEDDING_DIM`: Embedding dimensions

## 🐳 Docker Deployment

Docker instructions work the same on all platforms with Docker Desktop installed.

### Build Optimization

The Dockerfile uses BuildKit cache mounts to significantly improve build performance:

- **Automatic cache management**: BuildKit is automatically enabled via `# syntax=docker/dockerfile:1` directive
- **Faster rebuilds**: Only downloads changed dependencies when `uv.lock` or `bun.lock` files are modified
- **Efficient package caching**: UV and Bun package downloads are cached across builds
- **No manual configuration needed**: Works out of the box in Docker Compose and GitHub Actions

### Start LightRAG server:

```bash
docker compose up -d
```

If you used the interactive setup, start the generated stack with:

```bash
docker compose -f docker-compose.final.yml up -d
```

The interactive setup keeps `.env` host-usable. Container-only hostnames such as `postgres` or `host.docker.internal`, along with staged SSL paths under `/app/data/certs/`, are injected into the generated `docker-compose.final.yml` for the `lightrag` service instead of being persisted back into `.env`.
On reruns, unchanged wizard-managed service blocks in `docker-compose.final.yml` are preserved by
default. To repair or fully regenerate those managed blocks from the bundled templates, rerun the
matching setup target with `make env-base-rewrite` or `make env-storage-rewrite`.

If the generated stack includes local Milvus, compose resolves `MINIO_ACCESS_KEY_ID` and
`MINIO_SECRET_ACCESS_KEY` at startup from the repo `.env` or exported shell environment. The
generated compose file does not snapshot those values, and `docker compose` exits immediately if
either variable is missing.

Before exposing the generated stack beyond localhost, run:

```bash
make env-security-check
```

That command audits the current `.env` for missing authentication, unsafe whitelist settings, weak
JWT secrets, and other setup-level security risks without rewriting any files.

LightRAG Server uses the following paths for data storage:

```
data/
├── rag_storage/    # RAG data persistence
└── inputs/         # Input documents
```

### Container security (non-root)

The official images run the server as a non-root user (`lightrag`, uid/gid `1000`) to satisfy CIS Docker Benchmark 4.1. The behavior is designed so existing deployments keep working on upgrade:

- The container starts as root, takes ownership of the writable data directories, then drops to uid 1000 via `gosu`. This means **existing root-owned bind-mount / PVC data is adopted automatically** — no manual `chown` is needed when upgrading from an older image.
- Ownership is fixed for `/app/data` **and** any custom locations you set via `WORKING_DIR`, `INPUT_DIR`, `PROMPT_DIR`, or `TIKTOKEN_CACHE_DIR`, so pointing data outside `/app/data` still works.
- If you instead start the container with an explicit non-root user (Compose `user: "1000:1000"` or Kubernetes `runAsUser: 1000`), the startup `chown` is skipped — make sure the mounted directories are already owned by that uid.
- `.env` is **not** chowned, so the host keeps ownership and you can edit it freely. It only needs to be *readable* by uid 1000, which the default `0644` permission satisfies. A `.env` mounted read-only as `0600`/`0400` owned by a different uid will fail to load (clear `PermissionError` at startup); make it readable by uid 1000, or supply configuration via environment variables instead (`env_file:` / `environment:`, or k8s `env` / `envFrom`).

Passing server flags still works as before, e.g. `docker run ghcr.io/hkuds/lightrag:latest --port 9622`.

> Note: the image starts as root and drops privileges at runtime (the pattern used by the official PostgreSQL/Redis images), so the *running process* is non-root while the image's configured `USER` is still root. Scanners that judge CIS 4.1 purely from the `USER` directive may still flag the image even though no server process runs as root.

### Optional: local vLLM embedding and reranker

To run embedding and/or reranking locally with vLLM, run `make env-base` and answer `yes` when prompted to run the embedding model and rerank service locally via Docker.
That configures the embedding service to use `BAAI/bge-m3` on port 8001 with a local vLLM server, and can also add a `vllm-rerank` service on port 8000.

Alternatively, rerun `make env-base` later and enable only the rerank Docker prompt to add the `vllm-rerank` service automatically.
vLLM provides a `v1/rerank` endpoint that works with the `cohere` binding.

Example `docker-compose.override.yml` for GPU hosts (embedding + reranker):

```yaml
services:
  vllm-embed:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    command: >
      --model BAAI/bge-m3
      --port 8001
      --dtype float16
    ports:
      - "8001:8001"
    volumes:
      - ./data/hf-cache:/root/.cache/huggingface
    ipc: host
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

  vllm-rerank:
    image: vllm/vllm-openai:latest
    runtime: nvidia
    command: >
      --model BAAI/bge-reranker-v2-m3
      --port 8000
      --dtype float16
    ports:
      - "8000:8000"
    volumes:
      - ./data/hf-cache:/root/.cache/huggingface
    ipc: host
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

For CPU-only hosts, use the official CPU image instead:

```yaml
services:
  vllm-embed:
    image: vllm/vllm-openai-cpu:latest
    command: >
      --model BAAI/bge-m3
      --port 8001
      --dtype float32
    ports:
      - "8001:8001"
    volumes:
      - ./data/hf-cache:/root/.cache/huggingface

  vllm-rerank:
    image: vllm/vllm-openai-cpu:latest
    command: >
      --model BAAI/bge-reranker-v2-m3
      --port 8000
      --dtype float32
    ports:
      - "8000:8000"
    volumes:
      - ./data/hf-cache:/root/.cache/huggingface
```

Add the embedding and rerank config to `.env`:

```bash
EMBEDDING_BINDING=openai
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIM=1024
EMBEDDING_BINDING_HOST=http://localhost:8001/v1
EMBEDDING_BINDING_API_KEY=local-key
VLLM_EMBED_DEVICE=cpu

RERANK_BINDING=cohere
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_BINDING_HOST=http://localhost:8000/rerank
RERANK_BINDING_API_KEY=local-key
VLLM_RERANK_DEVICE=cpu
```

If LightRAG runs in Docker while vLLM runs on the host, the generated compose file rewrites those endpoints to:

```bash
EMBEDDING_BINDING_HOST=http://host.docker.internal:8001/v1
RERANK_BINDING_HOST=http://host.docker.internal:8000/rerank
```

For GPU, set:

```bash
VLLM_EMBED_DEVICE=cuda
VLLM_RERANK_DEVICE=cuda
```

Ensure the NVIDIA Container Toolkit is installed and the host has CUDA drivers available.
The setup wizard uses the CPU image by default for `cpu` device and the GPU image for `cuda` device.
When rerunning `make env-base`, an existing `VLLM_EMBED_DEVICE` / `VLLM_RERANK_DEVICE` value is
preserved instead of being overwritten by a fresh GPU auto-detection result.
Those templates already pin the matching vLLM `--dtype` (`float32` on CPU, `float16` on CUDA), so no separate `VLLM_*_DTYPE` environment variables are needed.

### SSL certificates

The setup wizard stages TLS certificate files under `./data/certs/` before generating the compose file.
This keeps generated host mounts under the same `./data` root used by the default Docker deployment.

### Custom UI content

`docker-compose.yml` and `docker-compose-full.yml` mount `./data/ui_templates`
read-only at `/app/data/ui_templates` and set `UI_TEMPLATES_DIR` to it. That
entry overrides the same key in `.env`, like `WORKING_DIR` and `INPUT_DIR`, so
one `.env` full of host paths keeps serving a source run as well. Both stay
inert until the directory actually holds a bundle: with no `manifest.json`
in it the server logs a warning naming the directory and serves its built-in
branding, so the default deployment starts normally. Drop a bundle in and
restart, and the server replaces the welcome page, the login-page text and user
agreement, the query empty state, the copyright line and the brand logo with the
bundle's content — per language, without rebuilding the frontend. From that point on the bundle
is validated in full: an invalid one makes the server refuse to start.

Create the directory before the first `up` so it is not created root-owned by
Docker:

```bash
mkdir -p ./data/ui_templates
cp -r docs/ui_templates_example/* ./data/ui_templates/
```

**Podman**: `docker-compose.podman.yml` keeps the mount and `UI_TEMPLATES_DIR`
commented out, because Podman is stricter than Docker about a bind mount whose
host source is missing. There, create the directory first and then uncomment
**both** — uncommenting the environment entry alone leaves the server pointed
at a path that is not mounted, and it refuses to start.

See [UserDefinedUI.md](./UserDefinedUI.md) ([中文](./UserDefinedUI-zh.md)) for
the bundle format and the full deployment guide.

### Embedding tokenizer files

`EMBEDDING_TOKENIZER=hf:<name>` reads a local `tokenizer.json`; see
[Embedding Tokenizer](./LightRAG-API-Server.md#embedding-tokenizer)
([中文](./LightRAG-API-Server-zh.md#embedding-分词器)) for when it is needed.
Both images include the `tokenizers` library and ship the `BAAI/bge-m3` file
under `/app/data/tokenizers` (pinned and hash-verified at build time), and
`docker-compose.yml` sets `TOKENIZER_DIR=/app/data/tokenizers`. Like
`WORKING_DIR`, that entry overrides the host path in `.env`, so the same
`hf:<name>` works in a source run and in the container.

**`BAAI/bge-m3`:** set `EMBEDDING_TOKENIZER=hf:BAAI/bge-m3` in `.env`; no mount
is needed. The compose file `make env-*` generates does not mount a tokenizer
directory either, and it warns when `EMBEDDING_TOKENIZER` names an absolute host
path that the container cannot read.

**Another model:** mount a host directory with its file yourself:

1. Put the file on the host at `./tokenizers/hf/<name>/tokenizer.json`. If you
   also use `bge-m3` there, add it with `lightrag-download-cache --hf-tokenizers`.
2. In `.env`, set `EMBEDDING_TOKENIZER=hf:<name>`. Leave `TOKENIZER_DIR` unset
   (default `./tokenizers`), or set it to the host directory you use.
3. In `docker-compose.yml` (or the generated `docker-compose.final.yml`),
   uncomment or add `- ./tokenizers:/app/data/tokenizers:ro`, with your host
   directory on the left.

The mount takes the place of the image's tokenizer directory, bundled files
included, so it must hold every tokenizer `.env` names. If the file is not
there, the server refuses to start and the error names the path it tried.

### PostgreSQL image

The interactive setup defaults PostgreSQL to the official pgvector image, `pgvector/pgvector:pg18-trixie`. pgvector is the only extension the PostgreSQL storages need: `PGVectorStorage` uses it, and `PGTableGraphStorage`, the PostgreSQL graph storage, keeps the entity-relation graph in ordinary indexed tables. The tag is a multi-architecture manifest covering `linux/amd64` and `linux/arm64`.

On first start the image creates the user, password, and database from the `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` environment variables. The setup wizard prompts for these values (defaulting to `rag` / `rag` / `lightrag`) and injects them into the generated `docker-compose.final.yml`, so you can choose any user, password, and database name.

**Deployments on `PGGraphStorage`.** `PGGraphStorage` is deprecated and will be removed in a future release. It needs Apache AGE, which the pgvector image does not have. The wizard offers `PGGraphStorage` only to a deployment whose `.env` already selects it. Such a deployment can keep it: the wizard then generates the PostgreSQL service with `gzdaniel/postgres-for-rag:pg18-age-pgvector`, the image earlier versions used for everyone, and a rerun keeps the image of a PostgreSQL service it already manages. To leave AGE behind, follow [Migrate from PGGraphStorage to PGTableGraphStorage](#migrate-from-pggraphstorage-to-pgtablegraphstorage) below.

Please note that data file formats are incompatible across different PostgreSQL major versions; once this Docker image is deployed, it cannot be rolled back to a previous version.

#### Migrate from PGGraphStorage to PGTableGraphStorage

The graph is copied without re-indexing the documents, and every step that reads or removes the AGE graph needs the AGE image, so the image is switched last. Run the steps in order from the directory that holds `docker-compose.final.yml`. The commands use the wizard's default user `rag` and database `lightrag`; substitute the `POSTGRES_USER` and `POSTGRES_DB` of your `postgres` service.

1. **Back up the database.** `pg_dump` needs AGE to read the graph tables, so take the backup now, on the AGE image:

   ```bash
   docker compose -f docker-compose.final.yml exec -T postgres \
     pg_dump -U rag -d lightrag -Fc > lightrag-before-graph-migration.dump
   ```

2. **Copy the graph.** The tool ships with LightRAG 1.5.7 and later, so update the LightRAG image first (`pull`, or `build` for an image you build locally). Stop the server, then run the tool in a one-off container of the `lightrag` service. That container reads the mounted `.env` and the service's `environment:` block, so it reaches the `postgres` service and the workspace the server uses. Run it without `--apply` first: the dry run reports what the real run will do.

   ```bash
   docker compose -f docker-compose.final.yml pull lightrag
   docker compose -f docker-compose.final.yml stop lightrag
   docker compose -f docker-compose.final.yml run --rm --no-deps lightrag \
     python -m lightrag.tools.migrate_graph_storage
   docker compose -f docker-compose.final.yml run --rm --no-deps lightrag \
     python -m lightrag.tools.migrate_graph_storage --apply
   ```

   Go on only when the apply run exits 0 and reports `'verified': True`. If other servers keep their graphs in the same database under other workspaces, migrate each of them the same way (`--workspace <name>`) before step 4. [README_MIGRATE_GRAPH_STORAGE.md](../lightrag/tools/README_MIGRATE_GRAPH_STORAGE.md) has the preconditions, the refusals and the report fields.

3. **Switch the server.** Choose `PGTableGraphStorage` with `make env-storage`, start the stack with `docker compose -f docker-compose.final.yml up -d`, and check the graph, for example in the WebUI graph view. The wizard keeps the image of the PostgreSQL service it already manages, so the database still runs the AGE image and the old graph is untouched. To roll back, do it before the server ingests new documents, because anything written after the switch exists only in the new tables. The wizard no longer offers `PGGraphStorage` once `.env` selects another graph storage, so set `LIGHTRAG_GRAPH_STORAGE=PGGraphStorage` in `.env` by hand and restart the server with `docker compose -f docker-compose.final.yml up -d --force-recreate lightrag`.

4. **Remove the AGE graph** once you no longer need to roll back, still on the AGE image. This drops the AGE graph of every workspace in the database, so every workspace must have been migrated:

   ```bash
   docker compose -f docker-compose.final.yml exec -T postgres \
     psql -U rag -d lightrag -v ON_ERROR_STOP=1 \
     -c "SELECT ag_catalog.drop_graph(name::text, true) FROM ag_catalog.ag_graph" \
     -c "DROP EXTENSION age"
   ```

   Do not skip this step. PostgreSQL and LightRAG both start on the pgvector image with the AGE graph still in the database, but the graph tables use AGE's column type, so every later `pg_dump` fails with `could not access file "age"`. If the image was already switched, remove the graph without AGE instead: each AGE graph is a schema of the same name, listed by `SELECT name FROM ag_catalog.ag_graph`; run `DROP SCHEMA <name> CASCADE` for each one, then `DROP EXTENSION age`.

5. **Switch the image.** The wizard never replaces the image of a PostgreSQL service it already manages, so edit the `image:` line of the `postgres` service in `docker-compose.final.yml` to `pgvector/pgvector:pg18-trixie` by hand, then recreate the container with `docker compose -f docker-compose.final.yml up -d postgres`. (`make env-storage-rewrite` also writes the template image, but it regenerates every wizard-managed service and drops your other edits to them.) That tag has the same Debian base as the AGE image, so the existing data volume opens as it is. The plain `pgvector/pgvector:pg18` tag is built on an older Debian, and PostgreSQL then warns about a collation version mismatch on every connection to a database the AGE image created.

#### Build the AGE-enabled PostgreSQL image

Only `PGGraphStorage` needs Apache AGE. An AGE-enabled image can be built from the repository root with `Dockerfile.postgres`. The Dockerfile starts from `pgvector/pgvector:pg18-trixie`, builds Apache AGE for PostgreSQL 18, and installs an init script that creates both the `vector` and `age` extensions for new databases.

For local development or single-host deployment:

```bash
docker build -f Dockerfile.postgres \
  -t gzdaniel/postgres-for-rag:pg18-age-pgvector \
  .
```

To publish the image to your own registry, use a private tag:

```bash
docker build -f Dockerfile.postgres \
  -t registry.example.com/postgres-for-rag:pg18-age-pgvector \
  .
docker push registry.example.com/postgres-for-rag:pg18-age-pgvector
```

For a multi-architecture image:

```bash
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -f Dockerfile.postgres \
  -t registry.example.com/postgres-for-rag:pg18-age-pgvector \
  --push \
  .
```

After building a custom tag, update the `postgres.image` value in the generated `docker-compose.final.yml` to point at that tag. On later setup wizard reruns, existing wizard-managed service images are preserved.

### Updates

To update the Docker container:
```bash
docker compose pull
docker compose down
docker compose up
```

### Offline deployment

Software packages requiring `transformers`, `torch`, or `cuda` are not preinstalled in the docker images. Consequently, document extraction tools such as Docling, as well as local LLM models like Hugging Face and LMDeploy, cannot be used in an offline environment. These high-compute-resource-demanding services should not be integrated into LightRAG. Docling will be decoupled and deployed as a standalone service.

The main image bundles everything the native docx parser's opt-in `smart_heading` engine parameter needs: the spaCy runtime plus the pinned `zh_core_web_sm` / `en_core_web_sm` 3.8.0 models are baked in at build time, so `smart_heading` works fully offline out of the box. The lite image ships the spaCy runtime (it comes with the `api` extra) but not the models — enabling `smart_heading` there requires installing them first (`lightrag-download-cache --spacy-install`, or see [OfflineDeployment.md](./OfflineDeployment.md) for air-gapped hosts).

## 📦 Build Docker Images

### For local development and testing

```bash
# Build and run with Docker Compose (BuildKit automatically enabled)
docker compose up --build

# Or explicitly enable BuildKit if needed
DOCKER_BUILDKIT=1 docker compose up --build
```

**Note**: BuildKit is automatically enabled by the `# syntax=docker/dockerfile:1` directive in the Dockerfile, ensuring optimal caching performance.

### For production release

 **multi-architecture build and push**:

```bash
# Use the provided build script
./docker-build-push.sh
```

**The build script will**:

- Check Docker registry login status
- Create/use buildx builder automatically
- Build for both AMD64 and ARM64 architectures
- Push to GitHub Container Registry (ghcr.io)
- Verify the multi-architecture manifest

**Prerequisites**:

Before building multi-architecture images, ensure you have:

- Docker 20.10+ with Buildx support
- Sufficient disk space (20GB+ recommended for offline image)
- Registry access credentials (if pushing images)

### Verify official GHCR images with Cosign

Official LightRAG images published to GitHub Container Registry by GitHub Actions are signed with Sigstore Cosign using GitHub OIDC keyless signing.

Install `cosign`, then verify the image tag you want to run:

```bash
cosign verify ghcr.io/HKUDS/LightRAG:<tag> \
  --certificate-identity-regexp '^https://github.com/HKUDS/LightRAG/.github/workflows/(docker-publish|docker-build-manual|docker-build-lite)\.yml@refs/.+$' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Replace `<tag>` with the version tag you want to validate, for example a release tag, `latest`, `<tag>-lite`, or `lite`.
