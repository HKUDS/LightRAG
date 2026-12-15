# Parser Service Deployment

MinerU and Docling are **external services**: LightRAG talks to them over HTTP and never runs their models in-process. You need this document only if you route files to the `mineru` or `docling` engine and want to host that service yourself instead of using a hosted endpoint.

Everything here is container-side configuration for those upstream projects. Nothing on this page is a LightRAG environment variable — for the LightRAG side (which engine handles which extension, endpoints, credentials, per-engine options) see [FileProcessingPipeline.md](./FileProcessingPipeline.md).

## 1. Local Deployment of the MinerU Service


Copy `Dockerfile` and `compose.yaml` from the official GitHub repository [opendatalab/MinerU](https://github.com/opendatalab/MinerU) to your local machine. Both files can be found in the repository's `docker` directory. For special GPUs from Chinese vendors, you need to choose the corresponding `Dockerfile`.

After preparing the two files above, build the Docker image with the following command:

```bash
docker build --tag mineru:latest .
```

Once the image is built, start the API service with the following command (the `--profile api` parameter indicates starting only MinerU's API service; the service listens on port 8000 by default):

```bash
docker compose -f compose.yaml --profile api up -d
```

For image build details, GPU driver setup, model weight locations, etc., refer to the official README: <https://github.com/opendatalab/MinerU>.

**MinerU 4.0.x and `MINERU_API_MODE=local_v1`.** The `mineru-api` container above speaks the legacy `/tasks` protocol, which pairs with `MINERU_API_MODE=local`. Self-hosted MinerU 4.0.x exposes a different HTTP API: the V1 upload / parse-job / file flow (`/v1/uploads`, `/v1/parse/jobs`, `/v1/files`). Start that server with `mineru-kit api-server` from a 4.0.x release and point LightRAG at the base URL it listens on:

```bash
mineru-kit api-server
# for a keyed server, add a shared Bearer key:
mineru-kit api-server --api-key <key>
```

```bash
MINERU_API_MODE=local_v1
MINERU_LOCAL_ENDPOINT=http://<your_mineru_local_server_ip>:8000
# MINERU_API_TOKEN=<key>   # only when the server was started with --api-key
```

On a flash-only 4.0.x server (`mineru-kit api-server --tier flash`), set `MINERU_V1_TIER=flash` explicitly: 4.0.x does not fall back to flash when tier is omitted and answers `503 quality_tier_unavailable`, while MinerU 4.1+ auto-selects the only available tier.

This mode targets **MinerU 4.0.0 through 4.0.12 only**. MinerU 4.1 removed `/v1/uploads` and `/v1/parse/jobs`, so a 4.1+ server answers 404 to the V1 flow. The LightRAG-side variables are described in [FileProcessingPipeline.md §3.4](./FileProcessingPipeline.md#34-using-the-mineru-file-parsing-engine).

**MinerU 4.1+ and `MINERU_API_MODE=local_tasks`.** MinerU 4.1 replaced the V1 upload / parse-job flow with the `/v1/tasks` JSON-manifest protocol, which stays stable through 4.4.6. The same `mineru-kit` CLI starts that server; `--tier` selects the serving profile:

```bash
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier flash
# add a shared Bearer key when the service is reachable beyond localhost:
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier flash --api-key <key>
```

`--tier flash` is the cheapest profile: it answers with the small models only and never loads the VLM, which is enough for born-digital text PDFs. `--tier auto` may pull the VLM, so expect a larger model set and a GPU. Prefetch the models before the first request:

```bash
mineru-kit models download --tier basic    # small bundle, about 0.9 GB
```

Set `MINERU_MODEL_SOURCE=modelscope` on the server to download through the ModelScope mirror when Hugging Face is unreachable, and `HF_HUB_DISABLE_XET=1` if the Hugging Face Xet transfer stalls.

```bash
MINERU_API_MODE=local_tasks
MINERU_LOCAL_ENDPOINT=http://<your_mineru_local_server_ip>:8000
# MINERU_V1_TIER=flash              # empty = server default; flash/basic/standard/advanced
MINERU_V1_OCR_MODE=auto            # auto/txt/ocr
# MINERU_API_TOKEN=<key>           # only when the server was started with --api-key
```

Version scope:

| `MINERU_API_MODE` | Server | Scope |
| --- | --- | --- |
| `local` | legacy `mineru-api` | mineru-api 2.x / 3.x, legacy `/tasks` protocol |
| `local_v1` | `mineru-kit api-server` | 4.0.0 through 4.0.12, V1 upload / parse-job / file flow |
| `local_tasks` | `mineru-kit api-server` | 4.1 through 4.4.6, `/v1/tasks` JSON manifest |

MinerU 4.1 removed `/v1/uploads` and `/v1/parse/jobs` (a 4.1+ server answers 404 to that flow), and 4.0.x has no `/v1/tasks` JSON manifest. The mode is explicit: LightRAG does not probe the server version to pick one. The tasks protocol's operational limits: the per-file upload link is valid for 3600 seconds and polling does not renew it (`410 upload_expired` after a stalled upload), task records live in server memory (a restart answers `404` for an in-flight task), and the Bearer key is sent only to server-built API calls and same-origin upload / result URLs. A 302 redirect on the result URL is not followed. The upload-window and in-memory-record failures heal through the normal document retry, which re-runs the flow from the beginning. The LightRAG-side variables are described in [FileProcessingPipeline.md §3.4](./FileProcessingPipeline.md#34-using-the-mineru-file-parsing-engine).

Running a 4.0.x and a 4.1+ server side by side requires a separate `--upload-dir` for each (the second refuses to start with `Upload directory is already owned by another API service` on a shared default), while the model directory can be shared.

**Advanced configuration: enabling vLLM preload and title-level correction (optional)**

On top of the basic deployment, it is recommended to additionally enable two MinerU **server-side** features for your local MinerU. Both modify MinerU container-side configuration (the in-container `mineru.json` and the official `compose.yaml`), and do not involve any LightRAG env variable; title-level correction additionally requires an available LLM API.

- **vLLM startup preload**: loads the VLM model into GPU memory at container startup, avoiding the model-loading latency on the first parse request.
- **Title-level correction (`title_aided`)**: MinerU uses an external LLM to correct the title hierarchy of the parsed output, improving the quality of the structured artifacts. This is especially helpful for the [P (paragraph semantic) chunking strategy](./FileProcessingPipeline.md#21-file-processing-options), which depends on the title structure; the `P` chunking strategy splits by titles first, so the more accurate the title hierarchy, the better the chunking semantics.

**Step 1: Export and modify `mineru-lightrag.json`**

Copy `/root/mineru.json` from the official image to `mineru-lightrag.json` in the host's current directory (using the fixed container name `temp_mineru`, without running the container):

```bash
docker create --name temp_mineru mineru:latest
docker cp temp_mineru:/root/mineru.json ./mineru-lightrag.json
docker rm temp_mineru
```

Then modify `llm-aided-config.title_aided` in `mineru-lightrag.json`: fill in `api_key` and change `enable` to `true`:

```json
"llm-aided-config": {
    "title_aided": {
        "api_key": "your_api_key",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen3.5-plus",
        "enable_thinking": false,
        "enable": true
    }
}
```

> `api_key` / `base_url` / `model` should be replaced with an LLM service available to you (the example uses Alibaba Cloud DashScope's OpenAI-compatible endpoint).

**Step 2: Modify the `api` profile service (`mineru-api`) in the official `compose.yaml`**

Make three changes to the `mineru-api` service: add `MINERU_TOOLS_CONFIG_JSON` to `environment` (so MinerU reads the modified config instead of the image's built-in `mineru.json`), mount the host's `mineru-lightrag.json` into the container via `volumes`, and append `--enable-vlm-preload true` to `command` to enable vLLM preload. The complete `mineru-api` profile after modification is as follows (the three increments are marked with `# <-- added`):

```yaml
  mineru-api:
    image: mineru:latest
    container_name: mineru-api
    restart: always
    profiles: ["api"]
    ports:
      - 8000:8000
    environment:
      MINERU_MODEL_SOURCE: local
      MINERU_TOOLS_CONFIG_JSON: /root/mineru-lightrag.json   # <-- added
    volumes:
      - ./mineru-lightrag.json:/root/mineru-lightrag.json    # <-- added
    entrypoint: mineru-api
    command:
      --host 0.0.0.0
      --port 8000
      --allow-public-http-client
      --gpu-memory-utilization 0.45         #
      --enable-vlm-preload true             # <-- added
    ulimits:
      memlock: -1
      stack: 67108864
    ipc: host
    healthcheck:
      test: ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["0"]  # For multiple GPUs: ["0", "1"]
              capabilities: [gpu]
```

> In the example, adjust `gpu-memory-utilization` according to your actual GPU setup. The three items `environment` / `volumes` / `command` are the additions for this change; keep everything else as in the official file.

**Step 3: Restart to take effect**

After making the changes, restart the API service for them to take effect:

```bash
docker compose -f compose.yaml --profile api up -d
```

## 2. Local Deployment of docling-serve (LaTeX equation recognition)


The following uses a Docker-based docling-serve deployment as an example, giving the complete steps from image download to model mounting. After deployment completes, write `DOCLING_DO_FORMULA_ENRICHMENT=true` into LightRAG's `.env` to enable LaTeX equation recognition.

> **Important**: the steps below are based on an environment where the GPU supports CUDA 13. If your GPU is older and does not support CUDA 13, replace the image name `docling-serve-cu130:main` in the command and compose file with the tag corresponding to your CUDA version. For the list of available images, see [docling-serve Packages](https://github.com/orgs/docling-project/packages?repo_name=docling-serve).

**1. Pull the image**

```bash
docker pull ghcr.io/docling-project/docling-serve-cu130:main
```

**2. Download models**

```bash
# Create the docling working directory
mkdir docling
cd docling

# Create the model mount directory
mkdir models

# Copy the existing models inside the container into the models directory
docker run --rm -it \
  -v "$(pwd)/models:/opt/app-root/src/models" \
  ghcr.io/docling-project/docling-serve-cu130:main \
  cp -r /opt/app-root/src/.cache/docling/models /opt/app-root/src/

# Download the equation recognition model
docker run --rm \
  -v "$(pwd)/models:/opt/app-root/src/models" \
  -e DOCLING_SERVE_ARTIFACTS_PATH="/opt/app-root/src/models" \
  ghcr.io/docling-project/docling-serve-cu130:main \
  docling-tools models download-hf-repo docling-project/CodeFormulaV2 -o models
```

**3. Create `docker-compose.yaml`**

Create `docker-compose.yaml` in the `docling` directory from the previous step, with the following contents:

```yaml
services:
  docling-serve:
    image: ghcr.io/docling-project/docling-serve-cu130:main
    container_name: docling-serve
    ports:
      - "5001:5001"
    environment:
      DOCLING_SERVE_ENABLE_UI: "true"
      NVIDIA_VISIBLE_DEVICES: "all"
      DOCLING_SERVE_ARTIFACTS_PATH: "/opt/app-root/src/models"
    # deploy:  # This section is for compatibility with Swarm
    #   resources:
    #     reservations:
    #       devices:
    #         - driver: nvidia
    #           count: all
    #           capabilities: [gpu]
    runtime: nvidia
    restart: always
    volumes:
      - ./models:/opt/app-root/src/models
```

Then execute `docker compose up -d` in that directory to start the service. After the container is ready, set the following in LightRAG's `.env`:

```bash
DOCLING_ENDPOINT=http://localhost:5001
DOCLING_DO_FORMULA_ENRICHMENT=true
```

This enables LightRAG to recognize equations in documents via the local docling-serve and output them in LaTeX form.

## Using the VLM pipeline (for example MiniCPM-OCR)

Docling Serve can also read pages with a vision-language model instead of an
OCR engine. LightRAG exposes that pipeline with two settings:

```bash
DOCLING_ENDPOINT=http://localhost:5001
DOCLING_PIPELINE=vlm
DOCLING_VLM_PRESET=minicpm_ocr
```

`DOCLING_VLM_PRESET` names a preset registered in the docling version running
inside docling-serve. `minicpm_ocr` (MiniCPM-OCR 1.0) is available from
docling 2.149, but the docling-serve lockfile still pins an older
`docling-slim`; upgrade that package before syncing and serving:

```bash
git clone https://github.com/docling-project/docling-serve
cd docling-serve
# pyproject allows docling-slim>=2.140,<3; the lockfile is what needs the bump
uv lock --upgrade-package docling-slim
uv sync --frozen
uv run docling-serve run --host 0.0.0.0 --port 5001
```

`uv sync --frozen` alone installs the locked (pre-2.149) docling, so the
preset would be missing. Confirm the preset is registered with
`curl http://localhost:5001/v1/capabilities` (or the equivalent endpoint for
your serve version) before pointing LightRAG at it.

With the VLM pipeline, the `DOCLING_DO_OCR*` / `DOCLING_OCR_*` settings are
ignored and left out of the request; LightRAG logs a warning only when one of
them is set to a non-default value. The document still comes back as a
DoclingDocument, so the sidecar/IR path is unchanged, but the structure is
shallower: there is no layout-model reading order or layout-model table
structure. Markdown tables emitted by the model are still re-imported as table
items.

Which engine runs the preset (local transformers, vLLM, Ollama, ...) is a
deployment concern on the docling-serve side; see its `vlm_pipeline_*` options
and preset settings.

> **Note:** docling-serve accepts the preset at upload and resolves it in the
> worker, so an unknown or disallowed preset fails the conversion task rather
> than the HTTP upload. LightRAG names that requirement in the task-failure
> message, including `DOCLING_SERVE_ALLOWED_VLM_PRESETS` when the serve host
> restricts presets.
