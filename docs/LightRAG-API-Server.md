# LightRAG Server and WebUI

The LightRAG Server is designed to provide a Web UI and API support. The Web UI facilitates document indexing, knowledge graph exploration, and a simple RAG query interface. LightRAG Server also provides an Ollama-compatible interface, aiming to emulate LightRAG as an Ollama chat model. This allows AI chat bots, such as Open WebUI, to access LightRAG easily. For scripting, CI, and shell-capable agents, see the [LightRAG REST Client & CLI (`lightrag`)](ClientCLI.md).

![image-20250323122538997](./LightRAG-API-Server.assets/image-20250323122538997.png)

![image-20250323122754387](./LightRAG-API-Server.assets/image-20250323122754387.png)

![image-20250323123011220](./LightRAG-API-Server.assets/image-20250323123011220.png)

## Upgrading from v1.4.16 to v1.5.x

LightRAG v1.5.x adds the new file-processing pipeline, parser routing, multimodal analysis, role-specific LLM/VLM configuration, JSON entity extraction, and several provider/storage changes. Review the [v1.5.0rc2 release notes](https://github.com/HKUDS/LightRAG/releases/tag/v1.5.0rc2) before upgrading a production instance.

- To keep the old file-processing behavior while upgrading the server, set:

```bash
LIGHTRAG_PARSER=*:legacy-F
```

- `ENTITY_TYPES` is no longer supported. Use `ENTITY_TYPE_PROMPT_FILE` instead, with a YAML profile stored under `PROMPT_DIR/entity_type` (`PROMPT_DIR` defaults to `./prompts`). A sample template is available at `prompts/samples/entity_type_prompt.sample.yml`.
- If you use OpenSearch storage and the cluster is older than OpenSearch 3.3.0, upgrade OpenSearch before enabling the v1.5 storage path and validate existing indices. For new deployments, use OpenSearch 3.3.0 or later.
- Changing the embedding model, embedding dimension, asymmetric embedding behavior, or query/document prefixes changes vector semantics. Stop the server and run `lightrag-rebuild-vdb` with the new embedding configuration to rebuild the vectors from the knowledge graph and text chunks; see [Switching embedding models](ProgramingWithCore.md#switching-embedding-models). Do not clear the workspace or the data directory: that destroys the graph and chunks the rebuild reads from.
- Changing parser routing (`LIGHTRAG_PARSER`) or filename hints affects newly uploaded files. To switch an existing document to another parser engine, delete that document and upload it again.
- Changing chunker settings (`CHUNK_*`) affects documents enqueued after the server restarts. Reprocess older documents if you want their stored `chunk_options` snapshot to match the new settings.
- Enabling multimodal options (`i/t/e`) requires parsed sidecars; `VLM_PROCESS_ENABLE=true` gates image analysis only, while tables and equations use the `EXTRACT` role. Existing documents can be reprocessed to analyze available sidecars; switching extraction engines still requires delete + re-upload.

## Upgrading to bounded request sizes

The release that layers `MAX_REQUEST_BODY_BYTES` turns it **on by default** at 1 MiB, where it used to be off and to cover three ingestion routes only. Two things change for clients:

- **A request body over 1 MiB is refused with 413 on the ordinary routes** — `/query*`, `/api/chat`, `/api/generate` and everything else that is neither an upload nor a text insert. `/documents/text` and `/documents/texts` keep a 50 MiB ceiling, and `/documents/upload` derives its own from `MAX_UPLOAD_SIZE`, so bulk ingestion is unaffected. Set `MAX_REQUEST_BODY_BYTES` to any positive value to govern every non-upload route with it, or `0` to turn every ceiling off.
- **The model-facing fields now have fixed ceilings**: 64 KiB per query or prompt, 32 KiB per message, 128 KiB of model-facing text per request, 128 messages, `top_k` / `chunk_top_k` at most 1000, and the `max_*_tokens` budgets at most 1,000,000. Clients that relied on unbounded `top_k` or on multi-megabyte queries need adjusting. These are not configurable by design.

Neither change affects a deployment that was already sizing its requests sensibly; both bound how much work one unauthenticated request can ask the server to do.

## Upgrading to bounded pipeline scheduling

The release that introduces `PIPELINE_SCHEDULING_PAGE_SIZE`, `MAX_PENDING_DOCUMENTS` and `MAX_UNACKED_MANUAL_RETRIES` (see `env.example`) also changes the **concurrency protocol** writers use to coordinate through shared state. It is a one-time, in-place upgrade that writes no marker and no protocol version, so the storage cannot detect a stale writer for you. The requirement is therefore operational:

> **Stop every old writer before starting a new one against the same storage and workspace.** A rolling restart that leaves one old worker — or one old instance sharing the same Redis/PostgreSQL workspace — running is the failure case, not a slower upgrade.

Three things an old writer cannot honour:

- **The manual retry freeze.** `/documents/reprocess_failed` no longer resets `FAILED` rows inline. It publishes an intent, freezes ingestion, waits for the pipeline to go idle, and only then rewrites `FAILED`→`PENDING` page by page with no worker running. An old writer does not read the freeze flag, so it keeps enqueueing into a window the reset assumes is exclusive.
- **The scheduling sort key.** `created_at` is now the immutable `(created_at, id)` keyset cursor, written as a UTC ISO-8601 timestamp. Rows an old writer stamps in another format sort inconsistently against it, and a keyset page can then skip or repeat documents.
- **Derived indexes.** On Redis the status set and the source multimap are maintained in the same transaction as the document row. An old writer updates the row only, leaving the index stale — after which strict paging and the strict active count silently omit that document.

Recommended sequence:

1. Stop accepting new documents and let the pipeline finish. On the authenticated `/health`, `scheduling.drain_waiting_on_workers` is `false` and `scheduling.drain_pending_enqueues` is `0` when nothing is in flight.
2. Stop **all** workers and instances that share the storage and workspace.
3. Start the new version.

No data migration is required. The first sweep after startup is a strict full sweep, so a document an old writer left mid-flight — a row stuck in `PARSING`/`ANALYZING`/`PROCESSING` with no worker behind it — is picked up and reprocessed on its own. If a run genuinely cannot be drained, stopping mid-run is still safe for the same reason; what is not safe is starting the old version again afterwards.

**After starting, check the log for a strict-capability warning.** All five built-in `doc_status` backends (JSON, Redis, PostgreSQL, MongoDB, OpenSearch) have every capability. A third-party backend may not, and each gap fails closed rather than degrading quietly: admission answers 503, the source-conflict endpoints answer 501, and a scan keeps re-examining a stale `FAILED` stub. Startup names each missing capability and what it costs, and the authenticated `/health` reports the same under `capabilities`. Set `PIPELINE_REQUIRE_STRICT_STORAGE_READS=true` to turn those gaps into a startup failure instead. There is no equivalent knob for bounded paging: the paging and typed source-resolution methods are abstract, so a backend without them cannot be constructed at all.

## Getting Started

### Installation

* Install from PyPI

```bash
### Install LightRAG Server as tool using uv (recommended)
uv tool install "lightrag-hku[api]"

### Or using pip
# python -m venv .venv
# source .venv/bin/activate  # Windows: .venv\Scripts\activate
# pip install "lightrag-hku[api]"
```

* Installation from Source

```bash
# Clone the repository
git clone https://github.com/HKUDS/lightrag.git

# Change to the repository directory
cd lightrag

# Bootstrap the development environment (recommended)
make dev
source .venv/bin/activate  # Activate the virtual environment (Linux/macOS)
# Or on Windows: .venv\Scripts\activate

# make dev installs the test toolchain plus the full offline stack
# (API, storage backends, and provider integrations), then builds the frontend.
# Run make env-base or copy env.example to .env before starting the server.

# Equivalent manual steps with uv
# Note: uv sync automatically creates a virtual environment in .venv/
uv sync --extra test --extra offline
source .venv/bin/activate  # Activate the virtual environment (Linux/macOS)
# Or on Windows: .venv\Scripts\activate

# Or using pip with virtual environment
# python -m venv .venv
# source .venv/bin/activate  # Windows: .venv\Scripts\activate
# pip install -e ./lightrag-cli -e ".[test,offline]"

# Build front-end artifacts
cd lightrag_webui
bun install --frozen-lockfile
bun run build
cd ..
```

### Before Starting LightRAG Server

LightRAG necessitates the integration of both an LLM (Large Language Model) and an Embedding Model to effectively execute document indexing and querying operations. Prior to the initial deployment of the LightRAG server, it is essential to configure the settings for both the LLM and the Embedding Model.

LightRAG supports these LLM backends:

* ollama
* lollms
* openai or openai compatible
* openai_responses (`/v1/responses`; opt-in sibling of `openai`)
* azure_openai
* bedrock
* gemini

LightRAG supports these embedding backends:

* lollms
* ollama
* openai or openai compatible
* azure_openai
* bedrock
* jina
* gemini
* voyageai

It is recommended to use environment variables to configure the LightRAG Server. There is an example environment variable file named `env.example` in the root directory of the project. Please copy this file to the startup directory and rename it to `.env`. After that, you can modify the parameters related to the LLM and Embedding models in the `.env` file. It is important to note that the LightRAG Server will load the environment variables from `.env` into the system environment variables each time it starts. **LightRAG Server will prioritize the settings in the system environment variables to .env file**.

> Since VS Code with the Python extension may automatically load the .env file in the integrated terminal, please open a new terminal session after each modification to the .env file.

If you need to configure different LLMs/VLMs for entity extraction, keyword extraction, final answers, or multimodal analysis, see the [Role-Specific LLM/VLM Configuration Guide](./RoleSpecificLLMConfiguration.md).

Here are some examples of common settings for LLM and Embedding models:

* OpenAI LLM + Ollama Embedding:

```
LLM_BINDING=openai
LLM_MODEL=gpt-6-luna
LLM_BINDING_HOST=https://api.openai.com/v1
LLM_BINDING_API_KEY=your_api_key

EMBEDDING_BINDING=ollama
EMBEDDING_BINDING_HOST=http://localhost:11434
EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_DIM=1024
# EMBEDDING_BINDING_API_KEY=your_api_key
```

> When targeting Google Gemini, set `LLM_BINDING=gemini`, choose a model such as `LLM_MODEL=gemini-flash-latest`, and provide your Gemini key via `LLM_BINDING_API_KEY` (or `GEMINI_API_KEY`).

* Ollama LLM + Ollama Embedding:

```
LLM_BINDING=ollama
LLM_MODEL=mistral-nemo:latest
LLM_BINDING_HOST=http://localhost:11434
# LLM_BINDING_API_KEY=your_api_key
###  Ollama Server context length (Must be larger than MAX_TOTAL_TOKENS+2000)
OLLAMA_LLM_NUM_CTX=16384

EMBEDDING_BINDING=ollama
EMBEDDING_BINDING_HOST=http://localhost:11434
EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_DIM=1024
# EMBEDDING_BINDING_API_KEY=your_api_key
```

* OpenAI LLM + VoyageAI Embedding:

```
LLM_BINDING=openai
LLM_MODEL=gpt-6-luna
LLM_BINDING_HOST=https://api.openai.com/v1
LLM_BINDING_API_KEY=your_api_key

EMBEDDING_BINDING=voyageai
EMBEDDING_BINDING_HOST=DEFAULT_VOYAGEAI_ENDPOINT
EMBEDDING_MODEL=voyage-3
EMBEDDING_DIM=1024
EMBEDDING_BINDING_API_KEY=your_voyage_api_key
```

> `DEFAULT_VOYAGEAI_ENDPOINT` (or leaving `EMBEDDING_BINDING_HOST` unset or empty) lets the VoyageAI SDK pick the endpoint from the key type: MongoDB Atlas keys (`al-...`) go to `https://ai.mongodb.com/v1`, other keys to `https://api.voyageai.com/v1`. `LLM_BINDING_HOST` is never used for VoyageAI. Set a URL only to route requests through a gateway or proxy, and do not leave another provider's URL here: requests would be sent to it.

> **Important Note**: The embedding model and asymmetric embedding configuration must be determined before document indexing, and the same settings must be used during the query phase. For certain storage solutions (e.g., PostgreSQL), the vector dimension must be defined upon initial table creation. When changing the embedding model, embedding dimension, `EMBEDDING_ASYMMETRIC`, query/document prefixes, or provider task behavior, clear the existing LightRAG workspace/vector data and re-index the source files.

#### Asymmetric Embedding Configuration

LightRAG uses symmetric embeddings by default. Query/document asymmetric embeddings are enabled only when `EMBEDDING_ASYMMETRIC=true` is explicitly set.

- Provider task bindings such as `jina`, `gemini`, `voyageai`, and `bedrock` (Cohere Embed models only) use provider parameters (`task` / `task_type` / `input_type`) and should not use query/document prefixes.
- Prefix-based bindings such as `openai`, `azure_openai`, and `ollama` require both `EMBEDDING_QUERY_PREFIX` and `EMBEDDING_DOCUMENT_PREFIX`. Use `NO_PREFIX` for a side that should intentionally have no prefix.
- Any valid change to asymmetric embedding settings requires clearing existing data and re-indexing files.

For the full validation rules and examples, see [Asymmetric Embedding Configuration](./AsymmetricEmbedding.md).

#### Embedding Tokenizer

`EMBEDDING_TOKEN_LIMIT` is enforced locally: LightRAG counts each text before sending it and splits a text that is over the limit. Unless configured, the counter is the tiktoken encoding of an OpenAI `EMBEDDING_MODEL`, and `cl100k_base` for every other model. For many non-OpenAI models that undercounts. On Latin text, the tokenizer of `BAAI/bge-m3`, `multilingual-e5` or `jina-embeddings-v3` produces about 1.3 times as many tokens as `cl100k_base` (up to 1.5 times), so a text that LightRAG considers within the limit can still be truncated or rejected by the provider.

Set `EMBEDDING_TOKENIZER` when the embedding model is not an OpenAI model and texts come close to the limit, or when the server log reports a provider/local token ratio above 1 or warns that texts are at risk (see the usage check in [Custom Embedding Functions](./ProgramingWithCore.md#custom-embedding-functions)). The `--embedding-tokenizer` flag overrides it.

| Value | Counter |
| --- | --- |
| `hf:<name>`, e.g. `hf:BAAI/bge-m3` | The model's `tokenizer.json` at `$TOKENIZER_DIR/hf/<name>/tokenizer.json`. `<name>` may also name the file itself. |
| `hf:/absolute/path` | A `tokenizer.json`, or a directory holding one, used as is. |
| `tiktoken:<encoding>` | A tiktoken encoding, e.g. `tiktoken:cl100k_base`. |
| `tiktoken-model:<model>` | The encoding tiktoken assigns to an OpenAI model name, e.g. for an Azure deployment or a proxy alias whose name tiktoken does not recognize. |

`hf:` needs the `hf-tokenizer` extra (`pip install "lightrag-hku[hf-tokenizer]"`), which the `offline` extra, `make dev` and both Docker images include. Only `tokenizer.json` is needed: no model weights, `transformers` or `torch`. The server never downloads a tokenizer at runtime.

**`BAAI/bge-m3` is bundled.** Both Docker images ship its `tokenizer.json` (pinned revision, SHA-256 verified at build time), so `EMBEDDING_TOKENIZER=hf:BAAI/bge-m3` works in a container with no further setup. The XLM-R family (`multilingual-e5`, `jina-embeddings-v3`, `snowflake-arctic-embed-l-v2.0`, ...) counts within one token of it. For a source run, fetch the pinned file into `TOKENIZER_DIR` once:

```bash
lightrag-download-cache --hf-tokenizers      # -> ./tokenizers/hf/BAAI/bge-m3/tokenizer.json
```

Run it from the server's directory: it reads `TOKENIZER_DIR` from the environment or `.env` like the server (`--tokenizer-dir` overrides), and `HF_ENDPOINT` selects a mirror. **Any other model:** download its `tokenizer.json` yourself, from the revision your endpoint serves:

```bash
mkdir -p tokenizers/hf/mixedbread-ai/mxbai-embed-large-v1
hf download mixedbread-ai/mxbai-embed-large-v1 tokenizer.json \
  --local-dir tokenizers/hf/mixedbread-ai/mxbai-embed-large-v1
# or, without huggingface_hub:
curl -L -o tokenizers/hf/mixedbread-ai/mxbai-embed-large-v1/tokenizer.json \
  https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1/resolve/main/tokenizer.json
```

Then set `EMBEDDING_TOKENIZER=hf:mixedbread-ai/mxbai-embed-large-v1`.

- A relative name is resolved under `TOKENIZER_DIR` (default `./tokenizers`), never under the working directory. Each tokenizer kind has its own subdirectory (`hf/` today).
- The file is loaded once at startup. A missing or unreadable file stops the server, and the error names the spec and the path it tried. The startup log names the counter in use: `Tokenizers: content=...; embedding limit counter=... (selected by: ...)`.
- Unlike the embedding model, the tokenizer can be set, changed or removed at any time. It only decides how texts are measured and split against the limit, so stored vectors stay valid and nothing needs rebuilding. Chunk sizes, the stored chunk `tokens` and LLM context budgets keep using the content tokenizer.
- Docker, including mounting a tokenizer the images do not ship: see [Embedding tokenizer files](./DockerDeployment.md#embedding-tokenizer-files).

#### Embedding Rate Limits

Vectors are embedded when a document is committed, not while it is extracted: one commit embeds the document's chunks, entities and relations together, plus whatever other in-flight documents (`MAX_PARALLEL_INSERT`) have merged by then. If that commit hits the provider's rate limit, LightRAG keeps the batches that succeeded and waits:

- the `openai`, `azure_openai`, `jina`, `zhipu`, `gemini`, `voyageai`, `bedrock` and `ollama` bindings wait out each throttled (429) request for up to `EMBEDDING_TIMEOUT` seconds, honoring `Retry-After` where the provider sends one (on `gemini`, the `RetryInfo` delay; `bedrock` and `ollama` send none and back off 4, 8, 16, 32, then 60 s). A request whose `Retry-After` asks for more than the time it has left fails at once instead;
- the pipeline then re-runs a commit that is still throttled after 15 s, 30 s and 60 s, embedding only what is missing.

So one commit has a window **W** to get its embeddings through:

- **W ≈ 4 × `EMBEDDING_TIMEOUT` + 105 seconds** on those bindings, provided `EMBEDDING_TIMEOUT` is at least the longest `Retry-After` the provider sends. A per-minute quota can ask for up to 60 s, so set `EMBEDDING_TIMEOUT` to 60 or more there.
- **W ≈ 2 minutes** otherwise: on other bindings, which retry a 429 only briefly, and on those bindings when `Retry-After` exceeds `EMBEDDING_TIMEOUT` (the default of 30 included). Only the pipeline's re-runs are left.

A commit that needs more quota than the provider grants in W fails every document in the batch, and retrying the documents starts that commit over. Size the quota for your **largest document**:

```
vectors ≈ 44 × chunks of the largest document
minimum inputs per minute ≈ vectors / (W / 60)
minimum tokens per minute ≈ 3,000 × chunks / (W / 60)
```

The two ratios were measured on a mixed English/Chinese corpus with the default `CHUNK_SIZE` (1200): about 17 entities and 26 relations per chunk, and about 2,600 tokens per chunk (`cl100k_base`) including the entity and relation texts, rounded up to 3,000 above. They depend on the content and the extraction LLM, so check them against your own data (the document list shows each document's chunk count). Multiply by `MAX_PARALLEL_INSERT` when several large documents may finish together.

Minimum inputs per minute for one document:

| Largest document | W ≈ 2 min | `EMBEDDING_TIMEOUT=60` | `EMBEDDING_TIMEOUT=300` | `EMBEDDING_TIMEOUT=600` |
|---|---|---|---|---|
| 10 chunks (~440 vectors) | 220 | 77 | 21 | 11 |
| 30 chunks (~1,300 vectors) | 660 | 230 | 61 | 32 |
| 100 chunks (~4,400 vectors) | 2,200 | 766 | 203 | 106 |

- **Every single request must also fit the quota**, whatever the window: `EMBEDDING_BATCH_NUM` must not exceed the inputs-per-minute quota, and `EMBEDDING_BATCH_NUM` times the largest input must not exceed the tokens-per-minute quota. A chunk is about `CHUNK_SIZE` tokens, but a merged entity or relation description can grow longer, up to `EMBEDDING_TOKEN_LIMIT`, so `EMBEDDING_BATCH_NUM × EMBEDDING_TOKEN_LIMIT` is the bound that always holds. Otherwise lower `EMBEDDING_BATCH_NUM`, or the request is throttled on every attempt.
- If the quota is below the table, **raise `EMBEDDING_TIMEOUT`** until `4 × EMBEDDING_TIMEOUT + 105` covers `60 × vectors / quota` seconds. It also lets a throttled query embedding wait that long before failing.
- Apart from that per-request bound, lowering `EMBEDDING_FUNC_MAX_ASYNC` or `EMBEDDING_BATCH_NUM` does **not** add capacity: it only spreads the same requests out, so fewer of them are throttled at once.
- A provider that limits requests rather than inputs needs `vectors / EMBEDDING_BATCH_NUM` requests per commit instead, on bindings that send a batch in one request. Bedrock Titan models take one text per request, so they need `vectors` requests per commit.

### Create .env File With Setup Tool

Instead of editing `env.example` by hand, you can use the interactive setup wizard to generate a configured `.env` and, when needed, `docker-compose.final.yml`:

```bash
make env-base           # Required first step: LLM, embedding, reranker
make env-storage        # Optional: storage backends and database services
make env-server         # Optional: server port, auth, and SSL
make env-security-check # Optional: audit the current .env for security risks
```

For a full description of every target and what each flow does, see [docs/InteractiveSetup.md](./InteractiveSetup.md).
The setup wizards update configuration only; run `make env-security-check` separately to audit the
current `.env` for security risks before deployment.

### Starting LightRAG Server

The LightRAG Server supports two operational modes:
* The simple and efficient Uvicorn mode:

```
lightrag-server
```
* The multiprocess Gunicorn + Uvicorn mode (production mode, not supported on Windows environments):

```
lightrag-gunicorn --workers 4
```

When starting LightRAG, the current working directory must contain the `.env` configuration file. **It is intentionally designed that the `.env` file must be placed in the startup directory**. The purpose of this is to allow users to launch multiple LightRAG instances simultaneously and configure different `.env` files for different instances. **After modifying the `.env` file, you need to reopen the terminal for the new settings to take effect.** This is because each time LightRAG Server starts, it loads the environment variables from the `.env` file into the system environment variables, and system environment variables have higher precedence.

During startup, configurations in the `.env` file can be overridden by command-line parameters. Common command-line parameters include:

- `--host`: Server listening address (default: 0.0.0.0)
- `--port`: Server listening port (default: 9621)
- `--timeout`: Base of the Gunicorn worker timeout, in seconds; the worker timeout is this value + 30 (default: 150). Ignored by `lightrag-server`; LLM requests use `LLM_TIMEOUT`
- `--log-level`: Log level (default: INFO)
- `--working-dir`: Database persistence directory (default: ./rag_storage)
- `--input-dir`: Directory for uploaded files (default: ./inputs)
- `--workspace`: Workspace name, used to logically isolate data between multiple LightRAG instances (default: empty)
- `--api-prefix`: Reverse-proxy path prefix exposed to browsers, also configurable with `LIGHTRAG_API_PREFIX`
- `--rerank-binding`: Rerank provider (`null`, `cohere`, `jina`, or `aliyun`)

### Path Prefix and Multi-Site WebUI

Set `LIGHTRAG_API_PREFIX` or `--api-prefix` when one host serves multiple LightRAG instances behind a reverse proxy. Either forwarding style works: the proxy may strip the site prefix before forwarding to the backend, or forward the request unchanged.

```bash
LIGHTRAG_API_PREFIX=/site01
lightrag-server --port 9621
```

The backend passes this value to FastAPI as `root_path` and injects the same runtime prefix into the WebUI. The WebUI is always mounted at `/webui` inside the server, so one frontend build can serve any prefix. See [Single-Server Multi-Site Deployment](./MultiSiteDeployment.md) for full Nginx, Docker, and Kubernetes examples.

### The `/workspace` Query Entry

Besides the admin WebUI at `/webui`, the server mounts a second entry at `/workspace`: a query-only UI for everyday knowledge-base users. It shows nothing but the chat surface (no document management, no knowledge graph, no query-parameter sidebar, no API-docs links) and is built for mobile use. Unauthenticated visitors see a customizable welcome page first; `/webui` keeps showing its login page directly. Both entries come from the same frontend build (`index.html` + `workspace.html`) and both honor `LIGHTRAG_API_PREFIX`.

- `LIGHTRAG_DEFAULT_UI` / `--default-ui` (`webui` by default, or `workspace`) controls exactly one behavior: which entry the root path `/` redirects to. Both entries stay mounted regardless; an illegal value fails startup.
- Query parameters on `/workspace` are **inherited, not editable**: each query uses the `querySettings` saved by `/webui` in the same browser (frontend defaults when none were saved). **This is per-browser local state, not a server-wide policy** — the two entries share one browser's storage, so an end user opening `/workspace` on their own device gets the frontend defaults, not the parameters an admin saved elsewhere. The browser scopes that storage by ORIGIN and the keys are not namespaced by `LIGHTRAG_API_PREFIX`, so sites sharing one host share these parameters too — see [MultiSiteDeployment.md](./MultiSiteDeployment.md). **Within one browser, the admin's saved query `mode` therefore decides the query entry's behavior too** — including `bypass`, which skips retrieval and sends the last 3 conversation turns straight to the LLM. The two debug switches `only_need_context` / `only_need_prompt` are the exception: `/workspace` always sends them as `false`, so a debug switch left on in `/webui` can never turn end-user answers into raw context dumps.
- Query histories are separate per entry: admins' debugging conversations never appear in (or get sent as context from) the query entry, and vice versa.
- `UI_TEMPLATES_DIR` points at an optional read-only, multi-language UI bundle that replaces the welcome page text, the query empty-state text and the brand logo without rebuilding the frontend, and can add a login-page blurb, a consent gate and a copyright line — see [UserDefinedUI.md](./UserDefinedUI.md) for the complete guide and `docs/ui_templates_example/` for a copyable bundle. Unset means the frontend's built-in branding, and so does a directory that holds no `manifest.json` yet — the unpopulated-mount state the shipped compose files start in, logged as a warning naming the directory. Once a `manifest.json` is there, an invalid bundle fails startup. Content changes require a restart; text is served `no-store` and logos through content-hashed immutable URLs, so no manual cache purge is needed. A locale that declares BOTH `login` (a login-page blurb) and `agreements` (one document holding the privacy policy and the model service agreement) turns on the login consent gate: the login page then shows a checkbox — "I agree to the Privacy Policy and Model Service Agreement" — whose single link opens that document, and sign-in is refused until it is ticked. Declaring only one of the two leaves the gate off, and a declared-but-empty file fails startup. The gate covers credentialed sign-in only: a deployment with authentication disabled (`AUTH_ACCOUNTS` unset) admits visitors as guests without it, because there is no identified user to hold to an agreement — configure `AUTH_ACCOUNTS` if the agreement must be accepted. Bundle locales are independent of the WebUI's own interface languages (`en`, `zh`, `zh-TW`, `fr`, `ar`, `ru`, `ja`, `de`, `uk`, `ko`, `vi`): a bundle may declare any valid BCP 47 locale, but content in a locale outside that set renders beside controls that stay in the visitor's resolved UI language, and startup logs a warning naming those locales.
- `ENABLE_AI_CONTENT_NOTICE=true` labels every answer as AI-generated in BOTH query UIs (`/workspace` and the `/webui` retrieval panel): appended to the response-time line under each answer, worded in the interface language ("AI-generated content — please verify."). Off by default. The label is a UI element only — it is never appended to the `/query` response, to the copied message text, or to the stored chat history. The setting reaches the frontend on `/auth-status`, `/login` and `/health` as `ai_content_notice_enabled`, so both entries pick it up at boot. Only text an LLM actually wrote is labelled: `/query` and `/query/stream` report `llm_generated` per response, which is false for the canned no-context reply and for the `only_need_context` / `only_need_prompt` debug output.
- `/health` reports `webui_available` and `workspace_available` independently; an older prebuilt frontend without `workspace.html` keeps `/webui` fully functional while `/workspace` answers with a fixed JSON notice (never a redirect to the API docs).

Hiding the admin UI from query users is a UX split, **not** a security boundary: API authorization is still enforced server-side for every endpoint.

> **`WHITELIST_PATHS` is written without the prefix.** Its entries are internal route paths, exactly as the routes are declared. The mount prefix is removed before matching, in both forwarding styles, so with `LIGHTRAG_API_PREFIX=/site01` the shipped default `WHITELIST_PATHS=/health,/api/*` is already correct and exempts `/site01/health` as the browser sees it. Writing the browser-visible form (`WHITELIST_PATHS=/site01/health`) matches nothing and makes those paths require authentication.

### Launching LightRAG Server with Docker

Using Docker Compose is the most convenient way to deploy and run the LightRAG Server.

- Create a project directory.
- Copy the `docker-compose.yml` file from the LightRAG repository into your project directory.
- Prepare the `.env` file: Duplicate the sample file [`env.example`](../env.example) to create a customized `.env` file, and configure the LLM and embedding parameters according to your specific requirements.
- Start the LightRAG Server with the following command:

```shell
docker compose up
# If you want the program to run in the background after startup, add the -d parameter at the end of the command.
```

You can get the official docker compose file from here: [docker-compose.yml](https://raw.githubusercontent.com/HKUDS/LightRAG/refs/heads/main/docker-compose.yml). For historical versions of LightRAG docker images, visit this link: [LightRAG Docker Images](https://github.com/HKUDS/LightRAG/pkgs/container/lightrag). For more details about docker deployment, please refer to [DockerDeployment.md](./DockerDeployment.md).

### Progressive Setup Recipes

If you are new to LightRAG, start with the smallest working configuration and add capabilities only after the previous step is healthy:

1. Minimal Docker run with hosted LLM and embedding models
2. Add reranking to improve query quality
3. Add multimodal parsing with MinerU and a vision-capable model
4. Move to a GPU-backed, Docker-managed deployment with database storage

The full `env.example` file remains the complete configuration reference and is used by the `make env-*` setup wizard. The snippets below intentionally show only the values that matter for each step.

#### 1. Minimal Docker Run

Use this path when you want the WebUI and API running first, with no external database, parser service, or local model service. Create `.env` next to `docker-compose.yml` with a minimal OpenAI-compatible configuration:

```bash
###########################
### Server Configuration
###########################
PORT=9621
WEBUI_TITLE='My First LightRAG KB'
WEBUI_DESCRIPTION='Simple and Fast Graph Based RAG System'
OLLAMA_EMULATING_MODEL_TAG=latest

########################################
### Document processing configuration
########################################
SUMMARY_LANGUAGE=English
ENTITY_EXTRACTION_USE_JSON=true
LIGHTRAG_PARSER=*:native-teP,*:legacy-R
VLM_PROCESS_ENABLE=false

###########################################################################
### LLM Configuration
###########################################################################
LLM_BINDING=openai
LLM_BINDING_HOST=https://api.openai.com/v1
LLM_BINDING_API_KEY=your_api_key
LLM_MODEL=gpt-6.1-terra

KEYWORD_LLM_MODEL=gpt-6-luna
QUERY_LLM_MODEL=gpt-6.1-sol

#######################################################################################
### Embedding Configuration (do not change after the first file is processed)
#######################################################################################
EMBEDDING_BINDING=openai
EMBEDDING_BINDING_HOST=https://api.openai.com/v1
EMBEDDING_BINDING_API_KEY=your_api_key
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=3072
EMBEDDING_TOKEN_LIMIT=8192
EMBEDDING_SEND_DIM=false
EMBEDDING_USE_BASE64=true
# Overlap (in tokens) the embedding hard fallback borrows from the previous
# chunk's tail when a chunk still exceeds EMBEDDING_TOKEN_LIMIT after
# chunking. Independent of CHUNK_OVERLAP_SIZE. Default 100; 0 disables it.
# EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE=100

############################
### Data storage selection
############################
LIGHTRAG_KV_STORAGE=JsonKVStorage
LIGHTRAG_DOC_STATUS_STORAGE=JsonDocStatusStorage
LIGHTRAG_GRAPH_STORAGE=NetworkXStorage
LIGHTRAG_VECTOR_STORAGE=NanoVectorDBStorage
```

Replace the model IDs with models available in your provider account when needed. Start the service and verify it before uploading documents:

```bash
docker compose up -d
curl http://localhost:9621/health
```

Then open the WebUI at `http://localhost:9621/webui`, upload a small text or DOCX file, wait for indexing to finish, and run a `hybrid` or `mix` query.

#### 2. Add Reranking

Reranking is a query-time improvement. Enabling, disabling, or changing the reranker usually does not require re-indexing existing documents.

For Cohere's official hosted rerank service:

```bash
RERANK_BINDING=cohere
RERANK_MODEL=rerank-v3.5
RERANK_BINDING_HOST=https://api.cohere.com/v2/rerank
RERANK_BINDING_API_KEY=your_cohere_api_key
```

For a local vLLM reranker that exposes a Cohere-compatible API:

```bash
RERANK_BINDING=cohere
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_BINDING_HOST=http://localhost:8000/rerank
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

If LightRAG itself runs inside Docker and the reranker runs on the host, use a host-reachable address such as `host.docker.internal` instead of `localhost`. If the setup wizard creates the vLLM service, it injects the internal Compose service URL into `docker-compose.final.yml` for you.

#### 3. Add Multimodal Parsing With MinerU Official API

Use this after the basic document flow works. The MinerU official API avoids running a local parser service, but `MINERU_API_TOKEN` must be configured before the LightRAG server starts. The VLM role must use a provider/model that supports image input.

```bash
LIGHTRAG_PARSER=*:native-iteP,*:mineru-iteP,*:legacy-R

VLM_PROCESS_ENABLE=true
VLM_LLM_MODEL=gpt-6.1-terra

MINERU_API_MODE=official
MINERU_API_TOKEN=your_mineru_api_token
MINERU_OFFICIAL_ENDPOINT=https://mineru.net
MINERU_MODEL_VERSION=vlm
MINERU_IS_OCR=false
```

This routing uses the built-in `native` parser for supported DOCX, Markdown, and textpack files, MinerU for other MinerU-supported files such as PDFs and images, and `legacy` as the fallback. The `i`, `t`, and `e` options enable analysis for image, table, and equation sidecars when the parser produces them; image analysis uses VLM, while tables and equations use the `EXTRACT` role.

For official mode, Docker does not need a host-loopback MinerU endpoint. The container only needs outbound network access to `MINERU_OFFICIAL_ENDPOINT`.

#### 4. GPU All-In-One Style Deployment

For a local GPU-backed deployment, let the wizard generate `.env` and `docker-compose.final.yml` instead of hand-writing every service block:

```bash
make env-base
```

Recommended answers:

- Configure the main LLM as a hosted or OpenAI-compatible provider.
- Answer `yes` to `Run embedding model locally via Docker (vLLM)?`.
- Choose `cuda` for the embedding device.
- Enable reranking, answer `yes` to `Run rerank service locally via Docker?`, and choose `cuda` for the rerank device.

Then configure storage:

```bash
make env-storage
```

Recommended storage choices:

- `LIGHTRAG_KV_STORAGE=PGKVStorage`
- `LIGHTRAG_DOC_STATUS_STORAGE=PGDocStatusStorage`
- `LIGHTRAG_VECTOR_STORAGE=MilvusVectorDBStorage`
- `LIGHTRAG_GRAPH_STORAGE=MemgraphStorage`
- Answer `yes` to run PostgreSQL, Milvus, and Memgraph locally via Docker.
- Choose `cuda` for Milvus if your host has NVIDIA GPU support and the NVIDIA Container Toolkit is installed.

Finally configure server-facing settings and validate the result:

```bash
make env-server
make env-validate
make env-security-check
docker compose -f docker-compose.final.yml up -d
```

Before exposing this deployment, configure authentication, API keys, and SSL in `make env-server`. The generated `.env` stays host-usable; container-only service names and Docker-specific overrides are written into `docker-compose.final.yml`.

Important rules before processing production data:

- Choose the embedding model, embedding dimension, and asymmetric embedding settings before the first upload. Changing them later requires clearing the affected workspace/vector data and re-indexing documents.
- Choose storage backends before the first upload. Direct migration between storage implementations is not supported, with one exception: an already-extracted graph can be moved from `PGGraphStorage` to `PGTableGraphStorage`, or between `NetworkXStorage` and `Neo4JStorage`, without re-indexing — see *Graph Migration Between Graph Storage Backends* below.
- Changing `LIGHTRAG_PARSER` affects only newly uploaded files. Delete and upload an existing document again if you want it processed by a different parser route.

### Nginx Reverse Proxy Configuration

When using Nginx as a reverse proxy in front of LightRAG Server, you need to configure `client_max_body_size` for the `/documents/upload` endpoint to handle large file uploads. Without this configuration, Nginx will reject files larger than 1MB (the default limit) with a `413 Request Entity Too Large` error before the request reaches LightRAG.

**Recommended Configuration:**

```nginx
server {
    listen 80;
    server_name your-domain.com;

    # Global default: 8MB for LLM queries with long context
    client_max_body_size 8M;

    # Upload endpoint: 100MB for large file uploads
    location /documents/upload {
        client_max_body_size 100M;

        proxy_pass http://localhost:9621;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Increase timeouts for large file uploads
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }

    # Streaming endpoints: LLM response streaming
    location ~ ^/(query/stream|api/chat|api/generate) {
        gzip off;  # Disable compression for streaming responses

        proxy_pass http://localhost:9621;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Long timeout for LLM generation
        proxy_read_timeout 300s;
    }

    # Other endpoints
    location / {
        proxy_pass http://localhost:9621;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

**Key Points:**

1. **Global Limit (8MB)**: Sufficient for LLM queries with long conversation history and context (128K tokens ≈ 512KB + JSON overhead).
2. **Upload Endpoint (100MB)**: Must match or exceed `MAX_UPLOAD_SIZE` in your `.env` file. The default `MAX_UPLOAD_SIZE` is 100MB.
3. **Streaming Endpoints**: Disable gzip compression (`gzip off`) for streaming endpoints to ensure real-time response delivery. LightRAG automatically sets `X-Accel-Buffering: no` header to disable response buffering.
4. **Timeout Settings**: Large file uploads and LLM generation require longer timeouts; adjust `proxy_read_timeout` and `proxy_send_timeout` accordingly.
5. **Size Validation Layers**:
   - Nginx validates the `Content-Length` header first
   - LightRAG performs streaming validation during upload
   - Setting appropriate limits at both layers ensures better error messages and security
6. **Server-side request limits** (see `env.example`):
   - `MAX_REQUEST_BODY_BYTES` bounds the raw body of **every** route, counted as it streams through ASGI. Unlike `MAX_UPLOAD_SIZE` (which bounds one uploaded file after multipart parsing), it also stops a body that understates or omits its `Content-Length`, answering **413** before the whole body is read. It is layered, because routes differ by orders of magnitude in what they legitimately carry:

     | Route | Ceiling |
     |---|---|
     | ordinary routes (`/query`, `/api/chat`, ...) | `MAX_REQUEST_BODY_BYTES`, default **1 MiB** |
     | `/documents/text`, `/documents/texts` | **50 MiB**, built in, when `MAX_REQUEST_BODY_BYTES` is not set |
     | `/documents/upload` | `MAX_UPLOAD_SIZE` + 1 MiB of multipart overhead |

     Setting `MAX_REQUEST_BODY_BYTES` to any positive value makes it govern every non-upload route, ingestion included — including when that value happens to equal the 1 MiB default, which is the behaviour this knob had before the tiers existed. Setting it to `0` turns off every ceiling, including the derived upload one, and the server warns at startup.
   - **Input field ceilings** apply to the model-facing fields of `/query*`, `/api/chat` and `/api/generate`: 64 KiB per query or prompt, 32 KiB per message, 128 KiB of model-facing text per request, 128 messages, and upper bounds on `top_k` / `chunk_top_k` (1000) and the `max_*_tokens` budgets (1,000,000). These are fixed rather than configurable — a limit that keeps an unauthenticated caller from choosing how much CPU the server spends is worth nothing if it can be misconfigured away. `/query*` answers **422** for an over-limit field (FastAPI's own validation response); `/api/*` answers **413**.
   - **Non-empty query**: every path refuses a query that is empty or only whitespace after trimming — `bypass`, Open WebUI metadata tasks and `/api/generate` included. Exemption from the RAG minimum below is not exemption from having to carry a prompt.
   - **RAG query minimum**: retrieval modes require an English-equivalent query length of at least 3 after trimming outer whitespace. Each Chinese, Japanese or Korean character counts as 2 and every other Unicode character counts as 1. This applies to the core query APIs, `/query*`, and the RAG branches of `/api/chat`; `bypass`, Open WebUI metadata tasks forwarded directly to the LLM, and `/api/generate` are exempt from the minimum only. `/query` and `/query/stream` answer **422**, `/query/data` **400**, and `/api/*` **400**.
   - `MAX_TEXTS_PER_REQUEST` bounds how many texts one `/documents/texts` request may carry, answering **413** before any per-text storage lookup. It bounds the fan-out of a single request, so — unlike the capacity limit below — it is not a "retry later" condition: an oversized batch never fits and must be split.
   - `MAX_DOCUMENT_TEXT_BYTES` (default 5 MiB, `0` disables) bounds the parsed text of one document in UTF-8 bytes. A document is processed as one unit, so this bounds the memory one document can take. `/documents/text` and `/documents/texts` answer **413** for an over-limit text; on every other path (upload, scan, `ainsert`) the document is marked `FAILED` before chunking with the size in its error message. It counts text, not file size: a large PDF of images parses into little text.
   - `MAX_PENDING_DOCUMENTS` bounds how many documents may be active (`PENDING`/`PARSING`/`ANALYZING`/`PROCESSING`) or reserved by an in-flight request. Over capacity the server answers **429** with a `Retry-After` header and a detail naming the current count, the requested count and the capacity — refused *before* the body is transferred. `/documents/scan` and manual retries exceed the cap on purpose; the documents they create make ordinary uploads wait.

7. **Client IP behind a proxy**: uvicorn, also inside `lightrag-gunicorn` workers, takes the client IP from `X-Forwarded-For` only when the request comes from an address in `FORWARDED_ALLOW_IPS` (default `127.0.0.1,::1`), so the configuration above works as is when Nginx and LightRAG run directly on the same host. When the proxy runs on another host, or LightRAG runs in a container, set `FORWARDED_ALLOW_IPS` in `.env` to the proxy's address as LightRAG sees it. The value is a comma-separated list of addresses and CIDR ranges; it replaces the default, so keep `127.0.0.1,::1` in it if you still need them, and note that an entry that is not a valid address or range is ignored without an error. Otherwise every request appears to come from the proxy, and the `/login` limiter, which counts failed attempts per client IP and username, puts every client in one bucket per username.
   - Never set it to `*` while the port can be reached without the proxy: uvicorn then takes the leftmost `X-Forwarded-For` entry, which the client writes, so every client chooses its own IP.
   - `docker-compose.yml` publishes the port on `${HOST:-0.0.0.0}`. When a proxy on the same machine fronts the container, set `HOST=127.0.0.1` in `.env` so the port is reachable only through the proxy; the container itself keeps listening on `0.0.0.0`. The proxy's connections then reach the container from the gateway of the compose network, not from `127.0.0.1`, so also set `FORWARDED_ALLOW_IPS` to that network's subnet, which `docker network inspect <project>_default` shows.

### Offline Deployment

Official LightRAG Docker images are fully compatible with offline or air-gapped environments. If you want to build up your own offline environment, please refer to [Offline Deployment Guide](./OfflineDeployment.md).

### Starting Multiple LightRAG Instances

There are two ways to start multiple LightRAG instances. The first way is to configure a completely independent working environment for each instance. This requires creating a separate working directory for each instance and placing a dedicated `.env` configuration file in that directory. The server listening ports in the configuration files of different instances cannot be the same. Then, you can start the service by running `lightrag-server` in the working directory.

The second way is for all instances to share the same set of `.env` configuration files, and then use command-line arguments to specify different server listening ports and workspaces for each instance. You can start multiple LightRAG instances in the same working directory with different command-line arguments. For example:

```
# Start instance 1
lightrag-server --port 9621 --workspace space1

# Start instance 2
lightrag-server --port 9622 --workspace space2
```

The purpose of a workspace is to achieve data isolation between different instances. Therefore, the `workspace` parameter must be different for different instances; otherwise, it will lead to data confusion and corruption.

When launching multiple LightRAG instances via Docker Compose, simply specify unique `WORKSPACE` and `PORT` environment variables for each container within your `docker-compose.yml`. Even if all instances share a common `.env` file, the container-specific environment variables defined in Compose will take precedence, ensuring independent configurations for each instance.

### Data Isolation Between LightRAG Instances

Configuring an independent working directory and a dedicated `.env` configuration file for each instance can generally ensure that locally persisted files in the in-memory database are saved in their respective working directories, achieving data isolation. By default, LightRAG uses all in-memory databases, and this method of data isolation is sufficient. However, if you are using an external database, and different instances access the same database instance, you need to use workspaces to achieve data isolation; otherwise, the data of different instances will conflict and be destroyed.

The command-line `workspace` argument and the `WORKSPACE` environment variable in the `.env` file can both be used to specify the workspace name for the current instance, with the command-line argument having higher priority. Here is how workspaces are implemented for different types of storage:

- **For local file-based databases, data isolation is achieved through workspace subdirectories:** `JsonKVStorage`, `JsonDocStatusStorage`, `NetworkXStorage`, `NanoVectorDBStorage`, `FaissVectorDBStorage`.
- **For databases that store data in collections, it's done by adding a workspace prefix to the collection name:** `RedisKVStorage`, `RedisDocStatusStorage`, `MilvusVectorDBStorage`, `MongoKVStorage`, `MongoDocStatusStorage`, `MongoVectorDBStorage`, `MongoGraphStorage`, `PGGraphStorage`.
- **For Qdrant vector database, data isolation is achieved through payload-based partitioning (Qdrant's recommended multitenancy approach):** `QdrantVectorDBStorage` uses shared collections with payload filtering for unlimited workspace scalability.
- **For relational databases, data isolation is achieved by adding a `workspace` field to the tables for logical data separation:** `PGKVStorage`, `PGVectorStorage`, `PGDocStatusStorage`.
- **For graph databases, logical data isolation is achieved through labels:** `Neo4JStorage`, `MemgraphStorage`
- **For OpenSearch, data isolation is achieved through index name prefixes:** `OpenSearchKVStorage`, `OpenSearchDocStatusStorage`, `OpenSearchGraphStorage`, `OpenSearchVectorDBStorage`

To maintain compatibility with legacy data, the default workspace for PostgreSQL is `default` and for Neo4j is `base` when no workspace is configured. For all external storages, the system provides dedicated workspace environment variables to override the common `WORKSPACE` environment variable configuration. These storage-specific workspace environment variables are: `REDIS_WORKSPACE`, `MILVUS_WORKSPACE`, `QDRANT_WORKSPACE`, `MONGODB_WORKSPACE`, `POSTGRES_WORKSPACE`, `NEO4J_WORKSPACE`, `MEMGRAPH_WORKSPACE`, `OPENSEARCH_WORKSPACE`.

### Multiple workers for Gunicorn + Uvicorn

The LightRAG Server can operate in the `Gunicorn + Uvicorn` preload mode. Gunicorn's multiple worker (multiprocess) capability prevents document indexing tasks from blocking RAG queries. CPU-heavy document extraction tools should be deployed as external services so they do not block the API process.

Though LightRAG Server uses one worker to process the document indexing pipeline, with the async task support of Uvicorn, multiple files can be processed in parallel. The bottleneck of document indexing speed mainly lies with the LLM. If your LLM supports high concurrency, you can accelerate document indexing by increasing the concurrency level of the LLM. Below are several environment variables related to concurrent processing, along with their default values:

```
### Number of worker processes, not greater than (2 x number_of_cores) + 1
WORKERS=2
### Number of parallel files to process in one batch
MAX_PARALLEL_INSERT=3
### Base LLM concurrency and the per-document chunk-extraction task limit
### (MAX_ASYNC is still accepted as a deprecated alias)
MAX_ASYNC_LLM=4
```

On macOS, Gunicorn multi-worker mode also requires the Objective-C fork-safety override to be present before the Python process starts. Do not rely on `.env` for this variable; `.env` is loaded after Python startup and is too late for the Objective-C runtime:

```shell
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
lightrag-gunicorn --workers 2
```

### Install LightRAG as a Linux Service

Create your service file `lightrag.service` from the sample file: `lightrag.service.example`. Modify the start options the service file:

```text
# Set environment to your Python virtual environment
Environment="PATH=/home/netman/lightrag-xyj/venv/bin"
WorkingDirectory=/home/netman/lightrag-xyj
# ExecStart=/home/netman/lightrag-xyj/venv/bin/lightrag-server
ExecStart=/home/netman/lightrag-xyj/venv/bin/lightrag-gunicorn
```

> The ExecStart command must be either `lightrag-gunicorn` or `lightrag-server`; no wrapper scripts are allowed. This is because service termination requires the main process to be one of these two executables.

Install LightRAG service. If your system is Ubuntu, the following commands will work:

```shell
sudo cp lightrag.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start lightrag.service
sudo systemctl status lightrag.service
sudo systemctl enable lightrag.service
```

## Ollama Emulation

We provide Ollama-compatible interfaces for LightRAG, aiming to emulate LightRAG as an Ollama chat model. This allows AI chat frontends supporting Ollama, such as Open WebUI, to access LightRAG easily.

### Connect Open WebUI to LightRAG

After starting the lightrag-server, you can add an Ollama-type connection in the Open WebUI admin panel. And then a model named `lightrag:latest` will appear in Open WebUI's model management interface. Users can then send queries to LightRAG through the chat interface. You should install LightRAG as a service for this use case. If `LIGHTRAG_API_KEY` is set, enter it as the connection's API key: the Ollama endpoints then require it, and the client sends it as `Authorization: Bearer <key>`.

Open WebUI uses an LLM to do the session title and session keyword generation task. So the Ollama chat completion API detects and forwards OpenWebUI session-related requests directly to the underlying LLM. Screenshot from Open WebUI:

![image-20250323194750379](./LightRAG-API-Server.assets/image-20250323194750379.png)

### Choose Query mode in chat

The default query mode is `mix` if you send a message (query) from the Ollama interface of LightRAG. You can select query mode by sending a message with a query prefix.

A query prefix in the query string can determine which LightRAG query mode is used to generate the response for the query. The supported prefixes include:

RAG queries must have an English-equivalent length of at least 3 after the prefix is removed; each Chinese, Japanese or Korean character counts as 2. Direct-LLM `/bypass` requests do not use this minimum, but no request may carry an empty query — a prefix that consumes the whole message (`/local[hint]`, or a bare `/bypass`) is refused with **400**.

```
/local
/global
/hybrid
/naive
/mix

/bypass
/context
/localcontext
/globalcontext
/hybridcontext
/naivecontext
/mixcontext
```

For example, the chat message `/hybrid What's LightRAG?` will trigger a hybrid mode query for LightRAG. A chat message without a query prefix will trigger a mix mode query by default. The prefix must be followed by whitespace or by the end of the message: a space, a tab or a line break all work, so the question may start on the next line. A longer word that merely starts with a prefix, such as `/localize`, is not a prefix and is sent as an ordinary query.

`/bypass` is not a LightRAG query mode; it will tell the API Server to pass the query directly to the underlying LLM, including the chat history. So the user can use the LLM to answer questions based on the chat history. If you are using Open WebUI as a front end, you can just switch the model to a normal LLM instead of using the `/bypass` prefix.

`/context` is also not a LightRAG query mode; it will tell LightRAG to return only the context information prepared for the LLM. You can check the context if it's what you want, or process the context by yourself.

### Add user prompt in chat

When using LightRAG for content queries, avoid combining the search process with unrelated output processing, as this significantly impacts query effectiveness. User prompt is specifically designed to address this issue — it does not participate in the RAG retrieval phase, but rather guides the LLM on how to process the retrieved results after the query is completed. We can append square brackets to the query prefix to provide the LLM with the user prompt:

```
/[Use mermaid format for diagrams] Please draw a character relationship diagram for Scrooge
/mix[Use mermaid format for diagrams] Please draw a character relationship diagram for Scrooge
```

## OpenAI-Compatible Chat API

The server also exposes an OpenAI-compatible surface under `/v1` for clients that speak the OpenAI Chat Completions protocol instead of Ollama's:

- `GET /v1/models` lists the simulated LightRAG model (`lightrag:latest` by default).
- `POST /v1/chat/completions` runs the last user message through LightRAG and returns a `chat.completion` object, or Server-Sent Events (`chat.completion.chunk` deltas followed by `data: [DONE]`) when `stream: true`. `stream_options.include_usage` adds a final usage chunk with estimated token counts (the prompt count covers the messages sent, not the retrieved context).

Query modes use the same message prefixes as the Ollama endpoints, and can also be selected with an optional `mode` field (for example via the OpenAI SDK's `extra_body`). System and developer messages become the query's `user_prompt` in RAG modes and the LLM's `system_prompt` in `/bypass` mode. As on the Ollama endpoints, Open WebUI's title and tag generation requests go to the LLM directly, without retrieval. Message content may be a string or a list of `text` parts; image parts are refused with 400.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9621/v1", api_key="<LIGHTRAG_API_KEY or anything>")
r = client.chat.completions.create(
    model="lightrag:latest",
    messages=[{"role": "user", "content": "What are the top themes?"}],
    extra_body={"mode": "hybrid"},
)
print(r.choices[0].message.content)
```

Like the Ollama routes, the `/v1` routes accept the API key as `Authorization: Bearer <key>` or `X-API-Key`. Unlike `/api/*`, `/v1/*` is not in the default `WHITELIST_PATHS`, so it follows the server's normal authentication settings (including account JWT bearer tokens). On a server with no API key and no `AUTH_ACCOUNTS`, any bearer value is accepted, so the SDK's placeholder key works. With `AUTH_ACCOUNTS` set, configure `LIGHTRAG_API_KEY` for OpenAI clients: a login JWT used as their key stops working when it expires.

## API Key and Authentication

By default, the LightRAG Server can be accessed without any authentication. We can configure the server with an API Key or account credentials to secure it.

> **Binding to loopback is not authentication.** `HOST=127.0.0.1` keeps other hosts out, but not a web page opened in a browser on the same machine. Browser access across origins is closed by default: an unset `CORS_ORIGINS` allows same-origin requests only, so another site cannot read the API's responses or send it a preflighted request (`DELETE`, JSON bodies). Two paths stay open on a server without authentication, and the server does not try to close them: a page can send requests that need no preflight (a multipart upload to `/documents/upload`, a body-less `POST` such as `/documents/scan` or `/documents/cancel_pipeline`) without reading the reply, and a DNS-rebinding page is same-origin to the browser, so CORS does not apply to it and the server, which does not check the `Host` header, answers it. Configure an API key or accounts whenever a browser on the machine visits untrusted sites. Setting `CORS_ORIGINS=*` reopens cross-origin reads for every site; list the origins that need access instead.

* API Key:

```
LIGHTRAG_API_KEY=your-secure-api-key-here
```

> When `WHITELIST_PATHS` is unset, its default follows `LIGHTRAG_API_KEY`: with a key it is `/health`, so the Ollama emulation endpoints require the key like every other route; without one it is `/health,/api/*`, so they stay open (also when only `AUTH_ACCOUNTS` is set, because an Ollama client cannot log in). The Ollama endpoints accept the key both as `X-API-Key` and as `Authorization: Bearer <key>`, which is how Ollama clients send it; the other routes accept `X-API-Key` only. To keep the Ollama endpoints open next to a key, set `WHITELIST_PATHS=/health,/api/*` explicitly. `/health` stays whitelisted as a liveness probe but only returns its full configuration to authenticated callers — unauthenticated requests get liveness signals only.
>
> **Entries are internal route paths, never prefixed.** A `/*` suffix matches on path-segment boundaries, so `/api/*` covers `/api` and everything under `/api/` and nothing else. If `LIGHTRAG_API_PREFIX` is set, do **not** include it here: the prefix is removed before matching, so `WHITELIST_PATHS=/health` exempts `/site01/health` and `WHITELIST_PATHS=/site01/health` exempts nothing. See [Path Prefix and Multi-Site WebUI](#path-prefix-and-multi-site-webui).

The API key is passed using the request header `X-API-Key`. Below is an example of accessing the LightRAG Server via API:

```
curl -X 'POST' \
  'http://localhost:9621/documents/scan' \
  -H 'accept: application/json' \
  -H 'X-API-Key: your-secure-api-key-here-123' \
  -d ''
```

* Account credentials (the Web UI requires login before access can be granted):

LightRAG API Server implements JWT-based authentication using the HS256 algorithm. To enable secure access control, the following environment variables are required:

```bash
# For jwt auth
AUTH_ACCOUNTS='admin:{bcrypt}$2b$12$replace-with-generated-hash,user1:pass456'
TOKEN_SECRET='your-key'
TOKEN_EXPIRE_HOURS=4
```

Passwords without a prefix are treated as plaintext. To store a bcrypt password, prefix the generated hash with `{bcrypt}`. The easiest way to generate a value that can be pasted directly into `AUTH_ACCOUNTS` is:

```bash
lightrag-hash-password --username admin
```

The command prompts for the password and prints an `admin:{bcrypt}...` entry ready to paste into `.env`. bcrypt only uses the first 72 bytes of a password, so the command refuses a longer one (UTF-8 bytes, not characters); choose a shorter password instead.

`AUTH_ACCOUNTS` is read at startup, so account changes take effect on restart. A token is accepted only while the account it was issued to still exists with the same password entry: after the restart, removing an account or changing its password rejects every token issued to it before, including tokens renewed through `TOKEN_AUTO_RENEW`. Changing `TOKEN_SECRET` rejects every issued token at once. Tokens issued by a version without this check are rejected once after upgrading, so users sign in again.

> Currently, only the configuration of an administrator account and password is supported. A comprehensive account system is yet to be developed and implemented.

### WebUI compatibility change: account-only protected access

Both `/webui` and `/workspace` no longer prompt for, store, or send API keys.
API keys remain supported for programmatic API access; this transition does not
change backend credential acceptance, dual-credential failures, or token renewal.

| Accounts (`AUTH_ACCOUNTS`) | Effective API key (`LIGHTRAG_API_KEY` or `--key`) | WebUI |
| --- | --- | --- |
| Not configured | Not configured | Existing guest-token acquisition, transmission, refresh and renewal |
| Configured | Not configured | Account login; user token only |
| Configured | Configured | Account login; user token only |
| Not configured | Configured | Configuration guidance; no guest application access or API-key prompt |

**Migration for existing API-key-only WebUI users:** keep the API key, configure
`AUTH_ACCOUNTS` and a strong, non-default `TOKEN_SECRET`, restart, reload all WebUI
tabs, and sign in. Do not remove API-key protection to regain WebUI access.
Deploy matching frontend/backend builds. A new WebUI cannot safely distinguish
fully open from API-key-only on an older server without the discovery field and
shows guidance instead of guessing guest access. Known legacy browser settings
have only their `apiKey` removed; unrelated settings are retained. Unknown future
storage versions remain untouched and are never used as credentials.

Fully open WebUI access still uses guest tokens; a guest is not an authenticated
account. Tokenless programmatic requests remain supported in fully open mode.
A guest token alone does **not** bypass API-key protection on protected routes.
The server still starts and serves programmatic clients in API-key-only mode.

`GET /auth-status` adds the non-secret boolean `api_key_configured`, calculated
from the effective server key. Existing fields, including `auth_configured`
(account configuration only), retain their meanings; `/login` is unchanged.
The browser uses discovery to choose its supported flow, not to enforce a new
backend authorization policy. This migration does not change `WHITELIST_PATHS`
handling either.

> Although the server can be configured with **both** an API key and account credentials, a single programmatic request should send **either** `X-API-Key` **or** `Authorization: Bearer <token>` — not both. When both headers are present, the `Authorization` token is validated first; if it is invalid or expired the request is rejected with `401 Invalid token` even when a valid `X-API-Key` is also supplied. This WebUI migration does not change that behavior.

## For Azure OpenAI Backend

Azure OpenAI API can be created using the following commands in Azure CLI (you need to install Azure CLI first from [https://docs.microsoft.com/en-us/cli/azure/install-azure-cli](https://docs.microsoft.com/en-us/cli/azure/install-azure-cli)):

```bash
# Change the resource group name, location, and OpenAI resource name as needed
RESOURCE_GROUP_NAME=LightRAG
LOCATION=swedencentral
RESOURCE_NAME=LightRAG-OpenAI

az login
az group create --name $RESOURCE_GROUP_NAME --location $LOCATION
az cognitiveservices account create --name $RESOURCE_NAME --resource-group $RESOURCE_GROUP_NAME  --kind OpenAI --sku S0 --location swedencentral
az cognitiveservices account deployment create --resource-group $RESOURCE_GROUP_NAME  --model-format OpenAI --name $RESOURCE_NAME --deployment-name gpt-4o --model-name gpt-4o --model-version "2024-08-06"  --sku-capacity 100 --sku-name "Standard"
az cognitiveservices account deployment create --resource-group $RESOURCE_GROUP_NAME  --model-format OpenAI --name $RESOURCE_NAME --deployment-name text-embedding-3-large --model-name text-embedding-3-large --model-version "1"  --sku-capacity 80 --sku-name "Standard"
az cognitiveservices account show --name $RESOURCE_NAME --resource-group $RESOURCE_GROUP_NAME --query "properties.endpoint"
az cognitiveservices account keys list --name $RESOURCE_NAME -g $RESOURCE_GROUP_NAME
```

The output of the last command will give you the endpoint and the key for the OpenAI API. You can use these values to set the environment variables in the `.env` file.

```
# Azure OpenAI Configuration in .env:
LLM_BINDING=azure_openai
LLM_BINDING_HOST=your-azure-endpoint
LLM_MODEL=your-model-deployment-name
LLM_BINDING_API_KEY=your-azure-api-key
### API version is optional, defaults to latest version
AZURE_OPENAI_API_VERSION=2024-08-01-preview

### If using Azure OpenAI for embeddings
EMBEDDING_BINDING=azure_openai
EMBEDDING_MODEL=your-embedding-deployment-name
```

## LightRAG Server Configuration in Detail

The API Server can be configured in two ways (highest priority first):

* Command line arguments
* Environment variables or .env file

Most of the configurations come with default settings; check out the details in the sample file: `env.example`. Storage configuration should also be set through environment variables or the `.env` file.

### LLM and Embedding Backend Supported

LightRAG supports binding to various LLM backends:

* ollama
* openai (including openai compatible)
* openai_responses (`/v1/responses`; opt-in sibling of `openai`)
* azure_openai
* lollms
* bedrock
* gemini

LightRAG supports binding to various Embedding backends:

* lollms
* ollama
* openai (including openai compatible)
* azure_openai
* bedrock
* jina
* gemini
* voyageai

Use environment variables `LLM_BINDING` or CLI argument `--llm-binding` to select the LLM backend type. Use environment variables `EMBEDDING_BINDING` or CLI argument `--embedding-binding` to select the Embedding backend type.

Bedrock ignores `LLM_BINDING_API_KEY` and `EMBEDDING_BINDING_API_KEY`. Use SigV4 credentials through the AWS credential chain, or set the process-level `AWS_BEARER_TOKEN_BEDROCK` environment variable before startup for Bedrock API key / bearer-token auth:

```bash
LLM_BINDING=bedrock
LLM_BINDING_HOST=DEFAULT_BEDROCK_ENDPOINT
LLM_MODEL=us.amazon.nova-lite-v1:0
AWS_REGION=us-west-2
# Use the AWS credential chain, or set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY,
# or set AWS_BEARER_TOKEN_BEDROCK before starting the server.
```

Bedrock embedding supports Amazon Titan and Cohere Embed v4. Cohere Embed v3 (`cohere.embed-english-v3`, `cohere.embed-multilingual-v3`) is not supported and the server refuses to start with it: Bedrock rejects any text over 2,048 characters for these models, which is shorter than LightRAG's chunks. With a Cohere model, keep `EMBEDDING_BATCH_NUM` at 96 or less, the number of texts Bedrock accepts per request.

For Bedrock embeddings through an [application inference profile](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-use.html), set `EMBEDDING_MODEL` to the profile ARN. When the ARN ends in an opaque identifier, set `BEDROCK_EMBEDDING_BASE_MODEL` to the model the profile serves. LightRAG uses the base model ID to build the embedding payload and sends the profile ARN to Bedrock as `modelId`.

This example uses a profile for Titan Text Embeddings V2. Replace the example ARN and set `AWS_REGION` to the Region in the profile ARN: an application inference profile can be invoked only in that Region.

```env
EMBEDDING_BINDING=bedrock
EMBEDDING_BINDING_HOST=DEFAULT_BEDROCK_ENDPOINT
EMBEDDING_MODEL=arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/abc123
BEDROCK_EMBEDDING_BASE_MODEL=amazon.titan-embed-text-v2:0
EMBEDDING_DIM=512
EMBEDDING_SEND_DIM=true
AWS_REGION=us-west-2
```

Asymmetric embedding is explicit opt-in. Set `EMBEDDING_ASYMMETRIC=true` only when the selected embedding backend supports either provider task parameters or task prefixes. See [Asymmetric Embedding Configuration](./AsymmetricEmbedding.md) before changing these settings, because existing data must be cleared and files re-indexed after any change.

For LLM and embedding configuration examples, please refer to the `env.example` file in the project's root directory. To view the complete list of configurable options for OpenAI and Ollama-compatible LLM interfaces, use the following commands:

```
lightrag-server --llm-binding openai --help
lightrag-server --llm-binding ollama --help
lightrag-server --llm-binding gemini --help
lightrag-server --embedding-binding ollama --help
lightrag-server --embedding-binding gemini --help
```

> **Every provider option, in one place:** the `--help` output covers only the binding you pass and prints no default values or environment-variable names. [LLM and Embedding Provider Options Reference](./LLMProviderOptions.md) lists every `OPENAI_LLM_*`, `OLLAMA_LLM_*`, `GEMINI_LLM_*`, `BEDROCK_LLM_*`, `OLLAMA_EMBEDDING_*`, and `GEMINI_EMBEDDING_*` variable with its type and meaning, plus the resolution rules (unset means "not sent", value syntax, which options each driver actually forwards, and why provider options do not invalidate the LLM cache).
>
> Please use OpenAI-compatible method to access LLMs deployed by OpenRouter, [OrcaRouter](https://www.orcarouter.ai), or vLLM/SGLang. You can pass additional parameters to these providers through the `OPENAI_LLM_EXTRA_BODY` environment variable to disable reasoning mode or achieve other personalized controls.

Set the max_tokens to **prevent excessively long or endless output loop** during the entity relationship extraction phase for Large Language Model (LLM) responses.  The purpose of setting max_tokens parameter is to truncate LLM output before timeouts occur, thereby preventing document extraction failures. This addresses issues where certain text blocks (e.g., tables or citations) containing numerous entities and relationships can lead to overly long or even endless loop outputs from LLMs. This setting is particularly crucial for locally deployed, smaller-parameter models. Max tokens value can be calculated by this formula: `LLM_TIMEOUT * llm_output_tokens/second` (i.e. `240s * 50 tokens/s = 12000`, max_tokens should smaller than 12000)

```
# For vLLM/SGLang deployed models, or most of OpenAI compatible API provider
OPENAI_LLM_MAX_TOKENS=9000

# For Ollama Deployed Models
OLLAMA_LLM_NUM_PREDICT=9000

# For OpenAI o1-mini or newer models
OPENAI_LLM_MAX_COMPLETION_TOKENS=9000
```

### Role-Specific LLM/VLM Configuration

The server can use different models for different stages without changing client APIs. Four roles are supported:

| Role | Purpose |
| --- | --- |
| `EXTRACT` | Entity/relation extraction and merge summaries |
| `KEYWORD` | Query keyword generation before retrieval |
| `QUERY` | Final answers, bypass queries, and Ollama-compatible chat responses |
| `VLM` | Image/drawing analysis for eligible sidecar items |

If a role is not configured, it inherits the base `LLM_*` settings. Minimal same-provider example:

```bash
LLM_BINDING=openai
LLM_MODEL=gpt-6.1-terra
LLM_BINDING_HOST=https://api.openai.com/v1
LLM_BINDING_API_KEY=your_api_key

EXTRACT_LLM_MODEL=gpt-6.1-terra
KEYWORD_LLM_MODEL=gpt-6-luna
QUERY_LLM_MODEL=gpt-6.1-sol
VLM_LLM_MODEL=gpt-6.1-terra
```

**Recommended models by role:**

- **`EXTRACT`**: Entity-relation extraction runs on every chunk, so a fast, cost-effective mainstream model is enough — a **non-thinking** model (reasoning/thinking mode disabled) is strongly recommended. E.g. GPT-5.6-luna, Claude Haiku, or Gemini-mini (hosted), or DeepSeek-V4-lite / Kimi in China. For local deployment, Qwen3-30B-A3B-Instruct is a reasonable minimum.
- **`QUERY`**: Writes the final answer from long, noisy context, so choose a *stronger* model than `EXTRACT` to maximize answer quality; a thinking-capable model is fine here.
- **`KEYWORD`**: A lightweight, latency-sensitive step that **must** use a non-thinking model to keep query latency low; a fast model comparable to `EXTRACT` is enough.
- **`VLM`**: Any mainstream multimodal model with image-input support works; for local deployment, consider Qwen3.6-35B-A3B.
- **Embedding / Reranker**: Any mainstream, up-to-date model works. For local deployment, use `BAAI/bge-m3` for embeddings and `BAAI/bge-reranker-v2-m3` for reranking.

Within an acceptable latency and cost budget, prefer the highest-scoring model available (per public benchmarks/leaderboards).

For cross-provider rules, provider-specific options such as `QUERY_OPENAI_LLM_REASONING_EFFORT`, role-level Bedrock SigV4 credentials, and queue behavior, see [Role-Specific LLM/VLM Configuration Guide](./RoleSpecificLLMConfiguration.md).

### Multimodal Analysis Configuration

The parser can produce sidecars for drawings/images, tables, and equations. Analysis of a modality requires the document's `process_options` to contain the matching flag — `i` for images, `t` for tables, `e` for equations — and the corresponding sidecar to exist.

`VLM_PROCESS_ENABLE` gates **images only**. Tables and equations are analyzed by the `EXTRACT` role and run regardless of this switch, so `*:native-teP` works without any VLM configured. With `i` enabled and the VLM unavailable, an image that survives the pre-filters (file present, raster format, both sides at least `VLM_MIN_IMAGE_PIXEL`) **fails the document** rather than being skipped — it lands in `FAILED` with `error_msg` "VLM analysis required but VLM role is not available".

Current vision-capable providers are `openai`, `openai_responses`, `azure_openai`, `gemini`, `bedrock`, `ollama`, and `anthropic`; `lollms` is rejected for VLM use. Typical configuration:

```bash
VLM_PROCESS_ENABLE=true
VLM_LLM_BINDING=openai
VLM_LLM_MODEL=gpt-6-luna
VLM_LLM_BINDING_HOST=https://api.openai.com/v1
VLM_LLM_BINDING_API_KEY=your_vlm_api_key
VLM_MAX_IMAGE_BYTES=5242880
SURROUNDING_LEADING_MAX_TOKENS=2000
SURROUNDING_TRAILING_MAX_TOKENS=2000
```

The surrounding-context budgets control how much nearby text is included in VLM and extraction prompts for a multimodal item. Parser and per-file option examples are in [Document and Chunk Processing](#document-and-chunk-processing).

### Entity Extraction Configuration

Entity extraction is controlled by the base or `EXTRACT` role LLM. Important server-side options:

- `ENTITY_EXTRACTION_USE_JSON`: request JSON-structured extraction output. In v1.5 this is recommended for reliability, but it can increase latency.
- `ENTITY_TYPE_PROMPT_FILE`: file-name-only YAML profile for entity type guidance and examples. The file is loaded from `PROMPT_DIR/entity_type`; do not pass an absolute path here.
- `MAX_EXTRACT_INPUT_TOKENS`: maximum token budget for one extraction input context.
- `MAX_EXTRACTION_RECORDS`: per-response cap for total entity and relationship records.
- `MAX_EXTRACTION_ENTITIES`: per-response cap for entity records.

Example:

```bash
ENTITY_EXTRACTION_USE_JSON=true
ENTITY_TYPE_PROMPT_FILE=entity_type_prompt.yml
PROMPT_DIR=/opt/lightrag/prompts
MAX_EXTRACT_INPUT_TOKENS=20480
MAX_EXTRACTION_RECORDS=100
MAX_EXTRACTION_ENTITIES=40
```

If an old `.env` still contains `ENTITY_TYPES`, remove it before startup. The server fails fast because this variable has been replaced by prompt profiles.

### Query Keyword Extraction Configuration

Keyword extraction runs on the query path (the `KEYWORD` role LLM) for the `hybrid`, `local` and `global` modes. Its structured-output policy is independent of `ENTITY_EXTRACTION_USE_JSON`:

- `KEYWORD_EXTRACTION_JSON_MODE`: `auto` (default) requests `response_format={"type": "json_object"}` and retries the same prompt once without it, but only when the provider rejects that field itself; `json_object` always sends it; `none` never sends it. Set `json_object` or `none` only when you know your provider's position: servers such as LM Studio accept only `json_schema`/`text` and answer HTTP 400, which the query path surfaces as an empty retrieval result.

Example:

```bash
KEYWORD_EXTRACTION_JSON_MODE=auto
```

### Storage Types Supported

LightRAG uses 4 types of storage for different purposes:

* KV_STORAGE: llm response cache, text chunks, document information
* VECTOR_STORAGE: entities vectors, relation vectors, chunks vectors
* GRAPH_STORAGE: entity relation graph
* DOC_STATUS_STORAGE: document indexing status

Each storage type offers multiple implementations. By default, LightRAG Server uses in-memory databases with data persisted to the WORKING_DIR directory: the whole dataset resides in the server process's memory and the files serve only as persistence, so capacity is bounded by available RAM. The defaults are suitable **only for small-scale testing, evaluation, and debugging, and are not recommended for production** — for production, PostgreSQL is the recommended backend. The implementations currently available for each storage type are listed below:

| Storage Type | Available Implementations (Default First) |
|---|---|
| KV_STORAGE | `JsonKVStorage`, `RedisKVStorage`, `PGKVStorage`, `MongoKVStorage`, `OpenSearchKVStorage` |
| VECTOR_STORAGE | `NanoVectorDBStorage`, `MilvusVectorDBStorage`, `PGVectorStorage`, `FaissVectorDBStorage`, `QdrantVectorDBStorage`, `MongoVectorDBStorage`, `OpenSearchVectorDBStorage` |
| GRAPH_STORAGE | `NetworkXStorage`, `Neo4JStorage`, `PGTableGraphStorage`, `PGGraphStorage`, `MongoGraphStorage`, `MemgraphStorage`, `OpenSearchGraphStorage` |
| DOC_STATUS_STORAGE | `JsonDocStatusStorage`, `RedisDocStatusStorage`, `PGDocStatusStorage`, `MongoDocStatusStorage`, `OpenSearchDocStatusStorage` |

> **Deprecated:** `RedisKVStorage`, `RedisDocStatusStorage` and `PGGraphStorage` are deprecated and will be removed in a future release. They still work, but startup logs a warning and the server splash screen marks them. Migrate to `PGKVStorage` / `PGDocStatusStorage` / `PGTableGraphStorage` (PostgreSQL). For the graph, see *Graph Migration Between Graph Storage Backends* below.

> **Deprecated — OpenSearch storages will be removed in LightRAG 2.0:** `OpenSearchKVStorage`, `OpenSearchVectorDBStorage`, `OpenSearchGraphStorage` and `OpenSearchDocStatusStorage` are deprecated and are planned to be removed in LightRAG 2.0. Do not choose them for a new deployment. OpenSearch is not a strongly consistent database: writes become visible to searches only after an index refresh, so LightRAG needs backend-specific machinery to keep its pipeline and admin flows correct on it (refresh bookkeeping, per-process write buffers for chunk tracking, and a workspace-wide gate around every admin graph write), and that machinery is costly to maintain. Existing OpenSearch deployments keep working on 1.x releases, but must move to PostgreSQL before upgrading to 2.0; see *Migrating Off OpenSearch Storage* below.

For production deployments, PostgreSQL (recommended) or MongoDB can provide all four storage types through a single backend (OpenSearch can too, but it is deprecated and will be removed in 2.0, see above). You can also select a specialized database for each storage type, such as Milvus or Qdrant for vector storage and Neo4j or Memgraph for graph storage.

**Configuration Storage — a fifth category, selected separately.** Besides the four storage types above, the server keeps a small **configuration storage**: one namespace holding each workspace's embedding baselines, the record that lets a start refuse a changed embedding model *before* it writes vectors the existing ones cannot be compared with. It is chosen with `LIGHTRAG_CONFIG_STORAGE` and admits four implementations:

| Storage Type | Available Implementations |
|---|---|
| CONFIG_STORAGE | `JsonKVStorage`, `PGKVStorage`, `MongoKVStorage`, `OpenSearchKVStorage` |

* **Left unset it follows `LIGHTRAG_KV_STORAGE` (JSON for Redis)**, so an ordinary deployment needs no new connection variables.
* **`RedisKVStorage` is not admitted.** When business KV is Redis and `LIGHTRAG_CONFIG_STORAGE` is unset, configuration defaults to `JsonKVStorage` with a startup warning. Explicitly selecting Redis for configuration is still refused. This default needs no new connection settings and does not migrate old Redis configuration rows or bypass baseline validation. Persist `WORKING_DIR`, where the JSON configuration lives.
* **JSON configuration lives beside each workspace's data**, at the fixed path `<WORKING_DIR>/<workspace>/kv_workspace_config.json` (`<WORKING_DIR>/kv_workspace_config.json` for the empty workspace). No setting moves it. Several servers may share one `WORKING_DIR` with JSON configuration when each serves its own workspace: each workspace registers itself on its first start, and a second server on the **same** workspace is refused. In a container, keep `WORKING_DIR` on a persistent volume.
* **The first start binds the deployment to its configuration container.** It records the backend type and the container's UUID (for JSON, also the registered workspaces) in `<WORKING_DIR>/config_storage_anchor.json`, a fixed path. Every later start checks both before reading any baseline. If changing `LIGHTRAG_KV_STORAGE` while `LIGHTRAG_CONFIG_STORAGE` is unset selects a different configuration container, the start is **refused** instead of silently losing the records. Recover in one of two ways:
  * set `LIGHTRAG_CONFIG_STORAGE` to the anchored backend explicitly (no migration needed);
  * move the container with `lightrag-migrate-config` (see *Configuration Storage Migration Between Backend Types* below).

  A container with the same type but another UUID (another or an emptied database, a JSON snapshot from another deployment) is refused too. Connection details (host, port, credentials) are not compared.
* **Deployments that share one configuration database must not make their first start at the same time.** Each `WORKING_DIR` binds on its own, so two first starts can each create the container's identity; only the later one stays, and the other deployment is refused at its next restart (a different UUID). Start one deployment first and the others after it. If it already happened, stop the refused deployment, delete its anchor file and start it again: it adopts the identity that stayed.
* **Deleting the anchor file, with every server and maintenance tool stopped, is the sanctioned rebind.** Use it for a container intentionally emptied, replaced or restored from an old backup: the next start binds to whatever is selected (for JSON, the surviving consistent workspace snapshots), with a WARNING. Do not delete it while servers are running.
* **`WORKING_DIR` must persist, whichever backends are selected**, and belongs in backup, restore and volume migration. An ephemeral `WORKING_DIR`, such as the Helm chart with `persistence.enabled=false`, loses the anchor on every restart, so the check never runs.

**PostgreSQL Graph Storage — use `PGTableGraphStorage`:** `PGTableGraphStorage` is the PostgreSQL `GRAPH_STORAGE` implementation and supersedes `PGGraphStorage`, which is deprecated. It keeps the entity-relation graph in ordinary tables — JSONB properties plus B-tree indexes — instead of going through Apache AGE, which brings two practical advantages:

* **No extension to install.** `PGGraphStorage` requires the Apache AGE extension, which most managed PostgreSQL services (Amazon RDS, Cloud SQL, Supabase, Neon) do not offer — so the graph layer frequently could not run on the same database as the other three storage types. `PGTableGraphStorage` runs on any stock PostgreSQL 14+ and creates the tables it needs during `initialize()`. For a Docker deployment this means the official `pgvector/pgvector:pg18` image is sufficient; the AGE-bundled `gzdaniel/postgres-for-rag:pg18-age-pgvector` image is only needed by `PGGraphStorage`.
* **Substantially faster.** Queries are plain indexed SQL rather than Cypher over `agtype`, and `get_knowledge_graph` uses a frontier-capped BFS bounded by `max_nodes`. From the measurements published with [PR #3103](https://github.com/HKUDS/LightRAG/pull/3103) (PostgreSQL 18, an 8k-node / ~40k-edge graph, both backends `VACUUM ANALYZE`d before measuring): `get_knowledge_graph` p50 **39 ms vs 1,099 ms (~28×)**, bulk graph load **3.0 s vs 434 s**, mixed-workload throughput **1,431 vs 73 RPS**.

Both implementations read the same `POSTGRES_*` environment variables, but they store the graph in different places — `PGTableGraphStorage` in its own `lightrag_graph_nodes` / `lightrag_graph_edges` tables, `PGGraphStorage` inside an AGE graph. Switching an existing deployment is therefore not an in-place change: after switching, the previously extracted graph is simply not visible to the new backend. Either re-index the documents, or move the existing graph across with the offline migration tool described in *Graph Migration Between Graph Storage Backends* below (the LLM cache can be carried over separately — see *LLM Cache Migration Between Storage Types*). `PGGraphStorage` remains supported for deployments already running on AGE.

The environment variables required at startup for each storage implementation are listed below. Implementations not listed require no additional configuration and rely only on file persistence under WORKING_DIR.

| Storage Implementation | Required Environment Variables |
|---|---|
| `PGKVStorage` / `PGVectorStorage` / `PGGraphStorage` / `PGTableGraphStorage` / `PGDocStatusStorage` | `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DATABASE` (plus `POSTGRES_HOST` and `POSTGRES_PORT`) |
| `Neo4JStorage` | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` |
| `MongoKVStorage` / `MongoVectorDBStorage` / `MongoGraphStorage` / `MongoDocStatusStorage` | `MONGO_URI`, `MONGO_DATABASE` (`MongoVectorDBStorage` requires a MongoDB deployment that supports Atlas Search / Vector Search) |
| `RedisKVStorage` / `RedisDocStatusStorage` | `REDIS_URI` |
| `MilvusVectorDBStorage` | `MILVUS_URI`, `MILVUS_DB_NAME` |
| `QdrantVectorDBStorage` | `QDRANT_URL` (`QDRANT_API_KEY` is optional) |
| `MemgraphStorage` | `MEMGRAPH_URI` |
| `OpenSearchKVStorage` / `OpenSearchVectorDBStorage` / `OpenSearchGraphStorage` / `OpenSearchDocStatusStorage` | `OPENSEARCH_HOSTS` |

By default the PostgreSQL storages create and migrate their tables at startup, so the configured role needs DDL privileges. For a schema provisioned by an administrator and a runtime role limited to `SELECT`, `INSERT`, `UPDATE` and `DELETE`, set `POSTGRES_AUTO_MIGRATE=false` (not supported by `PGGraphStorage`); provisioning, upgrades and startup refusals are described in [PostgreSQLNoDDL.md](./PostgreSQLNoDDL.md).

The `WORKSPACE` environment variable isolates data for multiple LightRAG instances on the same backend (valid characters are `a-z`, `A-Z`, `0-9`, and `_`). Each storage backend also provides a backend-specific override such as `POSTGRES_WORKSPACE` or `NEO4J_WORKSPACE`. These overrides are retained only for compatibility with legacy configurations; under normal circumstances, use `WORKSPACE` consistently.

The table above lists only the connection parameters required at startup. Each storage implementation also provides many optional tuning environment variables, including connection pool sizes, SSL settings, sharding thresholds for batch writes and deletions, and vector index parameters. For the complete list and default values, see the repository's root-level `env.example`, where the variables are grouped by storage backend and include detailed comments.

**Milvus Index Configuration:** LightRAG now supports configurable index types for Milvus vector storage (AUTOINDEX, HNSW, HNSW_SQ, IVF_FLAT, etc.) through environment variables. HNSW_SQ requires Milvus 2.6.8+ and provides significant memory savings. For the complete configuration options, see [MilvusConfigurationGuide.md](./MilvusConfigurationGuide.md).

You can select the storage implementation by configuring environment variables. For instance, prior to the initial launch of the API server, you can set the following environment variable to specify your desired storage implementation:

```
LIGHTRAG_KV_STORAGE=PGKVStorage
LIGHTRAG_VECTOR_STORAGE=PGVectorStorage
LIGHTRAG_GRAPH_STORAGE=PGTableGraphStorage
LIGHTRAG_DOC_STATUS_STORAGE=PGDocStatusStorage
# Configuration storage follows LIGHTRAG_KV_STORAGE when unset, as it does here.
# Name one explicitly when the KV selection is RedisKVStorage, which it does not admit:
# LIGHTRAG_CONFIG_STORAGE=JsonKVStorage
```

You cannot change storage implementation selection after adding documents to LightRAG. Data migration from one storage implementation to another is not supported yet, except for:
- the graph moving from `PGGraphStorage` to `PGTableGraphStorage`, or between `NetworkXStorage` and `Neo4JStorage` (see *Graph Migration Between Graph Storage Backends* below);
- the LLM cache (see *LLM Cache Migration Between Storage Types* below);
- the KV and doc-status data of one workspace from `JsonKVStorage` / `JsonDocStatusStorage` to `PGKVStorage` / `PGDocStatusStorage` (see [README_MIGRATE_KV_STORAGE.md](../lightrag/tools/README_MIGRATE_KV_STORAGE.md));
- the configuration storage (see *Configuration Storage Migration Between Backend Types* below). For further information, please read the sample `env.example` file.

> The [dev-lancedb](https://github.com/HKUDS/LightRAG/tree/dev-lancedb) development branch provides community-contributed LanceDB storage implementations for all four storage types: key-value (KV), vector, graph, and document status. The [dev-nebula-graph](https://github.com/HKUDS/LightRAG/tree/dev-nebula-graph) development branch provides a community-contributed Nebula graph storage implementation. Developers who need these storage options are welcome to try them and help improve them.

### LLM Cache Migration Between Storage Types

When switching the storage implementation in LightRAG, the LLM cache can be migrated from the existing storage to the new one. Subsequently, when re-uploading files to the new storage, the pre-existing LLM cache will significantly accelerate file processing. For detailed instructions on using the LLM cache migration tool, please refer to [README_MIGRATE_LLM_CACHE.md](../lightrag/tools/README_MIGRATE_LLM_CACHE.md)

### Configuration Storage Migration Between Backend Types

The configuration storage (embedding baselines and the server's own settings) can be moved to a configuration backend of a **different type**, offline, with `lightrag-migrate-config`:

```bash
# Stop every server, SDK process and maintenance tool using this WORKING_DIR first.
lightrag-migrate-config --target-backend MongoKVStorage --dry-run   # report only
lightrag-migrate-config --target-backend MongoKVStorage
# Then set LIGHTRAG_CONFIG_STORAGE=MongoKVStorage explicitly and start the server.
```

How it works:
- The tool keeps the container's UUID.
- It copies every workspace's rows, verifies the copy, and only then moves the anchor.
- It never modifies the source or edits `.env`.
- A failed run leaves the anchor on the source, and re-running it resumes.
- An **indeterminate** run is the exception: the anchor replace raised and the anchor could not be read back, so it may already name the target. Start nothing until the anchor reads back. If it names the target, the migration is complete; if it names the source, re-run.

A same-type move (PostgreSQL to another PostgreSQL, and so on) is done with the backend's own dump/restore: the identity travels with the data. See [README_MIGRATE_CONFIG.md](../lightrag/tools/README_MIGRATE_CONFIG.md).

### Graph Migration Between Graph Storage Backends

Deployments already running `PGGraphStorage` can move their extracted graph to `PGTableGraphStorage` without re-processing the source documents. An offline tool copies the graph through the public storage API:

```bash
# Stop every LightRAG writer first. Dry run by default — migrates nothing.
python -m lightrag.tools.migrate_graph_storage
python -m lightrag.tools.migrate_graph_storage --apply
```

Only the graph moves; vector and KV data are untouched and stay valid, because the migrated graph keeps the same entity and relation identities. The tool requires an empty target graph slice and refuses, before writing anything, on every construct it can see that would not survive the move — a node without a usable identity, a duplicate node id, a reciprocal edge pair, or a value PostgreSQL `jsonb` cannot store. If a write fails it removes exactly what that run wrote. One limit worth knowing: Apache AGE enumerates edges with `SELECT DISTINCT`, so two byte-identical relationships between the same pair arrive as one row and the tool cannot see that the graph's degree will change. Re-indexing remains the general guidance for changing storage backends — this is an advanced path for the supported pairs. For preconditions, the report format, and the failure handling, refer to [README_MIGRATE_GRAPH_STORAGE.md](../lightrag/tools/README_MIGRATE_GRAPH_STORAGE.md)

In a Docker Compose deployment, run the tool in a one-off container of the `lightrag` service and follow [Migrate from PGGraphStorage to PGTableGraphStorage](DockerDeployment.md#migrate-from-pggraphstorage-to-pgtablegraphstorage), which also removes the AGE graph before the PostgreSQL image is switched.

The same tool also moves a graph between `NetworkXStorage` and `Neo4JStorage`, in either direction, with the same checks and the same dry-run default. Name the pair, for example `--source-backend NetworkXStorage --target-backend Neo4JStorage`, and run it with the server's `NEO4J_*` variables and `WORKING_DIR`.

### Migrating Off OpenSearch Storage

The OpenSearch storages are deprecated and are planned to be removed in LightRAG 2.0 (see the note under *Storage Types Supported* above). New deployments should start on PostgreSQL. Existing deployments must move before upgrading to 2.0, which will no longer read OpenSearch data.

There is no tool that copies the documents, chunks, vectors and graph out of OpenSearch, so the move means re-indexing the documents into the new backend. Two tools keep it cheap and keep the server's records intact:

1. **Stop every server, SDK process and maintenance tool** that uses the OpenSearch data and this `WORKING_DIR`, and keep the original files (or `INPUT_DIR`) at hand for re-uploading.
2. **Carry the LLM cache over** to `PGKVStorage` with the LLM cache migration tool (see *LLM Cache Migration Between Storage Types* above). Re-indexing then reuses the cached extraction, summary and analysis results instead of calling the LLM again for unchanged chunks.
3. **Move the configuration storage** when it is on OpenSearch (it is when `LIGHTRAG_CONFIG_STORAGE` is unset and `LIGHTRAG_KV_STORAGE=OpenSearchKVStorage`): run `lightrag-migrate-config --target-backend PGKVStorage` (see *Configuration Storage Migration Between Backend Types* above), then set `LIGHTRAG_CONFIG_STORAGE=PGKVStorage` or leave it unset once the KV storage is PostgreSQL too. Without this step the next start is refused, because the deployment is bound to the OpenSearch configuration container.
4. **Switch the four storages** to `PGKVStorage`, `PGVectorStorage`, `PGTableGraphStorage` and `PGDocStatusStorage`, keep the same embedding model, start the server and upload the documents again.
5. **Check the result** (document counts, a few queries) before you retire the OpenSearch indices.

If you deployed with the setup wizard, run `make env-storage` again and choose PostgreSQL for the four storages; the wizard then writes the PostgreSQL settings into `.env` and generates the PostgreSQL service.

### LightRAG API Server Command Line Options

| Parameter | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Server host |
| `--port` | `9621` | Server port |
| `--working-dir` | `./rag_storage` | Working directory for RAG storage |
| `--input-dir` | `./inputs` | Directory containing uploaded/input documents |
| `--timeout` | `150` | Base of the Gunicorn worker timeout in seconds (worker timeout = value + 30); not an LLM request timeout |
| `--max-async` | `4` | Base maximum LLM concurrency; also the per-document chunk-extraction task limit (each entity/relation merge phase uses twice this task limit) |
| `--log-level` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `--verbose` | `False` | Verbose debug output, effective with debug logging |
| `--key` | `None` | API key for authentication |
| `--ssl` | `False` | Enable HTTPS |
| `--ssl-certfile` | `None` | Path to SSL certificate file, required if `--ssl` is enabled |
| `--ssl-keyfile` | `None` | Path to SSL private key file, required if `--ssl` is enabled |
| `--workspace` | `""` | Default workspace for storage isolation; names starting with `$` are reserved and rejected before normalization |
| `--api-prefix` | `""` | Reverse-proxy path prefix, also configurable with `LIGHTRAG_API_PREFIX` |
| `--workers` | `1` | Gunicorn worker count |
| `--llm-binding` | `ollama` | LLM binding type (`lollms`, `ollama`, `openai`, `openai-ollama`, `openai_responses`, `azure_openai`, `bedrock`, `gemini`) |
| `--embedding-binding` | `ollama` | Embedding binding type (`lollms`, `ollama`, `openai`, `azure_openai`, `bedrock`, `jina`, `gemini`, `voyageai`) |
| `--rerank-binding` | `null` | Rerank binding type (`null`, `cohere`, `jina`, `aliyun`) |

### Reranking Configuration

Reranking query-recalled chunks can significantly enhance retrieval quality by re-ordering documents based on an optimized relevance scoring model. LightRAG currently supports the following rerank providers:

- **Cohere / vLLM**: Offers full API integration with Cohere AI's `v2/rerank` endpoint. As vLLM provides a Cohere-compatible reranker API, all reranker models deployed via vLLM are also supported.
- **Jina AI**: Provides complete implementation compatibility with all Jina rerank models.
- **Aliyun**: Features a custom implementation designed to support Aliyun's rerank API format.

The rerank provider is configured via the `.env` file. Below is an example configuration for a rerank model deployed locally using vLLM:

```
RERANK_BINDING=cohere
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_BINDING_HOST=http://localhost:8000/rerank
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

Here is an example configuration for utilizing the Reranker service provided by Aliyun (`gte-rerank-*` and `qwen3-vl-rerank`, which use the nested `input`/`parameters` payload format):

```
RERANK_BINDING=aliyun
RERANK_MODEL=gte-rerank-v2
RERANK_BINDING_HOST=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

> **Aliyun `qwen3-rerank` series:** Unlike `gte-rerank-*` and `qwen3-vl-rerank`, the `qwen3-rerank` models use a flat, Cohere-style payload (`{"model", "query", "documents", "top_n", ...}`), return top-level `results`, and are served from a **different**, Cohere-compatible endpoint — `/compatible-api/v1/reranks`, not the `.../text-rerank/text-rerank` path used above. Because the format is identical to standard Cohere, configure them with `RERANK_BINDING=cohere` (not `aliyun`); no dedicated binding is needed. Replace `{WorkspaceId}` and the region with your own (see the [Aliyun Text Rerank API docs](https://help.aliyun.com/zh/model-studio/text-rerank-api)):

```
RERANK_BINDING=cohere
RERANK_MODEL=qwen3-rerank
RERANK_BINDING_HOST=https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

Reranker calls have their own concurrency and timeout controls:

```bash
MAX_ASYNC_RERANK=4
RERANK_TIMEOUT=30
```

`MAX_ASYNC_RERANK` falls back to `MAX_ASYNC_LLM` when unset (`MAX_ASYNC` is still accepted as a deprecated alias). `RERANK_TIMEOUT` has an independent default because reranker requests are usually shorter than LLM generation requests. For comprehensive reranker configuration examples, including Cohere-compatible chunking options and Jina/Aliyun endpoints, refer to the `env.example` file.

### Enable Reranking

Reranking can be enabled or disabled on a per-query basis.

The `/query` and `/query/stream` API endpoints include an `enable_rerank` parameter, which is set to `true` by default, controlling whether reranking is active for the current query. To change the default value of the `enable_rerank` parameter to `false`, set the following environment variable:

```
RERANK_BY_DEFAULT=False
```

### Include Chunk Content in References

By default, the `/query` and `/query/stream` endpoints return references with only `reference_id` and `file_path`. For evaluation, debugging, or citation purposes, you can request the actual retrieved chunk content to be included in references.

The `include_chunk_content` parameter (default: `false`) controls whether the actual text content of retrieved chunks is included in the response references. This is particularly useful for:

- **RAG Evaluation**: Testing systems like RAGAS that need access to retrieved contexts
- **Debugging**: Verifying what content was actually used to generate the answer
- **Citation Display**: Showing users the exact text passages that support the response
- **Transparency**: Providing full visibility into the RAG retrieval process

**Important**: The `content` field is an **array of strings**, where each string represents a chunk from the same file. A single file may correspond to multiple chunks, so the content is returned as a list to preserve chunk boundaries.

**Example API Request:**

```json
{
  "query": "What is LightRAG?",
  "mode": "mix",
  "include_references": true,
  "include_chunk_content": true
}
```

**Example Response (with chunk content):**

```json
{
  "response": "LightRAG is a graph-based RAG system...",
  "references": [
    {
      "reference_id": "1",
      "file_path": "/documents/intro.md",
      "content": [
        "LightRAG is a retrieval-augmented generation system that combines knowledge graphs with vector similarity search...",
        "The system uses a dual-indexing approach with both vector embeddings and graph structures for enhanced retrieval..."
      ]
    },
    {
      "reference_id": "2",
      "file_path": "/documents/features.md",
      "content": [
        "The system provides multiple query modes including local, global, hybrid, and mix modes..."
      ]
    }
  ]
}
```

**Notes**:
- This parameter only works when `include_references=true`. Setting `include_chunk_content=true` without including references has no effect.
- **Breaking Change**: Prior versions returned `content` as a single concatenated string. Now it returns an array of strings to preserve individual chunk boundaries. If you need a single string, join the array elements with your preferred separator (e.g., `"\n\n".join(content)`).

### Retrieval Stage Diagnostics

`POST /query/data` accepts an optional `include_retrieval_diagnostics` flag (default: `false`). When it is `true`, `metadata.retrieval_diagnostics` lists the chunk IDs that survive each retrieval stage of that same query. It is meant for finding where a needed chunk was lost. It adds no retrieval and no LLM call, and the query result is unchanged.

```json
{
  "query": "your question",
  "mode": "mix",
  "include_retrieval_diagnostics": true
}
```

```json
{
  "metadata": {
    "retrieval_diagnostics": {
      "retrieved": [{"chunk_id": "chunk-1", "source": "C", "order": 1}],
      "stages": {
        "merged": ["chunk-1", "chunk-2", "chunk-3"],
        "after_rerank_top_n": ["chunk-1", "chunk-2"],
        "after_rerank": ["chunk-1", "chunk-2"],
        "after_top_k": ["chunk-1", "chunk-2"],
        "after_token_truncation": ["chunk-1"],
        "final_context": ["chunk-1"]
      }
    }
  }
}
```

**Notes**:
- `retrieved` holds the chunks found by vector search (`C`), entity lookup (`E`) or relation lookup (`R`), with their source tag and order, before merging. Chunks are keyed by ID, so a chunk found by more than one source keeps the `source` and `order` of the last one written (`C`, then `E`, then `R`).
- A missing stage was skipped. An empty list means the stage ran and kept nothing.
- If retrieval ran but no evidence survived, the usual `failure` response includes `metadata.retrieval_diagnostics`. An empty search has `retrieved: []` and `stages: {}`. If the reranker returned IDs in `after_rerank_top_n` but `after_rerank` is empty, the score filter removed all of them. An empty `final_context` means no chunk reached the prompt. If an earlier stage is already empty (for example `after_rerank`), that stage removed the chunks. If every other stage still has IDs, or `final_context` is the only stage, the token budget is the cause: the rendered prompt had no room for the remaining chunks, or the prompt template, the query and any graph context alone used up `max_total_tokens`.
- A query that stops before search, for example because no keywords could be extracted, has no `retrieval_diagnostics`.
- `after_rerank_top_n` is recorded only when a reranker ran and its order was used. The reranker is called with `top_n=chunk_top_k`, and its result is cut to that many chunks even when it returns more, so the `chunk_top_k` cut happens at this stage. `after_rerank` is the list after the `min_rerank_score` filter, or the merged list when no reranker ran.
- With a reranker: a chunk in `merged` but not in `after_rerank_top_n` was cut by `chunk_top_k`; a chunk in `after_rerank_top_n` but not in `after_rerank` was removed by `min_rerank_score`.
- Without a reranker: a chunk in `after_rerank` but not in `after_top_k` was cut by `chunk_top_k`.
- Only `/query/data` returns the diagnostics. `/query` and `/query/stream` accept the field but do not return them.
- In `naive` mode and for the vector part of `mix`, vector search itself returns at most `chunk_top_k` chunks, so chunks ranked below that limit never appear in any stage.

### Restricting a Query to Documents

`/query`, `/query/stream` and `/query/data` accept an optional `doc_ids` list (at most 1000 ids), in every mode except `bypass`. Every chunk and reference in the answer comes from those documents.

- With `"mode": "naive"`, the vector search reads only the chunks of those documents and returns the selection's own `chunk_top_k` nearest chunks.
- With `local`, `global`, `hybrid` or `mix`, the query starts from the selected documents' chunks and shows only the entities and relations those chunks name, each with only the selected documents' chunks and file paths. Entity and relation **descriptions are not filtered**: each is a summary across every document that mentions the object.
- Documents indexed before the `chunk_kg_refs` forward index existed add no entities or relations in the graph modes until [`lightrag-rebuild-chunk-kg-refs`](../lightrag/tools/README_REBUILD_CHUNK_KG_REFS.md) has run; the server logs a warning when a query meets such chunks.

```json
{
  "query": "your question",
  "mode": "mix",
  "doc_ids": ["doc-1f2e...", "doc-9a0b..."]
}
```

The request is refused with **400** before any retrieval when `doc_ids` is empty, when the mode is `bypass`, when an id names no document or a document that is not `processed`, or when the configured chunk vector storage cannot filter by document or by this selection (see [the storage table](ProgramingWithCore.md#restricting-a-query-to-documents-doc_ids): a MongoDB index created before `doc_ids` support until `lightrag-migrate-mongo-doc-filter` has run or `/documents/clear` has rebuilt it, or an OpenSearch selection its index cannot filter). `/query/data` returns the usual `failure` body with the reason; `/query` and `/query/stream` return it as `detail`, except that a stream with `include_progress=true` has already started and reports it as an `{"error": ...}` line.

`doc_ids` narrows relevance; it is not access control. Omit it to search every document. Storage support and details: [Restricting a query to documents](ProgramingWithCore.md#restricting-a-query-to-documents-doc_ids).

### Inspecting What a Document Contributed to the Graph

`GET /graph/document?doc_id=<id>` lists, by name, the entities and relations that one document contributed, and says which of them deleting the document would remove. It is read-only.

```bash
curl -H "X-API-Key: <key>" "http://localhost:9621/graph/document?doc_id=doc-1f2e..."
```

```json
{
  "doc_id": "doc-1f2e...",
  "file_path": "a.md",
  "status": "processed",
  "anchors_found": true,
  "exclusive_entities": ["Bar"],
  "shared_entities": ["Foo"],
  "exclusive_relations": [["Bar", "Foo"]],
  "shared_relations": [],
  "removed_with_endpoint_relations": [["Bar", "Qux"]],
  "missing_entities": [],
  "missing_relations": []
}
```

**Notes**:
- Every entity and relation in the document's `full_entities` / `full_relations` rows (relation endpoints included) is in exactly one of three groups:
  - `exclusive_*`: deleting the document removes it.
  - `shared_*`: deleting the document keeps it.
  - `missing_*`: the document recorded the name at extraction, but it is no longer in the graph, for example after a merge or a rename.
- The sources of an object are classified with the rule deletion uses: the `entity_chunks` / `relation_chunks` row when it lists any chunk, otherwise the object's `source_id`.
- `removed_with_endpoint_relations` lists the relations the rows do not name (for example a relation created by hand) that deleting the document also removes, because they touch an entity in `exclusive_entities`. Each pair is sorted by name.
- `exclusive_*`, `shared_*` and `removed_with_endpoint_relations` are `null` when the document has no chunk list. `anchors_found` is `false` when the document has no `full_entities` / `full_relations` rows: it is not processed yet, or it was inserted without a knowledge graph.
- The response is not truncated. When the rows name more than 100,000 entities and relations together, the request is refused with **413** before any graph read; `detail` reports `entity_count`, `relation_count` and `limit`. The relations in `removed_with_endpoint_relations` count toward the same limit (in `relation_count`), checked once they are read.
- The result is a point-in-time snapshot: the reads are not locked against a running pipeline, so a document that is being processed or deleted can change right after.
- An incident relation that still cites a stored chunk outside the document keeps the entity in `shared_entities`. A placeholder alone cannot save an endpoint. An anchored relation that loses either endpoint belongs to `exclusive_relations`, even if it has other sources.
- Known difference from deletion: the preview omits chunks staged by an in-flight custom-chunk patch, which deletion also removes.
- An unknown `doc_id` returns **404**. From Python, use `await rag.aget_document_graph(doc_id)`, which returns `None` for an unknown document and raises `DocumentGraphTooLargeError` over the bound.

### .env Examples

The examples below are reference snippets for tuning existing deployments. For a first run, follow [Progressive Setup Recipes](#progressive-setup-recipes) instead of copying the entire `env.example` file by hand.

```bash
### Server Configuration
# HOST=0.0.0.0
PORT=9621
WORKERS=2
# LIGHTRAG_API_PREFIX=/site01

### Settings for document indexing
ENTITY_EXTRACTION_USE_JSON=true
# ENTITY_TYPE_PROMPT_FILE=entity_type_prompt.yml
# MAX_EXTRACT_INPUT_TOKENS=20480
# MAX_EXTRACTION_RECORDS=100
# MAX_EXTRACTION_ENTITIES=40
SUMMARY_LANGUAGE=Chinese
MAX_PARALLEL_INSERT=3
LIGHTRAG_PARSER=*:native-teP,*:legacy-R
# CHUNK_R_SEPARATORS=["\n\n","\n","。","！","？","；","，"," ",""]
# CHUNK_P_SIZE=2000

### LLM Configuration (Use valid host. For local services installed with docker, you can use host.docker.internal)
TIMEOUT=150
MAX_ASYNC_LLM=4

LLM_BINDING=openai
LLM_MODEL=gpt-6-luna
LLM_BINDING_HOST=https://api.openai.com/v1
LLM_BINDING_API_KEY=your-api-key
KEYWORD_LLM_MODEL=gpt-6-luna
QUERY_LLM_MODEL=gpt-6-sol

### Optional VLM configuration for documents using i/t/e process options
VLM_PROCESS_ENABLE=false
# VLM_LLM_MODEL=gpt-6-luna
# VLM_MAX_IMAGE_BYTES=5242880
# SURROUNDING_LEADING_MAX_TOKENS=2000
# SURROUNDING_TRAILING_MAX_TOKENS=2000

### Optional reranker configuration
RERANK_BINDING=null
# MAX_ASYNC_RERANK=4
# RERANK_TIMEOUT=30

### Embedding Configuration (Use valid host. For local services installed with docker, you can use host.docker.internal)
# see also env.ollama-binding-options.example for fine tuning ollama
EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_DIM=1024
EMBEDDING_BINDING=ollama
EMBEDDING_BINDING_HOST=http://localhost:11434
# Optional asymmetric embedding for prefix-based models:
# EMBEDDING_ASYMMETRIC=true
# EMBEDDING_QUERY_PREFIX="search_query: "
# EMBEDDING_DOCUMENT_PREFIX="search_document: "
# Use NO_PREFIX for a side that should intentionally have no prefix.

### For JWT Auth
# AUTH_ACCOUNTS='admin:{bcrypt}$2b$12$replace-with-generated-hash,user1:pass456'
# TOKEN_SECRET=your-key-for-LightRAG-API-Server-xxx
# TOKEN_EXPIRE_HOURS=48

# LIGHTRAG_API_KEY=your-secure-api-key-here-123
# WHITELIST_PATHS=/api/*
# WHITELIST_PATHS=/health,/api/*
```

## Document and Chunk Processing

v1.5 introduces a staged document pipeline. Files first go through a content extraction engine, optional multimodal analysis, text chunking, and then entity/relation extraction unless the file disables knowledge graph construction.

### Quick Recipes

Keep v1.4-compatible behavior:

```bash
LIGHTRAG_PARSER=*:legacy-F
```

Recommended starting point without external parser services:

```bash
LIGHTRAG_PARSER=*:native-teP,*:legacy-R
```

This uses the built-in `native` parser for supported files, enables table/equation sidecar analysis options for those files, uses paragraph semantic chunking where possible, and falls back to legacy extraction plus recursive chunking for other files.

Full multimodal setup with the MinerU official API and a VLM:

```bash
LIGHTRAG_PARSER=*:native-iteP,*:mineru-iteP,*:legacy-R
VLM_PROCESS_ENABLE=true
VLM_LLM_MODEL=gpt-6-luna
MINERU_API_MODE=official
MINERU_API_TOKEN=your_mineru_api_token
MINERU_OFFICIAL_ENDPOINT=https://mineru.net
MINERU_MODEL_VERSION=vlm
MINERU_IS_OCR=false
```

Use `DOCLING_ENDPOINT=http://localhost:5001` when routing files to `docling`.

### Parser Engines and Routing

`LIGHTRAG_PARSER` defines default extraction rules by file extension. Rules are matched left to right and can be separated by commas or semicolons:

```bash
LIGHTRAG_PARSER=pdf:mineru-R,docx:native-ietP,*:legacy-R
```

Supported engines:

| Engine | Use case |
| --- | --- |
| `legacy` | Original extraction behavior. Good for compatibility and simple text-like files. |
| `native` | Built-in structured parser for `.docx`, `.md`, and `.textpack`; emits LightRAG Document sidecars. |
| `mineru` | External MinerU parser for PDFs, Office files, and images. Requires `MINERU_API_MODE` plus `MINERU_LOCAL_ENDPOINT` or `MINERU_API_TOKEN`. |
| `docling` | External docling-serve parser for PDFs, Office files, Markdown/HTML, and images. Requires `DOCLING_ENDPOINT`. |

Filename hints override the default rule for one uploaded file:

```text
paper.[mineru-iteP].pdf
memo.[native-R!].docx
notes.[-R].md
```

The `/documents/upload` and `/documents/scan` paths honor filename hints and `LIGHTRAG_PARSER`. The `/documents/text` and `/documents/texts` endpoints insert text supplied by the caller. They use fixed-token chunking by default. To choose a strategy or set its parameters, pass `chunking` in the request body. See the request schemas in the server's Swagger UI (`/docs`).

### Processing Options

Processing options are appended after the engine with a hyphen, or supplied alone in a filename hint with `[-OPTIONS]`.

| Option | Meaning |
| --- | --- |
| `i` | Run VLM analysis for image/drawing sidecars when present |
| `t` | Analyze table sidecars with the `EXTRACT` role when present |
| `e` | Analyze equation sidecars with the `EXTRACT` role when present |
| `!` | Skip entity/relation extraction and graph writes; chunk vectors are still stored |
| `F` | Fixed token chunking, the legacy chunking method |
| `R` | Recursive character chunking with configurable separator cascade |
| `V` | Semantic vector chunking; oversize chunks are re-split by `R` |
| `P` | Paragraph semantic chunking for structured LightRAG Document content; falls back to `R` when structured content is unavailable |
| `C` | Custom chunker callback; uses its fixed-token fallback when no callback is configured |

At most one of `F`, `R`, `V`, `P`, and `C` should be selected for a file. Chunker parameters are configured with `CHUNK_SIZE`, `CHUNK_OVERLAP_SIZE`, and strategy-specific variables such as `CHUNK_R_SEPARATORS`, `CHUNK_V_BREAKPOINT_THRESHOLD_TYPE`, `CHUNK_P_SIZE`, and `CHUNK_P_OVERLAP_SIZE`. These values are read at server startup and stored as a per-document `chunk_options` snapshot when a document is enqueued.

The `V` strategy's sentence splitter is the one chunker parameter that cannot be set per request: `CHUNK_V_SENTENCE_SPLIT_REGEX` (or the SDK's `addon_params`) is the only way to change it. `/documents/text` and `/documents/texts` reject a `sentence_split_regex` key inside `chunking.params` with HTTP 422. A caller-supplied pattern is applied to that same request's text, and CPython's regex engine holds the GIL while backtracking, so a pattern such as `(a+)+$` can freeze an entire worker process — see [GHSA-32jh-39m7-8x84](https://github.com/HKUDS/LightRAG/security/advisories/GHSA-32jh-39m7-8x84). A value already stored in a document's `chunk_options` snapshot is discarded at processing time as well (logged at `WARNING`), so a pattern persisted by an older build cannot freeze the worker after an upgrade.

The `R` strategy's separator cascade is bounded to 64 entries of at most 256 characters each, wherever it comes from; the built-in cascade is 9. A request body over the limit is rejected with HTTP 422. A non-HTTP configured value is converged and logged once when cached: `CHUNK_R_SEPARATORS` at configuration load, and a supplied or replaced `addon_params['chunker']` immediately (a compatible nested in-place mutation is handled at its first enqueue). The normalized value is then reused for later documents, corrected in place so a caller-held reference to the nested `recursive_character` dict still applies. Direct SDK calls and per-document snapshots persisted before the bound existed retain their stored value and are converged silently at execution, so one stale value cannot warn once per document. A `separators` value that is neither a list/tuple nor `None` is not converged at all — the key is dropped, with its own warning, because bounding a bare string would silently turn it into 64 single-character separators. Converging is not the same as shortening: an entry over 256 characters is **dropped**, while a list over 64 entries is **truncated** to 64 (keeping the trailing char-level `""` sentinel when present). A lone 300-character separator therefore disappears rather than matching its first 256, and the split points come from the fallback cascade — see the [pipeline spec](./FileProcessingPipeline.md#r--recursive-character) for which fallback applies where.

For the full routing syntax, supported extensions, parser cache behavior, chunker configuration, concurrency rules, and Python SDK differences, see [File Processing Pipeline Specification](./FileProcessingPipeline.md). For the `P` strategy details, see [Paragraph Semantic Chunking](./ParagraphSemanticChunking.md). To debug parser output before indexing a file, see [Parser Debug CLI](./ParserDebugCLI.md).

### Pipeline Concurrency

`MAX_PARALLEL_INSERT` controls how many files are processed in parallel; it does not set the per-document chunk or graph-merge task limit. `MAX_ASYNC_LLM` (deprecated alias: `MAX_ASYNC`) is the base LLM concurrency and, for each document, caps chunk entity/relation extraction tasks at `MAX_ASYNC_LLM` and each entity-merge or relation-merge phase at `2 × MAX_ASYNC_LLM` tasks. The Extract role's actual LLM requests use `EXTRACT_MAX_ASYNC_LLM` when configured, otherwise `MAX_ASYNC_LLM`; this role override does not change the pipeline task limits. Optional staged-pipeline variables such as `MAX_PARALLEL_PARSE_NATIVE`, `MAX_PARALLEL_PARSE_MINERU`, `MAX_PARALLEL_PARSE_DOCLING`, and `MAX_PARALLEL_ANALYZE` can be used for parser-heavy deployments. See [File Processing Pipeline Specification](./FileProcessingPipeline.md#86-pipeline-concurrency-parameters) for the complete topology.

Uploads and text inserts can be accepted while the processing loop is busy; the running loop is nudged to pick up the new pending work. Destructive jobs such as document clear/delete and the classification phase of `/documents/scan` still reject concurrent enqueues to protect storage consistency. Failed files can be reprocessed from the WebUI or by triggering `/documents/scan`.

## API Endpoints

All supported backends (`lollms`, `ollama`, `openai` / OpenAI-compatible, `openai_responses`, `azure_openai`, `bedrock`, and `gemini`) expose the same LightRAG REST API surface. When the API Server is running, visit:

- Swagger UI: http://localhost:9621/docs
- ReDoc: http://localhost:9621/redoc

Set `ENABLE_API_DOCS=false` to disable the interactive documentation entirely — `/docs`, `/redoc`, `/openapi.json` and the bundled Swagger UI assets all return 404 (recommended for hardened production deployments). `/health` reports the state as `api_docs_available`, and the WebUI hides its API-docs entry point accordingly.

Set `ENABLE_METRICS=true` to expose server-wide gauges and counters (documents per status, pipeline flags, LLM / embedding / rerank queue stats) at `GET /metrics` in the Prometheus text format. See [PrometheusMetrics.md](PrometheusMetrics.md).

You can test the API endpoints using the provided curl commands or through the Swagger UI interface. Make sure to:

1. Start the appropriate backend service or confirm the hosted provider credentials
2. Start the RAG server
3. Upload some documents using the document management endpoints
4. Query the system using the query endpoints
5. Trigger document scan if new files are put into the inputs directory

The `/health` endpoint reports operational state and selected configuration, including role LLM configuration, LLM/embedding/rerank queue status, workspace/storage workspace mapping, VLM enablement, rerank enablement, and pipeline busy/scanning/destructive status. It always returns HTTP 200 so it stays usable as a liveness probe, but the configuration and operational diagnostics are returned **only to authenticated callers** (valid JWT or `X-API-Key`). Unauthenticated callers receive only liveness signals (`status`, `auth_mode`, `core_version`, `api_version`, `pipeline_busy`/`pipeline_active`, and the WebUI title/availability fields — all of which are also exposed by the unauthenticated `/auth-status` endpoint or are plain booleans). Provide credentials to retrieve the full payload, e.g. `curl -H "X-API-Key: <key>" http://localhost:9621/health`.

### Optional Document Date Context

Document ingestion can include an optional caller-supplied fact date. This is
the date when the document's facts apply (its as-of date), not the time when
LightRAG uploads or indexes the document. Accepted formats are `YYYY-MM-DD`,
or the shorter `YYYY-MM` and `YYYY` for a source that is only that precise:
supply the precision the source really has, never a padded month or day. Omit
the field when the document has no meaningful fact date; requests that omit it
behave exactly as before, including the prompts sent to the LLM.

Omission, JSON `null` and an empty string `""` (in a JSON body, a multipart
form field or one batch entry) all mean an undated document. A malformed date
is refused with HTTP 422 before anything is written.

| Endpoint | Optional field | Request encoding |
| --- | --- | --- |
| `/documents/text` | `document_date` | JSON string |
| `/documents/texts` | `document_dates` | JSON array aligned one-to-one with `texts` |
| `/documents/upload` | `document_date` | Multipart form field |

For a batch request, `document_dates` must contain the same number of entries as
`texts`. Each position supplies the date for the text at the same position; use
`null` for an individual document without a date:

```json
{
  "texts": [
    "Organization structure in 2018...",
    "Notes without one meaningful date..."
  ],
  "file_sources": ["organization-2018.txt", "notes.txt"],
  "document_dates": ["2018", null]
}
```

For file upload, send the date beside the file in the multipart body:

```bash
curl -X POST "http://localhost:9621/documents/upload" \
  -H "X-API-Key: <key>" \
  -F "file=@organization-2018.pdf" \
  -F "document_date=2018-10-01"
```

#### How the date is stored and used

- **Stored once, on the document.** The date is written at enqueue to
  `doc_status.metadata.document_date` and shown with the document's metadata in
  `/documents/paginated` and `/documents/track_status`. It is not copied into
  chunks, entities or relations.
- **Fixed for the document's life.** No endpoint edits it. To change or remove
  a date, delete the document and ingest it again with the new value. The
  date is part of the extraction prompt, so a new date is extracted by the LLM
  again instead of being answered from the LLM cache.
- **Part of the content hash.** `content_hash` covers the date together with
  the text, so the same text under another date is a different document and
  not a duplicate of the first. An undated document's hash is
  unchanged. The document ID does not include the date: a text inserted
  without `file_source` gets an ID derived from its text alone, so inserting
  the same text again with another date is refused as an existing document
  (delete the first one, or give each a distinct `file_source`).
- **Extraction.** Each chunk of a dated document is extracted with a short
  `Document Context` block naming the date and its format. Chunks of undated
  documents get the same prompt as before.
- **Query.** Retrieved chunks of dated documents carry `document_date` in the
  context given to the LLM, followed by one paragraph explaining the field.
  A context with no dated chunk is rendered exactly as before. The date is
  not used for embedding, retrieval, filtering, reranking or ordering.
- **Scanned files are undated.** `/documents/scan` has no place to supply a
  date. **Accepted residue:** an upload whose server stops between saving the
  file and enqueuing it leaves the file in the input directory, and the next
  scan ingests it without the date. `source_check` with `document_date`
  reports such a document as `changed`, so a sync that sends the date repairs
  it; otherwise delete the document and upload it again.

#### Query response

`POST /query/data` returns retrieved text chunks in `data.chunks`:

| Field | Presence | Meaning |
| --- | --- | --- |
| `reference_id` | Always present | Citation identifier matching an item in `data.references` |
| `content` | Always present | Retrieved chunk text |
| `file_path` | Always present | Source document path |
| `chunk_id` | Always present | Identifier of the retrieved chunk |
| `document_date` | Optional | Source document's fact date, preserving the supplied `YYYY`, `YYYY-MM`, or `YYYY-MM-DD` precision |

For documents without a fact date, `document_date` is omitted rather than
returned as `null`. During retrieval the dates of the retrieved chunks'
documents are read from `doc_status` in one batched lookup and attached to
the in-memory result chunks only.

## Asynchronous Document Indexing with Progress Tracking

LightRAG implements asynchronous document indexing to enable frontend monitoring and querying of document processing progress. Upon uploading files or inserting text through designated endpoints, a unique Track ID is returned to facilitate real-time progress monitoring.

**API Endpoints Supporting Track ID Generation:**

* `/documents/upload`
* `/documents/text`
* `/documents/texts`

**Document Processing Status Query Endpoint:**
* `/documents/track_status/{track_id}`

This endpoint provides comprehensive status information including:
* Document processing status (pending/processing/processed/failed)
* Content summary and metadata
* Error messages if processing failed
* Timestamps for creation and updates

## Detecting Changed Source Files

A same-name upload is always refused with 409, so keeping a workspace in step with a folder of edited files means finding the changed files, deleting their documents and uploading them again. The server supports the first step.

**Recorded digest.** Every file uploaded or picked up by `/documents/scan` records the SHA-256 and byte size of the exact bytes it was enqueued from, in `doc_status.metadata.source_sha256` and `metadata.source_size` (shown in the document's metadata in `/documents/paginated` and `/documents/track_status`). The upload hashes the stream as it is written; the scan reads the file once. The digest is kept through every status change and a failed-document retry. Documents inserted as text (`/documents/text`, `/documents/texts`) have no source file and no digest. It is not `content_hash`, which hashes the parsed text and is used to detect the same content under another name.

**`POST /documents/source_check`.** Read-only and allowed in every pipeline state. Send file names with their SHA-256 (and optionally their size), at most 1000 per request; no file bytes are sent:

```bash
curl -X POST http://localhost:9621/documents/source_check \
  -H "X-API-Key: <key>" -H "Content-Type: application/json" \
  -d '{"files": [{"name": "handbook.pdf", "sha256": "9f2c…", "size": 182733}]}'
```

The answer has one entry per request entry, in order, with `name`, `canonical_name` (the name the server stores: parser hint stripped, in Unicode NFC so every spelling of one name gets one key), `state`, and for an existing document `doc_id`, `doc_status`, `track_id`:

| `state` | Meaning | What a sync does |
| --- | --- | --- |
| `new` | No document holds the name and no same-name file waits in the input directory: an upload would be accepted | upload |
| `unchanged` | A processed document holds the name and its source bytes are the ones sent | nothing |
| `changed` | A processed document holds the name and its source bytes differ, or cannot be determined | delete, then upload |
| `failed` | A failed document holds the name | delete, then upload |
| `in_progress` | A document holds the name and is queued, being processed or being deleted | skip, retry later |
| `pending_file` | No document, but a same-name file waits in the input directory for a scan | skip; scan or remove the file |
| `source_conflict` | Several primary documents share the name (`conflict_doc_ids` lists a sample); no single document can be named for replacement | skip; repair through `/documents/source_conflicts` first |

`new` is answered exactly when `/documents/upload` would not refuse the name with a same-name 409 at that moment. Names are matched like uploads: `report.[mineru].pdf` and `report.pdf` are one document, and so are the NFC and NFD spellings of a name. Several request entries with one `canonical_name` are each answered; only one of those local files can ever be uploaded, so a client should report them as a conflict.

**Comparing the document date.** A date change is a content change: every entity and relation of the document was extracted under the old date. An entry may therefore carry `document_date`, the date the client would upload the file with:

```json
{"files": [{"name": "handbook.pdf", "sha256": "9f2c…", "document_date": "2018-10"}]}
```

Omit the field and only the bytes are compared. Send a date and a processed document whose bytes match but whose recorded date differs reads `changed`; send `""` to assert that the file is undated, which reads `changed` against a document that has a date. The digest is still the digest of the bytes alone. An `unchanged` or `changed` answer carries the document's recorded `document_date` when it has one.

For `unchanged` and `changed`, `basis` says what the local digest was compared with: `recorded` (the recorded digest), `stored_file` (a document processed before digests were recorded: its archived source in `__parsed__` is hashed for this answer, and nothing is written back), or `none` (no source could be identified, reported as `changed`). A needless replace costs a reparse and new embeddings; the LLM cache answers every unchanged chunk.

**Comparing a document processed before digests were recorded.** A processed source is moved to `__parsed__` under its own name, or, when that name is taken, under `<stem>_001<suffix>` (up to `_999`, then `<stem>_<unix seconds><suffix>`). Copies are also written without any processing: a scan archives a same-name file of an already processed document without reindexing it, a duplicate upload is archived, and deleting a document without `delete_file` leaves its copy. The newest copy is therefore not necessarily the processed one, and `source_check` hashes an archive only when it is provably that document's:

- The record names its source file (`metadata.source_file`). A record without it, such as a text insert that reuses the name of a deleted upload, is answered `changed` with `basis: "none"`.
- The archive under that name is the **only** file in `__parsed__` that may be an archive of it: no `_NNN` or timestamp copy sits next to it. Otherwise the answer is `changed`, with a `warning` listing the files. A document of its own named like a copy (`report_001.pdf` next to `report.pdf`) counts as a possible copy too; the cost is one needless replace.
- The source file is not still in the input directory. If it is, archiving it failed and the archive under its name is an earlier document's: `changed`, with a `warning`. Warnings are also logged on the server.

Most documents are archived once, so they are compared without being replaced. **Accepted residue**, under the premise that `__parsed__` and the input directory are not edited by hand: if archiving a processed source failed and the file was then removed from the input directory by hand, an earlier document's lone archive is hashed, and a local file equal to it reads `unchanged`, so the sync does not update that document. Nothing is lost: delete the document and upload the file to bring it up to date. Every document ingested since digests were recorded is compared through its recorded digest instead.

**Replacing a changed file.** Delete the `changed` and `failed` documents in one `DELETE /documents/delete_document` with `delete_file=true` and `delete_llm_cache=false`, wait until the pipeline is idle, call `source_check` again, and upload only the files that now read `new`. A changed file is absent from retrieval between the deletion and the processing of its upload. Running the whole sequence again repairs an interruption: a deleted file reads `new` and is uploaded. A file that reads `pending_file` after the deletion had its old source kept in the input directory (it is still referenced by another record, or could not be removed); the old document's graph contributions are gone, and the next scan would ingest the old bytes: remove or replace that file before syncing again.

**Accepted residue.** A document still waiting to be parsed is read from its source file in the input directory when the parser runs. If that file is replaced in place under the same name before then (outside the upload API), the record keeps the digest of the bytes it was enqueued from, which are not the bytes processed. Replace files through delete-then-upload, not by overwriting them in the input directory.
