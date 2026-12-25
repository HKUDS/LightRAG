# LightRAG 服务器和 WebUI

LightRAG 服务器旨在提供 Web 界面和 API 支持。Web 界面便于文档索引、知识图谱探索和简单的 RAG 查询界面。LightRAG 服务器还提供了与 Ollama 兼容的接口，旨在将 LightRAG 模拟为 Ollama 聊天模型。这使得 AI 聊天机器人（如 Open WebUI）可以轻松访问 LightRAG。

![image-20250323122538997](./LightRAG-API-Server.assets/image-20250323122538997.png)

![image-20250323122754387](./LightRAG-API-Server.assets/image-20250323122754387.png)

![image-20250323123011220](./LightRAG-API-Server.assets/image-20250323123011220.png)

## 从 v1.4.16 升级到 v1.5.x

v1.5.x 引入了新的文件处理流水线、解析器路由、多模态分析、基于角色的 LLM/VLM 配置、JSON 实体抽取以及若干 provider / storage 变更。升级生产实例前，请先阅读 [v1.5.0rc2 发布说明](https://github.com/HKUDS/LightRAG/releases/tag/v1.5.0rc2)。

- 如果希望升级服务器但保持旧版文件处理行为，请设置：

```bash
LIGHTRAG_PARSER=*:legacy-F
```

- `ENTITY_TYPES` 已不再支持。请改用 `ENTITY_TYPE_PROMPT_FILE`，并把 YAML profile 放在 `PROMPT_DIR/entity_type` 下（`PROMPT_DIR` 默认是 `./prompts`）。参考模板位于 `prompts/samples/entity_type_prompt.sample.yml`。
- 如果使用 OpenSearch 存储且集群版本低于 OpenSearch 3.3.0，请先升级 OpenSearch，再启用 v1.5 存储路径并校验已有索引。新部署建议使用 OpenSearch 3.3.0 或更高版本。
- 更换 embedding 模型、向量维度、非对称 embedding 行为或 query/document 前缀会改变向量语义。请停止服务器，并使用新的 embedding 配置运行 `lightrag-rebuild-vdb`，从知识图谱和文本块重建向量，详见[切换 Embedding 模型](ProgramingWithCore.md#switching-embedding-models)。不要清空 workspace 或数据目录：那会删除重建所依赖的图谱和文本块。
- 修改解析器路由（`LIGHTRAG_PARSER`）或文件名 hint 只影响新上传文件。若要把已有文档切换到另一个解析引擎，请先删除该文档再重新上传。
- 修改 chunker 配置（`CHUNK_*`）会影响服务器重启后入队的文档。若希望旧文档的 `chunk_options` 快照也采用新配置，请重新处理这些文档。
- 启用多模态选项（`i/t/e`）需要已有解析 sidecar；`VLM_PROCESS_ENABLE=true` 仅控制图片分析，表格和公式使用 `EXTRACT` role。已有文档可通过重新处理分析可用 sidecar；切换解析引擎仍需要删除并重新上传。

## 升级到有界请求体

引入分档 `MAX_REQUEST_BODY_BYTES` 的版本把它**默认打开**为 1 MiB——此前它默认关闭，且只覆盖三条摄取路由。对客户端有两处变化：

- **普通路由上超过 1 MiB 的请求体将返回 413**，即 `/query*`、`/api/chat`、`/api/generate` 等既非上传也非文本插入的路由。`/documents/text` 与 `/documents/texts` 保留 50 MiB 上限，`/documents/upload` 由 `MAX_UPLOAD_SIZE` 派生，因此批量摄取不受影响。把 `MAX_REQUEST_BODY_BYTES` 设为任意正值即可用它统一约束所有非上传路由，设为 `0` 则关闭全部上限。
- **模型侧字段新增固定上限**：单个 query/prompt 64 KiB、单条消息 32 KiB、每请求模型侧文本合计 128 KiB、最多 128 条消息，`top_k` / `chunk_top_k` 最大 1000，`max_*_tokens` 最大 1,000,000。依赖无界 `top_k` 或数 MB 查询文本的客户端需要相应调整。这些上限刻意不做成配置项。

对本就合理控制请求体积的部署，两项变更均无影响；它们限制的是单个未认证请求能让服务端付出多少工作量。

## 升级到有界管线调度

引入 `PIPELINE_SCHEDULING_PAGE_SIZE`、`MAX_PENDING_DOCUMENTS` 和 `MAX_UNACKED_MANUAL_RETRIES`（见 `env.example`）的这个版本，同时改变了各 writer 通过共享状态协调时使用的**并发协议**。这是一次性的原地升级，不写任何 marker、也不写协议版本号，因此存储层无法替你识别出残留的旧 writer。所以这是一条运维要求：

> **在对同一存储、同一 workspace 启动新版本之前，必须先停掉所有旧 writer。** 滚动重启时只要还留着一个旧 worker——或者一个共用同一 Redis/PostgreSQL workspace 的旧实例——就是故障场景，而不只是升级得慢一点。

旧 writer 无法遵守的三件事：

- **manual retry 冻结。** `/documents/reprocess_failed` 不再就地重置 `FAILED` 行。它发布一个 intent、冻结入口、等待管线转为空闲，然后在没有任何 worker 运行的前提下分页把 `FAILED`→`PENDING` 改写回去。旧 writer 不读冻结标志，于是会继续往这个被重置逻辑视为独占的窗口里入队。
- **调度排序键。** `created_at` 现在是不可变的 `(created_at, id)` keyset 游标，以 UTC ISO-8601 时间戳写入。旧 writer 用其它格式打上的时间戳与之排序不一致，keyset 分页因此可能跳过或重复文档。
- **派生索引。** 在 Redis 上，status 集合与 source multimap 与文档主记录在同一个事务中维护。旧 writer 只更新主记录，会把索引留成陈旧状态——此后 strict 分页与 strict 活跃计数会静默漏掉这个文档。

推荐顺序：

1. 停止接收新文档，等待管线跑完。在已鉴权的 `/health` 上，没有任何在途工作时 `scheduling.drain_waiting_on_workers` 为 `false`、`scheduling.drain_pending_enqueues` 为 `0`。
2. 停掉共用该存储与 workspace 的**全部** worker 和实例。
3. 启动新版本。

不需要做数据迁移。启动后的第一轮 sweep 是一次 strict 全量 sweep，因此旧 writer 留在半途的文档——例如卡在 `PARSING`/`ANALYZING`/`PROCESSING` 但背后已没有 worker 的行——会被自动捡起并重新处理。如果确实无法排空（必须放弃一次运行），基于同样的原因，中途停止也是安全的；不安全的是事后又把旧版本启动回来。

**启动后请检查日志里有没有 strict 能力告警。** 五个内置 `doc_status` 后端（JSON、Redis、PostgreSQL、MongoDB、OpenSearch）都具备全部能力。第三方后端可能不具备，而每一项缺失都是**失败关闭**而非静默降级：admission 返回 503、source-conflict 端点返回 501、scan 会一直重复检查陈旧的 `FAILED` stub。启动日志会逐项列出缺失的能力及其代价，已鉴权的 `/health` 在 `capabilities` 下报告同一份信息。设 `PIPELINE_REQUIRE_STRICT_STORAGE_READS=true` 可把这些缺口变成启动失败。有界分页没有对应旋钮：分页与 typed source 解析方法是抽象方法，缺失的后端根本无法构造。

## 入门指南

### 安装

* 从 PyPI 安装

```bash
### 使用 uv 安装 LightRAG 服务器（作为工具，推荐)
uv tool install "lightrag-hku[api]"

### 或使用 pip
# python -m venv .venv
# source .venv/bin/activate  # Windows: .venv\Scripts\activate
# pip install "lightrag-hku[api]"
```

* 从源代码安装

```bash
# 克隆仓库
git clone https://github.com/HKUDS/lightrag.git

# 进入仓库目录
cd lightrag

# 一键初始化开发环境（推荐）
make dev
source .venv/bin/activate  # 激活虚拟环境 (Linux/macOS)
# Windows 系统: .venv\Scripts\activate

# make dev 会安装测试工具链以及完整的离线依赖栈
# （API、存储后端与各类 Provider 集成），并构建前端；不会生成 .env。
# 启动服务前请先运行 make env-base，或手动从 env.example 复制并配置 .env。

# 使用 uv 的等价手动步骤
# 注意: uv sync 会自动在 .venv/ 目录创建虚拟环境
uv sync --extra test --extra offline
source .venv/bin/activate  # 激活虚拟环境 (Linux/macOS)
# Windows 系统: .venv\Scripts\activate

# 或使用 pip 与虚拟环境
# python -m venv .venv
# source .venv/bin/activate  # Windows: .venv\Scripts\activate
# pip install -e ./lightrag-cli -e ".[test,offline]"

# 构建前端代码
cd lightrag_webui
bun install --frozen-lockfile
bun run build
cd ..
```

### 启动 LightRAG 服务器前的准备

LightRAG 需要同时集成 LLM（大型语言模型）和嵌入模型以有效执行文档索引和查询操作。在首次部署 LightRAG 服务器之前，必须配置 LLM 和嵌入模型的设置。

LightRAG 支持以下 LLM 后端：

* ollama
* lollms
* openai 或 openai 兼容
* openai_responses（`/v1/responses`；`openai` 的可选并列 binding）
* azure_openai
* bedrock
* gemini

LightRAG 支持以下 embedding 后端：

* lollms
* ollama
* openai 或 openai 兼容
* azure_openai
* bedrock
* jina
* gemini
* voyageai

建议使用环境变量来配置 LightRAG 服务器。项目根目录中有一个名为 `env.example` 的示例环境变量文件。请将此文件复制到启动目录并重命名为 `.env`。之后，您可以在 `.env` 文件中修改与 LLM 和嵌入模型相关的参数。需要注意的是，LightRAG 服务器每次启动时都会将 `.env` 中的环境变量加载到系统环境变量中。**LightRAG 服务器会优先使用系统环境变量中的设置**。

> 由于安装了 Python 扩展的 VS Code 可能会在集成终端中自动加载 .env 文件，请在每次修改 .env 文件后打开新的终端会话。

如果需要为实体抽取、关键词抽取、最终回答或多模态分析配置不同的 LLM/VLM，请参考 [基于角色的 LLM/VLM 配置指南](./RoleSpecificLLMConfiguration-zh.md)。

以下是 LLM 和嵌入模型的一些常见设置示例：

* OpenAI LLM + Ollama 嵌入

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

> 如果改为使用 Google Gemini, 设置 `LLM_BINDING=gemini`, 选择模型 `LLM_MODEL=gemini-flash-latest`, 并设置访问密钥 `LLM_BINDING_API_KEY` (或 `GEMINI_API_KEY`).

* Ollama LLM + Ollama 嵌入

```
LLM_BINDING=ollama
LLM_MODEL=mistral-nemo:latest
LLM_BINDING_HOST=http://localhost:11434
# LLM_BINDING_API_KEY=your_api_key
###  Ollama 服务器上下文 token 数（必须大于 MAX_TOTAL_TOKENS+2000）
OLLAMA_LLM_NUM_CTX=8192

EMBEDDING_BINDING=ollama
EMBEDDING_BINDING_HOST=http://localhost:11434
EMBEDDING_MODEL=bge-m3:latest
EMBEDDING_DIM=1024
# EMBEDDING_BINDING_API_KEY=your_api_key
```

* OpenAI LLM + VoyageAI 嵌入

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

> `DEFAULT_VOYAGEAI_ENDPOINT`（或不设置、留空 `EMBEDDING_BINDING_HOST`）表示由 VoyageAI SDK 按 key 类型选择地址：MongoDB Atlas 的 key（`al-...`）发往 `https://ai.mongodb.com/v1`，其他 key 发往 `https://api.voyageai.com/v1`。VoyageAI 不会使用 `LLM_BINDING_HOST`。只有需要经过网关或代理时才填写 URL；不要在这里保留其他服务的地址，否则请求会发到那里。

> **重要提示**：在文档索引前必须确定使用的 Embedding 模型和非对称嵌入配置，且在查询阶段必须沿用相同设置。有些存储（例如 PostgreSQL）在首次建立表时需要确定向量维度。更换 Embedding 模型、向量维度、`EMBEDDING_ASYMMETRIC`、query/document 前缀或 provider task 行为后，必须清空现有 LightRAG workspace/向量数据并重新索引源文件。

#### 非对称嵌入配置

LightRAG 默认使用对称嵌入。只有显式设置 `EMBEDDING_ASYMMETRIC=true` 时，才会开启 query/document 非对称嵌入。

- `jina`、`gemini`、`voyageai`、`bedrock`（仅 Cohere Embed 模型）等 provider task 型绑定通过 provider 参数（`task` / `task_type` / `input_type`）区分 query/document，不应配置 query/document 前缀。
- `openai`、`azure_openai`、`ollama` 等前缀型绑定必须同时配置 `EMBEDDING_QUERY_PREFIX` 和 `EMBEDDING_DOCUMENT_PREFIX`。如果某一侧明确不需要前缀，请使用 `NO_PREFIX`。
- 任何非对称嵌入配置的有效变更，都需要清空已有数据并重新索引文件。

完整校验规则和示例请参阅 [Asymmetric Embedding Configuration](./AsymmetricEmbedding.md)。

#### Embedding 分词器

`EMBEDDING_TOKEN_LIMIT` 在本地执行：LightRAG 在发送前统计每段文本的 token 数，超过上限的文本会被切分。未配置时，计数器是 OpenAI `EMBEDDING_MODEL` 对应的 tiktoken 编码，其它模型一律使用 `cl100k_base`。对很多非 OpenAI 模型来说这会少算。在拉丁文本上，`BAAI/bge-m3`、`multilingual-e5`、`jina-embeddings-v3` 的分词器统计出的 token 数约为 `cl100k_base` 的 1.3 倍（最多 1.5 倍），所以 LightRAG 认为没超限的文本，仍可能被服务端截断或拒绝。

当 Embedding 模型不是 OpenAI 模型、且文本会接近上限时，或者服务器日志报告服务端/本地 token 比值大于 1、或提示有文本存在超限风险时（见 [Custom Embedding Functions](./ProgramingWithCore.md#custom-embedding-functions) 中的用量检查），请设置 `EMBEDDING_TOKENIZER`。命令行参数 `--embedding-tokenizer` 优先于它。

| 取值 | 计数器 |
| --- | --- |
| `hf:<name>`，如 `hf:BAAI/bge-m3` | 模型的 `tokenizer.json`，位于 `$TOKENIZER_DIR/hf/<name>/tokenizer.json`。`<name>` 也可以直接指向该文件。 |
| `hf:/绝对路径` | 一个 `tokenizer.json`，或包含它的目录，按原样使用。 |
| `tiktoken:<encoding>` | tiktoken 编码，如 `tiktoken:cl100k_base`。 |
| `tiktoken-model:<model>` | tiktoken 为某个 OpenAI 模型名分配的编码，例如 Azure 部署名或代理别名无法被 tiktoken 识别时。 |

`hf:` 需要 `hf-tokenizer` extra（`pip install "lightrag-hku[hf-tokenizer]"`），`offline` extra、`make dev` 和两个 Docker 镜像都已包含。只需要 `tokenizer.json`，不需要模型权重、`transformers` 或 `torch`。服务器运行时不会下载分词器。

**`BAAI/bge-m3` 已内置。** 两个 Docker 镜像都自带它的 `tokenizer.json`（固定版本，构建时校验 SHA-256），所以在容器里设置 `EMBEDDING_TOKENIZER=hf:BAAI/bge-m3` 即可使用，无需其它准备。XLM-R 系列模型（`multilingual-e5`、`jina-embeddings-v3`、`snowflake-arctic-embed-l-v2.0` 等）用它计数，误差不超过 1 个 token。从源码运行时，先把固定版本的文件下载到 `TOKENIZER_DIR`：

```bash
lightrag-download-cache --hf-tokenizers      # -> ./tokenizers/hf/BAAI/bge-m3/tokenizer.json
```

请在服务器的运行目录下执行：它和服务器一样从环境变量或 `.env` 读取 `TOKENIZER_DIR`（`--tokenizer-dir` 优先），并支持用 `HF_ENDPOINT` 指定镜像站。**其它模型**需要自行下载 `tokenizer.json`，版本要与服务端部署的模型一致：

```bash
mkdir -p tokenizers/hf/mixedbread-ai/mxbai-embed-large-v1
hf download mixedbread-ai/mxbai-embed-large-v1 tokenizer.json \
  --local-dir tokenizers/hf/mixedbread-ai/mxbai-embed-large-v1
# 或者不安装 huggingface_hub：
curl -L -o tokenizers/hf/mixedbread-ai/mxbai-embed-large-v1/tokenizer.json \
  https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1/resolve/main/tokenizer.json
```

然后设置 `EMBEDDING_TOKENIZER=hf:mixedbread-ai/mxbai-embed-large-v1`。

- 相对名称在 `TOKENIZER_DIR`（默认 `./tokenizers`）下解析，不会相对当前工作目录解析。每种分词器各有一个子目录（目前只有 `hf/`）。
- 文件在启动时加载一次。文件缺失或无法读取时服务器会停止启动，报错中给出 spec 和尝试读取的路径。启动日志会写明实际使用的计数器：`Tokenizers: content=...; embedding limit counter=... (selected by: ...)`。
- 与 Embedding 模型不同，分词器随时可以设置、更换或移除。它只决定文本如何按上限计数和切分，已存储的向量依然有效，不需要重建。分块大小、存储的分块 `tokens` 和 LLM 上下文预算仍使用内容分词器。
- Docker 部署，包括挂载镜像未自带的分词器，见 [Embedding tokenizer files](./DockerDeployment.md#embedding-tokenizer-files)。

#### Embedding 限流与额度

向量在文档提交时才嵌入，而不是在抽取过程中：一次提交会一起嵌入该文档的 chunk、实体和关系，以及此时其他并行处理中的文档（`MAX_PARALLEL_INSERT`）已合并的内容。提交遇到服务商限流时，LightRAG 会保留已成功的批次并等待：

- `openai`、`azure_openai`、`jina`、`zhipu`、`gemini`、`voyageai`、`bedrock` 和 `ollama` binding 对每个被限流（429）的请求最多等待 `EMBEDDING_TIMEOUT` 秒，并在服务商提供时遵循 `Retry-After`（`gemini` 为 `RetryInfo` 的延迟；`bedrock` 和 `ollama` 不提供，按 4、8、16、32 秒、之后每次 60 秒退避）。若 `Retry-After` 要求的等待超过该请求剩余的时间，请求会立即失败；
- 若提交仍被限流，流水线会在 15 秒、30 秒、60 秒后各重新提交一次，每次只嵌入尚缺的部分。

因此一次提交有一个时间窗口 **W** 来完成嵌入：

- 在上述 binding 上，**W ≈ 4 × `EMBEDDING_TIMEOUT` + 105 秒**，前提是 `EMBEDDING_TIMEOUT` 不小于服务商发出的最长 `Retry-After`。按分钟计的额度可能要求等待 60 秒，这时请把 `EMBEDDING_TIMEOUT` 设为 60 或更大。
- 其他情况下 **W ≈ 2 分钟**：其他 binding 对 429 只做短暂重试；上述 binding 在 `Retry-After` 超过 `EMBEDDING_TIMEOUT`（包括默认值 30）时也是如此。这时只剩流水线的重新提交。

若一次提交所需额度超过服务商在 W 内给出的额度，整批文档都会失败，重试这些文档时这次提交又从头开始。请按**最大的文档**估算额度：

```
向量数 ≈ 44 × 最大文档的 chunk 数
每分钟最低条数 ≈ 向量数 / (W / 60)
每分钟最低 token 数 ≈ 3,000 × chunk 数 / (W / 60)
```

这两个比例在一个中英文混合语料上测得，使用默认 `CHUNK_SIZE`（1200）：每个 chunk 约 17 个实体、26 条关系，连同实体和关系文本约 2,600 个 token（`cl100k_base`），上面取整为 3,000。它们取决于内容和抽取所用的 LLM，请用自己的数据核对（文档列表会显示每个文档的 chunk 数）。多个大文档可能同时完成时，再乘以 `MAX_PARALLEL_INSERT`。

单个文档所需的每分钟最低条数：

| 最大文档 | W ≈ 2 分钟 | `EMBEDDING_TIMEOUT=60` | `EMBEDDING_TIMEOUT=300` | `EMBEDDING_TIMEOUT=600` |
|---|---|---|---|---|
| 10 个 chunk（约 440 个向量） | 220 | 77 | 21 | 11 |
| 30 个 chunk（约 1,300 个向量） | 660 | 230 | 61 | 32 |
| 100 个 chunk（约 4,400 个向量） | 2,200 | 766 | 203 | 106 |

- **无论窗口多长，每个请求本身也必须放得进额度**：`EMBEDDING_BATCH_NUM` 不能超过每分钟条数额度，`EMBEDDING_BATCH_NUM` 乘以最大单条输入的 token 数不能超过每分钟 token 额度。一个 chunk 约为 `CHUNK_SIZE` 个 token，但合并后的实体或关系描述可能更长，最多到 `EMBEDDING_TOKEN_LIMIT`，因此 `EMBEDDING_BATCH_NUM × EMBEDDING_TOKEN_LIMIT` 是始终成立的上限。否则请调低 `EMBEDDING_BATCH_NUM`，不然该请求每次都会被限流。
- 额度低于上表时，**调大 `EMBEDDING_TIMEOUT`**，直到 `4 × EMBEDDING_TIMEOUT + 105` 不小于 `60 × 向量数 / 额度` 秒。这也会让被限流的查询嵌入在失败前等待同样长的时间。
- 除了上述单个请求的限制，调低 `EMBEDDING_FUNC_MAX_ASYNC` 或 `EMBEDDING_BATCH_NUM` **不会**增加容量：它只是把同样的请求分散开，减少同时被限流的请求数。
- 若服务商按请求数而不是条数限流，对一个请求发送一整批的 binding，每次提交需要的请求数为 `向量数 / EMBEDDING_BATCH_NUM`。Bedrock Titan 模型每个请求只接受一条文本，因此每次提交需要 `向量数` 个请求。

### 使用 Setup 工具创建 .env 文件

除了手动编辑 `env.example` 之外，您还可以使用交互式向导生成配置好的 `.env`，并在需要时生成 `docker-compose.final.yml`：

```bash
make env-base           # 必跑第一步：配置 LLM、Embedding、Reranker
make env-storage        # 可选：配置存储后端和数据库服务
make env-server         # 可选：配置服务端口、鉴权和 SSL
make env-security-check # 可选：审计当前 .env 中的安全风险
```

每个目标的详细说明请参阅 [docs/InteractiveSetup.md](./InteractiveSetup.md)。
这些 setup 向导只负责更新配置；如需在部署前审计当前 `.env` 的安全风险，请额外运行
`make env-security-check`。

### 启动 LightRAG 服务器

LightRAG 服务器支持两种运行模式：
* 简单高效的 Uvicorn 模式

```
lightrag-server
```
* 多进程 Gunicorn + Uvicorn 模式（生产模式，不支持 Windows 环境）

```
lightrag-gunicorn --workers 4
```

启动LightRAG的时候，当前工作目录必须含有`.env`配置文件。**要求将.env文件置于启动目录中是经过特意设计的**。 这样做的目的是支持用户同时启动多个LightRAG实例，并为不同实例配置不同的.env文件。**修改.env文件后，您需要重新打开终端以使新设置生效**。 这是因为每次启动时，LightRAG Server会将.env文件中的环境变量加载至系统环境变量，且系统环境变量的设置具有更高优先级。

启动时可以通过命令行参数覆盖`.env`文件中的配置。常用的命令行参数包括：

- `--host`：服务器监听地址（默认：0.0.0.0）
- `--port`：服务器监听端口（默认：9621）
- `--timeout`：Gunicorn worker 超时的基准秒数，实际 worker 超时为该值 + 30（默认：150）。`lightrag-server` 不使用；LLM 请求超时由 `LLM_TIMEOUT` 控制
- `--log-level`：日志级别（默认：INFO）
- `--working-dir`：数据库持久化目录（默认：./rag_storage）
- `--input-dir`：上传文件存放目录（默认：./inputs）
- `--workspace`: 工作空间名称，用于逻辑上隔离多个LightRAG实例之间的数据（默认：空）。以 `$` 开头的名称为系统保留，规范化前即拒绝使用。
- `--api-prefix`：对浏览器暴露的反向代理路径前缀，也可通过 `LIGHTRAG_API_PREFIX` 配置
- `--rerank-binding`：Rerank provider（`null`、`cohere`、`jina` 或 `aliyun`）

### 路径前缀和多站点 WebUI

当一台主机通过反向代理承载多个 LightRAG 实例时，请设置 `LIGHTRAG_API_PREFIX` 或 `--api-prefix`。两种转发方式都可用：代理既可以在转发给后端之前剥离站点前缀，也可以原样转发。

```bash
LIGHTRAG_API_PREFIX=/site01
lightrag-server --port 9621
```

后端会把该值作为 FastAPI 的 `root_path`，并把同一个运行时前缀注入 WebUI。WebUI 在服务端内部始终挂载到 `/webui`，因此同一份前端构建产物可以服务任意前缀。完整的 Nginx、Docker 和 Kubernetes 示例请参阅 [Single-Server Multi-Site Deployment](./MultiSiteDeployment.md)。

### `/workspace` 查询入口

除 `/webui` 后台管理界面外，服务端还挂载第二个入口 `/workspace`：面向日常查询用户的纯问答界面。它只提供聊天界面（无文档管理、无知识图谱、无查询参数侧栏、无 API 文档入口），并针对移动端优化。未登录访问 `/workspace` 先看到可定制的欢迎页；`/webui` 保持直接显示登录页。两个入口来自同一次前端构建（`index.html` + `workspace.html`），都支持 `LIGHTRAG_API_PREFIX`。

- `LIGHTRAG_DEFAULT_UI` / `--default-ui`（默认 `webui`，可选 `workspace`）只控制一件事：根路径 `/` 跳转到哪个入口。两个入口始终都会挂载；非法值会导致启动失败。
- `/workspace` 的查询参数**只继承、不可编辑**：每次查询使用同一浏览器中 `/webui` 保存的 `querySettings`（未保存时使用前端默认值）。**这是按浏览器的本地状态，不是服务端全局策略**——两个入口共享同一个浏览器的本地存储，因此最终用户在自己的设备上打开 `/workspace` 时用到的是前端默认值，而不是管理员在别处保存的参数。浏览器按**源**（origin）隔离该存储，而存储键尚未按 `LIGHTRAG_API_PREFIX` 分区，所以部署在同一主机上的多个站点之间也共享这些参数——参见 [MultiSiteDeployment.md](./MultiSiteDeployment.md)。**因此在同一浏览器内，后台保存的查询 `mode` 同时决定查询入口的行为**——包括 `bypass`（跳过检索、携带最近 3 轮对话直接询问 LLM）。唯二例外是调试开关 `only_need_context` / `only_need_prompt`：`/workspace` 始终以 `false` 提交，管理员调试后忘记关闭也不会让查询用户拿到原始上下文而非答案。
- 两个入口的查询历史相互独立：管理员的调试对话不会出现在查询入口（也不会作为其 `bypass` 上下文发送），反之亦然。
- `UI_TEMPLATES_DIR` 指向可选的只读多语言 UI Bundle，可在不重建前端的情况下替换欢迎页文案、查询空白态文案和品牌 Logo，并可为登录页添加定制文案、协议同意勾选框与版权声明——完整说明参见 [UserDefinedUI-zh.md](./UserDefinedUI-zh.md)，可直接复制的示例包见 `docs/ui_templates_example/`。未设置即使用前端内置品牌内容；指向的目录中还没有 `manifest.json` 时同样如此（即仓库自带 compose 文件的「挂载点尚未填充」状态，启动时记录一条写明该目录的警告）。一旦目录中存在 `manifest.json`，Bundle 非法就会导致启动失败。修改内容需重启；文案以 `no-store` 提供、Logo 通过内容哈希的 immutable URL 提供，无需手动清缓存。 若某个 locale 同时声明了 `login`（登录页定制文案）与 `agreements`（把《用户隐私协议》和《模型服务协议》合并在一起的单份文档），则该 locale 启用登录页协议同意勾选框：登录页显示「同意《用户隐私协议》和《模型服务协议》」，其中的唯一链接弹窗展示该文档，未勾选则不允许登录。仅声明其中一项时该功能不启用；声明了但内容为空的文件会导致启动失败。该门禁仅覆盖账号密码登录：未配置 `AUTH_ACCOUNTS` 的免登录部署会以 guest 身份直接放行，不受门禁约束——没有认证就没有可被约束的用户身份，若必须要求接受协议，请配置 `AUTH_ACCOUNTS`。 Bundle 的语言集合与 WebUI 自身的界面语言（`en`、`zh`、`zh-TW`、`fr`、`ar`、`ru`、`ja`、`de`、`uk`、`ko`、`vi`）相互独立：Bundle 可声明任意合法 BCP 47 locale，但界面语言之外的 locale，其内容虽能正确渲染，周围的按钮与设置仍停留在访问者解析出的 UI 语言上；启动时会记录一条警告列出这些 locale。
- `ENABLE_AI_CONTENT_NOTICE=true` 会在**两个查询界面**（`/workspace` 与 `/webui` 的检索面板）中，在每条回答底部的响应时间行末尾追加 AI 生成内容提示（不独占一行），文案随界面语言变化（中文为“由AI生成、请注意鉴别”）。默认关闭。该提示只是界面元素：不会写入 `/query` 响应、不会进入复制的消息文本，也不会存入聊天历史。开关通过 `/auth-status`、`/login` 与 `/health` 的 `ai_content_notice_enabled` 字段下发，两个入口在启动时读取。只有确实由 LLM 生成的文本才会被标注：`/query` 与 `/query/stream` 逐条响应返回 `llm_generated`，无检索上下文时的固定回复以及 `only_need_context` / `only_need_prompt` 调试输出均为 false。
- `/health` 分别报告 `webui_available` 与 `workspace_available`；旧构建产物缺少 `workspace.html` 时 `/webui` 完整可用，`/workspace` 返回固定 JSON 提示（绝不重定向到 API 文档）。

对查询用户隐藏后台界面是 UX 分流，**不是**安全边界：所有接口的授权仍由服务端强制执行。

> **`WHITELIST_PATHS` 不带前缀书写。** 它的条目是内部路由路径，与路由声明时完全一致。匹配前会先剥离挂载前缀，两种转发方式下都是如此。因此在 `LIGHTRAG_API_PREFIX=/site01` 下，出厂默认的 `WHITELIST_PATHS=/health,/api/*` 本身就是正确的，会豁免浏览器所见的 `/site01/health`。若按浏览器可见形式书写（`WHITELIST_PATHS=/site01/health`），则匹配不到任何路径，反而会让这些路径要求认证。

### 使用 Docker 启动 LightRAG 服务器

使用 Docker Compose 是部署和运行 LightRAG Server 最便捷的方式。

- 创建一个项目目录。
- 将 LightRAG 仓库中的 `docker-compose.yml` 文件复制到您的项目目录中。
- 准备 `.env` 文件：复制示例文件 [`env.example`](../env.example) 创建自定义的 `.env` 文件，并根据您的具体需求配置 LLM 和嵌入参数。
- 通过以下命令启动 LightRAG 服务器：

```shell
docker compose up
# 如果希望启动后让程序退到后台运行，需要在命令的最后添加 -d 参数
```

> 可以通过以下链接获取官方的docker compose文件：[docker-compose.yml]( https://raw.githubusercontent.com/HKUDS/LightRAG/refs/heads/main/docker-compose.yml) 。如需获取LightRAG的历史版本镜像，可以访问以下链接: [LightRAG Docker Images]( https://github.com/HKUDS/LightRAG/pkgs/container/lightrag). 如需获取更多关于docker部署的信息，请参阅 [DockerDeployment.md](./DockerDeployment.md).

### 渐进式配置示例

如果您是 LightRAG 新用户，建议从最小可运行配置开始，确认上一阶段正常后再逐步开启更多能力：

1. 使用托管 LLM 和 Embedding 模型完成最小 Docker 启动
2. 增加 Reranking 以提升查询质量
3. 使用 MinerU 官方 API 和视觉模型开启多模态解析
4. 迁移到 GPU 加速、Docker 托管数据库的准生产部署

完整的 `env.example` 仍然是配置项总参考，并且会被 `make env-*` setup 向导使用。下面的片段只展示每一步最关键的配置。

#### 1. 最小 Docker 启动

如果您只想先把 WebUI 和 API 跑起来，并暂时不引入外部数据库、解析服务或本地模型服务，可以在 `docker-compose.yml` 旁边创建如下最小 `.env`：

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
# 分块后若单个 chunk 仍超过 EMBEDDING_TOKEN_LIMIT，embedding 硬回退切分时
# 从上一片内容尾部借用的重叠 token 数。独立于 CHUNK_OVERLAP_SIZE。
# 默认 100；0 表示禁用该回退的重叠。
# EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE=100

############################
### Data storage selection
############################
LIGHTRAG_KV_STORAGE=JsonKVStorage
LIGHTRAG_DOC_STATUS_STORAGE=JsonDocStatusStorage
LIGHTRAG_GRAPH_STORAGE=NetworkXStorage
LIGHTRAG_VECTOR_STORAGE=NanoVectorDBStorage
```

如有需要，请将模型 ID 替换为您自己的 provider 账号可用的模型。上传文档前，先启动并验证服务：

```bash
docker compose up -d
curl http://localhost:9621/health
```

然后打开 WebUI：`http://localhost:9621/webui`，上传一个小型文本或 DOCX 文件，等待索引完成后使用 `hybrid` 或 `mix` 模式查询。

#### 2. 增加 Reranking

Reranking 是查询阶段能力。启用、关闭或更换 reranker 通常不需要重新索引已有文档。

使用 Cohere 官方托管 rerank 服务：

```bash
RERANK_BINDING=cohere
RERANK_MODEL=rerank-v3.5
RERANK_BINDING_HOST=https://api.cohere.com/v2/rerank
RERANK_BINDING_API_KEY=your_cohere_api_key
```

使用本地 vLLM 部署、并暴露 Cohere-compatible API 的 reranker：

```bash
RERANK_BINDING=cohere
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_BINDING_HOST=http://localhost:8000/rerank
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

如果 LightRAG 自身运行在 Docker 容器中，而 reranker 运行在宿主机，请使用 `host.docker.internal` 等容器可访问地址，不要直接使用 `localhost`。如果 reranker 由 setup 向导生成，向导会自动把 Compose 内部服务地址注入到 `docker-compose.final.yml`。

#### 3. 使用 MinerU 官方 API 开启多模态解析

建议在基础文档流程已经正常后再开启该能力。使用 MinerU 官方 API 可以避免本地部署解析服务，但必须在 LightRAG 服务器启动前配置 `MINERU_API_TOKEN`。VLM 角色也必须使用支持图片输入的 provider/model。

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

该路由会对支持的 DOCX、Markdown 和 textpack 文件使用内置 `native` 解析器，对 PDF、图片等其他 MinerU 支持的文件使用 MinerU，最后回退到 `legacy`。解析器产出对应 sidecar 时，`i`、`t`、`e` 分别启用图片、表格和公式分析；图片分析使用 VLM，表格和公式使用 `EXTRACT` role。

使用 official 模式时，Docker 不需要访问宿主机上的 MinerU 回环地址；容器只需要能够访问 `MINERU_OFFICIAL_ENDPOINT`。

#### 4. GPU All-In-One 风格部署

对于本地 GPU 加速部署，建议使用 setup 向导生成 `.env` 和 `docker-compose.final.yml`，不要手写每个服务块：

```bash
make env-base
```

推荐选择：

- 主 LLM 使用托管 provider 或 OpenAI-compatible provider。
- 对 `Run embedding model locally via Docker (vLLM)?` 回答 `yes`。
- Embedding device 选择 `cuda`。
- 启用 reranking，对 `Run rerank service locally via Docker?` 回答 `yes`，rerank device 选择 `cuda`。

然后配置存储：

```bash
make env-storage
```

推荐存储选择：

- `LIGHTRAG_KV_STORAGE=PGKVStorage`
- `LIGHTRAG_DOC_STATUS_STORAGE=PGDocStatusStorage`
- `LIGHTRAG_VECTOR_STORAGE=MilvusVectorDBStorage`
- `LIGHTRAG_GRAPH_STORAGE=MemgraphStorage`
- PostgreSQL、Milvus 和 Memgraph 均选择本地 Docker 运行。
- 如果主机具备 NVIDIA GPU 支持且已安装 NVIDIA Container Toolkit，Milvus device 可选择 `cuda`。

最后配置服务端对外设置并验证：

```bash
make env-server
make env-validate
make env-security-check
docker compose -f docker-compose.final.yml up -d
```

对外暴露前，请在 `make env-server` 中配置认证、API key 和 SSL。生成的 `.env` 会保持宿主机可用；容器专用服务名和 Docker 专用覆盖项会写入 `docker-compose.final.yml`。

处理生产数据前请注意：

- 首次上传前确定 Embedding 模型、向量维度和非对称嵌入设置。之后修改这些配置需要清空对应 workspace/向量数据并重新索引文档。
- 首次上传前确定存储后端。当前不支持在不同存储实现之间直接迁移，但有以下例外：已抽取的图可以从 `PGGraphStorage` 迁移到 `PGTableGraphStorage`，或在 `NetworkXStorage` 与 `Neo4JStorage` 之间迁移，而无需重新索引 —— 参见下文*在图存储后端之间迁移图数据*。单个工作空间的 KV 与文档状态数据可以从 `JsonKVStorage` / `JsonDocStatusStorage` 迁移到 `PGKVStorage` / `PGDocStatusStorage` —— 参见 [README_MIGRATE_KV_STORAGE.md](../lightrag/tools/README_MIGRATE_KV_STORAGE.md)。
- 修改 `LIGHTRAG_PARSER` 只影响新上传文件。如需让已有文档使用新的解析路由，请删除后重新上传。

### Nginx 反向代理配置

在 LightRAG 服务器前使用 Nginx 作为反向代理时，需要为 `/documents/upload` 端点配置 `client_max_body_size` 以处理大文件上传。如果不进行此配置，Nginx 将拒绝大于 1MB（默认限制）的文件，并在请求到达 LightRAG 之前返回 `413 Request Entity Too Large` 错误。

**推荐配置：**

```nginx
server {
    listen 80;
    server_name your-domain.com;

    # 全局默认：8MB 用于 LLM 长上下文查询
    client_max_body_size 8M;

    # 上传端点：100MB 用于大文件上传
    location /documents/upload {
        client_max_body_size 100M;

        proxy_pass http://localhost:9621;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 大文件上传需要更长超时时间
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }

    # 流式端点：LLM 响应流式传输
    location ~ ^/(query/stream|api/chat|api/generate) {
        gzip off;  # 禁用流式响应的压缩

        proxy_pass http://localhost:9621;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # LLM 生成需要较长超时
        proxy_read_timeout 300s;
    }

    # 其他端点
    location / {
        proxy_pass http://localhost:9621;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

**关键要点：**

1. **全局限制（8MB）**：足以处理具有长对话历史和上下文的 LLM 查询（128K tokens ≈ 512KB + JSON 开销）。
2. **上传端点（100MB）**：必须匹配或超过 `.env` 文件中的 `MAX_UPLOAD_SIZE`。默认 `MAX_UPLOAD_SIZE` 为 100MB。
3. **流式端点**：为流式端点禁用 gzip 压缩（`gzip off`）以确保实时响应传输。LightRAG 自动设置 `X-Accel-Buffering: no` 头以禁用响应缓冲。
4. **超时设置**：大文件上传和 LLM 生成需要更长的超时时间；相应调整 `proxy_read_timeout` 和 `proxy_send_timeout`。
5. **大小验证层**：
   - Nginx 首先验证 `Content-Length` 头
   - LightRAG 在上传过程中执行流式验证
   - 在两层设置适当的限制可确保更好的错误消息和安全性
6. **服务端请求限制**（见 `env.example`）：
   - `MAX_REQUEST_BODY_BYTES` 限制**所有路由**的原始请求体字节数，在 ASGI 流式接收过程中累加。与 `MAX_UPLOAD_SIZE`（multipart 解析后限制单个文件）不同，它也能拦住谎报或不报 `Content-Length` 的请求体，在整个 body 读完之前就返回 **413**。由于不同路由合理的请求体大小相差数量级，该上限是分档的：

     | 路由 | 上限 |
     |---|---|
     | 普通路由（`/query`、`/api/chat` 等） | `MAX_REQUEST_BODY_BYTES`，默认 **1 MiB** |
     | `/documents/text`、`/documents/texts` | 未设置 `MAX_REQUEST_BODY_BYTES` 时为内置 **50 MiB** |
     | `/documents/upload` | `MAX_UPLOAD_SIZE` + 1 MiB multipart 开销 |

     把 `MAX_REQUEST_BODY_BYTES` 设为任意正值时，该值将统一作用于除上传外的所有路由（含摄取路由）——即使该值恰好等于 1 MiB 默认值也是如此，这正是分档出现之前该配置项的行为。设为 `0` 则关闭全部上限（含派生的上传上限），启动时会给出告警。
   - **输入字段上限**作用于 `/query*`、`/api/chat`、`/api/generate` 的模型侧字段：单个 query/prompt 64 KiB、单条消息 32 KiB、每请求模型侧文本合计 128 KiB、最多 128 条消息，以及 `top_k` / `chunk_top_k`（1000）与 `max_*_tokens`（1,000,000）的上界。这些上限刻意不做成配置项——一个用来阻止未认证调用者决定服务端 CPU 开销的限制，如果可以被配错，就等于没有。`/query*` 超限返回 **422**（FastAPI 原生校验响应），`/api/*` 返回 **413**。
   - **查询不得为空**：去除首尾空白后为空的查询在所有路径上都会被拒绝，包括 `bypass`、Open WebUI 元数据任务和 `/api/generate`。豁免下面的最小长度并不等于可以不带提示词。
   - **RAG 查询最小长度**：去除首尾空白后，检索模式要求查询的英文等效长度至少为 3。每个中日韩字符按 2 计算，其他 Unicode 字符按 1 计算。该规则适用于核心查询 API、`/query*` 和 `/api/chat` 的 RAG 分支；`bypass`、直接转发给 LLM 的 Open WebUI 元数据任务以及 `/api/generate` 仅豁免最小长度这一条。`/query` 与 `/query/stream` 返回 **422**，`/query/data` 返回 **400**，`/api/*` 返回 **400**。
   - `MAX_TEXTS_PER_REQUEST` 限制单个 `/documents/texts` 请求可携带的文本数量，在任何逐条存储查询之前就返回 **413**。它限制的是单个请求的扇出，因此与下面的容量上限不同，**不是**"稍后重试"类条件：超限的批次无论等多久都不会被接受，必须拆分。
   - `MAX_DOCUMENT_TEXT_BYTES`（默认 5 MiB，`0` 关闭）按 UTF-8 字节数限制单篇文档解析后的文本。文档以整篇为单位处理，因此它限制了单篇文档能占用的内存。`/documents/text` 和 `/documents/texts` 对超限文本返回 **413**；其他路径（上传、扫描、`ainsert`）会在分块前把文档标记为 `FAILED`，错误信息中写明实际大小。它限制的是文本而非文件大小：图片很多的大 PDF 解析出的文本往往很少。
   - `MAX_PENDING_DOCUMENTS` 限制可同时处于活跃状态（`PENDING`/`PARSING`/`ANALYZING`/`PROCESSING`）或被在飞请求预留的文档数。超容量时返回 **429**,带 `Retry-After` 头,detail 里给出当前数量、本次请求数量与容量——且**在 body 传输之前**就拒绝。`/documents/scan` 与人工重试按设计突破该上限;它们产生的文档会让普通上传排队等待。

7. **代理后的客户端 IP**：uvicorn（包括 `lightrag-gunicorn` 的 worker）只在请求来自 `FORWARDED_ALLOW_IPS` 中的地址时才从 `X-Forwarded-For` 读取客户端 IP（默认 `127.0.0.1,::1`），因此 Nginx 与 LightRAG 直接运行在同一主机上时，上面的配置可直接使用。代理运行在其他主机上，或 LightRAG 运行在容器中时，请在 `.env` 中将 `FORWARDED_ALLOW_IPS` 设置为 LightRAG 看到的代理地址。该值是以逗号分隔的地址和 CIDR 网段列表；它会替换默认值，如仍需信任 `127.0.0.1,::1`，请一并写上；不是合法地址或网段的条目会被静默忽略，不会报错。否则所有请求都会显示为来自代理，而按客户端 IP 和用户名统计失败次数的 `/login` 限流器会让所有客户端共用同一个用户名桶。
   - 端口可以绕过代理直接访问时，切勿设置为 `*`：此时 uvicorn 会采用 `X-Forwarded-For` 最左侧的条目，而该条目由客户端填写，任何客户端都能自选 IP。
   - `docker-compose.yml` 将端口发布在 `${HOST:-0.0.0.0}` 上。由同一台机器上的代理转发到容器时，请在 `.env` 中设置 `HOST=127.0.0.1`，使端口只能经由代理访问；容器内部仍监听 `0.0.0.0`。此时代理的连接在容器看来来自 compose 网络的网关，而不是 `127.0.0.1`，因此还需将 `FORWARDED_ALLOW_IPS` 设置为该网络的子网，可通过 `docker network inspect <project>_default` 查看。

### 离线部署

官方的 LightRAG Docker 镜像完全兼容离线或隔离网络环境。如需搭建自己的离线部署环境，请参考 [离线部署指南](./OfflineDeployment.md)。

### 启动多个 LightRAG 实例

有两种方式可以启动多个LightRAG实例。第一种方式是为每个实例配置一个完全独立的工作环境。此时需要为每个实例创建一个独立的工作目录，然后在这个工作目录上放置一个当前实例专用的`.env`配置文件。不同实例的配置文件中的服务器监听端口不能重复，然后在工作目录上执行 lightrag-server 启动服务即可。

第二种方式是所有实例共享一套相同的`.env`配置文件，然后通过命令行参数来为每个实例指定不同的服务器监听端口和工作空间。你可以在同一个工作目录中通过不同的命令行参数启动多个LightRAG实例。例如：

```
# 启动实例1
lightrag-server --port 9621 --workspace space1

# 启动实例2
lightrag-server --port 9622 --workspace space2
```

工作空间的作用是实现不同实例之间的数据隔离。因此不同实例之间的`workspace`参数必须不同，否则会导致数据混乱，数据将会被破坏。

通过 Docker Compose 启动多个 LightRAG 实例时，只需在 `docker-compose.yml` 中为每个容器指定不同的 `WORKSPACE` 和 `PORT` 环境变量即可。即使所有实例共享同一个 `.env` 文件，Compose 中定义的容器环境变量也会优先覆盖 `.env` 文件中的同名设置，从而确保每个实例拥有独立的配置。

### LightRAG 实例间的数据隔离

每个实例配置一个独立的工作目录和专用`.env`配置文件通常能够保证内存数据库中的本地持久化文件保存在各自的工作目录，实现数据的相互隔离。LightRAG默认存储全部都是内存数据库，通过这种方式进行数据隔离是没有问题的。但是如果使用的是外部数据库，如果不同实例访问的是同一个数据库实例，就需要通过配置工作空间来实现数据隔离，否则不同实例的数据将会出现冲突并被破坏。

命令行的 workspace 参数和`.env`文件中的环境变量`WORKSPACE` 都可以用于指定当前实例的工作空间名字，命令行参数的优先级别更高。下面是不同类型的存储实现工作空间的方式：

- **对于本地基于文件的数据库，数据隔离通过工作空间子目录实现：** JsonKVStorage, JsonDocStatusStorage, NetworkXStorage, NanoVectorDBStorage, FaissVectorDBStorage。
- **对于将数据存储在集合（collection）中的数据库，通过在集合名称前添加工作空间前缀来实现：** RedisKVStorage, RedisDocStatusStorage, MilvusVectorDBStorage, MongoKVStorage, MongoDocStatusStorage, MongoVectorDBStorage, MongoGraphStorage, PGGraphStorage。
- **对于 Qdrant 向量数据库，通过基于 payload 的分区实现数据隔离（Qdrant 推荐的多租户方式）：** `QdrantVectorDBStorage` 使用共享 collection 和 payload 过滤，从而支持不限数量的 workspace。
- **对于关系型数据库，数据隔离通过向表中添加 `workspace` 字段进行数据的逻辑隔离：** PGKVStorage, PGVectorStorage, PGDocStatusStorage。
- **对于图数据库，通过 label 实现数据的逻辑隔离：** `Neo4JStorage`、`MemgraphStorage`
- **对于 OpenSearch，通过索引名称前缀实现数据隔离：** `OpenSearchKVStorage`、`OpenSearchDocStatusStorage`、`OpenSearchGraphStorage`、`OpenSearchVectorDBStorage`

为了保持对遗留数据的兼容，在未配置工作空间时PostgreSQL的默认工作空间为`default`，Neo4j的默认工作空间为`base`。对于所有的外部存储，系统都提供了专用的工作空间环境变量，用于覆盖公共的 `WORKSPACE`环境变量配置。这些适用于指定存储类型的工作空间环境变量为：`REDIS_WORKSPACE`, `MILVUS_WORKSPACE`, `QDRANT_WORKSPACE`, `MONGODB_WORKSPACE`, `POSTGRES_WORKSPACE`, `NEO4J_WORKSPACE`, `MEMGRAPH_WORKSPACE`, `OPENSEARCH_WORKSPACE`。

### Gunicorn + Uvicorn 的多工作进程

LightRAG 服务器可以在 `Gunicorn + Uvicorn` 预加载模式下运行。Gunicorn 的多工作进程（多进程）功能可以防止文档索引任务阻塞 RAG 查询。CPU 密集型文档提取工具应作为外置服务部署，避免阻塞 API 进程。

虽然 LightRAG 服务器使用一个工作进程来处理文档索引流程，但通过 Uvicorn 的异步任务支持，可以并行处理多个文件。文档索引速度的瓶颈主要在于 LLM。如果您的 LLM 支持高并发，您可以通过增加 LLM 的并发级别来加速文档索引。以下是几个与并发处理相关的环境变量及其默认值：

```
### 工作进程数，数字不大于 (2 x 核心数) + 1
WORKERS=2
### 一批中并行处理的文件数
MAX_PARALLEL_INSERT=3
### 基础 LLM 并发与单文档 chunk 抽取 task 上限
### （MAX_ASYNC 作为兼容旧名仍可用）
MAX_ASYNC_LLM=4
```

在 macOS 上，Gunicorn 多工作进程模式还要求 Objective-C fork safety 覆盖变量必须在 Python 进程启动前就存在。不要依赖 `.env` 设置这个变量； `.env` 会在 Python 启动后才加载，对 Objective-C 运行时来说已经太晚：

```shell
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
lightrag-gunicorn --workers 2
```

### 将 LightRAG 安装为 Linux 服务

从示例文件 `lightrag.service.example` 创建您的服务文件 `lightrag.service`。修改服务文件中的服务启动定义：

```text
# Set environment to your Python virtual environment
Environment="PATH=/home/netman/lightrag-xyj/venv/bin"
WorkingDirectory=/home/netman/lightrag-xyj
# ExecStart=/home/netman/lightrag-xyj/venv/bin/lightrag-server
ExecStart=/home/netman/lightrag-xyj/venv/bin/lightrag-gunicorn
```

> ExecStart命令必须是 lightrag-gunicorn 或 lightrag-server 中的一个，不能使用其它脚本包裹它们。因为停止服务必须要求主进程必须是这两个进程。

安装 LightRAG 服务。如果您的系统是 Ubuntu，以下命令将生效：

```shell
sudo cp lightrag.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start lightrag.service
sudo systemctl status lightrag.service
sudo systemctl enable lightrag.service
```

## Ollama 模拟

我们为 LightRAG 提供了 Ollama 兼容接口，旨在将 LightRAG 模拟为 Ollama 聊天模型。这使得支持 Ollama 的 AI 聊天前端（如 Open WebUI）可以轻松访问 LightRAG。

### 将 Open WebUI 连接到 LightRAG

启动 lightrag-server 后，您可以在 Open WebUI 管理面板中添加 Ollama 类型的连接。然后，一个名为 `lightrag:latest` 的模型将出现在 Open WebUI 的模型管理界面中。用户随后可以通过聊天界面向 LightRAG 发送查询。对于这种用例，最好将 LightRAG 安装为服务。如果设置了 `LIGHTRAG_API_KEY`，请在该连接中填入这个 key 作为 API 密钥：此时 Ollama 端点要求该 key，客户端会以 `Authorization: Bearer <key>` 发送。

Open WebUI 使用 LLM 来执行会话标题和会话关键词生成任务。因此，Ollama 聊天补全 API 会检测并将 OpenWebUI 会话相关请求直接转发给底层 LLM。Open WebUI 的截图：

![image-20250323194750379](./LightRAG-API-Server.assets/image-20250323194750379.png)

### 在聊天中选择查询模式

如果您从 LightRAG 的 Ollama 接口发送消息（查询），默认查询模式是 `mix`。您可以通过发送带有查询前缀的消息来选择查询模式。

查询字符串中的查询前缀可以决定使用哪种 LightRAG 查询模式来生成响应。支持的前缀包括：

去除模式前缀后，RAG 查询的英文等效长度必须至少为 3；每个中日韩字符按 2 计算。直接调用 LLM 的 `/bypass` 请求不受此最小长度限制，但任何请求都不得携带空查询——若模式前缀吞掉了整条消息（如 `/local[hint]`，或单独一个 `/bypass`），将返回 **400**。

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

例如，聊天消息 "/mix 唐僧有几个徒弟" 将触发 LightRAG 的混合模式查询。没有查询前缀的聊天消息默认会触发混合模式查询。前缀之后必须是空白字符或消息结尾：空格、制表符、换行均可，因此问题可以从下一行开始。仅以前缀开头的更长单词（如 `/localize`）不是前缀，会作为普通查询发送。

"/bypass" 不是 LightRAG 查询模式，它会告诉 API 服务器将查询连同聊天历史直接传递给底层 LLM。因此用户可以使用 LLM 基于聊天历史回答问题。如果您使用 Open WebUI 作为前端，您可以直接切换到普通 LLM 模型，而不是使用 /bypass 前缀。

"/context" 也不是 LightRAG 查询模式，它会告诉 LightRAG 只返回为 LLM 准备的上下文信息。您可以检查上下文是否符合您的需求，或者自行处理上下文。

### 在聊天中添加用户提示词

使用LightRAG进行内容查询时，应避免将搜索过程与无关的输出处理相结合，这会显著影响查询效果。用户提示（user prompt）正是为解决这一问题而设计 -- 它不参与RAG检索阶段，而是在查询完成后指导大语言模型（LLM）如何处理检索结果。我们可以在查询前缀末尾添加方括号，从而向LLM传递用户提示词：

```
/[使用mermaid格式画图] 请画出 Scrooge 的人物关系图谱
/mix[使用mermaid格式画图] 请画出 Scrooge 的人物关系图谱
```

## OpenAI 兼容聊天 API

服务器还在 `/v1` 下提供 OpenAI 兼容接口，供使用 OpenAI Chat Completions 协议而不是 Ollama 协议的客户端访问：

- `GET /v1/models` 列出模拟的 LightRAG 模型（默认 `lightrag:latest`）。
- `POST /v1/chat/completions` 将最后一条用户消息交给 LightRAG 处理，返回 `chat.completion` 对象；当 `stream: true` 时返回服务器发送事件（`chat.completion.chunk` 增量，最后以 `data: [DONE]` 结束）。`stream_options.include_usage` 会在末尾添加一个带估算 token 用量的 usage 块（prompt 计数只包含发送的消息，不包含检索到的上下文）。

查询模式沿用 Ollama 端点的消息前缀，也可以通过可选的 `mode` 字段指定（例如通过 OpenAI SDK 的 `extra_body`）。system 和 developer 消息在 RAG 模式下成为查询的 `user_prompt`，在 `/bypass` 模式下成为底层 LLM 的 `system_prompt`。与 Ollama 端点相同，Open WebUI 生成会话标题和标签的请求会直接交给 LLM，不做检索。消息的 `content` 可以是字符串或 `text` 内容块列表；图片内容块会返回 400。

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

与 Ollama 端点相同，`/v1` 端点接受 `Authorization: Bearer <key>` 或 `X-API-Key` 形式的 API 密钥。与 `/api/*` 不同，`/v1/*` 不在默认 `WHITELIST_PATHS` 中，因此遵循服务器正常的认证设置（包括账户 JWT bearer token）。服务器既未设置 API 密钥也未设置 `AUTH_ACCOUNTS` 时，任何 bearer 值都会被接受，SDK 的占位密钥即可使用。设置了 `AUTH_ACCOUNTS` 时，请为 OpenAI 客户端配置 `LIGHTRAG_API_KEY`：作为密钥使用的登录 JWT 过期后会失效。

## API 密钥和认证

默认情况下，LightRAG 服务器可以在没有任何认证的情况下访问。我们可以使用 API 密钥或账户凭证配置服务器以确保其安全。

* API 密钥

```
LIGHTRAG_API_KEY=your-secure-api-key-here
```

> 未设置 `WHITELIST_PATHS` 时，其默认值跟随 `LIGHTRAG_API_KEY`：设置了 key 时为 `/health`，Ollama 模拟端点与其他路由一样需要该 key；未设置 key 时为 `/health,/api/*`，这些端点保持开放（只配置 `AUTH_ACCOUNTS` 时也是如此，因为 Ollama 客户端无法登录）。Ollama 端点既接受 `X-API-Key`，也接受 `Authorization: Bearer <key>`（Ollama 客户端以后者发送 key）；其他路由只接受 `X-API-Key`。如果设置了 key 仍想让 Ollama 端点保持开放，请显式设置 `WHITELIST_PATHS=/health,/api/*`。`/health` 仍保留在白名单中用作存活探针，但其完整配置仅返回给已认证调用方——未认证请求只会得到存活信号。
>
> **条目是内部路由路径，永远不带前缀。** `/*` 后缀按路径分段边界匹配，因此 `/api/*` 只覆盖 `/api` 及 `/api/` 之下的路径，不会覆盖别的。如果设置了 `LIGHTRAG_API_PREFIX`，这里**不要**包含它：匹配前会先剥离该前缀，所以 `WHITELIST_PATHS=/health` 会豁免 `/site01/health`，而 `WHITELIST_PATHS=/site01/health` 什么都豁免不了。参见[路径前缀和多站点 WebUI](#路径前缀和多站点-webui)。

API Key使用的请求头是 `X-API-Key` 。以下是使用API访问LightRAG Server的一个例子：

```
curl -X 'POST' \
  'http://localhost:9621/documents/scan' \
  -H 'accept: application/json' \
  -H 'X-API-Key: your-secure-api-key-here-123' \
  -d ''
```

* 账户凭证（Web 界面需要登录后才能访问）

LightRAG API 服务器使用基于 HS256 算法的 JWT 认证。要启用安全访问控制，需要以下环境变量：

```bash
# JWT 认证
AUTH_ACCOUNTS='admin:{bcrypt}$2b$12$replace-with-generated-hash,user1:pass456'
TOKEN_SECRET='your-key'
TOKEN_EXPIRE_HOURS=4
```

没有前缀的密码会被当作明文。要使用 bcrypt，请在生成出的哈希前加上 `{bcrypt}`。最方便的方式是直接运行：

```bash
lightrag-hash-password --username admin
```

该命令会安全提示输入密码，并输出可直接粘贴到 `.env` 的 `admin:{bcrypt}...` 条目。bcrypt 只使用密码的前 72 个字节，因此该命令会拒绝更长的密码（按 UTF-8 字节计算，而非字符数）；请改用更短的密码。

`AUTH_ACCOUNTS` 在启动时读取，账户变更需重启后生效。token 只在其签发账户仍存在且密码条目未变时有效：重启后，删除账户或修改其密码，会使此前签发给该账户的所有 token 失效，包括经 `TOKEN_AUTO_RENEW` 续期得到的 token。修改 `TOKEN_SECRET` 会使所有已签发的 token 一起失效。升级前（无此检查的版本）签发的 token 在升级后会失效一次，用户需重新登录。

> 目前仅支持配置一个管理员账户和密码。尚未开发和实现完整的账户系统。

### WebUI 兼容性变更：受保护访问仅使用账户登录

`/webui` 和 `/workspace` 均不再提示输入、保存或发送 API Key。API Key 继续用于程序化 API 访问；本次迁移不改变后端凭据接受规则、双凭据失败行为或 token 续期规则。

| 账户（`AUTH_ACCOUNTS`） | 有效 API Key（`LIGHTRAG_API_KEY` 或 `--key`） | WebUI |
| --- | --- | --- |
| 未配置 | 未配置 | 保留 guest token 的获取、发送、刷新与续期 |
| 已配置 | 未配置 | 账户登录，仅发送用户 token |
| 已配置 | 已配置 | 账户登录，仅发送用户 token |
| 未配置 | 已配置 | 显示配置提示，不进入 guest 业务界面、不弹出密钥输入框 |

**原 API-key-only WebUI 用户的迁移步骤：** 保留 API Key，配置 `AUTH_ACCOUNTS` 和高强度、非默认的 `TOKEN_SECRET`，重启服务器，刷新所有 WebUI 标签页后登录。不要通过移除 API Key 保护恢复 WebUI 访问。
请配套部署前后端版本。旧后端缺少模式发现字段时，新 WebUI 无法安全区分完全开放与 API-key-only，因此显示提示而不会猜测为访客模式。已知旧版浏览器设置仅清理 `apiKey`，保留其他设置；未知未来版本的存储保持不变，也不会被用于发送凭据。

完全开放的 WebUI 仍使用 guest token；guest 并非已认证的用户账户。完全开放模式下的程序化请求仍可不携带 token。仅凭 guest token **不能**绕过受保护路由的 API Key 检查。API-key-only 服务器仍可正常启动并服务程序化客户端。

`GET /auth-status` 仅新增非敏感布尔字段 `api_key_configured`，依据服务器实际生效的密钥计算。包括 `auth_configured`（仅表示账户配置）在内的原字段含义不变，`/login` 行为不变。前端据此选择支持的流程，不引入新的后端授权策略；本次迁移也不改变 `WHITELIST_PATHS` 的处理。

> 尽管服务器可**同时**配置 API 密钥与账户凭证，但单个程序化请求应**只发送** `X-API-Key` **或** `Authorization: Bearer <token>` 之一，不要同时发送。当两个请求头同时存在时，服务端会优先校验 `Authorization` token；若该 token 无效或过期，即使同时附带了有效的 `X-API-Key`，请求也会以 `401 Invalid token` 被拒绝。本次 WebUI 迁移不改变这一行为。

## Azure OpenAI 后端配置

可以使用以下 Azure CLI 命令创建 Azure OpenAI API（您需要先从 [https://docs.microsoft.com/en-us/cli/azure/install-azure-cli](https://docs.microsoft.com/en-us/cli/azure/install-azure-cli) 安装 Azure CLI）：

```bash
# 根据需要更改资源组名称、位置和 OpenAI 资源名称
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

最后一个命令的输出将提供 OpenAI API 的端点和密钥。您可以使用这些值在 `.env` 文件中设置环境变量。

```
# .env 中的 Azure OpenAI 配置
LLM_BINDING=azure_openai
LLM_BINDING_HOST=your-azure-endpoint
LLM_MODEL=your-model-deployment-name
LLM_BINDING_API_KEY=your-azure-api-key
### API Version可选，默认为最新版本
AZURE_OPENAI_API_VERSION=2024-08-01-preview

### 如果使用 Azure OpenAI 进行嵌入
EMBEDDING_BINDING=azure_openai
EMBEDDING_MODEL=your-embedding-deployment-name
```

## LightRAG 服务器详细配置

API 服务器可以通过两种方式配置（优先级从高到低）：

* 命令行参数
* 环境变量或 .env 文件

大多数配置都有默认设置，详细信息请查看示例文件：`env.example`。存储配置也应通过环境变量或 `.env` 文件设置。

### 支持的 LLM 和嵌入后端

LightRAG 支持绑定到各种 LLM 后端：

* ollama
* openai (含openai 兼容)
* openai_responses（`/v1/responses`；`openai` 的可选并列 binding）
* azure_openai
* lollms
* bedrock
* gemini

LightRAG 支持绑定到各种嵌入后端：

* lollms
* ollama
* openai (含 openai 兼容)
* azure_openai
* bedrock
* jina
* gemini
* voyageai

使用环境变量 `LLM_BINDING` 或 CLI 参数 `--llm-binding` 选择 LLM 后端类型。使用环境变量 `EMBEDDING_BINDING` 或 CLI 参数 `--embedding-binding` 选择嵌入后端类型。

Bedrock 会忽略 `LLM_BINDING_API_KEY` 和 `EMBEDDING_BINDING_API_KEY`。请通过 AWS credential chain 使用 SigV4 凭据；如果要使用 Bedrock API key / bearer token，请在启动前显式设置进程级环境变量 `AWS_BEARER_TOKEN_BEDROCK`：

```bash
LLM_BINDING=bedrock
LLM_BINDING_HOST=DEFAULT_BEDROCK_ENDPOINT
LLM_MODEL=us.amazon.nova-lite-v1:0
AWS_REGION=us-west-2
# 使用 AWS credential chain，或设置 AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY，
# 或在启动服务器前设置 AWS_BEARER_TOKEN_BEDROCK。
```

Bedrock 嵌入支持 Amazon Titan 和 Cohere Embed v4。不支持 Cohere Embed v3（`cohere.embed-english-v3`、`cohere.embed-multilingual-v3`），配置后服务器会拒绝启动：Bedrock 对这两个模型拒绝任何超过 2,048 个字符的文本，这比 LightRAG 的分块短。使用 Cohere 模型时，`EMBEDDING_BATCH_NUM` 不要超过 96，这是 Bedrock 每次请求接受的文本条数上限。

通过 Bedrock 的[应用推理配置](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-use.html)生成嵌入时，将 `EMBEDDING_MODEL` 设为该配置的 ARN。如果 ARN 末尾是无法识别模型的标识符，将 `BEDROCK_EMBEDDING_BASE_MODEL` 设为该配置实际使用的模型 ID。LightRAG 根据底层模型 ID 构建嵌入请求体，并把配置 ARN 作为 `modelId` 发送给 Bedrock。

以下示例使用 Titan Text Embeddings V2 的应用推理配置。请替换示例 ARN，并将 `AWS_REGION` 设为配置 ARN 中的区域：应用推理配置只能在该区域调用。

```env
EMBEDDING_BINDING=bedrock
EMBEDDING_BINDING_HOST=DEFAULT_BEDROCK_ENDPOINT
EMBEDDING_MODEL=arn:aws:bedrock:us-west-2:111122223333:application-inference-profile/abc123
BEDROCK_EMBEDDING_BASE_MODEL=amazon.titan-embed-text-v2:0
EMBEDDING_DIM=512
EMBEDDING_SEND_DIM=true
AWS_REGION=us-west-2
```

非对称嵌入需要显式开启。仅当所选嵌入后端支持 provider task 参数或任务前缀时，才设置 `EMBEDDING_ASYMMETRIC=true`。修改这些设置前请先阅读 [Asymmetric Embedding Configuration](./AsymmetricEmbedding.md)，因为任何变更后都必须清空已有数据并重新索引文件。

LLM和Embedding配置例子请查看项目根目录的 env.example 文件。OpenAI和Ollama兼容LLM接口的支持的完整配置选型可以通过一下命令查看：

```
lightrag-server --llm-binding openai --help
lightrag-server --llm-binding ollama --help
lightrag-server --llm-binding gemini --help
lightrag-server --embedding-binding ollama --help
lightrag-server --embedding-binding gemini --help
```

> **全部 provider 参数速查：** `--help` 只显示当前所选 binding 的参数组，既不显示默认值也不显示对应的环境变量名。[LLM and Embedding Provider Options Reference](./LLMProviderOptions.md)（英文技术参考）完整列出 `OPENAI_LLM_*`、`OLLAMA_LLM_*`、`GEMINI_LLM_*`、`BEDROCK_LLM_*`、`OLLAMA_EMBEDDING_*`、`GEMINI_EMBEDDING_*` 的每一个变量及其类型与含义，并说明取值规则（未设置即“不下发”、取值语法、各驱动实际转发哪些参数、以及为什么修改 provider 参数不会让 LLM 缓存失效）。
>
> 请使用openai兼容方式访问OpenRouter、[OrcaRouter](https://www.orcarouter.ai)、vLLM或SGLang部署的LLM。可以通过 `OPENAI_LLM_EXTRA_BODY` 环境变量给这些提供商传递额外的参数，实现推理模式的关闭或者其它个性化控制。

设置 `max_tokens` 参数旨在**防止在实体关系提取阶段出现LLM 响应输出过长或无休止的循环输出的问题**。设置 `max_tokens` 参数的目的是在超时发生之前截断 LLM 输出，从而防止文档提取失败。这解决了某些包含大量实体和关系的文本块（例如表格或引文）可能导致 LLM 产生过长甚至无限循环输出的问题。此设置对于本地部署的小参数模型尤为重要。`max_tokens` 值可以通过以下公式计算：`LLM_TIMEOUT * llm_output_tokens/second`（例如 `240s * 50 tokens/s = 12000`，此时 max_tokens 应小于 12000）。

```
# For vLLM/SGLang deployed models, or most of OpenAI compatible API provider
OPENAI_LLM_MAX_TOKENS=9000

# For Ollama Deployed Models
OLLAMA_LLM_NUM_PREDICT=9000

# For OpenAI o1-mini or newer models
OPENAI_LLM_MAX_COMPLETION_TOKENS=9000
```

### 基于角色的 LLM/VLM 配置

服务器可以为不同处理阶段使用不同模型，而不改变客户端 API。当前支持四个角色：

| 角色 | 用途 |
| --- | --- |
| `EXTRACT` | 实体/关系抽取以及实体/关系描述合并摘要 |
| `KEYWORD` | 查询检索前的关键词生成 |
| `QUERY` | 最终回答、bypass 查询以及 Ollama 兼容聊天响应 |
| `VLM` | 对符合条件的 sidecar 图片/绘图进行分析 |

如果某个角色未单独配置，会继承基础 `LLM_*` 设置。同 provider 的最小示例：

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

**按角色的模型推荐：**

- **`EXTRACT`**：实体关系抽取会对每个文本块调用，选择主流的高速模型即可，并**强烈推荐使用非思考模型（关闭 reasoning/thinking 模式）**，以免抽取变慢、变贵。例如国外的 GPT-5.6-luna、Claude Haiku、Gemini-mini，国内的 DeepSeek-V4-lite、Kimi。本地部署最低可考虑 Qwen3-30B-A3B-Instruct。
- **`QUERY`**：负责在长且嘈杂的上下文上生成最终答案，应选择比 `EXTRACT` 更好的模型，尽量提高回答质量；此处使用带思考能力的模型没有问题。
- **`KEYWORD`**：检索前生成关键词，属于轻量、对延迟敏感的任务，**一定要选择非思考模型**以降低查询延迟，选用与 `EXTRACT` 相当的高速模型即可。
- **`VLM`**：主流的多模态模型均可，需支持图片输入；本地部署可考虑 Qwen3.6-35B-A3B。
- **Embedding / Reranker**：选择主流最新的模型即可。本地部署使用 `BAAI/bge-m3`（embedding）与 `BAAI/bge-reranker-v2-m3`（rerank）即可。

在可接受的时间和价格范围内，优先选择评分（各类公开榜单/基准）越高的模型越好。

跨 provider 规则、`QUERY_OPENAI_LLM_REASONING_EFFORT` 等 provider 专属选项、角色级 Bedrock SigV4 凭据以及队列行为，请参阅 [基于角色的 LLM/VLM 配置指南](./RoleSpecificLLMConfiguration-zh.md)。

### 多模态分析配置

解析器可以产出图片/绘图、表格和公式 sidecar。某个模态要被分析，需要文档的 `process_options` 包含对应标记（`i` 图片、`t` 表格、`e` 公式），并且对应的 sidecar 存在。

`VLM_PROCESS_ENABLE` **只闸控图片**。表格和公式由 `EXTRACT` 角色分析，不受该开关影响，因此 `*:native-teP` 无需配置任何 VLM 即可工作。若启用了 `i` 而 VLM 不可用，通过了前置过滤（文件存在、栅格格式、长宽均不小于 `VLM_MIN_IMAGE_PIXEL`）的图片会让**该文档失败**而非被跳过：文档进入 `FAILED`，`error_msg` 为 "VLM analysis required but VLM role is not available"。

当前支持视觉输入的 provider 包括 `openai`、`openai_responses`、`azure_openai`、`gemini`、`bedrock`、`ollama` 和 `anthropic`；`lollms` 不能用于 VLM。典型配置：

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

周边上下文预算控制在 VLM 和抽取 prompt 中为一个多模态项目注入多少附近文本。解析器与单文件选项示例见 [文档和块处理逻辑说明](#文档和块处理逻辑说明)。

### 实体提取配置

实体抽取使用基础 LLM 或 `EXTRACT` 角色 LLM。重要的服务端选项包括：

- `ENTITY_EXTRACTION_USE_JSON`：要求实体抽取输出 JSON 结构。v1.5 推荐开启以提高可靠性，但会增加一定延迟。
- `ENTITY_TYPE_PROMPT_FILE`：实体类型指导和示例的 YAML profile 文件名。该值只能是文件名，文件从 `PROMPT_DIR/entity_type` 加载，不要传绝对路径。
- `MAX_EXTRACT_INPUT_TOKENS`：单次抽取输入上下文的最大 token 预算。
- `MAX_EXTRACTION_RECORDS`：单次响应中实体和关系记录总数上限。
- `MAX_EXTRACTION_ENTITIES`：单次响应中实体记录数上限。

示例：

```bash
ENTITY_EXTRACTION_USE_JSON=true
ENTITY_TYPE_PROMPT_FILE=entity_type_prompt.yml
PROMPT_DIR=/opt/lightrag/prompts
MAX_EXTRACT_INPUT_TOKENS=20480
MAX_EXTRACTION_RECORDS=100
MAX_EXTRACTION_ENTITIES=40
```

如果旧 `.env` 中仍包含 `ENTITY_TYPES`，请在启动前移除。该变量已被 prompt profile 替代，服务器会对此进行快速失败校验。

### 关键词抽取配置

关键词抽取在查询链路运行（`KEYWORD` 角色的 LLM），用于 `hybrid` / `local` / `global` 模式，其结构化输出策略独立于 `ENTITY_EXTRACTION_USE_JSON`：

- `KEYWORD_EXTRACTION_JSON_MODE`：关键词抽取的 `response_format` 策略。`auto`（默认）先请求 `response_format={"type": "json_object"}`，仅当 provider 拒绝该字段本身时才去掉它重试一次；`json_object` 始终发送；`none` 从不发送。仅当你明确知道 provider 的取向时才设为 `json_object` 或 `none`：LM Studio 这类服务只接受 `json_schema`/`text` 并返回 HTTP 400，查询链路会表现为"未检索到相关上下文"。

示例：

```bash
KEYWORD_EXTRACTION_JSON_MODE=auto
```

### 支持的存储类型

LightRAG 使用 4 种类型的存储用于不同目的：

* KV_STORAGE：llm 响应缓存、文本块、文档信息
* VECTOR_STORAGE：实体向量、关系向量、块向量
* GRAPH_STORAGE：实体关系图
* DOC_STATUS_STORAGE：文档索引状态

每种存储类型都有多种存储实现方式。LightRAG Server 默认的存储实现为内存数据库，数据通过文件持久化保存到 WORKING_DIR 目录：全部数据常驻服务进程的内存中，文件仅用于持久化，因此容量受可用内存限制。默认存储**仅适合小数据量的测试、效果评估与开发调试，不建议用于生产环境** —— 生产环境推荐使用 PostgreSQL。各存储类型当前可选的实现如下：

| 存储类型 | 可选实现（首个为默认实现） |
|---|---|
| KV_STORAGE | `JsonKVStorage`、`RedisKVStorage`、`PGKVStorage`、`MongoKVStorage`、`OpenSearchKVStorage` |
| VECTOR_STORAGE | `NanoVectorDBStorage`、`MilvusVectorDBStorage`、`PGVectorStorage`、`FaissVectorDBStorage`、`QdrantVectorDBStorage`、`MongoVectorDBStorage`、`OpenSearchVectorDBStorage` |
| GRAPH_STORAGE | `NetworkXStorage`、`Neo4JStorage`、`PGTableGraphStorage`、`PGGraphStorage`、`MongoGraphStorage`、`MemgraphStorage`、`OpenSearchGraphStorage` |
| DOC_STATUS_STORAGE | `JsonDocStatusStorage`、`RedisDocStatusStorage`、`PGDocStatusStorage`、`MongoDocStatusStorage`、`OpenSearchDocStatusStorage` |

> **已废弃：** `RedisKVStorage`、`RedisDocStatusStorage` 与 `PGGraphStorage` 已被标记为废弃，将在未来版本中移除。目前仍可正常使用，但启动时会输出警告，Server 启动画面也会标注。请迁移到 `PGKVStorage` / `PGDocStatusStorage` / `PGTableGraphStorage`（PostgreSQL）。图的迁移方法见下文“在图存储后端之间迁移图数据”。

> **已废弃 —— OpenSearch 存储将在 LightRAG 2.0 中移除：** `OpenSearchKVStorage`、`OpenSearchVectorDBStorage`、`OpenSearchGraphStorage` 与 `OpenSearchDocStatusStorage` 已被标记为废弃，计划在 LightRAG 2.0 中正式移除，新部署请不要选择它们。OpenSearch 不是强一致性的数据库：写入要等索引刷新（refresh）之后才对搜索可见，因此 LightRAG 必须为它增加专门的机制，才能保证流水线和图编辑流程的正确性（刷新状态跟踪、chunk tracking 的进程内写缓冲，以及包住每一次图编辑写入的工作空间级闸门），这些机制的维护成本很高。现有的 OpenSearch 部署在 1.x 版本中仍可继续使用，但必须在升级到 2.0 之前迁移到 PostgreSQL，方法见下文“从 OpenSearch 存储迁出”。

在生产环境中，如果希望用单一后端同时承担全部四种存储，可以选择 PostgreSQL（推荐）或 MongoDB（OpenSearch 也可以，但已废弃并将在 2.0 中移除，见上文）；也可以为不同存储类型分别选择专用数据库，例如用 Milvus 或 Qdrant 承担向量存储，用 Neo4j 或 Memgraph 承担图存储。

**PostgreSQL 图存储使用 `PGTableGraphStorage`：** `PGTableGraphStorage` 是 PostgreSQL 上的 `GRAPH_STORAGE` 实现，用于替代已废弃的 `PGGraphStorage`。它不经由 Apache AGE，而是把实体关系图直接存放在普通表中（JSONB 属性配合 B-tree 索引），由此带来两点实际优势：

* **无需安装扩展。** `PGGraphStorage` 依赖 Apache AGE 扩展，而多数托管 PostgreSQL 服务（Amazon RDS、Cloud SQL、Supabase、Neon）并不提供该扩展，导致图存储往往无法与其余三类存储共用同一个数据库。`PGTableGraphStorage` 可运行在任意原生 PostgreSQL 14 及以上版本，所需的表在 `initialize()` 阶段自动创建。在 Docker 部署中，这也意味着使用官方镜像 `pgvector/pgvector:pg18` 即可；内置 AGE 的 `gzdaniel/postgres-for-rag:pg18-age-pgvector` 镜像仅 `PGGraphStorage` 需要。
* **性能大幅提升。** 查询是带索引的普通 SQL，而非基于 `agtype` 的 Cypher；`get_knowledge_graph` 采用受 `max_nodes` 约束的前沿限幅 BFS。根据 [PR #3103](https://github.com/HKUDS/LightRAG/pull/3103) 随附的实测数据（PostgreSQL 18，8k 节点 / 约 40k 边的图，两个后端在测量前均已执行 `VACUUM ANALYZE`）：`get_knowledge_graph` p50 为 **39 ms 对 1,099 ms（约 28 倍）**，图数据批量装载 **3.0 s 对 434 s**，混合负载吞吐 **1,431 对 73 RPS**。

两种实现读取相同的 `POSTGRES_*` 环境变量，但图数据的存放位置不同 —— `PGTableGraphStorage` 使用自己的 `lightrag_graph_nodes` / `lightrag_graph_edges` 表，`PGGraphStorage` 则存放在 AGE 图内部。因此对已有部署而言，切换实现并不是原地变更：切换之后，此前抽取的图对新后端不可见。此时可以选择重新索引文档，或使用下文*在图存储后端之间迁移图数据*所述的离线迁移工具把已有的图搬过去（LLM 缓存可以单独沿用，参见*在不同存储类型之间迁移LLM缓存*）。对于已经运行在 AGE 上的部署，`PGGraphStorage` 仍继续支持。

各存储实现启动时必须配置的环境变量如下（未列出的实现无需额外配置，仅依赖 WORKING_DIR 下的文件持久化）：

| 存储实现 | 必需的环境变量 |
|---|---|
| `PGKVStorage` / `PGVectorStorage` / `PGGraphStorage` / `PGTableGraphStorage` / `PGDocStatusStorage` | `POSTGRES_USER`、`POSTGRES_PASSWORD`、`POSTGRES_DATABASE`（另需 `POSTGRES_HOST`、`POSTGRES_PORT`） |
| `Neo4JStorage` | `NEO4J_URI`、`NEO4J_USERNAME`、`NEO4J_PASSWORD` |
| `MongoKVStorage` / `MongoVectorDBStorage` / `MongoGraphStorage` / `MongoDocStatusStorage` | `MONGO_URI`、`MONGO_DATABASE`（`MongoVectorDBStorage` 要求该 Mongo 实例支持 Atlas Search / Vector Search） |
| `RedisKVStorage` / `RedisDocStatusStorage` | `REDIS_URI` |
| `MilvusVectorDBStorage` | `MILVUS_URI`、`MILVUS_DB_NAME` |
| `QdrantVectorDBStorage` | `QDRANT_URL`（`QDRANT_API_KEY` 可选） |
| `MemgraphStorage` | `MEMGRAPH_URI` |
| `OpenSearchKVStorage` / `OpenSearchVectorDBStorage` / `OpenSearchGraphStorage` / `OpenSearchDocStatusStorage` | `OPENSEARCH_HOSTS` |

PostgreSQL 存储默认在启动时建表并执行迁移，因此所配置的数据库角色需要 DDL 权限。如果表结构由管理员预先创建、运行时角色只有 `SELECT`、`INSERT`、`UPDATE`、`DELETE` 权限，请设置 `POSTGRES_AUTO_MIGRATE=false`（`PGGraphStorage` 不支持该模式）；初始化、版本升级和启动拒绝的处理见 [PostgreSQLNoDDL.md](./PostgreSQLNoDDL.md)。

此外，`WORKSPACE` 环境变量用于在同一后端上隔离多个 LightRAG 实例的数据（合法字符为 `a-z`、`A-Z`、`0-9` 和 `_`）；各存储后端也提供形如 `POSTGRES_WORKSPACE`、`NEO4J_WORKSPACE` 的专属覆盖变量，仅为兼容旧配置保留，正常情况下应统一使用 `WORKSPACE`。

上表仅列出启动必需的连接参数，每种存储实现还提供大量可选的调优环境变量（连接池大小、SSL、批量写入/删除的分片阈值、向量索引参数等）。完整清单及默认值请参考仓库根目录的 `env.example` 文件，其中按存储后端分组并附有详细注释。

**Milvus 索引配置:** LightRAG 现在可通过环境变量支持对 Milvus 向量存储的可配置索引类型（AUTOINDEX、HNSW、HNSW_SQ、IVF_FLAT 等）。HNSW_SQ 需要 Milvus 2.6.8 或更高版本，并能显著节省内存。有关完整的配置选项，请参阅 [MilvusConfigurationGuide.md](./MilvusConfigurationGuide.md) 文件。

您可以通过环境变量选择存储实现。例如，在首次启动 API 服务器之前，您可以将以下环境变量设置为特定的存储实现名称：

```
LIGHTRAG_KV_STORAGE=PGKVStorage
LIGHTRAG_VECTOR_STORAGE=PGVectorStorage
LIGHTRAG_GRAPH_STORAGE=PGTableGraphStorage
LIGHTRAG_DOC_STATUS_STORAGE=PGDocStatusStorage
```

在向 LightRAG 添加文档后，您不能更改存储实现选择。目前尚不支持从一个存储实现迁移到另一个存储实现，但图数据从 `PGGraphStorage` 迁移到 `PGTableGraphStorage` 或在 `NetworkXStorage` 与 `Neo4JStorage` 之间迁移（参见下文*在图存储后端之间迁移图数据*）以及 LLM 缓存迁移（参见下文*在不同存储类型之间迁移LLM缓存*）除外。更多配置信息请阅读示例 `env.example` 文件。

> 开发分支 [dev-lancedb](https://github.com/HKUDS/LightRAG/tree/dev-lancedb) 提供了由社区贡献的 LanceDB 存储实现，支持键值（KV）、向量、图及文档状态四类存储。开发分支 [dev-nebula-graph](https://github.com/HKUDS/LightRAG/tree/dev-nebula-graph) 则提供了社区贡献的 Nebula 图存储实现。欢迎有需求的开发者试用并持续完善上述两项存储方案。

### 在不同存储类型之间迁移LLM缓存

当LightRAG更换存储实现方式的时候，可以LLM缓存从就的存储迁移到新的存储。先以后在新的存储上重新上传文件时，将利用利用原有存储的LLM缓存大幅度加快文件处理的速度。LLM缓存迁移工具的使用方法请参考 [README_MIGRATE_LLM_CACHE.md](../lightrag/tools/README_MIGRATE_LLM_CACHE.md)

### 在图存储后端之间迁移图数据

已经运行 `PGGraphStorage` 的部署，可以把已抽取的图迁移到 `PGTableGraphStorage`，无需重新处理源文档。该离线工具通过公共存储 API 复制图数据：

```bash
# 请先停止所有 LightRAG 写入进程。默认为 dry run —— 不迁移任何图数据。
python -m lightrag.tools.migrate_graph_storage
python -m lightrag.tools.migrate_graph_storage --apply
```

只有图数据被迁移；向量与 KV 数据不受影响且继续有效，因为迁移后的图保持相同的实体与关系标识。该工具要求目标图分片为空，并且在写入任何数据之前，会拒绝所有它能观察到、且无法完整迁移的结构——缺少可用标识的节点、重复的节点 ID、互为反向的边对，以及 PostgreSQL `jsonb` 无法存储的取值。若写入过程中失败，它只移除本次运行实际写入的内容。有一点限制需要知悉：Apache AGE 使用 `SELECT DISTINCT` 枚举边，因此同一对节点之间两条完全相同的关系只会返回一行，工具无法察觉图的度数将会改变。更换存储后端的通用建议仍然是重新索引 —— 本工具是针对所支持组合的进阶路径。前置条件、报告格式与失败处理请参考 [README_MIGRATE_GRAPH_STORAGE.md](../lightrag/tools/README_MIGRATE_GRAPH_STORAGE.md)

使用 Docker Compose 部署时，请在 `lightrag` 服务的一次性容器中运行该工具，并按照 [Migrate from PGGraphStorage to PGTableGraphStorage](DockerDeployment.md#migrate-from-pggraphstorage-to-pgtablegraphstorage) 的步骤操作；这些步骤也包括在切换 PostgreSQL 镜像之前删除 AGE 图。

同一工具也可以在 `NetworkXStorage` 与 `Neo4JStorage` 之间双向迁移图数据，检查项与默认 dry run 行为相同。指定迁移组合即可，例如 `--source-backend NetworkXStorage --target-backend Neo4JStorage`，并使用与服务器相同的 `NEO4J_*` 变量和 `WORKING_DIR` 运行。

### 从 OpenSearch 存储迁出

OpenSearch 存储已被标记为废弃，计划在 LightRAG 2.0 中正式移除（见上文“支持的存储类型”中的说明）。新部署请直接使用 PostgreSQL；现有部署请在升级到 2.0 之前完成迁移，2.0 将无法再读取 OpenSearch 中的数据。

目前没有工具能把文档、文本块、向量和图从 OpenSearch 中直接复制出来，因此迁移就是把文档重新索引到新后端。下面两个工具可以降低成本，并保持服务器自身的记录完整：

1. **停止所有使用这些 OpenSearch 数据和该 `WORKING_DIR` 的服务器、SDK 进程和维护工具**，并准备好原始文件（或 `INPUT_DIR`）以便重新上传。
2. **把 LLM 缓存迁移到 `PGKVStorage`**，方法见上文“在不同存储类型之间迁移LLM缓存”。重新索引时，未变化的文本块会复用缓存中的抽取、摘要和分析结果，而不必再次调用 LLM。
3. **迁移配置存储**（当 `LIGHTRAG_CONFIG_STORAGE` 未设置且 `LIGHTRAG_KV_STORAGE=OpenSearchKVStorage` 时，配置存储就在 OpenSearch 上）：运行 `lightrag-migrate-config --target-backend PGKVStorage`（详见 [README_MIGRATE_CONFIG.md](../lightrag/tools/README_MIGRATE_CONFIG.md)），然后设置 `LIGHTRAG_CONFIG_STORAGE=PGKVStorage`，或在 KV 存储也换成 PostgreSQL 后保持不设置。跳过这一步，下一次启动会被拒绝，因为该部署已绑定到 OpenSearch 上的配置容器。
4. **把四种存储切换为** `PGKVStorage`、`PGVectorStorage`、`PGTableGraphStorage` 和 `PGDocStatusStorage`，保持同一个 Embedding 模型，启动服务器后重新上传文档。
5. **核对结果**（文档数量、几条查询）之后，再删除 OpenSearch 中的索引。

如果是用安装向导部署的，重新运行 `make env-storage`，为四种存储选择 PostgreSQL；向导随后会把 PostgreSQL 配置写入 `.env`，并生成 PostgreSQL 服务。

### LightRAG API 服务器命令行选项

| 参数 | 默认值 | 描述 |
| --- | --- | --- |
| `--host` | `0.0.0.0` | 服务器监听主机 |
| `--port` | `9621` | 服务器端口 |
| `--working-dir` | `./rag_storage` | RAG 存储工作目录 |
| `--input-dir` | `./inputs` | 上传/输入文档目录 |
| `--timeout` | `150` | Gunicorn worker 超时的基准秒数（worker 超时 = 该值 + 30）；不是 LLM 请求超时 |
| `--max-async` | `4` | 基础 LLM 最大并发；也是单文档 chunk 抽取的 task 上限（每个实体/关系合并阶段使用其两倍的 task 上限） |
| `--log-level` | `INFO` | 日志级别（`DEBUG`、`INFO`、`WARNING`、`ERROR`、`CRITICAL`） |
| `--verbose` | `False` | 详细调试输出，配合 debug 日志生效 |
| `--key` | `None` | 用于认证的 API key |
| `--ssl` | `False` | 启用 HTTPS |
| `--ssl-certfile` | `None` | SSL 证书文件路径，启用 `--ssl` 时必需 |
| `--ssl-keyfile` | `None` | SSL 私钥文件路径，启用 `--ssl` 时必需 |
| `--workspace` | `""` | 用于存储隔离的默认 workspace |
| `--api-prefix` | `""` | 反向代理路径前缀，也可通过 `LIGHTRAG_API_PREFIX` 配置 |
| `--workers` | `1` | Gunicorn worker 数量 |
| `--llm-binding` | `ollama` | LLM 绑定类型（`lollms`、`ollama`、`openai`、`openai-ollama`、`openai_responses`、`azure_openai`、`bedrock`、`gemini`） |
| `--embedding-binding` | `ollama` | Embedding 绑定类型（`lollms`、`ollama`、`openai`、`azure_openai`、`bedrock`、`jina`、`gemini`、`voyageai`） |
| `--rerank-binding` | `null` | Rerank 绑定类型（`null`、`cohere`、`jina`、`aliyun`） |

### Reranking 配置

Reranking 查询召回的块可以显著提高检索质量，它通过基于优化的相关性评分模型对文档重新排序。LightRAG 目前支持以下 rerank 提供商：

- **Cohere / vLLM**：提供与 Cohere AI 的 `v2/rerank` 端点的完整 API 集成。由于 vLLM 提供了与 Cohere 兼容的 reranker API，因此也支持所有通过 vLLM 部署的 reranker 模型。
- **Jina AI**：提供与所有 Jina rerank 模型的完全实现兼容性。
- **阿里云**：具有旨在支持阿里云 rerank API 格式的自定义实现。

Rerank 提供商通过 `.env` 文件进行配置。以下是使用 vLLM 本地部署的 rerank 模型的示例配置：

```
RERANK_BINDING=cohere
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_BINDING_HOST=http://localhost:8000/rerank
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

以下是使用阿里云提供的 Reranker 服务的示例配置（`gte-rerank-*` 和 `qwen3-vl-rerank`，它们使用嵌套的 `input`/`parameters` 报文格式）：

```
RERANK_BINDING=aliyun
RERANK_MODEL=gte-rerank-v2
RERANK_BINDING_HOST=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

> **阿里云 `qwen3-rerank` 系列：** 与 `gte-rerank-*`、`qwen3-vl-rerank` 不同，`qwen3-rerank` 模型使用扁平的 Cohere 风格报文（`{"model", "query", "documents", "top_n", ...}`），返回顶层的 `results`，并且使用**不同的** Cohere 兼容 endpoint —— `/compatible-api/v1/reranks`，而非上面 `gte`/`vl` 所用的 `.../text-rerank/text-rerank` 路径。由于格式与标准 Cohere 完全一致，因此使用 `RERANK_BINDING=cohere`（而非 `aliyun`）即可，无需单独的 binding。请将 `{WorkspaceId}` 与地域替换为你自己的（参见 [阿里云文本排序 API 文档](https://help.aliyun.com/zh/model-studio/text-rerank-api)）：

```
RERANK_BINDING=cohere
RERANK_MODEL=qwen3-rerank
RERANK_BINDING_HOST=https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks
RERANK_BINDING_API_KEY=your_rerank_api_key_here
```

Reranker 调用有独立的并发和超时控制：

```bash
MAX_ASYNC_RERANK=4
RERANK_TIMEOUT=30
```

`MAX_ASYNC_RERANK` 未设置时回退到 `MAX_ASYNC_LLM`(`MAX_ASYNC` 作为兼容旧名仍可用)。`RERANK_TIMEOUT` 有独立默认值，因为 reranker 请求通常比 LLM 生成请求短。更完整的 reranker 配置示例，包括 Cohere-compatible chunking 选项以及 Jina/阿里云 endpoint，请参阅 `env.example` 文件。

### 启用 Reranking

可以按查询启用或禁用 Reranking。

`/query` 和 `/query/stream` API 端点包含一个 `enable_rerank` 参数，默认设置为 `true`，用于控制当前查询是否激活 reranking。要将 `enable_rerank` 参数的默认值更改为 `false`，请设置以下环境变量：

```
RERANK_BY_DEFAULT=False
```

### 在参考文件中包含文本块内容

默认情况下 `/query` and `/query/stream` 端点在返回引用内容仅包括 `reference_id` 和 `file_path`. 为了评估、调试或引用的需要，你可以要求在返回的引用内容包括实际检索到的文本块内容.

参数 `include_chunk_content` (默认值: `false`) 将控制返回的引用内容总是否包含召回文本块中的原文内容。这对于一下情形是非常有用的:

- **RAG 评估**: 类似 RAGAS 这一类评估系统的工作需要获取到召回的原文才能工作
- **Debugging**: 检查和验证用于生成答案到底使用了哪些原文
- **Citation Display**: 向用户展现回答应用了哪些原文
- **Transparency**: 为RAG检索提供一个可以观察的过程

**重要**: `content` 字段是一个**字符串数组**，其中每个字符串代表来自同一文件的分块（chunk）。由于单个文件可能对应多个分块，因此内容以列表形式返回，以保留分块边界。

**API请求示例:**

```json
{
  "query": "What is LightRAG?",
  "mode": "mix",
  "include_references": true,
  "include_chunk_content": true
}
```

**响应示例(含文本块内容):**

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

**说明**:
- 此参数仅用于配合 `include_references=true` 参数工作. 如果没有包含引用参数，`include_chunk_content=true` 设置是不会生效的.
- **破坏性变化**: 之前版本返回的 `content` 是一个链接在一起的字符串。现在返回的是一个字符串数组，每个字符串代表一个分块的内容。这是为了保留分块边界，避免在合并时丢失信息。如果需要将所有分块合并为一个字符串，可使用 `"\n\n".join(content)` 等方法。

### 检索阶段诊断

`POST /query/data` 接受可选参数 `include_retrieval_diagnostics`（默认 `false`）。设为 `true` 时，`metadata.retrieval_diagnostics` 会列出同一次查询在各检索阶段保留下来的 chunk ID，用于定位所需 chunk 在哪一步丢失。该参数不增加检索和 LLM 调用，也不改变查询结果。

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

**说明**:
- `retrieved` 是合并前由向量检索（`C`）、实体查找（`E`）或关系查找（`R`）得到的 chunk，附带来源标记和顺序。chunk 以 ID 为键，被多个来源找到的 chunk 保留最后写入的来源和顺序（`C`，然后 `E`，然后 `R`）。
- `stages` 中缺少某个阶段表示该阶段没有执行，空列表表示该阶段执行了但没有保留任何 chunk。
- 检索已执行但没有可用证据时，原有的 `failure` 响应会包含 `metadata.retrieval_diagnostics`。检索无命中时，`retrieved` 为 `[]`，`stages` 为 `{}`。如果 `after_rerank_top_n` 有 ID 但 `after_rerank` 为空，说明所有 chunk 都被分数阈值过滤了。`final_context` 为空表示没有 chunk 进入提示词。如果更早的某个阶段已经为空（例如 `after_rerank`），chunk 是在那个阶段被去掉的。如果其他阶段都仍有 ID，或者 `final_context` 是唯一的阶段，原因是 token 预算：渲染后的提示词放不下剩余的 chunk，或者提示词模板、查询和图谱上下文本身就已用完 `max_total_tokens`。
- 查询在检索前结束时（例如未能提取关键词而提前返回），响应中没有 `retrieval_diagnostics`。
- `after_rerank_top_n` 只在运行了重排序器且采用了它的排序时记录。重排序器以 `top_n=chunk_top_k` 调用，即使它返回更多结果也会被截断到这个数量，所以 `chunk_top_k` 的截断发生在这一阶段。`after_rerank` 是经过 `min_rerank_score` 过滤之后的列表，没有运行重排序器时与合并结果相同。
- 有重排序器时：出现在 `merged` 而不在 `after_rerank_top_n` 的 chunk 被 `chunk_top_k` 截掉；出现在 `after_rerank_top_n` 而不在 `after_rerank` 的 chunk 被 `min_rerank_score` 过滤掉。
- 没有重排序器时：出现在 `after_rerank` 而不在 `after_top_k` 的 chunk 被 `chunk_top_k` 截掉。
- 只有 `/query/data` 会返回诊断信息。`/query` 和 `/query/stream` 接受该字段，但不返回。
- 在 `naive` 模式以及 `mix` 的向量部分，向量检索本身最多返回 `chunk_top_k` 个 chunk，排在该上限之外的 chunk 不会出现在任何阶段中。

### 按文档限定查询

`/query`、`/query/stream` 和 `/query/data` 接受可选的 `doc_ids` 列表（最多 1000 个 id），适用于除 `bypass` 之外的所有模式。回答中的每个 chunk 和每条引用都来自这些文档。

- 在 `"mode": "naive"` 下，向量检索只读取这些文档的 chunk，并返回所选文档自身最相近的 `chunk_top_k` 个 chunk。
- 在 `local`、`global`、`hybrid` 或 `mix` 下，查询从所选文档的 chunk 出发，只展示这些 chunk 提到的实体和关系，且每个实体和关系只带所选文档的 chunk 和文件路径。实体和关系的**描述不会被过滤**：每条描述都是对提到该对象的所有文档的汇总。
- 在 `chunk_kg_refs` 正向索引出现之前建立索引的文档，在运行 [`lightrag-rebuild-chunk-kg-refs`](../lightrag/tools/README_REBUILD_CHUNK_KG_REFS.md) 之前不会在图谱模式中贡献任何实体或关系；查询遇到这类 chunk 时，服务器会记录一条警告。

```json
{
  "query": "your question",
  "mode": "mix",
  "doc_ids": ["doc-1f2e...", "doc-9a0b..."]
}
```

以下情况会在任何检索之前以 **400** 拒绝请求：`doc_ids` 为空；模式为 `bypass`；某个 id 不对应任何文档，或对应的文档状态不是 `processed`；或所配置的 chunk 向量存储无法按文档或按该选择过滤（见[存储表](ProgramingWithCore.md#restricting-a-query-to-documents-doc_ids)：在支持 `doc_ids` 之前创建的 MongoDB 索引，在运行 `lightrag-migrate-mongo-doc-filter` 或由 `/documents/clear` 重建之前；或 OpenSearch 索引无法过滤的选择）。`/query/data` 以通常的 `failure` 响应返回原因；`/query` 和 `/query/stream` 在 `detail` 中返回原因，但 `include_progress=true` 的流已经开始，会以一行 `{"error": ...}` 报告原因。

`doc_ids` 用于缩小相关范围，不是访问控制。省略它即检索全部文档。各存储的支持情况和细节见 [Restricting a query to documents](ProgramingWithCore.md#restricting-a-query-to-documents-doc_ids)。

### 查看文档对图谱的贡献

`GET /graph/document?doc_id=<id>` 按名称列出某个文档贡献的实体和关系，并说明删除该文档时其中哪些会被删除。该接口只读。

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

**说明**：
- 文档 `full_entities` / `full_relations` 行中的每个实体和关系（包括关系的端点）恰好属于以下三组之一：
  - `exclusive_*`：删除该文档时会被删除。
  - `shared_*`：删除该文档时会被保留。
  - `missing_*`：文档抽取时记录了该名称，但它已不在图谱中，例如合并或重命名之后。
- 对象的来源按文档删除使用的规则判定：`entity_chunks` / `relation_chunks` 行中列有 chunk 时以该行为准，否则取对象的 `source_id`。
- `removed_with_endpoint_relations` 列出文档记录中没有、但删除该文档时同样会被删除的关系（例如手工创建的关系），因为它们连接着 `exclusive_entities` 中的实体。每个关系对按名称排序。
- 文档没有 chunk 列表时，`exclusive_*`、`shared_*` 和 `removed_with_endpoint_relations` 为 `null`。文档没有 `full_entities` / `full_relations` 行时（尚未处理，或插入时未构建知识图谱），`anchors_found` 为 `false`。
- 响应不会截断。当这些行列出的实体和关系合计超过 100,000 个时，请求在读取图谱之前即以 **413** 拒绝；`detail` 中给出 `entity_count`、`relation_count` 和 `limit`。`removed_with_endpoint_relations` 中的关系也计入同一上限（计入 `relation_count`），在读出后检查。
- 结果是某一时刻的快照：读取不会与正在运行的管道加锁互斥，正在处理或删除的文档随后可能发生变化。
- 如果关联的关系仍引用该文档之外实际存在的 chunk，删除时会保留该实体，并将其列入 `shared_entities`。占位来源不能保住端点。文档记录的关系只要失去任一端点，就会列入 `exclusive_relations`。
- 与删除的已知差异：预览不考虑进行中的自定义 chunk 补丁暂存的 chunk，而删除会一并删除它们。
- 未知的 `doc_id` 返回 **404**。在 Python 中使用 `await rag.aget_document_graph(doc_id)`：未知文档返回 `None`，超出上限时抛出 `DocumentGraphTooLargeError`。

### .env 文件示例

下面示例适合作为已有部署的调优参考。首次运行建议优先阅读[渐进式配置示例](#渐进式配置示例)，而不是直接手动复制完整 `env.example`。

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
# 可选：前缀型模型的非对称嵌入配置
# EMBEDDING_ASYMMETRIC=true
# EMBEDDING_QUERY_PREFIX="search_query: "
# EMBEDDING_DOCUMENT_PREFIX="search_document: "
# 如果某一侧明确不需要前缀，请使用 NO_PREFIX。

### For JWT Auth
# AUTH_ACCOUNTS='admin:{bcrypt}$2b$12$replace-with-generated-hash,user1:pass456'
# TOKEN_SECRET=your-key-for-LightRAG-API-Server-xxx
# TOKEN_EXPIRE_HOURS=48

# LIGHTRAG_API_KEY=your-secure-api-key-here-123
# WHITELIST_PATHS=/api/*
# WHITELIST_PATHS=/health,/api/*
```

## 文档和块处理逻辑说明

v1.5 引入了分阶段文档流水线。文件会先经过内容抽取引擎，然后进入可选的多模态分析、文本分块，最后执行实体/关系抽取；如果该文件禁用了知识图谱构建，则跳过实体/关系抽取和图写入。

### 快速配置示例

保持 v1.4 兼容行为：

```bash
LIGHTRAG_PARSER=*:legacy-F
```

不依赖外部解析服务的推荐起点：

```bash
LIGHTRAG_PARSER=*:native-teP,*:legacy-R
```

该配置会对支持的文件使用内置 `native` 解析器，为这些文件启用表格/公式 sidecar 分析选项，并尽可能使用段落语义分块；其他文件回退到 legacy 抽取和递归分块。

使用 MinerU 官方 API 和 VLM 的完整多模态配置：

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

如果将文件路由到 `docling`，请配置 `DOCLING_ENDPOINT=http://localhost:5001`。

### 解析引擎和路由

`LIGHTRAG_PARSER` 按文件扩展名定义默认抽取规则。规则从左到右匹配，可以用逗号或分号分隔：

```bash
LIGHTRAG_PARSER=pdf:mineru-R,docx:native-ietP,*:legacy-R
```

支持的引擎：

| 引擎 | 用途 |
| --- | --- |
| `legacy` | 原有抽取行为，适合兼容旧部署和简单文本类文件。 |
| `native` | 内置结构化解析器，支持 `.docx`、`.md` 和 `.textpack`，并产出 LightRAG Document sidecar。 |
| `mineru` | 外部 MinerU 解析器，适用于 PDF、Office 文件和图片。需要配置 `MINERU_API_MODE` 以及 `MINERU_LOCAL_ENDPOINT` 或 `MINERU_API_TOKEN`。 |
| `docling` | 外部 docling-serve 解析器，适用于 PDF、Office 文件、Markdown/HTML 和图片。需要配置 `DOCLING_ENDPOINT`。 |

文件名 hint 可以覆盖单个上传文件的默认规则：

```text
paper.[mineru-iteP].pdf
memo.[native-R!].docx
notes.[-R].md
```

`/documents/upload` 和 `/documents/scan` 会读取文件名 hint 和 `LIGHTRAG_PARSER`。`/documents/text` 与 `/documents/texts` 插入调用方提供的纯文本，默认使用固定 token 分块。要选择分块策略或设置参数，可在请求体中传入 `chunking`。具体字段见服务端 Swagger UI（`/docs`）中的请求结构。

### 处理选项

处理选项可以在引擎后用连字符追加，也可以在文件名 hint 中单独写成 `[-OPTIONS]`。

| 选项 | 含义 |
| --- | --- |
| `i` | 对存在的图片/绘图 sidecar 运行 VLM 分析 |
| `t` | 对存在的表格 sidecar 使用 `EXTRACT` role 分析 |
| `e` | 对存在的公式 sidecar 使用 `EXTRACT` role 分析 |
| `!` | 跳过实体/关系抽取和图写入；仍会保存 chunk 向量 |
| `F` | 固定 token 分块，即 legacy 分块方式 |
| `R` | 递归字符分块，支持可配置分隔符级联 |
| `V` | 语义向量分块；超长 chunk 会再用 `R` 切分 |
| `P` | 面向结构化 LightRAG Document 内容的段落语义分块；缺少结构化内容时自动回退到 `R` |
| `C` | 自定义 chunker 回调；未配置回调时使用 fixed-token fallback |

每个文件最多选择 `F`、`R`、`V`、`P`、`C` 中的一种。分块参数通过 `CHUNK_SIZE`、`CHUNK_OVERLAP_SIZE` 以及策略专属变量配置，例如 `CHUNK_R_SEPARATORS`、`CHUNK_V_BREAKPOINT_THRESHOLD_TYPE`、`CHUNK_P_SIZE`、`CHUNK_P_OVERLAP_SIZE`。这些值在服务器启动时读取，并在文档入队时作为该文档的 `chunk_options` 快照保存。

`V` 策略的句子切分正则是唯一不能按请求设置的 chunker 参数：只能通过 `CHUNK_V_SENTENCE_SPLIT_REGEX`（或 SDK 的 `addon_params`）修改。`/documents/text` 和 `/documents/texts` 会拒绝 `chunking.params` 中的 `sentence_split_regex` 键并返回 HTTP 422。调用方提供的正则会应用于同一请求的文本，而 CPython 正则引擎在回溯时会持有 GIL，因此 `(a+)+$` 之类的模式可能冻结整个 worker 进程——参见 [GHSA-32jh-39m7-8x84](https://github.com/HKUDS/LightRAG/security/advisories/GHSA-32jh-39m7-8x84)。文档 `chunk_options` 快照中已经保存的该值也会在处理时被丢弃（并以 `WARNING` 级别记录日志），因此旧版本持久化的模式不会在升级后冻结 worker。

`R` 策略的分隔符级联无论来自何处都限制为最多 64 条、单条最长 256 字符；内置级联为 9 条。请求体超限返回 HTTP 422；非 HTTP 配置值会在缓存时收敛并只记一次 WARNING：`CHUNK_R_SEPARATORS` 在配置装载时，显式提供或整体替换的 `addon_params['chunker']` 会立即处理（为兼容而保留的嵌套原地修改在第一次入队时处理）。规范化后的值会**原地**写回供后续文档复用，因此调用方持有的那个嵌套 `recursive_character` 字典引用仍然生效。直接 SDK 调用和旧版本持久化的按文档快照会保留原值并在执行时静默收敛，避免一个旧值对每篇文档重复告警。若 `separators` 既不是 list/tuple 也不是 `None`，则不做收敛而是**移除该键**并单独告警——因为对裸字符串做边界收敛会把它悄悄变成 64 个单字符分隔符。收敛不等于截短：单条超过 256 字符的分隔符会被**整条丢弃**，列表超过 64 条才**截断**到 64 条（若末尾有字符级 `""` 哨兵则予以保留）。因此一条 300 字符的分隔符是消失，而不是退化成匹配它的前 256 字符，切分点将来自回退级联——各路径分别回退到什么，见[流水线规格](./FileProcessingPipeline-zh.md#r--递归字符)。

完整路由语法、支持扩展名、解析缓存行为、chunker 配置、并发规则以及 Python SDK 差异，请参阅 [文件处理流水线规格](./FileProcessingPipeline-zh.md)。`P` 策略细节请参阅 [段落语义分块](./ParagraphSemanticChunking-zh.md)。如需在索引前调试解析输出，请参阅 [解析器调试 CLI](./ParserDebugCLI-zh.md)。

### 流水线并发

`MAX_PARALLEL_INSERT` 控制并行处理的文件数量，不控制单个文档内的 chunk 或图合并 task 上限。`MAX_ASYNC_LLM`（兼容旧名：`MAX_ASYNC`）是基础 LLM 并发；对每个文档，它将 chunk 的实体/关系抽取 task 限制为 `MAX_ASYNC_LLM` 个，并将每个实体合并或关系合并阶段限制为 `2 × MAX_ASYNC_LLM` 个 task。实际 Extract 角色 LLM 请求在设置了 `EXTRACT_MAX_ASYNC_LLM` 时使用该值，否则使用 `MAX_ASYNC_LLM`；该角色覆盖不会改变流水线 task 上限。解析压力较大的部署可以使用可选的分阶段流水线变量，例如 `MAX_PARALLEL_PARSE_NATIVE`、`MAX_PARALLEL_PARSE_MINERU`、`MAX_PARALLEL_PARSE_DOCLING` 和 `MAX_PARALLEL_ANALYZE`。完整拓扑见[文件处理流水线规格](./FileProcessingPipeline-zh.md#86-流水线并发参数)。

当处理循环 busy 时，上传和文本插入仍可被接受；运行中的循环会被通知并拾取新 pending 文档。`DELETE /documents`、单文档删除等破坏性任务，以及 `/documents/scan` 的分类阶段仍会拒绝并发入队，以保护存储一致性。失败文件可通过 WebUI 重新处理，也可以触发 `/documents/scan`。

## API 端点

所有支持的后端（`lollms`、`ollama`、`openai` / OpenAI-compatible、`openai_responses`、`azure_openai`、`bedrock` 和 `gemini`）都暴露相同的 LightRAG REST API。当 API 服务器运行时，访问：

- Swagger UI：http://localhost:9621/docs
- ReDoc：http://localhost:9621/redoc

设置 `ENABLE_API_DOCS=false` 可完全关闭交互式接口文档——`/docs`、`/redoc`、`/openapi.json` 及内置 Swagger UI 静态资源全部返回 404（建议加固的生产部署使用）。`/health` 以 `api_docs_available` 字段报告该状态，WebUI 会据此隐藏 API 文档入口。

设置 `ENABLE_METRICS=true` 后，服务器会在 `GET /metrics` 以 Prometheus 文本格式暴露全局指标（各状态文档数、流水线状态、LLM / 嵌入 / 重排队列统计）。详见 [PrometheusMetrics.md](PrometheusMetrics.md)。

您可以使用提供的 curl 命令或通过 Swagger UI 界面测试 API 端点。确保：

1. 启动相应的后端服务，或确认托管 provider 的凭据可用
2. 启动 RAG 服务器
3. 使用文档管理端点上传一些文档
4. 使用查询端点查询系统
5. 如果在输入目录中放入新文件，触发文档扫描

`/health` 端点会返回运行状态和关键配置，包括角色 LLM 配置、LLM/embedding/rerank 队列状态、workspace/storage workspace 映射、VLM 是否启用、rerank 是否启用，以及流水线 busy/scanning/destructive 状态。该端点始终返回 HTTP 200 以便用作存活探针，但配置与运行诊断信息**仅返回给已认证调用方**（携带有效 JWT 或 `X-API-Key`）。未认证调用方只会收到存活信号（`status`、`auth_mode`、`core_version`、`api_version`、`pipeline_busy`/`pipeline_active`，以及 WebUI 标题/可用性等字段——这些要么同样由未认证的 `/auth-status` 端点公开，要么只是布尔值）。需携带凭证才能取得完整内容，例如 `curl -H "X-API-Key: <key>" http://localhost:9621/health`。

### 可选的文档日期上下文

文档摄取可以携带由调用方提供的可选事实日期。该日期表示文档中的事实适用的
时间（即文档的 as-of date），而不是 LightRAG 上传或索引文档的时间。格式为
`YYYY-MM-DD`；来源只精确到月或年时使用更短的 `YYYY-MM` 或 `YYYY`：按来源的
真实精度提供，不要补齐并不存在的月份或日期。如果文档没有有意义的事实日期，
可以省略该字段；未提供该字段的请求行为与以前完全一致，发送给 LLM 的提示词
也不变。

省略字段、JSON `null` 和空字符串 `""`（JSON 请求体、multipart 表单字段或批量
数组中的单个条目）都表示无日期文档。格式错误的日期在写入任何内容之前即以
HTTP 422 拒绝。

| 端点 | 可选字段 | 请求编码 |
| --- | --- | --- |
| `/documents/text` | `document_date` | JSON 字符串 |
| `/documents/texts` | `document_dates` | 与 `texts` 一一对应的 JSON 数组 |
| `/documents/upload` | `document_date` | multipart 表单字段 |

批量请求提供 `document_dates` 时，其条目数必须与 `texts` 相同；每个位置的日期
对应相同位置的文本。单篇文档没有日期时，在对应位置使用 `null`：

```json
{
  "texts": [
    "2018 年的组织结构……",
    "没有单一有效日期的笔记……"
  ],
  "file_sources": ["organization-2018.txt", "notes.txt"],
  "document_dates": ["2018", null]
}
```

上传文件时，将日期与文件一起放入 multipart 请求体：

```bash
curl -X POST "http://localhost:9621/documents/upload" \
  -H "X-API-Key: <key>" \
  -F "file=@organization-2018.pdf" \
  -F "document_date=2018-10-01"
```

#### 日期的存储与使用

- **只在文档上保存一份。** 日期在入队时写入 `doc_status.metadata.document_date`，
  并随文档元数据出现在 `/documents/paginated` 和 `/documents/track_status` 中，
  不会复制到 chunk、实体或关系。
- **在文档生命周期内固定不变。** 没有修改日期的端点。要更改或移除日期，
  需删除文档后用新值重新摄取。日期是抽取提示词的一部分，因此新日期下的
  抽取会重新调用 LLM，而不是由 LLM 缓存应答。
- **参与内容哈希。** `content_hash` 同时覆盖日期和文本，因此同一文本配上
  另一个日期是另一份文档，不会被判为前者的重复内容。无日期文档
  的哈希保持不变。文档 ID 不包含日期：未提供 `file_source` 的文本，其 ID
  仅由文本得出，因此以另一个日期再次插入同一文本会因文档已存在而被拒绝
  （先删除原文档，或为两者提供不同的 `file_source`）。
- **抽取。** 有日期文档的每个 chunk 在抽取时会附带一小段 `Document Context`，
  说明日期及其格式。无日期文档的 chunk 使用与以前相同的提示词。
- **查询。** 召回的有日期文档的 chunk 会在提供给 LLM 的上下文中带上
  `document_date`，其后附一段对该字段的说明。上下文中没有带日期的 chunk
  时，渲染结果与以前完全相同。日期不参与向量化、召回、过滤、重排或排序。
- **扫描入库的文件没有日期。** `/documents/scan` 无处提供日期。**已接受的
  残留：** 上传时如果服务在保存文件之后、入队之前停止，文件会留在输入目录，
  下一次扫描会不带日期地摄取它。带 `document_date` 的 `source_check` 会把
  这样的文档报告为 `changed`，因此发送日期的同步流程可以修复它；否则请删除
  文档后重新上传。
- **变更检测。** `POST /documents/source_check` 的条目可以携带
  `document_date`：省略时只比较文件字节；提供日期时，字节相同但已记录日期
  不同的文档返回 `changed`；`""` 表示客户端认定该文件无日期。`unchanged`
  和 `changed` 的应答会带上文档已记录的 `document_date`。

#### 查询响应

`POST /query/data` 在 `data.chunks` 中返回召回的文本块：

| 字段 | 是否存在 | 含义 |
| --- | --- | --- |
| `reference_id` | 始终存在 | 与 `data.references` 中条目对应的引用标识 |
| `content` | 始终存在 | 召回的文本块内容 |
| `file_path` | 始终存在 | 来源文档路径 |
| `chunk_id` | 始终存在 | 召回文本块的标识 |
| `document_date` | 可选 | 来源文档的事实日期，并保持摄取时提供的 `YYYY`、`YYYY-MM` 或 `YYYY-MM-DD` 精度 |

来源文档没有事实日期时，响应会省略 `document_date`，而不是返回 `null`。
查询时，LightRAG 通过一次批量查询从 `doc_status` 读取召回 chunk 所属文档的
日期，仅附加到内存中的查询结果 chunk。

## 异步文档索引与进度跟踪

LightRAG采用异步文档索引机制，便于前端监控和查询文档处理进度。用户通过指定端点上传文件或插入文本时，系统将返回唯一的跟踪ID，以便实时监控处理进度。

**支持生成跟踪ID的API端点：**

* `/documents/upload`
* `/documents/text`
* `/documents/texts`

**文档处理状态查询端点：**
* `/documents/track_status/{track_id}`

该端点提供全面的状态信息，包括：
* 文档处理状态（待处理/处理中/已处理/失败）
* 内容摘要和元数据
* 处理失败时的错误信息
* 创建和更新时间戳
