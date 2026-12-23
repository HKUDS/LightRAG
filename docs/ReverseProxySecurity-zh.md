# 反向代理后的 LightRAG 安全加固

反向代理、封禁工具和 WAF 都可以保护 LightRAG 服务器，但它们各自需要一些只有服务器才知道的信息：哪次登录失败了、哪些路由开销大、哪些输入是自由文本。本页列出这三类信息，并提供示例配置。

这里的功能默认都不启用，也都不会改变请求的响应方式。

- [安全事件日志](#安全事件日志)
- [使用 fail2ban 或 CrowdSec 封禁客户端](#使用-fail2ban-或-crowdsec-封禁客户端)
- [按路由开销限流](#按路由开销限流)
- [WAF 规则与自由文本](#waf-规则与自由文本)

## 开始之前

服务器必须能看到真实的客户端 IP。只有当请求来自 `FORWARDED_ALLOW_IPS`（默认 `127.0.0.1,::1`）中的地址时，uvicorn 才会从 `X-Forwarded-For` 读取客户端 IP。代理运行在其他主机上，或 LightRAG 运行在容器中时，请将其设置为代理的地址。否则每个事件记录的都是代理的 IP，据此封禁的工具会一次性封掉所有客户端。参见 [Nginx 反向代理配置](./LightRAG-API-Server-zh.md#nginx-反向代理配置) 中的“代理后的客户端 IP”。

## 安全事件日志

设置文件路径即可启用：

```bash
SECURITY_LOG_FILE=/var/log/lightrag/security.log
```

启用后，服务器每行追加一个 JSON 对象。如果无法写入该文件，服务器会拒绝启动。这些事件不会写入主日志。

```json
{"ts": "2026-12-23T10:15:30.123+00:00", "event": "login_failed", "client_ip": "203.0.113.9", "principal": "9f2c4e1ab07d5e38", "method": "POST", "route": "/login", "status": 401, "reason": "credentials"}
```

| 字段 | 内容 |
|---|---|
| `ts` | UTC 时间，ISO 8601 格式，精确到毫秒 |
| `event` | 下表中的事件之一 |
| `client_ip` | 服务器看到的客户端地址；传输层没有地址时为 `null` |
| `principal` | 请求所属的主体（见下文）；未知时为 `null` |
| `method` | HTTP 方法 |
| `route` | 路由模板，例如 `/documents/track_status/{track_id}`；请求在匹配路由之前被拒绝时为 `null`。绝不会是原始 URL |
| `status` | 实际发送的 HTTP 状态码 |
| `reason` | 原因，取自固定列表 |

字段顺序是固定的，过滤规则可以依赖它。

| `event` | `reason` | 含义 |
|---|---|---|
| `login_failed` | `credentials` | `/login` 的用户名或密码错误 |
| `login_locked` | `rate_limited` | 因 `LOGIN_MAX_FAILED_ATTEMPTS`，`/login` 返回了 429 |
| `token_invalid` | `signature` | 令牌不是用本服务器的 `TOKEN_SECRET` 签名的 |
| `token_invalid` | `malformed` | Bearer 值不是 JWT，或缺少必需的声明 |
| `token_invalid` | `revoked` | 令牌是真实的，但已不再被接受：账户被删除、密码已更改，或服务器的认证模式已改变 |
| `token_expired` | `expired` | 令牌是真实的，但已过期 |
| `api_key_invalid` | `mismatch` | 发送了错误的 API key，通过 `X-API-Key`，或在 Ollama 和 OpenAI 兼容路由上作为 Bearer 值 |
| `admission_refused` | `capacity` | 上传、文本插入、扫描或重新处理返回了 429 |
| `admission_refused` | `unavailable` | 同样的路由返回了 503 |

每个请求最多写入一个事件。不带任何凭据的请求不写入事件。

`/health` 对所有人都返回 200，只是对无法识别的调用者缩短响应内容，因此该路由上的事件状态码为 200。WebUI 会用已保存的令牌轮询 `/health`，所以下面的封禁示例对 `token_invalid` 要求状态码为 401。

### 主体与个人数据

使用 API key 的请求，`principal` 为 `api_key`；访客为 `guest`；其他情况为 `HMAC-SHA256(TOKEN_SECRET, "lightrag-security-principal-v1" || username)` 的前 16 个十六进制字符。无论账户是否存在，都不会写入原始用户名，也不会写入密码、令牌、密钥、查询文本或文件名。没有 `TOKEN_SECRET`，任何人都无法用日志验证猜测的用户名。

轮换 `TOKEN_SECRET` 会改变所有主体，因此轮换前后的记录无法关联。轮换还会使之前签发的所有令牌以 `token_invalid`、`signature` 失败，因此在用户重新登录之前，请暂停针对该原因的封禁。

在许多司法辖区，`client_ip` 属于个人数据，用户名的带密钥哈希同样如此。请确定需要保留该文件多长时间，并由日志轮转来执行。LightRAG 不会轮转或删除该文件。文件被重命名后，每个 gunicorn worker 都会重新打开它，因此不需要发送信号或重启：

```
# /etc/logrotate.d/lightrag-security
/var/log/lightrag/security.log {
    daily
    rotate 14
    missingok
    notifempty
    compress
    delaycompress
}
```

不要使用 `copytruncate`：复制期间写入的行会丢失。

## 使用 fail2ban 或 CrowdSec 封禁客户端

两个示例针对相同的事件进行封禁：

- `login_failed` 和 `login_locked`
- `api_key_invalid`
- 原因为 `signature` 或 `malformed` 且返回 401 的 `token_invalid`

它们绝不会因 `revoked` 或 `token_expired` 而封禁。修改密码之后，或过了一个长周末，一个打开着的浏览器标签页就会产生这两种事件。`admission_refused` 表示服务器繁忙，而不是客户端有恶意。

请从 [`docs/examples/reverse-proxy`](./examples/reverse-proxy) 安装这些文件。

### fail2ban

```bash
cp docs/examples/reverse-proxy/fail2ban/filter.d/lightrag.conf /etc/fail2ban/filter.d/
cp docs/examples/reverse-proxy/fail2ban/jail.d/lightrag.conf /etc/fail2ban/jail.d/
fail2ban-regex /var/log/lightrag/security.log /etc/fail2ban/filter.d/lightrag.conf
systemctl reload fail2ban
```

该 jail 在 10 分钟内匹配 10 次后，将地址封禁一小时。当 LightRAG 或代理运行在 Docker 中时，封禁必须加到 `DOCKER-USER` 链，因为已发布的端口会绕过 `INPUT`。jail 文件中有对应的配置行。

### CrowdSec

```bash
cp docs/examples/reverse-proxy/crowdsec/acquis.d/lightrag.yaml /etc/crowdsec/acquis.d/
cp docs/examples/reverse-proxy/crowdsec/parsers/s01-parse/lightrag.yaml /etc/crowdsec/parsers/s01-parse/
cp docs/examples/reverse-proxy/crowdsec/scenarios/lightrag-bf.yaml /etc/crowdsec/scenarios/
cscli explain --file /var/log/lightrag/security.log --type lightrag
systemctl reload crowdsec
```

## 按路由开销限流

对整个服务器使用单一限制，要么对会运行 LLM 的查询过于宽松，要么对 WebUI 的状态轮询过于严格。请分为三类：

| 类别 | 路由 | 原因 |
|---|---|---|
| 认证 | `POST /login` | 每次尝试都要执行一次 bcrypt |
| 高开销 | `/query`、`/query/stream`、`/query/data`、`/api/chat`、`/api/generate`、`/v1/chat/completions`、`/documents/upload`、`/documents/text`、`/documents/texts`、`/documents/scan`、`/documents/reprocess_failed`，以及 `/graph/` 下的所有写操作（`entity/create`、`entity/edit`、`entity/delete`、`relation/create`、`relation/edit`、`relation/delete`、`entities/merge`） | 调用 LLM 或嵌入模型，或启动流水线任务 |
| 低开销 | 其他所有路由：`/health`、`/auth-status`、文档列表与状态、图谱读取、WebUI | 最多一次存储读取 |

[`nginx.conf`](./examples/reverse-proxy/nginx.conf) 和 [`traefik.yaml`](./examples/reverse-proxy/traefik.yaml) 按客户端 IP 实现了这些类别。其中的数值是一个团队共用一个地址时的起点。许多用户共用同一 IP 时请调高。

设置了 `LIGHTRAG_API_PREFIX` 时，请在两个文件的路径前加上该前缀。

这些限制按地址统计请求数。它们不能取代 `LOGIN_MAX_FAILED_ATTEMPTS`（按地址和用户名统计失败次数），也不能取代流水线自身的准入限制。

## WAF 规则与自由文本

关于 Linux 的文档会包含 `/etc/passwd`，关于 SQL 的问题会包含 `UNION SELECT`，实体也可能名为 `<script>`。查找这些字符串的规则会拦截合法请求；而对 `/query` 或 `/documents` 完全关闭 WAF，又会同时失去那里的协议、路径和请求头检查。

只排除下列输入，并且只从注入和 XSS 规则组中排除。排除是针对单个输入的，绝不是针对整个路由：同一路由的其他输入仍受检查。在 OWASP Core Rule Set 4 中，这些规则组对应的标签是 `attack-lfi`、`attack-rfi`、`attack-rce`、`attack-injection-php`、`attack-injection-generic`、`attack-injection-java`、`attack-ssrf`、`attack-xss` 和 `attack-sqli`。

| 路由 | 自由文本输入 |
|---|---|
| `POST /query` | `query`, `response_type`, `hl_keywords`, `ll_keywords`, `conversation_history`, `user_prompt` |
| `POST /query/stream` | `query`, `response_type`, `hl_keywords`, `ll_keywords`, `conversation_history`, `user_prompt` |
| `POST /query/data` | `query`, `response_type`, `hl_keywords`, `ll_keywords`, `conversation_history`, `user_prompt` |
| `POST /api/chat` | `messages[].content`, `system`, `options` |
| `POST /api/generate` | `prompt`, `system`, `options` |
| `POST /v1/chat/completions` | `messages[].content` |
| `POST /documents/text` | `text`, `file_source`, `chunking.params` |
| `POST /documents/texts` | `texts`, `file_sources`, `chunking.params` |
| `POST /documents/upload` | `file` |
| `POST /documents/source_check` | `files[].name` |
| `POST /documents/source_conflicts/repair` | `canonical_source_key` |
| `GET /graphs` | `label` |
| `GET /graph/label/search` | `q` |
| `GET /graph/entity/exists` | `name` |
| `POST /graph/entity/create` | `entity_name`, `entity_data` |
| `POST /graph/entity/edit` | `entity_name`, `updated_data` |
| `DELETE /graph/entity/delete` | `entity_name` |
| `POST /graph/entities/merge` | `entities_to_change`, `entity_to_change_into` |
| `POST /graph/relation/create` | `source_entity`, `target_entity`, `relation_data` |
| `POST /graph/relation/edit` | `source_id`, `target_id`, `updated_data` |
| `DELETE /graph/relation/delete` | `source_entity`, `target_entity` |

`[]` 表示列表中的每个元素。键可自由填写的对象类输入（例如 `updated_data` 或 `options`）连同其全部内容一起排除。

OpenAPI schema 中有同样的列表：每个这样的输入都带有 `"x-lightrag-free-text": true`。`/api/chat`、`/api/generate` 和 `/v1/chat/completions` 自行解析请求体，因此 schema 中没有它们的请求体，只能以本表为准。有一个测试保证本表与代码一致。

还要排除 `POST /login` 的 `password`。该表单来自 FastAPI，无法带上标记。

[`crs-exclusions.conf`](./examples/reverse-proxy/crs-exclusions.conf) 包含适用于 ModSecurity 2 和 3 上 OWASP Core Rule Set 4 的这些排除项。请在规则之后加载，文件名为 `RESPONSE-999-EXCLUSION-RULES-AFTER-CRS.conf`。它按名称而不是按路由选择输入，因此只应用于提供 LightRAG 服务的虚拟主机。

该文件之外还有三项设置需要注意：

- Core Rule Set 默认拒绝 `DELETE` 方法，而 LightRAG 用它删除文档、实体和关系。请将它加入 `crs-setup.conf` 中的 `tx.allowed_methods`。
- ModSecurity 只检查不超过 `SecRequestBodyLimit` 的请求体。请将其设置为不小于 `MAX_UPLOAD_SIZE`，否则大文件上传会被拒绝。
- Log4Shell 规则读取原始请求行，因此图谱搜索的文本中包含 `${jndi:` 时仍会被拒绝。
