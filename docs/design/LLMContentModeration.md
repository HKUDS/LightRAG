# LLM content-moderation verdicts

The LLM bindings raise `lightrag.exceptions.ContentPolicyViolationError` when a
provider's moderation layer has rejected the request or stopped the output. The
error is absent from every retry predicate: a verdict on the same input comes
back the same at full price, and retrying an output-side stop buys another full
generation for a small chance of a different sample. This page records which
wire signals count as a verdict, which look-alikes do not, and the residues the
design accepts.

## Rules

1. **Only documented, structured signals classify**: an error `code` or `type`,
   a `finish_reason` / `stop_reason` / `block_reason`, or a provider's
   moderation metadata. A free-text message is matched only for a provider that
   documents no code (DeepSeek), and only on a fixed phrase.
2. **Moderation-service failures are not verdicts.** They keep the retry
   behaviour of their HTTP status. The error classifier
   (`lightrag/llm/_error_utils.py::is_content_policy_error`) therefore only looks
   at HTTP 400 and 403 errors and at errors with no status (a mid-stream SSE
   error the OpenAI SDK raises as a bare `APIError`). 5xx and 429 never match.
3. **Flagged partial text is never returned or cached.** A moderation stop is not
   caller-budget truncation, so the `TruncatedResponse` salvage path does not
   apply.
4. A provider whose signal location or HTTP status is undocumented is **not**
   classified. Its errors keep their existing type.

## OpenAI-compatible endpoints (`openai.py`, `openai_responses.py`, Azure)

`openai.py` serves every OpenAI-compatible `base_url`, so its tables cover the
providers reached that way. Codes are compared case-insensitively with `_` and
`-` removed and dots kept, so `data_inspection_failed` equals
`DataInspectionFailed`, while the outage code `InternalError.DataInspection`
stays distinct from the verdict `InternalError.Algo.DataInspectionFailed`.

| Provider | Signal | Source |
|---|---|---|
| Aliyun DashScope | HTTP 400 `code` `data_inspection_failed` (compatible mode) / `DataInspectionFailed`, `InternalError.Algo.DataInspectionFailed` (native); `CustomRoleBlocked` (custom rule) | https://help.aliyun.com/zh/model-studio/error-code |
| Aliyun DashScope, streaming | HTTP 200, then an SSE event with a top-level `"error"` object carrying the same `code`. The OpenAI SDK raises it mid-iteration as `APIError` with the inner object as `body`. Classify on `code`; `type` varies (`invalid_request_error`, `data_inspection_failed`). | dashscope-sdk-python `tests/test_sse.py` |
| Azure OpenAI | HTTP 400 `code` `content_filter`; `finish_reason` `content_filter`, where partial text is possible | https://learn.microsoft.com/azure/ai-foundry/openai/concepts/content-filter |
| OpenAI | HTTP 400 `code` `invalid_prompt` (usage-policy flag, reasoning models). Not on the official error page, only in status incidents and staff forum replies. It is classified anyway because a 400 is not retried either way. | status.openai.com |
| OpenAI | `finish_reason` `content_filter`; Responses `incomplete_details.reason` `content_filter` | openai-python `types/chat/chat_completion.py`, `types/responses/response.py` |
| Zhipu (compatible endpoint) | HTTP 400 `code` `1301`; `finish_reason` `sensitive` | https://docs.bigmodel.cn/cn/faq/api-code |
| Volcengine Ark (Doubao) | HTTP 400 `code` matching `*SensitiveContentDetected*` (with `Input*` / `Output*` prefixes and `.SevereViolation`, `.Violence`, `.PolicyViolation`, `.PrivacyInformation`, `.DeepFake` suffixes) or `Input*RiskDetection` / `Output*RiskDetection`; `finish_reason` `content_filter` | https://docs.volcengine.com/docs/82379/1299023 |
| Moonshot / Kimi | HTTP 400 `error.type` `content_filter` | https://platform.kimi.com/docs/api/errors.md |
| Baidu Qianfan v2 | `error.type` `unsafe_request`; `code` `image_url_unsafe` (400), `system_unsafe` / `user_setting_unsafe` / `functions_unsafe` (403); `finish_reason` `content_filter` | https://cloud.baidu.com/doc/qianfan-api/s/3m7of64lb |
| DeepSeek | HTTP 400 with message `Content Exists Risk` (no documented code); `finish_reason` `content_filter`. Only when the request opts in with `safety_check`. | https://api-docs.deepseek.com/zh-cn/guides/safety.md |
| MiniMax | `finish_reason` `content_filter` | https://platform.minimax.cn/docs/api-reference/text-chat.md |
| Tencent Hunyuan | `finish_reason` `sensitive` (native API; not stated for the compatible endpoint) | https://cloud.tencent.com/document/api/1729/105701 |
| OpenRouter | HTTP 403 whose `error.metadata` carries `reasons` / `flagged_input` | https://openrouter.ai/docs/api-reference/errors |

The moderation `finish_reason` set is `{"content_filter", "sensitive"}`
(`CONTENT_POLICY_FINISH_REASONS`). It is checked on every stream chunk before the
empty-delta skip, and on the non-streaming response before the truncation
return.

## Native bindings

| Binding | Signal |
|---|---|
| `anthropic.py` | `stop_reason` `refusal` (non-streaming, or on `message_delta` when streaming), with `stop_details.category` in the message when present. Anthropic documents that re-sending a refused request usually gets another refusal. Source: https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback |
| `gemini.py` | `prompt_feedback.block_reason`: any value except the unspecified default, `OTHER` included (an input block of unknown cause). `finish_reason`: `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `IMAGE_SAFETY`, `IMAGE_PROHIBITED_CONTENT`, `IMAGE_RECITATION`, `MODEL_ARMOR`, `ESCALATION`, `PUP_LIMITED_DISABLED`. Source: Gemini and Vertex `GenerateContentResponse` references, google-genai `types.py` |
| `bedrock.py` | `stopReason` `content_filtered` is always a verdict. `guardrail_intervened` depends on the guardrail trace: any assessment `BLOCKED` is a block; at least one `ANONYMIZED` and no `BLOCKED` is usable masked output; a trace that is absent, empty or all `NONE` fails closed. When streaming, the trace is on the `metadata` event. Source: Converse API reference, guardrail assessment shapes |
| `zhipu.py` | HTTP 400 body `{"error": {"code": "1301"}}` (zai-sdk exposes it only through the raw response); `finish_reason` `sensitive` |

## Look-alikes that are not verdicts

- DashScope `InternalError.DataInspection` (500), `internal_error.data_inspection`
  (502), `timeout.data_inspection` (504) and `throttling.data_inspection` (429)
  are moderation-service failures and throttling. `InvalidParameter.DataInspection`
  and the other "during the data inspection process" 400s are media
  download/decode failures.
- Volcengine Ark `ContentSecurityDetectionError` is an HTTP 400, but it means the
  moderation service call failed. That is why the Ark rule is a code family, not
  "400 plus a Sensitive/Security substring".
- Azure streaming chunks with `prompt_filter_results` / `content_filter_results`
  and no choices are annotations. A 200 carrying
  `content_filter_results.error.code` `content_filter_error` is a filter outage
  on an unfiltered success. The word `content_filter` is therefore never
  matched in a message.
- Zhipu `finish_reason` `network_error` is an inference fault. It raises the
  retryable `TransientZhipuResponseError`. Zhipu's `content_filter[]` metadata
  on a successful response is not a verdict.
- Gemini `finish_reason` `OTHER`, `LANGUAGE`, `MALFORMED_*`, `UNEXPECTED_TOOL_CALL`,
  `TOO_MANY_TOOL_CALLS`, `NO_IMAGE` and `IMAGE_OTHER`.
- OpenAI Responses `incomplete_details.reason` `max_messages` / `steered` (they
  stay the retryable `InvalidResponseError`). A model-written refusal
  (`message.refusal`, Responses `refusal` part) is `ResponseRefusedError`, not a
  moderation verdict.
- Baidu Qianfan `flag` `1` (low risk, the conversation continues), and MiniMax
  `output_sensitive: true` with a zero `base_resp.status_code`.
- A plain 403 (permissions) on OpenRouter or Qianfan: it carries no moderation
  metadata or code.

## Accepted residues

- **Streaming may raise after text was yielded.** A yielded chunk cannot be
  taken back. The error tells the consumer the answer is flagged or incomplete.
- **A non-empty `content_filter` stop fails the document.** Before, the partial
  text was indexed as if complete. Now the document is `FAILED` with the
  provider's reason, and a manual retry fails the same way until the input is
  changed. Baidu Qianfan also uses `content_filter` for output that was masked
  (`**`) or replaced by a canned reply; it raises too, because neither is the
  model's answer.
- **Bedrock `guardrail_intervened` without a trace fails closed.** Guardrails are
  opt-in (`guardrailConfig` in the request), and without `trace` a masking
  intervention looks the same as a block, whose output is the guardrail's canned
  blocked message. Indexing that message as content is silent corruption. A
  typed error that tells the operator to set `guardrailConfig.trace="enabled"`
  is recoverable.
- **Output-side verdicts are not strictly deterministic.** A fresh sample might
  pass, Gemini `RECITATION` in particular, where Google suggests a higher
  temperature or a more distinctive prompt. Not retrying trades that chance for
  never paying two more full generations on the common outcome.

## Not classified (undocumented or ambiguous)

- Mistral guardrails: the request opts in, and with `block_on_error` a server
  error also returns the same 403, so a verdict cannot be told from an outage.
- MiniMax `base_resp.status_code` 1026 / 1027, iFlytek Spark 10013 / 10014 / 10019
  and SiliconFlow: the field or HTTP status that carries them is undocumented.
- Embedding-path moderation: an embedding 400 already fails fast.
