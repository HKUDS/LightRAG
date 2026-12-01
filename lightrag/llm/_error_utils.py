"""Shared classification of OpenAI-style API errors.

Lives outside ``lightrag/llm/openai.py`` so consumers that only need the
classification -- e.g. ``lightrag.parser.docx.utils``, which treats the
``openai`` package as an optional dependency -- can import it without pulling
in the binding's own imports (``tiktoken``, ``numpy``, and the ``pipmaster``
auto-install of ``openai`` at module import time).

Deliberately dependency-free: it inspects only the parsed error envelope and
the rendered message, never an exception class, so the caller decides which
exception types the check applies to.
"""

from __future__ import annotations

import re

# HTTP 429 has two distinct meanings and only one of them is transient.
#
# - LiteLLM Proxy reports an exhausted spend budget as 429 with
#   ``type == "budget_exceeded"`` (``litellm.proxy._types.ProxyErrorTypes``).
# - OpenAI reports an exhausted account quota as 429 with
#   ``type == "insufficient_quota"``.
#
# Neither clears on its own -- an operator has to raise or reset the budget, or
# top up billing -- so backing off and retrying only burns the retry window and
# then buries the one actionable message behind a ``tenacity.RetryError``.
PERMANENT_RATE_LIMIT_ERROR_TYPES = frozenset(
    {
        "budget_exceeded",
        "insufficient_quota",
    }
)


def is_permanent_rate_limit_error(error: BaseException) -> bool:
    """Report whether a 429 is a permanent spend stop rather than a throttle.

    The OpenAI SDK unwraps the JSON error envelope before constructing the
    exception (``data = body.get("error", body)`` in ``_make_status_error``),
    so ``error.body`` is normally the inner object -- but proxies and SDK
    versions differ, so both shapes are probed, with a substring check on the
    rendered message as a last resort. The type slugs are specific enough that
    a false positive would have to name one of them verbatim.
    """
    body = getattr(error, "body", None)
    candidates = [body]
    if isinstance(body, dict):
        candidates.append(body.get("error"))
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        error_type = candidate.get("type")
        if (
            isinstance(error_type, str)
            and error_type.strip().lower() in PERMANENT_RATE_LIMIT_ERROR_TYPES
        ):
            return True
    rendered = str(error).lower()
    return any(slug in rendered for slug in PERMANENT_RATE_LIMIT_ERROR_TYPES)


# Provider content-moderation verdicts, by where the provider puts them. The
# per-provider sources and the look-alike signals that must NOT match are in
# docs/design/LLMContentModeration.md; keep the two in step.
#
# Codes are compared after ``_normalize_code`` (lower case, ``_`` and ``-``
# removed, dots kept), so ``data_inspection_failed`` and ``DataInspectionFailed``
# are one entry and a dotted outage code such as ``InternalError.DataInspection``
# stays distinct from the verdict ``...DataInspectionFailed``.
_CONTENT_POLICY_ERROR_CODES = frozenset(
    {
        "customroleblocked",  # Aliyun DashScope custom moderation rule
        "contentfilter",  # Azure OpenAI
        "invalidprompt",  # OpenAI usage-policy prompt flag
        "1301",  # Zhipu OpenAI-compatible endpoint
        "imageurlunsafe",  # Baidu Qianfan v2
        "systemunsafe",  # Baidu Qianfan v2 (HTTP 403)
        "usersettingunsafe",  # Baidu Qianfan v2 (HTTP 403)
        "functionsunsafe",  # Baidu Qianfan v2 (HTTP 403)
    }
)

# Aliyun DashScope ``data_inspection_failed`` / ``DataInspectionFailed`` and its
# dotted native variants (``InternalError.Algo.DataInspectionFailed``), then the
# Volcengine Ark families: ``SensitiveContentDetected`` with its
# ``Input*`` / ``Output*`` prefixes and ``.Violence`` style suffixes, and
# ``Input*RiskDetection`` / ``Output*RiskDetection``. ``ContentSecurityDetectionError``
# (the moderation service call failed) matches none of them, deliberately.
_CONTENT_POLICY_ERROR_CODE_PATTERN = re.compile(
    r"datainspectionfailed$"
    r"|sensitivecontentdetected"
    r"|^(?:input|output)[a-z]*riskdetection(?:\.|$)"
)

# ``error.type`` verdicts: Moonshot/Kimi ``content_filter``, Baidu Qianfan v2
# ``unsafe_request``.
_CONTENT_POLICY_ERROR_TYPES = frozenset({"contentfilter", "unsaferequest"})

# Message phrases, for providers whose verdict carries no code (DeepSeek's
# "Content Exists Risk") and for proxies that flatten the body into the
# message. "content_filter" is deliberately NOT one: that word appears in Azure
# annotation payloads (prompt_filter_results), which are not verdicts.
_CONTENT_POLICY_MESSAGE_PHRASES = (
    "data_inspection_failed",
    "datainspectionfailed",
    "content exists risk",
)

# Only rejections of the request itself can be verdicts. 5xx and 429 bodies
# carry moderation-SERVICE failures (DashScope ``InternalError.DataInspection``,
# ``timeout.data_inspection``, ``throttling.data_inspection``) that must keep
# their retry behaviour. An error with no status (a mid-stream SSE error the
# OpenAI SDK raises as a bare ``APIError``) is checked as well.
_CONTENT_POLICY_STATUS_CODES = frozenset({400, 403})

# ``finish_reason`` values that mean provider moderation stopped the output:
# ``content_filter`` (OpenAI, Azure, DeepSeek, Volcengine Ark, MiniMax, Baidu
# Qianfan) and ``sensitive`` (Zhipu, Tencent Hunyuan).
CONTENT_POLICY_FINISH_REASONS = frozenset({"content_filter", "sensitive"})


def _normalize_code(value: object) -> str:
    return str(value or "").strip().lower().replace("_", "").replace("-", "")


def _is_policy_envelope(candidate: dict) -> bool:
    code = _normalize_code(candidate.get("code"))
    if code in _CONTENT_POLICY_ERROR_CODES or (
        code and _CONTENT_POLICY_ERROR_CODE_PATTERN.search(code)
    ):
        return True
    if _normalize_code(candidate.get("type")) in _CONTENT_POLICY_ERROR_TYPES:
        return True
    # OpenRouter: a moderation flag is a 403 whose metadata names the reasons;
    # a plain permission 403 carries no such metadata.
    metadata = candidate.get("metadata")
    if isinstance(metadata, dict) and (
        metadata.get("reasons") or metadata.get("flagged_input")
    ):
        return True
    message = str(candidate.get("message") or "").lower()
    return any(phrase in message for phrase in _CONTENT_POLICY_MESSAGE_PHRASES)


def is_content_policy_error(error: BaseException) -> bool:
    """Report whether an API error is a provider content-moderation verdict.

    Only HTTP 400 / 403 errors, or errors with no status (a mid-stream SSE
    error raised as a bare ``APIError``), can match; 5xx and 429 never do,
    because those carry moderation-service outages and throttling that must
    stay retryable. The verdict is read from ``error.body`` (both the
    unwrapped inner object and the ``{"error": {...}}`` envelope are probed):
    a known ``code`` or code family, a known ``type``, OpenRouter's moderation
    ``metadata``, or a known message phrase. With no dict body, the rendered
    message is matched on the phrases only.

    The table of providers, their signals and the look-alikes that must not
    match is docs/design/LLMContentModeration.md.
    """
    status_code = getattr(error, "status_code", None)
    if status_code is not None and status_code not in _CONTENT_POLICY_STATUS_CODES:
        return False
    body = getattr(error, "body", None)
    candidates = [body]
    if isinstance(body, dict):
        candidates.append(body.get("error"))
    for candidate in candidates:
        if isinstance(candidate, dict) and _is_policy_envelope(candidate):
            return True
    if isinstance(body, dict):
        return False
    rendered = str(error).lower()
    return any(phrase in rendered for phrase in _CONTENT_POLICY_MESSAGE_PHRASES)
