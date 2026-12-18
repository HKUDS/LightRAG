"""Classifier cases for provider content-moderation verdicts.

One case per entry of the tables in ``lightrag/llm/_error_utils.py`` and per
look-alike in docs/design/LLMContentModeration.md. Bodies follow the providers'
documented shapes. The openai SDK sets ``APIStatusError.body`` to the INNER
error dict (``body.get("error", body)``) and a mid-stream SSE error to a bare
``APIError`` with no status, so both are built here.
"""

import httpx
import pytest
from openai import APIError, APIStatusError

from lightrag.llm._error_utils import is_content_policy_error

pytestmark = pytest.mark.offline

_URL = "https://provider.example/v1/chat/completions"


def _status_error(body: object, status: int = 400, message: str | None = None):
    request = httpx.Request("POST", _URL)
    response = httpx.Response(status_code=status, request=request)
    return APIStatusError(
        message or f"Error code: {status} - {body}", response=response, body=body
    )


def _verdict(code=None, *, status=400, **fields):
    body = {"message": "rejected", **fields}
    if code is not None:
        body["code"] = code
    return _status_error(body, status)


@pytest.mark.parametrize(
    "error",
    [
        # DashScope: one entry, every spelling (normalization).
        pytest.param(_verdict("data_inspection_failed"), id="dashscope-compat"),
        pytest.param(_verdict("DataInspectionFailed"), id="dashscope-native"),
        pytest.param(
            _verdict("InternalError.Algo.DataInspectionFailed"),
            id="dashscope-dotted-suffix-pattern",
        ),
        pytest.param(_verdict("CustomRoleBlocked"), id="dashscope-custom-rule"),
        pytest.param(_verdict("content_filter"), id="azure-code"),
        pytest.param(_verdict("invalid_prompt"), id="openai-invalid-prompt"),
        # Zhipu's code is a string on the wire; an int must match too.
        pytest.param(_verdict(1301), id="zhipu-1301-int"),
        pytest.param(_verdict("image_url_unsafe"), id="qianfan-image-url"),
        pytest.param(_verdict("system_unsafe", status=403), id="qianfan-system-403"),
        pytest.param(_verdict("user_setting_unsafe", status=403), id="qianfan-user"),
        pytest.param(_verdict("functions_unsafe", status=403), id="qianfan-functions"),
        pytest.param(
            _verdict("SensitiveContentDetected.SevereViolation"),
            id="ark-sensitive-family",
        ),
        pytest.param(_verdict("OutputImageRiskDetection"), id="ark-risk-family"),
        pytest.param(_verdict(type="content_filter"), id="kimi-type"),
        pytest.param(_verdict("bad_request", type="unsafe_request"), id="qianfan-type"),
        pytest.param(
            _verdict(403, status=403, metadata={"reasons": ["violence"]}),
            id="openrouter-reasons",
        ),
        pytest.param(
            _verdict(403, status=403, metadata={"flagged_input": "..."}),
            id="openrouter-flagged-input",
        ),
        pytest.param(
            _verdict(type="invalid_request_error", message="Content Exists Risk"),
            id="deepseek-message-phrase",
        ),
        pytest.param(
            _status_error({"error": {"code": "data_inspection_failed"}}),
            id="nested-envelope",
        ),
        # A proxy that flattened the body: the slug survives in the message.
        pytest.param(
            _status_error(
                {"message": "<400> InternalError.Algo.DataInspectionFailed: ..."}
            ),
            id="body-message-slug",
        ),
        pytest.param(
            _status_error(
                None, message="Error code: 400 - {'code': 'data_inspection_failed'}"
            ),
            id="rendered-message",
        ),
        # DashScope streaming: a bare APIError (no status) with the inner dict.
        pytest.param(
            APIError(
                "Output data may contain inappropriate content.",
                request=httpx.Request("POST", _URL),
                body={
                    "code": "data_inspection_failed",
                    "type": "invalid_request_error",
                },
            ),
            id="mid-stream-apierror",
        ),
    ],
)
def test_policy_verdict_is_detected(error):
    assert is_content_policy_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        # DashScope moderation-service failures and media errors.
        pytest.param(
            _verdict("InternalError.DataInspection"), id="dashscope-service-outage"
        ),
        pytest.param(
            _verdict("InvalidParameter.DataInspection"), id="dashscope-media-error"
        ),
        # A 5xx or 429 is never a verdict, even when its body names one:
        # outages and throttling must keep their retry behaviour.
        pytest.param(
            _verdict("data_inspection_failed", status=500), id="status-gate-5xx"
        ),
        pytest.param(
            _verdict("data_inspection_failed", status=429), id="status-gate-429"
        ),
        # Ark's moderation-service failure is a 400 too.
        pytest.param(_verdict("ContentSecurityDetectionError"), id="ark-service-error"),
        pytest.param(
            _verdict(type="invalid_request_error", param="temperature"),
            id="generic-400",
        ),
        pytest.param(
            _verdict(403, status=403, metadata={"provider_name": "x"}),
            id="plain-403-metadata-without-reasons",
        ),
        pytest.param(_status_error("plain text error page"), id="non-dict-body"),
        # "content_filter" appears in Azure annotation payloads; the message
        # fallback must never match that word.
        pytest.param(
            _status_error(
                None,
                message="prompt_filter_results content_filter={'filtered': False}",
            ),
            id="content-filter-word-in-message",
        ),
    ],
)
def test_non_verdict_is_not_detected(error):
    assert is_content_policy_error(error) is False
