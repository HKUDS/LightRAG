"""PaddleOCRVLRawClient against a mocked ``/layout-parsing`` service.

The response shape is the one a PaddleX ``PaddleOCR-VL-1.6`` service returns
(``prunedResult`` + ``markdown.images`` per page). No test existed for this
engine; the MinerU/Docling client tests drive different protocols.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from lightrag.parser.external._manifest import load_manifest
from lightrag.parser.external.paddleocr_vl import client as client_mod
from lightrag.parser.external.paddleocr_vl import is_bundle_valid
from lightrag.parser.external.paddleocr_vl.client import PaddleOCRVLRawClient

pytestmark = pytest.mark.offline

ENDPOINT = "http://paddle.test:8080"
IMAGE_KEY = "imgs/img_in_image_box_215_161_1006_312.jpg"
IMAGE_BYTES = b"\xff\xd8\xffjpeg-bytes"


def _service_body() -> dict:
    page = {
        "prunedResult": {
            "width": 1224,
            "height": 1584,
            "parsing_res_list": [
                {
                    "block_label": "image",
                    "block_content": "",
                    "block_bbox": [215, 161, 1006, 312],
                }
            ],
        },
        "markdown": {
            "text": f'<img src="{IMAGE_KEY}" alt="Image" />',
            "images": {
                IMAGE_KEY: base64.b64encode(IMAGE_BYTES).decode(),
                # Only the basename is used; one that is not a plain file
                # name (here "..") is skipped, so nothing leaves the bundle.
                "imgs/..": base64.b64encode(b"x").decode(),
            },
        },
        "outputImages": {"layout": "aGVhdnk="},
    }
    return {
        "logId": "log-1",
        "errorCode": 0,
        "errorMsg": "Success",
        "result": {"layoutParsingResults": [page], "dataInfo": {"numPages": 1}},
    }


def _mock_service(monkeypatch, handler) -> None:
    real_client = httpx.AsyncClient

    def factory(*args, **kwargs):
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(client_mod.httpx, "AsyncClient", factory)


@pytest.fixture
def source(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("PADDLEOCR_VL_ENDPOINT", ENDPOINT + "/")
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.5 test")
    return path


async def test_download_writes_bundle_request_and_manifest(
    tmp_path, source, monkeypatch
):
    monkeypatch.setenv("PADDLEOCR_VL_USE_CHART_RECOGNITION", "true")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_service_body())

    _mock_service(monkeypatch, handler)
    raw_dir = tmp_path / "paper.paddleocr_vl_raw"

    manifest = await PaddleOCRVLRawClient().download_into(
        raw_dir, source, upload_name="paper.pdf"
    )

    # One request, to the trimmed endpoint, carrying the file and switches.
    assert [str(r.url) for r in requests] == [ENDPOINT + "/layout-parsing"]
    sent = json.loads(requests[0].content)
    assert base64.b64decode(sent["file"]) == source.read_bytes()
    assert sent["fileType"] == 0
    assert sent["visualize"] is False and sent["restructurePages"] is False
    assert sent["useChartRecognition"] is True
    assert sent["useDocUnwarping"] is False

    # The image is decoded into the bundle and the page points at it; the
    # escaping name and the visualization are gone.
    stored = json.loads((raw_dir / "paper.json").read_text(encoding="utf-8"))
    page = stored["layoutParsingResults"][0]
    assert page["markdown"]["images"] == {
        IMAGE_KEY: "images/p1/img_in_image_box_215_161_1006_312.jpg"
    }
    assert "outputImages" not in page
    assert (
        raw_dir / "images/p1/img_in_image_box_215_161_1006_312.jpg"
    ).read_bytes() == IMAGE_BYTES
    assert [p.name for p in (raw_dir / "images").rglob("*") if p.is_file()] == [
        "img_in_image_box_215_161_1006_312.jpg"
    ]

    loaded = load_manifest(raw_dir, expected_engine="paddleocr_vl")
    assert loaded is not None and loaded.critical_file.path == "paper.json"
    assert manifest.task_id == "log-1"
    assert manifest.endpoint_signature == ENDPOINT
    # The bundle just written is a cache hit for the same source and settings.
    assert is_bundle_valid(raw_dir, source)


@pytest.mark.parametrize(
    "status, body, error, message",
    [
        (
            200,
            {"errorCode": 500, "errorMsg": "model crashed"},
            RuntimeError,
            "model crashed",
        ),
        (503, {"errorCode": 503, "errorMsg": "busy"}, RuntimeError, "HTTP 503"),
        (
            200,
            {"errorCode": 0, "result": {"layoutParsingResults": []}},
            RuntimeError,
            "no pages",
        ),
        # A ReadTimeout is an httpx.RequestError: it must still reach the
        # operator as a timeout that names the setting to raise.
        (None, None, TimeoutError, "PADDLEOCR_VL_TIMEOUT"),
    ],
    ids=["service-error", "http-error", "no-pages", "read-timeout"],
)
async def test_service_failures_raise(
    tmp_path, source, monkeypatch, status, body, error, message
):
    def handler(request: httpx.Request) -> httpx.Response:
        if status is None:
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(status, json=body)

    _mock_service(monkeypatch, handler)
    raw_dir = tmp_path / "paper.paddleocr_vl_raw"

    with pytest.raises(error, match=message):
        await PaddleOCRVLRawClient().download_into(raw_dir, source)

    assert not (raw_dir / "_manifest.json").exists()


async def test_unsupported_suffix_is_refused_before_any_request(
    tmp_path, source, monkeypatch
):
    calls: list[httpx.Request] = []
    _mock_service(
        monkeypatch, lambda request: calls.append(request) or httpx.Response(200)
    )
    docx = tmp_path / "notes.docx"
    docx.write_bytes(b"PK")

    with pytest.raises(ValueError, match="PDF or an image"):
        await PaddleOCRVLRawClient().download_into(tmp_path / "raw", docx)

    assert calls == []
