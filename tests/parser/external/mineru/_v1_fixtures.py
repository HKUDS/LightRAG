"""Hand-authored MinerU 4.0 V1 protocol fixtures (docvortex.middle schema 2.0).

Shared by the client protocol tests and the full-chain e2e regression. The
middle envelope is original (not copied from MinerU/DocVortex test data); it
exercises the block types the IR builder consumes: doc_title, text, table
(HTML body), image (materialized images/ bytes), equation (latex) and list.
"""

from __future__ import annotations

import io
import json
import zipfile

V1_IMAGE_REL = "images/page_1_image_0.png"
V1_IMAGE_BYTES = b"\x89PNG\r\n\x1a\nv1-image-bytes"
V1_TABLE_HTML = (
    '<table><thead><tr><th rowspan="2">Metric</th>'
    '<th colspan="2">Score</th></tr><tr><th>A</th><th>B</th></tr></thead>'
    "<tbody><tr><td>Accuracy</td><td>91%</td><td>93%</td></tr></tbody></table>"
)


def _span(text: str) -> dict:
    return {"type": "text", "content": text, "styles": []}


def v1_middle_json() -> dict:
    """A realistic two-page schema-2.0 middle envelope."""
    return {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "metadata": {
            "file_suffix": "pdf",
            "producer": {"name": "mineru", "version": "4.0.12"},
        },
        "extensions": {"mineru": {"tier": "standard", "parse_mode": "auto"}},
        "is_full_document": True,
        "pages": [
            {
                "page_idx": 0,
                "blocks": [
                    {
                        "type": "doc_title",
                        "index": 0,
                        "bbox": [0.1, 0.1, 0.9, 0.18],
                        "content": [_span("1 Introduction")],
                    },
                    {
                        "type": "text",
                        "index": 1,
                        "bbox": [0.1, 0.22, 0.9, 0.4],
                        "content": [_span("Body paragraph.")],
                    },
                    {
                        "type": "table",
                        "index": 2,
                        "bbox": [0.1, 0.45, 0.9, 0.7],
                        "content": [
                            {
                                "type": "table_body",
                                "index": 0,
                                "content": V1_TABLE_HTML,
                                "image_path": "",
                            },
                            {
                                "type": "table_caption",
                                "index": 1,
                                "content": [_span("Tbl")],
                            },
                        ],
                    },
                ],
            },
            {
                "page_idx": 1,
                "blocks": [
                    {
                        "type": "image",
                        "index": 0,
                        "bbox": [0.2, 0.2, 0.8, 0.6],
                        "content": [
                            {
                                "type": "image_body",
                                "index": 0,
                                "content": "",
                                "image_path": V1_IMAGE_REL,
                            },
                            {
                                "type": "image_caption",
                                "index": 1,
                                "content": [_span("Fig 1")],
                            },
                        ],
                    },
                    {
                        "type": "equation",
                        "index": 1,
                        "bbox": [0.2, 0.65, 0.8, 0.75],
                        "content": "E = mc^2",
                        "image_path": "",
                    },
                    {
                        "type": "list",
                        "index": 2,
                        "bbox": [0.1, 0.8, 0.9, 0.95],
                        "sub_type": "text",
                        "content": [
                            {
                                "type": "text",
                                "index": 0,
                                "content": [_span("item one")],
                            },
                            {
                                "type": "text",
                                "index": 1,
                                "content": [_span("item two")],
                            },
                        ],
                    },
                ],
            },
        ],
    }


def v1_result_zip(middle: dict | None = None) -> bytes:
    """A self-contained 4.0 V1 result zip (no content_list.json — rendered locally)."""
    middle = v1_middle_json() if middle is None else middle
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("middle_json.json", json.dumps(middle, ensure_ascii=False))
        zf.writestr("markdown.md", "# 1 Introduction\n\nBody paragraph.\n")
        zf.writestr("structured_content.json", json.dumps({"pages": []}))
        zf.writestr(V1_IMAGE_REL, V1_IMAGE_BYTES)
    return buf.getvalue()
