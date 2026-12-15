"""Full-chain MinerU 4.0 ``local_v1`` regression (the issue's output-format regression).

Drives ``get_parser("mineru").parse`` with a fake httpx serving the REAL V1
protocol and a realistic 4.0 zip, so the whole chain runs end to end:
upload -> parse job -> poll -> zip download -> local render of
``middle_json.json`` -> IR builder -> sidecar. Proves headings, table HTML,
image asset bytes, equation latex, 1-based page anchors and the written
sidecar all survive the new mode. The fake httpx framework and V1 dispatcher
are reused from ``test_client``; the LightRAG harness from
``test_parse_mineru_sidecar`` (whose own tests stub ``download_into`` and so
cannot exercise the real protocol).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from lightrag.constants import FULL_DOCS_FORMAT_LIGHTRAG
from tests.parser.external.mineru._v1_fixtures import (
    V1_IMAGE_BYTES,
    V1_IMAGE_REL,
    V1_TABLE_HTML,
)
from tests.parser.external.mineru.test_client import (
    _CURRENT,
    _FakeAsyncClient,
    _FakeConnectError,
    _FakeRequestError,
    _LocalV1Dispatcher,
    _V1_ENDPOINT,
)
from tests.parser.external.mineru.test_parse_mineru_sidecar import (
    _new_rag,
    _parse_via_registry,
)

pytestmark = pytest.mark.offline


@pytest.fixture
def fake_httpx(monkeypatch: pytest.MonkeyPatch) -> type:
    import lightrag.parser.external.mineru.client as mod

    fake = type(
        "FakeHttpx",
        (),
        {
            "AsyncClient": _FakeAsyncClient,
            "Timeout": lambda *a, **k: None,
            "RequestError": _FakeRequestError,
            "ConnectError": _FakeConnectError,
        },
    )
    monkeypatch.setattr(mod, "httpx", fake)

    async def _instant_sleep(_t: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _instant_sleep)
    return fake


def test_local_v1_full_chain_emits_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_httpx: type
) -> None:
    async def _run() -> None:
        monkeypatch.setenv("MINERU_API_MODE", "local_v1")
        monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", _V1_ENDPOINT)
        monkeypatch.setenv("MINERU_API_TOKEN", "token-v1")
        monkeypatch.setenv("MINERU_POLL_INTERVAL_SECONDS", "0")

        async def _noop_archive(_p: str) -> None:
            return None

        import lightrag.pipeline as pipeline_module

        monkeypatch.setattr(
            pipeline_module,
            "archive_docx_source_after_full_docs_sync",
            _noop_archive,
        )

        input_dir = tmp_path / "inputs" / "ws"
        input_dir.mkdir(parents=True)
        src = input_dir / "demo.pdf"
        src.write_bytes(b"PDFPDF" * 256)

        dispatcher = _LocalV1Dispatcher()
        _CURRENT.dispatcher = dispatcher

        rag = _new_rag(tmp_path)
        await rag.initialize_storages()
        try:
            doc_id = "doc-abcdef0123456789abcdef0123456789"
            await rag.doc_status.upsert(
                {
                    doc_id: {
                        "status": "PARSING",
                        "content_summary": "",
                        "content_length": 0,
                        "chunks_count": 0,
                        "chunks_list": [],
                        "created_at": "2026-05-15T00:00:00+00:00",
                        "updated_at": "2026-05-15T00:00:00+00:00",
                        "file_path": "demo.pdf",
                        "track_id": "trk",
                        "content_hash": "",
                        "metadata": {},
                    }
                }
            )
            monkeypatch.setattr(
                rag, "_resolve_source_file_for_parser", lambda _p: str(src)
            )

            parsed = await _parse_via_registry(
                rag, "mineru", doc_id=doc_id, file_path="demo.pdf", content_data={}
            )

            # The real V1 protocol ran (not a stubbed download).
            assert any(method == "PUT" for method, _ in dispatcher.calls)
            assert dispatcher.job_json is not None
            assert dispatcher.polls >= 1

            parsed_dir = Path(parsed["blocks_path"]).parent
            assert parsed["parse_format"] == FULL_DOCS_FORMAT_LIGHTRAG
            assert parsed_dir.name == "demo.pdf.parsed"
            files = {p.name for p in parsed_dir.iterdir() if p.is_file()}
            assert "demo.blocks.jsonl" in files
            assert "demo.tables.json" in files
            assert "demo.drawings.json" in files
            assert "demo.equations.json" in files

            # Image asset bytes materialized into the sidecar assets dir.
            asset = parsed_dir / "demo.blocks.assets" / Path(V1_IMAGE_REL).name
            assert asset.read_bytes() == V1_IMAGE_BYTES

            lines = (parsed_dir / "demo.blocks.jsonl").read_text().splitlines()
            meta = json.loads(lines[0])
            rows = [json.loads(line) for line in lines[1:]]
            assert meta["doc_title"] == "1 Introduction"
            contents = " ".join(row.get("content", "") for row in rows)
            assert "# 1 Introduction" in contents
            assert '<table id="tb-' in contents
            assert 'format="html"' in contents
            assert 'rowspan="2"' in contents

            # Table HTML preserved verbatim (merged cells survive).
            tables = json.loads((parsed_dir / "demo.tables.json").read_text())["tables"]
            (_, table_item) = next(iter(tables.items()))
            assert table_item["format"] == "html"
            assert table_item["content"] == V1_TABLE_HTML

            # Equation latex preserved.
            equations = json.loads((parsed_dir / "demo.equations.json").read_text())[
                "equations"
            ]
            (_, equation_item) = next(iter(equations.items()))
            assert equation_item["content"] == "E = mc^2"

            # 1-based page anchors (middle page_idx 0/1 -> "1"/"2").
            anchors = {
                p.get("anchor")
                for row in rows
                for p in row.get("positions") or []
            }
            assert "1" in anchors and "2" in anchors

            # Raw bundle preserved with the locally rendered content_list.
            raw_dir = parsed_dir.parent / "demo.pdf.mineru_raw"
            assert (raw_dir / "content_list.json").is_file()
            assert (raw_dir / "middle_json.json").is_file()
            manifest = json.loads((raw_dir / "_manifest.json").read_text())
            assert manifest["api_mode"] == "local_v1"
            assert manifest["task_id"] == "job-1"
        finally:
            await rag.finalize_storages()

    asyncio.new_event_loop().run_until_complete(_run())
