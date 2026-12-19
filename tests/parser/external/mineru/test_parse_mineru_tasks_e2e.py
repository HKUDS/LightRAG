"""Full-chain MinerU 4.1+ ``local_tasks`` regression.

Drives ``get_parser("mineru").parse`` with a fake httpx serving the REAL tasks
protocol and a 4.4.6-shaped zip, so the whole chain runs end to end:
create JSON manifest -> per-file PUT (no complete call) -> poll -> absolute
result_url download -> local render of ``middle_json.json`` -> IR builder ->
sidecar. A second case adds a 4.4.x ``pagination/`` directory to prove it is
tolerated, bookkept in the manifest, and ignored by the IR builder (IR unchanged).

Separate from ``test_parse_mineru_v1_e2e`` because that file pins the 4.0
``local_v1`` wire protocol; this pins the distinct 4.1+ tasks protocol. The fake
httpx framework, tasks dispatcher, middle_json fixtures and LightRAG harness are
all reused (no fixture duplication).
"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path

import pytest

from lightrag.constants import FULL_DOCS_FORMAT_LIGHTRAG
from tests.parser.external.mineru._v1_fixtures import (
    V1_IMAGE_BYTES,
    V1_IMAGE_REL,
    V1_TABLE_HTML,
    v1_middle_json,
    v1_result_zip,
)
from tests.parser.external.mineru.test_client import (
    _CURRENT,
    _FakeAsyncClient,
    _FakeConnectError,
    _FakeRequestError,
    _LocalTasksDispatcher,
    _TASKS_ENDPOINT,
    _TASKS_TASK_ID,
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


def _middle_with_index() -> dict:
    """The shared two-page middle plus a TOC ``index`` block on page 1.

    Built here (not in _v1_fixtures) so the shared fixture's exact shape stays
    pinned for its other consumers. The index block exercises the IR builder's
    list/index dispatch through the full render -> IR -> sidecar chain: its
    labels must survive into the sidecar blocks instead of being dropped.
    """
    middle = v1_middle_json()
    middle["pages"][0]["blocks"].append(
        {
            "type": "index",
            "index": 3,
            "bbox": [0.1, 0.75, 0.9, 0.95],
            "content": [
                {
                    "type": "text",
                    "content": [
                        {"type": "text", "content": "1 Introduction\t1", "styles": []}
                    ],
                    "anchor": "intro",
                },
                {
                    "type": "index",
                    "content": [
                        {
                            "type": "text",
                            "content": [
                                {"type": "text", "content": "Sub A\t12", "styles": []}
                            ],
                        }
                    ],
                },
            ],
        }
    )
    return middle


def _tasks_zip_with_pagination(middle: dict) -> bytes:
    """The standard 4.4.6 bundle plus an adaptive-pagination directory.

    Built here (not in _v1_fixtures) so the shared 4.0 fixture stays untouched;
    pagination/ is a 4.4.x-only artifact the client must tolerate and bookkeep.
    """
    buf = io.BytesIO(v1_result_zip(middle))
    with zipfile.ZipFile(buf, "a") as zf:
        zf.writestr("pagination/source.pdf", b"%PDF-1.4 pagination-source")
        zf.writestr(
            "pagination/plan.json",
            json.dumps({"pages": [{"source_page": 1, "output_pages": [1, 2]}]}),
        )
    return buf.getvalue()


@pytest.mark.parametrize("pagination", [False, True], ids=["standard", "pagination"])
def test_local_tasks_full_chain_emits_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_httpx: type, pagination: bool
) -> None:
    async def _run() -> None:
        monkeypatch.setenv("MINERU_API_MODE", "local_tasks")
        monkeypatch.setenv("MINERU_LOCAL_ENDPOINT", _TASKS_ENDPOINT)
        monkeypatch.setenv("MINERU_API_TOKEN", "token-tasks")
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

        middle = _middle_with_index()
        zip_bytes = (
            _tasks_zip_with_pagination(middle) if pagination else v1_result_zip(middle)
        )
        dispatcher = _LocalTasksDispatcher(zip_bytes=zip_bytes)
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

            # The real tasks protocol ran (not a stubbed download).
            assert any(method == "PUT" for method, _ in dispatcher.calls)
            assert dispatcher.create_json is not None
            assert dispatcher.polls >= 1
            # No complete call: exactly one POST (create).
            assert sum(1 for m, _ in dispatcher.calls if m == "POST") == 1

            parsed_dir = Path(parsed["blocks_path"]).parent
            assert parsed["parse_format"] == FULL_DOCS_FORMAT_LIGHTRAG
            assert parsed_dir.name == "demo.pdf.parsed"
            files = {p.name for p in parsed_dir.iterdir() if p.is_file()}
            assert "demo.blocks.jsonl" in files
            assert "demo.tables.json" in files
            assert "demo.drawings.json" in files
            assert "demo.equations.json" in files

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
            # TOC labels from the index block survive the render -> IR chain:
            # the builder consumes index like list, in order with indentation.
            assert "- [1 Introduction](#intro)\n    - Sub A" in contents

            tables = json.loads((parsed_dir / "demo.tables.json").read_text())["tables"]
            (_, table_item) = next(iter(tables.items()))
            assert table_item["format"] == "html"
            assert table_item["content"] == V1_TABLE_HTML

            equations = json.loads((parsed_dir / "demo.equations.json").read_text())[
                "equations"
            ]
            (_, equation_item) = next(iter(equations.items()))
            assert equation_item["content"] == "E = mc^2"

            anchors = {
                p.get("anchor") for row in rows for p in row.get("positions") or []
            }
            assert "1" in anchors and "2" in anchors

            raw_dir = parsed_dir.parent / "demo.pdf.mineru_raw"
            assert (raw_dir / "content_list.json").is_file()
            assert (raw_dir / "middle_json.json").is_file()
            manifest = json.loads((raw_dir / "_manifest.json").read_text())
            assert manifest["api_mode"] == "local_tasks"
            assert manifest["task_id"] == _TASKS_TASK_ID

            if pagination:
                # pagination/ is bookkept in the manifest and preserved on disk...
                file_paths = {f["path"] for f in manifest["files"]}
                assert "pagination/source.pdf" in file_paths
                assert "pagination/plan.json" in file_paths
                assert (raw_dir / "pagination" / "source.pdf").is_file()
                assert (raw_dir / "pagination" / "plan.json").is_file()
                # ...but the IR builder ignores it: no block leaks pagination text.
                assert "pagination" not in contents
                assert "source_page" not in contents
        finally:
            await rag.finalize_storages()

    asyncio.new_event_loop().run_until_complete(_run())
